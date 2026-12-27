from math import exp
import torch
import torch._dynamo.config
from taildropout import TailDropout, get_scale_param
import torch
from torch._dynamo.testing import CompileCounterWithBackend

DEVICE = "cuda" if torch.cuda.is_available() else "cpu" 
print(f'torch version {torch.__version__}')
print(f'Device: {DEVICE}')

def _check_routes(dropout: TailDropout, input_shape, requires_grad=False):
    x = torch.ones(input_shape, requires_grad=requires_grad, device=DEVICE)
    f = input_shape[dropout.dropout_dim]
        
    # Assert shapes
    dropout.train()
    assert dropout(x).shape == x.shape
    dropout.set_k(2)
    assert dropout(x).shape == x.shape
    dropout.eval()
    assert dropout(x).shape == x.shape
    dropout.set_k(2)
    assert dropout(x).shape == x.shape


    # Test values in train, eval, prune mode
    dropout.eval()
    y_all_eval = dropout(x)
    dropout.set_k(2)
    y_k_eval = dropout(x)
    dropout.train()
    dropout.set_k(f)
    y_all_train = dropout(x)
    dropout.set_k(2)

    y_k_train = dropout(x)
    torch.testing.assert_close(y_all_eval, y_all_train)
    torch.testing.assert_close(y_k_eval, y_k_train)

    assert y_all_eval.mean().allclose(torch.tensor(1.))
    assert y_k_eval.mean().allclose(torch.tensor(2/f))
    dropout.set_k(1)
    assert dropout(x).mean().allclose(torch.tensor(1/f))

    if dropout.dropout_dim==-1 or dropout.dropout_dim == len(input_shape):
        # Assumes dropout dimension is the last dimension.
        z = torch.randn_like(x)
        # Assert values
        dropout.set_k(2)
        y = dropout(z)
        torch.testing.assert_close(y[..., 2:], torch.zeros_like(y[..., 2:]))
        torch.testing.assert_close(y[..., :2], z[..., :2])

    
    if requires_grad:
        # Think "y = x * mask"
        # Deterministic
        x.grad = None
        dropout.set_k(2)
        y = dropout(x)
        y.sum().backward()
        mask = x.grad.detach()
        assert mask.equal(y.detach())

        # Random
        dropout.train()
        x.grad = None
        y = dropout(x)
        y.sum().backward()
        mask = x.grad.detach()
        assert mask.equal(y.detach())
        x.grad = None


def test_expected_mask():
    n = 5
    f = 7

    _check_routes(dropout=TailDropout(), input_shape=(n, f))  # noqa
    _check_routes(dropout=TailDropout(), input_shape=(n, 1, f))  # noqa
    _check_routes(dropout=TailDropout(), input_shape=(n, n, f))  # noqa

    _check_routes(dropout=TailDropout(dropout_dim=1), input_shape=(n, f))
    _check_routes(dropout=TailDropout(dropout_dim=2), input_shape=(n, 1, f))  # noqa
    _check_routes(dropout=TailDropout(dropout_dim=2), input_shape=(n, n, f))  # noqa

    _check_routes(dropout=TailDropout(batch_dim=0,  dropout_dim=-1), input_shape=(n, 1, f))  # noqa

    _check_routes(dropout=TailDropout(batch_dim=1), input_shape=(1, n, 1, f)) # noqa
    _check_routes(dropout=TailDropout(batch_dim=1), input_shape=(1, n, f))  # noqa
    _check_routes(dropout=TailDropout(batch_dim=1), input_shape=(n, 1, f))  # noqa
    _check_routes(dropout=TailDropout(batch_dim=1), input_shape=(n, n, f))  # noqa
    _check_routes(dropout=TailDropout(batch_dim=1, dropout_dim=-2), input_shape=(1, n, 1, f, 1))  # noqa
    _check_routes(dropout=TailDropout(batch_dim=1, dropout_dim=3), input_shape=(1, n, 1, f, 1))  # noqa


    _check_routes(dropout=TailDropout(batch_dim=[0, 1]), input_shape=(n, n, f))  # noqa
    _check_routes(dropout=TailDropout(batch_dim=[1, 0]), input_shape=(n, n, f))  # noqa

    # Test 0/1 probability
    x = torch.ones([n,f], device=DEVICE)
    torch.testing.assert_close(TailDropout(0)(x),x)
    torch.testing.assert_close(TailDropout(1)(x),torch.zeros_like(x))

    # Variable with grad
    _check_routes(dropout=TailDropout(), input_shape=(n, f), requires_grad=True)


def test_non_float_mask():
    dropout = TailDropout()
    # More than 255 features would wrap a uint8 feature index.
    x = torch.ones(8, 300, device=DEVICE, dtype=torch.float32)
    torch.manual_seed(42)
    expected = dropout(x)
    for dtype in (torch.bool, torch.uint8, torch.int64):
        torch.manual_seed(42)
        actual = dropout(x.to(dtype))
        torch.testing.assert_close(actual, expected.to(dtype))


def test_multiple_batch_dim():
    x = torch.ones(100, 100, 10, device=DEVICE)

    y = TailDropout(batch_dim=0)(x).sum(-1).sum(0)
    # Mask[i,a] == Mask[i,b] for all i, a, b
    assert all((y == y[0]))

    y = TailDropout(batch_dim=[0, 1])(x).sum(-1).sum(0)
    # Mask[i,a] probably different from Mask[i,b] for some i, a, b
    assert not all((y == y[0]))


def test_grad():
    n = 2
    k = 5
    x = torch.ones(n, 1, 2, 3, k, requires_grad=True, device=DEVICE)


    for dropout in [TailDropout(),
                    TailDropout(0),
                    TailDropout(1),
                    TailDropout(dropout_dim=4)]:
        # Deterministic
        dropout.set_k(2)
        y = dropout(x)
        y.sum().backward()
        assert x.grad.detach().equal(y.detach())

        # Random
        dropout.train()
        x.grad = None
        y = dropout(x)
        y.sum().backward()
        assert x.grad.detach().equal(y.detach())
        x.grad = None

def test_get_scale_param():
    tol=1e-10
    for p_expected in [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        a = get_scale_param(p_expected,tol)
        p_actual = a - a * exp(-1 / a)  # int_0^1 S(x) dx
        assert abs(p_expected-(1-p_actual))<tol

def test_dropoutprob():
    # Integration test that dropout probability is correct up to errors from discretization.
    torch.manual_seed(1)
    n = 100000
    for k in [10, 50, 100, 1000]:
        epsilon = 2e-2
        if k == 10:
            epsilon = 5e-2
        x = torch.ones(n, 2, k, device=DEVICE)

        print('K', '\t', 'p', '\t', 'observed_p', '\t', 'err')
        for p in [0, 0.0001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]:
            dropout = TailDropout(p, batch_dim=[0, 1])
            y = dropout(x)
            observed_p = (1 - y).mean()
            err = abs(observed_p - p)
            print(f'{k}\t{p:.4f}\t{observed_p.item():.4f}\t{err.item():.4f}')
            assert err < epsilon


def test_first_k():
        x = torch.randn([2,3,4,10,5], device=DEVICE)
        dropout_start = 6
        expected = x.clone()
        expected[:, :, :, dropout_start:] = 0
        dropout=TailDropout(dropout_dim=3)
        dropout.set_k(dropout_start)
        actual =  dropout(x)
        assert actual.equal(expected)

def test_compilation_works():
    torch.compiler.reset()
    _check_routes(dropout = torch.compile(TailDropout()), input_shape=(10, 5, 3), requires_grad=False)  # noqa
    _check_routes(dropout = torch.compile(TailDropout()), input_shape=(10, 5, 3), requires_grad=True)  # noqa

def test_compilation_works2():
    # Failed on 2.2.2x when not disabling the k-forward call
    torch.compiler.reset()
    def _foo():
        _model = torch.compile(TailDropout())
        x = torch.randn([5,5]).to(DEVICE)
        _model.set_k(3)
        _model(x)
    _foo()
    _check_routes(dropout= torch.compile(TailDropout()), input_shape=(10, 5, 3), requires_grad=False)  # noqa
    _check_routes(dropout= torch.compile(TailDropout()), input_shape=(10, 5, 3), requires_grad=True)  # noqa

def test_compilation_equality_k():
    torch.compiler.reset()
    x = torch.ones([5,5]).to(DEVICE)
    model_orig = TailDropout()
    model_compiled = torch.compile(TailDropout())
    model_orig.set_k(3)
    model_compiled.set_k(3)
    torch.testing.assert_close(model_orig(x), model_compiled(x))
    torch.testing.assert_close(model_orig(x), model_compiled(x))

def test_recompilation():
    torch.compiler.reset()
    # torch._dynamo.config.verify_correctness = True # Wont' work due to randomness
    torch._logging.set_logs(
        # dynamo=logging.DEBUG,
        recompiles=True,
        # recompiles_verbose=True,
        # perf_hints=True
    )
    
    compile_counter = CompileCounterWithBackend("inductor")

    # Check equality in forward pass
    # model_uncompiled = TailDropout()
    model = torch.compile(TailDropout(), backend=compile_counter, dynamic =False)
    x = torch.ones((10, 5, 3)).to(DEVICE)

    # Measure how many new graphs got compiled. Use "<=" to cover multiple torch versions + GPU
    # Forward pass - no grad
    _check_routes(dropout=model, input_shape=(10, 5, 3), requires_grad=False)  # noqa
    assert len(compile_counter.graphs) <= 5

    # Repeated calls
    for _ in range(5):
        _check_routes(dropout=model, input_shape=(10, 5, 3), requires_grad=False)  # noqa
        assert len(compile_counter.graphs) <= 5

    # Forward + Backward pass
    for _ in range(5):
        _check_routes(dropout=model, input_shape=(10, 5, 3), requires_grad=True)  # noqa
        assert len(compile_counter.graphs) <= 6

    # Forward + Backward pass - Prime @ train
    model.train()
    model(x)
    for _ in range(5):
        _check_routes(dropout=model, input_shape=(10, 5, 3), requires_grad=True)  # noqa
        assert len(compile_counter.graphs) <= 6

    # Forward + Backward pass - Prime @ eval
    model.eval()
    model(x)
    for _ in range(5):
        _check_routes(dropout=model, input_shape=(10, 5, 3), requires_grad=True)  # noqa
        assert len(compile_counter.graphs) <= 6

def test_compilation_set_k():
    torch.compiler.reset()
    torch._dynamo.config.cache_size_limit = 1000 # Trick to not err out on recompile
    # torch._dynamo.config.verify_correctness = True # Fails with torch >2.2
    torch._logging.set_logs(
        # dynamo=logging.DEBUG,
        recompiles=True,
        # recompiles_verbose=True,
        # perf_hints=True
    )
    
    f = 16
    x = torch.ones(1, f, device = DEVICE, requires_grad=False)
    compile_counter = CompileCounterWithBackend("inductor")
    model = TailDropout().to(DEVICE)
    model = torch.compile(model, backend=compile_counter, dynamic=False)
    with torch.no_grad():
        for k in range(f+1):
            # for _name, module in model.named_modules():
            #     if isinstance(module, TailDropout):
            #         module.set_k(k)
            model.set_k(k)
            y = model(x)
            assert y.sum()==k,(y,k)
    assert len(compile_counter.graphs) <= 2


# print('test_expected_mask',test_expected_mask())
# print('test_multiple_batch_dim',test_multiple_batch_dim())
# print('test_grad',test_grad())
# print("test_get_scale_param",test_get_scale_param())
# print('test_dropoutprob',test_dropoutprob())
# print('test_first_k',test_first_k())
# print('test_compilation',test_compilation())
# print('test_compilation_set_k',test_compilation_set_k())
