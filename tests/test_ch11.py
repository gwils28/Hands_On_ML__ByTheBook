"""Tests rapides du module homl.ch11_entrainement (chapitre 11), sur CPU."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from homl import ch11_entrainement as T

torch.set_num_threads(2)  # machine partagée : petits tenseurs, peu de threads suffisent


def test_activations_match_pytorch():
    z = np.linspace(-4, 4, 81)
    zt = torch.tensor(z)
    pairs = [(T.sigmoid, torch.sigmoid), (T.relu, torch.relu), (T.elu, nn.ELU()),
             (T.selu, nn.SELU()), (T.gelu, nn.GELU()), (T.swish, nn.SiLU()),
             (T.mish, nn.Mish()), (lambda x: T.leaky_relu(x, 0.2), nn.LeakyReLU(0.2))]
    for f, ft in pairs:
        assert np.allclose(f(z), ft(zt).numpy(), atol=1e-6)
    assert np.allclose(T.relu2(z), np.maximum(z, 0) ** 2)
    # GELU ~ z sigmoid(1,702 z)
    assert np.max(np.abs(T.gelu(z) - T.swish(z, 1.702))) < 0.03
    # minimum de GELU vers -0,17 près de z = -0,75
    zz = np.linspace(-3, 0, 3001)
    assert abs(T.gelu(zz).min() + 0.17) < 0.005
    assert abs(zz[np.argmin(T.gelu(zz))] + 0.75) < 0.03


def test_derivative_sigmoid():
    z = np.linspace(-5, 5, 11)
    s = T.sigmoid(z)
    assert np.allclose(T.derivative(T.sigmoid, z), s * (1 - s), atol=1e-8)


def test_init_std_and_variance():
    assert T.init_std(100, 300, "glorot") == pytest.approx(np.sqrt(1 / 200))
    assert T.init_std(100, 300, "he") == pytest.approx(np.sqrt(2 / 100))
    assert T.init_std(100, 300, "lecun") == pytest.approx(0.1)
    W = T.init_weights(400, 400, "he", "uniform", rng=0)
    assert W.var() == pytest.approx(2 / 400, rel=0.05)
    assert np.abs(W).max() <= np.sqrt(3 * 2 / 400)


def test_make_mlp_and_layer_stats():
    torch.manual_seed(0)
    model = T.make_mlp(20, 3, width=16, depth=4, activation="relu", init="he", norm="bn")
    n_lin = sum(isinstance(m, nn.Linear) for m in model)
    assert n_lin == 5
    assert all(m.bias is None for m in list(model)[:-1] if isinstance(m, nn.Linear))
    X = torch.randn(64, 20)
    y = torch.randint(0, 3, (64,))
    st = T.layer_stats(model, X, y, nn.CrossEntropyLoss())
    assert len(st["activations"]) == 4 and len(st["grads"]) == 5
    assert all(np.isfinite(g).all() for g in st["grads"])
    assert len(T.dead_fraction(model, X)) == 4


def test_he_init_preserves_relu_signal():
    """Avec He, la variance des activations ReLU reste stable sur 30 couches."""
    torch.manual_seed(0)
    model = T.make_mlp(100, 10, width=100, depth=30, activation="relu", init="he")
    st = T.layer_stats(model, torch.randn(500, 100))
    sd = [a.std() for a in st["activations"]]
    assert 0.3 < sd[-1] / sd[0] < 3
    model = T.make_mlp(100, 10, width=100, depth=30, activation="relu", init="glorot")
    st = T.layer_stats(model, torch.randn(500, 100))
    assert st["activations"][-1].std() < 0.05 * st["activations"][0].std()


def test_batchnorm_layernorm_match_pytorch():
    rng = np.random.default_rng(0)
    X = rng.normal(3, 2, (32, 5)).astype(np.float32)
    bn = nn.BatchNorm1d(5)
    out, mu, var = T.batchnorm_forward(X, 1.0, 0.0)
    assert np.allclose(out, bn(torch.tensor(X)).detach().numpy(), atol=1e-4)
    ln = nn.LayerNorm(5)
    assert np.allclose(T.layernorm_forward(X, 1.0, 0.0), ln(torch.tensor(X)).detach().numpy(),
                       atol=1e-4)


def test_fuse_linear_bn():
    torch.manual_seed(0)
    lin, bn = nn.Linear(6, 4), nn.BatchNorm1d(4)
    seq = nn.Sequential(lin, bn)
    for _ in range(5):
        seq(torch.randn(64, 6) * 3 + 1)  # met à jour les statistiques glissantes
    with torch.no_grad():
        bn.weight.uniform_(0.5, 2)
        bn.bias.uniform_(-1, 1)
    seq.eval()
    X = torch.randn(10, 6)
    fused = T.fuse_linear_bn(lin, bn)
    assert torch.allclose(seq(X), fused(X), atol=1e-5)


def test_clipping():
    g = np.array([0.9, 100.0])
    assert np.allclose(T.clip_by_value(g, 1.0), [0.9, 1.0])
    c = T.clip_by_norm(g, 1.0)
    assert np.linalg.norm(c) == pytest.approx(1.0)
    assert np.allclose(c, [0.00899964, 0.9999595], atol=1e-6)


def test_max_norm():
    lin = nn.Linear(10, 5)
    with torch.no_grad():
        lin.weight.mul_(100)
    T.apply_max_norm(lin, max_norm=2.0)
    assert (lin.weight.norm(dim=1) <= 2.0 + 1e-5).all()


def test_mc_predict_shapes_and_randomness():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Dropout(0.5), nn.Linear(16, 3))
    mean, std, all_ = T.mc_predict(model, torch.randn(7, 4), n_samples=20)
    assert mean.shape == (7, 3) and all_.shape == (20, 7, 3)
    assert torch.allclose(mean.sum(1), torch.ones(7), atol=1e-5)
    assert (std > 0).any()
    assert not model.training and not model[2].training
    md = T.McDropout(0.5)
    md.eval()
    assert (md(torch.ones(1000)) == 0).any()


@pytest.mark.parametrize("method,factory", [
    ("sgd", lambda p: torch.optim.SGD(p, lr=0.01)),
    ("momentum", lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9)),
    ("nesterov", lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9, nesterov=True)),
    ("adagrad", lambda p: torch.optim.Adagrad(p, lr=0.01, eps=1e-10)),
    ("rmsprop", lambda p: torch.optim.RMSprop(p, lr=0.01, alpha=0.9)),
    ("adam", lambda p: torch.optim.Adam(p, lr=0.01)),
    ("adamax", lambda p: torch.optim.Adamax(p, lr=0.01)),
    ("adamw", lambda p: torch.optim.AdamW(p, lr=0.01, weight_decay=0.1)),
])
def test_hand_optimizers_match_pytorch(method, factory):
    th0 = [-1.5, 2.0]
    grad = lambda p: T.elongated_bowl_grad(p, 5.0)
    kw = {"alpha": 0.9, "weight_decay": 0.1} if method in ("rmsprop", "adamw") else {}
    ours = T.optimize_2d(grad, th0, method, lr=0.01, n_steps=50, **kw)
    ref = T.torch_optimize_2d(grad, th0, factory, n_steps=50)
    assert np.allclose(ours, ref, atol=1e-6)


def test_rosenbrock_minimum():
    assert T.rosenbrock(1.0, 1.0) == 0
    assert np.allclose(T.rosenbrock_grad(np.array([1.0, 1.0])), 0)
    p = np.array([-0.7, 1.3])
    eps = 1e-6
    num = [(T.rosenbrock(p[0] + eps, p[1]) - T.rosenbrock(p[0] - eps, p[1])) / (2 * eps),
           (T.rosenbrock(p[0], p[1] + eps) - T.rosenbrock(p[0], p[1] - eps)) / (2 * eps)]
    assert np.allclose(T.rosenbrock_grad(p), num, atol=1e-4)


def test_schedules_match_pytorch():
    n = 40
    ours = T.lr_schedule("cosine", n, lr_max=0.1, lr_min=0.001)
    ref, _ = T.record_torch_schedule(
        lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=n, eta_min=0.001), n)
    assert np.allclose(ours, ref, atol=1e-7)
    ours = T.lr_schedule("exponential", n, lr_max=0.1, gamma=0.9)
    ref, _ = T.record_torch_schedule(
        lambda o: torch.optim.lr_scheduler.ExponentialLR(o, gamma=0.9), n)
    assert np.allclose(ours, ref)
    ours = T.lr_schedule("cosine_restarts", 70, lr_max=0.1, t0=10, t_mult=2)
    ref, _ = T.record_torch_schedule(
        lambda o: torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(o, T_0=10, T_mult=2), 70)
    assert np.allclose(ours, ref, atol=1e-7)
    oc = T.lr_schedule("onecycle", 100, lr_max=1.0)
    assert oc.max() == pytest.approx(1.0) and oc[0] == pytest.approx(0.1)
    assert oc[-1] == pytest.approx(0.001)


def test_train_loop_learns_small_problem():
    torch.manual_seed(0)
    X = torch.randn(600, 2)
    y = (X[:, 0] * X[:, 1] > 0).long()
    data = {"train": (X[:500], y[:500]), "valid": (X[500:], y[500:])}
    model = T.make_mlp(2, 2, width=32, depth=2)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    hist = T.train(model, data, opt, n_epochs=30, batch_size=50, patience=10)
    assert max(hist["valid_acc"]) > 0.9
    lrs, losses = T.lr_find(lambda: T.make_mlp(2, 2, 32, 2),
                            lambda p, lr: torch.optim.SGD(p, lr=lr), data, n_iter=100)
    assert len(lrs) == len(losses) > 10
