"""Tests rapides (CPU) du module homl.ch10_pytorch (chapitre 10)."""

import math

import pytest
import torch
import torchmetrics
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from homl import ch10_pytorch as P


@pytest.fixture
def linear_data():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(203, 3, generator=g)
    w = torch.tensor([[1.0], [-2.0], [0.5]])
    y = X @ w + 0.3 + 0.05 * torch.randn(203, 1, generator=g)
    return X, y


def test_tensor_batch_loader_covers_everything(linear_data):
    X, y = linear_data
    loader = P.TensorBatchLoader(X, y, batch_size=32, shuffle=True, seed=1)
    assert len(loader) == math.ceil(203 / 32)
    batches = list(loader)
    assert [len(b[0]) for b in batches][-1] == 203 - 6 * 32
    Xs = torch.cat([b[0] for b in batches])
    # chaque ligne apparaît exactement une fois (mélange sans remise)
    assert torch.allclose(Xs.sum(0), X.sum(0), atol=1e-4)
    assert not torch.equal(Xs, X)
    assert len(P.TensorBatchLoader(X, y, batch_size=32, drop_last=True)) == 6


def test_split_batch_and_call_model():
    x1, x2, y = torch.ones(4, 2), torch.zeros(4, 3), torch.arange(4)
    inp, tgt = P.split_batch((x1, y))
    assert inp is x1 and tgt is y
    inp, _ = P.split_batch((x1, x2, y))
    assert isinstance(inp, list) and len(inp) == 2

    class Two(nn.Module):
        def forward(self, a, b):
            return a.sum(1) + b.sum(1)

    assert P.call_model(Two(), [x1, x2]).tolist() == [2.0] * 4
    assert P.call_model(Two(), {"a": x1, "b": x2}).tolist() == [2.0] * 4
    d = P.to_device({"a": x1, "b": [x2]}, "cpu")
    assert d["b"][0].device.type == "cpu"


def test_fit_decreases_loss(linear_data):
    X, y = linear_data
    torch.manual_seed(0)
    model = nn.Linear(3, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    train = P.TensorBatchLoader(X[:150], y[:150], batch_size=16, shuffle=True, seed=0)
    valid = P.TensorBatchLoader(X[150:], y[150:], batch_size=16)
    metric = torchmetrics.MeanSquaredError()
    hist = P.fit(model, opt, nn.MSELoss(), train, 15, valid, metric=metric, verbose=0)
    assert set(hist) >= {"train_loss", "valid_loss", "train_metric", "valid_metric", "time"}
    assert len(hist["train_loss"]) == 15
    assert hist["train_loss"][-1] < 0.1 * hist["train_loss"][0]
    assert hist["valid_metric"][-1] < 0.01
    assert torch.allclose(model.bias, torch.tensor([0.3]), atol=0.05)


def test_fit_with_dataloader_and_early_stop(linear_data):
    X, y = linear_data
    model = nn.Linear(3, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    loader = DataLoader(TensorDataset(X, y), batch_size=50, shuffle=True)
    hist = P.fit(model, opt, nn.MSELoss(), loader, 10, verbose=0,
                 callback=lambda epoch, h: epoch == 2)
    assert len(hist["train_loss"]) == 3


def test_evaluate_weighted_vs_batch_mean(linear_data):
    X, y = linear_data
    model = nn.Linear(3, 1)
    loader = DataLoader(TensorDataset(X, y), batch_size=32)
    with torch.no_grad():
        mse_global = ((model(X) - y) ** 2).mean().item()
    mse = P.evaluate(model, loader, nn.MSELoss())
    assert mse == pytest.approx(mse_global, rel=1e-5)
    rmse_fn = lambda yp, yt: ((yp - yt) ** 2).mean().sqrt()
    rmse_batch_mean = P.evaluate(model, loader, rmse_fn, aggregate_fn=torch.mean)
    assert rmse_batch_mean < math.sqrt(mse_global)  # inégalité de Jensen
    rmse_tm = P.evaluate_tm(model, loader, torchmetrics.MeanSquaredError(squared=False))
    assert rmse_tm == pytest.approx(math.sqrt(mse_global), rel=1e-5)


def test_multi_output_training(linear_data):
    X, y = linear_data

    class Aux(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(3, 1), nn.Linear(3, 1)

        def forward(self, x):
            return self.a(x), self.b(x)

    model = Aux()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loader = P.TensorBatchLoader(X, y, batch_size=32)
    hist = P.fit(model, opt, nn.MSELoss(), loader, 10, valid_loader=loader,
                 loss_weights=(0.8, 0.2), verbose=0)
    assert hist["valid_loss"][-1] < 0.05  # évaluée sur la sortie principale
    logits, ys = P.predict(model, loader)
    assert logits.shape == (203, 1) and ys.shape == (203, 1)


def test_autograd_graph_structure():
    w = torch.tensor(2.0, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)
    x = torch.tensor(3.0)
    f = (w * x + b) ** 2
    nodes, edges = P.autograd_graph(f, {"w": w, "b": b})
    labels = sorted(lab for lab, _ in nodes.values())
    assert "w" in labels and "b" in labels
    kinds = [k for _, k in nodes.values()]
    assert kinds.count("leaf") == 2 and kinds.count("output") == 1
    assert {"PowBackward0", "AddBackward0", "MulBackward0"} <= set(labels)
    assert len(edges) == 5


def test_image_classifier_and_timer():
    model = P.ImageClassifier(n_hidden1=20, n_hidden2=10)
    out = model(torch.rand(5, 1, 28, 28))
    assert out.shape == (5, 10)
    assert P.time_it(lambda: model(torch.rand(5, 1, 28, 28)), n_repeat=3, n_warmup=1) > 0
