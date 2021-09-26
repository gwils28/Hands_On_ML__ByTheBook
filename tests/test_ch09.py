"""Tests rapides du module homl.ch09_neurones (chapitre 9)."""

import numpy as np
import pytest
from sklearn.neural_network import MLPRegressor

from homl import ch09_neurones as N

XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_Y = np.array([0, 1, 1, 0])


def test_logic_gates_truth_tables():
    assert [N.gate_identity(a) for a in (0, 1)] == [0, 1]
    assert N.truth_table(N.gate_and)[:, -1].tolist() == [0, 0, 0, 1]
    assert N.truth_table(N.gate_or)[:, -1].tolist() == [0, 1, 1, 1]
    assert N.truth_table(N.gate_a_and_not_b)[:, -1].tolist() == [0, 0, 1, 0]
    assert [N.gate_not(b) for b in (0, 1)] == [1, 0]
    assert N.truth_table(N.gate_xor)[:, -1].tolist() == [0, 1, 1, 0]


@pytest.mark.parametrize("name", ["sigmoid", "tanh", "relu", "softplus", "identity"])
def test_activation_derivatives(name):
    z = np.linspace(-3, 3, 41) + 0.013  # évite z = 0 pour ReLU
    f, df = N.activation(name), N.activation_derivative(name)
    num = (f(z + 1e-6) - f(z - 1e-6)) / 2e-6
    assert np.allclose(df(z), num, atol=1e-6)


def test_sigmoid_stable_and_softmax():
    assert np.all(np.isfinite(N.sigmoid(np.array([-1000.0, 0.0, 1000.0]))))
    P = N.softmax(np.array([[1000.0, 1000.0], [0.0, np.log(3.0)]]))
    assert np.allclose(P, [[0.5, 0.5], [0.25, 0.75]])


def test_perceptron_converges_on_separable_data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (200, 2))
    y = (X[:, 0] + 2 * X[:, 1] > 0.1).astype(int)
    p = N.Perceptron(max_epochs=200).fit(X, y)
    assert p.errors_per_epoch_[-1] == 0
    assert (p.predict(X) == y).all()


def test_perceptron_never_converges_on_xor():
    p = N.Perceptron(max_epochs=50).fit(XOR_X, XOR_Y)
    assert min(p.errors_per_epoch_) > 0
    assert (p.predict(XOR_X) == XOR_Y).mean() < 1


def test_book_xor_mlp():
    net = N.xor_mlp_step()
    assert net.predict_output(XOR_X).ravel().tolist() == [0, 1, 1, 0]


@pytest.mark.parametrize("output,y", [
    ("identity", np.random.default_rng(1).standard_normal((7, 2))),
    ("sigmoid", np.random.default_rng(1).integers(0, 2, (7, 1))),
    ("softmax", np.random.default_rng(1).integers(0, 3, 7)),
])
@pytest.mark.parametrize("act", ["sigmoid", "tanh", "relu"])
def test_backprop_matches_finite_differences(output, y, act):
    rng = np.random.default_rng(2)
    X = rng.standard_normal((7, 3))
    n_out = {"identity": 2, "sigmoid": 1, "softmax": 3}[output]
    net = N.MLP([3, 4, 5, n_out], hidden_activation=act, output=output, alpha=0.1,
                random_state=3)
    g = net.gradient_vector(X, y)
    g_num = N.numerical_gradient(net, X, y)
    assert N.relative_error(g, g_num) < 1e-6


def test_mlp_learns_xor():
    net = N.MLP([2, 8, 1], hidden_activation="tanh", output="sigmoid", random_state=0)
    net.fit(XOR_X, XOR_Y, eta=0.5, n_epochs=2000, batch_size=4)
    assert (net.predict(XOR_X) == XOR_Y).all()


def test_zero_init_keeps_neurons_identical():
    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((50, 2)), rng.standard_normal(50)
    net = N.MLP([2, 5, 1], hidden_activation="sigmoid", init="zeros")
    net.fit(X, y, eta=0.1, n_epochs=20, batch_size=10)
    W1 = net.W[0]
    assert np.allclose(W1, W1[:, [0]])  # toutes les colonnes identiques


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_mlp_forward_matches_sklearn():
    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((60, 4)), rng.standard_normal(60)
    sk = MLPRegressor(hidden_layer_sizes=[5, 3], max_iter=20, random_state=0).fit(X, y)
    net = N.MLP([4, 5, 3, 1], hidden_activation="relu", output="identity")
    net.W = [W.copy() for W in sk.coefs_]
    net.b = [b.copy() for b in sk.intercepts_]
    assert np.allclose(net.predict(X).ravel(), sk.predict(X))


def test_lr_range_test_and_smooth():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 2))
    y = (X[:, 0] > 0).astype(int)
    lrs, losses = N.lr_range_test(lambda: N.MLP([2, 8, 1], "relu", "sigmoid"), X, y,
                                  n_iter=300)
    assert len(lrs) == len(losses) > 50 and np.all(np.diff(lrs) > 0)
    assert np.allclose(N.smooth(np.ones(10)), 1)


@pytest.mark.parametrize("kind", ["circle", "xor", "gauss", "spiral"])
def test_playground_datasets(kind):
    X, y = N.make_playground(kind, n=300)
    assert X.shape == (300, 2) and set(np.unique(y)) == {0, 1}
    assert np.abs(X).max() < 1.3
