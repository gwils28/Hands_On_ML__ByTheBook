"""Tests rapides du module homl.ch04_modeles (chapitre 4)."""

import numpy as np
import pytest
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures

from homl import ch04_modeles as M


@pytest.fixture
def lin_data():
    rng = np.random.default_rng(42)
    X = 2 * rng.random((200, 1))
    y = 4 + 3 * X + rng.standard_normal((200, 1))
    return X, y


def test_add_bias_shape():
    Xb = M.add_bias(np.arange(5))
    assert Xb.shape == (5, 2) and np.all(Xb[:, 0] == 1)


def test_normal_equation_matches_sklearn(lin_data):
    X, y = lin_data
    theta = M.normal_equation(M.add_bias(X), y)
    lr = LinearRegression().fit(X, y)
    assert np.allclose(theta.ravel(), [lr.intercept_[0], lr.coef_[0, 0]])


def test_pinv_matches_numpy_and_handles_rank_deficiency():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 3))
    X = np.c_[X, X[:, 0] + X[:, 1]]  # colonne redondante : X^T X singulière
    assert np.allclose(M.pinv_svd(X, 1e-10), np.linalg.pinv(X, 1e-10))


def test_mse_gradient_numerical(lin_data):
    X, y = lin_data
    Xb = M.add_bias(X)
    theta = np.array([[1.0], [-2.0]])
    g = M.mse_gradient(Xb, y, theta)
    eps = 1e-6
    num = [(M.mse(Xb, y, theta + eps * e) - M.mse(Xb, y, theta - eps * e)) / (2 * eps)
           for e in np.eye(2)[:, :, None]]
    assert np.allclose(g.ravel(), num, atol=1e-5)


def test_gd_variants_converge(lin_data):
    X, y = lin_data
    Xb = M.add_bias(X)
    best = M.normal_equation(Xb, y).ravel()
    th_b, path = M.batch_gd(Xb, y, eta=0.1, n_epochs=1000)
    assert np.allclose(th_b.ravel(), best, atol=1e-6)
    assert path.shape == (1001, 2)
    th_s, _ = M.sgd(Xb, y, n_epochs=50)
    assert np.allclose(th_s.ravel(), best, atol=0.1)
    th_m, _ = M.minibatch_gd(Xb, y, batch_size=20, n_epochs=50)
    assert np.allclose(th_m.ravel(), best, atol=0.1)


def test_batch_gd_tolerance_stops_early(lin_data):
    X, y = lin_data
    _, path = M.batch_gd(M.add_bias(X), y, eta=0.1, n_epochs=10_000, tol=1e-3)
    assert len(path) < 10_000


def test_ridge_closed_form_matches_sklearn(lin_data):
    X, y = lin_data
    th = M.ridge_closed_form(M.add_bias(X), y, alpha=10.0)
    r = Ridge(alpha=10.0).fit(X, y)
    assert np.allclose(th.ravel(), [np.ravel(r.intercept_)[0], np.ravel(r.coef_)[0]])


def test_lasso_cd_matches_sklearn():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((100, 6))
    y = X[:, 0] * 3 - 2 * X[:, 2] + 0.5 * rng.standard_normal(100)
    b, w = M.lasso_cd(X, y, alpha=0.2, n_iter=300)
    sk = Lasso(alpha=0.2, tol=1e-10, max_iter=10_000).fit(X, y)
    assert np.allclose(w, sk.coef_, atol=1e-6) and np.isclose(b, sk.intercept_)
    assert np.sum(w == 0) >= 3  # parcimonie


def test_n_poly_features():
    for n, d in [(1, 2), (2, 3), (3, 4)]:
        X = np.ones((2, n))
        assert M.n_poly_features(n, d) == PolynomialFeatures(d).fit_transform(X).shape[1]


def test_sigmoid_and_softmax_stable():
    assert np.allclose(M.sigmoid(np.array([-1000.0, 0.0, 1000.0])), [0, 0.5, 1])
    P = M.softmax(np.array([[1000.0, 1000.0], [0.0, np.log(3.0)]]))
    assert np.allclose(P, [[0.5, 0.5], [0.25, 0.75]])


def test_logistic_gradient_numerical():
    rng = np.random.default_rng(3)
    Xb = M.add_bias(rng.standard_normal((50, 2)))
    y = (rng.random((50, 1)) < 0.5).astype(float)
    th = rng.standard_normal((3, 1))
    g = M.logistic_gradient(Xb, y, th)
    eps = 1e-6
    f = lambda t: M.log_loss(y, M.sigmoid(Xb @ t))
    num = [(f(th + eps * e) - f(th - eps * e)) / (2 * eps) for e in np.eye(3)[:, :, None]]
    assert np.allclose(g.ravel(), num, atol=1e-6)


def test_softmax_regression_iris():
    from sklearn.datasets import load_iris

    iris = load_iris()
    X, y = iris.data[:, 2:], iris.target
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X))
    tr, va = idx[:100], idx[100:]
    clf = M.SoftmaxRegressionGD(eta=0.5, n_epochs=3000, patience=200).fit(
        X[tr], y[tr], X[va], y[va])
    assert clf.score(X[va], y[va]) > 0.9
    assert np.allclose(clf.predict_proba(X[:5]).sum(1), 1)
    # sans régularisation, l'optimum est proche de celui de sklearn peu régularisé
    sk = LogisticRegression(C=1e4, max_iter=10_000).fit(X[tr], y[tr])
    assert np.mean(sk.predict(X[va]) == clf.predict(X[va])) > 0.9


def test_bias_variance_shapes():
    f = lambda x: np.sin(x)

    def sample(rng):
        X = rng.uniform(0, 3, 20)
        return X, f(X) + 0.1 * rng.standard_normal(20)

    def fit_predict(X, y, xt):
        return np.polyval(np.polyfit(X, y, 1), xt)

    out = M.bias_variance(fit_predict, f, np.linspace(0, 3, 10), sample, n_rep=20, noise_std=0.1)
    assert out["preds"].shape == (20, 10) and out["bias2"] > 0 and out["variance"] > 0
