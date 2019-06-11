"""Tests rapides du module homl.ch07_dimension (chapitre 7)."""

import numpy as np
import pytest
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, LocallyLinearEmbedding, trustworthiness
from sklearn.random_projection import johnson_lindenstrauss_min_dim

from homl import ch07_dimension as D
from threadpoolctl import threadpool_limits


@pytest.fixture(autouse=True)
def _few_threads():
    with threadpool_limits(limits=4):
        yield


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((300, 3)) @ np.diag([5.0, 2.0, 0.5])
    R, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    return np.c_[A, 0.05 * rng.standard_normal((300, 3))] @ R + 3.0


def test_frac_near_border_values():
    assert D.frac_near_border(2) == pytest.approx(0.003996, rel=1e-3)
    assert D.frac_near_border(10_000) > 0.99999999


def test_mean_random_distance_grows_like_sqrt_dim():
    m, _ = D.mean_random_distance(10_000, n_pairs=200, rng=0)
    assert m == pytest.approx(np.sqrt(10_000 / 6), rel=0.01)
    m2, _ = D.mean_random_distance(2, n_pairs=20_000, rng=0)
    assert m2 == pytest.approx(0.5214, abs=0.01)


def test_nn_contrast_decreases_with_dim():
    rng = np.random.default_rng(0)
    c2 = D.nn_contrast(rng.random((500, 2)), n_queries=50, rng=1)
    c200 = D.nn_contrast(rng.random((500, 200)), n_queries=50, rng=1)
    assert c200 < c2 / 10


def test_pca_matches_sklearn(data):
    mine = D.PCASVD(3).fit(data)
    sk = PCA(3, svd_solver="full").fit(data)
    assert np.allclose(mine.explained_variance_ratio_, sk.explained_variance_ratio_)
    assert np.allclose(mine.explained_variance_, sk.explained_variance_)
    assert np.allclose(np.abs(mine.components_), np.abs(sk.components_), atol=1e-8)
    Z1, Z2 = mine.transform(data), sk.transform(data)
    assert np.allclose(np.abs(Z1), np.abs(Z2), atol=1e-8)


def test_pca_float_threshold_and_reconstruction(data):
    p = D.PCASVD(0.95).fit(data)
    sk = PCA(0.95, svd_solver="full").fit(data)
    assert p.n_components_ == sk.n_components_
    full = D.PCASVD().fit(data)
    assert np.allclose(full.inverse_transform(full.transform(data)), data)
    err = D.reconstruction_mse(data, p.inverse_transform(p.transform(data)))
    lost = (1 - p.explained_variance_ratio_.sum()) * np.var(data, axis=0, ddof=1).sum()
    assert err == pytest.approx(lost * (len(data) - 1) / len(data), rel=1e-6)


def test_pca_eigh_equals_svd(data):
    comps, vals = D.pca_eigh(data, 3)
    p = D.PCASVD(3).fit(data)
    assert np.allclose(comps, p.components_, atol=1e-8)
    assert np.allclose(vals, p.explained_variance_)
    assert np.allclose(D.principal_angles_cos(comps, p.components_), 1)


def test_randomized_pca_close_to_exact():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 20)) @ rng.standard_normal((20, 200))
    X += 0.01 * rng.standard_normal(X.shape)
    comps, s, _ = D.randomized_pca(X, 5, rng=0)
    exact = D.PCASVD(5).fit(X)
    assert np.allclose(s, exact.singular_values_, rtol=1e-3)
    assert np.all(D.principal_angles_cos(comps, exact.components_) > 0.999)


def test_jl_min_dim_matches_sklearn():
    assert D.jl_min_dim(5000, 0.1) == johnson_lindenstrauss_min_dim(5000, eps=0.1) == 7300
    assert np.all(D.jl_min_dim([100, 10_000], 0.2)
                  == johnson_lindenstrauss_min_dim([100, 10_000], eps=0.2))


@pytest.mark.parametrize("kind", ["gauss", "sparse"])
def test_random_projection_preserves_distances(kind):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 3000))
    d = 1500
    P = (D.gaussian_projection_matrix(d, 3000, rng=1) if kind == "gauss"
         else D.sparse_projection_matrix(d, 3000, rng=1))
    r = D.squared_distance_ratios(X, X @ P.T, n_pairs=500, rng=2)
    assert abs(r.mean() - 1) < 0.02 and np.all(np.abs(r - 1) < 0.25)


def test_sparse_matrix_density():
    P = D.sparse_projection_matrix(200, 10_000, rng=0)
    assert np.mean(P != 0) == pytest.approx(0.01, rel=0.05)
    assert np.var(P) == pytest.approx(1 / 200, rel=0.05)


def test_lle_weights_reconstruct_plane():
    rng = np.random.default_rng(0)
    X = np.c_[rng.random((150, 2)), np.zeros(150)]
    W, nbrs = D.lle_weights(X, k=6)
    assert np.allclose(W.sum(1), 1)
    assert np.all((W != 0).sum(1) <= 6)
    err = np.abs(X - W @ X).max(axis=1)
    assert np.median(err) < 1e-3  # combinaison affine quasi exacte (à la régularisation près)


def test_lle_matches_sklearn_standard_lle():
    X, _ = make_swiss_roll(n_samples=400, noise=0.0, random_state=0)
    Z = D.SimpleLLE(2, n_neighbors=12).fit_transform(X)
    Zs = LocallyLinearEmbedding(n_components=2, n_neighbors=12, eigen_solver="dense",
                                random_state=0).fit_transform(X)
    _, disp = D.procrustes_align(Zs, Z)
    assert disp < 1e-6


def test_classical_mds_recovers_configuration():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((50, 2))
    Z = D.classical_mds(D.pairwise_distances_np(A), 2)
    _, disp = D.procrustes_align(A, Z)
    assert disp < 1e-10


def test_simple_isomap_matches_sklearn():
    X, _ = make_swiss_roll(n_samples=400, noise=0.0, random_state=1)
    mine = D.simple_isomap(X, k=10, d=2)
    sk = Isomap(n_neighbors=10, n_components=2).fit_transform(X)
    _, disp = D.procrustes_align(sk, mine)
    assert disp < 0.02


def test_trustworthiness_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 5))
    Z = X[:, :2] + 0.1 * rng.standard_normal((120, 2))
    assert D.trustworthiness_np(X, Z, 5) == pytest.approx(trustworthiness(X, Z, n_neighbors=5))
