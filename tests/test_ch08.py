"""Tests rapides du module homl.ch08_non_supervise (chapitre 8)."""

import numpy as np
import pytest
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_samples
from sklearn.mixture import GaussianMixture
from scipy.stats import multivariate_normal

from homl import ch08_non_supervise as U


@pytest.fixture(scope="module")
def blobs():
    X, y = U.make_five_blobs(n_samples=600)
    return X, y


def test_sq_distances(blobs):
    X, _ = blobs
    C = X[:3]
    D = U.sq_distances(X, C)
    ref = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    assert np.allclose(D, ref)


def test_kmeans_inertia_decreases(blobs):
    X, _ = blobs
    res = U.kmeans_lloyd(X, 5, init="random", rng=0)
    assert np.all(np.diff(res["inertias"]) <= 1e-9)
    assert res["inertia"] == pytest.approx(U.inertia(X, res["centroids"]))


def test_kmeans_matches_sklearn(blobs):
    X, _ = blobs
    mine = U.kmeans(X, 5, n_init=10, rng=0)
    sk = KMeans(n_clusters=5, n_init=10, random_state=0).fit(X)
    assert mine["inertia"] == pytest.approx(sk.inertia_, rel=1e-4)


def test_kmeans_pp_probas(blobs):
    X, _ = blobs
    C, probas = U.kmeans_pp_init(X, 5, rng=1, return_probas=True)
    assert C.shape == (5, 2) and len(probas) == 4
    assert all(p.sum() == pytest.approx(1.0) for p in probas)
    # les centroïdes déjà choisis ont une probabilité nulle d'être retirés
    assert probas[0].min() == 0.0


def test_minibatch_close_to_kmeans(blobs):
    X, _ = blobs
    C, hist = U.minibatch_kmeans(X, 5, batch_size=50, n_steps=100, rng=0)
    full = U.kmeans(X, 5, n_init=5, rng=0)["inertia"]
    assert hist[-1] < 1.5 * full


def test_silhouette_matches_sklearn(blobs):
    X, _ = blobs
    labels = KMeans(n_clusters=4, n_init=3, random_state=0).fit_predict(X)
    assert np.allclose(U.silhouette_samples_np(X, labels), silhouette_samples(X, labels))


def test_gaussian_logpdf():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3))
    mu = np.array([0.1, -0.2, 0.3])
    A = rng.normal(size=(3, 3))
    S = A @ A.T + np.eye(3)
    assert np.allclose(U.gaussian_logpdf(X, mu, S), multivariate_normal(mu, S).logpdf(X))


def test_em_matches_sklearn():
    X, _ = U.make_gmm_data()
    gm = GaussianMixture(n_components=3, n_init=5, random_state=42).fit(X)
    res = U.gmm_em(X, 3, n_iter=300, tol=1e-8, init_means=gm.means_ + 0.3)
    assert res["final_log_likelihood"] == pytest.approx(gm.score(X), abs=1e-3)
    ll = np.array(res["log_likelihood"])
    assert np.all(np.diff(ll) >= -1e-9)  # EM ne fait jamais baisser la vraisemblance
    assert np.allclose(U.gmm_score_samples(X, gm.weights_, gm.means_, gm.covariances_),
                       gm.score_samples(X))


def test_gmm_n_params_matches_bic():
    X, _ = U.make_gmm_data()
    for cov in ["full", "tied", "diag", "spherical"]:
        gm = GaussianMixture(n_components=3, covariance_type=cov, random_state=0).fit(X)
        p = U.gmm_n_params(3, 2, cov)
        bic, aic = U.bic_aic(gm.score(X) * len(X), p, len(X))
        assert bic == pytest.approx(gm.bic(X)) and aic == pytest.approx(gm.aic(X))


def test_dbscan_matches_sklearn():
    X, _ = make_moons(n_samples=400, noise=0.05, random_state=42)
    for eps in (0.05, 0.2):
        labels, core = U.dbscan(X, eps=eps, min_samples=5)
        sk = DBSCAN(eps=eps, min_samples=5).fit(X)
        sk_core = np.zeros(len(X), bool)
        sk_core[sk.core_sample_indices_] = True
        assert np.array_equal(core, sk_core)
        assert np.array_equal(labels == -1, sk.labels_ == -1)
        # mêmes partitions des cœurs (à une renumérotation près)
        pairs = set(zip(labels[core], sk.labels_[core]))
        assert len(pairs) == len(set(labels[core])) == len(set(sk.labels_[core]))


def test_cluster_accuracy():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert U.cluster_accuracy(y, np.array([2, 2, 0, 0, 1, 1])) == 1.0
    assert U.cluster_accuracy(y, np.array([2, 2, 0, 1, 1, 1])) == pytest.approx(5 / 6)
