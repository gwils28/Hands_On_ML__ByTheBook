"""Tests rapides des implémentations du chapitre 3 (comparaison avec Scikit-Learn)."""

import numpy as np
import pytest
from sklearn import metrics
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.svm import LinearSVC

from homl import ch03_classification as c3


@pytest.fixture
def binary_data():
    rng = np.random.RandomState(0)
    y = rng.rand(500) < 0.2
    scores = rng.randn(500) + 1.5 * y
    scores[:50] = np.round(scores[:50])  # quelques égalités
    return y, scores


def test_counts_and_metrics(binary_data):
    y, s = binary_data
    pred = s > 0.5
    tn, fp, fn, tp = c3.binary_counts(y, pred)
    assert [[tn, fp], [fn, tp]] == metrics.confusion_matrix(y, pred).tolist()
    assert c3.accuracy(y, pred) == pytest.approx(metrics.accuracy_score(y, pred))
    assert c3.precision(y, pred) == pytest.approx(metrics.precision_score(y, pred))
    assert c3.recall(y, pred) == pytest.approx(metrics.recall_score(y, pred))
    assert c3.f1(y, pred) == pytest.approx(metrics.f1_score(y, pred))
    assert c3.fbeta(y, pred, 2) == pytest.approx(metrics.fbeta_score(y, pred, beta=2))


def test_confusion_multiclass_and_weights():
    rng = np.random.RandomState(1)
    yt = rng.randint(0, 4, 200).astype(str)
    yp = rng.randint(0, 4, 200).astype(str)
    w = (yt != yp).astype(float)
    assert np.array_equal(c3.confusion_matrix_np(yt, yp), metrics.confusion_matrix(yt, yp))
    assert np.allclose(c3.confusion_matrix_np(yt, yp, sample_weight=w),
                       metrics.confusion_matrix(yt, yp, sample_weight=w))
    cm = c3.confusion_matrix_np(yt, yp)
    for by in ("true", "pred", "all"):
        assert np.allclose(c3.normalize_confusion(cm, by),
                           metrics.confusion_matrix(yt, yp, normalize=by))


def test_curves(binary_data):
    y, s = binary_data
    p, r, t = c3.pr_curve(y, s)
    p2, r2, t2 = metrics.precision_recall_curve(y, s)
    assert np.allclose(p, p2) and np.allclose(r, r2) and np.allclose(t, t2)
    fpr, tpr, th = c3.roc_curve_np(y, s)
    fpr2, tpr2, th2 = metrics.roc_curve(y, s, drop_intermediate=False)
    assert np.allclose(fpr, fpr2) and np.allclose(tpr, tpr2) and np.allclose(th[1:], th2[1:])
    auc = metrics.roc_auc_score(y, s)
    assert c3.auc_trapz(fpr, tpr) == pytest.approx(auc)
    assert c3.auc_rank(y, s) == pytest.approx(auc)
    assert c3.average_precision_np(y, s) == pytest.approx(metrics.average_precision_score(y, s))


def test_cross_val_accuracy():
    from sklearn.model_selection import cross_val_score

    X, y = load_digits(return_X_y=True)
    X, y = X[:400], y[:400]
    model = LogisticRegression(max_iter=300)
    assert np.allclose(c3.cross_val_accuracy(model, X, y, 3),
                       cross_val_score(model, X, y, cv=3, scoring="accuracy"))


def test_ovr_ovo_match_sklearn():
    X, y = load_digits(return_X_y=True)
    X, y = X[:500] / 16, y[:500]
    base = LinearSVC(C=0.1, max_iter=5000)
    ovr, sk_ovr = c3.OneVsRest(base).fit(X, y), OneVsRestClassifier(base).fit(X, y)
    assert np.allclose(ovr.decision_function(X), sk_ovr.decision_function(X))
    ovo, sk_ovo = c3.OneVsOne(base).fit(X, y), OneVsOneClassifier(base).fit(X, y)
    assert len(ovo.estimators_) == 45
    assert np.allclose(ovo.decision_function(X), sk_ovo.decision_function(X))
    assert np.array_equal(ovo.predict(X), sk_ovo.predict(X))


def test_shifts():
    from scipy.ndimage import shift

    rng = np.random.RandomState(2)
    X = rng.randint(0, 256, (3, 784)).astype(float)
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1), (2, -3)]:
        ref = shift(X[0].reshape(28, 28), [dy, dx], cval=0, order=0).reshape(-1)
        assert np.array_equal(c3.shift_image(X[0], dx, dy), ref)
        assert np.array_equal(c3.shift_images(X, dx, dy)[0], ref)
    Xa, ya = c3.augment_with_shifts(X, np.arange(3))
    assert Xa.shape == (15, 784) and list(ya[:6]) == [0, 1, 2, 0, 1, 2]


def test_mosaic_shape():
    assert c3.mosaic(np.zeros((5, 784)), ncols=3).shape == (2 * 29 - 1, 3 * 29 - 1)
