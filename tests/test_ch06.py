"""Tests rapides du module homl.ch06_ensembles (chapitre 6)."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_moons
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from homl import ch06_ensembles as E


@pytest.fixture
def moons():
    X, y = make_moons(n_samples=300, noise=0.3, random_state=42)
    return X, y


def test_majority_accuracy_book_values():
    # 1 000 lancers d'une pièce à 51 % : majorité de faces dans environ 73 à 75 % des cas
    assert 0.72 < E.majority_accuracy(1000, 0.51) < 0.76
    assert E.majority_accuracy(10000, 0.51) > 0.97
    assert E.majority_accuracy(1, 0.7) == pytest.approx(0.7)
    # nombre pair : l'égalité compte pour moitié, donc 2 votants = 1 votant
    assert E.majority_accuracy(2, 0.7) == pytest.approx(0.7)


def test_correlated_votes_marginal_and_extremes():
    v = E.correlated_votes(20000, 5, 0.6, 0.3, rng=0)
    assert np.allclose(v.mean(axis=0), 0.6, atol=0.02)
    clones = E.correlated_votes(1000, 4, 0.6, 1.0, rng=0)
    assert np.all(clones == clones[:, :1])


def test_hard_and_soft_vote():
    preds = np.array([[0, 1, 1], [1, 1, 0], [1, 0, 0]])
    assert list(E.hard_vote(preds)) == [1, 1, 0]
    probas = np.array([[[0.9, 0.1]], [[0.4, 0.6]], [[0.4, 0.6]]])
    idx, mean = E.soft_vote(probas)
    assert idx[0] == 0 and np.allclose(mean, [[17 / 30, 13 / 30]])


def test_oob_fraction_limit():
    assert E.oob_fraction(10**6) == pytest.approx(np.exp(-1), rel=1e-4)
    rng = np.random.default_rng(0)
    m = 5000
    idx = E.bootstrap_indices(m, rng=rng)
    assert abs(1 - len(np.unique(idx)) / m - np.exp(-1)) < 0.02
    assert len(np.unique(E.bootstrap_indices(m, 100, replace=False, rng=rng))) == 100


def test_simple_bagging_oob_and_patches(moons):
    X, y = moons
    bag = E.SimpleBagging(DecisionTreeClassifier(), n_estimators=60, oob_score=True,
                          random_state=0).fit(X, y)
    assert 0.8 < bag.oob_score_ < 0.95
    assert bag.oob_decision_function_.shape == (len(X), 2)
    assert bag.score(X, y) > 0.95
    sub = E.SimpleBagging(DecisionTreeClassifier(), n_estimators=5, max_features=1,
                          random_state=0).fit(X, y)
    assert all(len(c) == 1 for c in sub.features_)
    paste = E.SimpleBagging(DecisionTreeClassifier(), n_estimators=3, max_samples=50,
                            bootstrap=False, random_state=0).fit(X, y)
    assert all(len(np.unique(r)) == 50 for r in paste.samples_)


def test_mdi_matches_sklearn():
    X, y = make_classification(n_samples=300, n_features=6, n_informative=3, random_state=0)
    rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    assert np.allclose(E.mdi_importances(rf.estimators_), rf.feature_importances_)


def test_adaboost_matches_sklearn(moons):
    X, y = moons
    for lr in (1.0, 0.5):
        mine = E.AdaBoostSAMME(DecisionTreeClassifier(max_depth=1), n_estimators=20,
                               learning_rate=lr, random_state=42).fit(X, y)
        sk = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=20,
                                learning_rate=lr, random_state=42).fit(X, y)
        assert np.allclose(mine.estimator_weights_, sk.estimator_weights_[:len(mine.estimators_)])
        assert np.allclose(mine.estimator_errors_, sk.estimator_errors_[:len(mine.estimators_)])
        assert np.mean(mine.predict(X) == sk.predict(X)) == 1.0
    staged = list(mine.staged_predict(X))
    assert len(staged) == len(mine.estimators_)
    assert np.allclose(mine.sample_weights_[0], 1 / len(X))


def test_adaboost_multiclass():
    X, y = make_classification(n_samples=300, n_classes=3, n_informative=4, random_state=1)
    mine = E.AdaBoostSAMME(DecisionTreeClassifier(max_depth=2), n_estimators=15,
                           random_state=0).fit(X, y)
    sk = AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=15,
                            random_state=0).fit(X, y)
    assert np.mean(mine.predict(X) == sk.predict(X)) == 1.0


def test_gradient_boosting_matches_sklearn():
    rng = np.random.default_rng(42)
    X = rng.random((200, 1)) - 0.5
    y = 3 * X[:, 0] ** 2 + 0.05 * rng.standard_normal(200)
    mine = E.GradientBoostingScratch(n_estimators=30, learning_rate=0.1, max_depth=2,
                                     random_state=42).fit(X, y)
    sk = GradientBoostingRegressor(n_estimators=30, learning_rate=0.1, max_depth=2,
                                   random_state=42).fit(X, y)
    assert np.allclose(mine.predict(X), sk.predict(X))
    staged = list(mine.staged_predict(X))
    assert len(staged) == 31 and np.allclose(staged[-1], mine.predict(X))
    assert mine.train_loss_[-1] < mine.train_loss_[0]


def test_gradient_boosting_absolute_loss_is_robust():
    rng = np.random.default_rng(0)
    X = rng.random((300, 1))
    y = 2 * X[:, 0]
    y_out = y.copy()
    y_out[:15] += 30  # 5 % de valeurs aberrantes
    sq = E.GradientBoostingScratch(50, 0.2, 2, loss="squared").fit(X, y_out)
    ab = E.GradientBoostingScratch(50, 0.2, 2, loss="absolute").fit(X, y_out)
    clean = np.arange(15, 300)
    err_sq = np.median(np.abs(sq.predict(X)[clean] - y[clean]))
    err_ab = np.median(np.abs(ab.predict(X)[clean] - y[clean]))
    assert err_ab < err_sq


def test_quantile_bins():
    x = np.arange(10.0)
    t = E.quantile_bins(x, max_bins=255)
    assert len(t) == 9 and np.all(E.apply_bins(x, t) == np.arange(10))
    rng = np.random.default_rng(0)
    x = rng.standard_normal(10000)
    t = E.quantile_bins(x, max_bins=16)
    counts = np.bincount(E.apply_bins(x, t))
    assert len(counts) == 16 and counts.min() > 500


def test_blending_features_shapes(moons):
    X, y = moons
    Z = E.blending_features([LogisticRegression(), DecisionTreeClassifier(max_depth=3)], X, y,
                            cv=3)
    assert Z.shape == (len(X), 2) and np.all((Z >= 0) & (Z <= 1))
    # même jeu que StackingClassifier (passthrough=False, cv fixé)
    st = StackingClassifier([("lr", LogisticRegression())], cv=3).fit(X, y)
    Z1 = E.blending_features([LogisticRegression()], X, y, cv=3)
    assert np.allclose(st.final_estimator_.coef_.shape, (1, Z1.shape[1]))
