"""Tests rapides du module homl.ch05_arbres (chapitre 5)."""

import numpy as np
import pytest
from sklearn.datasets import load_iris, make_moons
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from homl import ch05_arbres as T


@pytest.fixture(scope="module")
def iris2():
    iris = load_iris()
    return iris.data[:, 2:], iris.target


@pytest.fixture(scope="module")
def moons():
    return make_moons(n_samples=300, noise=0.25, random_state=0)


@pytest.fixture(scope="module")
def quad():
    rng = np.random.default_rng(42)
    X = rng.random((200, 1)) - 0.5
    return X, X[:, 0] ** 2 + 0.025 * rng.standard_normal(200)


def test_gini_and_entropy_values():
    # nœud gauche de profondeur 2 de l'arbre des iris : [0, 49, 5]
    assert T.gini([0, 49, 5]) == pytest.approx(0.168, abs=1e-3)
    assert T.entropy([0, 49, 5]) == pytest.approx(0.445, abs=1e-3)
    assert T.gini([10, 0]) == 0 and T.entropy([10, 0]) == 0
    assert T.gini([1, 1]) == pytest.approx(0.5) and T.entropy([1, 1]) == pytest.approx(1.0)
    assert np.allclose(T.gini(np.array([[1, 1], [2, 0]])), [0.5, 0.0])


def test_split_scan_matches_brute_force(moons):
    X, y = moons
    sc = T.split_scan(X[:, 0], y)
    for t, c in zip(sc.thresholds[::25], sc.cost[::25]):
        left = X[:, 0] <= t
        brute = (left.sum() * T.gini(np.bincount(y[left], minlength=2))
                 + (~left).sum() * T.gini(np.bincount(y[~left], minlength=2))) / len(y)
        assert c == pytest.approx(brute)


def test_split_scan_regression(quad):
    X, y = quad
    sc = T.split_scan(X[:, 0], y, criterion="mse")
    t = sc.thresholds[np.argmin(sc.cost)]
    assert t == pytest.approx(DecisionTreeRegressor(max_depth=1).fit(X, y).tree_.threshold[0],
                              abs=1e-6)


def test_best_split_iris_root(iris2):
    X, y = iris2
    k, t, cost = T.best_split(X, y)
    assert k == 0 and t == pytest.approx(2.45) and cost == pytest.approx(1 / 3)


@pytest.mark.parametrize("kw", [{"max_depth": 2}, {"max_depth": 3}, {}])
def test_classifier_same_as_sklearn_iris(iris2, kw):
    X, y = iris2
    sk = DecisionTreeClassifier(random_state=42, **kw).fit(X, y)
    me = T.CARTClassifier(**kw).fit(X, y)
    assert T.same_structure(sk, me)
    assert np.allclose(sk.predict_proba(X), me.predict_proba(X))


@pytest.mark.parametrize("kw", [{}, {"min_samples_leaf": 5}, {"max_depth": 4, "criterion": "entropy"},
                                {"min_samples_split": 20}])
def test_classifier_same_as_sklearn_moons(moons, kw):
    X, y = moons
    sk = DecisionTreeClassifier(random_state=0, **kw).fit(X, y)
    me = T.CARTClassifier(**kw).fit(X, y)
    assert T.same_structure(sk, me)
    assert np.array_equal(sk.predict(X), me.predict(X))


@pytest.mark.parametrize("kw", [{"max_depth": 2}, {"min_samples_leaf": 10}, {}])
def test_regressor_same_as_sklearn(quad, kw):
    X, y = quad
    sk = DecisionTreeRegressor(random_state=0, **kw).fit(X, y)
    me = T.CARTRegressor(**kw).fit(X, y)
    assert T.same_structure(sk, me)
    assert np.allclose(sk.predict(X), me.predict(X))


def test_unconstrained_tree_fits_training_set(moons):
    X, y = moons
    me = T.CARTClassifier().fit(X, y)
    assert me.score(X, y) == 1.0
    assert me.get_n_leaves() == me.tree_.node_count // 2 + 1


def test_max_features_and_labels(moons):
    X, y = moons
    labels = np.array(["a", "b"])[y]
    me = T.CARTClassifier(max_depth=3, max_features=1, random_state=1).fit(X, labels)
    assert set(me.predict(X)) <= {"a", "b"} and me.get_depth() <= 3


def test_decision_path_and_rules(iris2):
    X, y = iris2
    sk = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X, y)
    assert T.decision_path(sk, [5, 1.5]) == [0, 2, 3]
    rules = T.export_rules(sk, ["L", "l"], ["s", "ve", "vi"])
    assert len(rules) == 3 and rules[0].startswith("SI L <= 2,45")


def test_draw_tree_runs(iris2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    X, y = iris2
    sk = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X, y)
    fig, ax = plt.subplots()
    T.draw_tree(sk, ax, highlight=[0, 2])
    T.draw_tree(T.CARTRegressor(max_depth=2).fit(X[:, :1], X[:, 1]), ax, compact=True)
    T.draw_splits(ax, sk, (0, 8), (0, 3))
    plt.close(fig)


def test_chi2_pruning_reduces_tree():
    X, y = make_moons(n_samples=500, noise=0.35, random_state=0)
    full = T.CARTClassifier().fit(X, y)
    pruned = T.prune_chi2(full, 0.05)
    assert pruned.get_n_leaves() < full.get_n_leaves()
    assert T.prune_chi2(full, 1.1).get_n_leaves() == full.get_n_leaves()
    assert T.chi2_pvalue([50, 0], [0, 50]) < 1e-10 and T.chi2_pvalue([5, 5], [5, 5]) == 1.0
    assert set(pruned.predict(X)) <= {0, 1}
