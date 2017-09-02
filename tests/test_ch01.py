"""Tests rapides du module homl.ch01_paysage."""

import numpy as np
import pytest

from homl import ch01_paysage as P


def test_toy_emails_shapes_and_ratio():
    texts, y = P.make_toy_emails(2000, rng=0, spam_ratio=0.3)
    assert len(texts) == len(y) == 2000
    assert set(np.unique(y)) == {0, 1}
    assert abs(y.mean() - 0.3) < 0.04


def test_toy_emails_drift_replaces_spam_words():
    texts, y = P.make_toy_emails(500, rng=1, spam_ratio=1.0, drift=1.0)
    tokens = " ".join(texts).split()
    assert "4U" not in tokens and "gratuit" not in tokens
    assert "ForU" in tokens


def test_rule_based_filter_detects_obvious_spam():
    f = P.RuleBasedSpamFilter(threshold=2)
    assert f.predict(["gratuit offre pour vous", "réunion demain merci"]).tolist() == [1, 0]
    f.add_patterns("ForU")
    assert f.predict(["ForU ForU bonjour"]).tolist() == [1]


def test_normal_equation_matches_sklearn():
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2))
    y = 1.5 + X @ np.array([2.0, -1.0]) + 0.1 * rng.normal(size=50)
    theta = P.fit_linear_normal_equation(X, y)
    lr = LinearRegression().fit(X, y)
    assert np.allclose(theta, np.r_[lr.intercept_, lr.coef_])
    assert P.mse(theta, X, y) < 0.02


def test_gradient_descent_converges_to_normal_equation():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 1))
    y = 3 - 2 * X[:, 0] + 0.2 * rng.normal(size=100)
    theta_gd, hist = P.fit_linear_gradient_descent(X, y, eta=0.1, n_iter=500)
    assert np.allclose(theta_gd, P.fit_linear_normal_equation(X, y), atol=1e-4)
    assert hist[-1] <= hist[0]


def test_knn_regress_and_classify_match_sklearn():
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 2))
    y = X[:, 0] + rng.normal(size=40)
    Xn = rng.normal(size=(10, 2))
    assert np.allclose(P.knn_regress(X, y, Xn, k=3),
                       KNeighborsRegressor(n_neighbors=3).fit(X, y).predict(Xn))
    yc = (X[:, 1] > 0).astype(int)
    assert np.array_equal(P.knn_classify(X, yc, Xn, k=3),
                          KNeighborsClassifier(n_neighbors=3).fit(X, yc).predict(Xn))


def test_online_mean_tracks_constant_and_step():
    stream = np.r_[np.zeros(200), np.ones(200)]
    fast = P.online_mean(stream, 0.2)
    slow = P.online_mean(stream, 0.01)
    assert fast[-1] > 0.99 and slow[-1] < 0.9


def test_q_learning_finds_the_goal():
    env = P.GridWorld()
    Q, returns = P.q_learning(env, n_episodes=400, rng=0)
    path = P.greedy_rollout(env, Q)
    assert path[-1] == env.goal
    assert returns[-50:].mean() > returns[:50].mean()


def test_association_rules_finds_planted_rule():
    rng = np.random.default_rng(0)
    baskets = []
    for _ in range(500):
        b = set(rng.choice(["pain", "lait", "eau", "pommes"], size=2, replace=False))
        if rng.random() < 0.3:
            b |= {"sauce", "chips", "steak"}
        baskets.append(b)
    rules = P.association_rules(baskets, min_support=0.1, min_confidence=0.8)
    assert any(r["si"] == ("chips", "sauce") and r["alors"] == "steak" for r in rules)
    assert all(r["lift"] > 1 for r in rules[:3])


def test_cluster_then_label_recovers_blobs():
    from sklearn.datasets import make_blobs

    X, y = make_blobs(300, centers=3, cluster_std=0.6, random_state=0)
    labeled = np.array([np.flatnonzero(y == c)[0] for c in range(3)])
    y_hat = P.cluster_then_label(X, labeled, y[labeled], n_clusters=3)
    assert (y_hat == y).mean() > 0.95


def test_biased_poll_is_biased_but_random_poll_is_not():
    income, vote = P.make_population(200_000, rng=0)
    truth = vote.mean()
    est, n_resp = P.biased_poll(income, vote, 20_000, rng=1)
    assert est > truth + 0.07 and n_resp > 3000
    rng = np.random.default_rng(2)
    assert abs(vote[rng.choice(len(vote), 5000, replace=False)].mean() - truth) < 0.03


@pytest.mark.parametrize("learner", [
    lambda Xtr, ytr, Xte: np.zeros(len(Xte), dtype=int),
    lambda Xtr, ytr, Xte: P.knn_classify(Xtr, ytr, Xte, k=1),
])
def test_no_free_lunch_average_is_one_half(learner):
    mean, accs = P.nfl_off_training_accuracy(learner, n_bits=3)
    assert len(accs) == 256
    assert mean == pytest.approx(0.5)
