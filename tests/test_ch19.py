"""Tests rapides du module homl.ch19_renforcement (chapitre 19), sur CPU."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from homl import ch19_renforcement as R

torch.set_num_threads(2)  # machine partagée : petits tenseurs, peu de threads suffisent


def test_compute_returns_matches_book_example():
    out = R.compute_returns([10, 0, -50], discount_factor=0.8)
    assert torch.allclose(out, torch.tensor([-22.0, -40.0, -50.0]))
    # gamma = 0 : le rendement est la récompense immédiate
    assert torch.allclose(R.compute_returns([1, 2, 3], 0.0), torch.tensor([1.0, 2.0, 3.0]))


def test_book_mdp_is_stochastic():
    T, Rw, mask = R.book_mdp()
    assert np.allclose(T.sum(axis=2)[mask], 1.0)
    assert mask.sum() == 6
    assert T[2, 1, 0] == 0.8 and Rw[2, 1, 0] == 40


def test_q_value_iteration_matches_book():
    T, Rw, mask = R.book_mdp()
    Q = R.q_value_iteration(T, Rw, mask, gamma=0.90, n_iter=50)[-1]
    assert np.allclose(Q[0], [18.9189, 17.0270, 13.6216], atol=1e-3)
    assert np.isclose(Q[2, 1], 50.1337, atol=1e-3)
    assert list(R.greedy_policy(Q)) == [0, 0, 1]
    # gamma = 0,95 : en s1, il vaut mieux traverser le feu
    Q95 = R.q_value_iteration(T, Rw, mask, gamma=0.95, n_iter=200)[-1]
    assert list(R.greedy_policy(Q95)) == [0, 2, 1]


def test_value_iteration_agrees_with_q_iteration_and_bellman():
    T, Rw, mask = R.book_mdp()
    V = R.value_iteration(T, Rw, mask, 0.9, 200)[-1]
    Q = R.q_value_iteration(T, Rw, mask, 0.9, 200)[-1]
    assert np.allclose(V, Q.max(axis=1))
    # la valeur de la politique optimale (évaluation exacte) coïncide avec V*
    pi = np.zeros((3, 3))
    pi[np.arange(3), R.greedy_policy(Q)] = 1
    assert np.allclose(R.policy_evaluation(T, Rw, pi, 0.9), V, atol=1e-6)


def test_q_learning_converges_on_book_mdp():
    T, Rw, mask = R.book_mdp()
    Qstar = R.q_value_iteration(T, Rw, mask, 0.9, 100)[-1]
    hist, N = R.q_learning(T, Rw, mask, 0.9, n_iter=10_000, seed=42)
    assert list(R.greedy_policy(hist[-1])) == [0, 0, 1]
    assert np.abs(hist[-1][mask] - Qstar[mask]).max() < 6
    assert N[mask].min() > 100 and N[~mask].sum() == 0


def test_td_learning_estimates_random_policy_value():
    T, Rw, mask = R.book_mdp()
    pi = mask / mask.sum(axis=1, keepdims=True)
    V_true = R.policy_evaluation(T, Rw, pi, 0.9)
    V = R.td_learning(T, Rw, pi, 0.9, n_iter=20_000, alpha0=0.05, decay=0.001, seed=0)[-1]
    assert np.abs(V - V_true).max() < 4


def test_markov_chain_reaches_terminal_state():
    P = np.array([[0.7, 0.2, 0.0, 0.1], [0.0, 0.0, 0.9, 0.1], [0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]])
    states = R.simulate_markov_chain(P, 0, 200, seed=0)
    assert states[-1] == 3


def test_tabular_q_learning_solves_cliff_walking():
    env = gym.make("CliffWalking-v1")
    Q, totals, lengths = R.tabular_q_learning(env, n_episodes=300, alpha=0.5, gamma=1.0,
                                              eps_start=0.1, eps_end=0.1, seed=0,
                                              max_steps=500)
    # politique gloutonne finale : le chemin le long de la falaise (13 pas, -13)
    s, _ = env.reset(seed=0)
    total = 0
    for _ in range(100):
        s, r, done, trunc, _ = env.step(int(Q[s].argmax()))
        total += r
        if done:
            break
    assert total == -13


def test_sumtree_and_prioritized_sampling():
    tree = R.SumTree(5)
    for i, p in enumerate([1.0, 2.0, 3.0, 4.0, 0.0]):
        tree.update(i, p)
    assert np.isclose(tree.total, 10.0)
    assert tree.find(0.5) == 0 and tree.find(1.5) == 1 and tree.find(9.9) == 3
    buf = R.PrioritizedReplayBuffer(100, obs_dim=2, zeta=1.0, eps=0.0)
    for i in range(10):
        buf.append(np.zeros(2), 0, 0.0, np.zeros(2), False)
    buf.update_priorities(np.arange(10), np.r_[np.full(9, 1e-6), 100.0])
    rng = np.random.default_rng(0)
    idx, batch, w = buf.sample(32, rng, beta=1.0)
    assert (idx == 9).mean() > 0.9
    assert len(batch) == 6 and w.max() == 1.0
    # l'expérience surreprésentée a le plus petit poids
    assert w[idx == 9].max() <= w.min() + 1e-6


def test_replay_buffer_is_circular():
    buf = R.ReplayBuffer(3, obs_dim=1)
    for i in range(5):
        buf.append(np.array([i]), i % 2, float(i), np.array([i + 1]), False)
    assert len(buf) == 3
    assert sorted(buf.rewards.tolist()) == [2.0, 3.0, 4.0]


def test_dueling_network_advantage_of_best_action_is_zero():
    torch.manual_seed(0)
    net = R.QNetwork(4, 3, (16, 16), dueling=True)
    x = torch.randn(5, 4)
    z = torch.relu(net.body(x))
    V = net.value_head(z).squeeze(1)
    assert torch.allclose(net(x).max(dim=1).values, V, atol=1e-6)


def test_double_dqn_targets():
    class Fixed(torch.nn.Module):
        def __init__(self, q):
            super().__init__()
            self.q = torch.tensor(q)

        def forward(self, x):
            return self.q.expand(len(x), -1)

    online, target = Fixed([[1.0, 5.0]]), Fixed([[3.0, 2.0]])
    r, s2, d = torch.tensor([1.0, 1.0]), torch.zeros(2, 4), torch.tensor([False, True])
    y = R.dqn_targets(online, target, r, s2, d, gamma=0.5)
    assert torch.allclose(y, torch.tensor([1 + 0.5 * 3.0, 1.0]))
    y2 = R.dqn_targets(online, target, r, s2, d, gamma=0.5, double=True)
    assert torch.allclose(y2, torch.tensor([1 + 0.5 * 2.0, 1.0]))


def test_compute_gae_special_cases():
    rng = np.random.default_rng(0)
    r = rng.standard_normal((6, 2)).astype(np.float32)
    v = rng.standard_normal((6, 2)).astype(np.float32)
    d = np.zeros((6, 2), dtype=np.float32)
    d[2, 0] = 1
    last = rng.standard_normal(2).astype(np.float32)
    adv0, _ = R.compute_gae(r, v, d, last, gamma=0.9, lam=0.0)
    next_v = np.vstack([v[1:], last[None]])
    assert np.allclose(adv0, r + 0.9 * next_v * (1 - d) - v, atol=1e-6)
    adv1, tgt1 = R.compute_gae(r, v, d, last, gamma=0.9, lam=1.0)
    # lam = 1 : cible = rendement Monte-Carlo (amorcé en fin de déroulé), coupé à l'épisode
    G = last.copy()
    for t in reversed(range(6)):
        G = r[t] + 0.9 * G * (1 - d[t])
        assert np.allclose(tgt1[t], G, atol=1e-5)


def test_genetic_algorithm_improves_quadratic():
    target = np.array([1.0, -2.0, 0.5])
    fitness = lambda th: -np.sum((th - target) ** 2)
    rng = np.random.default_rng(0)
    best, hist = R.genetic_algorithm(fitness, rng.normal(0, 3, (50, 3)), n_generations=15,
                                     n_survivors=10, sigma=0.3, seed=0)
    assert hist["best"][-1] > hist["best"][0]
    assert np.abs(best - target).max() < 0.5


def test_vacuum_dust_and_linear_policy():
    assert R.vacuum_dust(0.0, 1.0, n_runs=4) == pytest.approx(1 / 400)  # ne bouge jamais
    assert R.vacuum_dust(0.8, 1.5, n_runs=4) > 0.1
    env = gym.make("CartPole-v1")
    # la politique linéaire qui ne regarde que l'angle est la politique codée à la main
    pol = R.linear_policy([0, 0, 1, 0, 0])
    obs = np.array([0.0, 0.0, 0.02, 0.0])
    assert pol(obs) == R.basic_policy(obs) == 1
    totals = R.evaluate_policy(env, R.basic_policy, n_episodes=20)
    assert 20 < totals.mean() < 70


def test_reinforce_runs_and_returns_totals():
    env = gym.make("CartPole-v1", max_episode_steps=200)
    torch.manual_seed(0)
    model = R.PolicyNetwork()
    opt = torch.optim.NAdam(model.parameters(), lr=0.06)
    totals = R.train_reinforce(model, opt, env, n_episodes=5, discount_factor=0.95)
    assert len(totals) == 5 and all(t >= 1 for t in totals)


def test_ppo_short_run_cartpole():
    envs = R.make_vec_env("CartPole-v1", 4, seed=0)
    agent, hist = R.train_ppo(envs, total_steps=4 * 64 * 3, n_steps=64, n_epochs=2,
                              batch_size=64)
    assert len(hist["clip_frac"]) == 3 and hist["total_steps"] == 768
    a = agent.act(np.zeros((3, 4), dtype=np.float32))
    assert a.shape == (3,)
    envs.close()


def test_mcts_nim_finds_winning_move():
    # 10 bâtonnets : il faut en prendre 2 pour laisser un multiple de 4 à l'adversaire
    visits, winrate = R.mcts_nim(10, n_simulations=3000, seed=0)
    assert max(visits, key=visits.get) == 2
    assert winrate[2] > 0.8


def test_moving_average():
    assert np.allclose(R.moving_average([1, 2, 3, 4], 2), [1, 1.5, 2.5, 3.5])
