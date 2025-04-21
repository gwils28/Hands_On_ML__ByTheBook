"""Outils du chapitre 19 : apprentissage par renforcement.

Ce module regroupe les implémentations « à la main » utilisées dans les notebooks :

- recherche de politique : aspirateur aveugle (simulation jouet), recherche aléatoire,
  algorithme génétique, politiques linéaires pour CartPole ;
- gradients de politique : rendements actualisés, réseau de politique, REINFORCE
  (avec ou sans ligne de base) ;
- processus de décision markoviens : le MDP jouet du livre, chaînes de Markov, itération de
  valeur, itération de Q-valeur, évaluation exacte d'une politique, apprentissage TD,
  Q-learning (exploration aléatoire, epsilon-greedy ou par bonus de curiosité) ;
- Q-learning et SARSA tabulaires sur un environnement Gymnasium discret ;
- Deep Q-Learning : réseau de Q-valeurs (classique ou *dueling*), mémoire de rejeu
  circulaire, mémoire de rejeu prioritaire (arbre de sommes), boucle d'entraînement avec
  réseau cible et double DQN ;
- acteur-critique : version pas à pas du livre, estimation d'avantage généralisée (GAE),
  A2C et PPO sur environnements vectorisés (actions discrètes ou continues) ;
- recherche arborescente Monte-Carlo (MCTS) sur un petit jeu de Nim.

Toutes les fonctions sont documentées en français et testées dans ``tests/test_ch19.py``.
"""

import copy
import math
import time

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = nn = F = None


# ====================================================================== recherche de politique
def vacuum_dust(p, r, n_steps=300, size=20, n_runs=16, seed=0):
    """Fraction de la pièce nettoyée par un aspirateur aveugle en ``n_steps`` secondes.

    Politique stochastique à deux paramètres : à chaque seconde, le robot avance d'une case
    avec probabilité ``p``, sinon il pivote d'un angle tiré uniformément dans ``[-r, r]``
    (radians). S'il heurte un mur, il reste sur place et pivote de la même façon. La
    « poussière ramassée » est la proportion de cases (sur ``size`` x ``size``) visitées,
    moyennée sur ``n_runs`` simulations indépendantes.
    """
    rng = np.random.default_rng(seed)
    pos = np.full((n_runs, 2), size / 2.0)
    heading = rng.uniform(0, 2 * np.pi, n_runs)
    visited = np.zeros((n_runs, size, size), dtype=bool)
    runs = np.arange(n_runs)
    for _ in range(n_steps):
        cell = np.clip(pos.astype(int), 0, size - 1)
        visited[runs, cell[:, 0], cell[:, 1]] = True
        move = rng.random(n_runs) < p
        new = pos + np.c_[np.cos(heading), np.sin(heading)]
        inside = ((new >= 0) & (new < size)).all(axis=1)
        go = move & inside
        pos[go] = new[go]
        turn = ~go
        heading[turn] += rng.uniform(-r, r, turn.sum())
    cell = np.clip(pos.astype(int), 0, size - 1)
    visited[runs, cell[:, 0], cell[:, 1]] = True
    return visited.mean()


def vacuum_trajectory(p, r, n_steps=300, size=20, seed=0):
    """Trajectoire (``n_steps + 1``, 2) d'un aspirateur aveugle (mêmes règles que ``vacuum_dust``)."""
    rng = np.random.default_rng(seed)
    pos = np.array([size / 2.0, size / 2.0])
    heading = rng.uniform(0, 2 * np.pi)
    traj = [pos.copy()]
    for _ in range(n_steps):
        new = pos + np.array([np.cos(heading), np.sin(heading)])
        if rng.random() < p and (new >= 0).all() and (new < size).all():
            pos = new
        else:
            heading += rng.uniform(-r, r)
        traj.append(pos.copy())
    return np.array(traj)


def random_search(fitness, sample, n_iter, seed=0):
    """Recherche aléatoire : évalue ``n_iter`` paramètres tirés par ``sample(rng)``.

    Renvoie ``(params, scores)`` (tableaux NumPy) ; le meilleur est ``params[scores.argmax()]``.
    """
    rng = np.random.default_rng(seed)
    params = np.array([sample(rng) for _ in range(n_iter)])
    scores = np.array([fitness(theta) for theta in params])
    return params, scores


def genetic_algorithm(fitness, init_population, n_generations=10, n_survivors=20, sigma=0.5,
                      lucky=0, seed=0):
    """Algorithme génétique minimal (reproduction asexuée, mutation gaussienne).

    À chaque génération : on évalue toute la population, on garde les ``n_survivors``
    meilleurs (plus ``lucky`` individus tirés au hasard parmi les autres, pour préserver la
    diversité), puis chaque survivant engendre des enfants (copie + bruit gaussien d'écart
    type ``sigma``) jusqu'à reconstituer une population de même taille.

    Renvoie ``(best_params, history)`` où ``history`` contient, par génération, la liste des
    scores (``scores``), le meilleur et la moyenne, et la population (``populations``).
    """
    rng = np.random.default_rng(seed)
    pop = np.array(init_population, dtype=float)
    n = len(pop)
    history = {"best": [], "mean": [], "scores": [], "populations": []}
    best, best_score = None, -np.inf
    for _ in range(n_generations):
        scores = np.array([fitness(theta) for theta in pop])
        history["scores"].append(scores)
        history["populations"].append(pop.copy())
        history["best"].append(scores.max())
        history["mean"].append(scores.mean())
        if scores.max() > best_score:
            best, best_score = pop[scores.argmax()].copy(), scores.max()
        order = np.argsort(scores)[::-1]
        survivors = list(order[:n_survivors])
        if lucky:
            survivors += list(rng.choice(order[n_survivors:], size=lucky, replace=False))
        parents = pop[survivors]
        n_children = n - len(parents)
        idx = np.arange(n_children) % len(parents)
        children = parents[idx] + sigma * rng.standard_normal((n_children, pop.shape[1]))
        pop = np.vstack([parents, children])
    return best, history


def linear_policy(theta):
    """Politique déterministe linéaire pour CartPole : action 1 si ``w . obs + b > 0``.

    ``theta`` = 4 poids suivis d'un biais.
    """
    w, b = np.asarray(theta[:4]), theta[4]
    return lambda obs: int(obs @ w + b > 0)


def basic_policy(obs):
    """Politique codée à la main du livre : pousser du côté où penche le bâton."""
    return 0 if obs[2] < 0 else 1


def run_policy(env, policy, seed=None, record=False):
    """Joue un épisode complet avec ``policy(obs) -> action``.

    Renvoie la somme des récompenses ; avec ``record=True`` renvoie aussi le tableau des
    observations successives (forme ``(T + 1, dim_obs)``).
    """
    obs, _ = env.reset(seed=seed)
    total, observations = 0.0, [obs]
    while True:
        obs, reward, done, truncated, _ = env.step(policy(obs))
        total += reward
        if record:
            observations.append(obs)
        if done or truncated:
            return (total, np.array(observations)) if record else total


def evaluate_policy(env, policy, n_episodes=100, seed0=0):
    """Récompenses totales de ``n_episodes`` épisodes (graines ``seed0``, ``seed0 + 1``...)."""
    return np.array([run_policy(env, policy, seed=seed0 + k) for k in range(n_episodes)])


# ======================================================================= gradients de politique
def compute_returns(rewards, discount_factor):
    """Rendements actualisés : ``G_t = r_t + gamma r_{t+1} + gamma^2 r_{t+2} + ...``.

    Calcul de droite à gauche (``G_t = r_t + gamma G_{t+1}``), en O(T). Renvoie un tenseur
    ``float32``.
    """
    returns = np.array(rewards, dtype=np.float64)
    for step in range(len(returns) - 1, 0, -1):
        returns[step - 1] += returns[step] * discount_factor
    return torch.tensor(returns, dtype=torch.float32)


def mlp(n_inputs, hidden, n_outputs, activation=None):
    """Petit perceptron multicouche ``n_inputs -> hidden... -> n_outputs`` (ReLU par défaut)."""
    activation = activation or nn.ReLU
    layers, d = [], n_inputs
    for h in hidden:
        layers += [nn.Linear(d, h), activation()]
        d = h
    layers.append(nn.Linear(d, n_outputs))
    return nn.Sequential(*layers)


class PolicyNetwork(nn.Module):
    """Réseau de politique : observation -> logit(s) d'action (pas de sigmoïde finale).

    Avec ``n_outputs=1`` (CartPole), la sortie est le logit de l'action 1 (loi de Bernoulli) ;
    sinon un logit par action (loi catégorielle).
    """

    def __init__(self, n_inputs=4, n_hidden=5, n_outputs=1):
        super().__init__()
        hidden = n_hidden if isinstance(n_hidden, (list, tuple)) else (n_hidden,)
        self.net = mlp(n_inputs, hidden, n_outputs)

    def forward(self, state):
        return self.net(state)


def action_distribution(logits):
    """Loi de Bernoulli (une sortie) ou catégorielle (plusieurs sorties) sur les actions."""
    if logits.shape[-1] == 1:
        return torch.distributions.Bernoulli(logits=logits.squeeze(-1))
    return torch.distributions.Categorical(logits=logits)


def choose_action(model, obs):
    """Tire une action selon la politique ; renvoie ``(action, log_proba)``."""
    state = torch.as_tensor(obs, dtype=torch.float32)
    dist = action_distribution(model(state))
    action = dist.sample()
    return int(action.item()), dist.log_prob(action)


def run_episode(model, env, seed=None):
    """Joue un épisode avec le réseau de politique ; renvoie ``(log_probas, récompenses, obs)``."""
    log_probs, rewards, states = [], [], []
    obs, _ = env.reset(seed=seed)
    while True:
        states.append(obs)
        action, log_prob = choose_action(model, obs)
        obs, reward, done, truncated, _ = env.step(action)
        log_probs.append(log_prob)
        rewards.append(reward)
        if done or truncated:
            return log_probs, rewards, np.array(states)


def train_reinforce(model, optimizer, env, n_episodes, discount_factor, standardize=True,
                    baseline=None, baseline_optimizer=None, verbose=False):
    """Entraîne un réseau de politique avec REINFORCE (gradient de politique Monte-Carlo).

    Perte : ``L = - sum_t log pi(a_t | s_t) * A_t`` où ``A_t`` est le rendement ``G_t``
    (standardisé si ``standardize``), ou ``G_t - b(s_t)`` si un réseau ``baseline`` (valeur
    d'état) est fourni ; ce dernier est alors ajusté par MSE sur les rendements.

    Renvoie la liste des récompenses totales par épisode. Une nouvelle graine d'épisode est
    tirée par ``torch.randint`` : fixer ``torch.manual_seed`` rend l'ensemble reproductible.
    """
    totals = []
    for episode in range(n_episodes):
        seed = torch.randint(0, 2**31, size=()).item()
        log_probs, rewards, states = run_episode(model, env, seed=seed)
        returns = compute_returns(rewards, discount_factor)
        if baseline is not None:
            values = baseline(torch.as_tensor(states, dtype=torch.float32)).squeeze(-1)
            adv = (returns - values).detach()
            if standardize:
                adv = adv / (adv.std() + 1e-7) if len(adv) > 1 else adv
            b_loss = F.mse_loss(values, returns)
            baseline_optimizer.zero_grad()
            b_loss.backward()
            baseline_optimizer.step()
        elif standardize:
            adv = (returns - returns.mean()) / (returns.std() + 1e-7) if len(returns) > 1 \
                else returns * 0
        else:
            adv = returns
        loss = -(torch.stack(log_probs).reshape(-1) * adv).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        totals.append(sum(rewards))
        if verbose and (episode + 1) % 50 == 0:
            print(f"épisode {episode + 1:4d}, récompense moyenne (50 derniers) : "
                  f"{np.mean(totals[-50:]):.1f}")
    return totals


def evaluate_torch_policy(model, env, n_episodes=20, seed0=10_000, greedy=False):
    """Récompenses totales d'un réseau de politique (stochastique, ou glouton si ``greedy``)."""
    def policy(obs):
        with torch.no_grad():
            logits = model(torch.as_tensor(obs, dtype=torch.float32))
        if greedy:
            return int(logits.item() > 0) if logits.shape[-1] == 1 else int(logits.argmax())
        return int(action_distribution(logits).sample().item())
    return evaluate_policy(env, policy, n_episodes, seed0)


# ============================================================== processus de décision markoviens
def book_mdp():
    """Le MDP jouet du chapitre : 3 états, au plus 3 actions par état.

    Renvoie ``(T, R, mask)`` : ``T[s, a, s']`` probabilités de transition (zéros pour les
    actions impossibles), ``R[s, a, s']`` récompenses, ``mask[s, a]`` actions possibles.
    """
    T = np.zeros((3, 3, 3))
    T[0, 0] = [0.7, 0.3, 0.0]
    T[0, 1] = [1.0, 0.0, 0.0]
    T[0, 2] = [0.8, 0.2, 0.0]
    T[1, 0] = [0.0, 1.0, 0.0]
    T[1, 2] = [0.0, 0.0, 1.0]
    T[2, 1] = [0.8, 0.1, 0.1]
    R = np.zeros((3, 3, 3))
    R[0, 0, 0] = 10
    R[1, 2, 2] = -50
    R[2, 1, 0] = 40
    mask = T.sum(axis=2) > 0
    return T, R, mask


def simulate_markov_chain(P, s0, n_steps, seed=0):
    """Simule une chaîne de Markov de matrice de transition ``P`` ; renvoie la suite d'états."""
    rng = np.random.default_rng(seed)
    states = [s0]
    for _ in range(n_steps):
        states.append(rng.choice(len(P), p=P[states[-1]]))
    return np.array(states)


def value_iteration(T, R, mask, gamma, n_iter=50):
    """Itération de valeur : ``V_{k+1}(s) = max_a sum_s' T (R + gamma V_k(s'))``.

    Renvoie l'historique ``(n_iter + 1, n_states)`` des estimations (``V_0 = 0``).
    """
    V = np.zeros(T.shape[0])
    history = [V.copy()]
    for _ in range(n_iter):
        Q = (T * (R + gamma * V[None, None, :])).sum(axis=2)
        Q[~mask] = -np.inf
        V = Q.max(axis=1)
        history.append(V.copy())
    return np.array(history)


def q_value_iteration(T, R, mask, gamma, n_iter=50):
    """Itération de Q-valeur : ``Q_{k+1}(s,a) = sum_s' T (R + gamma max_a' Q_k(s',a'))``.

    Les actions impossibles valent ``-inf``. Renvoie l'historique ``(n_iter + 1, S, A)``.
    """
    Q = np.where(mask, 0.0, -np.inf)
    history = [Q.copy()]
    for _ in range(n_iter):
        V = Q.max(axis=1)
        Q = (T * (R + gamma * V[None, None, :])).sum(axis=2)
        Q[~mask] = -np.inf
        history.append(Q.copy())
    return np.array(history)


def greedy_policy(Q):
    """Politique gloutonne : l'action de plus grande Q-valeur dans chaque état."""
    return np.argmax(Q, axis=-1)


def policy_evaluation(T, R, pi, gamma):
    """Valeur exacte ``V^pi`` d'une politique stochastique ``pi[s, a]`` (système linéaire).

    ``V = r_pi + gamma P_pi V``, donc ``V = (I - gamma P_pi)^{-1} r_pi``.
    """
    P = np.einsum("sa,sat->st", pi, T)
    r = np.einsum("sa,sat,sat->s", pi, T, R)
    return np.linalg.solve(np.eye(len(P)) - gamma * P, r)


def mdp_step(T, R, state, action, rng):
    """Un pas dans le MDP : tire l'état suivant ; renvoie ``(next_state, reward)``."""
    next_state = rng.choice(T.shape[2], p=T[state, action])
    return next_state, R[state, action, next_state]


def td_learning(T, R, pi, gamma, n_iter=10_000, alpha0=0.05, decay=0.005, seed=0):
    """Apprentissage TD(0) de la valeur des états sous la politique ``pi[s, a]``.

    ``V(s) <- V(s) + alpha (r + gamma V(s') - V(s))`` avec ``alpha = alpha0 / (1 + k decay)``.
    Renvoie l'historique ``(n_iter + 1, S)``.
    """
    rng = np.random.default_rng(seed)
    V = np.zeros(T.shape[0])
    history = [V.copy()]
    state = 0
    for k in range(n_iter):
        action = rng.choice(T.shape[1], p=pi[state])
        next_state, reward = mdp_step(T, R, state, action, rng)
        alpha = alpha0 / (1 + k * decay)
        V[state] += alpha * (reward + gamma * V[next_state] - V[state])
        state = next_state
        history.append(V.copy())
    return np.array(history)


def q_learning(T, R, mask, gamma, n_iter=10_000, alpha0=0.05, decay=0.005, exploration="random",
               epsilon=0.2, kappa=0.0, seed=0):
    """Q-learning tabulaire sur un MDP dont l'agent ne connaît ni ``T`` ni ``R``.

    ``exploration`` : ``"random"`` (action possible uniforme) ou ``"epsilon"`` (epsilon-greedy).
    ``kappa > 0`` ajoute le bonus de curiosité ``f(Q, N) = Q + kappa / (1 + N)`` dans la cible
    (et dans le choix glouton). Renvoie ``(historique des Q (n_iter + 1, S, A), N)``.
    """
    rng = np.random.default_rng(seed)
    Q = np.where(mask, 0.0, -np.inf)
    N = np.zeros_like(Q)
    history = [Q.copy()]
    state = 0
    actions = [np.flatnonzero(m) for m in mask]
    for k in range(n_iter):
        if exploration == "random" or rng.random() < epsilon:
            action = rng.choice(actions[state])
        else:
            action = np.argmax(Q[state] + kappa / (1 + N[state]))
        next_state, reward = mdp_step(T, R, state, action, rng)
        N[state, action] += 1
        next_value = (Q[next_state] + kappa / (1 + N[next_state])).max()
        alpha = alpha0 / (1 + k * decay)
        Q[state, action] = (1 - alpha) * Q[state, action] + alpha * (reward + gamma * next_value)
        state = next_state
        history.append(Q.copy())
    return np.array(history), N


def epsilon_schedule(step, eps_start=1.0, eps_end=0.05, decay_steps=1000):
    """Décroissance linéaire de epsilon de ``eps_start`` à ``eps_end`` en ``decay_steps`` pas."""
    return max(eps_end, eps_start + (eps_end - eps_start) * step / decay_steps)


def tabular_q_learning(env, n_episodes=500, alpha=0.1, gamma=0.99, eps_start=1.0, eps_end=0.05,
                       eps_decay_episodes=None, method="q", seed=0, max_steps=None):
    """Q-learning (``method="q"``, hors politique) ou SARSA (``"sarsa"``, sur politique).

    Pour un environnement Gymnasium à états et actions discrets. L'exploration est
    epsilon-greedy, epsilon décroissant linéairement sur ``eps_decay_episodes`` épisodes.
    Renvoie ``(Q, totals, lengths)``.
    """
    rng = np.random.default_rng(seed)
    n_s, n_a = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_s, n_a))
    eps_decay_episodes = eps_decay_episodes or n_episodes // 2
    totals, lengths = [], []

    def act(s, eps):
        if rng.random() < eps:
            return int(rng.integers(n_a))
        q = Q[s]
        return int(rng.choice(np.flatnonzero(q == q.max())))

    for ep in range(n_episodes):
        eps = epsilon_schedule(ep, eps_start, eps_end, eps_decay_episodes)
        s, _ = env.reset(seed=seed * 100_000 + ep)
        a = act(s, eps)
        total, t = 0.0, 0
        while True:
            s2, r, done, truncated, _ = env.step(a)
            a2 = act(s2, eps)
            if done:
                target = r
            elif method == "sarsa":
                target = r + gamma * Q[s2, a2]
            else:
                target = r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            total += r
            t += 1
            s, a = s2, a2
            if done or truncated or (max_steps and t >= max_steps):
                break
        totals.append(total)
        lengths.append(t)
    return Q, np.array(totals), np.array(lengths)


# ============================================================================ Deep Q-Learning
class QNetwork(nn.Module):
    """Réseau de Q-valeurs : un état en entrée, une Q-valeur par action en sortie.

    Avec ``dueling=True``, le réseau estime séparément la valeur ``V(s)`` et les avantages
    ``A(s, a)``, puis combine ``Q = V + A - max_a A`` (version du livre ; ``agg="mean"``
    utilise la moyenne, variante plus stable de l'article).
    """

    def __init__(self, n_inputs=4, n_actions=2, hidden=(32, 32), dueling=False, agg="max"):
        super().__init__()
        self.dueling, self.agg = dueling, agg
        if not dueling:
            self.net = mlp(n_inputs, hidden, n_actions)
        else:
            self.body = mlp(n_inputs, hidden[:-1], hidden[-1])
            self.value_head = nn.Linear(hidden[-1], 1)
            self.adv_head = nn.Linear(hidden[-1], n_actions)

    def forward(self, state):
        if not self.dueling:
            return self.net(state)
        z = F.relu(self.body(state))
        V, A = self.value_head(z), self.adv_head(z)
        ref = A.max(dim=-1, keepdim=True).values if self.agg == "max" else A.mean(-1, keepdim=True)
        return V + A - ref


class ReplayBuffer:
    """Mémoire de rejeu circulaire (tableaux NumPy préalloués, accès aléatoire en O(1)).

    Chaque expérience : ``(obs, action, reward, next_obs, done, truncated)``. Quand la
    mémoire est pleine, la plus ancienne expérience est écrasée.
    """

    def __init__(self, capacity, obs_dim):
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=bool)
        self.truncs = np.zeros(capacity, dtype=bool)

    def __len__(self):
        return self.size

    def append(self, obs, action, reward, next_obs, done, truncated=False):
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.dones[i], self.truncs[i] = next_obs, done, truncated
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    def _get(self, idx):
        return (torch.as_tensor(self.obs[idx]), torch.as_tensor(self.actions[idx]),
                torch.as_tensor(self.rewards[idx]), torch.as_tensor(self.next_obs[idx]),
                torch.as_tensor(self.dones[idx]), torch.as_tensor(self.truncs[idx]))

    def sample(self, batch_size, rng):
        """Lot uniforme ; renvoie ``(indices, 6 tenseurs, poids = 1)``."""
        idx = rng.integers(self.size, size=batch_size)
        return idx, self._get(idx), torch.ones(batch_size)


class SumTree:
    """Arbre de sommes : chaque nœud interne stocke la somme de ses deux enfants.

    Permet de modifier une priorité et de tirer un indice proportionnellement aux priorités
    en O(log n) (au lieu de O(n) pour un tirage naïf).
    """

    def __init__(self, capacity):
        self.capacity = 1
        while self.capacity < capacity:
            self.capacity *= 2
        self.tree = np.zeros(2 * self.capacity)

    @property
    def total(self):
        return self.tree[1]

    def update(self, idx, priority):
        i = idx + self.capacity
        delta = priority - self.tree[i]
        while i >= 1:
            self.tree[i] += delta
            i //= 2

    def find(self, value):
        """Indice de la feuille où tombe ``value`` dans le cumul des priorités."""
        i = 1
        while i < self.capacity:
            left = 2 * i
            if value <= self.tree[left] or self.tree[left + 1] == 0:
                i = left
            else:
                value -= self.tree[left]
                i = left + 1
        return i - self.capacity

    def priority(self, idx):
        return self.tree[np.asarray(idx) + self.capacity]


class PrioritizedReplayBuffer(ReplayBuffer):
    """Mémoire de rejeu prioritaire (PER) proportionnelle.

    Probabilité de tirage ``P(i) = p_i^zeta / sum_k p_k^zeta`` avec ``p_i = |delta_i| + eps``.
    Poids d'échantillonnage préférentiel ``w_i = (n P(i))^(-beta)``, normalisés par leur max.
    Une nouvelle expérience reçoit la priorité maximale vue jusque-là (tirée au moins une fois).
    """

    def __init__(self, capacity, obs_dim, zeta=0.6, eps=1e-3):
        super().__init__(capacity, obs_dim)
        self.tree, self.zeta, self.eps, self.max_priority = SumTree(capacity), zeta, eps, 1.0

    def append(self, *experience):
        i = super().append(*experience)
        self.tree.update(i, self.max_priority ** self.zeta)
        return i

    def sample(self, batch_size, rng, beta=0.4):
        # tirage stratifié : un point dans chacun des batch_size segments du cumul
        bounds = np.linspace(0, self.tree.total, batch_size + 1)
        values = rng.uniform(bounds[:-1], bounds[1:])
        idx = np.array([min(self.tree.find(v), self.size - 1) for v in values])
        probs = self.tree.priority(idx) / self.tree.total
        weights = (self.size * probs) ** (-beta)
        weights = weights / weights.max()
        return idx, self._get(idx), torch.as_tensor(weights, dtype=torch.float32)

    def update_priorities(self, idx, td_errors):
        p = np.abs(np.asarray(td_errors)) + self.eps
        self.max_priority = max(self.max_priority, p.max())
        for i, pi in zip(idx, p):
            self.tree.update(int(i), pi ** self.zeta)


def choose_dqn_action(model, obs, epsilon=0.0, n_actions=2):
    """Politique epsilon-greedy : action aléatoire avec probabilité epsilon, sinon argmax Q."""
    if torch.rand(()) < epsilon:
        return torch.randint(n_actions, size=()).item()
    with torch.no_grad():
        return model(torch.as_tensor(obs, dtype=torch.float32)).argmax().item()


def dqn_targets(model, target_model, rewards, next_obs, dones, gamma, double=False):
    """Cibles ``y = r + gamma (1 - done) Q_cible(s', a*)``.

    DQN classique : ``a* = argmax_a' Q_cible(s', a')``. Double DQN : ``a*`` est choisi par le
    réseau en ligne (``model``) et évalué par le réseau cible.
    """
    with torch.no_grad():
        next_q_target = target_model(next_obs)
        if double:
            best = model(next_obs).argmax(dim=1, keepdim=True)
            next_value = next_q_target.gather(1, best).squeeze(1)
        else:
            next_value = next_q_target.max(dim=1).values
        return rewards + (~dones).float() * gamma * next_value


def train_dqn(env, model, n_episodes=300, lr=1e-3, gamma=0.99, batch_size=64, buffer_size=50_000,
              warmup_steps=1000, train_every=1, eps_start=1.0, eps_end=0.02, eps_decay_steps=10_000,
              target_update=None, tau=None, double=False, per=False, zeta=0.6, beta0=0.4,
              loss="huber", optimizer="adam", grad_clip=10.0, train_per_episode=False,
              seed=0, max_steps=None, verbose=False):
    """Deep Q-Learning avec, au choix, réseau cible, double DQN et rejeu prioritaire.

    - ``train_per_episode=True`` : un seul pas de gradient par épisode (code du livre) ;
      sinon un pas tous les ``train_every`` pas d'environnement (pratique courante) ;
    - ``target_update`` : copie dure du réseau en ligne vers le réseau cible tous les
      ``target_update`` pas de gradient ; ``tau`` : mise à jour douce (moyenne mobile) ;
      ni l'un ni l'autre : le réseau calcule ses propres cibles (DQN de base) ;
    - un épisode tronqué (limite de temps) n'est **pas** traité comme terminal : on
      continue d'amorcer la cible sur ``s'``.

    Renvoie un dictionnaire : ``totals`` (récompense par épisode), ``steps`` (pas cumulés),
    ``q_mean`` (Q moyenne prédite sur les lots), ``losses``, et ``model``.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n_actions = env.action_space.n
    target_model = copy.deepcopy(model) if (target_update or tau) else model
    opt_cls = {"adam": torch.optim.Adam, "nadam": torch.optim.NAdam}[optimizer]
    opt = opt_cls(model.parameters(), lr=lr)
    crit = nn.SmoothL1Loss(reduction="none") if loss == "huber" else nn.MSELoss(reduction="none")
    obs_dim = env.observation_space.shape[0]
    buf = (PrioritizedReplayBuffer(buffer_size, obs_dim, zeta=zeta) if per
           else ReplayBuffer(buffer_size, obs_dim))
    hist = {"totals": [], "steps": [], "q_mean": [], "losses": []}
    step, n_updates = 0, 0
    total_planned = max_steps or n_episodes * 200

    def update():
        nonlocal n_updates
        beta = min(1.0, beta0 + (1 - beta0) * step / total_planned)
        if per:
            idx, (s, a, r, s2, d, _tr), w = buf.sample(batch_size, rng, beta=beta)
        else:
            idx, (s, a, r, s2, d, _tr), w = buf.sample(batch_size, rng)
        y = dqn_targets(model, target_model, r, s2, d, gamma, double)
        q = model(s).gather(1, a.unsqueeze(1)).squeeze(1)
        l = (w * crit(q, y)).mean()
        opt.zero_grad()
        l.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        n_updates += 1
        if per:
            buf.update_priorities(idx, (y - q).detach().numpy())
        if target_update and n_updates % target_update == 0:
            target_model.load_state_dict(model.state_dict())
        elif tau:
            with torch.no_grad():
                for pt, p in zip(target_model.parameters(), model.parameters()):
                    pt.mul_(1 - tau).add_(tau * p)
        hist["q_mean"].append(q.mean().item())
        hist["losses"].append(l.item())

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=int(rng.integers(2**31)))
        total = 0.0
        while True:
            if train_per_episode:
                eps = max(eps_end, 1 - ep / eps_decay_steps)
            else:
                eps = epsilon_schedule(step, eps_start, eps_end, eps_decay_steps)
            action = choose_dqn_action(model, obs, eps, n_actions)
            next_obs, reward, done, truncated, _ = env.step(action)
            buf.append(obs, action, reward, next_obs, done, truncated)
            total += reward
            step += 1
            if not train_per_episode and step >= warmup_steps and step % train_every == 0:
                update()
            obs = next_obs
            if done or truncated:
                break
        if train_per_episode and len(buf) >= warmup_steps:
            update()
        hist["totals"].append(total)
        hist["steps"].append(step)
        if verbose and (ep + 1) % 50 == 0:
            print(f"épisode {ep + 1:4d}, pas {step:6d}, moyenne des 50 derniers : "
                  f"{np.mean(hist['totals'][-50:]):6.1f}")
        if max_steps and step >= max_steps:
            break
    hist["model"] = model
    return hist


def run_dqn_variant(seed, env_id="CartPole-v1", max_episode_steps=500, hidden=(64, 64),
                    dueling=False, n_eval=10, **kwargs):
    """Crée l'environnement et le réseau, entraîne un DQN (``train_dqn``) et l'évalue.

    Fonction autonome pour pouvoir lancer plusieurs graines en parallèle (``joblib``).
    Renvoie l'historique sans le modèle, plus ``eval`` (récompenses gloutonnes) et
    ``state_dict``.
    """
    import gymnasium as gym

    torch.set_num_threads(1)
    env = gym.make(env_id, max_episode_steps=max_episode_steps)
    torch.manual_seed(seed)
    model = QNetwork(env.observation_space.shape[0], env.action_space.n, hidden, dueling=dueling)
    hist = train_dqn(env, model, seed=seed, **kwargs)
    hist["eval"] = evaluate_q_network(model, env, n_eval)
    hist["state_dict"] = hist.pop("model").state_dict()
    env.close()
    return hist


def evaluate_q_network(model, env, n_episodes=20, seed0=10_000):
    """Récompenses totales de la politique gloutonne d'un réseau de Q-valeurs."""
    def policy(obs):
        with torch.no_grad():
            return model(torch.as_tensor(obs, dtype=torch.float32)).argmax().item()
    return evaluate_policy(env, policy, n_episodes, seed0)


# =============================================================================== acteur-critique
class ActorCritic(nn.Module):
    """Acteur-critique à corps partagé (version du livre) : ``forward -> (logits, valeur)``."""

    def __init__(self, n_inputs=4, n_outputs=1, hidden=32):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_inputs, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.actor_head = nn.Linear(hidden, n_outputs)
        self.critic_head = nn.Linear(hidden, 1)

    def forward(self, state):
        z = self.body(state)
        return self.actor_head(z), self.critic_head(z)


def train_actor_critic(model, optimizer, env, n_episodes=400, discount_factor=0.95,
                       critic_weight=0.3, seed=None, verbose=False):
    """Acteur-critique en ligne (un pas de gradient par pas d'environnement), code du livre.

    Erreur TD ``delta = r + gamma V(s') - V(s)`` ; perte de l'acteur ``-log pi(a|s) delta``
    (delta détaché), perte du critique ``MSE(V(s), r + gamma V(s'))``. Renvoie les
    récompenses totales par épisode.
    """
    totals = []
    model.train()
    mse = nn.MSELoss()
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=torch.randint(0, 2**31, size=()).item())
        total = 0.0
        while True:
            logit, value = model(torch.as_tensor(obs, dtype=torch.float32))
            dist = action_distribution(logit)
            action = dist.sample()
            next_obs, reward, done, truncated, _ = env.step(int(action.item()))
            with torch.no_grad():
                _, next_value = model(torch.as_tensor(next_obs, dtype=torch.float32))
            running = 0.0 if (done or truncated) else 1.0
            target = reward + running * discount_factor * next_value
            td_error = target - value
            loss = -dist.log_prob(action) * td_error.detach().squeeze() \
                + critic_weight * mse(value, target)
            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()
            total += reward
            obs = next_obs
            if done or truncated:
                break
        totals.append(total)
        if verbose and (episode + 1) % 50 == 0:
            print(f"épisode {episode + 1:4d}, moyenne des 50 derniers : {np.mean(totals[-50:]):.1f}")
    return totals


def compute_gae(rewards, values, dones, last_values, gamma=0.99, lam=0.95):
    """Estimation d'avantage généralisée (GAE) sur un déroulé de forme ``(T, N)``.

    ``delta_t = r_t + gamma V(s_{t+1}) (1 - done_t) - V(s_t)`` puis
    ``A_t = delta_t + gamma lam (1 - done_t) A_{t+1}``. ``lam = 0`` donne l'erreur TD à un pas,
    ``lam = 1`` le rendement Monte-Carlo moins ``V``. Renvoie ``(avantages, cibles = A + V)``.
    """
    T = len(rewards)
    adv = np.zeros_like(rewards, dtype=np.float32)
    last = np.zeros_like(last_values, dtype=np.float32)
    for t in reversed(range(T)):
        next_v = last_values if t == T - 1 else values[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values


class RunningMeanStd:
    """Moyenne et variance glissantes (algorithme de Chan), pour normaliser les observations."""

    def __init__(self, shape=()):
        self.mean, self.var, self.count = np.zeros(shape), np.ones(shape), 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        b_mean, b_var, b_count = x.mean(0), x.var(0), x.shape[0]
        delta, tot = b_mean - self.mean, self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta**2 * self.count * b_count / tot
        self.var, self.count = m2 / tot, tot


class PPOAgent(nn.Module):
    """Acteur et critique séparés (MLP tanh), actions discrètes ou continues (gaussiennes).

    L'agent embarque la normalisation des observations (moyenne et écart type glissants) pour
    pouvoir être évalué seul après l'entraînement.
    """

    def __init__(self, obs_dim, n_actions, continuous=False, hidden=(64, 64), log_std_init=0.0):
        super().__init__()
        self.continuous = continuous
        self.actor = mlp(obs_dim, hidden, n_actions, nn.Tanh)
        self.critic = mlp(obs_dim, hidden, 1, nn.Tanh)
        with torch.no_grad():  # petite dernière couche de l'acteur : politique initiale ~ uniforme
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()
        if continuous:
            self.log_std = nn.Parameter(torch.full((n_actions,), float(log_std_init)))
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def normalize(self, obs):
        return ((obs - self.obs_mean) / self.obs_std).clamp(-10, 10)

    def dist(self, obs):
        out = self.actor(self.normalize(obs))
        if self.continuous:
            return torch.distributions.Normal(out, self.log_std.clamp(-5, 2).exp())
        return torch.distributions.Categorical(logits=out)

    def value(self, obs):
        return self.critic(self.normalize(obs)).squeeze(-1)

    def log_prob(self, d, actions):
        lp = d.log_prob(actions)
        return lp.sum(-1) if self.continuous else lp

    def entropy(self, d):
        e = d.entropy()
        return e.sum(-1) if self.continuous else e

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        """Action(s) pour une ou plusieurs observations NumPy."""
        o = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
        d = self.dist(o)
        if deterministic:
            a = d.mean if self.continuous else d.probs.argmax(-1)
        else:
            a = d.sample()
        return a.numpy()


def make_vec_env(env_id, n_envs, seed=0, **kwargs):
    """Environnements vectorisés synchrones, réinitialisés dans le même pas (``SAME_STEP``)."""
    import gymnasium as gym

    envs = gym.make_vec(env_id, num_envs=n_envs, vectorization_mode="sync",
                        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
                        **kwargs)
    envs.reset(seed=seed)
    return envs


def train_ppo(envs, total_steps=100_000, n_steps=128, n_epochs=4, batch_size=256, lr=2.5e-4,
              clip_range=0.2, gamma=0.99, lam=0.95, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5,
              hidden=(64, 64), normalize_obs=True, normalize_reward=False, anneal_lr=True,
              algo="ppo", log_std_init=0.0, agent=None, seed=0, verbose=False, log_every=20,
              time_limit=None):
    """PPO (objectif écrêté) ou A2C (``algo="a2c"`` : un seul pas de gradient par déroulé,
    sans écrêtage) sur des environnements vectorisés Gymnasium (``make_vec_env``).

    À chaque itération : ``n_steps`` pas dans chacun des ``N`` environnements, calcul des
    avantages par GAE, puis ``n_epochs`` passes en mini-lots de ``batch_size`` sur la perte

    ``L = - min(rho A, clip(rho, 1 - eps, 1 + eps) A) + vf_coef (V - cible)^2 - ent_coef H``

    avec ``rho = pi_new(a|s) / pi_old(a|s)``. Les épisodes tronqués sont amorcés avec la
    valeur de l'observation finale. ``time_limit`` (secondes) arrête l'entraînement plus tôt.

    Renvoie ``(agent, hist)`` ; ``hist`` contient ``ep_returns``, ``ep_steps`` (pas cumulés à
    la fin de chaque épisode), ``clip_frac``, ``approx_kl``, ``entropy`` par mise à jour.
    """
    import gymnasium as gym

    torch.manual_seed(seed)
    n_envs = envs.num_envs
    obs_dim = envs.single_observation_space.shape[0]
    continuous = isinstance(envs.single_action_space, gym.spaces.Box)
    n_act = envs.single_action_space.shape[0] if continuous else envs.single_action_space.n
    if agent is None:
        agent = PPOAgent(obs_dim, n_act, continuous, hidden, log_std_init)
    opt = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    if continuous:
        low, high = envs.single_action_space.low, envs.single_action_space.high
    obs_rms, ret_rms = RunningMeanStd((obs_dim,)), RunningMeanStd(())
    disc_ret = np.zeros(n_envs)
    obs, _ = envs.reset(seed=seed)
    ep_ret, ep_len = np.zeros(n_envs), np.zeros(n_envs, dtype=int)
    hist = {"ep_returns": [], "ep_steps": [], "clip_frac": [], "approx_kl": [], "entropy": [],
            "value_loss": []}
    n_updates = max(1, total_steps // (n_steps * n_envs))
    global_step, t0 = 0, time.time()
    for update in range(n_updates):
        if anneal_lr:
            opt.param_groups[0]["lr"] = lr * (1 - update / n_updates)
        buf_obs = np.zeros((n_steps, n_envs, obs_dim), dtype=np.float32)
        buf_act = np.zeros((n_steps, n_envs) + ((n_act,) if continuous else ()), dtype=np.float32)
        buf_logp = np.zeros((n_steps, n_envs), dtype=np.float32)
        buf_rew = np.zeros((n_steps, n_envs), dtype=np.float32)
        buf_done = np.zeros((n_steps, n_envs), dtype=np.float32)
        buf_val = np.zeros((n_steps, n_envs), dtype=np.float32)
        for t in range(n_steps):
            if normalize_obs:
                obs_rms.update(obs)
                agent.obs_mean.copy_(torch.as_tensor(obs_rms.mean, dtype=torch.float32))
                agent.obs_std.copy_(torch.as_tensor(np.sqrt(obs_rms.var) + 1e-8,
                                                    dtype=torch.float32))
            o = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                d = agent.dist(o)
                a = d.sample()
                buf_logp[t] = agent.log_prob(d, a).numpy()
                buf_val[t] = agent.value(o).numpy()
            a_np = a.numpy()
            env_a = np.clip(a_np, low, high) if continuous else a_np
            next_obs, rew, term, trunc, info = envs.step(env_a)
            ep_ret += rew
            ep_len += 1
            r = rew.astype(np.float64)
            if normalize_reward:
                disc_ret = disc_ret * gamma + rew
                ret_rms.update(disc_ret)
                r = r / np.sqrt(ret_rms.var + 1e-8)
            # amorçage des épisodes tronqués sur la valeur de l'observation finale
            if trunc.any() and "final_obs" in info:
                for i in np.flatnonzero(trunc & ~term):
                    with torch.no_grad():
                        fo = torch.as_tensor(info["final_obs"][i], dtype=torch.float32)
                        r[i] += gamma * agent.value(fo).item()
            done = term | trunc
            buf_obs[t], buf_act[t], buf_rew[t], buf_done[t] = obs, a_np, r, done
            for i in np.flatnonzero(done):
                hist["ep_returns"].append(ep_ret[i])
                hist["ep_steps"].append(global_step + (t + 1) * n_envs)
                ep_ret[i], ep_len[i], disc_ret[i] = 0, 0, 0
            obs = next_obs
        global_step += n_steps * n_envs
        with torch.no_grad():
            last_v = agent.value(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        adv, targets = compute_gae(buf_rew, buf_val, buf_done, last_v, gamma, lam)
        b_obs = torch.as_tensor(buf_obs.reshape(-1, obs_dim))
        b_act = torch.as_tensor(buf_act.reshape((-1,) + buf_act.shape[2:]))
        if not continuous:
            b_act = b_act.long()
        b_logp = torch.as_tensor(buf_logp.reshape(-1))
        b_adv = torch.as_tensor(adv.reshape(-1))
        b_tgt = torch.as_tensor(targets.reshape(-1))
        n = len(b_obs)
        epochs, mb = (1, n) if algo == "a2c" else (n_epochs, batch_size)
        cf, kl, ent, vl = [], [], [], []
        for _ in range(epochs):
            perm = torch.randperm(n)
            for start in range(0, n, mb):
                idx = perm[start:start + mb]
                d = agent.dist(b_obs[idx])
                logp = agent.log_prob(d, b_act[idx])
                a_mb = b_adv[idx]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                if algo == "a2c":
                    pg_loss = -(logp * a_mb).mean()
                    ratio = torch.ones(1)
                else:
                    ratio = (logp - b_logp[idx]).exp()
                    pg_loss = -torch.min(ratio * a_mb,
                                         ratio.clamp(1 - clip_range, 1 + clip_range) * a_mb).mean()
                v_loss = F.mse_loss(agent.value(b_obs[idx]), b_tgt[idx])
                entropy = agent.entropy(d).mean()
                loss = pg_loss + vf_coef * v_loss - ent_coef * entropy
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                opt.step()
                with torch.no_grad():
                    cf.append(((ratio - 1).abs() > clip_range).float().mean().item())
                    kl.append((b_logp[idx] - logp).mean().item())
                    ent.append(entropy.item())
                    vl.append(v_loss.item())
        hist["clip_frac"].append(np.mean(cf))
        hist["approx_kl"].append(np.mean(kl))
        hist["entropy"].append(np.mean(ent))
        hist["value_loss"].append(np.mean(vl))
        if verbose and (update + 1) % log_every == 0 and hist["ep_returns"]:
            print(f"pas {global_step:8d}, récompense moyenne (20 derniers épisodes) : "
                  f"{np.mean(hist['ep_returns'][-20:]):8.1f}, {time.time() - t0:5.0f} s")
        if time_limit and time.time() - t0 > time_limit:
            break
    hist["total_steps"] = global_step
    return agent, hist


def evaluate_agent(agent, env, n_episodes=10, seed0=10_000, deterministic=True):
    """Récompenses totales d'un ``PPOAgent`` (déterministe par défaut) sur un environnement."""
    import gymnasium as gym

    box = isinstance(env.action_space, gym.spaces.Box)

    def policy(obs):
        a = agent.act(obs, deterministic)
        return np.clip(a, env.action_space.low, env.action_space.high) if box else int(a)
    return evaluate_policy(env, policy, n_episodes, seed0)


def moving_average(x, w=20):
    """Moyenne glissante (fenêtre ``w``, tronquée au début)."""
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


# ====================================================================== MCTS sur un jeu de Nim
def nim_moves(n):
    """Coups possibles au Nim (on retire 1, 2 ou 3 bâtonnets, sans dépasser ``n``)."""
    return [k for k in (1, 2, 3) if k <= n]


def mcts_nim(n_sticks, n_simulations=2000, c=1.4, seed=0):
    """Recherche arborescente Monte-Carlo (UCT) au jeu de Nim (qui prend le dernier gagne).

    Chaque simulation : **sélection** (UCB1 : ``W/N + c sqrt(ln N_parent / N)``) dans
    l'arbre connu, **expansion** d'un nouveau nœud, **simulation** aléatoire jusqu'à la fin,
    **rétropropagation** du résultat. Renvoie ``(visites, taux de victoire)`` des coups
    possibles à la racine (dictionnaires indexés par le nombre de bâtonnets retirés).
    """
    rng = np.random.default_rng(seed)
    N, W = {}, {}  # clés : (bâtonnets restants avant le coup, coup)

    def rollout(n):
        """Partie aléatoire depuis n bâtonnets, joueur courant au trait : 1 s'il gagne."""
        player = 0
        while n > 0:
            n -= rng.choice(nim_moves(n))
            if n == 0:
                return 1.0 if player == 0 else 0.0
            player ^= 1
        return 0.0  # pas de bâtonnet : le joueur au trait a déjà perdu

    for _ in range(n_simulations):
        n, path = n_sticks, []
        while n > 0:
            moves = nim_moves(n)
            untried = [m for m in moves if (n, m) not in N]
            if untried:
                m = untried[rng.integers(len(untried))]
                path.append((n, m))
                n -= m
                break
            total = sum(N[(n, m)] for m in moves)
            m = max(moves, key=lambda m: W[(n, m)] / N[(n, m)]
                    + c * math.sqrt(math.log(total) / N[(n, m)]))
            path.append((n, m))
            n -= m
        # résultat pour le joueur qui vient de jouer le dernier coup du chemin
        result = 1.0 if n == 0 else 1.0 - rollout(n)
        for key in reversed(path):
            N[key] = N.get(key, 0) + 1
            W[key] = W.get(key, 0.0) + result
            result = 1.0 - result
    root = nim_moves(n_sticks)
    visits = {m: N.get((n_sticks, m), 0) for m in root}
    winrate = {m: W.get((n_sticks, m), 0) / max(1, N.get((n_sticks, m), 0)) for m in root}
    return visits, winrate


# ================================================================================ schémas
def draw_book_mdp(policy=None, title="Le MDP jouet du chapitre", subtitle=None, ax=None):
    """Dessine le MDP jouet (3 états, actions en losanges) avec ``homl.diagrams``.

    ``policy`` (optionnel) : action choisie dans chaque état, mise en évidence en vert.
    Chaque flèche action -> état porte « probabilité » et, le cas échéant, la récompense.
    """
    from matplotlib.patches import Circle, Polygon

    from .diagrams import Diagram, Box
    from .plotting import BLUE, AMBER, GREEN, INK, INK2, NEUTRAL, PRIMARY, SECONDARY, RED

    subtitle = subtitle or ("cercles : états ; losanges : actions ; flèches : probabilité de "
                            "transition (et récompense)")
    d = Diagram(12, 7.4, title=title, subtitle=subtitle, ax=ax)
    S = {0: (2.6, 4.6), 1: (9.4, 4.6), 2: (6.0, 1.0)}
    A = {(0, 0): (2.6, 6.8), (0, 1): (0.6, 3.0), (0, 2): (5.2, 3.3),
         (1, 0): (11.3, 6.4), (1, 2): (9.4, 2.4), (2, 1): (3.0, 1.0)}
    states = {}
    for s, (x, y) in S.items():
        d.ax.add_patch(Circle((x, y), 0.55, fc="#DCE6F1", ec=BLUE, lw=1.8, zorder=3))
        d.ax.text(x, y, f"$s_{s}$", ha="center", va="center", fontsize=13, color="#1E3A5A",
                  zorder=4)
        states[s] = Box(x, y, 1.1, 1.1)
    actions = {}
    for (s, a), (x, y) in A.items():
        chosen = policy is not None and policy[s] == a
        face, edge = (PRIMARY[200], GREEN) if chosen else (SECONDARY[100], SECONDARY[600])
        r = 0.36
        d.ax.add_patch(Polygon([(x - r, y), (x, y + r), (x + r, y), (x, y - r)], closed=True,
                               fc=face, ec=edge, lw=1.5, zorder=3))
        d.ax.text(x, y, f"$a_{a}$", ha="center", va="center", fontsize=9.5, color=INK, zorder=4)
        actions[(s, a)] = Box(x, y, 0.72, 0.72)
        d.arrow(states[s], actions[(s, a)], color=GREEN if chosen else NEUTRAL[500],
                lw=2.2 if chosen else 1.2)
    T, R, _ = book_mdp()
    curves = {(0, 0, 0): 0.5, (0, 0, 1): -0.15, (0, 1, 0): 0.5, (0, 2, 0): -0.4,
              (0, 2, 1): 0.0, (1, 0, 1): -0.5, (1, 2, 2): 0.0, (2, 1, 0): -0.25,
              (2, 1, 1): 0.25, (2, 1, 2): 0.3}
    offsets = {(0, 0, 0): (-0.75, 0.05), (0, 0, 1): (0.3, 0.1), (0, 1, 0): (-0.55, -0.2),
               (0, 2, 0): (0.35, -0.55), (0, 2, 1): (-0.3, 0.12), (1, 0, 1): (0.65, -0.1),
               (1, 2, 2): (0.15, -0.1), (2, 1, 0): (-0.45, 0.0), (2, 1, 1): (0.7, -0.55),
               (2, 1, 2): (0.0, -0.75)}
    for (s, a), box in actions.items():
        for s2 in range(3):
            p = T[s, a, s2]
            if p == 0:
                continue
            rew = R[s, a, s2]
            lab = f"{p:.1f}".replace(".", ",") + (f"\n{rew:+.0f}" if rew else "")
            color = (GREEN if rew > 0 else RED) if rew else NEUTRAL[500]
            d.arrow(box, states[s2], lab, color=color, curve=curves[(s, a, s2)],
                    style="-|>", lw=1.3, text_offset=offsets[(s, a, s2)], fontsize=9)
    return d
