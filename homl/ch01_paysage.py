"""Outils du chapitre 1 (« Le paysage du Machine Learning »).

Ce module regroupe de petites implémentations « à la main », volontairement simples, utilisées
dans les notebooks du chapitre 1 :

- un générateur de courriels jouets (spam / non-spam) avec dérive du vocabulaire ;
- un filtre anti-spam « à règles », pour comparer programmation classique et apprentissage ;
- la régression linéaire par l'équation normale et par descente de gradient ;
- la régression des k plus proches voisins ;
- l'estimation en ligne d'une moyenne avec un taux d'apprentissage constant ;
- le Q-learning tabulaire sur une petite grille (apprentissage par renforcement) ;
- l'extraction de règles d'association (support, confiance, lift) ;
- l'étiquetage « regrouper puis étiqueter » (apprentissage semi-supervisé) ;
- la simulation d'un sondage biaisé (biais d'échantillonnage, biais de non-réponse) ;
- l'énumération exhaustive du théorème « pas de repas gratuit » sur des fonctions booléennes.
"""

from itertools import combinations, product

import numpy as np

# --------------------------------------------------------------------------- courriels jouets
#: Mots neutres, présents dans tous les courriels.
NEUTRAL_WORDS = ["bonjour", "vous", "notre", "pour", "avec", "cette", "semaine", "nous", "votre",
                 "le", "la", "les", "un", "une", "et", "de", "sur", "dans", "plus", "bien"]
#: Mots typiques des courriels légitimes (« ham »).
HAM_WORDS = ["réunion", "projet", "rapport", "demain", "équipe", "merci", "dossier", "planning",
             "budget", "client", "compte-rendu", "agenda", "document", "version", "relecture"]
#: Familles de spam : chaque famille a son vocabulaire.
SPAM_FAMILIES = {
    "promo": ["gratuit", "4U", "offre", "promo", "cliquez", "incroyable", "remise", "exclusif"],
    "loterie": ["gagnez", "loterie", "million", "félicitations", "héritage", "virement",
                "tirage", "gagnant"],
}
#: Variantes « déguisées » qu'adoptent les spammeurs pour contourner les filtres.
SPAM_VARIANTS = {
    "gratuit": "grat1s", "4U": "ForU", "offre": "0ffre", "promo": "pr0mo", "cliquez": "kliquez",
    "incroyable": "incroyab1e", "remise": "rem1se", "exclusif": "exc1usif",
    "gagnez": "gagn3z", "loterie": "l0terie", "million": "mi11ion", "félicitations": "felicitati0ns",
    "héritage": "her1tage", "virement": "v1rement", "tirage": "t1rage", "gagnant": "gagn4nt",
}


def make_toy_emails(n, rng=None, spam_ratio=0.4, drift=0.0, families=("promo",),
                    spam_word_rate=0.35, mean_length=12):
    """Génère ``n`` courriels jouets (textes) et leurs étiquettes (1 = spam, 0 = ham).

    Paramètres
    ----------
    n : int
        Nombre de courriels.
    rng : numpy.random.Generator ou int, optionnel
        Générateur aléatoire (ou graine).
    spam_ratio : float
        Proportion de spams.
    drift : float dans [0, 1]
        Probabilité qu'un mot de spam soit remplacé par sa variante déguisée
        (``SPAM_VARIANTS``) : simule l'adaptation des spammeurs au fil du temps.
    families : tuple de str
        Familles de spam utilisées (clés de ``SPAM_FAMILIES``).
    spam_word_rate : float
        Proportion de mots « de spam » dans un spam (les hams en contiennent 4 %).
    mean_length : float
        Longueur moyenne d'un courriel (loi de Poisson).

    Renvoie
    -------
    texts : list de str
    y : numpy.ndarray d'entiers (0/1)
    """
    rng = np.random.default_rng(rng)
    spam_vocab = [w for f in families for w in SPAM_FAMILIES[f]]
    y = (rng.random(n) < spam_ratio).astype(int)
    texts = []
    for label in y:
        length = max(3, rng.poisson(mean_length))
        if label == 1:
            probs = (spam_word_rate, 0.10, 1 - spam_word_rate - 0.10)  # spam, ham, neutre
        else:
            probs = (0.04, 0.45, 0.51)
        kinds = rng.choice(3, size=length, p=probs)
        words = []
        for k in kinds:
            if k == 0:
                w = spam_vocab[rng.integers(len(spam_vocab))]
                if rng.random() < drift:
                    w = SPAM_VARIANTS.get(w, w)
            elif k == 1:
                w = HAM_WORDS[rng.integers(len(HAM_WORDS))]
            else:
                w = NEUTRAL_WORDS[rng.integers(len(NEUTRAL_WORDS))]
            words.append(w)
        texts.append(" ".join(words))
    return texts, y


class RuleBasedSpamFilter:
    """Filtre anti-spam « programmé à la main » : liste de motifs et seuil.

    Un courriel est marqué comme spam s'il contient au moins ``threshold`` motifs suspects.
    C'est l'approche traditionnelle : un humain observe les spams et écrit des règles.
    """

    def __init__(self, patterns=("gratuit", "4U", "offre", "promo", "cliquez", "incroyable"),
                 threshold=2):
        self.patterns = list(patterns)
        self.threshold = threshold

    def add_patterns(self, *patterns):
        """Ajoute des règles (ce que doit faire le programmeur à chaque ruse des spammeurs)."""
        self.patterns.extend(patterns)
        return self

    def predict(self, texts):
        out = []
        for t in texts:
            tokens = t.split()
            score = sum(tokens.count(p) for p in self.patterns)
            out.append(int(score >= self.threshold))
        return np.array(out)


# --------------------------------------------------------------------------- régression linéaire
def add_bias(X):
    """Ajoute une colonne de 1 en tête (pour le terme constant theta_0)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return np.c_[np.ones(len(X)), X]


def fit_linear_normal_equation(X, y):
    """Paramètres theta = (X_b^T X_b)^{-1} X_b^T y de la régression linéaire (moindres carrés).

    On résout le système linéaire avec ``lstsq`` plutôt que d'inverser la matrice (plus stable).
    Renvoie ``theta`` de taille ``n_features + 1`` (theta_0 en premier).
    """
    Xb = add_bias(X)
    theta, *_ = np.linalg.lstsq(Xb, np.asarray(y, dtype=float).ravel(), rcond=None)
    return theta


def mse(theta, X, y):
    """Erreur quadratique moyenne du modèle linéaire de paramètres ``theta``."""
    pred = add_bias(X) @ np.asarray(theta, dtype=float)
    return float(np.mean((pred - np.asarray(y, dtype=float).ravel()) ** 2))


def fit_linear_gradient_descent(X, y, eta=0.1, n_iter=1000, theta0=None):
    """Descente de gradient (lot complet) sur la MSE ; renvoie (theta, historique des coûts).

    Les variables doivent être à une échelle raisonnable (sinon diminuer ``eta``).
    Gradient : 2/m X_b^T (X_b theta - y).
    """
    Xb = add_bias(X)
    y = np.asarray(y, dtype=float).ravel()
    m = len(y)
    theta = np.zeros(Xb.shape[1]) if theta0 is None else np.asarray(theta0, dtype=float).copy()
    history = []
    for _ in range(n_iter):
        grad = 2 / m * Xb.T @ (Xb @ theta - y)
        theta -= eta * grad
        history.append(float(np.mean((Xb @ theta - y) ** 2)))
    return theta, np.array(history)


# --------------------------------------------------------------------------- k plus proches voisins
def knn_regress(X_train, y_train, X_new, k=3):
    """Régression des k plus proches voisins (distance euclidienne, moyenne des cibles).

    Apprentissage à base d'instances : on garde les exemples « par cœur » et on compare.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    if X_train.ndim == 1:
        X_train = X_train[:, None]
    if X_new.ndim == 1:
        X_new = X_new[:, None]
    y_train = np.asarray(y_train, dtype=float).ravel()
    d = np.linalg.norm(X_new[:, None, :] - X_train[None, :, :], axis=2)
    idx = np.argsort(d, axis=1, kind="stable")[:, :k]
    return y_train[idx].mean(axis=1)


def knn_classify(X_train, y_train, X_new, k=3):
    """Classification des k plus proches voisins (vote majoritaire, égalité : plus petite classe)."""
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train)
    d = np.linalg.norm(X_new[:, None, :] - X_train[None, :, :], axis=2)
    idx = np.argsort(d, axis=1, kind="stable")[:, :k]
    classes = np.unique(y_train)
    votes = np.stack([(y_train[idx] == c).sum(axis=1) for c in classes], axis=1)
    return classes[votes.argmax(axis=1)]


# --------------------------------------------------------------------------- apprentissage en ligne
def online_mean(stream, eta):
    """Estimation en ligne : theta <- theta + eta (x - theta), une observation à la fois.

    Avec ``eta`` constant, c'est une moyenne mobile exponentielle : grand ``eta`` = adaptation
    rapide mais mémoire courte (oubli) et sensibilité au bruit ; petit ``eta`` = inertie.
    Renvoie la trajectoire des estimations (même longueur que ``stream``).
    """
    theta = float(stream[0])
    out = np.empty(len(stream))
    for t, x in enumerate(stream):
        theta += eta * (x - theta)
        out[t] = theta
    return out


# --------------------------------------------------------------------------- renforcement
class GridWorld:
    """Petite grille : l'agent part d'un coin, doit atteindre la sortie en évitant les pièges.

    États : cases (ligne, colonne) numérotées ``r * n_cols + c``. Actions : 0 haut, 1 droite,
    2 bas, 3 gauche. Récompense : -1 par pas, +10 à la sortie, -10 dans un piège (fin d'épisode).
    """

    ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    def __init__(self, n_rows=4, n_cols=5, start=(3, 0), goal=(0, 4), traps=((1, 1), (1, 3), (2, 3)),
                 walls=()):
        self.n_rows, self.n_cols = n_rows, n_cols
        self.start, self.goal = start, goal
        self.traps, self.walls = set(traps), set(walls)
        self.n_states = n_rows * n_cols
        self.n_actions = 4

    def to_state(self, cell):
        return cell[0] * self.n_cols + cell[1]

    def to_cell(self, s):
        return divmod(int(s), self.n_cols)

    def step(self, s, a):
        r, c = self.to_cell(s)
        dr, dc = self.ACTIONS[a]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < self.n_rows and 0 <= nc < self.n_cols) or (nr, nc) in self.walls:
            nr, nc = r, c  # on se cogne au bord ou au mur
        cell = (nr, nc)
        if cell == self.goal:
            return self.to_state(cell), 10.0, True
        if cell in self.traps:
            return self.to_state(cell), -10.0, True
        return self.to_state(cell), -1.0, False


def q_learning(env, n_episodes=300, alpha=0.5, gamma=0.95, epsilon=0.1, max_steps=100, rng=None):
    """Q-learning tabulaire avec exploration epsilon-gloutonne.

    Mise à jour : Q(s,a) <- Q(s,a) + alpha [r + gamma max_a' Q(s',a') - Q(s,a)].
    Renvoie (Q, retours par épisode).
    """
    rng = np.random.default_rng(rng)
    Q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for _ in range(n_episodes):
        s = env.to_state(env.start)
        total = 0.0
        for _ in range(max_steps):
            if rng.random() < epsilon:
                a = int(rng.integers(env.n_actions))
            else:
                best = np.flatnonzero(Q[s] == Q[s].max())
                a = int(rng.choice(best))
            s2, r, done = env.step(s, a)
            target = r if done else r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            total += r
            s = s2
            if done:
                break
        returns.append(total)
    return Q, np.array(returns)


def greedy_rollout(env, Q, max_steps=50):
    """Trajectoire (liste de cases) obtenue en suivant la politique gloutonne argmax_a Q(s, a)."""
    s = env.to_state(env.start)
    path = [env.to_cell(s)]
    for _ in range(max_steps):
        s, _, done = env.step(s, int(np.argmax(Q[s])))
        path.append(env.to_cell(s))
        if done:
            break
    return path


# --------------------------------------------------------------------------- règles d'association
def association_rules(baskets, min_support=0.1, min_confidence=0.5):
    """Règles A -> b (A : 1 ou 2 articles, b : un article) sur une liste de paniers (ensembles).

    support(X) = proportion des paniers contenant X ;
    confiance(A -> b) = support(A u {b}) / support(A) ;
    lift(A -> b) = confiance / support({b}) (> 1 : association positive).
    Renvoie une liste de dictionnaires triée par lift décroissant.
    """
    baskets = [frozenset(b) for b in baskets]
    n = len(baskets)
    items = sorted({i for b in baskets for i in b})

    def support(s):
        return sum(1 for b in baskets if s <= b) / n

    rules = []
    for size in (1, 2):
        for A in combinations(items, size):
            A = frozenset(A)
            sA = support(A)
            if sA < min_support:
                continue
            for b in items:
                if b in A:
                    continue
                sAb = support(A | {b})
                if sAb < min_support:
                    continue
                conf = sAb / sA
                if conf >= min_confidence:
                    rules.append({"si": tuple(sorted(A)), "alors": b, "support": sAb,
                                  "confiance": conf, "lift": conf / support(frozenset([b]))})
    return sorted(rules, key=lambda r: (-r["lift"], -r["confiance"]))


# --------------------------------------------------------------------------- semi-supervisé
def cluster_then_label(X, labeled_idx, y_labeled, n_clusters, rng=0):
    """Semi-supervisé simple : k-moyennes sur toutes les données, puis chaque grappe reçoit
    l'étiquette majoritaire de ses exemples étiquetés (grappe sans étiquette : étiquette du
    centre étiqueté le plus proche). Renvoie les étiquettes propagées à tous les exemples.
    """
    from sklearn.cluster import KMeans

    X = np.asarray(X, dtype=float)
    labeled_idx = np.asarray(labeled_idx)
    y_labeled = np.asarray(y_labeled)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=rng).fit(X)
    clusters = km.labels_
    cluster_label = {}
    for c in range(n_clusters):
        mask = clusters[labeled_idx] == c
        if mask.any():
            vals, counts = np.unique(y_labeled[mask], return_counts=True)
            cluster_label[c] = vals[counts.argmax()]
    for c in range(n_clusters):
        if c not in cluster_label:  # grappe sans aucun exemple étiqueté
            d = np.linalg.norm(X[labeled_idx] - km.cluster_centers_[c], axis=1)
            cluster_label[c] = y_labeled[d.argmin()]
    return np.array([cluster_label[c] for c in clusters])


# --------------------------------------------------------------------------- biais d'échantillonnage
def make_population(n=1_000_000, rng=None):
    """Population électorale fictive : revenu (log-normal) et vote (1 = candidat A).

    Plus le revenu est élevé, plus la probabilité de voter A est grande ; au total, A obtient
    environ 38 % des voix. Renvoie (revenu, vote).
    """
    rng = np.random.default_rng(rng)
    income = rng.lognormal(mean=10, sigma=0.6, size=n)
    z = (np.log(income) - 10) / 0.6
    p_a = 1 / (1 + np.exp(-(-0.6 + 1.3 * z)))
    vote = (rng.random(n) < p_a).astype(int)
    return income, vote


def biased_poll(income, vote, n_sent, rng=None, wealth_bias=0.6, response_rate=0.25,
                nonresponse_bias=0.0):
    """Sondage « à la Literary Digest » : on écrit à ``n_sent`` personnes tirées avec une
    probabilité croissante avec le revenu (annuaires, abonnés...), puis seule une fraction
    répond. ``nonresponse_bias`` > 0 rend les électeurs A plus enclins à répondre.
    Renvoie la proportion de A parmi les réponses et le nombre de réponses.
    """
    rng = np.random.default_rng(rng)
    z = (np.log(income) - np.log(income).mean()) / np.log(income).std()
    w = np.exp(wealth_bias * z)
    w /= w.sum()
    idx = rng.choice(len(income), size=n_sent, replace=False, p=w)
    p_resp = np.clip(response_rate * (1 + nonresponse_bias * (2 * vote[idx] - 1)), 0, 1)
    answered = idx[rng.random(n_sent) < p_resp]
    return float(vote[answered].mean()), len(answered)


# --------------------------------------------------------------------------- pas de repas gratuit
def nfl_off_training_accuracy(learner, n_bits=3, train_idx=(0, 1, 2, 3)):
    """Exactitude hors échantillon d'apprentissage, moyennée sur **toutes** les fonctions
    booléennes de ``n_bits`` variables (2^(2^n_bits) fonctions).

    ``learner(X_train, y_train, X_test)`` renvoie des prédictions 0/1. Le théorème « pas de repas
    gratuit » dit que, sans hypothèse sur la fonction cible, la moyenne vaut exactement 0,5
    quel que soit l'algorithme. Renvoie (moyenne, tableau des exactitudes par fonction).
    """
    X = np.array(list(product([0, 1], repeat=n_bits)))
    n_points = len(X)
    train_idx = np.asarray(train_idx)
    test_idx = np.setdiff1d(np.arange(n_points), train_idx)
    accs = []
    for code in range(2 ** n_points):
        y = np.array([(code >> i) & 1 for i in range(n_points)])
        pred = np.asarray(learner(X[train_idx], y[train_idx], X[test_idx]))
        accs.append(np.mean(pred == y[test_idx]))
    accs = np.array(accs)
    return float(accs.mean()), accs


# --------------------------------------------------------------------------- données du livre
LIFESAT_URL = "https://github.com/ageron/data/raw/main/lifesat/"


def load_lifesat(name="lifesat.csv"):
    """Charge un fichier du jeu « satisfaction de vie » du livre (téléchargé une seule fois).

    ``name`` : ``"lifesat.csv"`` (27 pays, PIB entre 23 500 et 62 500 $),
    ``"lifesat_full.csv"`` (36 pays), ``"oecd_bli.csv"`` (indicateurs du Better Life Index)
    ou ``"gdp_per_capita.csv"`` (PIB par habitant de tous les pays).
    """
    import urllib.request

    import pandas as pd

    from .utils import data_path

    path = data_path("lifesat", name)
    if not path.exists():
        urllib.request.urlretrieve(LIFESAT_URL + name, path)
    return pd.read_csv(path)
