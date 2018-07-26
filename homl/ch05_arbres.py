"""Chapitre 5 : arbres de décision CART écrits « à la main » avec NumPy.

Contenu
-------
- mesures d'impureté : Gini, entropie (en bits), MSE (variance) ;
- ``split_scan`` : coût de toutes les coupures candidates sur une caractéristique (balayage
  trié, en O(m log m)), utile pour dessiner l'impureté en fonction du seuil ;
- ``best_split`` : la meilleure paire (caractéristique, seuil) au sens de CART ;
- ``CARTClassifier`` et ``CARTRegressor`` : construction récursive gloutonne, prédiction,
  probabilités, avec ``max_depth``, ``min_samples_split``, ``min_samples_leaf``,
  ``max_features`` et ``min_impurity_decrease`` ;
- outils de dessin aux couleurs de la charte : ``draw_tree`` (l'arbre lui-même), ``draw_splits``
  (les coupures d'un arbre 2D, style de trait selon la profondeur), ``decision_path``.

Les structures internes imitent l'attribut ``tree_`` de Scikit-Learn (tableaux
``children_left``, ``children_right``, ``feature``, ``threshold``, ``value``, ``impurity``,
``n_node_samples``, numérotation en préordre) : ``tree_arrays`` lit indifféremment un arbre
Scikit-Learn ou un arbre de ce module, ce qui permet de les comparer et de les dessiner avec
le même code.
"""

from dataclasses import dataclass

import numpy as np

LEAF = -1  # même convention que Scikit-Learn (TREE_LEAF)

# --------------------------------------------------------------------------- impuretés


def _proportions(counts):
    counts = np.asarray(counts, dtype=float)
    tot = counts.sum(axis=-1, keepdims=True)
    return counts / np.where(tot == 0, 1, tot)


def gini(counts):
    """Impureté de Gini ``1 - sum_k p_k^2`` à partir des effectifs (ou proportions) par classe.

    Accepte un vecteur (un nœud) ou une matrice (une ligne par nœud).
    """
    p = _proportions(counts)
    return 1.0 - np.sum(p ** 2, axis=-1)


def entropy(counts):
    """Entropie de Shannon en bits ``-sum_{p_k > 0} p_k log2 p_k``."""
    p = _proportions(counts)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0.0)
    return -np.sum(terms, axis=-1) + 0.0


def mse_impurity(y):
    """Impureté d'un nœud de régression : MSE autour de la moyenne (variance)."""
    y = np.asarray(y, dtype=float)
    return float(np.mean((y - y.mean()) ** 2)) if len(y) else 0.0


IMPURITIES = {"gini": gini, "entropy": entropy}


def node_impurity(y, criterion="gini", n_classes=None):
    """Impureté d'un ensemble d'étiquettes ``y`` (classes entières, ou cibles réelles pour "mse")."""
    if criterion in ("mse", "squared_error"):
        return mse_impurity(y)
    n_classes = n_classes or int(np.max(y)) + 1
    return float(IMPURITIES[criterion](np.bincount(y, minlength=n_classes)))


# --------------------------------------------------------------------------- coupures


@dataclass
class SplitScan:
    """Résultat d'un balayage : seuils candidats et grandeurs associées (mêmes indices)."""

    thresholds: np.ndarray
    cost: np.ndarray        #: J(k, t) = m_g/m G_g + m_d/m G_d
    imp_left: np.ndarray
    imp_right: np.ndarray
    n_left: np.ndarray
    n_right: np.ndarray


def split_scan(x, y, criterion="gini", n_classes=None, min_samples_leaf=1):
    """Coût CART de toutes les coupures « x <= t » possibles sur une caractéristique.

    On trie les valeurs une fois, puis on obtient les effectifs (ou les sommes pour la
    régression) à gauche par sommes cumulées : chaque coupure coûte O(1) après le tri, d'où un
    balayage en O(m log m). Les seuils sont les milieux de deux valeurs distinctes consécutives
    (comme Scikit-Learn).
    """
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], np.asarray(y)[order]
    m = len(xs)
    n_left = np.arange(1, m)
    n_right = m - n_left
    if criterion in ("mse", "squared_error"):
        ys = ys.astype(float)
        cs, cs2 = np.cumsum(ys)[:-1], np.cumsum(ys ** 2)[:-1]
        tot, tot2 = ys.sum(), (ys ** 2).sum()
        imp_left = np.maximum(cs2 / n_left - (cs / n_left) ** 2, 0.0)
        imp_right = np.maximum((tot2 - cs2) / n_right - ((tot - cs) / n_right) ** 2, 0.0)
    else:
        n_classes = n_classes or int(np.max(ys)) + 1
        onehot = np.eye(n_classes)[ys]
        left = np.cumsum(onehot, axis=0)[:-1]
        right = onehot.sum(axis=0) - left
        f = IMPURITIES[criterion]
        imp_left, imp_right = f(left), f(right)
    cost = (n_left * imp_left + n_right * imp_right) / m
    valid = (xs[1:] > xs[:-1]) & (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
    thr = xs[:-1] / 2.0 + xs[1:] / 2.0
    thr = np.where(thr == xs[1:], xs[:-1], thr)
    return SplitScan(thr[valid], cost[valid], imp_left[valid], imp_right[valid],
                     n_left[valid], n_right[valid])


def best_split(X, y, criterion="gini", n_classes=None, min_samples_leaf=1, features=None):
    """Meilleure coupure ``(k, t_k, J)`` de CART, ou ``None`` si aucune coupure n'est possible.

    ``features`` : sous-ensemble (ordonné) des caractéristiques à examiner. En cas d'égalité
    stricte des coûts, la première caractéristique examinée l'emporte.
    """
    X = np.asarray(X, dtype=float)
    features = range(X.shape[1]) if features is None else features
    best = None
    for k in features:
        sc = split_scan(X[:, k], y, criterion, n_classes, min_samples_leaf)
        if len(sc.cost) == 0:
            continue
        i = int(np.argmin(sc.cost))
        if best is None or sc.cost[i] < best[2] - 1e-12:
            best = (int(k), float(sc.thresholds[i]), float(sc.cost[i]))
    return best


# --------------------------------------------------------------------------- arbres


class _Tree:
    """Tableaux d'un arbre binaire, numérotation en préordre (racine = 0)."""

    def __init__(self):
        self.children_left, self.children_right = [], []
        self.feature, self.threshold = [], []
        self.value, self.impurity, self.n_node_samples, self.depth = [], [], [], []

    def add(self, value, impurity, n, depth):
        for lst, v in ((self.children_left, LEAF), (self.children_right, LEAF),
                       (self.feature, -2), (self.threshold, -2.0), (self.value, value),
                       (self.impurity, impurity), (self.n_node_samples, n), (self.depth, depth)):
            lst.append(v)
        return len(self.value) - 1

    def freeze(self):
        for name in ("children_left", "children_right", "feature", "n_node_samples", "depth"):
            setattr(self, name, np.array(getattr(self, name), dtype=int))
        for name in ("threshold", "impurity", "value"):
            setattr(self, name, np.array(getattr(self, name), dtype=float))
        self.node_count = len(self.value)
        self.max_depth = int(self.depth.max())
        return self


class _BaseCART:
    criterion = "gini"

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, min_impurity_decrease=0.0, criterion=None,
                 random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        if criterion is not None:
            self.criterion = criterion
        self.random_state = random_state

    # -- à préciser dans les sous-classes
    def _value(self, y):
        raise NotImplementedError

    def _impurity(self, y):
        raise NotImplementedError

    def fit(self, X, y):
        """Fait pousser l'arbre récursivement (algorithme glouton de CART)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self._prepare(y)
        self.n_features_in_ = X.shape[1]
        self._rng = np.random.default_rng(self.random_state)
        self._m_total = len(y)
        self.tree_ = _Tree()
        self._grow(X, y, depth=0)
        self.tree_.freeze()
        return self

    def _prepare(self, y):
        pass

    def _candidate_features(self):
        n = self.n_features_in_
        if self.max_features is None:
            return list(range(n))
        k = self.max_features if isinstance(self.max_features, int) else max(
            1, int(self.max_features * n))
        return list(self._rng.permutation(n)[:k])

    def _grow(self, X, y, depth):
        t = self.tree_
        imp = self._impurity(y)
        node = t.add(self._value(y), imp, len(y), depth)
        if (imp <= 1e-12 or len(y) < self.min_samples_split
                or len(y) < 2 * self.min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node
        split = best_split(X, y, self.criterion, getattr(self, "n_classes_", None),
                           self.min_samples_leaf, self._candidate_features())
        if split is None:
            return node
        k, thr, cost = split
        gain = len(y) / self._m_total * (imp - cost)  # baisse d'impureté pondérée
        if gain + 1e-12 < self.min_impurity_decrease:
            return node
        go_left = X[:, k] <= thr
        t.feature[node], t.threshold[node] = k, thr
        t.children_left[node] = self._grow(X[go_left], y[go_left], depth + 1)
        t.children_right[node] = self._grow(X[~go_left], y[~go_left], depth + 1)
        return node

    def apply(self, X):
        """Numéro de la feuille atteinte par chaque instance."""
        X = np.asarray(X, dtype=float)
        t = self.tree_
        node = np.zeros(len(X), dtype=int)
        active = t.children_left[node] != LEAF
        while active.any():
            idx = np.where(active)[0]
            nd = node[idx]
            left = X[idx, t.feature[nd]] <= t.threshold[nd]
            node[idx] = np.where(left, t.children_left[nd], t.children_right[nd])
            active = t.children_left[node] != LEAF
        return node

    def get_depth(self):
        return self.tree_.max_depth

    def get_n_leaves(self):
        return int(np.sum(self.tree_.children_left == LEAF))


class CARTClassifier(_BaseCART):
    """Arbre de classification CART (impureté ``"gini"`` ou ``"entropy"``).

    ``tree_.value`` contient les **effectifs** par classe de chaque nœud.
    """

    def _prepare(self, y):
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)

    def fit(self, X, y):
        y = np.asarray(y).ravel()
        classes, y_idx = np.unique(y, return_inverse=True)
        super().fit(X, y_idx)
        self.classes_ = classes
        return self

    def _value(self, y):
        return np.bincount(y, minlength=self.n_classes_).astype(float)

    def _impurity(self, y):
        return float(IMPURITIES[self.criterion](self._value(y)))

    def predict_proba(self, X):
        counts = self.tree_.value[self.apply(X)]
        return counts / counts.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))


class CARTRegressor(_BaseCART):
    """Arbre de régression CART : chaque feuille prédit la moyenne de ses cibles (critère MSE)."""

    criterion = "mse"

    def _value(self, y):
        return float(np.mean(y))

    def _impurity(self, y):
        return mse_impurity(y)

    def predict(self, X):
        return self.tree_.value[self.apply(X)]

    def score(self, X, y):
        y = np.asarray(y, dtype=float).ravel()
        r = y - self.predict(X)
        return float(1 - np.sum(r ** 2) / np.sum((y - y.mean()) ** 2))


# --------------------------------------------------------------------------- élagage


def chi2_pvalue(counts_left, counts_right):
    """p-valeur du test du khi-deux d'indépendance entre « côté de la coupure » et classe.

    Hypothèse nulle : la coupure n'apporte rien, les classes se répartissent au hasard entre
    les deux enfants. Une grande p-valeur signale une coupure due au hasard.
    """
    from scipy.stats import chi2

    obs = np.vstack([counts_left, counts_right]).astype(float)
    obs = obs[:, obs.sum(axis=0) > 0]
    if obs.shape[1] < 2:
        return 1.0
    expected = obs.sum(axis=1, keepdims=True) * obs.sum(axis=0, keepdims=True) / obs.sum()
    stat = float(np.sum((obs - expected) ** 2 / expected))
    return float(chi2.sf(stat, df=obs.shape[1] - 1))


def prune_chi2(model, p_threshold=0.05):
    """Élagage statistique d'un ``CARTClassifier`` (copie élaguée renvoyée).

    On remonte l'arbre : tout nœud dont les deux enfants sont des feuilles est supprimé (il
    devient une feuille) si la p-valeur du test du khi-deux de sa coupure dépasse
    ``p_threshold``. On recommence jusqu'à ce qu'aucun nœud ne soit plus supprimable.
    """
    import copy

    t = model.tree_
    left, right = t.children_left.copy(), t.children_right.copy()
    changed = True
    while changed:
        changed = False
        for i in range(len(left)):
            if left[i] == LEAF or left[left[i]] != LEAF or left[right[i]] != LEAF:
                continue
            if chi2_pvalue(t.value[left[i]], t.value[right[i]]) > p_threshold:
                left[i] = right[i] = LEAF
                changed = True
    # reconstruction compacte en préordre (on oublie les nœuds devenus inaccessibles)
    new = _Tree()

    def rec(i, depth):
        j = new.add(t.value[i], t.impurity[i], t.n_node_samples[i], depth)
        if left[i] != LEAF:
            new.feature[j], new.threshold[j] = t.feature[i], t.threshold[i]
            new.children_left[j] = rec(left[i], depth + 1)
            new.children_right[j] = rec(right[i], depth + 1)
        return j

    rec(0, 0)
    pruned = copy.copy(model)
    pruned.tree_ = new.freeze()
    return pruned


# --------------------------------------------------------------------------- lecture commune


@dataclass
class TreeArrays:
    left: np.ndarray
    right: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    value: np.ndarray       #: effectifs par classe (n_nœuds, n_classes) ou moyennes (n_nœuds,)
    impurity: np.ndarray
    n_samples: np.ndarray
    depth: np.ndarray
    is_classifier: bool

    @property
    def n_nodes(self):
        return len(self.left)

    def is_leaf(self, i):
        return self.left[i] == LEAF


def _depths(left, right):
    depth = np.zeros(len(left), dtype=int)
    for i in range(len(left)):  # préordre : un parent précède toujours ses enfants
        if left[i] != LEAF:
            depth[left[i]] = depth[right[i]] = depth[i] + 1
    return depth


def tree_arrays(model):
    """Tableaux d'un arbre entraîné (Scikit-Learn ou ce module), sous une forme commune."""
    t = model.tree_
    left, right = np.asarray(t.children_left), np.asarray(t.children_right)
    is_clf = hasattr(model, "classes_")
    if isinstance(model, _BaseCART):
        value = t.value
        depth = t.depth
    else:
        v = np.asarray(t.value)[:, 0, :]
        if is_clf:
            # depuis Scikit-Learn 1.4, value contient des proportions : on revient aux effectifs
            if np.allclose(v.sum(axis=1), 1.0):
                v = v * np.asarray(t.weighted_n_node_samples)[:, None]
            value = np.round(v, 6)
        else:
            value = v[:, 0]
        depth = _depths(left, right)
    return TreeArrays(left, right, np.asarray(t.feature), np.asarray(t.threshold), value,
                      np.asarray(t.impurity), np.asarray(t.n_node_samples), depth, is_clf)


def decision_path(model, x):
    """Liste des nœuds traversés par l'instance ``x`` (de la racine à la feuille)."""
    a = tree_arrays(model)
    x = np.asarray(x, dtype=float).ravel()
    path, i = [0], 0
    while a.left[i] != LEAF:
        i = a.left[i] if x[a.feature[i]] <= a.threshold[i] else a.right[i]
        path.append(int(i))
    return path


def same_structure(a, b, atol=1e-5):
    """Vrai si deux arbres ont les mêmes nœuds, coupures et valeurs (à ``atol`` près)."""
    A, B = tree_arrays(a), tree_arrays(b)
    if A.n_nodes != B.n_nodes:
        return False
    internal = A.left != LEAF
    return (np.array_equal(A.left, B.left) and np.array_equal(A.right, B.right)
            and np.array_equal(A.feature[internal], B.feature[internal])
            and np.allclose(A.threshold[internal], B.threshold[internal], atol=atol)
            and np.allclose(A.value, B.value, atol=atol)
            and np.allclose(A.impurity, B.impurity, atol=atol))


def export_rules(model, feature_names=None, class_names=None, decimals=2):
    """Règles de décision lisibles, une ligne par feuille (« SI ... ET ... ALORS ... »)."""
    a = tree_arrays(model)
    names = feature_names or [f"x{k}" for k in range(int(a.feature.max()) + 1)]
    rules = []

    def fmt(v):
        return f"{v:.{decimals}f}".replace(".", ",")

    def rec(i, conds):
        if a.left[i] == LEAF:
            if a.is_classifier:
                k = int(np.argmax(a.value[i]))
                out = class_names[k] if class_names is not None else str(k)
                p = a.value[i][k] / a.value[i].sum()
                concl = f"{out} (p = {fmt(p)}, {a.n_samples[i]} instances)"
            else:
                concl = f"y = {fmt(a.value[i])} ({a.n_samples[i]} instances)"
            rules.append(("SI " + " ET ".join(conds) if conds else "TOUJOURS") + " ALORS " + concl)
            return
        f, t = names[a.feature[i]], fmt(a.threshold[i])
        rec(a.left[i], conds + [f"{f} <= {t}"])
        rec(a.right[i], conds + [f"{f} > {t}"])

    rec(0, [])
    return rules


# --------------------------------------------------------------------------- dessin


def _mix(c1, c2, w):
    """Mélange de deux couleurs : ``w`` = 0 donne c1, 1 donne c2."""
    from matplotlib.colors import to_rgb

    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    return tuple((1 - w) * a + w * b)


def _layout(a):
    """Abscisses des nœuds : feuilles régulièrement espacées, parent au milieu de ses enfants."""
    x = np.zeros(a.n_nodes)
    counter = [0]

    def rec(i):
        if a.left[i] == LEAF:
            x[i] = counter[0]
            counter[0] += 1
        else:
            rec(a.left[i])
            rec(a.right[i])
            x[i] = (x[a.left[i]] + x[a.right[i]]) / 2

    rec(0)
    return x, counter[0]


def node_color(a, i, vmin=None, vmax=None):
    """Couleur de remplissage d'un nœud : teinte de la classe majoritaire, intensité = pureté
    (classification), ou carte séquentielle de la charte selon la valeur (régression)."""
    from .plotting import BG, COLORS, SEQ

    if a.is_classifier:
        p = np.sort(a.value[i] / a.value[i].sum())[::-1]
        second = p[1] if len(p) > 1 else 0.0
        w = (p[0] - second) / (1 - second) if second < 1 else 0.0
        k = int(np.argmax(a.value[i]))
        return _mix(BG, COLORS[k % len(COLORS)], 0.08 + 0.62 * w)
    vmin = a.value.min() if vmin is None else vmin
    vmax = a.value.max() if vmax is None else vmax
    z = 0.0 if vmax == vmin else (a.value[i] - vmin) / (vmax - vmin)
    return SEQ(0.08 + 0.5 * z)


def draw_tree(model, ax=None, feature_names=None, class_names=None, highlight=None,
              fontsize=8.5, decimals=2, show=("impurity", "samples", "value", "class"),
              criterion_name=None, node_w=None, node_h=0.62, level_gap=1.0, compact=False):
    """Dessine un arbre entraîné aux couleurs de la charte.

    - ``highlight`` : liste de nœuds à mettre en évidence (un chemin de décision, par exemple) ;
    - ``show`` : informations affichées dans chaque nœud ;
    - ``compact=True`` : petits disques sans texte (pour les grands arbres).

    Le test d'un nœud interne (« caractéristique <= seuil ») est écrit en gras ; la branche de
    gauche correspond à « oui », celle de droite à « non ».
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    from .plotting import AMBER, BG, INK, INK2, NEUTRAL, SECONDARY, MONO_FONT

    a = tree_arrays(model)
    names = feature_names or [f"x{k}" for k in range(max(int(a.feature.max()) + 1, 1))]
    crit = criterion_name or (getattr(model, "criterion", "gini") if a.is_classifier else "mse")
    crit = {"squared_error": "mse"}.get(crit, crit)
    x, n_leaves = _layout(a)
    highlight = set(highlight or [])
    if ax is None:
        w = max(4, (1.0 if compact else 2.3) * n_leaves)
        _, ax = plt.subplots(figsize=(min(w, 16), 1.0 + 1.25 * (a.depth.max() + 1)
                                      * (0.55 if compact else 1)))
    nw = node_w or 0.9
    y = -a.depth * level_gap * (1.0 if not compact else 0.6)

    def fmt(v):
        return f"{v:.{decimals}f}".replace(".", ",")

    # arêtes
    for i in range(a.n_nodes):
        if a.left[i] == LEAF:
            continue
        for j, lab in ((a.left[i], "oui"), (a.right[i], "non")):
            hl = i in highlight and j in highlight
            ax.plot([x[i], x[j]], [y[i], y[j]], color=AMBER if hl else NEUTRAL[400],
                    lw=2.6 if hl else 1.1, zorder=1)
            if i == 0 and not compact:
                ax.text((x[i] + x[j]) / 2, (y[i] + y[j]) / 2, lab, ha="center", va="center",
                        fontsize=fontsize - 1, color=INK2, fontstyle="italic",
                        bbox=dict(fc=BG, ec="none", pad=1.0))
    # nœuds
    for i in range(a.n_nodes):
        fc = node_color(a, i)
        ec = SECONDARY[700] if i in highlight else NEUTRAL[500]
        lw = 2.2 if i in highlight else 0.8
        if compact:
            ax.scatter([x[i]], [y[i]], s=60, color=[fc], edgecolors=[ec], linewidths=lw, zorder=3)
            continue
        lines = []
        if a.left[i] != LEAF:
            lines.append(f"{names[a.feature[i]]} <= {fmt(a.threshold[i])}")
        if "impurity" in show:
            lines.append(f"{crit} = {fmt(a.impurity[i]) if crit != 'mse' else f'{a.impurity[i]:.4f}'.replace('.', ',')}")
        if "samples" in show:
            lines.append(f"instances = {a.n_samples[i]}")
        if "value" in show:
            if a.is_classifier:
                lines.append("effectifs = [" + ", ".join(str(int(round(v))) for v in a.value[i]) + "]")
            else:
                lines.append(f"valeur = {fmt(a.value[i])}")
        if "class" in show and a.is_classifier:
            k = int(np.argmax(a.value[i]))
            lines.append(f"classe = {class_names[k] if class_names is not None else k}")
        h = node_h * (len(lines) / 4.0) if len(lines) else node_h
        ax.add_patch(FancyBboxPatch((x[i] - nw / 2, y[i] - h / 2), nw, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec,
                                    lw=lw, zorder=2))
        for r, s in enumerate(lines):
            bold = r == 0 and a.left[i] != LEAF
            ax.text(x[i], y[i] + h / 2 - (r + 0.5) * h / len(lines), s, ha="center",
                    va="center", fontsize=fontsize, color=INK, zorder=4,
                    fontweight="bold" if bold else "normal",
                    fontfamily=MONO_FONT if not bold else None)
    pad = 0.6
    ax.set_xlim(x.min() - pad, x.max() + pad)
    top = node_h * 0.9 if not compact else 0.3
    ax.set_ylim(y.min() - top, y.max() + top)
    ax.axis("off")
    ax.grid(False)
    return ax


def draw_splits(ax, model, xlim, ylim, max_depth=None, styles=None, color=None, lw=None,
                label_depths=False):
    """Trace les coupures d'un arbre à 2 caractéristiques, chacune limitée à sa région.

    Le style de trait dépend de la profondeur du nœud : trait plein épais pour la racine, tirets
    pour la profondeur 1, pointillés pour la profondeur 2, etc.
    """
    from .plotting import INK, INK2

    a = tree_arrays(model)
    styles = styles or ["-", "--", ":", (0, (1, 3)), (0, (1, 5))]
    widths = [2.4, 1.8, 1.4, 1.1, 0.9]

    def rec(i, x0, x1, y0, y1):
        if a.left[i] == LEAF or (max_depth is not None and a.depth[i] >= max_depth):
            return
        d = min(a.depth[i], len(styles) - 1)
        kw = dict(color=color or (INK if a.depth[i] == 0 else INK2), ls=styles[d],
                  lw=lw or widths[min(d, len(widths) - 1)], zorder=4)
        t = a.threshold[i]
        if a.feature[i] == 0:
            ax.plot([t, t], [y0, y1], **kw)
            rec(a.left[i], x0, t, y0, y1)
            rec(a.right[i], t, x1, y0, y1)
        else:
            ax.plot([x0, x1], [t, t], **kw)
            rec(a.left[i], x0, x1, y0, t)
            rec(a.right[i], x0, x1, t, y1)

    rec(0, xlim[0], xlim[1], ylim[0], ylim[1])
    return ax

