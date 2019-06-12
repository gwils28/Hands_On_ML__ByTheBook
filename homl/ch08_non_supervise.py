"""Chapitre 8 : apprentissage non supervisé « à la main » avec NumPy.

Contenu
-------
- jeux de données jouets du chapitre (cinq blobs, trois ellipses, mélange de trois
  gaussiennes) ;
- k-means de Lloyd avec historique des itérations, initialisation aléatoire ou k-means++,
  relances multiples (``n_init``) et version par mini-lots (Sculley) ;
- coefficients de silhouette ;
- algorithme EM pour un mélange gaussien à covariances pleines (historique complet) ;
- DBSCAN simple (voisinages, instances cœur, propagation des étiquettes) ;
- outils : appariement des étiquettes de clusters aux vraies classes, nombre de paramètres
  d'un mélange gaussien, petits helpers de figures (centroïdes, frontières, ellipses,
  diagrammes de silhouette).

Conventions : ``X`` est une matrice ``(m, n)`` (une instance par ligne), ``C`` une matrice
``(k, n)`` de centroïdes, ``labels`` un vecteur d'entiers de longueur ``m`` (``-1`` désigne
une anomalie pour DBSCAN).
"""

import numpy as np

# --------------------------------------------------------------------------- données


def make_five_blobs(n_samples=2000, random_state=7):
    """Les cinq blobs du chapitre : deux gros blobs diffus et trois petits blobs serrés."""
    from sklearn.datasets import make_blobs

    centers = np.array([[0.2, 2.3], [-1.5, 2.3], [-2.8, 1.8], [-2.8, 2.8], [-2.8, 1.3]])
    stds = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
    return make_blobs(n_samples=n_samples, centers=centers, cluster_std=stds,
                      random_state=random_state)


def make_ellipses(n_samples=1000, random_state=42):
    """Trois clusters ellipsoïdaux de tailles, densités et orientations différentes."""
    from sklearn.datasets import make_blobs

    X1, y1 = make_blobs(n_samples=n_samples, centers=((4, -4), (0, 0)),
                        random_state=random_state)
    X1 = X1 @ np.array([[0.374, 0.95], [0.732, 0.598]])
    X2, y2 = make_blobs(n_samples=n_samples // 4, centers=1, random_state=random_state)
    X2 = X2 + [6, -8]
    return np.r_[X1, X2], np.r_[y1, y2 + 2]


def make_gmm_data(random_state=42):
    """Mélange de trois gaussiennes 2D (500, 500 et 250 instances), comme dans le livre."""
    return make_ellipses(n_samples=1000, random_state=random_state)


# --------------------------------------------------------------------------- k-means


def sq_distances(X, C):
    """Matrice ``(m, k)`` des distances euclidiennes au carré entre instances et centroïdes."""
    X = np.asarray(X, dtype=float)
    C = np.asarray(C, dtype=float)
    d = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
    return np.maximum(d, 0.0)


def assign(X, C):
    """Étape d'étiquetage : indice du centroïde le plus proche de chaque instance."""
    return sq_distances(X, C).argmin(axis=1)


def update_centroids(X, labels, C_old):
    """Étape de mise à jour : chaque centroïde devient la moyenne de ses instances.

    Un cluster vide garde son ancien centroïde.
    """
    C = np.array(C_old, dtype=float, copy=True)
    for j in range(len(C)):
        mask = labels == j
        if mask.any():
            C[j] = X[mask].mean(axis=0)
    return C


def inertia(X, C, labels=None):
    """Inertie : somme des distances au carré de chaque instance à son centroïde."""
    D = sq_distances(X, C)
    if labels is None:
        return float(D.min(axis=1).sum())
    return float(D[np.arange(len(X)), labels].sum())


def kmeans_pp_init(X, k, rng=None, return_probas=False):
    """Initialisation k-means++ (Arthur et Vassilvitskii) dans sa version de base.

    Le premier centroïde est tiré uniformément ; chaque suivant est tiré avec une
    probabilité proportionnelle à ``D(x)^2``, le carré de la distance de ``x`` au plus
    proche centroïde déjà choisi.
    Si ``return_probas`` est vrai, renvoie aussi la liste des distributions utilisées.
    """
    rng = np.random.default_rng(rng)
    X = np.asarray(X, dtype=float)
    m = len(X)
    idx = [rng.integers(m)]
    probas = []
    D2 = sq_distances(X, X[idx]).min(axis=1)
    for _ in range(1, k):
        p = D2 / D2.sum()
        probas.append(p)
        i = rng.choice(m, p=p)
        idx.append(i)
        D2 = np.minimum(D2, sq_distances(X, X[[i]])[:, 0])
    C = X[idx].copy()
    return (C, probas) if return_probas else C


def random_init(X, k, rng=None):
    """Initialisation aléatoire : k instances distinctes tirées au hasard."""
    rng = np.random.default_rng(rng)
    return np.asarray(X, dtype=float)[rng.choice(len(X), size=k, replace=False)].copy()


def kmeans_lloyd(X, k, init="k-means++", max_iter=300, tol=1e-6, rng=None):
    """Algorithme de Lloyd : alterne étiquetage et mise à jour jusqu'à stabilisation.

    Paramètres
    ----------
    init : ``"k-means++"``, ``"random"`` ou tableau ``(k, n)`` de centroïdes initiaux.
    tol : arrêt quand le déplacement total (au carré) des centroïdes passe sous ``tol``.

    Renvoie un dictionnaire : ``centroids``, ``labels``, ``inertia``, ``n_iter`` et
    ``history`` (liste de couples ``(centroïdes, étiquettes)``, le premier élément
    contenant les centroïdes initiaux et ``None`` comme étiquettes) ainsi que
    ``inertias`` (inertie après chaque étiquetage).
    """
    X = np.asarray(X, dtype=float)
    if isinstance(init, str):
        C = kmeans_pp_init(X, k, rng) if init == "k-means++" else random_init(X, k, rng)
    else:
        C = np.array(init, dtype=float, copy=True)
    history = [(C.copy(), None)]
    inertias = []
    labels = None
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        labels = assign(X, C)
        inertias.append(inertia(X, C, labels))
        history.append((C.copy(), labels.copy()))
        C_new = update_centroids(X, labels, C)
        shift = float(((C_new - C) ** 2).sum())
        C = C_new
        history.append((C.copy(), labels.copy()))
        if shift <= tol:
            break
    labels = assign(X, C)
    return {"centroids": C, "labels": labels, "inertia": inertia(X, C, labels),
            "n_iter": n_iter, "history": history, "inertias": inertias}


def kmeans(X, k, n_init=10, init="k-means++", max_iter=300, rng=None):
    """Lance ``kmeans_lloyd`` ``n_init`` fois et garde la solution de plus faible inertie."""
    rng = np.random.default_rng(rng)
    best = None
    for _ in range(n_init):
        res = kmeans_lloyd(X, k, init=init, max_iter=max_iter, rng=rng)
        if best is None or res["inertia"] < best["inertia"]:
            best = res
    return best


def minibatch_kmeans(X, k, batch_size=100, n_steps=200, init="k-means++", rng=None):
    """k-means par mini-lots (Sculley, 2010).

    À chaque pas, on tire un mini-lot, on l'étiquette, puis chaque centroïde se déplace
    vers chacune de ses instances avec un taux ``1 / (nombre d'instances vues par ce
    centroïde)`` : c'est une moyenne mobile qui se fige peu à peu.
    Renvoie ``(centroïdes, historique des inerties complètes)``.
    """
    rng = np.random.default_rng(rng)
    X = np.asarray(X, dtype=float)
    C = kmeans_pp_init(X, k, rng) if init == "k-means++" else random_init(X, k, rng)
    counts = np.zeros(k)
    hist = []
    for _ in range(n_steps):
        batch = X[rng.choice(len(X), size=batch_size, replace=False)]
        lab = assign(batch, C)
        for x, j in zip(batch, lab):
            counts[j] += 1
            eta = 1.0 / counts[j]
            C[j] = (1 - eta) * C[j] + eta * x
        hist.append(inertia(X, C))
    return C, np.array(hist)


# --------------------------------------------------------------------------- silhouette


def silhouette_samples_np(X, labels):
    """Coefficient de silhouette de chaque instance : ``(b - a) / max(a, b)``.

    ``a`` : distance moyenne aux autres instances de son cluster ;
    ``b`` : distance moyenne aux instances du cluster voisin le plus proche.
    Une instance seule dans son cluster reçoit 0 (convention de Scikit-Learn).
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    D = np.sqrt(sq_distances(X, X))
    ks = np.unique(labels)
    m = len(X)
    # somme des distances de chaque instance à chaque cluster
    S = np.stack([D[:, labels == c].sum(1) for c in ks], axis=1)
    sizes = np.array([(labels == c).sum() for c in ks])
    own = np.searchsorted(ks, labels)
    n_own = sizes[own]
    a = S[np.arange(m), own] / np.maximum(n_own - 1, 1)
    means = S / sizes[None, :]
    means[np.arange(m), own] = np.inf
    b = means.min(1)
    s = (b - a) / np.maximum(a, b)
    s[n_own == 1] = 0.0
    return s


# --------------------------------------------------------------------------- mélanges gaussiens


def gaussian_logpdf(X, mean, cov):
    """Log-densité d'une loi normale multivariée ``N(mean, cov)`` en chaque ligne de ``X``."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    n = X.shape[1]
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (X - mean).T)       # (n, m)
    maha = (z ** 2).sum(0)
    logdet = 2 * np.log(np.diag(L)).sum()
    return -0.5 * (n * np.log(2 * np.pi) + logdet + maha)


def _logsumexp(A, axis=1):
    amax = A.max(axis=axis, keepdims=True)
    return (amax + np.log(np.exp(A - amax).sum(axis=axis, keepdims=True))).squeeze(axis)


def gmm_log_joint(X, weights, means, covs):
    """Matrice ``(m, k)`` de ``log(phi_j) + log N(x_i ; mu_j, Sigma_j)``."""
    return np.stack([np.log(w) + gaussian_logpdf(X, mu, S)
                     for w, mu, S in zip(weights, means, covs)], axis=1)


def gmm_score_samples(X, weights, means, covs):
    """Log-densité du mélange en chaque instance (équivalent de ``score_samples``)."""
    return _logsumexp(gmm_log_joint(X, weights, means, covs), axis=1)


def gmm_e_step(X, weights, means, covs):
    """Étape E : responsabilités ``gamma_ij = P(z_i = j | x_i)`` et log-vraisemblance moyenne."""
    A = gmm_log_joint(X, weights, means, covs)
    lse = _logsumexp(A, axis=1)
    return np.exp(A - lse[:, None]), float(lse.mean())


def gmm_m_step(X, resp, reg_covar=1e-6):
    """Étape M : poids, moyennes et covariances pondérés par les responsabilités."""
    Nk = resp.sum(0) + 10 * np.finfo(float).eps
    weights = Nk / len(X)
    means = (resp.T @ X) / Nk[:, None]
    covs = []
    for j in range(resp.shape[1]):
        D = X - means[j]
        S = (resp[:, j, None] * D).T @ D / Nk[j]
        covs.append(S + reg_covar * np.eye(X.shape[1]))
    return weights, means, np.array(covs)


def gmm_em(X, k, n_iter=100, tol=1e-4, init_means=None, rng=None, reg_covar=1e-6):
    """Algorithme EM pour un mélange gaussien à covariances pleines.

    Initialisation : moyennes données (``init_means``) ou ``k`` instances tirées au hasard,
    poids uniformes, covariances égales à la covariance globale des données.
    Arrêt quand la log-vraisemblance moyenne progresse de moins de ``tol``.

    Renvoie un dictionnaire : ``weights``, ``means``, ``covs``, ``resp``, ``log_likelihood``
    (liste des log-vraisemblances moyennes, une par itération), ``history`` (liste de
    triplets ``(weights, means, covs)``, l'état initial en premier) et ``converged``.
    """
    rng = np.random.default_rng(rng)
    X = np.asarray(X, dtype=float)
    m, n = X.shape
    means = (np.array(init_means, dtype=float) if init_means is not None
             else X[rng.choice(m, size=k, replace=False)].copy())
    weights = np.full(k, 1.0 / k)
    covs = np.array([np.cov(X.T) + reg_covar * np.eye(n) for _ in range(k)])
    history = [(weights.copy(), means.copy(), covs.copy())]
    lls = []
    converged = False
    resp = None
    for _ in range(n_iter):
        resp, ll = gmm_e_step(X, weights, means, covs)
        weights, means, covs = gmm_m_step(X, resp, reg_covar)
        history.append((weights.copy(), means.copy(), covs.copy()))
        if lls and abs(ll - lls[-1]) < tol:
            lls.append(ll)
            converged = True
            break
        lls.append(ll)
    resp, ll = gmm_e_step(X, weights, means, covs)
    return {"weights": weights, "means": means, "covs": covs, "resp": resp,
            "log_likelihood": lls, "final_log_likelihood": ll, "history": history,
            "converged": converged}


def gmm_n_params(k, n, covariance_type="full"):
    """Nombre de paramètres libres d'un mélange de ``k`` gaussiennes en dimension ``n``.

    ``k - 1`` poids (ils somment à 1) + ``k n`` moyennes + les covariances :
    ``full`` : ``k n (n + 1) / 2`` ; ``tied`` : ``n (n + 1) / 2`` ; ``diag`` : ``k n`` ;
    ``spherical`` : ``k``.
    """
    cov = {"full": k * n * (n + 1) // 2, "tied": n * (n + 1) // 2, "diag": k * n,
           "spherical": k}[covariance_type]
    return (k - 1) + k * n + cov


def bic_aic(log_likelihood_total, p, m):
    """BIC = log(m) p - 2 log L et AIC = 2 p - 2 log L (``log L`` total, pas moyen)."""
    return np.log(m) * p - 2 * log_likelihood_total, 2 * p - 2 * log_likelihood_total


# --------------------------------------------------------------------------- DBSCAN


def dbscan(X, eps=0.5, min_samples=5):
    """DBSCAN simple, en O(m^2) mémoire.

    1. On compte les voisins de chaque instance dans sa boule de rayon ``eps`` (elle-même
       comprise) ; les instances qui en ont au moins ``min_samples`` sont des *cœurs*.
    2. On propage une étiquette de proche en proche entre cœurs voisins (parcours en
       largeur) ; les non-cœurs voisins d'un cœur reçoivent l'étiquette de ce cluster.
    3. Les instances restantes sont des anomalies (étiquette ``-1``).

    Renvoie ``(labels, core_mask)``.
    """
    X = np.asarray(X, dtype=float)
    m = len(X)
    neigh = sq_distances(X, X) <= eps ** 2
    core = neigh.sum(1) >= min_samples
    labels = np.full(m, -1)
    cluster = 0
    for i in range(m):
        if not core[i] or labels[i] != -1:
            continue
        labels[i] = cluster
        queue = [i]
        while queue:
            j = queue.pop()
            for q in np.flatnonzero(neigh[j]):
                if labels[q] == -1:
                    labels[q] = cluster
                    if core[q]:
                        queue.append(q)
        cluster += 1
    return labels, core


# --------------------------------------------------------------------------- évaluation


def match_labels(y_true, y_pred):
    """Renumérote les clusters de ``y_pred`` pour coller au mieux aux classes ``y_true``.

    Appariement optimal (algorithme hongrois) sur la table de contingence. Les étiquettes
    ``-1`` sont conservées.
    """
    from scipy.optimize import linear_sum_assignment

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ct = np.unique(y_true)
    cp = np.unique(y_pred[y_pred >= 0])
    M = np.array([[np.sum((y_true == t) & (y_pred == p)) for p in cp] for t in ct])
    rows, cols = linear_sum_assignment(-M)
    mapping = {cp[c]: ct[r] for r, c in zip(rows, cols)}
    extra = max(ct.max(), 0) + 1
    out = np.full_like(y_pred, -1)
    for p in cp:
        if p in mapping:
            out[y_pred == p] = mapping[p]
        else:
            out[y_pred == p] = extra
            extra += 1
    return out


def cluster_accuracy(y_true, y_pred):
    """Proportion d'instances bien regroupées après appariement optimal des étiquettes."""
    return float(np.mean(match_labels(y_true, y_pred) == np.asarray(y_true)))


# --------------------------------------------------------------------------- figures


def plot_data(ax, X, color=None, s=2, alpha=0.6):
    """Nuage de points neutre (données non étiquetées)."""
    from .plotting import NEUTRAL

    ax.scatter(X[:, 0], X[:, 1], s=s, color=color or NEUTRAL[500], alpha=alpha,
               edgecolors="none")
    return ax


def plot_centroids(ax, C, color=None, size=110, zorder=5):
    """Centroïdes dessinés comme une croix entourée d'un rond."""
    from .plotting import BG, INK

    C = np.asarray(C)
    ax.scatter(C[:, 0], C[:, 1], marker="o", s=size * 2, color=BG, edgecolors=color or INK,
               linewidths=1.6, zorder=zorder)
    ax.scatter(C[:, 0], C[:, 1], marker="x", s=size * 0.6, color=color or INK, linewidths=2,
               zorder=zorder + 1)
    return ax


def plot_regions(ax, predict, xlim, ylim, n=400, colors=None, boundaries=True, alpha=1.0):
    """Régions (pâles) et frontières d'une fonction ``predict`` de R^2 dans {0..k-1}."""
    from matplotlib.colors import ListedColormap

    from .plotting import NEUTRAL, REGION_LIGHT

    xx, yy = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    zz = np.asarray(predict(np.c_[xx.ravel(), yy.ravel()])).reshape(xx.shape)
    k = int(zz.max()) + 1
    pal = colors or [REGION_LIGHT.colors[j % len(REGION_LIGHT.colors)] for j in range(k)]
    ax.contourf(xx, yy, zz, levels=np.arange(k + 1) - 0.5, cmap=ListedColormap(pal),
                alpha=alpha)
    if boundaries:
        ax.contour(xx, yy, zz, levels=np.arange(k) + 0.5, colors=[NEUTRAL[500]],
                   linewidths=0.9)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    return ax


def plot_ellipse(ax, mean, cov, color, n_std=(1, 2), lw=1.4, ls="-", fill_alpha=0.0):
    """Ellipses de confiance d'une gaussienne 2D (à ``n_std`` écarts-types de Mahalanobis)."""
    from matplotlib.patches import Ellipse

    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    for s in np.atleast_1d(n_std):
        w, h = 2 * s * np.sqrt(vals[1]), 2 * s * np.sqrt(vals[0])
        ax.add_patch(Ellipse(mean, w, h, angle=angle, fc=color if fill_alpha else "none",
                             alpha=fill_alpha if fill_alpha else 1.0, ec=color, lw=lw, ls=ls))
    return ax


def silhouette_diagram(ax, s, labels, colors=None, gap=10):
    """Diagramme de silhouette : un « couteau » par cluster, coefficients triés.

    La hauteur d'un couteau est la taille du cluster, sa largeur les coefficients. La
    ligne pointillée marque le score moyen. Renvoie le score moyen.
    """
    from .plotting import COLORS, INK2

    colors = colors or COLORS
    s = np.asarray(s)
    labels = np.asarray(labels)
    pos = gap
    ticks = []
    for j, c in enumerate(np.unique(labels)):
        v = np.sort(s[labels == c])
        ax.fill_betweenx(np.arange(pos, pos + len(v)), 0, v, color=colors[j % len(colors)],
                         alpha=0.85, lw=0)
        ticks.append(pos + len(v) / 2)
        pos += len(v) + gap
    mean = float(s.mean())
    ax.axvline(mean, color=INK2, ls="--", lw=1.2)
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(c) for c in np.unique(labels)])
    ax.set_ylim(0, pos)
    ax.grid(axis="y", visible=False)
    return mean
