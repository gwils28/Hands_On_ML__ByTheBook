"""Chapitre 7 : réduction de dimension. Implémentations « à la main » et helpers de figures.

Contenu :

- malédiction de la dimension : distances entre points aléatoires d'un hypercube, part des
  points proches du bord, contraste des plus proches voisins ;
- jeux de données jouets : nuage 3D proche d'un plan, rouleau suisse et ses deux étiquetages ;
- ACP (PCA) par SVD (``PCASVD``), avec projection, reconstruction et variance expliquée,
  et ACP par diagonalisation de la matrice de covariance (pour comparaison) ;
- projection aléatoire : borne de Johnson-Lindenstrauss, matrices gaussienne et creuse,
  mesure de la distorsion des distances ;
- LLE simplifié (poids de reconstruction locaux, puis plongement par vecteurs propres) ;
- MDS classique et Isomap simplifié (distances géodésiques + MDS classique) ;
- alignement de deux nuages (Procuste) pour comparer des plongements définis à une isométrie
  près.

Toutes les fonctions travaillent sur des tableaux NumPy de forme ``(m, n)`` : ``m`` instances,
``n`` caractéristiques.
"""

import numpy as np

# --------------------------------------------------------------------------- malédiction


def mean_random_distance(dim, n_pairs=2000, rng=None):
    """Distance euclidienne moyenne entre deux points tirés uniformément dans ``[0, 1]^dim``.

    Renvoie aussi l'écart type, pour montrer que les distances se concentrent autour de leur
    moyenne quand la dimension augmente.
    """
    rng = np.random.default_rng(rng)
    a = rng.random((n_pairs, dim))
    b = rng.random((n_pairs, dim))
    d = np.sqrt(((a - b) ** 2).sum(axis=1))
    return d.mean(), d.std()


def frac_near_border(dim, eps=0.001):
    """Probabilité qu'un point uniforme de ``[0, 1]^dim`` soit à moins de ``eps`` d'une face.

    Le point est loin de toutes les faces si chaque coordonnée tombe dans ``[eps, 1 - eps]``,
    ce qui arrive avec probabilité ``(1 - 2 eps)^dim`` ; on renvoie le complément.
    """
    return 1.0 - (1.0 - 2.0 * eps) ** np.asarray(dim, dtype=float)


def nn_contrast(X, n_queries=200, rng=None):
    """Contraste relatif ``(d_max - d_min) / d_min`` des distances d'une requête au jeu ``X``.

    On tire ``n_queries`` requêtes uniformes de même dimension que ``X`` et l'on renvoie le
    contraste moyen. Un contraste proche de 0 signifie que le plus proche voisin n'est guère
    plus proche que le plus lointain : la notion de voisinage perd son sens.
    """
    rng = np.random.default_rng(rng)
    Q = rng.random((n_queries, X.shape[1]))
    D = np.sqrt(((Q[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    dmin, dmax = D.min(1), D.max(1)
    return float(np.mean((dmax - dmin) / dmin))


def n_points_for_spacing(dim, spacing=0.1):
    """Nombre de points d'une grille régulière de pas ``spacing`` dans ``[0, 1]^dim``.

    Ordre de grandeur du nombre d'instances nécessaire pour que toute région de taille
    ``spacing`` contienne un exemple : ``(1 / spacing)^dim``, exponentiel en la dimension.
    """
    return (1.0 / spacing) ** np.asarray(dim, dtype=float)


# --------------------------------------------------------------------------- jeux jouets


def make_3d_near_plane(m=60, noise=0.1, rng=42):
    """Nuage 3D proche d'un plan (incliné), à la manière de la figure 7-2 du livre.

    Les points suivent une ellipse aplatie dans le plan engendré par deux directions, plus un
    petit bruit perpendiculaire.
    """
    rng = np.random.default_rng(rng)
    angles = rng.random(m) * 3 * np.pi / 2 - 0.5
    X = np.empty((m, 3))
    X[:, 0] = np.cos(angles) + np.sin(angles) / 2 + noise * rng.standard_normal(m) / 2
    X[:, 1] = np.sin(angles) * 0.7 + noise * rng.standard_normal(m) / 2
    X[:, 2] = X[:, 0] * 0.1 + X[:, 1] * 0.3 + noise * rng.standard_normal(m)
    return X


def swiss_roll_labels(X, t, kind="unrolled", t_cut=9.5):
    """Deux étiquetages binaires du rouleau suisse (à la manière de la figure 7-6).

    - ``"unrolled"`` : classe positive si la position déroulée ``t`` dépasse ``t_cut`` ;
      frontière compliquée en 3D (une nappe enroulée) mais droite une fois déroulé ;
    - ``"plane"`` : classe positive si ``x1 > 5`` ; frontière plane en 3D mais morcelée une fois
      déroulé.
    """
    if kind == "unrolled":
        return np.asarray(t) > t_cut
    if kind == "plane":
        return X[:, 0] > 5
    raise ValueError("kind doit valoir 'unrolled' ou 'plane'")


# --------------------------------------------------------------------------- ACP


class PCASVD:
    """ACP par décomposition en valeurs singulières, écrite à la main.

    Paramètres
    ----------
    n_components : int, float ou None
        nombre de composantes à garder ; un flottant dans ``]0, 1[`` désigne la part de
        variance à préserver (comme dans Scikit-Learn) ; ``None`` garde tout.

    Attributs après ``fit``
    -----------------------
    mean_ : moyenne de chaque caractéristique (le centrage est fait ici) ;
    components_ : les ``d`` premiers axes principaux, en lignes (``W_d`` transposée) ;
    singular_values_, explained_variance_, explained_variance_ratio_ ;
    n_components_ : la dimension retenue.

    Les signes des axes sont fixés (convention : la plus grande coordonnée en valeur absolue
    de chaque axe est positive), car la SVD ne les détermine pas.
    """

    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        m = X.shape[0]
        self.mean_ = X.mean(axis=0)
        U, s, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        Vt = fix_signs(Vt)
        var = s ** 2 / (m - 1)
        ratio = var / var.sum()
        d = choose_dimension(ratio, self.n_components)
        self.components_ = Vt[:d]
        self.singular_values_ = s[:d]
        self.explained_variance_ = var[:d]
        self.explained_variance_ratio_ = ratio[:d]
        self.all_explained_variance_ratio_ = ratio
        self.n_components_ = d
        return self

    def transform(self, X):
        """Projection sur les ``d`` premiers axes : ``X_d = (X - mu) W_d``."""
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        """Reconstruction dans l'espace d'origine : ``X_rec = X_d W_d^T + mu``."""
        return np.asarray(Z) @ self.components_ + self.mean_


def fix_signs(Vt):
    """Oriente chaque ligne de ``Vt`` pour que sa plus grande coordonnée (en valeur absolue)
    soit positive. Rend le résultat de la SVD reproductible et comparable."""
    Vt = np.array(Vt, dtype=float, copy=True)
    idx = np.argmax(np.abs(Vt), axis=1)
    signs = np.sign(Vt[np.arange(len(Vt)), idx])
    signs[signs == 0] = 1
    return Vt * signs[:, None]


def choose_dimension(ratio, n_components):
    """Dimension retenue à partir des ratios de variance expliquée (triés décroissants).

    ``n_components`` entier : renvoyé tel quel ; flottant dans ``]0, 1[`` : plus petit ``d``
    tel que la variance cumulée atteigne ce seuil ; ``None`` : toutes les composantes.
    """
    if n_components is None:
        return len(ratio)
    if isinstance(n_components, (float, np.floating)) and 0 < n_components < 1:
        cumsum = np.cumsum(ratio)
        return int(np.searchsorted(cumsum, n_components - 1e-12) + 1)
    return int(n_components)


def pca_eigh(X, d):
    """ACP par diagonalisation de la matrice de covariance (méthode « manuel de statistique »).

    Renvoie ``(components, variances)`` : les ``d`` vecteurs propres de plus grandes valeurs
    propres (en lignes, signes fixés) et ces valeurs propres. Équivalente à la SVD, mais forme
    explicitement la matrice ``n x n`` de covariance (moins précis, plus coûteux si ``n`` est
    grand).
    """
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    C = Xc.T @ Xc / (len(X) - 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1][:d]
    return fix_signs(vecs[:, order].T), vals[order]


def randomized_pca(X, d, n_oversamples=10, n_iter=4, rng=None):
    """ACP randomisée (algorithme de Halko, Martinsson et Tropp), écrite à la main.

    1. on tire une matrice gaussienne ``Omega`` (n x (d + p)) et l'on calcule ``Y = X_c Omega`` :
       ses colonnes sont des combinaisons aléatoires des colonnes de ``X_c``, donc vivent
       surtout dans le sous-espace dominant ;
    2. quelques itérations de puissance ``Y <- X_c X_c^T Y`` (avec réorthonormalisation QR)
       accentuent encore les grandes directions ;
    3. ``Q`` = base orthonormée de ``Y`` ; on fait la SVD exacte de la petite matrice
       ``B = Q^T X_c`` ((d + p) x n), bon marché.

    Renvoie ``(components, singular_values, mean)`` (``d`` axes en lignes, signes fixés).
    """
    rng = np.random.default_rng(rng)
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    Xc = X - mean
    k = d + n_oversamples
    Y = Xc @ rng.standard_normal((X.shape[1], k))
    for _ in range(n_iter):
        Q, _ = np.linalg.qr(Y)
        Y = Xc @ (Xc.T @ Q)
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ Xc
    _, s, Vt = np.linalg.svd(B, full_matrices=False)
    return fix_signs(Vt[:d]), s[:d], mean


def reconstruction_mse(X, X_rec):
    """Erreur de reconstruction : moyenne (sur les instances) du carré de la distance."""
    return float(np.mean(np.sum((np.asarray(X) - np.asarray(X_rec)) ** 2, axis=1)))


def principal_angles_cos(A, B):
    """Cosinus des angles principaux entre les sous-espaces engendrés par les lignes de ``A``
    et de ``B`` (lignes orthonormées). Des valeurs proches de 1 : sous-espaces quasi égaux,
    même si les vecteurs de base diffèrent (signe, rotation)."""
    return np.linalg.svd(np.asarray(A) @ np.asarray(B).T, compute_uv=False)


# --------------------------------------------------------------------------- projection aléatoire


def jl_min_dim(m, eps=0.1):
    """Dimension minimale de Johnson-Lindenstrauss : ``d >= 4 ln(m) / (eps^2/2 - eps^3/3)``.

    Garantit, avec forte probabilité, que toutes les distances au carré entre ``m`` points sont
    préservées à un facteur ``1 +- eps`` près. Ne dépend pas de la dimension d'origine.
    """
    m = np.asarray(m, dtype=float)
    eps = np.asarray(eps, dtype=float)
    return (4 * np.log(m) / (eps ** 2 / 2 - eps ** 3 / 3)).astype(int)


def gaussian_projection_matrix(d, n, rng=None):
    """Matrice ``P`` (d x n) de coefficients gaussiens de moyenne 0 et de variance ``1/d``."""
    rng = np.random.default_rng(rng)
    return rng.standard_normal((d, n)) / np.sqrt(d)


def sparse_projection_matrix(d, n, density=None, rng=None):
    """Matrice de projection creuse (version dense pour la simplicité).

    Chaque coefficient est non nul avec probabilité ``r = density`` (par défaut ``1/sqrt(n)``),
    et vaut alors ``+v`` ou ``-v`` avec ``v = 1/sqrt(d r)`` (même variance ``1/d`` qu'au cas
    gaussien).
    """
    rng = np.random.default_rng(rng)
    r = 1 / np.sqrt(n) if density is None else density
    v = 1 / np.sqrt(d * r)
    mask = rng.random((d, n)) < r
    signs = rng.choice([-1.0, 1.0], size=(d, n))
    return mask * signs * v


def squared_distance_ratios(X, X_red, n_pairs=2000, rng=None):
    """Rapports ``||P x_i - P x_j||^2 / ||x_i - x_j||^2`` sur des paires tirées au hasard.

    Un rapport de 1 signifie une distance parfaitement préservée ; le lemme de
    Johnson-Lindenstrauss promet que tous restent dans ``[1 - eps, 1 + eps]``.
    """
    rng = np.random.default_rng(rng)
    m = len(X)
    i = rng.integers(0, m, n_pairs)
    j = rng.integers(0, m, n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    num = np.sum((X_red[i] - X_red[j]) ** 2, axis=1)
    den = np.sum((X[i] - X[j]) ** 2, axis=1)
    return num / den


# --------------------------------------------------------------------------- LLE


def knn_indices(X, k):
    """Indices des ``k`` plus proches voisins de chaque point (lui-même exclu)."""
    sq = np.sum(X ** 2, axis=1)
    D = sq[:, None] + sq[None, :] - 2 * X @ X.T
    np.fill_diagonal(D, np.inf)
    return np.argsort(D, axis=1)[:, :k]


def lle_weights(X, k=10, reg=1e-3):
    """Étape 1 du LLE : poids ``w_ij`` qui reconstruisent chaque point par ses ``k`` voisins.

    Pour chaque ``x_i`` on minimise ``||x_i - sum_j w_ij x_j||^2`` sous la contrainte
    ``sum_j w_ij = 1``. Solution : résoudre ``G w = 1`` avec ``G`` la matrice de Gram locale
    ``G_ab = (x_i - x_a) . (x_i - x_b)``, régularisée par ``reg * trace(G)``, puis normaliser.
    Renvoie la matrice ``W`` (m x m, creuse dans les faits) et les indices des voisins.
    """
    X = np.asarray(X, dtype=float)
    m = len(X)
    nbrs = knn_indices(X, k)
    W = np.zeros((m, m))
    for i in range(m):
        Zi = X[nbrs[i]] - X[i]
        G = Zi @ Zi.T
        G = G + np.eye(k) * reg * max(np.trace(G), 1e-12)
        w = np.linalg.solve(G, np.ones(k))
        W[i, nbrs[i]] = w / w.sum()
    return W, nbrs


def lle_embedding(W, d=2):
    """Étape 2 du LLE : positions ``Z`` qui respectent au mieux les poids ``W``.

    On minimise ``sum_i ||z_i - sum_j w_ij z_j||^2 = trace(Z^T M Z)`` avec
    ``M = (I - W)^T (I - W)``, sous les contraintes ``Z`` centré et ``Z^T Z / m = I`` (sinon la
    solution triviale ``Z = 0`` gagnerait). Solution : les vecteurs propres de ``M`` associés
    aux ``d`` plus petites valeurs propres, après avoir écarté la toute première (vecteur
    constant, valeur propre nulle).
    """
    m = len(W)
    IW = np.eye(m) - W
    M = IW.T @ IW
    vals, vecs = np.linalg.eigh(M)
    return vecs[:, 1:d + 1] * np.sqrt(m), vals[1:d + 1]


class SimpleLLE:
    """LLE simplifié (dense, donc pour quelques milliers de points au plus)."""

    def __init__(self, n_components=2, n_neighbors=10, reg=1e-3):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.reg = reg

    def fit_transform(self, X):
        self.W_, self.neighbors_ = lle_weights(X, self.n_neighbors, self.reg)
        Z, self.eigenvalues_ = lle_embedding(self.W_, self.n_components)
        self.embedding_ = Z
        return Z


# --------------------------------------------------------------------------- MDS et Isomap


def pairwise_distances_np(X):
    """Matrice des distances euclidiennes entre toutes les lignes de ``X``."""
    sq = np.sum(X ** 2, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
    np.fill_diagonal(D2, 0)
    return np.sqrt(D2)


def classical_mds(D, d=2):
    """MDS classique (Torgerson) : points en dimension ``d`` dont les distances imitent ``D``.

    On double-centre les carrés des distances, ``B = -1/2 J D^2 J`` avec ``J = I - 11^T/m``,
    ce qui redonne la matrice des produits scalaires des points centrés ; ses ``d`` plus
    grands vecteurs propres, multipliés par la racine des valeurs propres, donnent les
    coordonnées. Si ``D`` provient vraiment de points en dimension ``d``, on les retrouve à
    une isométrie près.
    """
    D = np.asarray(D, dtype=float)
    m = len(D)
    J = np.eye(m) - np.ones((m, m)) / m
    B = -0.5 * J @ (D ** 2) @ J
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1][:d]
    vals, vecs = vals[order], vecs[:, order]
    return vecs * np.sqrt(np.maximum(vals, 0))


def geodesic_distances(X, k=10):
    """Distances géodésiques approchées : plus courts chemins dans le graphe des ``k`` voisins.

    Chaque arête relie un point à l'un de ses voisins et porte leur distance euclidienne.
    (Le livre parle du nombre de nœuds sur le chemin ; on pondère ici par la longueur des
    arêtes, comme Scikit-Learn.)
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    X = np.asarray(X, dtype=float)
    m = len(X)
    nbrs = knn_indices(X, k)
    rows = np.repeat(np.arange(m), k)
    cols = nbrs.ravel()
    w = np.sqrt(np.sum((X[rows] - X[cols]) ** 2, axis=1))
    G = csr_matrix((w, (rows, cols)), shape=(m, m))
    return shortest_path(G, method="D", directed=False)


def simple_isomap(X, k=10, d=2):
    """Isomap simplifié : distances géodésiques puis MDS classique."""
    return classical_mds(geodesic_distances(X, k), d)


# --------------------------------------------------------------------------- comparaison


def procrustes_align(A, B):
    """Aligne ``B`` sur ``A`` par translation, rotation/réflexion et facteur d'échelle.

    Renvoie ``(B_aligné, disparité)`` où la disparité est la somme des carrés des écarts
    après alignement, les deux nuages ayant été centrés et normalisés (0 : formes identiques).
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    A0 = A - A.mean(0)
    B0 = B - B.mean(0)
    nA, nB = np.linalg.norm(A0), np.linalg.norm(B0)
    A0, B0 = A0 / nA, B0 / nB
    U, s, Vt = np.linalg.svd(B0.T @ A0)
    R = U @ Vt
    B_al = s.sum() * B0 @ R
    disparity = float(np.sum((A0 - B_al) ** 2))
    return B_al * nA + A.mean(0), disparity


def trustworthiness_np(X, Z, k=5):
    """Fiabilité (*trustworthiness*) d'un plongement ``Z`` de ``X`` : vaut 1 si les ``k`` plus
    proches voisins de chaque point dans ``Z`` sont aussi parmi ses voisins dans ``X``.

    Formule de Venna et Kaski : on pénalise chaque « faux voisin » par l'excès de son rang
    dans l'espace d'origine.
    """
    X = np.asarray(X, dtype=float)
    Z = np.asarray(Z, dtype=float)
    m = len(X)
    DX = pairwise_distances_np(X)
    np.fill_diagonal(DX, np.inf)
    rank_X = np.argsort(np.argsort(DX, axis=1), axis=1) + 1  # rang 1 = plus proche voisin
    nn_Z = knn_indices(Z, k)
    excess = rank_X[np.arange(m)[:, None], nn_Z] - k
    penalty = np.sum(np.maximum(excess, 0))
    return 1 - 2.0 / (m * k * (2 * m - 3 * k - 1)) * penalty
