"""Chapitre 4 : entraîner des modèles linéaires « à la main » avec NumPy.

Contenu
-------
- régression linéaire : équation normale, pseudo-inverse par SVD ;
- descente de gradient batch, stochastique (avec échéancier) et par mini-lots, en
  conservant la trajectoire des paramètres pour pouvoir la dessiner ;
- régression ridge (forme fermée), lasso (sous-gradient et descente par coordonnées) ;
- régression logistique et régression softmax (entropie croisée), avec early stopping ;
- petits outils de visualisation propres au chapitre (surfaces de coût, trajectoires).

Conventions : ``X_b`` désigne une matrice de conception à laquelle on a ajouté une colonne
de 1 (le biais ``x0 = 1``), ``theta`` un vecteur colonne de forme ``(n + 1, 1)`` et ``y`` un
vecteur colonne de forme ``(m, 1)``.
"""

from math import comb

import numpy as np

# --------------------------------------------------------------------------- outils


def add_bias(X):
    """Ajoute une colonne de 1 en tête de ``X`` (équivalent de ``add_dummy_feature``)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return np.c_[np.ones((len(X), 1)), X]


def mse(X_b, y, theta):
    """Erreur quadratique moyenne d'un modèle linéaire de paramètres ``theta``."""
    r = X_b @ theta - y
    return float(np.mean(r ** 2))


def mse_gradient(X_b, y, theta):
    """Gradient de la MSE : ``2/m X^T (X theta - y)``."""
    m = len(X_b)
    return 2 / m * X_b.T @ (X_b @ theta - y)


def n_poly_features(n, d, include_bias=True):
    """Nombre de colonnes produites par ``PolynomialFeatures(degree=d)`` sur ``n`` variables.

    C'est le nombre de monômes de degré <= d en n variables, soit C(n + d, d).
    """
    total = comb(n + d, d)
    return total if include_bias else total - 1


# --------------------------------------------------------------------------- forme fermée


def normal_equation(X_b, y):
    """Solution des moindres carrés par l'équation normale ``(X^T X)^-1 X^T y``.

    On résout le système linéaire plutôt que d'inverser explicitement la matrice
    (plus stable et plus rapide) ; lève ``LinAlgError`` si ``X^T X`` est singulière.
    """
    return np.linalg.solve(X_b.T @ X_b, X_b.T @ y)


def pinv_svd(X, rcond=1e-15):
    """Pseudo-inverse de Moore-Penrose calculée à partir de la SVD ``X = U S V^T``.

    Les valeurs singulières inférieures à ``rcond * max(S)`` sont considérées comme nulles,
    les autres sont inversées : ``X^+ = V S^+ U^T``.
    """
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s_inv = np.where(s > rcond * s.max(), 1 / np.where(s == 0, 1, s), 0.0)
    return (Vt.T * s_inv) @ U.T


def ridge_closed_form(X_b, y, alpha):
    """Ridge en forme fermée : ``(X^T X + alpha A)^-1 X^T y`` où ``A`` est l'identité sauf
    un 0 en haut à gauche (le biais n'est pas régularisé).

    Avec cette écriture, ``alpha`` correspond au ``alpha`` de ``sklearn.linear_model.Ridge``.
    """
    A = np.eye(X_b.shape[1])
    A[0, 0] = 0.0
    return np.linalg.solve(X_b.T @ X_b + alpha * A, X_b.T @ y)


# --------------------------------------------------------------------------- descentes


def learning_schedule(t, t0=5, t1=50):
    """Échéancier ``t0 / (t + t1)`` : le pas décroît comme 1/t."""
    return t0 / (t + t1)


def batch_gd(X_b, y, eta=0.1, n_epochs=1000, theta0=None, tol=None, grad_fn=None,
             seed=42):
    """Descente de gradient batch (tout le jeu d'entraînement à chaque pas).

    Paramètres
    ----------
    eta : taux d'apprentissage ;
    n_epochs : nombre maximal d'époques (une époque = un pas pour la version batch) ;
    theta0 : point de départ (aléatoire gaussien sinon) ;
    tol : si fourni, on s'arrête dès que la norme du gradient passe sous ``tol`` ;
    grad_fn : fonction ``(X_b, y, theta) -> gradient`` (MSE par défaut).

    Renvoie ``(theta, path)`` où ``path`` a la forme ``(n_pas + 1, n + 1)``.
    """
    grad_fn = grad_fn or mse_gradient
    rng = np.random.default_rng(seed)
    theta = rng.standard_normal((X_b.shape[1], 1)) if theta0 is None else np.array(
        theta0, dtype=float).reshape(-1, 1)
    path = [theta.ravel().copy()]
    for _ in range(n_epochs):
        g = grad_fn(X_b, y, theta)
        if tol is not None and np.linalg.norm(g) < tol:
            break
        theta = theta - eta * g
        path.append(theta.ravel().copy())
    return theta, np.array(path)


def sgd(X_b, y, n_epochs=50, t0=5, t1=50, theta0=None, seed=42, shuffle=False):
    """Descente de gradient stochastique (une instance par pas) avec l'échéancier
    ``t0 / (t + t1)``.

    ``shuffle=False`` : chaque pas tire une instance au hasard (avec remise) ;
    ``shuffle=True`` : on mélange le jeu au début de chaque époque puis on le parcourt.
    Renvoie ``(theta, path)`` avec un point par pas (``n_epochs * m + 1`` points).
    """
    rng = np.random.default_rng(seed)
    m = len(X_b)
    theta = rng.standard_normal((X_b.shape[1], 1)) if theta0 is None else np.array(
        theta0, dtype=float).reshape(-1, 1)
    path = [theta.ravel().copy()]
    for epoch in range(n_epochs):
        order = rng.permutation(m) if shuffle else None
        for it in range(m):
            i = order[it] if shuffle else rng.integers(m)
            xi, yi = X_b[i:i + 1], y[i:i + 1]
            g = 2 * xi.T @ (xi @ theta - yi)
            theta = theta - learning_schedule(epoch * m + it, t0, t1) * g
            path.append(theta.ravel().copy())
    return theta, np.array(path)


def minibatch_gd(X_b, y, batch_size=20, n_epochs=50, t0=200, t1=1000, eta=None,
                 theta0=None, seed=42):
    """Descente de gradient par mini-lots (mélange à chaque époque).

    Si ``eta`` est fourni, le pas est constant ; sinon on utilise ``t0 / (t + t1)`` où ``t``
    compte les pas effectués. Renvoie ``(theta, path)`` avec un point par pas.
    """
    rng = np.random.default_rng(seed)
    m = len(X_b)
    theta = rng.standard_normal((X_b.shape[1], 1)) if theta0 is None else np.array(
        theta0, dtype=float).reshape(-1, 1)
    path = [theta.ravel().copy()]
    t = 0
    for _ in range(n_epochs):
        idx = rng.permutation(m)
        for start in range(0, m, batch_size):
            b = idx[start:start + batch_size]
            g = 2 / len(b) * X_b[b].T @ (X_b[b] @ theta - y[b])
            step = eta if eta is not None else learning_schedule(t, t0, t1)
            theta = theta - step * g
            path.append(theta.ravel().copy())
            t += 1
    return theta, np.array(path)


# --------------------------------------------------------------------------- lasso


def soft_threshold(z, lam):
    """Opérateur de seuillage doux : ``sign(z) * max(|z| - lam, 0)``."""
    return np.sign(z) * np.maximum(np.abs(z) - lam, 0.0)


def lasso_subgradient(X_b, y, theta, alpha):
    """Sous-gradient du coût lasso ``MSE + 2 alpha sum |theta_i|`` (biais non pénalisé)."""
    g = mse_gradient(X_b, y, theta)
    s = np.sign(theta)
    s[0] = 0.0
    return g + 2 * alpha * s


def lasso_cd(X, y, alpha, n_iter=500, w0=None):
    """Lasso par descente de coordonnées, au sens de Scikit-Learn :
    minimise ``1/(2m) ||y - X w - b||^2 + alpha ||w||_1``.

    ``X`` sans colonne de biais ; les données sont centrées en interne. Renvoie ``(b, w)``.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    m, n = X.shape
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    w = np.zeros(n) if w0 is None else np.array(w0, float)
    col_sq = (Xc ** 2).sum(0) / m
    r = yc - Xc @ w
    for _ in range(n_iter):
        for j in range(n):
            if col_sq[j] == 0:
                continue
            r += Xc[:, j] * w[j]
            rho = Xc[:, j] @ r / m
            w[j] = soft_threshold(rho, alpha) / col_sq[j]
            r -= Xc[:, j] * w[j]
    return ym - xm @ w, w


# --------------------------------------------------------------------------- classification


def sigmoid(t):
    """Fonction logistique ``1 / (1 + exp(-t))``, calculée sans débordement."""
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)
    pos = t >= 0
    out[pos] = 1 / (1 + np.exp(-t[pos]))
    e = np.exp(t[~pos])
    out[~pos] = e / (1 + e)
    return out


def log_loss(y, p, eps=1e-12):
    """Log loss (entropie croisée binaire) moyenne."""
    y = np.asarray(y, float).ravel()
    p = np.clip(np.asarray(p, float).ravel(), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logistic_gradient(X_b, y, theta):
    """Gradient de la log loss : ``1/m X^T (sigma(X theta) - y)``."""
    return X_b.T @ (sigmoid(X_b @ theta) - y) / len(X_b)


def softmax(S):
    """Softmax ligne par ligne, stabilisée en retirant le maximum de chaque ligne."""
    S = np.asarray(S, float)
    E = np.exp(S - S.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def one_hot(y, n_classes=None):
    """Encodage one-hot d'un vecteur d'entiers 0..K-1."""
    y = np.asarray(y).astype(int).ravel()
    K = n_classes or y.max() + 1
    Y = np.zeros((len(y), K))
    Y[np.arange(len(y)), y] = 1
    return Y


def cross_entropy(Y, P, eps=1e-12):
    """Entropie croisée moyenne entre cibles one-hot ``Y`` et probabilités ``P``."""
    return float(-np.mean(np.sum(Y * np.log(np.clip(P, eps, 1)), axis=1)))


class SoftmaxRegressionGD:
    """Régression softmax entraînée par descente de gradient batch, en NumPy pur.

    Paramètres
    ----------
    eta : taux d'apprentissage ;
    n_epochs : nombre maximal d'époques ;
    alpha : force de la pénalité l2 (``alpha/2 ||W||^2`` hors biais), 0 par défaut ;
    patience : early stopping, on s'arrête après ``patience`` époques sans amélioration de
        la perte de validation (si un jeu de validation est fourni à ``fit``) et l'on revient
        aux meilleurs paramètres ;
    seed : graine de l'initialisation.

    Attributs après ``fit`` : ``Theta_`` (forme ``(n + 1, K)``), ``history_`` (dictionnaire de
    listes ``train_loss``, ``valid_loss``, ``valid_acc``), ``best_epoch_``.
    """

    def __init__(self, eta=0.5, n_epochs=5001, alpha=0.0, patience=None, seed=42):
        self.eta, self.n_epochs, self.alpha = eta, n_epochs, alpha
        self.patience, self.seed = patience, seed

    def _loss(self, X_b, Y, Theta):
        P = softmax(X_b @ Theta)
        return cross_entropy(Y, P) + self.alpha / 2 * float(np.sum(Theta[1:] ** 2))

    def fit(self, X, y, X_valid=None, y_valid=None):
        X_b = add_bias(X)
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        Y = one_hot(np.searchsorted(self.classes_, y), K)
        has_valid = X_valid is not None
        if has_valid:
            Xv_b = add_bias(X_valid)
            Yv = one_hot(np.searchsorted(self.classes_, y_valid), K)
        m = len(X_b)
        rng = np.random.default_rng(self.seed)
        Theta = rng.standard_normal((X_b.shape[1], K))
        self.history_ = {"train_loss": [], "valid_loss": [], "valid_acc": []}
        best, best_Theta, self.best_epoch_, wait = np.inf, Theta.copy(), 0, 0
        for epoch in range(self.n_epochs):
            P = softmax(X_b @ Theta)
            self.history_["train_loss"].append(self._loss(X_b, Y, Theta))
            if has_valid:
                Pv = softmax(Xv_b @ Theta)
                vl = self._loss(Xv_b, Yv, Theta)
                self.history_["valid_loss"].append(vl)
                self.history_["valid_acc"].append(float(np.mean(Pv.argmax(1) == Yv.argmax(1))))
                if vl < best - 1e-12:
                    best, best_Theta, self.best_epoch_, wait = vl, Theta.copy(), epoch, 0
                else:
                    wait += 1
                    if self.patience is not None and wait >= self.patience:
                        break
            grad = X_b.T @ (P - Y) / m
            reg = np.r_[np.zeros((1, K)), self.alpha * Theta[1:]]
            Theta = Theta - self.eta * (grad + reg)
        self.Theta_ = best_Theta if has_valid else Theta
        if not has_valid:
            self.best_epoch_ = epoch
        return self

    def predict_proba(self, X):
        return softmax(add_bias(X) @ self.Theta_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))


# --------------------------------------------------------------------------- biais/variance


def bias_variance(fit_predict, f, x_test, sample, n_rep=200, noise_std=1.0, seed=42):
    """Décomposition empirique biais² / variance / bruit en des points ``x_test``.

    ``sample(rng)`` renvoie un jeu ``(X, y)`` neuf ; ``fit_predict(X, y, x_test)`` entraîne un
    modèle et prédit sur ``x_test``. Renvoie un dictionnaire de moyennes sur ``x_test`` :
    ``bias2``, ``variance``, ``noise`` et la matrice ``preds`` (n_rep, len(x_test)).
    """
    rng = np.random.default_rng(seed)
    preds = np.array([np.ravel(fit_predict(*sample(rng), x_test)) for _ in range(n_rep)])
    mean_pred = preds.mean(0)
    f_true = np.ravel(f(x_test))
    return {"bias2": float(np.mean((mean_pred - f_true) ** 2)),
            "variance": float(np.mean(preds.var(0))),
            "noise": noise_std ** 2, "preds": preds}


# --------------------------------------------------------------------------- figures


def cost_grid(X_b, y, t0_range, t1_range, n=200, cost=None):
    """Évalue un coût sur une grille (theta0, theta1) pour tracer des lignes de niveau.

    Renvoie ``(T0, T1, J)``. ``cost(X_b, y, theta)`` vaut ``mse`` par défaut.
    """
    t0 = np.linspace(*t0_range, n)
    t1 = np.linspace(*t1_range, n)
    T0, T1 = np.meshgrid(t0, t1)
    if cost is None:
        # MSE vectorisée : forme quadratique développée
        a = np.mean(X_b[:, 0] ** 2)
        b = np.mean(X_b[:, 1] ** 2)
        c = np.mean(X_b[:, 0] * X_b[:, 1])
        yy = y.ravel()
        d = np.mean(X_b[:, 0] * yy)
        e = np.mean(X_b[:, 1] * yy)
        f = np.mean(yy ** 2)
        J = a * T0 ** 2 + b * T1 ** 2 + 2 * c * T0 * T1 - 2 * d * T0 - 2 * e * T1 + f
    else:
        J = np.array([[cost(X_b, y, np.array([[u], [v]])) for u, v in zip(r0, r1)]
                      for r0, r1 in zip(T0, T1)])
    return T0, T1, J


def plot_cost_contours(ax, T0, T1, J, levels=15, log=True, filled=True):
    """Lignes de niveau d'une surface de coût aux couleurs de la charte (carte ``SEQ``)."""
    from .plotting import SEQ, NEUTRAL

    Z = np.log10(J - J.min() + 1e-3) if log else J
    if filled:
        ax.contourf(T0, T1, Z, levels=levels, cmap=SEQ, alpha=0.55)
    ax.contour(T0, T1, Z, levels=levels, colors=[NEUTRAL[400]], linewidths=0.5)
    return ax


def plot_path(ax, path, color, label=None, marker="o", ms=3, lw=1.2, every=1, alpha=1.0):
    """Trace une trajectoire ``(n_pas, 2)`` dans l'espace des paramètres."""
    p = np.asarray(path)[::every]
    ax.plot(p[:, 0], p[:, 1], "-", color=color, lw=lw, alpha=alpha, label=label)
    ax.plot(p[:, 0], p[:, 1], marker, color=color, ms=ms, alpha=alpha, lw=0)
    ax.plot(p[0, 0], p[0, 1], "s", color=color, ms=ms + 3)
    return ax
