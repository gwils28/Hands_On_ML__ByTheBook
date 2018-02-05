"""Chapitre 3 : classification. Implémentations « à la main » et helpers de figures.

Contenu
-------
- chargement de MNIST avec cache local (``load_mnist``) ;
- comptages et métriques binaires : matrice de confusion, exactitude, précision, rappel,
  F1 et F-bêta ;
- courbes : précision/rappel (``pr_curve``), ROC (``roc_curve_np``), aires (``auc_trapz``,
  ``auc_rank``, ``average_precision_np``) ;
- validation croisée stratifiée écrite à la main (``cross_val_accuracy``) ;
- stratégies multiclasses un-contre-tous et un-contre-un (``OneVsRest``, ``OneVsOne``) ;
- matrices de confusion multiclasses et normalisation ;
- décalage d'images pour l'augmentation de données (``shift_image``, ``augment_with_shifts``) ;
- helpers de figures (chiffre MNIST, mosaïque, matrice de confusion aux couleurs de la charte).

Toutes les fonctions de métriques suivent les conventions de Scikit-Learn pour pouvoir être
comparées directement à ``sklearn.metrics``.
"""

import numpy as np

from .utils import data_path

# --------------------------------------------------------------------------- données


def load_mnist(cache=True):
    """Charge MNIST (70 000 images 28x28 aplaties en 784 pixels, étiquettes en chaînes).

    Les données viennent d'OpenML (``fetch_openml("mnist_784")``) puis sont mises en cache
    dans ``datasets/mnist_784.npz`` pour les chargements suivants. Renvoie ``X`` (float64,
    intensités 0 à 255) et ``y`` (tableau d'objets ``'0'`` ... ``'9'``), comme dans le livre.
    """
    path = data_path("mnist_784.npz")
    if cache and path.exists():
        d = np.load(path, allow_pickle=False)
        return d["X"].astype(np.float64), d["y"].astype(object)
    from sklearn.datasets import fetch_openml

    try:
        mnist = fetch_openml("mnist_784", as_frame=False, data_home=data_path("openml"))
    except Exception:  # analyseur pandas incompatible : repli sur l'analyseur ARFF pur Python
        mnist = fetch_openml("mnist_784", as_frame=False, data_home=data_path("openml"),
                             parser="liac-arff")
    X = np.asarray(mnist.data, dtype=np.float64)
    y = np.asarray(mnist.target).astype(str)
    if cache:
        np.savez_compressed(path, X=X.astype(np.uint8), y=y)
    return X, y.astype(object)


# --------------------------------------------------------------------------- métriques binaires


def binary_counts(y_true, y_pred):
    """Renvoie ``(TN, FP, FN, TP)`` pour des étiquettes booléennes (ou 0/1)."""
    t = np.asarray(y_true).astype(bool)
    p = np.asarray(y_pred).astype(bool)
    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    fn = int(np.sum(t & ~p))
    tn = int(np.sum(~t & ~p))
    return tn, fp, fn, tp


def confusion_matrix_np(y_true, y_pred, labels=None, sample_weight=None):
    """Matrice de confusion : ligne = vraie classe, colonne = classe prédite.

    ``labels`` fixe l'ordre des classes (par défaut : classes triées présentes dans
    ``y_true`` ou ``y_pred``). ``sample_weight`` pondère chaque instance (par exemple 0 pour
    les bonnes prédictions afin de ne voir que les erreurs).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    index = {lab: k for k, lab in enumerate(labels.tolist())}
    w = np.ones(len(y_true)) if sample_weight is None else np.asarray(sample_weight, float)
    cm = np.zeros((len(labels), len(labels)), dtype=float)
    rows = np.array([index[v] for v in y_true.tolist()])
    cols = np.array([index[v] for v in y_pred.tolist()])
    np.add.at(cm, (rows, cols), w)
    if sample_weight is None:
        cm = cm.astype(int)
    return cm


def normalize_confusion(cm, by="true"):
    """Normalise une matrice de confusion par ligne (``"true"``), colonne (``"pred"``) ou total."""
    cm = np.asarray(cm, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        if by == "true":
            out = cm / cm.sum(axis=1, keepdims=True)
        elif by == "pred":
            out = cm / cm.sum(axis=0, keepdims=True)
        elif by == "all":
            out = cm / cm.sum()
        else:
            raise ValueError("by doit valoir 'true', 'pred' ou 'all'")
    return np.nan_to_num(out)


def accuracy(y_true, y_pred):
    """Proportion de prédictions correctes."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def precision(y_true, y_pred):
    """TP / (TP + FP) : parmi les instances déclarées positives, la part de vraies positives."""
    _, fp, _, tp = binary_counts(y_true, y_pred)
    return tp / (tp + fp) if tp + fp else 0.0


def recall(y_true, y_pred):
    """TP / (TP + FN) : parmi les vraies positives, la part détectée (sensibilité, TPR)."""
    _, _, fn, tp = binary_counts(y_true, y_pred)
    return tp / (tp + fn) if tp + fn else 0.0


def fbeta(y_true, y_pred, beta=1.0):
    """Score F-bêta : moyenne harmonique pondérée (bêta > 1 favorise le rappel)."""
    _, fp, fn, tp = binary_counts(y_true, y_pred)
    b2 = beta ** 2
    den = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / den if den else 0.0


def f1(y_true, y_pred):
    """Score F1 = 2 TP / (2 TP + FN + FP), moyenne harmonique de la précision et du rappel."""
    return fbeta(y_true, y_pred, 1.0)


# --------------------------------------------------------------------------- courbes


def _sorted_counts(y_true, scores):
    """Seuils distincts décroissants et nombres cumulés de TP et FP pour « score >= seuil »."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]  # dernier indice de chaque score distinct
    tps = np.cumsum(y)[last]
    fps = (1 + last) - tps
    return s[last], tps, fps


def pr_curve(y_true, scores):
    """Précisions, rappels et seuils pour tous les seuils possibles (convention Scikit-Learn).

    Les seuils sont croissants ; ``precisions`` et ``recalls`` ont un élément de plus que
    ``thresholds`` : le point final (précision 1, rappel 0) correspond à un seuil infini.
    """
    thr, tps, fps = _sorted_counts(y_true, scores)
    prec = tps / (tps + fps)
    rec = tps / tps[-1] if tps[-1] else np.ones_like(tps, dtype=float)
    return np.r_[prec[::-1], 1.0], np.r_[rec[::-1], 0.0], thr[::-1]


def roc_curve_np(y_true, scores):
    """Taux de faux positifs, de vrais positifs et seuils (décroissants, premier = +inf)."""
    thr, tps, fps = _sorted_counts(y_true, scores)
    tpr = np.r_[0.0, tps / tps[-1]]
    fpr = np.r_[0.0, fps / fps[-1]]
    return fpr, tpr, np.r_[np.inf, thr]


def auc_trapz(x, y):
    """Aire sous une courbe par la méthode des trapèzes (x monotone)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    area = float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))
    return abs(area)


def auc_rank(y_true, scores):
    """AUC ROC vue comme probabilité qu'un positif tiré au hasard ait un score plus élevé
    qu'un négatif tiré au hasard (égalités comptées pour 1/2). Statistique de Mann-Whitney.
    """
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(scores, float)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    # rangs moyens en cas d'égalité
    _, inv, counts = np.unique(sorted_s, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    mean_rank = ends - (counts - 1) / 2
    ranks[order] = mean_rank[inv]
    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision_np(y_true, scores):
    """Précision moyenne : somme des précisions pondérées par les sauts de rappel."""
    prec, rec, _ = pr_curve(y_true, scores)
    return float(-np.sum(np.diff(rec) * prec[:-1]))


# --------------------------------------------------------------------------- validation croisée


def cross_val_accuracy(model, X, y, n_splits=3):
    """Validation croisée stratifiée « à la main » : exactitude sur chaque pli."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold

    scores = []
    for train_idx, test_idx in StratifiedKFold(n_splits=n_splits).split(X, y):
        m = clone(model)
        m.fit(X[train_idx], y[train_idx])
        scores.append(accuracy(y[test_idx], m.predict(X[test_idx])))
    return np.array(scores)


# --------------------------------------------------------------------------- multiclasse


class OneVsRest:
    """Stratégie un-contre-tous : un classifieur binaire par classe, on garde le score max."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        from sklearn.base import clone

        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.estimators_ = [clone(self.estimator).fit(X, y == c) for c in self.classes_]
        return self

    def decision_function(self, X):
        return np.column_stack([_binary_score(e, X) for e in self.estimators_])

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]


class OneVsOne:
    """Stratégie un-contre-un : un classifieur par paire de classes, vote majoritaire.

    ``decision_function`` renvoie le nombre de duels gagnés par classe, plus un petit terme
    (|terme| < 1/3) tiré des scores des duels pour départager les égalités, comme Scikit-Learn.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        from sklearn.base import clone

        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.pairs_, self.estimators_ = [], []
        for i in range(len(self.classes_)):
            for j in range(i + 1, len(self.classes_)):
                mask = (y == self.classes_[i]) | (y == self.classes_[j])
                # cible : True pour la classe j (convention de Scikit-Learn)
                e = clone(self.estimator).fit(X[mask], y[mask] == self.classes_[j])
                self.pairs_.append((i, j))
                self.estimators_.append(e)
        return self

    def decision_function(self, X):
        n = len(self.classes_)
        votes = np.zeros((len(X), n))
        conf = np.zeros((len(X), n))
        for (i, j), e in zip(self.pairs_, self.estimators_):
            s = _binary_score(e, X)
            votes[:, j] += s > 0
            votes[:, i] += s <= 0
            conf[:, j] += s
            conf[:, i] -= s
        tweak = conf / (3 * (np.abs(conf) + 1))
        return votes + tweak

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]


def _binary_score(est, X):
    if hasattr(est, "decision_function"):
        return np.ravel(est.decision_function(X))
    p = est.predict_proba(X)[:, 1]
    return p - 0.5


# --------------------------------------------------------------------------- augmentation


def shift_image(image, dx, dy, side=28):
    """Décale une image aplatie de ``dx`` pixels vers la droite et ``dy`` vers le bas.

    Les pixels qui entrent sont mis à 0 (fond blanc de MNIST). Équivaut à
    ``scipy.ndimage.shift(img, [dy, dx], cval=0, order=0)`` pour des décalages entiers.
    """
    img = np.asarray(image).reshape(side, side)
    out = np.zeros_like(img)
    h, w = img.shape
    ys_src = slice(max(0, -dy), min(h, h - dy))
    ys_dst = slice(max(0, dy), min(h, h + dy))
    xs_src = slice(max(0, -dx), min(w, w - dx))
    xs_dst = slice(max(0, dx), min(w, w + dx))
    out[ys_dst, xs_dst] = img[ys_src, xs_src]
    return out.reshape(-1)


def shift_images(X, dx, dy, side=28):
    """Version vectorisée de ``shift_image`` pour un lot d'images aplaties."""
    X = np.asarray(X)
    imgs = X.reshape(-1, side, side)
    out = np.zeros_like(imgs)
    ys_src = slice(max(0, -dy), min(side, side - dy))
    ys_dst = slice(max(0, dy), min(side, side + dy))
    xs_src = slice(max(0, -dx), min(side, side - dx))
    xs_dst = slice(max(0, dx), min(side, side + dx))
    out[:, ys_dst, xs_dst] = imgs[:, ys_src, xs_src]
    return out.reshape(len(X), -1)


def augment_with_shifts(X, y, shifts=((1, 0), (-1, 0), (0, 1), (0, -1)), side=28):
    """Ajoute une copie décalée de chaque image pour chaque décalage (dx, dy) de ``shifts``."""
    Xs = [np.asarray(X)] + [shift_images(X, dx, dy, side) for dx, dy in shifts]
    ys = [np.asarray(y)] * (1 + len(shifts))
    return np.concatenate(Xs), np.concatenate(ys)


# --------------------------------------------------------------------------- figures


def plot_digit(ax, image, cmap="gray_r", side=28, label=None):
    """Affiche une image MNIST aplatie sur l'axe ``ax`` (sans graduations)."""
    ax.imshow(np.asarray(image).reshape(side, side), cmap=cmap, vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if label is not None:
        ax.set_title(str(label), fontsize=9, loc="center", pad=2, fontweight="normal")
    return ax


def mosaic(images, ncols, side=28, pad=1):
    """Assemble des images aplaties en une seule grande image (cases vides = 0)."""
    images = np.asarray(images).reshape(-1, side, side)
    n = len(images)
    nrows = max(1, int(np.ceil(n / ncols)))
    big = np.zeros((nrows * (side + pad) - pad, ncols * (side + pad) - pad))
    for k, img in enumerate(images):
        r, c = divmod(k, ncols)
        big[r * (side + pad):r * (side + pad) + side, c * (side + pad):c * (side + pad) + side] = img
    return big


def plot_confusion(ax, cm, labels=None, fmt="{:.0f}", cmap=None, vmax=None, fontsize=8,
                   xlabel="classe prédite", ylabel="vraie classe", hide_zeros=False, colors=None):
    """Matrice de confusion en carte séquentielle de la charte, valeurs inscrites.

    ``fmt`` : chaîne de format ou fonction (valeur -> texte). ``colors`` : tableau de même forme
    utilisé pour la couleur des cases (par défaut ``cm`` lui-même), par exemple la matrice
    normalisée par ligne pour colorer des comptes bruts.
    """
    from .plotting import SEQ, INK, BG

    cm = np.asarray(cm)
    n = cm.shape[0]
    labels = list(range(n)) if labels is None else list(labels)
    col = cm if colors is None else np.asarray(colors)
    vmax = col.max() if vmax is None else vmax
    fmt_fn = fmt if callable(fmt) else fmt.format
    im = ax.imshow(col, cmap=cmap or SEQ, vmin=0, vmax=vmax)
    ax.set_xticks(range(n), labels)
    ax.set_yticks(range(n), labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            v = cm[i, j]
            if hide_zeros and v == 0:
                continue
            dark = col[i, j] > 0.55 * vmax
            ax.text(j, i, fmt_fn(v), ha="center", va="center", fontsize=fontsize,
                    color=BG if dark else INK)
    return im


# --------------------------------------------------------------------------- format


def pct(x, d=1):
    """Pourcentage au format français : ``pct(0.9534) -> '95,3 %'``."""
    return f"{100 * x:.{d}f} %".replace(".", ",")


def thousands(x):
    """Entier avec espace comme séparateur de milliers : ``thousands(53892) -> '53 892'``."""
    return f"{int(round(x)):,}".replace(",", " ")


def num(x, d=2):
    """Nombre décimal au format français : ``num(0.731, 3) -> '0,731'``."""
    return f"{x:.{d}f}".replace(".", ",")
