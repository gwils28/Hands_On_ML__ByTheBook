"""Chapitre 6 : apprentissage d'ensemble et forêts aléatoires, implémentations « à la main ».

Contenu :

- sagesse des foules : probabilité exacte qu'une majorité de votants indépendants ait raison
  (:func:`majority_accuracy`), simulation de votants corrélés (:func:`correlated_votes`) ;
- agrégation : vote dur (:func:`hard_vote`) et vote doux (:func:`soft_vote`) ;
- bagging / pasting / random patches avec évaluation hors sac (:class:`SimpleBagging`) ;
- importance des variables par diminution moyenne de l'impureté (:func:`mdi_importances`) ;
- AdaBoost multiclasse SAMME, avec l'historique des poids des instances
  (:class:`AdaBoostSAMME`) ;
- gradient boosting pour la régression, pertes quadratique et absolue
  (:class:`GradientBoostingScratch`) ;
- discrétisation par quantiles façon *histogram-based gradient boosting* (:func:`quantile_bins`) ;
- jeu de mélange (*blending*) d'un empilement (:func:`blending_features`).

Toutes les classes suivent l'API Scikit-Learn (``fit`` / ``predict``) sans en hériter, pour que
le code reste lisible.
"""

import numpy as np
from scipy.stats import binom, norm
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils import check_random_state

__all__ = [
    "majority_accuracy", "correlated_votes", "hard_vote", "soft_vote", "bootstrap_indices",
    "oob_fraction", "SimpleBagging", "mdi_importances", "tree_correlation", "AdaBoostSAMME",
    "GradientBoostingScratch", "quantile_bins", "apply_bins", "blending_features",
    "load_titanic_train",
]


# --------------------------------------------------------------------- sagesse des foules


def majority_accuracy(n_voters, p):
    """Probabilité qu'une majorité stricte de ``n_voters`` votants indépendants ait raison.

    Chaque votant a raison avec probabilité ``p`` (problème binaire). Le nombre de bonnes
    réponses suit une loi binomiale B(n, p) ; on veut P(K > n/2). Avec un nombre pair de
    votants, une égalité est tranchée à pile ou face (elle compte pour moitié).
    """
    n = np.asarray(n_voters)
    p = float(p)
    # P(K > n/2) = 1 - P(K <= floor(n/2))
    strict = binom.sf(np.floor(n / 2), n, p)
    tie = np.where(n % 2 == 0, binom.pmf(n / 2, n, p), 0.0)
    return strict + 0.5 * tie


def correlated_votes(n_samples, n_voters, p, rho, rng=None):
    """Simule des votants binaires de justesse ``p`` dont les erreurs sont corrélées.

    Modèle à facteur commun (copule gaussienne) : pour chaque instance, une « difficulté »
    commune ``Z`` et un bruit propre ``E_j`` à chaque votant ; le votant ``j`` a raison si
    ``sqrt(rho) Z + sqrt(1 - rho) E_j < q`` où ``q`` est le quantile d'ordre ``p``. Chaque
    votant a donc bien la justesse ``p``, et ``rho`` règle la corrélation des variables
    latentes (0 : indépendants, 1 : clones).

    Renvoie un tableau booléen ``(n_samples, n_voters)`` : True quand le votant a raison.
    """
    rng = np.random.default_rng(rng)
    z = rng.standard_normal((n_samples, 1))
    e = rng.standard_normal((n_samples, n_voters))
    latent = np.sqrt(rho) * z + np.sqrt(1 - rho) * e
    return latent < norm.ppf(p)


# --------------------------------------------------------------------- agrégation


def hard_vote(predictions, classes=None):
    """Vote dur : classe la plus fréquente parmi les prédictions.

    ``predictions`` est de forme ``(n_predicteurs, n_instances)``. En cas d'égalité, la classe
    la plus petite (dans l'ordre de ``classes``) l'emporte, comme dans Scikit-Learn.
    """
    predictions = np.asarray(predictions)
    if classes is None:
        classes = np.unique(predictions)
    counts = np.stack([(predictions == c).sum(axis=0) for c in classes], axis=1)
    return np.asarray(classes)[counts.argmax(axis=1)]


def soft_vote(probas, weights=None):
    """Vote doux : moyenne (éventuellement pondérée) des probabilités, puis argmax.

    ``probas`` est de forme ``(n_predicteurs, n_instances, n_classes)``. Renvoie le couple
    ``(indice de classe prédite, probabilités moyennes)``.
    """
    probas = np.asarray(probas, dtype=float)
    mean = np.average(probas, axis=0, weights=weights)
    return mean.argmax(axis=1), mean


# --------------------------------------------------------------------- bagging


def bootstrap_indices(m, n_draws=None, replace=True, rng=None):
    """Indices tirés parmi ``m`` instances, avec remise (bagging) ou sans (pasting)."""
    rng = np.random.default_rng(rng)
    n_draws = m if n_draws is None else n_draws
    if replace:
        return rng.integers(0, m, size=n_draws)
    return rng.permutation(m)[:n_draws]


def oob_fraction(m):
    """Fraction attendue d'instances hors sac pour un tirage bootstrap de taille ``m``.

    Une instance donnée échappe aux ``m`` tirages avec probabilité ``(1 - 1/m)^m``, qui tend
    vers ``exp(-1)`` (environ 36,8 %) quand ``m`` grandit.
    """
    m = np.asarray(m, dtype=float)
    return (1 - 1 / m) ** m


def _n_from(spec, total):
    """Convertit un entier ou une fraction (float) en nombre d'éléments."""
    if isinstance(spec, (float, np.floating)):
        return max(1, int(round(spec * total)))
    return int(spec)


class SimpleBagging:
    """Bagging, pasting, random patches et random subspaces pour classifieurs.

    Paramètres (mêmes noms que ``BaggingClassifier``) :

    - ``estimator`` : prédicteur de base (cloné pour chaque membre), un arbre par défaut ;
    - ``max_samples`` / ``bootstrap`` : nombre (ou fraction) d'instances par membre, tirées
      avec remise (bagging) ou sans (pasting) ;
    - ``max_features`` / ``bootstrap_features`` : idem pour les caractéristiques ;
    - ``oob_score`` : calcule l'exactitude hors sac après l'entraînement.

    L'agrégation est un vote doux si le prédicteur de base a ``predict_proba``, sinon un vote
    dur. Après ``fit`` : ``estimators_``, ``samples_`` (indices d'instances de chaque membre),
    ``features_``, et si demandé ``oob_decision_function_`` et ``oob_score_``.
    """

    def __init__(self, estimator=None, n_estimators=10, max_samples=1.0, bootstrap=True,
                 max_features=1.0, bootstrap_features=False, oob_score=False,
                 random_state=None):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.bootstrap = bootstrap
        self.max_features = max_features
        self.bootstrap_features = bootstrap_features
        self.oob_score = oob_score
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        m, n = X.shape
        n_s, n_f = _n_from(self.max_samples, m), _n_from(self.max_features, n)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        base = self.estimator if self.estimator is not None else DecisionTreeClassifier()
        self.estimators_, self.samples_, self.features_ = [], [], []
        for _ in range(self.n_estimators):
            rows = bootstrap_indices(m, n_s, self.bootstrap, rng)
            cols = (bootstrap_indices(n, n_f, True, rng) if self.bootstrap_features
                    else np.sort(rng.permutation(n)[:n_f]))
            est = clone(base)
            if "random_state" in est.get_params():
                est.set_params(random_state=int(rng.integers(2**31 - 1)))
            est.fit(X[rows][:, cols], y_idx[rows])
            self.estimators_.append(est)
            self.samples_.append(rows)
            self.features_.append(cols)
        if self.oob_score:
            self._compute_oob(X, y_idx)
        return self

    def _member_proba(self, est, cols, X):
        """Probabilités d'un membre sur toutes les classes (vote dur : indicatrice)."""
        k = len(self.classes_)
        out = np.zeros((len(X), k))
        if hasattr(est, "predict_proba"):
            out[:, est.classes_] = est.predict_proba(X[:, cols])
        else:
            out[np.arange(len(X)), est.predict(X[:, cols]).astype(int)] = 1.0
        return out

    def _compute_oob(self, X, y_idx):
        m = len(X)
        acc = np.zeros((m, len(self.classes_)))
        for est, rows, cols in zip(self.estimators_, self.samples_, self.features_):
            oob = np.ones(m, dtype=bool)
            oob[rows] = False
            if oob.any():
                acc[oob] += self._member_proba(est, cols, X[oob])
        votes = acc.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.oob_decision_function_ = acc / votes
        seen = votes.ravel() > 0
        self.oob_score_ = float(np.mean(acc[seen].argmax(axis=1) == y_idx[seen]))
        self.n_never_oob_ = int((~seen).sum())

    def predict_proba(self, X):
        X = np.asarray(X)
        return np.mean([self._member_proba(e, c, X)
                        for e, c in zip(self.estimators_, self.features_)], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))


# --------------------------------------------------------------------- forêts


def mdi_importances(trees):
    """Importance des variables par diminution moyenne de l'impureté (MDI), à la main.

    Pour chaque arbre et chaque nœud de décision ``t`` qui coupe sur la variable ``j``, on
    ajoute ``N_t * I_t - N_gauche * I_gauche - N_droite * I_droite`` (impuretés pondérées par
    les effectifs pondérés) à l'importance de ``j`` ; on normalise par arbre pour que la somme
    vaille 1, puis on moyenne sur les arbres et on renormalise. C'est exactement ce que fait
    ``feature_importances_`` dans Scikit-Learn.

    ``trees`` : un arbre ajusté ou une liste d'arbres (par exemple ``forest.estimators_``).
    """
    if not isinstance(trees, (list, tuple)):
        trees = [trees]
    n_features = trees[0].n_features_in_
    per_tree = []
    for t in trees:
        tr = t.tree_
        imp = np.zeros(n_features)
        w, im = tr.weighted_n_node_samples, tr.impurity
        for node in range(tr.node_count):
            left, right = tr.children_left[node], tr.children_right[node]
            if left == -1:  # feuille
                continue
            imp[tr.feature[node]] += (w[node] * im[node] - w[left] * im[left]
                                      - w[right] * im[right])
        if imp.sum() > 0:
            imp /= imp.sum()
        per_tree.append(imp)
    mean = np.mean(per_tree, axis=0)
    return mean / mean.sum() if mean.sum() > 0 else mean


def tree_correlation(estimators, X, proba_class=1):
    """Corrélation moyenne entre les sorties des membres d'un ensemble, deux à deux.

    Pour des classifieurs, on corrèle la probabilité de la classe ``proba_class`` ; pour des
    régresseurs, la prédiction. Utile pour voir comment ``max_features`` décorrèle les arbres.
    """
    outs = []
    for e in estimators:
        if hasattr(e, "predict_proba"):
            outs.append(e.predict_proba(X)[:, proba_class])
        else:
            outs.append(e.predict(X))
    C = np.corrcoef(np.array(outs))
    iu = np.triu_indices_from(C, k=1)
    return float(np.nanmean(C[iu]))


# --------------------------------------------------------------------- AdaBoost


class AdaBoostSAMME:
    """AdaBoost multiclasse (SAMME), écrit pour être suivi pas à pas.

    À l'itération ``j`` :

    1. on entraîne le prédicteur ``j`` avec les poids d'instances courants ``w`` ;
    2. erreur pondérée ``r_j = sum(w[erreurs]) / sum(w)`` ;
    3. poids du prédicteur ``alpha_j = eta * (log((1 - r_j) / r_j) + log(K - 1))`` (avec
       ``K = 2`` on retrouve l'AdaBoost binaire du livre) ;
    4. les instances mal classées voient leur poids multiplié par ``exp(alpha_j)`` puis on
       renormalise.

    La prédiction est le vote pondéré par les ``alpha_j``. Avec le même ``random_state``, les
    résultats coïncident avec ``AdaBoostClassifier`` de Scikit-Learn.

    Après ``fit`` : ``estimators_``, ``estimator_weights_`` (alpha), ``estimator_errors_``
    (r), ``sample_weights_`` (liste des poids utilisés à chaque itération, normalisés).
    """

    def __init__(self, estimator=None, n_estimators=50, learning_rate=1.0, random_state=None):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rs = check_random_state(self.random_state)
        base = self.estimator if self.estimator is not None else DecisionTreeClassifier(max_depth=1)
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        m = len(X)
        w = np.full(m, 1.0 / m)
        eps = np.finfo(float).eps
        self.estimators_, self.sample_weights_ = [], []
        alphas, errors = [], []
        for j in range(self.n_estimators):
            w = np.clip(w, eps, None)
            self.sample_weights_.append(w.copy())
            est = clone(base)
            # même tirage que Scikit-Learn pour le random_state de chaque membre
            params = {k: rs.randint(np.iinfo(np.int32).max)
                      for k in sorted(est.get_params(deep=True))
                      if k == "random_state" or k.endswith("__random_state")}
            est.set_params(**params)
            est.fit(X, y, sample_weight=w)
            wrong = est.predict(X) != y
            r = float(np.average(wrong, weights=w))
            if r <= 0:  # prédicteur parfait : on s'arrête, avec un poids de 1
                self.estimators_.append(est)
                alphas.append(1.0)
                errors.append(0.0)
                break
            if r >= 1 - 1 / K:  # pas mieux que le hasard : on rejette ce membre
                if not self.estimators_:
                    raise ValueError("le prédicteur de base ne fait pas mieux que le hasard")
                break
            alpha = self.learning_rate * (np.log((1 - r) / r) + np.log(K - 1))
            self.estimators_.append(est)
            alphas.append(alpha)
            errors.append(r)
            if j < self.n_estimators - 1:
                w = w * np.exp(alpha * wrong)
                w /= w.sum()
        self.estimator_weights_ = np.array(alphas)
        self.estimator_errors_ = np.array(errors)
        return self

    def _votes(self, X, n=None):
        X = np.asarray(X)
        votes = np.zeros((len(X), len(self.classes_)))
        for est, a in list(zip(self.estimators_, self.estimator_weights_))[:n]:
            votes[np.arange(len(X)), np.searchsorted(self.classes_, est.predict(X))] += a
        return votes

    def decision_function(self, X):
        """Votes pondérés normalisés (somme des alphas = 1), une colonne par classe."""
        return self._votes(X) / self.estimator_weights_.sum()

    def predict(self, X):
        return self.classes_[self._votes(X).argmax(axis=1)]

    def staged_predict(self, X):
        """Prédictions de l'ensemble après 1, 2, ..., N prédicteurs."""
        X = np.asarray(X)
        votes = np.zeros((len(X), len(self.classes_)))
        for est, a in zip(self.estimators_, self.estimator_weights_):
            votes[np.arange(len(X)), np.searchsorted(self.classes_, est.predict(X))] += a
            yield self.classes_[votes.argmax(axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))


# --------------------------------------------------------------------- gradient boosting


class GradientBoostingScratch:
    """Gradient boosting d'arbres de régression (GBRT), version pédagogique.

    - ``loss="squared"`` : chaque arbre apprend les résidus ``y - F(x)``, qui sont l'opposé
      du gradient de la perte quadratique ``(y - F)^2 / 2`` ;
    - ``loss="absolute"`` : chaque arbre apprend le signe des résidus (opposé du gradient de
      ``|y - F|``), puis la valeur de chaque feuille est remplacée par la médiane des résidus
      qui y tombent (pas optimal dans la feuille).

    ``init`` : ``"mean"`` (moyenne, ou médiane pour la perte absolue, comme Scikit-Learn) ou
    ``"zero"`` (comme l'exemple à trois arbres du livre). ``learning_rate`` réduit la
    contribution de chaque arbre (*shrinkage*) ; ``subsample < 1`` donne le gradient boosting
    stochastique. Après ``fit`` : ``init_``, ``estimators_``, ``train_loss_``.
    """

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, loss="squared",
                 init="mean", subsample=1.0, random_state=None, **tree_params):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.loss = loss
        self.init = init
        self.subsample = subsample
        self.random_state = random_state
        self.tree_params = tree_params

    def _loss(self, y, F):
        r = y - F
        return float(np.mean(r ** 2) if self.loss == "squared" else np.mean(np.abs(r)))

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y, dtype=float).ravel()
        rs = check_random_state(self.random_state)
        rng = np.random.default_rng(self.random_state)
        if self.init == "zero":
            self.init_ = 0.0
        else:
            self.init_ = float(np.mean(y) if self.loss == "squared" else np.median(y))
        F = np.full(len(y), self.init_)
        self.estimators_, self.train_loss_ = [], []
        m = len(y)
        for _ in range(self.n_estimators):
            residuals = y - F
            target = residuals if self.loss == "squared" else np.sign(residuals)
            if self.subsample < 1:
                rows = np.sort(rng.permutation(m)[:max(1, int(self.subsample * m))])
            else:
                rows = np.arange(m)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, criterion="squared_error",
                                         random_state=rs, **self.tree_params)
            tree.fit(X[rows], target[rows])
            if self.loss == "absolute":  # valeur optimale de chaque feuille : la médiane
                leaves = tree.apply(X[rows])
                for leaf in np.unique(leaves):
                    tree.tree_.value[leaf, 0, 0] = np.median(residuals[rows][leaves == leaf])
            F = F + self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
            self.train_loss_.append(self._loss(y, F))
        return self

    def staged_predict(self, X):
        """Prédictions après 0 (constante initiale), 1, 2, ..., N arbres."""
        X = np.asarray(X)
        F = np.full(len(X), self.init_)
        yield F.copy()
        for tree in self.estimators_:
            F = F + self.learning_rate * tree.predict(X)
            yield F.copy()

    def predict(self, X):
        X = np.asarray(X)
        return self.init_ + self.learning_rate * sum(t.predict(X) for t in self.estimators_)


# --------------------------------------------------------------------- histogrammes


def quantile_bins(x, max_bins=255):
    """Seuils de discrétisation d'une colonne, aux quantiles (comme les HGB).

    Si la colonne a au plus ``max_bins`` valeurs distinctes, les seuils sont les milieux entre
    valeurs consécutives (aucune perte d'information) ; sinon on prend ``max_bins - 1``
    quantiles régulièrement espacés. Renvoie le tableau trié des seuils.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    distinct = np.unique(x)
    if len(distinct) <= max_bins:
        return (distinct[:-1] + distinct[1:]) / 2
    qs = np.percentile(x, np.linspace(0, 100, max_bins + 1)[1:-1], method="midpoint")
    return np.unique(qs)


def apply_bins(X, thresholds):
    """Remplace chaque valeur par l'indice de son intervalle (entier de 0 à nb seuils)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        return np.searchsorted(thresholds, X, side="left")
    return np.column_stack([np.searchsorted(t, X[:, j], side="left")
                            for j, t in enumerate(thresholds)])


# --------------------------------------------------------------------- empilement


def blending_features(estimators, X, y, cv=5, method="auto", n_jobs=None):
    """Construit le jeu d'entraînement du mélangeur (*blender*) d'un empilement.

    Pour chaque estimateur, ``cross_val_predict`` donne des prédictions « hors échantillon »
    sur tout ``X`` (chaque instance est prédite par un modèle qui ne l'a pas vue). Avec
    ``method="auto"``, on prend ``predict_proba`` si disponible (en ne gardant que la classe
    positive pour un problème binaire, comme ``StackingClassifier``), sinon
    ``decision_function``, sinon ``predict``. Renvoie la matrice des nouvelles
    caractéristiques (une ou plusieurs colonnes par estimateur).
    """
    cols = []
    for est in estimators:
        meth = method
        if method == "auto":
            meth = next(m for m in ("predict_proba", "decision_function", "predict")
                        if hasattr(est, m))
        p = cross_val_predict(clone(est), X, y, cv=cv, method=meth, n_jobs=n_jobs)
        p = np.asarray(p, dtype=float)
        if p.ndim == 1:
            p = p[:, None]
        elif meth == "predict_proba" and p.shape[1] == 2:
            p = p[:, 1:]
        cols.append(p)
    return np.hstack(cols)


# --------------------------------------------------------------------- données


def load_titanic_train():
    """Jeu d'entraînement du Titanic (``train.csv``), téléchargé et mis en cache au besoin."""
    import tarfile
    import urllib.request

    import pandas as pd

    from .utils import data_path

    tarball = data_path("titanic.tgz")
    if not tarball.is_file():
        urllib.request.urlretrieve("https://github.com/ageron/data/raw/main/titanic.tgz", tarball)
    if not data_path("titanic", "train.csv").is_file():
        with tarfile.open(tarball) as tgz:
            tgz.extractall(path=data_path(), filter="data")
    return pd.read_csv(data_path("titanic", "train.csv"))
