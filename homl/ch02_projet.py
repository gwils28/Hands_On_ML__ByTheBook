"""Chapitre 2 : outils du projet de bout en bout (prix des logements en Californie).

On y regroupe ce que les notebooks du chapitre construisent pas à pas, pour pouvoir le
réutiliser d'un notebook à l'autre (et pour que le modèle sauvegardé avec ``joblib`` puisse
être rechargé : les classes et fonctions qu'il utilise doivent être importables).

- chargement du jeu *California housing* (``load_housing_data``) ;
- mesures de performance écrites à la main (``rmse``, ``mae``, ``lk_norm``) ;
- découpages entraînement / test (aléatoire, par hachage d'identifiant, stratifié) ;
- transformateurs personnalisés (``StandardScalerClone``, ``ClusterSimilarity``) ;
- pipeline de prétraitement complet du chapitre (``make_preprocessing``) ;
- intervalle de confiance par bootstrap (``bootstrap_ci``) ;
- petits helpers graphiques (carte des districts, schéma de validation croisée).
"""

import tarfile
import urllib.request
from zlib import crc32

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted

from .utils import data_path

#: Archive du jeu de données (dépôt de données du livre).
HOUSING_URL = "https://github.com/ageron/data/raw/main/housing.tgz"

#: Colonnes numériques et catégorielle du jeu de données.
NUM_ATTRIBS = ["longitude", "latitude", "housing_median_age", "total_rooms",
               "total_bedrooms", "population", "households", "median_income"]
CAT_ATTRIBS = ["ocean_proximity"]
TARGET = "median_house_value"

#: Bornes des 5 catégories de revenu utilisées pour la stratification.
INCOME_BINS = [0.0, 1.5, 3.0, 4.5, 6.0, np.inf]


# --------------------------------------------------------------------------- données
def load_housing_data(url=HOUSING_URL):
    """Télécharge (une seule fois) puis charge le jeu California housing en DataFrame.

    L'archive est mise en cache dans ``datasets/housing.tgz`` et extraite dans
    ``datasets/housing/housing.csv``.
    """
    tarball = data_path("housing.tgz")
    csv = data_path("housing", "housing.csv")
    if not tarball.is_file():
        urllib.request.urlretrieve(url, tarball)
    if not csv.is_file():
        with tarfile.open(tarball) as tgz:
            tgz.extractall(path=tarball.parent, filter="data")
    return pd.read_csv(csv)


# --------------------------------------------------------------------------- métriques
def rmse(y_true, y_pred):
    """Racine de l'erreur quadratique moyenne : sqrt(mean((y_pred - y_true)**2))."""
    e = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sqrt(np.mean(e ** 2)))


def mae(y_true, y_pred):
    """Erreur absolue moyenne : mean(|y_pred - y_true|)."""
    e = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.mean(np.abs(e)))


def lk_norm(v, k):
    """Norme l_k d'un vecteur : (sum |v_i|^k)^(1/k).

    Cas limites : ``k=0`` renvoie le nombre de composantes non nulles (ce n'est pas une
    vraie norme), ``k=np.inf`` renvoie le maximum des valeurs absolues.
    """
    v = np.abs(np.asarray(v, dtype=float))
    if k == 0:
        return float(np.count_nonzero(v))
    if np.isinf(k):
        return float(v.max())
    return float(np.sum(v ** k) ** (1.0 / k))


def pearson_r(x, y):
    """Coefficient de corrélation linéaire de Pearson, calculé à la main."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xc, yc = x - x.mean(), y - y.mean()
    return float((xc @ yc) / np.sqrt((xc @ xc) * (yc @ yc)))


# --------------------------------------------------------------------------- découpages
def shuffle_and_split_data(data, test_ratio, rng):
    """Découpage aléatoire simple : renvoie (train, test) en mélangeant les lignes."""
    shuffled = rng.permutation(len(data))
    n_test = int(len(data) * test_ratio)
    return data.iloc[shuffled[n_test:]], data.iloc[shuffled[:n_test]]


def is_id_in_test_set(identifier, test_ratio):
    """Vrai si le hachage CRC32 de l'identifiant tombe dans les ``test_ratio`` premiers %."""
    return crc32(np.int64(identifier)) < test_ratio * 2 ** 32


def split_data_with_id_hash(data, test_ratio, id_column):
    """Découpage stable : une ligne va au test selon le hachage de son identifiant."""
    in_test = data[id_column].apply(lambda id_: is_id_in_test_set(id_, test_ratio))
    return data.loc[~in_test], data.loc[in_test]


def income_category(median_income):
    """Catégories de revenu 1..5 (bornes ``INCOME_BINS``), pour stratifier."""
    return pd.cut(median_income, bins=INCOME_BINS, labels=[1, 2, 3, 4, 5])


def stratified_split(housing, test_size=0.2, random_state=42):
    """Découpage stratifié selon la catégorie de revenu (comme dans le chapitre).

    Renvoie ``(strat_train_set, strat_test_set)`` sans la colonne auxiliaire.
    """
    from sklearn.model_selection import train_test_split

    strat = income_category(housing["median_income"])
    train, test = train_test_split(housing, test_size=test_size, stratify=strat,
                                   random_state=random_state)
    return train.copy(), test.copy()


def load_train_test(random_state=42):
    """Raccourci : charge les données et renvoie (X_train, y_train, X_test, y_test)."""
    train, test = stratified_split(load_housing_data(), random_state=random_state)
    return (train.drop(TARGET, axis=1), train[TARGET].copy(),
            test.drop(TARGET, axis=1), test[TARGET].copy())


# --------------------------------------------------------------------------- transformateurs
class StandardScalerClone(TransformerMixin, BaseEstimator):
    """Clone pédagogique de ``StandardScaler`` (version complète de l'exercice 6).

    - ``fit`` apprend ``mean_``, ``scale_``, ``n_features_in_`` (et ``feature_names_in_``
      si on lui passe un DataFrame) ;
    - ``transform`` centre (si ``with_mean``) puis réduit ;
    - ``inverse_transform`` défait la transformation ;
    - ``get_feature_names_out`` renvoie les noms des colonnes de sortie.
    """

    def __init__(self, with_mean=True):  # pas de *args ni de **kwargs !
        self.with_mean = with_mean

    def fit(self, X, y=None):  # y est exigé par l'API même s'il ne sert pas
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns, dtype=object)
        X = check_array(X)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.n_features_in_ = X.shape[1]
        return self  # toujours renvoyer self

    def transform(self, X):
        check_is_fitted(self)
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, but {type(self).__name__} "
                             f"is expecting {self.n_features_in_} features as input")
        if self.with_mean:
            X = X - self.mean_
        return X / self.scale_

    def inverse_transform(self, X):
        check_is_fitted(self)
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, but {type(self).__name__} "
                             f"is expecting {self.n_features_in_} features as input")
        X = X * self.scale_
        return X + self.mean_ if self.with_mean else X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        if input_features is None:
            return getattr(self, "feature_names_in_",
                           np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object))
        if len(input_features) != self.n_features_in_:
            raise ValueError("input_features n'a pas la bonne longueur")
        if hasattr(self, "feature_names_in_") and not np.all(
                self.feature_names_in_ == np.asarray(input_features)):
            raise ValueError("input_features ne correspond pas à feature_names_in_")
        return np.asarray(input_features, dtype=object)


class ClusterSimilarity(TransformerMixin, BaseEstimator):
    """Similarité RBF gaussienne de chaque point aux centres trouvés par k-moyennes.

    ``fit`` regroupe les points (ex. latitude, longitude) en ``n_clusters`` groupes ;
    ``transform`` renvoie une colonne par centre : exp(-gamma * ||x - centre||^2).
    """

    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        self.n_features_in_ = self.kmeans_.n_features_in_
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]


def column_ratio(X):
    """Rapport colonne 0 / colonne 1 (garde une matrice à une colonne).

    Accepte un tableau NumPy ou un DataFrame (cas de ``set_output(transform="pandas")``).
    """
    X = np.asarray(X, dtype=float)
    return X[:, [0]] / X[:, [1]]


def ratio_name(function_transformer, feature_names_in):
    """Nom de la colonne produite par ``column_ratio``."""
    return ["ratio"]


def ratio_pipeline():
    """Imputation médiane -> rapport de deux colonnes -> standardisation."""
    return make_pipeline(SimpleImputer(strategy="median"),
                         FunctionTransformer(column_ratio, feature_names_out=ratio_name),
                         StandardScaler())


def log_pipeline():
    """Imputation médiane -> logarithme -> standardisation (attributs à queue lourde)."""
    return make_pipeline(SimpleImputer(strategy="median"),
                         FunctionTransformer(np.log, feature_names_out="one-to-one"),
                         StandardScaler())


def cat_pipeline():
    """Imputation par la modalité la plus fréquente -> encodage one-hot."""
    return make_pipeline(SimpleImputer(strategy="most_frequent"),
                         OneHotEncoder(handle_unknown="ignore"))


def make_preprocessing(n_clusters=10, gamma=1.0, random_state=42):
    """Le ``ColumnTransformer`` complet du chapitre (24 colonnes en sortie pour 10 groupes)."""
    default_num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    return ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline(), ["total_bedrooms", "total_rooms", "population",
                                 "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=n_clusters, gamma=gamma,
                                  random_state=random_state), ["latitude", "longitude"]),
        ("cat", cat_pipeline(), make_column_selector(dtype_exclude=np.number)),
    ], remainder=default_num)


# --------------------------------------------------------------------------- incertitude
def bootstrap_ci(values, statistic=np.mean, n_resamples=2000, confidence=0.95, rng=None):
    """Intervalle de confiance bootstrap (méthode des percentiles).

    On rééchantillonne ``values`` avec remise ``n_resamples`` fois, on calcule la statistique
    sur chaque rééchantillon, et on renvoie ``(bas, haut, statistiques_bootstrap)``.
    """
    rng = np.random.default_rng(rng)
    values = np.asarray(values)
    n = len(values)
    idx = rng.integers(0, n, size=(n_resamples, n))
    stats = np.array([statistic(values[i]) for i in idx])
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(stats, [alpha, 1 - alpha])
    return float(lo), float(hi), stats


# --------------------------------------------------------------------------- graphiques
def plot_map(ax, df, c=None, s=6, cmap=None, alpha=0.5, colorbar_label=None, **kw):
    """Nuage longitude / latitude des districts (une « carte » sans fond de carte).

    ``c`` : nom de colonne ou tableau de valeurs pour la couleur (carte ``SEQ`` par défaut).
    """
    import matplotlib.pyplot as plt

    from .plotting import GREEN, SEQ

    values = df[c] if isinstance(c, str) else c
    sc = ax.scatter(df["longitude"], df["latitude"], c=GREEN if values is None else values,
                    s=s, cmap=(cmap or SEQ) if values is not None else None, alpha=alpha,
                    linewidths=0, **kw)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_aspect(1 / np.cos(np.deg2rad(36)))  # respecte à peu près les proportions
    if values is not None and colorbar_label:
        cb = plt.colorbar(sc, ax=ax, shrink=0.8)
        cb.set_label(colorbar_label)
        cb.outline.set_visible(False)
    return sc


def draw_kfold(ax, k=5, n_rows=None, labels=True):
    """Schéma de la validation croisée à k plis : une ligne par tour, le pli de validation
    en ambre, les plis d'entraînement en vert."""
    from matplotlib.patches import FancyBboxPatch

    from .plotting import BG, INK2, PRIMARY, SECONDARY

    n_rows = n_rows or k
    ax.set_xlim(-1.6, k + 1.9)
    ax.set_ylim(-0.6, n_rows + 0.3)
    ax.axis("off")
    for r in range(n_rows):
        y = n_rows - 1 - r
        for j in range(k):
            val = j == r % k
            face = SECONDARY[300] if val else PRIMARY[200]
            edge = SECONDARY[700] if val else PRIMARY[600]
            ax.add_patch(FancyBboxPatch((j + 0.05, y + 0.12), 0.9, 0.7,
                                        boxstyle="round,pad=0.01,rounding_size=0.08",
                                        fc=face, ec=edge, lw=1))
            if labels and r == 0:
                ax.text(j + 0.5, n_rows + 0.05, f"pli {j + 1}", ha="center", va="bottom",
                        fontsize=8, color=INK2)
        ax.text(-0.15, y + 0.47, f"tour {r + 1}", ha="right", va="center", fontsize=8.5,
                color=INK2)
        ax.text(k + 0.2, y + 0.47, f"score $s_{{{r + 1}}}$", ha="left", va="center",
                fontsize=9, color=INK2)
    ax.set_facecolor(BG)
    return ax
