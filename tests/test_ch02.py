"""Tests rapides des outils du chapitre 2 (homl/ch02_projet.py), sans accès réseau."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from homl.ch02_projet import (ClusterSimilarity, StandardScalerClone, bootstrap_ci, column_ratio,
                              income_category, is_id_in_test_set, lk_norm, mae,
                              make_preprocessing, pearson_r, rmse, shuffle_and_split_data,
                              split_data_with_id_hash, stratified_split)


def fake_housing(n=400, seed=0):
    """Petit jeu synthétique ayant les colonnes du jeu California housing."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "longitude": rng.uniform(-124, -114, n), "latitude": rng.uniform(32, 42, n),
        "housing_median_age": rng.integers(1, 53, n).astype(float),
        "total_rooms": rng.integers(100, 6000, n).astype(float),
        "total_bedrooms": rng.integers(20, 1200, n).astype(float),
        "population": rng.integers(50, 5000, n).astype(float),
        "households": rng.integers(20, 1500, n).astype(float),
        "median_income": rng.uniform(0.5, 15, n),
        "ocean_proximity": rng.choice(["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"], n),
    })
    df.loc[rng.random(n) < 0.05, "total_bedrooms"] = np.nan
    df["median_house_value"] = 50_000 * df["median_income"] + rng.normal(0, 20_000, n)
    return df


def test_metrics_match_sklearn():
    rng = np.random.default_rng(1)
    y, p = rng.normal(size=50), rng.normal(size=50)
    assert rmse(y, p) == pytest.approx(root_mean_squared_error(y, p))
    assert mae(y, p) == pytest.approx(mean_absolute_error(y, p))


def test_lk_norm_special_cases():
    v = np.array([3.0, -4.0, 0.0])
    assert lk_norm(v, 2) == pytest.approx(5.0)
    assert lk_norm(v, 1) == pytest.approx(7.0)
    assert lk_norm(v, np.inf) == pytest.approx(4.0)
    assert lk_norm(v, 0) == 2
    # la norme décroît avec k et tend vers le max
    assert lk_norm(v, 1) >= lk_norm(v, 2) >= lk_norm(v, 10) >= lk_norm(v, np.inf)


def test_pearson_r():
    rng = np.random.default_rng(2)
    x = rng.normal(size=200)
    y = 2 * x + rng.normal(size=200)
    assert pearson_r(x, y) == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert pearson_r(x, -3 * x) == pytest.approx(-1.0)


def test_shuffle_and_split_sizes_and_disjoint():
    df = pd.DataFrame({"a": range(1000)})
    tr, te = shuffle_and_split_data(df, 0.2, np.random.default_rng(0))
    assert len(te) == 200 and len(tr) == 800
    assert set(tr.index).isdisjoint(te.index)


def test_hash_split_is_stable_when_data_grows():
    df = pd.DataFrame({"id": range(2000)})
    _, te_old = split_data_with_id_hash(df.iloc[:1500], 0.2, "id")
    _, te_new = split_data_with_id_hash(df, 0.2, "id")
    assert set(te_old["id"]) <= set(te_new["id"])
    assert 0.15 < len(te_new) / len(df) < 0.25
    assert is_id_in_test_set(5, 1.0) and not is_id_in_test_set(5, 0.0)


def test_stratified_split_preserves_income_proportions():
    df = fake_housing(2000)
    tr, te = stratified_split(df)
    p_full = income_category(df["median_income"]).value_counts(normalize=True).sort_index()
    p_test = income_category(te["median_income"]).value_counts(normalize=True).sort_index()
    assert np.abs(p_full - p_test).max() < 0.01
    assert "income_cat" not in tr.columns


def test_standard_scaler_clone():
    df = fake_housing(300).select_dtypes(include=[np.number]).dropna()
    sc = StandardScalerClone().fit(df)
    assert np.allclose(sc.transform(df), StandardScaler().fit_transform(df))
    assert np.allclose(sc.inverse_transform(sc.transform(df)), df.to_numpy())
    assert list(sc.get_feature_names_out()) == list(df.columns)
    sc2 = StandardScalerClone(with_mean=False).fit(df.to_numpy())
    assert list(sc2.get_feature_names_out()) == [f"x{i}" for i in range(df.shape[1])]
    with pytest.raises(ValueError):
        sc.get_feature_names_out(["a", "b"])


def test_cluster_similarity_shape_and_range():
    X = np.random.default_rng(3).normal(size=(200, 2))
    cs = ClusterSimilarity(n_clusters=4, gamma=1.0, random_state=0)
    S = cs.fit_transform(X)
    assert S.shape == (200, 4)
    assert (S >= 0).all() and (S <= 1).all()
    assert len(cs.get_feature_names_out()) == 4


def test_column_ratio():
    assert np.allclose(column_ratio(np.array([[1.0, 2.0], [3.0, 4.0]])), [[0.5], [0.75]])


def test_make_preprocessing_outputs_24_columns():
    df = fake_housing(400).drop("median_house_value", axis=1)
    out = make_preprocessing(n_clusters=10).fit_transform(df)
    assert out.shape == (400, 24)
    assert not np.isnan(np.asarray(out)).any()


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(4)
    v = rng.normal(10, 2, size=500)
    lo, hi, stats = bootstrap_ci(v, np.mean, n_resamples=500, rng=0)
    assert lo < v.mean() < hi
    assert hi - lo < 1.0
    assert len(stats) == 500
