"""The pipeline, the splitters, and the metric/threshold machinery."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from ampid.baselines import rule_based_predict, single_feature_auc
from ampid.evaluate import (
    best_threshold,
    binary_metrics,
    bootstrap_ci,
    cv_predictions,
    imbalance_auprc,
    pooled_oof,
)
from ampid.models import model_registry
from ampid.schema import FEATURES
from ampid.split import cluster_report, feature_space_groups, grouped_cv, random_cv


def test_every_pipeline_fits_predicts_and_handles_nan(synthetic):
    X = synthetic[FEATURES].copy()
    X.loc[0, "Charge"] = np.nan          # the imputer is inside the pipeline
    X.loc[1, "Aggregation"] = np.nan
    y = synthetic["label"].to_numpy()
    for name, pipe in model_registry(seed=0).items():
        p = clone(pipe).fit(X, y)
        prob = p.predict_proba(X)[:, 1]
        assert prob.shape == (len(X),), name
        assert np.isfinite(prob).all(), name
        assert ((prob >= 0) & (prob <= 1)).all(), name


def test_pipeline_has_imputer_and_scaler_inside(synthetic):
    for name, pipe in model_registry().items():
        steps = list(pipe.named_steps)
        assert steps[:3] == ["derived", "imputer", "scaler"], name


def test_same_seed_same_numbers(synthetic):
    X, y = synthetic[FEATURES], synthetic["label"].to_numpy()
    pipe = model_registry(seed=7)["random_forest"]
    a = clone(pipe).fit(X, y).predict_proba(X)[:, 1]
    b = clone(pipe).fit(X, y).predict_proba(X)[:, 1]
    np.testing.assert_allclose(a, b)


def test_groups_never_straddle_the_label(synthetic):
    X, y = synthetic[FEATURES], synthetic["label"].to_numpy()
    g = feature_space_groups(X, y, n_groups=20)
    for grp in set(g):
        assert pd.Series(y[np.asarray(g) == grp]).nunique() == 1
    rep = cluster_report(g, y)
    assert rep["n_groups"] > 1


def test_grouped_folds_keep_clusters_whole(synthetic):
    X, y = synthetic[FEATURES], synthetic["label"].to_numpy()
    g = feature_space_groups(X, y, n_groups=20)
    for tr, te in grouped_cv(4, seed=0).split(X, y, groups=g):
        assert not set(np.asarray(g)[tr]) & set(np.asarray(g)[te])
        assert len(np.unique(y[te])) == 2      # stratified: both classes present


def test_cv_predictions_hold_out_every_sample(synthetic):
    X, y = synthetic[FEATURES], synthetic["label"].to_numpy()
    pipe = model_registry(seed=0)["logreg_l2"]
    oof, folds = cv_predictions(pipe, X, y, random_cv(4, 2, 0))
    assert len(folds) == 8
    pooled = pooled_oof(oof)
    assert len(pooled) == len(X)             # each sample held out at least once
    assert set(pooled["idx"]) == set(range(len(X)))


def test_threshold_is_chosen_not_assumed(synthetic):
    y = np.array([0, 0, 0, 1, 1, 1])
    prob = np.array([0.1, 0.2, 0.3, 0.35, 0.8, 0.9])
    thr, score = best_threshold(y, prob, "mcc")
    assert score == pytest.approx(1.0)
    assert 0.3 < thr < 0.35
    assert binary_metrics(y, prob, thr)["mcc"] == pytest.approx(1.0)


def test_metrics_on_a_known_case():
    y = np.array([1, 1, 0, 0])
    prob = np.array([0.9, 0.4, 0.6, 0.1])
    m = binary_metrics(y, prob, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    assert m["mcc"] == pytest.approx(0.0)
    assert m["sensitivity"] == pytest.approx(0.5)
    assert m["specificity"] == pytest.approx(0.5)


def test_bootstrap_ci_brackets_the_point_estimate(synthetic):
    y = synthetic["label"].to_numpy()
    rng = np.random.default_rng(0)
    prob = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.15, len(y)), 0, 1)
    ci = bootstrap_ci(y, prob, "auc", n=300, seed=0)
    assert ci["lo"] <= ci["point"] <= ci["hi"]


def test_imbalance_simulation_lowers_auprc(synthetic):
    y = synthetic["label"].to_numpy()
    rng = np.random.default_rng(1)
    prob = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.2, len(y)), 0, 1)
    res = imbalance_auprc(y, prob, ratios=(1, 10), n_rep=20, seed=0)
    assert res["1:1"]["auprc_mean"] >= res["1:10"]["auprc_mean"]
    assert res["1:10"]["baseline_auprc"] < res["1:1"]["baseline_auprc"]


def test_rule_based_baseline_is_the_stated_rule(synthetic):
    X = synthetic[FEATURES]
    pred = rule_based_predict(X)
    manual = ((X["Charge"] >= 2) & (X["Hydrophobic Moment"] >= 0.30)).astype(int)
    np.testing.assert_array_equal(pred, manual.to_numpy())


def test_rule_based_treats_nan_as_failing():
    X = pd.DataFrame({c: [0.0] for c in FEATURES})
    X.loc[0, "Charge"] = np.nan
    X.loc[0, "Hydrophobic Moment"] = 1.0
    assert rule_based_predict(X).tolist() == [0]


def test_single_feature_auc_is_orientation_free(synthetic):
    sf = single_feature_auc(synthetic[FEATURES], synthetic["label"].to_numpy())
    assert (sf["auc_abs"] >= 0.5).all()
    assert sf["auc_abs"].is_monotonic_decreasing
