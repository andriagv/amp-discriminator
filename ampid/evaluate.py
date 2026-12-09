"""Cross-validation, metrics, thresholds, calibration, bootstrap CIs.

Design rules enforced here:
  * no metric is ever computed on data the model saw while fitting;
  * the decision threshold is chosen on out-of-fold predictions only;
  * hyperparameter search, when used, runs in an inner CV loop (nested CV);
  * every number that reaches a report is returned from this module, so the
    reports cannot drift from the computation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# ----------------------------------------------------------------- metrics


def binary_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "auprc": float(average_precision_score(y_true, prob)),
        "auc": float(roc_auc_score(y_true, prob)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "precision": float(tp / (tp + fp)) if (tp + fp) else float("nan"),
        "brier": float(brier_score_loss(y_true, prob)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "threshold": float(threshold),
    }


# --------------------------------------------------------- cross-validation


def cv_predictions(
    pipe, X: pd.DataFrame, y, cv, groups=None
) -> tuple[pd.DataFrame, list[dict]]:
    """Fit/score `pipe` over every split of `cv`.

    Returns
      oof   - one row per (split, sample) with the held-out probability. With a
              repeated CV this contains each sample once per repeat.
      folds - per-split metrics at the fixed 0.5 threshold.
    """
    X = X.reset_index(drop=True)
    y = np.asarray(y)
    recs, folds = [], []
    split_iter = (
        cv.split(X, y, groups=groups) if groups is not None else cv.split(X, y)
    )
    for k, (tr, te) in enumerate(split_iter):
        est = clone(pipe).fit(X.iloc[tr], y[tr])
        prob = est.predict_proba(X.iloc[te])[:, 1]
        recs.append(pd.DataFrame({"split": k, "idx": te, "y": y[te], "prob": prob}))
        folds.append(binary_metrics(y[te], prob, 0.5))
    oof = pd.concat(recs, ignore_index=True)
    return oof, folds


def aggregate_folds(folds: list[dict]) -> dict:
    """mean / std over splits for the scalar metrics."""
    keys = [k for k in folds[0] if k not in {"tp", "fp", "tn", "fn", "threshold"}]
    out = {}
    for k in keys:
        v = np.array([f[k] for f in folds], dtype=float)
        out[f"{k}_mean"] = float(np.nanmean(v))
        out[f"{k}_std"] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
    out["n_splits"] = len(folds)
    for k in ("tp", "fp", "tn", "fn"):
        out[k] = int(sum(f[k] for f in folds))
    return out


def pooled_oof(oof: pd.DataFrame) -> pd.DataFrame:
    """Average each sample's held-out probability across repeats.

    Used for threshold selection, calibration and error analysis, so that every
    sample contributes exactly once.
    """
    g = oof.groupby("idx").agg(y=("y", "first"), prob=("prob", "mean"))
    return g.reset_index()


# ------------------------------------------------------------ threshold


def best_threshold(y_true, prob, metric: str = "mcc") -> tuple[float, float]:
    """Threshold maximising `metric` on the given (out-of-fold) predictions.

    Candidates are the midpoints between consecutive distinct probabilities, so
    the search is exact rather than a grid approximation.
    """
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, dtype=float)
    uniq = np.unique(prob)
    if uniq.size < 2:
        return 0.5, float("nan")
    cand = np.concatenate([[uniq[0] - 1e-6], (uniq[:-1] + uniq[1:]) / 2, [uniq[-1] + 1e-6]])
    fn = {"mcc": matthews_corrcoef, "f1": lambda a, b: f1_score(a, b, zero_division=0)}[metric]
    scores = np.array([fn(y_true, (prob >= t).astype(int)) for t in cand])
    i = int(np.nanargmax(scores))
    return float(cand[i]), float(scores[i])


# ------------------------------------------------------------ bootstrap


def bootstrap_ci(
    y_true, prob, metric: str = "auc", threshold: float = 0.5,
    n: int = 2000, seed: int = 42, alpha: float = 0.05,
) -> dict:
    """Stratified bootstrap percentile CI for one metric on fixed predictions.

    This is uncertainty from the *sample*, with the model held fixed; it does
    not include the variance of refitting, which the per-fold std does.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, dtype=float)
    pos, neg = np.flatnonzero(y_true == 1), np.flatnonzero(y_true == 0)
    fns = {
        "auc": lambda a, p: roc_auc_score(a, p),
        "auprc": lambda a, p: average_precision_score(a, p),
        "mcc": lambda a, p: matthews_corrcoef(a, (p >= threshold).astype(int)),
    }
    f = fns[metric]
    vals = []
    for _ in range(n):
        idx = np.concatenate(
            [rng.choice(pos, pos.size, replace=True), rng.choice(neg, neg.size, replace=True)]
        )
        try:
            vals.append(f(y_true[idx], prob[idx]))
        except ValueError:
            continue
    vals = np.asarray(vals, dtype=float)
    return {
        "metric": metric,
        "point": float(f(y_true, prob)),
        "lo": float(np.percentile(vals, 100 * alpha / 2)),
        "hi": float(np.percentile(vals, 100 * (1 - alpha / 2))),
        "n_boot": int(vals.size),
    }


def paired_bootstrap(
    y_true, prob_a, prob_b, metric: str = "auc", n: int = 2000, seed: int = 42
) -> dict:
    """Is model A better than B? Same resamples for both, CI on the difference.

    A CI that straddles 0 means the two are indistinguishable on this sample -
    the honest answer at n=280, where a 0.01 gap is noise.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    a, b = np.asarray(prob_a, float), np.asarray(prob_b, float)
    f = {"auc": roc_auc_score, "auprc": average_precision_score}[metric]
    pos, neg = np.flatnonzero(y_true == 1), np.flatnonzero(y_true == 0)
    d = []
    for _ in range(n):
        idx = np.concatenate(
            [rng.choice(pos, pos.size, replace=True), rng.choice(neg, neg.size, replace=True)]
        )
        try:
            d.append(f(y_true[idx], a[idx]) - f(y_true[idx], b[idx]))
        except ValueError:
            continue
    d = np.asarray(d, float)
    return {
        "metric": metric,
        "diff_point": float(f(y_true, a) - f(y_true, b)),
        "lo": float(np.percentile(d, 2.5)),
        "hi": float(np.percentile(d, 97.5)),
        "p_a_better": float((d > 0).mean()),
    }


# ------------------------------------------------- imbalance simulation


def imbalance_auprc(
    y_true, prob, ratios=(1, 10, 100), n_rep: int = 200, seed: int = 42
) -> dict:
    """AUPRC under neg:pos ratios, by subsampling the majority side.

    The training set is 1:1. Real screening is closer to 1:100, where AUPRC
    collapses even when AUC does not; reporting only the balanced number
    overstates what the model would do in a screen.
    Where the data cannot supply enough negatives for a ratio, positives are
    subsampled instead and the achieved ratio is recorded.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, float)
    pos, neg = np.flatnonzero(y_true == 1), np.flatnonzero(y_true == 0)
    out = {}
    for r in ratios:
        vals, achieved, npos, nneg = [], [], [], []
        for _ in range(n_rep):
            if neg.size >= r * pos.size:
                p_idx, n_idx = pos, rng.choice(neg, r * pos.size, replace=False)
            else:
                k = max(1, neg.size // r)
                p_idx = rng.choice(pos, min(k, pos.size), replace=False)
                n_idx = neg
            idx = np.concatenate([p_idx, n_idx])
            achieved.append(n_idx.size / p_idx.size)
            npos.append(p_idx.size)
            nneg.append(n_idx.size)
            vals.append(average_precision_score(y_true[idx], prob[idx]))
        n_pos_used = float(np.mean(npos))
        out[f"1:{r}"] = {
            "auprc_mean": float(np.mean(vals)),
            "auprc_std": float(np.std(vals, ddof=1)),
            "baseline_auprc": float(1.0 / (1.0 + np.mean(achieved))),
            "achieved_ratio": float(np.mean(achieved)),
            "subsampled": "negatives" if neg.size >= r * pos.size else "positives",
            "n_pos_used": n_pos_used,
            "n_neg_used": float(np.mean(nneg)),
            # With a handful of positives, AUPRC is dominated by which few rows
            # were drawn: the mean is not a usable estimate.
            "reliable": bool(n_pos_used >= 10),
        }
    return out


# ------------------------------------------------------------ calibration


def calibration_report(y_true, prob, n_bins: int = 10) -> dict:
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, float)
    frac, mean_pred = calibration_curve(y_true, prob, n_bins=n_bins, strategy="quantile")
    return {
        "brier": float(brier_score_loss(y_true, prob)),
        "bins": {"mean_predicted": mean_pred.tolist(), "observed_fraction": frac.tolist()},
        "ece": float(np.mean(np.abs(frac - mean_pred))),
    }


def calibrated(pipe, method: str = "isotonic", cv: int = 5, seed: int = 42):
    """Wrap a pipeline in CalibratedClassifierCV (internal CV, no outer leakage)."""
    inner = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    return CalibratedClassifierCV(clone(pipe), method=method, cv=inner)


# ------------------------------------------------------------- nested CV


def nested_search(pipe, grid: dict, X, y, outer_cv, groups=None, inner_splits: int = 3,
                  scoring: str = "matthews_corrcoef", seed: int = 42):
    """Nested CV: inner loop tunes, outer loop measures.

    Returns pooled out-of-fold predictions and the parameters chosen per outer
    fold. The spread of those choices is itself a result: if every fold picks a
    different C, the tuning is not identifying anything real.
    """
    from sklearn.metrics import make_scorer

    X = X.reset_index(drop=True)
    y = np.asarray(y)
    scorer = make_scorer(matthews_corrcoef) if scoring == "matthews_corrcoef" else scoring
    recs, chosen, folds = [], [], []
    split_iter = outer_cv.split(X, y, groups=groups) if groups is not None else outer_cv.split(X, y)
    for k, (tr, te) in enumerate(split_iter):
        inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
        gs = GridSearchCV(clone(pipe), grid, scoring=scorer, cv=inner, n_jobs=-1, refit=True)
        gs.fit(X.iloc[tr], y[tr])
        prob = gs.best_estimator_.predict_proba(X.iloc[te])[:, 1]
        recs.append(pd.DataFrame({"split": k, "idx": te, "y": y[te], "prob": prob}))
        chosen.append({str(a): b for a, b in gs.best_params_.items()})
        folds.append(binary_metrics(y[te], prob, 0.5))
    return pd.concat(recs, ignore_index=True), chosen, folds
