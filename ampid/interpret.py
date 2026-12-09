"""Stage 6: interpretation.

Permutation importance is computed on the *held-out* half of each outer CV fold
(never on the rows the model was fitted on), then averaged - a feature that
only helps the model memorise the training fold gets no credit here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import matthews_corrcoef, make_scorer

from .features import BLOCK_A, BLOCK_C


def _group_of(name: str) -> str:
    if name in BLOCK_A:
        return "A"
    if name in BLOCK_C:
        return "C"
    return "E"


def permutation_importance_cv(
    pipe, X: pd.DataFrame, y, cv, groups=None, n_repeats: int = 20, seed: int = 42
) -> pd.DataFrame:
    X = X.reset_index(drop=True)
    y = np.asarray(y)
    scorer = make_scorer(matthews_corrcoef)
    acc: dict[str, list[float]] = {c: [] for c in X.columns}
    split_iter = cv.split(X, y, groups=groups) if groups is not None else cv.split(X, y)
    for tr, te in split_iter:
        est = clone(pipe).fit(X.iloc[tr], y[tr])
        r = permutation_importance(
            est, X.iloc[te], y[te], scoring=scorer,
            n_repeats=n_repeats, random_state=seed, n_jobs=1,
        )
        for c, v in zip(X.columns, r.importances_mean):
            acc[c].append(float(v))
    out = pd.DataFrame(
        [{"feature": c, "block": _group_of(c),
          "drop_in_mcc_mean": float(np.mean(v)),
          "drop_in_mcc_std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
         for c, v in acc.items()]
    )
    return out.sort_values("drop_in_mcc_mean", ascending=False, ignore_index=True)


def shap_summary(fitted_pipe, X: pd.DataFrame, max_display: int = 20, seed: int = 42):
    """SHAP values for the final fitted pipeline.

    Uses the model-agnostic Permutation explainer on the pipeline's
    predict_proba, so it works for every estimator in the registry without
    assuming a tree structure. Returns (values, transformed_frame) or
    (None, None) if shap is unavailable.
    """
    try:
        import shap
    except ImportError:
        return None, None
    pre = fitted_pipe[:-1]
    names = list(fitted_pipe.named_steps["derived"].get_feature_names_out())
    Xt = pd.DataFrame(pre.transform(X), columns=names)
    clf = fitted_pipe.named_steps["clf"]
    bg = shap.utils.sample(Xt, min(100, len(Xt)), random_state=seed)
    # Force the Permutation explainer: with >9 columns shap would otherwise pick
    # the Exact explainer, which needs 2**n masked evaluations.
    expl = shap.explainers.Permutation(
        lambda a: clf.predict_proba(a)[:, 1], bg, seed=seed
    )
    sv = expl(Xt, max_evals=max(500, 2 * Xt.shape[1] + 1))
    return sv, Xt


def hardest_errors(df_oof: pd.DataFrame, X: pd.DataFrame, threshold: float, k: int = 10):
    """The k most confidently wrong out-of-fold predictions, with their features."""
    d = df_oof.copy()
    d["pred"] = (d["prob"] >= threshold).astype(int)
    d["wrong"] = d["pred"] != d["y"]
    d["confidence"] = np.where(d["y"] == 1, threshold - d["prob"], d["prob"] - threshold)
    worst = d[d["wrong"]].sort_values("confidence", ascending=False).head(k)
    feats = X.iloc[worst["idx"].to_numpy()].reset_index(drop=True)
    out = pd.concat(
        [worst[["idx", "y", "prob", "confidence"]].reset_index(drop=True), feats], axis=1
    )
    out["kind"] = np.where(out["y"] == 1, "FN", "FP")
    return out
