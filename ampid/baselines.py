"""Baselines that ML has to beat.

1. Rule-based. The brief specifies: net charge >= +2 AND hydrophobic moment
   >= 0.30 AND length 8-50. **Length is not in this dataset**, so the length
   clause is dropped and that is recorded here and in the reports. The charge
   and muH cut-offs follow the classic cationic/amphipathic AMP description
   (Yeaman & Yount 2003; Fjell et al. 2012) - approximate literature values,
   not fitted here.
2. Single-feature AUC for every descriptor.
3. Logistic regression on standardised features (in ampid/models.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RULE = {
    "charge_min": 2.0,
    "hydrophobic_moment_min": 0.30,
    "length_range": None,  # (8, 50) in the brief; length unavailable in this dataset
}


def rule_based_predict(X: pd.DataFrame) -> np.ndarray:
    """1 if charge >= +2 and muH >= 0.30, else 0. NaN treated as failing the rule."""
    charge = X["Charge"].fillna(-np.inf)
    muh = X["Hydrophobic Moment"].fillna(-np.inf)
    return (
        (charge >= RULE["charge_min"]) & (muh >= RULE["hydrophobic_moment_min"])
    ).astype(int).to_numpy()


def rule_based_score(X: pd.DataFrame) -> np.ndarray:
    """A continuous version of the rule, so it can also be given an AUC:
    the minimum of the two standardised margins."""
    c = (X["Charge"] - RULE["charge_min"]) / max(X["Charge"].std(), 1e-9)
    m = (X["Hydrophobic Moment"] - RULE["hydrophobic_moment_min"]) / max(
        X["Hydrophobic Moment"].std(), 1e-9
    )
    return np.minimum(c.fillna(-10), m.fillna(-10)).to_numpy()


def single_feature_auc(X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """AUC of each feature used alone, plus the orientation-free max(auc, 1-auc).

    A feature with AUC < 0.5 is informative in the other direction; `auc_abs`
    is what matters when asking 'does this one column already do the job?'.
    """
    rows = []
    for c in X.columns:
        s = X[c]
        ok = s.notna()
        if ok.sum() < 10 or s[ok].nunique() < 2:
            rows.append({"feature": c, "auc": np.nan, "auc_abs": np.nan, "n": int(ok.sum())})
            continue
        a = roc_auc_score(np.asarray(y)[ok.to_numpy()], s[ok])
        rows.append(
            {"feature": c, "auc": float(a), "auc_abs": float(max(a, 1 - a)), "n": int(ok.sum())}
        )
    return pd.DataFrame(rows).sort_values("auc_abs", ascending=False, ignore_index=True)
