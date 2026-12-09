"""Feature blocks and derived features.

The project brief asks for four blocks:

  A  "cheap"      - computable from the sequence alone
  B  composition  - AAC (20) / DPC (400) / CTD
  C  "expensive"  - structural / experimental
  D  embeddings   - ESM-2 mean pooling

This dataset contains **no amino-acid sequences**, only 12 pre-computed
descriptors. Blocks B and D are therefore not implementable here; see
`ampid/features/sequence_blocks.py` for the stub that documents what would be
needed. What remains is:

  A  the 9 descriptors that a sequence-only tool can produce
  C  Depth, Tilt angle, Aggregation - the three that need structure/assay
  E  derived transforms of A and C (ceiling flags, log1p of heavy tails,
     one interaction motivated by the rule-based baseline)

Block E is our own addition and is reported as such in the ablation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

BLOCK_A = [
    "Hydrophobic Moment",
    "Hydrophobicity",
    "Charge",
    "Isoelectric Point",
    "Disordering",
    "Linear Moment",
    "Helical Weel",
    "ppII Propensity",
    "Amphiphilicity index",
]

BLOCK_C = ["Depth", "Tilt angle", "Aggregation"]

BLOCK_SETS = {
    "A": BLOCK_A,
    "C": BLOCK_C,
    "A+C": BLOCK_A + BLOCK_C,
}


def block_columns(block: str) -> list[str]:
    if block not in BLOCK_SETS:
        raise KeyError(f"unknown block {block!r}; known: {sorted(BLOCK_SETS)}")
    return list(BLOCK_SETS[block])


# Isoelectric point is clipped at pH 14 by whatever tool produced it: 124/280
# training rows sit at exactly 14.0. A value of exactly 14.0 therefore carries
# "at or above the tool's ceiling", which is different information from 13.9.
PI_CEILING = 14.0
# Aggregation is exactly 0 in 190/280 rows with a tail to ~884, i.e. a
# zero-inflated heavy-tailed variable; log1p plus a zero flag is the standard
# handling (e.g. Gelman & Hill 2007, ch. 4, on logging skewed predictors).
HEAVY_TAIL = ["Aggregation"]


def derived_names(cols: list[str]) -> list[str]:
    """Names of the derived columns that DerivedFeatures will add for `cols`."""
    out: list[str] = []
    if "Isoelectric Point" in cols:
        out += ["pI_at_ceiling"]
    for c in HEAVY_TAIL:
        if c in cols:
            out += [f"log1p_{c}", f"{c}_is_zero"]
    if "Charge" in cols and "Hydrophobic Moment" in cols:
        out += ["charge_x_moment"]
    if "Charge" in cols and "Isoelectric Point" in cols:
        out += ["charge_per_pI"]
    return out


class DerivedFeatures(BaseEstimator, TransformerMixin):
    """Add block-E columns. Stateless apart from remembering the input columns.

    Lives inside the sklearn pipeline, so training and inference go through
    exactly the same code path and a NaN stays a NaN until the imputer.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X, y=None):
        X = self._frame(X)
        self.feature_names_in_ = list(X.columns)
        self.derived_ = derived_names(self.feature_names_in_) if self.enabled else []
        return self

    @staticmethod
    def _frame(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        raise TypeError("DerivedFeatures expects a pandas DataFrame")

    def transform(self, X):
        X = self._frame(X)[self.feature_names_in_]
        if not self.enabled:
            return X.copy()
        out = X.copy()
        if "Isoelectric Point" in out:
            out["pI_at_ceiling"] = (
                out["Isoelectric Point"] >= PI_CEILING - 1e-9
            ).astype(float).where(out["Isoelectric Point"].notna())
        for c in HEAVY_TAIL:
            if c in out:
                out[f"log1p_{c}"] = np.log1p(out[c].clip(lower=0))
                out[f"{c}_is_zero"] = (
                    (out[c].abs() < 1e-12).astype(float).where(out[c].notna())
                )
        if "Charge" in out and "Hydrophobic Moment" in out:
            # The rule-based baseline is a conjunction of charge and muH; giving
            # the linear models their product lets them express the same idea.
            out["charge_x_moment"] = out["Charge"] * out["Hydrophobic Moment"]
        if "Charge" in out and "Isoelectric Point" in out:
            out["charge_per_pI"] = out["Charge"] / out["Isoelectric Point"].replace(0, np.nan)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.feature_names_in_) + list(self.derived_), dtype=object)
