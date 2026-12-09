import numpy as np
import pandas as pd
import pytest

from ampid.schema import FEATURES


@pytest.fixture(scope="session")
def synthetic():
    """A small, deterministic, schema-valid labelled frame.

    Deliberately synthetic: the tests must pass in a clean checkout, where
    data/raw/ is empty because the raw workbook is not in git.
    """
    rng = np.random.default_rng(0)
    n = 120
    rows = {}
    bounds = {
        "Hydrophobic Moment": (0.2, 2.0), "Hydrophobicity": (-1.0, 1.5),
        "Charge": (-4, 12), "Isoelectric Point": (3.0, 14.0),
        "Depth": (5, 35), "Tilt angle": (5, 170),
        "Disordering": (-1.0, 1.0), "Linear Moment": (0.1, 0.6),
        "Aggregation": (0.0, 300.0), "Helical Weel": (0, 250),
        "ppII Propensity": (0.0, 4.0), "Amphiphilicity index": (0.7, 1.2),
    }
    for c, (lo, hi) in bounds.items():
        rows[c] = rng.uniform(lo, hi, n)
    df = pd.DataFrame(rows)[FEATURES]
    # a learnable but far-from-perfect signal
    logit = 0.6 * df["Charge"] + 2.0 * df["Hydrophobic Moment"] - 5.0
    p = 1 / (1 + np.exp(-logit))
    df["label"] = (rng.uniform(size=n) < p).astype(int)
    if df["label"].nunique() < 2:          # pragma: no cover
        df.loc[: n // 2, "label"] = 1
    df["id"] = [f"S{i:04d}" for i in range(n)]
    return df[["id", *FEATURES, "label"]]
