"""Loading and schema validation.

Two entry points:
  load_training_set(cfg)  - the two-sheet workbook supplied by the project owner
  load_inference_table(path) - an unseen file handed to `ampid.predict`

The inference loader is deliberately forgiving about *shape* (column order,
extra columns, missing optional columns, NaNs) and strict about *meaning*
(unknown label encodings, out-of-range values, no usable feature column).
Everything it tolerates is tolerated the same way at training time, because
imputation lives inside the sklearn pipeline, never here.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import (
    FEATURE_RANGES,
    FEATURES,
    ID_CANDIDATES,
    LABEL_CANDIDATES,
    LABEL_COL,
)


class SchemaError(ValueError):
    """Raised when an input file cannot be interpreted under the data contract."""


def _norm(name: str) -> str:
    """Canonical form of a column name: lowercase, alphanumerics only.

    Lets 'Helical Weel', 'helical_weel' and 'HelicalWeel' all match.
    """
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


_CANON = {_norm(c): c for c in FEATURES}

# Known alternative spellings seen in the wild / likely typo corrections.
# 'Helical Weel' in the source workbook is almost certainly 'helical wheel'.
_ALIASES = {
    "helicalwheel": "Helical Weel",
    "pi": "Isoelectric Point",
    "isoelectricpoint": "Isoelectric Point",
    "hydrophobicmoment": "Hydrophobic Moment",
    "muh": "Hydrophobic Moment",
    "netcharge": "Charge",
    "tiltangle": "Tilt angle",
    "ppiipropensity": "ppII Propensity",
    "amphiphilicityindex": "Amphiphilicity index",
    "amphipathicityindex": "Amphiphilicity index",
}


def _read_any(path: str | Path, sheet_name=0) -> pd.DataFrame:
    path = Path(path)
    suf = path.suffix.lower()
    if suf in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet_name)
    if suf in {".csv", ".txt"}:
        return pd.read_csv(path)
    if suf in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t")
    raise SchemaError(
        f"Unsupported file type {suf!r}. Supported: .xlsx, .xlsm, .xls, .csv, .tsv"
    )


def harmonise_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Map the frame's columns onto the contract's feature names.

    Returns the renamed frame plus a report: which contract features were found,
    which were missing, and which incoming columns were ignored.
    """
    rename: dict[str, str] = {}
    for col in df.columns:
        key = _norm(col)
        target = _CANON.get(key) or _ALIASES.get(key)
        if target is not None and target not in rename.values():
            rename[col] = target
    out = df.rename(columns=rename)
    found = [f for f in FEATURES if f in out.columns]
    missing = [f for f in FEATURES if f not in out.columns]
    ignored = [c for c in df.columns if c not in rename and _norm(c) not in
               {_norm(x) for x in (*ID_CANDIDATES, *LABEL_CANDIDATES)}]
    return out, {"found": found, "missing": missing, "ignored": ignored}


def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Force feature columns to float. Non-numeric cells become NaN (and are counted)."""
    out = df.copy()
    coerced: dict[str, int] = {}
    for c in cols:
        before = out[c].isna().sum()
        out[c] = pd.to_numeric(out[c], errors="coerce")
        after = out[c].isna().sum()
        if after > before:
            coerced[c] = int(after - before)
    return out, coerced


def range_violations(df: pd.DataFrame, cols: list[str]) -> dict[str, int]:
    """Count values outside the contract's plausibility range, per column."""
    bad: dict[str, int] = {}
    for c in cols:
        lo, hi = FEATURE_RANGES[c]
        s = df[c]
        m = pd.Series(False, index=s.index)
        if lo is not None:
            m |= s < lo
        if hi is not None:
            m |= s > hi
        if m.any():
            bad[c] = int(m.sum())
    return bad


def _find_col(df: pd.DataFrame, candidates) -> str | None:
    norms = {_norm(c): c for c in df.columns}
    for cand in candidates:
        hit = norms.get(_norm(cand))
        if hit is not None:
            return hit
    return None


def normalise_labels(s: pd.Series) -> pd.Series:
    """Map a label column onto {0, 1}; raise on anything unrecognised.

    Accepted: 0/1, True/False, and the strings amp/non-amp, pos/neg,
    positive/negative, yes/no (case-insensitive).
    """
    mapping = {
        "1": 1, "0": 0, "true": 1, "false": 0,
        "amp": 1, "nonamp": 0, "non-amp": 0, "nonamp.": 0,
        "pos": 1, "positive": 1, "neg": 0, "negative": 0,
        "yes": 1, "no": 0, "y": 1, "n": 0,
    }
    def one(v):
        if pd.isna(v):
            raise SchemaError("label column contains missing values")
        if isinstance(v, (bool, np.bool_)):
            return int(v)
        if isinstance(v, (int, float, np.integer, np.floating)):
            if float(v) in (0.0, 1.0):
                return int(v)
            raise SchemaError(f"numeric label {v!r} is neither 0 nor 1")
        key = str(v).strip().lower().replace("_", "-")
        key = key if key in mapping else key.replace("-", "")
        if key in mapping:
            return mapping[key]
        raise SchemaError(
            f"unrecognised label value {v!r}; expected 0/1, AMP/non-AMP, pos/neg or yes/no"
        )
    return s.map(one).astype(int)


def load_training_set(
    path: str | Path,
    positive_sheet: str = "Positive_Training_set",
    negative_sheet: str = "Negative_Training_set",
) -> pd.DataFrame:
    """Load the two-sheet training workbook into one labelled frame.

    Returns columns: id, <features...>, label.
    """
    path = Path(path)
    if not path.exists():
        raise SchemaError(
            f"training file not found: {path}. Raw data is not kept in git; "
            "place the workbook at this path (see README)."
        )
    frames = []
    for sheet, lab in ((positive_sheet, 1), (negative_sheet, 0)):
        try:
            raw = _read_any(path, sheet_name=sheet)
        except ValueError as exc:
            raise SchemaError(f"sheet {sheet!r} not found in {path}: {exc}") from exc
        df, rep = harmonise_columns(raw)
        if rep["missing"]:
            raise SchemaError(
                f"sheet {sheet!r} is missing required feature columns: {rep['missing']}"
            )
        df = df[FEATURES].copy()
        df, _ = coerce_numeric(df, FEATURES)
        df[LABEL_COL] = lab
        df["id"] = [f"{'P' if lab == 1 else 'N'}{i:04d}" for i in range(len(df))]
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    return out[["id", *FEATURES, LABEL_COL]]


def load_inference_table(path: str | Path, sheet_name=0, strict: bool = True):
    """Load an unseen file for prediction.

    Returns (frame_with_contract_columns, ids, labels_or_None, report).
    Raises SchemaError only when the file cannot be used at all, or when
    `strict` and values fall outside the contract's ranges.
    """
    path = Path(path)
    if not path.exists():
        raise SchemaError(f"input file not found: {path}")
    raw = _read_any(path, sheet_name=sheet_name)
    if isinstance(raw, dict):  # a workbook read with sheet_name=None
        raw = pd.concat(raw.values(), ignore_index=True)
    if raw.empty:
        raise SchemaError(f"{path} contains no rows")

    df, rep = harmonise_columns(raw)
    if not rep["found"]:
        raise SchemaError(
            f"{path} has none of the contract's feature columns.\n"
            f"Expected (any order, extra columns ignored): {FEATURES}\n"
            f"Got: {list(raw.columns)}\n"
            "See docs/data_contract.md."
        )
    if len(rep["found"]) < 3:
        raise SchemaError(
            f"{path} provides only {rep['found']} of {len(FEATURES)} feature columns; "
            "too few to predict on. See docs/data_contract.md."
        )

    id_col = _find_col(raw, ID_CANDIDATES)
    ids = (
        raw[id_col].astype(str).to_numpy()
        if id_col is not None
        else np.array([f"row{i}" for i in range(len(raw))])
    )
    if len(set(ids)) != len(ids):
        ids = np.array([f"{v}__{i}" for i, v in enumerate(ids)])

    lab_col = _find_col(raw, LABEL_CANDIDATES)
    labels = normalise_labels(raw[lab_col]) .to_numpy() if lab_col is not None else None

    # Missing feature columns are added as all-NaN and imputed in the pipeline,
    # exactly as a NaN cell would be at training time.
    for f in rep["missing"]:
        df[f] = np.nan
    df = df[FEATURES].copy()
    df, coerced = coerce_numeric(df, FEATURES)
    bad = range_violations(df, rep["found"])
    if bad and strict:
        raise SchemaError(
            "values outside the contract's plausible ranges: "
            + ", ".join(f"{k}: {v} row(s)" for k, v in bad.items())
            + "\nIf this is intentional, re-run with --no-strict. See docs/data_contract.md."
        )
    report = {
        "n_rows": int(len(df)),
        "found": rep["found"],
        "missing": rep["missing"],
        "ignored": rep["ignored"],
        "non_numeric_cells": coerced,
        "range_violations": bad,
        "nan_per_column": {k: int(v) for k, v in df.isna().sum().items() if v},
        "has_labels": labels is not None,
    }
    return df, ids, labels, report
