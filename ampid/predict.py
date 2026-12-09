"""Inference CLI.

    python -m ampid.predict --model models/model.joblib \
        --input <file.xlsx|csv|tsv> --out preds.csv

Writes `id,prob_amp,prediction`. Tolerates: columns in any order, extra
columns, missing optional columns, NaN cells, alternative label spellings, no
id column. Fails loudly, with the contract in the message, when the file has
none of the expected feature columns or holds impossible values.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .io import SchemaError, load_inference_table
from .schema import FEATURES


def load_bundle(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise SchemaError(
            f"model not found: {path}. Run `make train` (or `python -m ampid.train`) first."
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise SchemaError(f"{path} is not an ampid model bundle")
    return bundle


def predict_frame(
    bundle: dict, df: pd.DataFrame, threshold: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    cols = bundle["columns"]
    missing = [c for c in cols if c not in df.columns]
    for c in missing:
        df[c] = np.nan
    prob = bundle["pipeline"].predict_proba(df[cols])[:, 1]
    thr = bundle["threshold"] if threshold is None else float(threshold)
    pred = (prob >= thr).astype(int)
    return prob, pred


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Predict AMP probability for peptides.")
    ap.add_argument("--model", default="models/model.joblib")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="preds.csv")
    ap.add_argument("--sheet", default=0, help="worksheet name or index for Excel input")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the threshold stored in the model bundle. "
                         "The stored value maximises MCC on out-of-fold "
                         "predictions and favours recall heavily; pass 0.5 for a "
                         "balanced yes/no call (see reports/results.md section 4)")
    ap.add_argument("--no-strict", action="store_true",
                    help="warn instead of failing on out-of-range values")
    ap.add_argument("--report", default=None, help="optional path for the input report JSON")
    args = ap.parse_args(argv)

    try:
        bundle = load_bundle(args.model)
        sheet = args.sheet
        if isinstance(sheet, str) and sheet.isdigit():
            sheet = int(sheet)
        df, ids, labels, rep = load_inference_table(
            args.input, sheet_name=sheet, strict=not args.no_strict
        )
    except SchemaError as exc:
        print(f"ampid.predict: input rejected\n\n{exc}", file=sys.stderr)
        return 2

    if rep["missing"]:
        print(f"ampid.predict: warning - these contract columns are absent and will be "
              f"imputed with the training median: {rep['missing']}", file=sys.stderr)
    if rep["nan_per_column"]:
        print(f"ampid.predict: note - NaNs imputed inside the pipeline: "
              f"{rep['nan_per_column']}", file=sys.stderr)
    if rep["range_violations"]:
        print(f"ampid.predict: warning - out-of-range values kept (--no-strict): "
              f"{rep['range_violations']}", file=sys.stderr)

    thr = bundle["threshold"] if args.threshold is None else args.threshold
    prob, pred = predict_frame(bundle, df, args.threshold)
    out = pd.DataFrame({"id": ids, "prob_amp": np.round(prob, 6), "prediction": pred})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"ampid.predict: {len(out)} rows -> {args.out}")
    print(f"  model: {bundle['model_name']} ({bundle['feature_set']}), "
          f"threshold {thr:.4f}"
          + ("" if args.threshold is None
             else f" (overridden; bundle ships {bundle['threshold']:.4f})")
          + f", ampid {bundle['ampid_version']}")
    print(f"  features used: {len(bundle['columns'])} of 12 contract columns "
          f"- {', '.join(bundle['columns'])}")
    print(f"  predicted AMP: {int(pred.sum())} / {len(pred)}")
    if labels is not None:
        from .evaluate import binary_metrics
        m = binary_metrics(labels, prob, thr)
        print(f"  input carried labels -> MCC {m['mcc']:.3f}, AUPRC {m['auprc']:.3f}, "
              f"AUC {m['auc']:.3f}")
    if args.report:
        Path(args.report).write_text(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
