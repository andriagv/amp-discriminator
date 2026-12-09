#!/usr/bin/env python3
"""Score a predictions file against held-back labels.

    python scripts/score.py --preds preds.csv --labels labels.csv

`preds.csv`  : id,prob_amp,prediction   (as written by ampid.predict)
`labels.csv` : an id column and a label column, any of the names in
               ampid/schema.py (id/ID/name..., label/Label/y/class/target),
               in any order; labels as 0/1, AMP/non-AMP, pos/neg or yes/no.

Matches on id when both sides have one, otherwise by row order (and says which
it did). Prints MCC and AUPRC first, because those are the headline metrics for
this task, then AUC, accuracy, sensitivity, specificity and the confusion matrix.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ampid.evaluate import binary_metrics, bootstrap_ci  # noqa: E402
from ampid.io import SchemaError, _find_col, normalise_labels  # noqa: E402
from ampid.schema import ID_CANDIDATES, LABEL_CANDIDATES  # noqa: E402


def _read(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise SchemaError(f"file not found: {p}")
    if p.suffix.lower() in {".xlsx", ".xls", ".xlsm"}:
        return pd.read_excel(p)
    if p.suffix.lower() in {".tsv", ".tab"}:
        return pd.read_csv(p, sep="\t")
    return pd.read_csv(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Score preds.csv against labels.")
    ap.add_argument("--preds", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the threshold; by default the `prediction` "
                         "column from ampid.predict is used as-is")
    ap.add_argument("--json", default=None, help="also write the metrics as JSON")
    args = ap.parse_args(argv)

    try:
        preds = _read(args.preds)
        labs = _read(args.labels)
    except SchemaError as exc:
        print(f"score: {exc}", file=sys.stderr)
        return 2

    if "prob_amp" not in preds.columns:
        print("score: predictions file has no `prob_amp` column; expected the "
              "output of `python -m ampid.predict` (id,prob_amp,prediction)",
              file=sys.stderr)
        return 2

    lab_col = _find_col(labs, LABEL_CANDIDATES)
    if lab_col is None:
        print(f"score: no label column found in {args.labels}. Accepted names: "
              f"{list(LABEL_CANDIDATES)}", file=sys.stderr)
        return 2
    try:
        y = normalise_labels(labs[lab_col])
    except SchemaError as exc:
        print(f"score: {exc}", file=sys.stderr)
        return 2

    pid = _find_col(preds, ID_CANDIDATES)
    lid = _find_col(labs, ID_CANDIDATES)
    if pid is not None and lid is not None:
        merged = preds.assign(_k=preds[pid].astype(str)).merge(
            labs.assign(_k=labs[lid].astype(str), _y=y.to_numpy())[["_k", "_y"]],
            on="_k", how="inner",
        )
        how = f"matched on id ({pid} ~ {lid})"
        if len(merged) != len(preds):
            print(f"score: warning - {len(preds) - len(merged)} of {len(preds)} "
                  f"predicted rows had no matching label id", file=sys.stderr)
        if merged.empty:
            print("score: no ids matched between the two files", file=sys.stderr)
            return 2
        prob = merged["prob_amp"].to_numpy(float)
        pred_col = merged["prediction"].to_numpy() if "prediction" in merged else None
        y_true = merged["_y"].to_numpy(int)
    else:
        if len(preds) != len(labs):
            print(f"score: no id column on both sides and the row counts differ "
                  f"({len(preds)} vs {len(labs)}); cannot align", file=sys.stderr)
            return 2
        how = "matched by row order (no id column on both sides)"
        prob = preds["prob_amp"].to_numpy(float)
        pred_col = preds["prediction"].to_numpy() if "prediction" in preds else None
        y_true = y.to_numpy(int)

    if args.threshold is not None:
        thr = args.threshold
    elif pred_col is not None:
        # recover the threshold the model shipped with, from its own output
        pos, neg = prob[np.asarray(pred_col) == 1], prob[np.asarray(pred_col) == 0]
        thr = float((pos.min() + neg.max()) / 2) if pos.size and neg.size else 0.5
    else:
        thr = 0.5

    m = binary_metrics(y_true, prob, thr)
    ci = {k: bootstrap_ci(y_true, prob, k, threshold=thr, n=2000, seed=42)
          for k in ("auc", "auprc", "mcc")}

    print(f"scored {len(y_true)} rows; {how}")
    print(f"prevalence: {y_true.mean():.3f} positive ({int(y_true.sum())}/{len(y_true)})")
    print(f"threshold used: {thr:.4f}"
          + ("" if args.threshold is not None else " (recovered from the prediction column)"))
    print()
    print(f"  MCC          {m['mcc']:.3f}  95% CI [{ci['mcc']['lo']:.3f}, {ci['mcc']['hi']:.3f}]")
    print(f"  AUPRC        {m['auprc']:.3f}  95% CI [{ci['auprc']['lo']:.3f}, {ci['auprc']['hi']:.3f}]")
    print(f"  AUC          {m['auc']:.3f}  95% CI [{ci['auc']['lo']:.3f}, {ci['auc']['hi']:.3f}]")
    print(f"  accuracy     {m['accuracy']:.3f}")
    print(f"  F1           {m['f1']:.3f}")
    print(f"  sensitivity  {m['sensitivity']:.3f}")
    print(f"  specificity  {m['specificity']:.3f}")
    print(f"  precision    {m['precision']:.3f}")
    print(f"  Brier        {m['brier']:.3f}")
    print()
    print("  confusion matrix (rows true, cols predicted)")
    print(f"            pred 0   pred 1")
    print(f"    true 0  {m['tn']:7d} {m['fp']:8d}")
    print(f"    true 1  {m['fn']:7d} {m['tp']:8d}")

    if args.json:
        Path(args.json).write_text(json.dumps({"metrics": m, "ci": ci, "match": how}, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
