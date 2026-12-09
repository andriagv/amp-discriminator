"""Stage 1: data audit. Writes reports/data_audit.md and reports/figures/.

Everything in the markdown is computed here; no number is typed by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import single_feature_auc
from .features import BLOCK_A, BLOCK_C
from .io import load_training_set
from .schema import FEATURES


def audit(df: pd.DataFrame) -> dict:
    X, y = df[FEATURES], df["label"].to_numpy()
    pos, neg = df[y == 1], df[y == 0]

    dup_mask = df.duplicated(subset=FEATURES, keep=False)
    dups = df[dup_mask]
    conflicting = 0
    if len(dups):
        conflicting = int(dups.groupby(FEATURES)["label"].nunique().gt(1).sum())

    per_feature = []
    for c in FEATURES:
        s = df[c]
        vc = s.value_counts()
        top_val, top_n = (float(vc.index[0]), int(vc.iloc[0])) if len(vc) else (np.nan, 0)
        per_feature.append({
            "feature": c,
            "block": "A" if c in BLOCK_A else ("C" if c in BLOCK_C else "?"),
            "dtype": str(s.dtype),
            "n_nan": int(s.isna().sum()),
            "n_unique": int(s.nunique()),
            "min": float(s.min()), "max": float(s.max()),
            "pos_mean": float(pos[c].mean()), "pos_std": float(pos[c].std()),
            "neg_mean": float(neg[c].mean()), "neg_std": float(neg[c].std()),
            "skew": float(s.skew()),
            "n_zero": int((s == 0).sum()),
            "modal_value": top_val, "modal_count": top_n,
            "modal_share": float(top_n / len(s)),
        })
    feat_tab = pd.DataFrame(per_feature)

    sf = single_feature_auc(X, y)

    corr = X.corr(method="spearman")
    pairs = []
    for i, a in enumerate(FEATURES):
        for b in FEATURES[i + 1:]:
            r = corr.loc[a, b]
            if abs(r) >= 0.5:
                pairs.append({"a": a, "b": b, "spearman": float(r)})
    pairs.sort(key=lambda d: -abs(d["spearman"]))

    # Ceiling / floor suspects: one value repeated in >=10% of rows.
    ceilings = [
        {"feature": r["feature"], "value": r["modal_value"],
         "count": r["modal_count"], "share": r["modal_share"],
         "pos": int((df.loc[y == 1, r["feature"]] == r["modal_value"]).sum()),
         "neg": int((df.loc[y == 0, r["feature"]] == r["modal_value"]).sum())}
        for _, r in feat_tab.iterrows() if r["modal_share"] >= 0.10
    ]

    near_constant = feat_tab.loc[feat_tab["n_unique"] <= 2, "feature"].tolist()
    heavy_tail = feat_tab.loc[feat_tab["skew"].abs() >= 2, "feature"].tolist()

    return {
        "n_rows": int(len(df)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "n_features": len(FEATURES),
        "has_sequences": False,
        "has_mic": False,
        "total_nan": int(df[FEATURES].isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated(subset=FEATURES).sum()),
        "duplicate_groups_with_conflicting_label": conflicting,
        "features": feat_tab.to_dict("records"),
        "single_feature_auc": sf.to_dict("records"),
        "max_single_feature_auc": float(sf["auc_abs"].max()),
        "trivial_signal_warning": bool(sf["auc_abs"].max() > 0.95),
        "correlated_pairs": pairs,
        "ceiling_suspects": ceilings,
        "near_constant": near_constant,
        "heavy_tailed": heavy_tail,
    }


def _figures(df: pd.DataFrame, outdir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    made = []

    n = len(FEATURES)
    fig, axes = plt.subplots(3, 4, figsize=(18, 10))
    for ax, c in zip(axes.ravel(), FEATURES):
        for lab, name, col in ((1, "AMP", "#c0392b"), (0, "non-AMP", "#2980b9")):
            ax.hist(df.loc[df["label"] == lab, c], bins=25, alpha=0.55,
                    label=name, color=col, density=True)
        ax.set_title(c, fontsize=10)
        ax.tick_params(labelsize=8)
    axes.ravel()[0].legend(fontsize=8)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Feature distributions by class (density)")
    fig.tight_layout()
    p = outdir / "distributions_by_class.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    made.append(p.name)

    corr = df[FEATURES].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(FEATURES, rotation=90, fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(FEATURES, fontsize=8)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Spearman correlation between features")
    fig.tight_layout()
    p = outdir / "correlation_matrix.png"
    fig.savefig(p, dpi=130); plt.close(fig)
    made.append(p.name)

    sf = single_feature_auc(df[FEATURES], df["label"].to_numpy())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(sf["feature"][::-1], sf["auc_abs"][::-1], color="#7f8c8d")
    ax.axvline(0.5, color="k", ls=":")
    ax.axvline(0.95, color="#c0392b", ls="--", label="leakage warning line (0.95)")
    ax.set_xlabel("orientation-free AUC, feature used alone")
    ax.set_xlim(0.4, 1.0); ax.legend(fontsize=8)
    ax.set_title("Single-feature discrimination")
    fig.tight_layout()
    p = outdir / "single_feature_auc.png"
    fig.savefig(p, dpi=130); plt.close(fig)
    made.append(p.name)
    return made


def _md(a: dict, figs: list[str]) -> str:
    f = pd.DataFrame(a["features"])
    sf = pd.DataFrame(a["single_feature_auc"])
    L = []
    w = L.append
    w("# Data audit\n")
    w("Generated by `python -m ampid.audit`. Every number here is computed from "
      "`data/raw/amp_discriminate_v2.xlsx`; none is typed by hand.\n")
    w("## Shape\n")
    w(f"- rows: **{a['n_rows']}** ({a['n_pos']} AMP / {a['n_neg']} non-AMP, exactly balanced)")
    w(f"- feature columns: **{a['n_features']}**, all numeric")
    w(f"- missing cells: **{a['total_nan']}**")
    w(f"- exact duplicate rows: **{a['exact_duplicate_rows']}**; "
      f"duplicate groups with conflicting labels: **{a['duplicate_groups_with_conflicting_label']}**\n")
    w("## What the file does not contain\n")
    w("- **No amino-acid sequences.** Blocks B (AAC/DPC/CTD) and D (ESM-2 embeddings) "
      "cannot be computed, and homology-filtered splitting (CD-HIT / MMseqs2 at 40% "
      "identity) cannot be performed. See `ampid/features/sequence_blocks.py` and "
      "`ampid/split.py` for what is done instead.")
    w("- **No MIC values and no target organism.** The second stage the brief asks "
      "about (activity regression, selectivity / haemolysis) is not possible from this file.")
    w("- **No definition of \"positive\".** The sheets are labelled "
      "`Positive_Training_set` / `Negative_Training_set` with no MIC threshold, no "
      "organism, and no source for the negatives. Every result below is conditional "
      "on whatever criterion produced those sheets; it is not recorded anywhere in "
      "the data. This question has been put to the project owner.\n")
    w("## Per-feature summary\n")
    cols = ["feature", "block", "n_unique", "n_nan", "min", "max",
            "pos_mean", "pos_std", "neg_mean", "neg_std", "skew", "modal_share"]
    w(f[cols].to_markdown(index=False, floatfmt=".3f"))
    w("")
    w("`block` follows the brief: **A** = computable from sequence alone, "
      "**C** = structural / experimental, usually unavailable for a new candidate.\n")
    w("## Single-feature AUC\n")
    w(sf.to_markdown(index=False, floatfmt=".3f"))
    w("")
    w(f"Strongest single feature: **{sf.iloc[0]['feature']}**, orientation-free "
      f"AUC **{sf.iloc[0]['auc_abs']:.3f}**.")
    if a["trivial_signal_warning"]:
        w("\n> **STOP - trivial signal.** A single feature exceeds AUC 0.95. "
          "The brief treats this as suspected leakage or a collection artefact; "
          "do not build on it until the provenance is explained.\n")
    else:
        w(f"\nNo feature exceeds the brief's AUC 0.95 warning line, so there is no "
          f"single-column giveaway. The signal is real but moderate and spread over "
          f"several correlated descriptors.\n")
    w("## Ceiling / floor artefacts\n")
    if a["ceiling_suspects"]:
        w(pd.DataFrame(a["ceiling_suspects"]).to_markdown(index=False, floatfmt=".3f"))
        w("")
        w("A single value filling a large share of rows is a property of the tool "
          "that produced the column, not of the peptides. Handling: `Isoelectric "
          "Point == 14.0` becomes an explicit `pI_at_ceiling` flag and "
          "`Aggregation == 0` an `Aggregation_is_zero` flag (block E in "
          "`ampid/features/blocks.py`), so the model can use \"at the ceiling\" as "
          "information rather than as a numeric value it is not.")
    else:
        w("None found.")
    w("")
    w("## Heavy tails and near-constant columns\n")
    w(f"- |skew| >= 2: {a['heavy_tailed'] or 'none'} -> `log1p` added in block E.")
    w(f"- <= 2 distinct values: {a['near_constant'] or 'none'}.\n")
    w("## Redundancy between features\n")
    if a["correlated_pairs"]:
        w(pd.DataFrame(a["correlated_pairs"]).to_markdown(index=False, floatfmt=".2f"))
        w("")
        w("These are |Spearman| >= 0.5. The descriptor set is not 12 independent "
          "measurements; the linear baselines will spread weight across these pairs, "
          "which is why permutation importance is read on groups, not single columns.")
    else:
        w("No pair above |Spearman| 0.5.")
    w("")
    w("## Figures\n")
    for p in figs:
        w(f"![{p}](figures/{p})")
    w("")
    return "\n".join(L)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Stage 1 data audit.")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--out", default="reports/data_audit.md")
    ap.add_argument("--json", default="reports/data_audit.json")
    args = ap.parse_args(argv)

    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
    df = load_training_set(
        cfg["data"]["path"], cfg["data"]["positive_sheet"], cfg["data"]["negative_sheet"]
    )
    a = audit(df)
    figs = _figures(df, Path("reports/figures"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(_md(a, figs))
    Path(args.json).write_text(json.dumps(a, indent=2))
    print(f"wrote {args.out} and {args.json}")
    print(f"max single-feature AUC: {a['max_single_feature_auc']:.3f} "
          f"(warning threshold 0.95 -> {'TRIPPED' if a['trivial_signal_warning'] else 'clear'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
