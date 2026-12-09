"""Stage 2-6 orchestrator: `python -m ampid.train`.

Produces, in order:
  baselines  -> rule-based, single-feature AUC, logistic regression
  ablation   -> what each feature block adds, measured not asserted
  models     -> every pipeline under the same CV, random *and* grouped
  protocol   -> threshold on OOF, calibration, imbalance simulation, bootstrap CI
  interpret  -> permutation importance on outer folds, SHAP, worst errors
  artefacts  -> models/model.joblib, reports/report.json, reports/results.md

Nothing is selected on data the model was fitted on, and no held-out "internal
test set" is used for selection - that is what the CV is for.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from . import __version__
from .baselines import RULE, rule_based_predict, rule_based_score, single_feature_auc
from .evaluate import (
    aggregate_folds,
    best_threshold,
    binary_metrics,
    bootstrap_ci,
    calibrated,
    calibration_report,
    cv_predictions,
    imbalance_auprc,
    nested_search,
    paired_bootstrap,
    pooled_oof,
)
from sklearn.metrics import roc_auc_score

from .features import BLOCK_A, BLOCK_C, DerivedFeatures
from .interpret import hardest_errors, permutation_importance_cv, shap_summary
from .io import load_training_set
from .models import SEARCH_SPACES, model_registry
from .schema import FEATURES
from .split import cluster_report, feature_space_groups, grouped_cv, random_cv

# feature sets compared in the ablation: (name, columns, derived?)
ABLATION_SETS = [
    ("A (cheap only)", BLOCK_A, False),
    ("C (expensive only)", BLOCK_C, False),
    ("A+C", BLOCK_A + BLOCK_C, False),
    ("A + derived(E)", BLOCK_A, True),
    ("A+C + derived(E)", BLOCK_A + BLOCK_C, True),
]
ABLATION_MODELS = ["logreg_l2", "svm_rbf", "hist_gbdt"]


warnings.filterwarnings(
    "ignore", message="Unknown solver options: iprint", category=Warning
)


def _log(msg: str) -> None:
    print(f"[train] {msg}", flush=True)


def run(cfg: dict, quick: bool = False) -> dict:
    seed = int(cfg["seed"])
    np.random.seed(seed)
    n_splits = int(cfg["cv"]["n_splits"])
    n_repeats = 1 if quick else int(cfg["cv"]["n_repeats"])
    n_boot = 200 if quick else int(cfg["bootstrap"]["n"])

    df = load_training_set(
        cfg["data"]["path"], cfg["data"]["positive_sheet"], cfg["data"]["negative_sheet"]
    )
    y = df["label"].to_numpy()
    X_all = df[FEATURES].copy()

    groups = feature_space_groups(X_all, y, int(cfg["cv"]["n_groups"]), seed)
    rnd = random_cv(n_splits, n_repeats, seed)
    grp = grouped_cv(n_splits, seed)

    report: dict = {
        "meta": {
            "ampid_version": __version__,
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "seed": seed,
            "quick_mode": quick,
            "config": cfg,
            "n_rows": int(len(df)),
            "n_pos": int((y == 1).sum()),
            "n_neg": int((y == 0).sum()),
            "has_sequences": False,
            "homology_filtering": "not possible - no sequences; "
                                  "feature-space clusters used as a surrogate",
            "positive_definition": "NOT DOCUMENTED in the supplied data; "
                                   "question outstanding with the project owner",
        },
        "splits": {
            "random": f"RepeatedStratifiedKFold({n_splits}x{n_repeats}, seed={seed})",
            "grouped": f"StratifiedGroupKFold({n_splits}) on feature-space clusters",
            "cluster_report": cluster_report(groups, y),
        },
    }

    # ----------------------------------------------------------- baselines
    _log("baselines")
    rb_pred = rule_based_predict(X_all)
    rb_score = rule_based_score(X_all)
    rb = binary_metrics(y, rb_pred.astype(float), 0.5)
    rb["auc_continuous_form"] = float(roc_auc_score(y, rb_score))
    report["baselines"] = {
        "rule_based": {
            "rule": "Charge >= +2 AND Hydrophobic Moment >= 0.30",
            "length_clause": "dropped - no length column in this dataset "
                             "(brief asked for 8-50)",
            "source": "approximate literature cut-offs for cationic amphipathic "
                      "AMPs (Yeaman & Yount 2003; Fjell et al. 2012); not fitted",
            "metrics": rb,
            "note": "unfitted rule, so these are in-sample numbers only in the "
                    "trivial sense: nothing was learned from the labels",
        },
        "single_feature_auc": single_feature_auc(X_all, y).to_dict("records"),
    }

    # ----------------------------------------------------------- ablation
    _log("ablation over feature blocks")
    abl = []
    for set_name, cols, derived in ABLATION_SETS:
        for mname in ABLATION_MODELS:
            pipe = model_registry(seed, derived=derived)[mname]
            Xs = X_all[cols]
            oof, folds = cv_predictions(pipe, Xs, y, grp, groups=groups)
            agg = aggregate_folds(folds)
            abl.append({
                "feature_set": set_name, "model": mname,
                "n_input_cols": len(cols),
                "n_cols_after_derived": len(
                    DerivedFeatures(enabled=derived).fit(Xs).get_feature_names_out()
                ),
                "mcc_mean": agg["mcc_mean"], "mcc_std": agg["mcc_std"],
                "auprc_mean": agg["auprc_mean"], "auprc_std": agg["auprc_std"],
                "auc_mean": agg["auc_mean"], "auc_std": agg["auc_std"],
            })
    abl_df = pd.DataFrame(abl)
    report["ablation"] = {
        "protocol": "StratifiedGroupKFold on feature-space clusters, mean +- sd over folds",
        "rows": abl,
        "deltas_vs_A": {
            m: {
                s: float(
                    abl_df.query("model == @m and feature_set == @s")["mcc_mean"].iloc[0]
                    - abl_df.query("model == @m and feature_set == 'A (cheap only)'")["mcc_mean"].iloc[0]
                )
                for s in abl_df["feature_set"].unique()
            }
            for m in ABLATION_MODELS
        },
    }

    # which feature set to carry forward: best mean MCC averaged over the
    # three probe models, decided on CV only
    best_set_name = (
        abl_df.groupby("feature_set")["mcc_mean"].mean().sort_values().index[-1]
    )
    best_cols, best_derived = next(
        (c, d) for n, c, d in ABLATION_SETS if n == best_set_name
    )
    X = X_all[best_cols]
    report["ablation"]["selected_feature_set"] = {
        "name": best_set_name,
        "columns": list(best_cols),
        "derived_enabled": bool(best_derived),
        "criterion": "highest mean MCC over the three probe models under grouped CV",
    }
    _log(f"selected feature set: {best_set_name}")

    # ------------------------------------------------------------- models
    _log("model comparison (random and grouped CV)")
    registry = model_registry(seed, derived=best_derived)
    models: dict[str, dict] = {}
    oof_store: dict[str, pd.DataFrame] = {}
    for name, pipe in registry.items():
        oof_r, folds_r = cv_predictions(pipe, X, y, rnd)
        oof_g, folds_g = cv_predictions(pipe, X, y, grp, groups=groups)
        pr, pg = pooled_oof(oof_r), pooled_oof(oof_g)
        thr_g, mcc_at_thr = best_threshold(pg["y"], pg["prob"], cfg["threshold"]["metric"])
        models[name] = {
            "random": aggregate_folds(folds_r),
            "grouped": aggregate_folds(folds_g),
            "oof_threshold_grouped": thr_g,
            "oof_mcc_at_threshold_grouped": mcc_at_thr,
            "oof_metrics_at_threshold_grouped": binary_metrics(pg["y"], pg["prob"], thr_g),
        }
        oof_store[name] = pg
        oof_store[name + "__random"] = pr
        _log(f"  {name:14s} grouped MCC {models[name]['grouped']['mcc_mean']:.3f}"
             f" +- {models[name]['grouped']['mcc_std']:.3f}"
             f" | random MCC {models[name]['random']['mcc_mean']:.3f}"
             f" | grouped AUC {models[name]['grouped']['auc_mean']:.3f}"
             f" | random AUC {models[name]['random']['auc_mean']:.3f}")
    report["models"] = models
    report["random_vs_grouped_auc_gap"] = {
        n: float(v["random"]["auc_mean"] - v["grouped"]["auc_mean"])
        for n, v in models.items()
    }

    ranked = sorted(
        models.items(),
        key=lambda kv: (kv[1]["grouped"]["mcc_mean"], kv[1]["grouped"]["auprc_mean"]),
        reverse=True,
    )
    chosen = cfg.get("final_model", "auto")
    best_name = ranked[0][0] if chosen in (None, "auto") else chosen
    runner_up = ranked[1][0]
    _log(f"best by grouped MCC: {best_name} (runner-up {runner_up})")

    # --------------------------------------------------------- nested CV
    _log("nested CV for the selected model")
    nested = {}
    if best_name in SEARCH_SPACES:
        oof_n, chosen_params, folds_n = nested_search(
            registry[best_name], SEARCH_SPACES[best_name], X, y, grp,
            groups=groups, inner_splits=3, seed=seed,
        )
        pn = pooled_oof(oof_n)
        thr_n, _ = best_threshold(pn["y"], pn["prob"], cfg["threshold"]["metric"])
        nested = {
            "model": best_name,
            "grid": {k: [str(x) for x in v] for k, v in SEARCH_SPACES[best_name].items()},
            "outer": aggregate_folds(folds_n),
            "params_per_outer_fold": chosen_params,
            "params_unstable": len({json.dumps(p, sort_keys=True) for p in chosen_params}) > 1,
            "oof_threshold": thr_n,
            "oof_metrics_at_threshold": binary_metrics(pn["y"], pn["prob"], thr_n),
            "note": "outer-fold numbers are the honest estimate of the tuned model; "
                    "if params_unstable is true, the tuning is not identifying a "
                    "stable optimum at this sample size",
        }
        oof_store["__nested"] = pn
    report["nested_cv"] = nested

    # ------------------------------------------------- threshold + calibration
    _log("threshold, calibration, imbalance, bootstrap")
    pooled = oof_store[best_name]
    thr, thr_score = best_threshold(pooled["y"], pooled["prob"], cfg["threshold"]["metric"])
    pre_cal_threshold = {
        "value": thr,
        "score_at_threshold": thr_score,
        "metrics_at_threshold": binary_metrics(pooled["y"], pooled["prob"], thr),
    }

    cal_raw = calibration_report(pooled["y"], pooled["prob"])
    cal_methods = {}
    for method in ("isotonic", "sigmoid"):
        cal_pipe = calibrated(registry[best_name], method=method, cv=5, seed=seed)
        oof_c, folds_c = cv_predictions(cal_pipe, X, y, grp, groups=groups)
        pc = pooled_oof(oof_c)
        thr_c, _ = best_threshold(pc["y"], pc["prob"], cfg["threshold"]["metric"])
        cal_methods[method] = {
            **calibration_report(pc["y"], pc["prob"]),
            "grouped": aggregate_folds(folds_c),
            "oof_threshold": thr_c,
            "oof_metrics_at_threshold": binary_metrics(pc["y"], pc["prob"], thr_c),
        }
        oof_store[f"__cal_{method}"] = pc
    # calibrate only if it actually lowers the Brier score out of fold
    best_cal = min(cal_methods, key=lambda m: cal_methods[m]["brier"])
    use_cal = cal_methods[best_cal]["brier"] < cal_raw["brier"] - 1e-4
    report["calibration"] = {
        "uncalibrated": cal_raw,
        "candidates": cal_methods,
        "decision": {
            "apply_calibration": bool(use_cal),
            "method": best_cal if use_cal else None,
            "rule": "apply CalibratedClassifierCV only if it improves the "
                    "out-of-fold Brier score",
        },
    }

    final_pooled = oof_store[f"__cal_{best_cal}"] if use_cal else pooled
    final_thr = (
        cal_methods[best_cal]["oof_threshold"] if use_cal else thr
    )

    # The threshold that ships must be the one for the pipeline that ships: a
    # calibrated model maps the same peptide to a different probability, so the
    # uncalibrated optimum would be the wrong cut on the wrong scale.
    rng_t = np.random.default_rng(seed)
    yv_t = final_pooled["y"].to_numpy()
    pv_t = final_pooled["prob"].to_numpy()
    thr_boot = []
    for _ in range(min(400, n_boot)):
        i = rng_t.integers(0, len(yv_t), len(yv_t))
        if len(np.unique(yv_t[i])) < 2:
            continue
        thr_boot.append(best_threshold(yv_t[i], pv_t[i], cfg["threshold"]["metric"])[0])
    report["threshold"] = {
        "value": float(final_thr),
        "metric": cfg["threshold"]["metric"],
        "applies_to": f"{best_name}" + (f" + {best_cal} calibration" if use_cal else ""),
        "selected_on": "pooled out-of-fold predictions of the grouped CV for the "
                       "pipeline that is shipped (calibration included); never on "
                       "any held-out test data",
        "bootstrap_spread": {
            "p05": float(np.percentile(thr_boot, 5)),
            "p50": float(np.percentile(thr_boot, 50)),
            "p95": float(np.percentile(thr_boot, 95)),
            "note": "how far the MCC-optimal threshold moves when the sample is "
                    "resampled. A wide spread means the exact value is not "
                    "identified by 280 rows and should not be read as precise.",
        },
        "metrics_at_0.5": binary_metrics(final_pooled["y"], final_pooled["prob"], 0.5),
        "metrics_at_threshold": binary_metrics(
            final_pooled["y"], final_pooled["prob"], final_thr
        ),
        "before_calibration": pre_cal_threshold,
    }

    report["imbalance_simulation"] = {
        "note": "training data is 1:1; AUPRC recomputed by subsampling to "
                "neg:pos ratios. 'baseline_auprc' is the prevalence, i.e. what "
                "random ranking would score.",
        "results": imbalance_auprc(
            final_pooled["y"], final_pooled["prob"],
            tuple(cfg["imbalance_ratios"]), n_rep=50 if quick else 200, seed=seed,
        ),
    }

    report["bootstrap_ci"] = {
        m: bootstrap_ci(final_pooled["y"], final_pooled["prob"], m,
                        threshold=final_thr, n=n_boot, seed=seed)
        for m in ("auc", "auprc", "mcc")
    }
    report["model_comparisons"] = {
        "best_vs_runner_up": {
            "a": best_name, "b": runner_up,
            **paired_bootstrap(pooled["y"], pooled["prob"],
                               oof_store[runner_up]["prob"], "auc", n_boot, seed),
        },
        "best_vs_rule_based": {
            "a": best_name, "b": "rule_based",
            **paired_bootstrap(
                y, pooled.sort_values("idx")["prob"].to_numpy(), rb_score,
                "auc", n_boot, seed),
        },
        "best_under_random_cv_vs_rule_based": {
            "a": f"{best_name} (random CV)", "b": "rule_based",
            **paired_bootstrap(
                y, oof_store[best_name + "__random"].sort_values("idx")["prob"].to_numpy(),
                rb_score, "auc", n_boot, seed),
            "note": "the same comparison under random folds, for contrast: the "
                    "grouped protocol is deliberately harsh, random folds are "
                    "deliberately optimistic, and the rule is unfitted either way",
        },
        "best_vs_logreg_l2": {
            "a": best_name, "b": "logreg_l2",
            **paired_bootstrap(pooled["y"], pooled["prob"],
                               oof_store["logreg_l2"]["prob"], "auc", n_boot, seed),
        },
        "reading": "a 95% CI for the difference that contains 0 means the two are "
                   "not distinguishable on this sample",
    }

    # ---------------------------------------------------------- final fit
    _log("fitting final model on all training rows")
    final_pipe = registry[best_name]
    if use_cal:
        final_pipe = calibrated(registry[best_name], method=best_cal, cv=5, seed=seed)
    final_pipe.fit(X, y)

    # ------------------------------------------------------- interpretation
    _log("permutation importance on outer folds")
    perm = permutation_importance_cv(
        registry[best_name], X, y, grp, groups=groups,
        n_repeats=5 if quick else 20, seed=seed,
    )
    report["permutation_importance"] = perm.to_dict("records")

    report["shap"] = {"available": False}
    try:
        _log("SHAP")
        sv, Xt = shap_summary(registry[best_name].fit(X, y), X, seed=seed)
        if sv is not None:
            mean_abs = np.abs(sv.values).mean(axis=0)
            report["shap"] = {
                "available": True,
                "explainer": "shap.Explainer (permutation) on predict_proba",
                "mean_abs_shap": [
                    {"feature": c, "mean_abs_shap": float(v)}
                    for c, v in sorted(zip(Xt.columns, mean_abs), key=lambda t: -t[1])
                ],
            }
            _shap_figure(sv, Xt)
    except Exception as exc:  # pragma: no cover - shap is optional
        report["shap"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    err = hardest_errors(final_pooled, X, final_thr, k=10)
    report["hardest_errors"] = err.to_dict("records")
    report["error_profile"] = _error_profile(err, X, y)

    # ------------------------------------------------------------ artefacts
    Path("models").mkdir(exist_ok=True)
    bundle = {
        "pipeline": final_pipe,
        "threshold": float(final_thr),
        "columns": list(best_cols),
        "derived_enabled": bool(best_derived),
        "model_name": best_name,
        "calibration": best_cal if use_cal else None,
        "feature_set": best_set_name,
        "ampid_version": __version__,
        "sklearn_version": __import__("sklearn").__version__,
        "trained_utc": report["meta"]["generated_utc"],
        "seed": seed,
        "label_encoding": {"1": "AMP", "0": "non-AMP"},
        "positive_definition": report["meta"]["positive_definition"],
    }
    joblib.dump(bundle, "models/model.joblib")
    report["final_model"] = {
        k: v for k, v in bundle.items() if k != "pipeline"
    }
    _log("wrote models/model.joblib")

    _figures(report, final_pooled, pooled, oof_store, perm, final_thr, best_name)
    return report


def _error_profile(err: pd.DataFrame, X: pd.DataFrame, y) -> dict:
    """What the worst mistakes have in common, in plain numbers."""
    if err.empty:
        return {}
    cols = [c for c in X.columns]
    out = {"n_fp": int((err["kind"] == "FP").sum()), "n_fn": int((err["kind"] == "FN").sum())}
    prof = {}
    for kind in ("FP", "FN"):
        sub = err[err["kind"] == kind]
        if sub.empty:
            continue
        own = sub[cols].mean()
        ref = X[np.asarray(y) == (1 if kind == "FN" else 0)].mean()
        sd = X.std().replace(0, np.nan)
        z = ((own - ref) / sd).sort_values(key=np.abs, ascending=False)
        prof[kind] = {
            "n": int(len(sub)),
            "most_atypical_features": [
                {"feature": k, "z_vs_own_class_mean": float(v)} for k, v in z.head(5).items()
            ],
        }
    out["profile"] = prof
    return out


def _shap_figure(sv, Xt) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    plt.figure()
    shap.summary_plot(sv.values, Xt, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig("reports/figures/shap_summary.png", dpi=130)
    plt.close("all")


def _figures(report, final_pooled, pooled, oof_store, perm, thr, best_name) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        ConfusionMatrixDisplay, precision_recall_curve, roc_curve,
    )

    out = Path("reports/figures")
    out.mkdir(parents=True, exist_ok=True)

    # model comparison: grouped vs random MCC
    m = report["models"]
    names = list(m)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    xx = np.arange(len(names))
    ax.bar(xx - 0.2, [m[n]["random"]["mcc_mean"] for n in names], 0.4,
           yerr=[m[n]["random"]["mcc_std"] for n in names], label="random CV", color="#95a5a6")
    ax.bar(xx + 0.2, [m[n]["grouped"]["mcc_mean"] for n in names], 0.4,
           yerr=[m[n]["grouped"]["mcc_std"] for n in names], label="grouped CV", color="#2c3e50")
    ax.set_xticks(xx); ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("MCC (mean +- sd over folds)")
    ax.set_title("Random vs grouped cross-validation")
    ax.legend(); fig.tight_layout()
    fig.savefig(out / "model_comparison_mcc.png", dpi=130); plt.close(fig)

    # ROC + PR of the final model
    yv, pv = final_pooled["y"].to_numpy(), final_pooled["prob"].to_numpy()
    fpr, tpr, _ = roc_curve(yv, pv)
    prec, rec, _ = precision_recall_curve(yv, pv)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, color="#2c3e50")
    axes[0].plot([0, 1], [0, 1], "k:")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title(f"ROC (out-of-fold) AUC={report['bootstrap_ci']['auc']['point']:.3f}")
    axes[1].plot(rec, prec, color="#c0392b")
    axes[1].axhline(0.5, color="k", ls=":", label="1:1 prevalence")
    axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision")
    axes[1].set_title(f"PR (out-of-fold) AUPRC={report['bootstrap_ci']['auprc']['point']:.3f}")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"{best_name}, pooled out-of-fold predictions")
    fig.tight_layout(); fig.savefig(out / "roc_pr_final.png", dpi=130); plt.close(fig)

    # reliability diagram
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k:", label="perfect")
    for key, lab, col in (
        ("uncalibrated", "uncalibrated", "#7f8c8d"),
    ):
        b = report["calibration"][key]["bins"]
        ax.plot(b["mean_predicted"], b["observed_fraction"], "o-", label=lab, color=col)
    for method, col in (("isotonic", "#c0392b"), ("sigmoid", "#2980b9")):
        b = report["calibration"]["candidates"][method]["bins"]
        ax.plot(b["mean_predicted"], b["observed_fraction"], "s--",
                label=f"{method} (Brier {report['calibration']['candidates'][method]['brier']:.3f})",
                color=col)
    ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed fraction AMP")
    ax.set_title("Reliability diagram (out-of-fold)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=130); plt.close(fig)

    # confusion matrix at the chosen threshold
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        yv, (pv >= thr).astype(int), display_labels=["non-AMP", "AMP"],
        ax=ax, colorbar=False, cmap="Blues",
    )
    ax.set_title(f"Out-of-fold confusion, threshold={thr:.3f}")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=130); plt.close(fig)

    # imbalance
    res = report["imbalance_simulation"]["results"]
    ks = list(res)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(ks, [res[k]["auprc_mean"] for k in ks],
           yerr=[res[k]["auprc_std"] for k in ks], color="#2c3e50", label="model AUPRC")
    ax.plot(ks, [res[k]["baseline_auprc"] for k in ks], "r^--", label="random-ranking AUPRC")
    ax.set_ylabel("AUPRC"); ax.set_xlabel("negative : positive ratio")
    ax.set_title("AUPRC under simulated class imbalance")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out / "imbalance_auprc.png", dpi=130); plt.close(fig)

    # permutation importance
    p = perm.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    colours = {"A": "#2c3e50", "C": "#c0392b", "E": "#16a085"}
    ax.barh(p["feature"], p["drop_in_mcc_mean"], xerr=p["drop_in_mcc_std"],
            color=[colours.get(b, "#7f8c8d") for b in p["block"]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("drop in MCC when the column is permuted (held-out folds)")
    ax.set_title("Permutation importance (navy=A cheap, red=C expensive, teal=E derived)")
    fig.tight_layout(); fig.savefig(out / "permutation_importance.png", dpi=130); plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train and evaluate the AMP discriminator.")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--out", default="reports/report.json")
    ap.add_argument("--quick", action="store_true",
                    help="fewer repeats/bootstraps; for smoke tests, not for reporting")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    report = run(cfg, quick=args.quick)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    _log(f"wrote {args.out}")

    from .report import write_results_md
    write_results_md(report, Path("reports/results.md"))
    _log("wrote reports/results.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
