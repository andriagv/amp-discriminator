# amp-discriminator

Binary classifier separating **antimicrobial peptides (AMP)** from **non-AMP**
peptides, built to be reproducible and to report honestly rather than
favourably.

The headline result is a negative one, so it goes first.

> **Under a homology-surrogate cross-validation protocol, no machine-learning
> model in this repository beats a two-line rule.** The best model
> (L2 logistic regression) reaches out-of-fold AUC **0.755 [0.697, 0.808]**;
> the unfitted rule `Charge >= +2 AND Hydrophobic Moment >= 0.30` reaches
> **0.763**. Paired bootstrap on the difference: **−0.004, 95% CI
> [−0.055, +0.046]** — indistinguishable. Under ordinary *random* folds the same
> model does beat the rule (ΔAUC **+0.107 [+0.059, +0.159]**), which is exactly
> the optimism the brief warned about. Full numbers: [`reports/results.md`](reports/results.md).

## What this repository is honest about

Three things the supplied data cannot support, documented rather than faked:

1. **No amino-acid sequences.** The workbook holds 12 pre-computed numeric
   descriptors. So feature block **B** (AAC/DPC/CTD) and block **D** (ESM-2
   embeddings) are not implementable, and neither is **homology-filtered
   splitting** (CD-HIT / MMseqs2 at 40% identity). See
   [`ampid/features/sequence_blocks.py`](ampid/features/sequence_blocks.py) for
   what would be needed, and [`ampid/split.py`](ampid/split.py) for the
   surrogate used instead.
2. **No definition of "positive".** The sheets are named
   `Positive_Training_set` / `Negative_Training_set` with no MIC threshold, no
   target organism and no stated source for the negatives. Every number here is
   conditional on an unknown labelling criterion. The question is outstanding
   with the project owner.
3. **No MIC values and no organism**, so the second stage the brief asks about
   (activity regression, selectivity / haemolysis) is out of reach from this file.

## Quick start

```bash
python -m pip install -e ".[dev,explain]"

# raw data is not in git - put the workbook here first:
#   data/raw/amp_discriminate_v2.xlsx
make audit     # reports/data_audit.md + reports/figures/
make train     # models/model.joblib + reports/report.json + reports/results.md
make test      # pytest
```

### Predicting on an unseen file

```bash
python -m ampid.predict --model models/model.joblib \
    --input <your_test.xlsx> --out preds.csv     # id,prob_amp,prediction
python scripts/score.py --preds preds.csv --labels <your_labels.csv>
```

`predict` tolerates columns in any order, extra columns, missing feature
columns, `NaN` and non-numeric cells, alternative spellings (`pI`,
`helical_wheel`, `Net Charge`, …), a missing `id` column, and a `label` column
(ignored for prediction, used to print metrics). It exits with code 2 and a
message naming the contract when the file genuinely cannot be used. Imputation
and scaling live **inside** the sklearn pipeline, so inference goes through the
same code path as training. Full rules:
[`docs/data_contract.md`](docs/data_contract.md).

The decision threshold is **not 0.5** — it is chosen on out-of-fold
cross-validation predictions and stored inside the model bundle, so it travels
with the model. The stored value (0.255) favours recall hard: it calls 73% of
everything AMP. For a balanced yes/no verdict, pass `--threshold 0.5`; the
probabilities are identical either way, only the call changes.

Note that the model uses **9 of the 12** contract columns: the three structural
descriptors (`Depth`, `Tilt angle`, `Aggregation`) are accepted, validated, and
then ignored, because the ablation showed they add nothing. `predict` prints the
list of columns it actually used on every run.

## Data

280 peptides, exactly balanced: 140 AMP / 140 non-AMP, 12 numeric features, no
missing cells, no duplicate rows, no conflicting labels.

Two collection artefacts the audit found and the code handles explicitly:

- `Isoelectric Point` is **clipped at 14.0** by whatever tool produced it:
  124/280 rows sit at exactly 14.0 (90 positives, 34 negatives). "At the
  ceiling" becomes an explicit flag rather than a numeric value it is not.
- `Aggregation` is **zero-inflated and heavy-tailed**: 190/280 rows are exactly
  0, with a tail to 884. Handled with `log1p` plus a zero flag.

No single feature exceeds the brief's AUC 0.95 leakage line. The strongest alone
is `Isoelectric Point` at 0.788, then `Charge` 0.766. Details:
[`reports/data_audit.md`](reports/data_audit.md).

## Evaluation protocol

Two protocols are reported side by side, deliberately:

| protocol | what it is | what it is good for |
|---|---|---|
| **random** | `RepeatedStratifiedKFold(5 × 5, seed=42)` | comparable to published numbers; optimistic |
| **grouped** | `StratifiedGroupKFold(5)` on 40 feature-space clusters | a *surrogate* for homology-filtered folds; harsh |

The grouped protocol clusters peptides in standardised feature space (within
each class, so no cluster straddles the label) and never splits a cluster across
train and test. It is **not** homology filtering and is not reported as such —
two unrelated peptides can share a descriptor profile and two homologues can
differ in one. The true out-of-distribution number is probably below both
columns.

Headline metrics are **MCC** and **AUPRC**, with AUC, accuracy, sensitivity and
specificity alongside. Everything is seeded; two runs give the same numbers.

## Results

### Model comparison

Mean ± sd over folds. `AUC gap` = random minus grouped: the size of the optimism
random folds buy you. Nothing is removed from this table, including the models
that lose.

| model | MCC (grouped) | AUPRC (grouped) | AUC (grouped) | MCC (random) | AUC (random) | AUC gap |
|---|---|---|---|---|---|---|
| **logreg_l2** (selected) | **0.414 ± 0.305** | 0.770 ± 0.179 | 0.805 ± 0.166 | 0.578 ± 0.092 | 0.872 ± 0.042 | +0.067 |
| logreg_l1 | 0.397 ± 0.330 | 0.773 ± 0.178 | 0.806 ± 0.162 | 0.580 ± 0.089 | 0.871 ± 0.042 | +0.065 |
| soft_voting | 0.329 ± 0.213 | 0.681 ± 0.172 | 0.758 ± 0.149 | 0.658 ± 0.079 | 0.901 ± 0.036 | +0.143 |
| svm_rbf | 0.322 ± 0.269 | 0.673 ± 0.183 | 0.726 ± 0.119 | 0.661 ± 0.082 | 0.894 ± 0.035 | +0.168 |
| random_forest | 0.289 ± 0.236 | 0.613 ± 0.212 | 0.687 ± 0.158 | 0.661 ± 0.070 | 0.889 ± 0.037 | +0.202 |
| hist_gbdt | 0.277 ± 0.189 | 0.651 ± 0.200 | 0.715 ± 0.156 | 0.615 ± 0.100 | 0.892 ± 0.040 | +0.177 |
| extra_trees | 0.231 ± 0.284 | 0.613 ± 0.201 | 0.679 ± 0.193 | 0.675 ± 0.066 | 0.892 ± 0.033 | +0.214 |

Read the `AUC gap` column before the MCC column. The models that look best under
random folds — the ensembles and the trees — lose the most when folds respect
clusters. The simplest model generalises best. That ordering is the main
methodological result of this repository.

Nested CV on the selected model (inner loop tunes `C`, outer loop measures)
gives outer-fold MCC 0.414 ± 0.305 — no better than the untuned default, and the
chosen `C` differs across outer folds (1.0, 3.0, 3.0, 3.0, 10.0). At n=280 the
tuning is not identifying a stable optimum, so the default is kept.

### Feature-block ablation

MCC under grouped CV. Block **A** = the 9 descriptors derivable from sequence;
**C** = `Depth`, `Tilt angle`, `Aggregation` (structural/experimental, usually
unavailable for a new candidate); **E** = our derived transforms.

| feature set | logreg_l2 | svm_rbf | hist_gbdt |
|---|---|---|---|
| **A (cheap only)** — selected | **0.414** | 0.322 | 0.277 |
| C (expensive only) | 0.198 | 0.280 | 0.251 |
| A+C | 0.330 | 0.339 | 0.234 |
| A + derived(E) | 0.399 | 0.228 | 0.236 |
| A+C + derived(E) | 0.274 | 0.190 | 0.260 |

**The expensive block is worth nothing here.** Adding C to A changes MCC by
−0.085 (logreg), +0.017 (SVM), −0.043 (GBDT): no gain, and within the noise in
every case. That is the practical answer to the brief's cost question — the
structural and experimental descriptors a new candidate peptide will not have
are also the ones the model does not need. The derived block E did not pay
either and is disabled in the final model; it is kept in the code because the
ceiling and zero-inflation it encodes are real properties of the data, and it
would matter for a model that used `Aggregation` at all.

### Decision threshold

Chosen on pooled out-of-fold predictions by maximising MCC: **0.255**, not 0.5.
The cut is derived on the *calibrated* out-of-fold predictions, because
calibration rescales the probabilities and the shipped threshold has to be on
the shipped scale (uncalibrated, the optimum sits at 0.197).

| threshold | MCC | sensitivity | specificity | precision | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|
| 0.500 (default) | 0.401 | 0.729 | 0.671 | 0.689 | 102 | 46 | 94 | 38 |
| 0.255 (chosen) | 0.514 | 0.957 | 0.500 | 0.657 | 134 | 70 | 70 | 6 |

Treat that value as soft: resampling the 280 rows moves the MCC-optimal
threshold anywhere in **[0.157, 0.331]**. The chosen point buys recall at a
real cost in specificity — it calls 73% of everything AMP and its specificity
is 0.50, i.e. a negative call carries no information. For a screening funnel
that may be the right trade; downstream of a synthesis budget it is not, and 0.5
is the more sensible operating point. Both rows are given so the choice stays
yours.

### Calibration

| variant | Brier | ECE |
|---|---|---|
| uncalibrated | 0.2101 | 0.1660 |
| isotonic | 0.2261 | 0.1851 |
| **sigmoid (applied)** | **0.2009** | 0.1439 |

Platt scaling is applied because it is the only variant that improves the
out-of-fold Brier score, and it barely does (−0.009). An ECE of 0.14 means the
predicted probabilities are off by about 14 percentage points on average, so
they are usable for ranking and not as calibrated risks.

### Under class imbalance

The training set is 1:1. A real screen is not. AUPRC recomputed by subsampling:

| neg:pos | AUPRC | random-ranking AUPRC | lift | pos / neg used | reliable |
|---|---|---|---|---|---|
| 1:1 | 0.709 ± 0.000 | 0.500 | ×1.4 | 140 / 140 | yes |
| 1:10 | 0.261 ± 0.090 | 0.091 | ×2.9 | 14 / 140 | yes |
| 1:100 | 0.132 ± 0.272 | 0.007 | ×18.6 | 1 / 140 | **no** |

This is the table that matters for deployment, with one caveat that cancels its
last row. The balanced AUPRC of 0.709 is not what a 1:10 library would give
you — 0.261 is, roughly four candidates to screen per hit, against eleven for
random ranking. The **1:100 row is not a usable estimate**: with only 140
negatives available, reaching that ratio means subsampling down to a *single*
positive, and its standard deviation (0.272) is twice its mean. It is reported
because the brief asks for the ratio, not because the number means anything.
Answering the 1:100 question properly needs more negatives, not more compute.

### Uncertainty

Stratified bootstrap, 95% percentile intervals on pooled out-of-fold
predictions (grouped protocol):

- **AUC** 0.755 [0.697, 0.808]
- **AUPRC** 0.709 [0.648, 0.772]
- **MCC** 0.514 [0.430, 0.595]

Paired bootstrap on ΔAUC, same resamples for both sides:

| comparison | ΔAUC | 95% CI | distinguishable? |
|---|---|---|---|
| logreg_l2 vs logreg_l1 | +0.001 | [−0.003, +0.004] | no |
| logreg_l2 vs **rule-based** | −0.004 | [−0.055, +0.046] | **no** |
| logreg_l2 (random CV) vs rule-based | +0.107 | [+0.059, +0.159] | yes |

No "best model" is declared inside that noise.

### What the model uses

Permutation importance on held-out folds (drop in MCC when a column is shuffled):

| feature | block | ΔMCC |
|---|---|---|
| Hydrophobicity | A | 0.126 |
| Helical Weel | A | 0.109 |
| Charge | A | 0.102 |
| ppII Propensity | A | 0.062 |
| Linear Moment | A | 0.048 |
| Amphiphilicity index | A | 0.031 |
| Isoelectric Point | A | 0.009 |

SHAP agrees on the top group (`Charge`, `Hydrophobicity`, `Helical Weel`,
`ppII Propensity`). Note that `Isoelectric Point` is the strongest feature
*alone* (AUC 0.788) yet nearly worthless *in the model* — it is 0.72-correlated
with `Charge`, which carries the same information without the 14.0 ceiling.

All ten of the most confidently wrong out-of-fold predictions are **false
positives**, and every one is an unusually cationic negative: +1.25 sd in
`Charge` and +1.24 sd in `Isoelectric Point` relative to the other negatives.
The model's failure mode is therefore specific and predictable — it calls any
highly charged peptide antimicrobial. Charge is necessary for membrane
disruption but not sufficient, and with no sequence information there is nothing
in these 12 columns that distinguishes a cationic AMP from a cationic
non-AMP.

## Limitations

Read this section before using anything here.

1. **The model does not beat a two-line rule** under the grouped protocol. If
   the goal is a usable screen today, the rule is cheaper, needs two numbers
   instead of twelve, and performs the same within the bootstrap interval. The
   model's advantage appears only under random folds, which is the optimism the
   brief predicted.
2. **"AMP" is undefined here.** Without the MIC threshold, the organism and the
   provenance of the negatives, we cannot say what the model predicts the
   probability *of*. If the held-back test set was labelled under a different
   rule, the metrics will not transfer and the numbers will not show why.
3. **No homology control.** The grouped protocol is a feature-space surrogate.
   Peptide datasets are full of close homologues; with the true 40%-identity
   clustering, the honest number is likely below 0.755 AUC.
4. **n = 280, 12 features, perfectly balanced.** None of those three is a
   realistic screening condition. The 1:100 row above is the closest thing here
   to a deployment estimate.
5. **Unknown provenance of the descriptors.** The units and scales behind
   `Hydrophobicity`, `Disordering`, `ppII Propensity` and
   `Amphiphilicity index` are not documented. If the test file comes from a
   different tool, the model's input is silently on a different scale and the
   output is meaningless. This is the largest single risk to the test-set
   result, and it is invisible in any metric.
6. **Probabilities are weakly calibrated** (Brier 0.201 after Platt scaling,
   ECE 0.077). Use them to rank, not to quote a risk.
7. **No external validation.** Everything is cross-validation on 280 rows from
   one source.
8. **The chosen threshold is unstable** ([0.157, 0.331] under bootstrap) and
   heavily favours recall — at it, specificity is exactly 0.50, so a negative
   call says nothing. Consider 0.5 instead.

## What would actually improve this

In descending order of expected value, measured against the limitations above:

1. **The sequences.** They unlock blocks B and D, real homology-filtered
   splitting, and a defensible generalisation estimate. Everything else is
   second.
2. **The labelling criterion** (MIC threshold + organism) and the source of the
   negatives.
3. **Which tool produced the 12 descriptors**, so the test file can be checked
   against the same scales.
4. **More data.** At 280 rows, model selection is largely noise-fitting; the
   ablation and the threshold both say so.

## Repository layout

```
├── config/default.yaml      every parameter: seed, folds, blocks, ratios
├── data/raw/                the supplied workbook (not in git)
├── ampid/
│   ├── schema.py            column names, types, ranges, label encoding
│   ├── io.py                loading + schema validation
│   ├── features/            blocks.py (A, C, derived E), sequence_blocks.py (B, D stubs)
│   ├── split.py             feature-space clusters, random and grouped folds
│   ├── baselines.py         rule-based, single-feature AUC
│   ├── models.py            pipeline registry + nested-CV search spaces
│   ├── evaluate.py          CV, metrics, threshold, calibration, bootstrap
│   ├── interpret.py         permutation importance, SHAP, error analysis
│   ├── audit.py             CLI: stage-1 data audit
│   ├── train.py             CLI: train + evaluate + report
│   ├── report.py            report.json -> results.md
│   └── predict.py           CLI: --input -> preds.csv
├── scripts/score.py         preds + labels -> metrics
├── reports/                 data_audit.md, results.md, report.json, figures/
├── models/                  model.joblib (pipeline + threshold + columns + versions)
├── docs/data_contract.md    the schema, in prose
├── model_card.md            scope, intended use, out-of-scope use
└── tests/                   48 tests: schema, features, pipeline, CLI
```

Every number in `reports/results.md` is generated by `python -m ampid.train`,
written to `reports/report.json`, and rendered from that JSON — nothing in the
prose is typed by hand. Notebooks are for exploration only and are not the
source of any reported figure.

## Reproducibility

`seed: 42` in `config/default.yaml`, `random_state` on every estimator and
splitter, dependencies pinned to exact versions in `pyproject.toml`. The model
bundle records the `ampid` and `scikit-learn` versions it was trained with.

Verified, not assumed: two full `make train` runs were compared leaf by leaf
through `reports/report.json`. Of ~2,600 numbers, 6 differed — all in the 16th
significant digit (e.g. `0.13140053927478998` vs `0.13140053927478995`), none in
a reported figure. That residue is float summation order under `n_jobs=-1`, not
a seeding gap. Every number in this README and in `reports/` is reproducible to
far more precision than it is meaningful.

Literature values used (approximate, not fitted): the rule-based cut-offs for
cationic amphipathic AMPs follow the classic descriptions in Yeaman & Yount
(2003) and Fjell et al. (2012). Where an exact scale was not known it is marked
as an approximation in the code rather than invented.
