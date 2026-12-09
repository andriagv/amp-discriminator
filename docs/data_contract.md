# Data contract

Authoritative for what `ampid` reads and writes. The machine-readable copy is
`ampid/schema.py`; `tests/test_schema_io.py::test_schema_and_doc_agree` fails if
the two drift apart.

## 1. Training input

File supplied by the project owner: `data/raw/amp_discriminate_v2.xlsx`
(not in git - provenance and licence are not documented; see §6).

Two worksheets, one per class:

| sheet | rows | label assigned |
|---|---|---|
| `Positive_Training_set` | 140 | `1` (AMP) |
| `Negative_Training_set` | 140 | `0` (non-AMP) |

Both sheets carry the same 12 columns and no others. There is **no identifier
column**, so `ampid.io.load_training_set` assigns `P0000…P0139` / `N0000…N0139`
by row order within each sheet.

## 2. Feature columns

All 12 are numeric. `block` follows the project brief: **A** = derivable from
the amino-acid sequence alone, **C** = structural or experimental, i.e. the
descriptors a brand-new candidate peptide usually will not have.

| column | block | type | accepted range | notes |
|---|---|---|---|---|
| `Hydrophobic Moment` | A | float | 0 – 10 | µH; observed 0.07 – 1.94 |
| `Hydrophobicity` | A | float | −5 – 5 | observed −1.12 – 1.83 |
| `Charge` | A | int | −30 – 60 | net charge; observed −4 – 12 |
| `Isoelectric Point` | A | float | 0 – 14 | pI is a pH, hard-bounded. **Clipped at 14.0 by the source tool: 124/280 rows sit exactly at 14.0.** |
| `Disordering` | A | float | −5 – 5 | observed −1.35 – 1.21 |
| `Linear Moment` | A | float | −5 – 5 | observed 0.00 – 0.72 |
| `Helical Weel` | A | int | 0 – 360 | degrees, in steps of 10; almost certainly "helical wheel" |
| `ppII Propensity` | A | float | −5 – 20 | polyproline-II propensity; observed 0.00 – 6.26 |
| `Amphiphilicity index` | A | float | 0 – 10 | observed 0.70 – 1.68 |
| `Depth` | C | int | 0 – 100 | membrane insertion depth; observed 4 – 42 |
| `Tilt angle` | C | int | 0 – 180 | degrees; observed 5 – 172 |
| `Aggregation` | C | float | 0 – 100000 | **zero-inflated and heavy-tailed: 190/280 rows are exactly 0, maximum 884** |

Ranges are *plausibility* bounds for catching a malformed file, not biological
limits. They are the observed training range widened generously, except where
the quantity has a definitional bound (pI ≤ 14; angles ≤ 180 / 360).
`ampid.predict` refuses a file that breaks them unless `--no-strict` is passed.

Units and the exact scales behind `Hydrophobicity`, `Disordering`,
`ppII Propensity` and `Amphiphilicity index` are **not documented in the source
file**, and are not guessed here. That matters: if the project owner's test set
is produced by a different tool or a different scale, the numbers will not be
comparable and the model's output will be meaningless. Recording which tool
produced these columns is the single most useful thing that could be added to
this contract.

## 3. Derived columns (block E)

Added inside the sklearn pipeline by `ampid.features.DerivedFeatures`, so
training and inference go through identical code:

| column | definition | why |
|---|---|---|
| `pI_at_ceiling` | `1` if `Isoelectric Point >= 14.0` | "at or above the tool's ceiling" is different information from 13.9 |
| `log1p_Aggregation` | `log1p(max(Aggregation, 0))` | tail reaches 884 with a median of 0 |
| `Aggregation_is_zero` | `1` if `Aggregation == 0` | 190/280 exact zeros - a mode, not a measurement |
| `charge_x_moment` | `Charge × Hydrophobic Moment` | lets a linear model express the rule-based baseline's conjunction |
| `charge_per_pI` | `Charge / Isoelectric Point` | charge normalised by the (ceiling-clipped) pI |

A `NaN` input stays `NaN` in the derived columns and is imputed by the
pipeline's median imputer, never by the loader.

## 4. Label encoding

`1` = AMP (antimicrobial), `0` = non-AMP. On input, `ampid` also accepts
`True`/`False`, `AMP`/`non-AMP`, `pos`/`neg`, `positive`/`negative`, `yes`/`no`
(case- and underscore-insensitive). Anything else is an error, never a silent
guess.

## 5. Inference input (the project owner's held-back test file)

```bash
python -m ampid.predict --model models/model.joblib \
    --input <test.xlsx> --out preds.csv
python scripts/score.py --preds preds.csv --labels <labels.csv>
```

`--input` accepts `.xlsx`, `.xlsm`, `.xls`, `.csv`, `.tsv`. **Tolerated:**

- columns in any order;
- extra columns (`sequence`, `notes`, anything) - ignored and listed;
- alternative spellings (`helical_wheel`, `pI`, `Net Charge`, `hydrophobic moment`, …);
- missing feature columns - filled with `NaN` and imputed by the pipeline's
  median imputer, exactly as a `NaN` cell is at training time, with a warning
  on stderr naming the columns;
- `NaN` and non-numeric cells - coerced to `NaN` and counted;
- no `id` column - ids become `row0, row1, …`;
- duplicate ids - suffixed to make them unique;
- a `label` column - ignored for prediction, but used to print metrics.

**Rejected,** with exit code 2 and the reason on stderr:

- none of the 12 feature columns present, or fewer than 3 of them;
- an empty file, or an unsupported extension;
- values outside the ranges in §2 (pass `--no-strict` to downgrade to a warning);
- an unrecognised label value;
- a model file that is not an `ampid` bundle.

## 6. Output

`preds.csv`, exactly three columns:

| column | type | meaning |
|---|---|---|
| `id` | string | from the input's id column, else `row<N>` |
| `prob_amp` | float, 6 dp | P(AMP), from the pipeline's `predict_proba` |
| `prediction` | 0/1 | `prob_amp >= threshold`, the threshold stored in the model bundle |

The threshold is **not** 0.5. It is chosen on out-of-fold cross-validation
predictions (see `reports/results.md` §4) and shipped inside
`models/model.joblib`, so predictions are reproducible without re-deriving it.

## 7. What the contract cannot promise

- **The definition of "positive" is not in the data.** The sheets are named
  `Positive_Training_set` / `Negative_Training_set` with no MIC threshold, no
  target organism, and no stated source for the negatives. Every model trained
  here inherits that unknown criterion. If the test set was labelled under a
  different rule - a different MIC cut-off, a different organism, or negatives
  drawn from a different pool - the metrics will not transfer, and the cause
  will not be visible in the numbers.
- **No sequences.** Composition features, protein-language-model embeddings and
  homology-filtered splitting are all out of reach; see `ampid/split.py`.
- **No MIC values and no organism**, so no activity regression and no
  selectivity (haemolysis / cytotoxicity) stage.
