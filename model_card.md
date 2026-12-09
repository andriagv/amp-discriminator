# Model card: amp-discriminator v0.1.0

## 1. What it is

| | |
|---|---|
| Task | Binary classification: antimicrobial peptide (AMP) vs non-AMP |
| Output | `prob_amp` (float 0–1) and `prediction` (0/1) at a stored threshold |
| Final estimator | L2 logistic regression (`C=1.0`), Platt-scaled, inside a `median imputer → StandardScaler → classifier` pipeline |
| Input | 9 numeric descriptors (feature block A); see `docs/data_contract.md` |
| Decision threshold | **0.255**, chosen by maximising MCC on the calibrated out-of-fold CV predictions, stored in the bundle |
| Training data | 280 peptides, 140 AMP / 140 non-AMP, one source, supplied by the project owner (Dec 2026) |
| Trained with | ampid 0.1.0, scikit-learn 1.6.1, seed 42 |
| Artefact | `models/model.joblib` (pipeline + threshold + column list + versions) |

Chosen over six alternatives (L1 logistic, SVM-RBF, random forest, extra trees,
histogram gradient boosting, soft-voting ensemble) on mean MCC under a grouped
cross-validation protocol. It is the simplest candidate and the one that loses
the least when folds respect clusters.

## 2. Measured performance

Pooled out-of-fold predictions, `StratifiedGroupKFold(5)` on feature-space
clusters (see §5 for why this protocol and not random folds):

| metric | value | 95% bootstrap CI |
|---|---|---|
| AUC | 0.755 | [0.697, 0.808] |
| AUPRC | 0.709 | [0.648, 0.772] |
| MCC @ 0.255 | 0.514 | [0.430, 0.595] |
| sensitivity @ 0.255 | 0.957 | — |
| specificity @ 0.255 | 0.500 | — |
| Brier (after Platt) | 0.201 | — |

Under ordinary random folds (`RepeatedStratifiedKFold(5×5)`) the same pipeline
scores AUC 0.872 ± 0.042. **The gap between those two numbers, not either number
alone, is the honest summary.**

Under simulated 1:10 class imbalance, AUPRC falls to 0.261 ± 0.090 (random
ranking: 0.091).

## 3. The result that matters most

**This model is not measurably better than a two-line rule.** The unfitted rule
`Charge >= +2 AND Hydrophobic Moment >= 0.30` reaches AUC 0.763 on the same
data. Paired bootstrap on the difference: **−0.004, 95% CI [−0.055, +0.046]** —
the two are indistinguishable. The model wins only under random folds
(ΔAUC +0.107 [+0.059, +0.159]), which is the inflation that random splitting
produces in this task.

If you need a decision rule today and cannot validate on held-out data, use the
rule. It needs two numbers instead of nine and performs the same.

## 4. Intended use

**In scope**

- Ranking a candidate list of peptides for which the same 9 descriptors were
  computed **by the same tool and on the same scales** as the training data, to
  prioritise experimental screening.
- A baseline for better-resourced work: this is what descriptor-only data at
  n=280 buys you, and the number to beat.
- Teaching or methodological illustration of random-vs-grouped CV optimism.

**Out of scope**

- **Any clinical, therapeutic or safety decision.** The model says nothing about
  toxicity, haemolysis, stability, selectivity or dose.
- **Deciding that a peptide is *not* antimicrobial.** At the stored threshold
  specificity is exactly 0.50 — a negative call is no better than a coin toss.
- **Quoting `prob_amp` as a probability.** ECE 0.14 after calibration: treat it
  as a ranking score.
- **Peptides whose descriptors came from a different tool or scale.** The model
  will return a confident number computed on meaningless input, and nothing in
  the output will reveal it.
- **Novel structural classes** (cyclic, D-amino-acid, heavily modified,
  non-membrane mechanisms). Nothing in the training set is known to cover them.

## 5. Domain of validity

The honest answer is: **unknown, and narrower than the metrics suggest.**

- **The labelling criterion is not documented.** The source workbook has two
  sheets named `Positive_Training_set` and `Negative_Training_set` — no MIC
  threshold, no target organism, no stated source for the negatives. The model
  therefore predicts the probability of *whatever criterion produced those
  sheets*, and that criterion is not recorded anywhere. This is a question
  outstanding with the project owner, not an oversight in the code.
- **No homology control.** The grouped protocol clusters peptides in
  standardised feature space, because the data has no sequences and so CD-HIT /
  MMseqs2 filtering at 40% identity is impossible. That is a *surrogate*: two
  unrelated peptides can share a descriptor profile and two homologues can
  differ in one. With real homology filtering, the generalisation estimate is
  likely **below** 0.755 AUC.
- **One source, 280 rows, perfectly balanced.** No external validation set
  exists. A 50/50 class ratio does not occur in screening.
- **Observed descriptor ranges** are in `docs/data_contract.md` §2. Input
  outside them is rejected by `ampid.predict` unless `--no-strict` is passed.
- **Ceiling artefact:** `Isoelectric Point` is clipped at 14.0 in 124/280
  training rows. If the test file comes from a tool that does not clip, that
  column is on a different distribution.

## 6. Known failure mode

All ten of the most confidently wrong out-of-fold predictions are **false
positives**, and every one is an unusually cationic negative: +1.25 sd in
`Charge` and +1.24 sd in `Isoelectric Point` relative to the other negatives.

The model's failure is therefore specific and predictable: **it calls any
strongly cationic peptide antimicrobial.** High net charge is necessary for
membrane disruption but not sufficient, and nothing in these 9 descriptors
distinguishes a cationic AMP from a cationic non-AMP. Expect false positives
concentrated among charged, basic peptides — which, in a screening library, is
exactly where the candidates are.

## 7. What the model uses

Permutation importance on held-out folds: `Hydrophobicity` (ΔMCC 0.125),
`Helical Weel` (0.109), `Charge` (0.102), `ppII Propensity` (0.062),
`Linear Moment` (0.048). SHAP agrees on that top group.

`Isoelectric Point` is the strongest feature *in isolation* (AUC 0.788) and
almost worthless *in the model* (ΔMCC 0.009) — it is 0.72-correlated with
`Charge`, which carries the same signal without the 14.0 ceiling.

The three structural/experimental descriptors (`Depth`, `Tilt angle`,
`Aggregation`) were measured and **dropped**: adding them to block A changed MCC
by −0.085, +0.017 and −0.043 for the three probe models. The expensive features
a new candidate usually will not have are also the ones this model does not
need.

## 8. Ethical and safety notes

- A false negative here discards a possible antimicrobial lead; a false positive
  wastes synthesis and assay effort. At the stored threshold the model is tuned
  hard towards the second (sensitivity 0.96, specificity 0.50). If your cost
  structure is the other way round, raise the threshold to 0.5 — both operating
  points are tabulated in `reports/results.md` §4.
- Antimicrobial peptide design touches antimicrobial resistance. This model
  ranks existing candidates by a descriptor profile; it does not design novel
  sequences and does not predict resistance development or host toxicity.
- The training data's provenance and licence are not documented, so the raw
  workbook is kept out of version control (`.gitignore`).

## 9. Reproducing and updating

```bash
make train    # rebuilds models/model.joblib and every number in reports/
make test     # 48 tests
```

Seeded end to end (`seed: 42`, `random_state` everywhere) with dependencies
pinned to exact versions; two runs give identical numbers. Every figure quoted
in this card comes from `reports/report.json`.

Retrain if: the descriptor-producing tool changes, the labelling criterion is
documented or revised, sequences become available (which would unlock
composition features, protein-language-model embeddings and real
homology-filtered validation), or more negatives arrive — the 1:100 imbalance
question cannot be answered with only 140 of them.
