"""Data schema for the AMP discriminator.

Single source of truth for column names, dtypes and plausible ranges.
Mirrored in docs/data_contract.md; the two must be kept in sync.

Ranges are *plausibility* bounds used to warn/fail loudly on a malformed input
file, not biological limits. They were derived from the training set supplied by
the project owner (2026-12) widened by a generous margin, except where the
quantity has a hard definitional bound (e.g. pI in [0, 14]).
"""
from __future__ import annotations

# name -> (min, max) inclusive; None means unbounded on that side
FEATURE_RANGES: dict[str, tuple[float | None, float | None]] = {
    "Hydrophobic Moment": (0.0, 10.0),
    "Hydrophobicity": (-5.0, 5.0),
    "Charge": (-30.0, 60.0),
    "Isoelectric Point": (0.0, 14.0),   # pI is a pH, hard-bounded
    "Depth": (0.0, 100.0),
    "Tilt angle": (0.0, 180.0),         # an angle
    "Disordering": (-5.0, 5.0),
    "Linear Moment": (-5.0, 5.0),
    "Aggregation": (0.0, 1.0e5),
    "Helical Weel": (0.0, 360.0),       # an angle (degrees)
    "ppII Propensity": (-5.0, 20.0),
    "Amphiphilicity index": (0.0, 10.0),
}

FEATURES: list[str] = list(FEATURE_RANGES)

LABEL_COL = "label"
# label encoding: 1 = AMP (antimicrobial), 0 = non-AMP
POSITIVE = 1
NEGATIVE = 0

ID_CANDIDATES = ("id", "ID", "Id", "peptide_id", "name", "Name")
LABEL_CANDIDATES = ("label", "Label", "y", "class", "Class", "target")

# Columns that may be absent in an inference file without it being an error.
# Nothing in FEATURES is optional in the sense of "may be dropped" - a missing
# feature column is imputed inside the pipeline - but its absence is reported.
