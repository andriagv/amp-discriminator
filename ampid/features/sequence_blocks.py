"""Blocks B and D - not implementable on this dataset.

The brief asks for composition features (AAC/DPC/CTD) and ESM-2 embeddings.
Both need the amino-acid sequence of each peptide. The supplied workbook
(`amp_discriminate_v2.xlsx`) contains 12 numeric descriptors and no sequence
column, so these blocks cannot be computed, and neither can homology-filtered
splitting (CD-HIT / MMseqs2 at 40% identity).

If sequences arrive later, the work needed is:

  Block B  - aac(seq) -> 20 frequencies; dpc(seq) -> 400 dipeptide frequencies;
             ctd(seq) -> composition/transition/distribution over the standard
             7 physico-chemical groupings (Dubchak et al., 1995).
  Block D  - esm2_t33_650M_UR50D, mean-pool the token representations of a
             middle layer (layer 24 is a common choice for 33-layer ESM-2),
             backbone frozen, then a linear/SVM head.
  Splits   - cluster at 40% identity (mmseqs easy-cluster --min-seq-id 0.4)
             and pass the cluster id as `groups` to GroupKFold.

Deliberately left as a documented stub rather than a half-working guess.
"""
from __future__ import annotations


class SequencesUnavailable(NotImplementedError):
    """Raised if block B or D is requested without sequence data."""


def aac(*_a, **_k):
    raise SequencesUnavailable(
        "Block B (AAC) needs amino-acid sequences; this dataset has none. "
        "See ampid/features/sequence_blocks.py."
    )


def dpc(*_a, **_k):
    raise SequencesUnavailable(
        "Block B (DPC) needs amino-acid sequences; this dataset has none."
    )


def ctd(*_a, **_k):
    raise SequencesUnavailable(
        "Block B (CTD) needs amino-acid sequences; this dataset has none."
    )


def esm2_embeddings(*_a, **_k):
    raise SequencesUnavailable(
        "Block D (ESM-2 embeddings) needs amino-acid sequences; this dataset has none."
    )
