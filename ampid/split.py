"""Cross-validation splitters.

The brief requires homology-filtered folds (CD-HIT / MMseqs2 at 40% identity,
then GroupKFold on clusters) because random folds inflate AUC in this task.
That requires sequences, which this dataset does not have.

Surrogate used instead: agglomerative clustering in standardised *feature*
space, fitted per class, and the cluster id passed to GroupKFold. This keeps
near-identical descriptor rows out of train and test at the same time, which is
the leakage that homology filtering is actually guarding against here. It is
**not** homology filtering and must not be reported as such: two unrelated
peptides can share a descriptor profile, and two homologues can differ in one.
Both the random (RepeatedStratifiedKFold) and the grouped numbers are reported
so the gap is visible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


def random_cv(n_splits: int = 5, n_repeats: int = 5, seed: int = 42):
    return RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=seed
    )


def feature_space_groups(
    X: pd.DataFrame, y: np.ndarray, n_groups: int = 20, seed: int = 42
) -> np.ndarray:
    """Cluster ids used as GroupKFold groups (homology-cluster surrogate).

    Clustering is done inside each class so a group never straddles the label;
    a mixed group would make the grouped folds unstratifiable.
    """
    del seed  # AgglomerativeClustering is deterministic
    groups = np.empty(len(X), dtype=object)
    Z = StandardScaler().fit_transform(
        X.apply(lambda s: s.fillna(s.median()), axis=0).to_numpy()
    )
    per_class = max(2, n_groups // 2)
    for lab in np.unique(y):
        idx = np.flatnonzero(np.asarray(y) == lab)
        k = min(per_class, len(idx))
        cl = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z[idx])
        groups[idx] = [f"c{lab}_{c}" for c in cl]
    return groups


def grouped_cv(n_splits: int = 5, seed: int = 42):
    """StratifiedGroupKFold, not plain GroupKFold.

    Plain GroupKFold ignores the label, and because the clusters here are
    class-pure it produced folds whose class balance swung wildly, so the
    per-fold metrics were dominated by fold composition rather than by the
    model. StratifiedGroupKFold keeps each fold near 50/50 while still never
    splitting a cluster across train and test.
    """
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def cluster_report(groups: np.ndarray, y: np.ndarray) -> dict:
    s = pd.Series(groups)
    sizes = s.value_counts()
    return {
        "n_groups": int(sizes.size),
        "size_min": int(sizes.min()),
        "size_max": int(sizes.max()),
        "size_median": float(sizes.median()),
        "pos_groups": int(sum(1 for g in sizes.index if g.startswith("c1"))),
        "neg_groups": int(sum(1 for g in sizes.index if g.startswith("c0"))),
    }
