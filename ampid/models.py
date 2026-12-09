"""Pipeline registry.

Every candidate goes through the same pipeline so the comparison is fair:

    DerivedFeatures -> SimpleImputer(median) -> StandardScaler -> classifier

The imputer and scaler are *inside* the pipeline, so they are refitted on each
CV training fold and shipped with the model. Nothing is fitted on data the
model will later be scored on.
"""
from __future__ import annotations

from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import DerivedFeatures


def _pre(derived: bool = True):
    return [
        ("derived", DerivedFeatures(enabled=derived)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]


def make_pipeline(clf, derived: bool = True) -> Pipeline:
    return Pipeline([*_pre(derived), ("clf", clf)])


def model_registry(seed: int = 42, derived: bool = True) -> dict[str, Pipeline]:
    """name -> pipeline. Hyperparameters are deliberately plain defaults;
    tuning happens in nested CV (see ampid/evaluate.py:nested_search)."""
    lr_l2 = LogisticRegression(
        penalty="l2", C=1.0, max_iter=5000, random_state=seed
    )
    lr_l1 = LogisticRegression(
        penalty="l1", C=1.0, solver="liblinear", max_iter=5000, random_state=seed
    )
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=seed)
    rf = RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=seed
    )
    et = ExtraTreesClassifier(
        n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=seed
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=seed,
    )
    reg: dict[str, Pipeline] = {
        "logreg_l2": make_pipeline(lr_l2, derived),
        "logreg_l1": make_pipeline(lr_l1, derived),
        "svm_rbf": make_pipeline(svm, derived),
        "random_forest": make_pipeline(rf, derived),
        "extra_trees": make_pipeline(et, derived),
        "hist_gbdt": make_pipeline(hgb, derived),
    }
    vote = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(penalty="l2", C=1.0, max_iter=5000, random_state=seed)),
            ("svm", SVC(kernel="rbf", probability=True, random_state=seed)),
            ("rf", RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                          n_jobs=-1, random_state=seed)),
            ("hgb", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                   max_leaf_nodes=15,
                                                   l2_regularization=1.0,
                                                   random_state=seed)),
        ],
        voting="soft",
    )
    reg["soft_voting"] = make_pipeline(vote, derived)
    return reg


# Search spaces for nested CV. Small on purpose: 280 rows cannot support a
# large grid without the inner loop overfitting the outer folds.
SEARCH_SPACES: dict[str, dict] = {
    "logreg_l2": {"clf__C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    "logreg_l1": {"clf__C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    "svm_rbf": {"clf__C": [0.3, 1.0, 3.0, 10.0],
                "clf__gamma": ["scale", 0.01, 0.1]},
    "random_forest": {"clf__min_samples_leaf": [1, 2, 4],
                      "clf__max_features": ["sqrt", 0.5]},
    "extra_trees": {"clf__min_samples_leaf": [1, 2, 4],
                    "clf__max_features": ["sqrt", 0.5]},
    "hist_gbdt": {"clf__learning_rate": [0.03, 0.1],
                  "clf__max_leaf_nodes": [7, 15, 31]},
}
