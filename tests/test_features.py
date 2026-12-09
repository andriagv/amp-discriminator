"""Derived features, blocks, and the stubs for the blocks we cannot build."""
import numpy as np
import pandas as pd
import pytest

from ampid.features import BLOCK_A, BLOCK_C, DerivedFeatures, block_columns, derived_names
from ampid.features.sequence_blocks import SequencesUnavailable, aac, ctd, dpc, esm2_embeddings
from ampid.schema import FEATURES


def test_blocks_partition_the_schema():
    assert set(BLOCK_A) | set(BLOCK_C) == set(FEATURES)
    assert not set(BLOCK_A) & set(BLOCK_C)


def test_block_columns_rejects_unknown():
    with pytest.raises(KeyError):
        block_columns("Z")


def test_derived_adds_exactly_the_promised_columns(synthetic):
    X = synthetic[FEATURES]
    t = DerivedFeatures().fit(X)
    out = t.transform(X)
    assert list(out.columns) == list(t.get_feature_names_out())
    assert list(out.columns)[: len(FEATURES)] == FEATURES
    assert set(derived_names(FEATURES)) <= set(out.columns)


def test_pi_ceiling_flag():
    X = pd.DataFrame({c: [0.0, 0.0] for c in FEATURES})
    X.loc[0, "Isoelectric Point"] = 14.0
    X.loc[1, "Isoelectric Point"] = 13.5
    out = DerivedFeatures().fit(X).transform(X)
    assert out["pI_at_ceiling"].tolist() == [1.0, 0.0]


def test_aggregation_log_and_zero_flag():
    X = pd.DataFrame({c: [0.0, 0.0] for c in FEATURES})
    X.loc[0, "Aggregation"] = 0.0
    X.loc[1, "Aggregation"] = np.e - 1
    out = DerivedFeatures().fit(X).transform(X)
    assert out["Aggregation_is_zero"].tolist() == [1.0, 0.0]
    assert out["log1p_Aggregation"].iloc[0] == 0.0
    assert out["log1p_Aggregation"].iloc[1] == pytest.approx(1.0)


def test_nan_stays_nan_so_the_imputer_sees_it():
    X = pd.DataFrame({c: [1.0] for c in FEATURES})
    X.loc[0, "Isoelectric Point"] = np.nan
    X.loc[0, "Aggregation"] = np.nan
    out = DerivedFeatures().fit(X).transform(X)
    assert np.isnan(out["pI_at_ceiling"].iloc[0])
    assert np.isnan(out["Aggregation_is_zero"].iloc[0])


def test_disabled_is_a_passthrough(synthetic):
    X = synthetic[FEATURES]
    out = DerivedFeatures(enabled=False).fit(X).transform(X)
    pd.testing.assert_frame_equal(out, X)


def test_transform_is_column_order_independent(synthetic):
    X = synthetic[FEATURES]
    t = DerivedFeatures().fit(X)
    a = t.transform(X)
    b = t.transform(X[list(reversed(FEATURES))])
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("fn", [aac, dpc, ctd, esm2_embeddings])
def test_sequence_blocks_fail_loudly(fn):
    with pytest.raises(SequencesUnavailable, match="sequence"):
        fn("ACDEF")
