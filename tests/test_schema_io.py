"""The data contract: what must be accepted and what must be rejected."""
import numpy as np
import pandas as pd
import pytest

from ampid.io import (
    SchemaError,
    coerce_numeric,
    harmonise_columns,
    load_inference_table,
    normalise_labels,
    range_violations,
)
from ampid.schema import FEATURES


def test_schema_and_doc_agree():
    """Every contract column must be documented in docs/data_contract.md."""
    from pathlib import Path
    doc = Path("docs/data_contract.md").read_text()
    for c in FEATURES:
        assert c in doc, f"{c} is in the schema but not in docs/data_contract.md"


def test_column_order_does_not_matter(tmp_path, synthetic):
    f = tmp_path / "shuffled.csv"
    cols = list(reversed([c for c in synthetic.columns if c != "label"]))
    synthetic[cols].to_csv(f, index=False)
    df, ids, labels, rep = load_inference_table(f)
    assert list(df.columns) == FEATURES
    assert rep["missing"] == []
    assert labels is None
    assert len(ids) == len(synthetic)


def test_extra_columns_are_ignored(tmp_path, synthetic):
    f = tmp_path / "extra.csv"
    d = synthetic.drop(columns=["label"]).copy()
    d["sequence"] = "ACDEFGHIKL"
    d["notes"] = "whatever"
    d.to_csv(f, index=False)
    df, _, _, rep = load_inference_table(f)
    assert list(df.columns) == FEATURES
    assert "sequence" in rep["ignored"]


def test_missing_optional_column_is_imputed_not_fatal(tmp_path, synthetic):
    f = tmp_path / "missing.csv"
    synthetic.drop(columns=["label", "Tilt angle"]).to_csv(f, index=False)
    df, _, _, rep = load_inference_table(f)
    assert rep["missing"] == ["Tilt angle"]
    assert df["Tilt angle"].isna().all()


def test_nan_and_text_cells_survive_loading(tmp_path, synthetic):
    f = tmp_path / "dirty.csv"
    d = synthetic.drop(columns=["label"]).copy()
    d["Charge"] = d["Charge"].astype(object)
    d.loc[0, "Charge"] = np.nan
    d.loc[1, "Charge"] = "not a number"
    d.to_csv(f, index=False)
    df, _, _, rep = load_inference_table(f)
    assert df["Charge"].isna().sum() == 2
    assert rep["non_numeric_cells"].get("Charge") == 1


def test_alternative_spellings_are_matched():
    raw = pd.DataFrame({
        "helical_wheel": [100], "pI": [12.0], "Net Charge": [4],
        "hydrophobic moment": [0.8],
    })
    out, rep = harmonise_columns(raw)
    assert "Helical Weel" in rep["found"]
    assert "Isoelectric Point" in rep["found"]
    assert "Charge" in rep["found"]
    assert "Hydrophobic Moment" in rep["found"]


def test_unusable_file_is_rejected_with_the_contract(tmp_path):
    f = tmp_path / "wrong.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(f, index=False)
    with pytest.raises(SchemaError, match="none of the contract's feature columns"):
        load_inference_table(f)


def test_out_of_range_is_rejected_in_strict_mode(tmp_path, synthetic):
    f = tmp_path / "bad.csv"
    d = synthetic.drop(columns=["label"]).copy()
    d.loc[0, "Isoelectric Point"] = 99.0   # pI is a pH: impossible
    d.to_csv(f, index=False)
    with pytest.raises(SchemaError, match="outside the contract's plausible ranges"):
        load_inference_table(f, strict=True)
    df, _, _, rep = load_inference_table(f, strict=False)
    assert rep["range_violations"]["Isoelectric Point"] == 1


@pytest.mark.parametrize("raw,want", [
    ([1, 0], [1, 0]),
    (["AMP", "non-AMP"], [1, 0]),
    (["pos", "neg"], [1, 0]),
    (["Positive", "Negative"], [1, 0]),
    ([True, False], [1, 0]),
])
def test_label_encodings(raw, want):
    assert normalise_labels(pd.Series(raw)).tolist() == want


def test_unknown_label_is_an_error():
    with pytest.raises(SchemaError):
        normalise_labels(pd.Series(["maybe"]))


def test_range_violations_counts_both_sides(synthetic):
    d = synthetic.copy()
    d.loc[0, "Tilt angle"] = -5
    d.loc[1, "Tilt angle"] = 500
    assert range_violations(d, ["Tilt angle"])["Tilt angle"] == 2


def test_coerce_numeric_reports_what_it_broke(synthetic):
    d = synthetic.copy()
    d["Charge"] = d["Charge"].astype(object)
    d.loc[0, "Charge"] = "x"
    _, rep = coerce_numeric(d, ["Charge"])
    assert rep["Charge"] == 1
