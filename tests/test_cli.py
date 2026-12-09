"""End-to-end: train a tiny model, predict through the CLI, score the output.

Runs on synthetic data so it passes in a clean checkout with an empty data/raw/.
"""
import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

from ampid.models import model_registry
from ampid.predict import load_bundle, predict_frame
from ampid.schema import FEATURES

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory, synthetic):
    """A real bundle in the shape ampid.train writes, trained on synthetic rows."""
    d = tmp_path_factory.mktemp("model")
    pipe = model_registry(seed=0)["logreg_l2"].fit(
        synthetic[FEATURES], synthetic["label"]
    )
    bundle = {
        "pipeline": pipe,
        "threshold": 0.42,
        "columns": FEATURES,
        "derived_enabled": True,
        "model_name": "logreg_l2",
        "calibration": None,
        "feature_set": "test",
        "ampid_version": "test",
        "sklearn_version": "test",
        "trained_utc": "test",
        "seed": 0,
        "label_encoding": {"1": "AMP", "0": "non-AMP"},
        "positive_definition": "synthetic",
    }
    p = d / "model.joblib"
    joblib.dump(bundle, p)
    return p


def _run(args, cwd=REPO):
    return subprocess.run(
        [sys.executable, *args], cwd=cwd, capture_output=True, text=True
    )


def test_predict_cli_roundtrip(tmp_path, tiny_model, synthetic):
    inp = tmp_path / "test.xlsx"
    synthetic.drop(columns=["label"]).to_excel(inp, index=False)
    out = tmp_path / "preds.csv"
    r = _run(["-m", "ampid.predict", "--model", str(tiny_model),
              "--input", str(inp), "--out", str(out)])
    assert r.returncode == 0, r.stderr
    preds = pd.read_csv(out)
    assert list(preds.columns) == ["id", "prob_amp", "prediction"]
    assert len(preds) == len(synthetic)
    assert preds["prob_amp"].between(0, 1).all()
    assert set(preds["prediction"].unique()) <= {0, 1}
    # the shipped threshold is what decides, not 0.5
    expected = (preds["prob_amp"] >= 0.42).astype(int)
    pd.testing.assert_series_equal(preds["prediction"], expected, check_names=False)


def test_predict_cli_survives_a_hostile_but_legal_file(tmp_path, tiny_model, synthetic):
    """Shuffled columns, a missing feature, extra columns, NaNs, text labels."""
    d = synthetic.drop(columns=["label", "id"]).copy()
    d = d[list(reversed(d.columns))].drop(columns=["Tilt angle"])
    d["Charge"] = d["Charge"].astype(object)
    d.loc[0, "Charge"] = None
    d.loc[1, "Charge"] = "n/a"
    d["sequence"] = "ACDEFGHIK"
    d["label"] = synthetic["label"].map({1: "AMP", 0: "non-AMP"})
    inp = tmp_path / "messy.csv"
    d.to_csv(inp, index=False)
    out = tmp_path / "preds.csv"
    rep = tmp_path / "rep.json"
    r = _run(["-m", "ampid.predict", "--model", str(tiny_model),
              "--input", str(inp), "--out", str(out), "--report", str(rep)])
    assert r.returncode == 0, r.stderr
    assert "Tilt angle" in r.stderr          # absence is reported, not fatal
    assert len(pd.read_csv(out)) == len(d)
    assert json.loads(rep.read_text())["missing"] == ["Tilt angle"]


def test_predict_cli_rejects_a_file_it_cannot_use(tmp_path, tiny_model):
    inp = tmp_path / "nope.csv"
    pd.DataFrame({"foo": [1, 2], "bar": [3, 4]}).to_csv(inp, index=False)
    r = _run(["-m", "ampid.predict", "--model", str(tiny_model),
              "--input", str(inp), "--out", str(tmp_path / "p.csv")])
    assert r.returncode == 2
    assert "data_contract" in r.stderr


def test_predict_cli_reports_a_missing_model(tmp_path):
    r = _run(["-m", "ampid.predict", "--model", str(tmp_path / "absent.joblib"),
              "--input", str(tmp_path / "x.csv"), "--out", str(tmp_path / "p.csv")])
    assert r.returncode == 2
    assert "model not found" in r.stderr


def test_score_script_matches_on_id(tmp_path, tiny_model, synthetic):
    inp = tmp_path / "test.csv"
    synthetic.drop(columns=["label"]).to_csv(inp, index=False)
    out = tmp_path / "preds.csv"
    assert _run(["-m", "ampid.predict", "--model", str(tiny_model),
                 "--input", str(inp), "--out", str(out)]).returncode == 0
    labels = tmp_path / "labels.csv"
    synthetic[["id", "label"]].to_csv(labels, index=False)
    js = tmp_path / "m.json"
    r = _run([str(REPO / "scripts" / "score.py"), "--preds", str(out),
              "--labels", str(labels), "--json", str(js)])
    assert r.returncode == 0, r.stderr
    assert "matched on id" in r.stdout
    assert "MCC" in r.stdout and "AUPRC" in r.stdout
    m = json.loads(js.read_text())["metrics"]
    assert -1 <= m["mcc"] <= 1 and 0 <= m["auprc"] <= 1


def test_score_script_rejects_a_labels_file_with_no_label_column(tmp_path, synthetic):
    preds = tmp_path / "preds.csv"
    pd.DataFrame({"id": ["a"], "prob_amp": [0.9], "prediction": [1]}).to_csv(preds, index=False)
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"id": ["a"], "whatever": [1]}).to_csv(labels, index=False)
    r = _run([str(REPO / "scripts" / "score.py"), "--preds", str(preds),
              "--labels", str(labels)])
    assert r.returncode == 2
    assert "no label column" in r.stderr


def test_predict_frame_is_order_independent(tiny_model, synthetic):
    bundle = load_bundle(tiny_model)
    a, _ = predict_frame(bundle, synthetic[FEATURES].copy())
    b, _ = predict_frame(bundle, synthetic[list(reversed(FEATURES))].copy())
    assert (a == b).all()


def test_threshold_override(tmp_path, tiny_model, synthetic):
    inp = tmp_path / "t.csv"
    synthetic.drop(columns=["label"]).to_csv(inp, index=False)
    outs = {}
    for thr, name in ((None, "default"), (0.5, "half")):
        o = tmp_path / f"{name}.csv"
        args = ["-m", "ampid.predict", "--model", str(tiny_model),
                "--input", str(inp), "--out", str(o)]
        if thr is not None:
            args += ["--threshold", str(thr)]
        r = _run(args)
        assert r.returncode == 0, r.stderr
        outs[name] = pd.read_csv(o)
    # probabilities are unchanged; only the call changes
    pd.testing.assert_series_equal(outs["default"]["prob_amp"], outs["half"]["prob_amp"])
    expected = (outs["half"]["prob_amp"] >= 0.5).astype(int)
    pd.testing.assert_series_equal(outs["half"]["prediction"], expected, check_names=False)
    assert outs["half"]["prediction"].sum() <= outs["default"]["prediction"].sum()
