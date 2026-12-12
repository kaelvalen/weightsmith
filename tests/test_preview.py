"""Data preview: fields, shapes and the checks against the graph's Inputs and loss targets."""

import json
from pathlib import Path

from weightsmith_runtime.preview import preview

EX = Path(__file__).parent.parent / "examples"


def mlp(dim: int) -> dict:
    return {
        "schema": 1,
        "nodes": [
            {"id": "x", "type": "Input", "params": {"shape": ["B", dim], "dtype": "f32", "field": "x"}},
            {"id": "fc", "type": "Linear", "params": {"in": dim, "out": 4}},
            {"id": "loss", "type": "CrossEntropy"},
        ],
        "edges": [["x.out", "fc.in"], ["fc.out", "loss.logits"]],
    }


def test_fields_and_target():
    r = preview({"source": "synthetic", "dim": 16, "classes": 4}, mlp(16))
    assert r["ok"], r
    assert {f["name"]: (f["shape"], f["dtype"]) for f in r["fields"]} == {"x": ([16], "f32"), "y": ([], "i64")}
    assert r["rows"] == 512 and r["capped"]
    assert [c["message"] for c in r["checks"]] == ["x → x", "y → loss target"]


def test_mismatch_names_the_input():
    r = preview({"source": "synthetic", "dim": 16}, mlp(32))
    assert not r["ok"]
    bad = [c for c in r["checks"] if not c["ok"]]
    assert bad[0]["node"] == "x" and bad[0]["have"] == [16]


def test_reshape_is_fine():
    g = json.loads((EX / "mnist_mlp.json").read_text())
    r = preview({"source": "synthetic", "dim": 784}, g)
    assert r["ok"], r


def test_data_errors_are_reported():
    r = preview({"source": "text", "uri": "/nonexistent.txt"}, None)
    assert not r["ok"] and "nonexistent" in r["error"]


def test_samples_stats_and_split():
    r = preview({"source": "synthetic", "dim": 4, "classes": 3, "n": 1000}, None)
    assert len(r["samples"]) == 5 and set(r["samples"][0]) == {"x", "y"}
    st = {f["name"]: f["stats"] for f in r["fields"]}
    assert st["x"]["nan"] == 0 and st["x"]["inf"] == 0 and st["x"]["min"] < st["x"]["max"]
    assert st["y"]["unique"] <= 3 and 0 <= st["y"]["min"] <= st["y"]["max"] <= 2
    assert r["split"] == {"train": 900, "val": 100, "exact": True}


def test_stats_count_non_finite():
    import torch

    from weightsmith_runtime.preview import _stats

    s = _stats(torch.tensor([1.0, float("nan"), float("inf"), -2.0]))
    assert s == {"min": -2.0, "max": 1.0, "nan": 1, "inf": 1}
