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


def lm(vocab: int = 16, length: int = 8) -> dict:
    """Token ids → Embedding → per-position logits, the shape of every language model here."""
    return {
        "schema": 1,
        "nodes": [
            {"id": "tokens", "type": "Input", "params": {"shape": ["B", length], "dtype": "i64", "field": "x"}},
            {"id": "emb", "type": "Embedding", "params": {"num": vocab, "dim": 8}},
            {"id": "head", "type": "Linear", "params": {"in": 8, "out": vocab}},
            {"id": "loss", "type": "CrossEntropy"},
        ],
        "edges": [["tokens.out", "emb.in"], ["emb.out", "head.in"], ["head.out", "loss.logits"]],
    }


def test_real_numbers_into_token_ids_are_an_error_with_a_fix():
    # classification data (Gaussian x, one label per sample) fed to a token model: both sides are wrong
    r = preview({"source": "synthetic", "dim": 8}, lm())
    assert not r["ok"]
    bad = {c["field"]: c for c in r["checks"] if not c["ok"]}
    assert "real numbers" in bad["x"]["message"] and bad["x"]["data_fix"]["patch"] == {"kind": "reverse", "length": 8, "vocab": 16}
    assert bad["y"]["node"] == "loss" and "target" in bad["y"]["message"]


def test_ids_past_the_embedding_and_the_classes_are_errors():
    r = preview({"source": "synthetic", "kind": "reverse", "length": 8, "vocab": 40}, lm(vocab=16))
    msgs = [c["message"] for c in r["checks"] if not c["ok"]]
    assert any("0…39" in m and "emb has 16 rows" in m for m in msgs)
    assert any("classes 0…39" in m and "loss scores 16" in m for m in msgs)


def test_matching_token_data_passes_and_preflight_agrees():
    from weightsmith_runtime.preview import preflight

    data = {"source": "synthetic", "kind": "reverse", "length": 8, "vocab": 16}
    assert preview(data, lm())["ok"]
    assert preflight(data, lm()) == []
    assert preflight({"source": "synthetic", "dim": 8}, lm())  # the daemon refuses it before queueing


def test_crash_explanations():
    from weightsmith_runtime.jobs import explain_crash

    gather = "IndexKernelUtils.cu:16: vectorized_gather_kernel: Assertion `ind >=0 && ind < ind_dim_size && \"oob\"` failed."
    assert "Embedding" in explain_crash([gather])
    assert "target class" in explain_crash(["Loss.cu:242: Assertion `t >= 0 && t < n_classes` failed."])
    assert explain_crash(["Segmentation fault"]) is None
