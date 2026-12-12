import importlib
import json

import pytest
from weightsmith_runtime import cli
from weightsmith_runtime.onnx_export import _resolve_shape, export_graph_onnx

MLP_GRAPH = {
    "schema": 1,
    "name": "tiny_mlp",
    "nodes": [
        {"id": "x", "type": "Input", "params": {"shape": ["B", 8], "dtype": "f32", "field": "x"}},
        {"id": "fc1", "type": "Linear", "params": {"in": 8, "out": 16}},
        {"id": "act", "type": "GELU"},
        {"id": "fc2", "type": "Linear", "params": {"in": 16, "out": 4}},
        {"id": "loss", "type": "CrossEntropy"},
    ],
    "edges": [
        ["x.out", "fc1.in"],
        ["fc1.out", "act.in"],
        ["act.out", "fc2.in"],
        ["fc2.out", "loss.logits"],
    ],
}

TOKEN_GRAPH = {
    "schema": 1,
    "name": "tiny_lm",
    "nodes": [
        {"id": "tok", "type": "Input", "params": {"shape": ["B", 6], "dtype": "i64", "field": "x"}},
        {"id": "emb", "type": "Embedding", "params": {"num": 16, "dim": 16}},
        {"id": "norm", "type": "RMSNorm", "params": {"dim": 16}},
        {"id": "head", "type": "Linear", "params": {"in": 16, "out": 16}},
        {"id": "loss", "type": "CrossEntropy"},
    ],
    "edges": [
        ["tok.out", "emb.in"],
        ["emb.out", "norm.in"],
        ["norm.out", "head.in"],
        ["head.out", "loss.logits"],
    ],
}


def test_resolve_shape_marks_symbolic_axes():
    concrete, dyn = _resolve_shape(["B", "T", 64], batch_size=2, seq_len=8)
    assert concrete == [2, 8, 64]
    assert dyn == {0: "B", 1: "T"}


def test_missing_onnx_gives_helpful_error(tmp_path, monkeypatch):
    real_import = importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name == "onnx":
            raise ImportError("no onnx")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(ValueError, match="uv sync --extra onnx"):
        export_graph_onnx(MLP_GRAPH, tmp_path / "mlp.onnx")


def test_export_mlp_graph_to_onnx(tmp_path):
    pytest.importorskip("onnx")
    out = tmp_path / "mlp.onnx"
    info = export_graph_onnx(MLP_GRAPH, out, opset=18)
    assert out.exists() and info["size_bytes"] > 0
    assert info["inputs"] == {"x": [2, 8]}
    assert info["outputs"] == {"logits": [2, 4]}
    if info["verified"]:
        assert info["max_abs_diff"] < 1e-4


def test_export_token_graph_to_onnx(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    out = tmp_path / "lm.onnx"
    info = export_graph_onnx(TOKEN_GRAPH, out, opset=18)
    assert out.exists() and info["size_bytes"] > 0
    assert info["inputs"] == {"x": [2, 6]}
    assert info["outputs"] == {"logits": [2, 6, 16]}
    if info["verified"]:
        assert info["max_abs_diff"] < 1e-4


def test_cli_export_onnx_from_graph_file(tmp_path, capsys):
    pytest.importorskip("onnx")
    graph_file = tmp_path / "mlp.json"
    graph_file.write_text(json.dumps(MLP_GRAPH), encoding="utf-8")
    out = tmp_path / "cli_mlp.onnx"

    rc = cli.main(["export-onnx", str(graph_file), "-o", str(out)])
    assert rc == 0
    assert out.exists() and out.stat().st_size > 0
    stdout = capsys.readouterr().out
    assert "cli_mlp.onnx" in stdout
