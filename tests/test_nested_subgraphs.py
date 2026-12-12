"""Subgraphs inside subgraphs: analysis, param counts, generated code that runs, and cycles refused."""

import torch

from weightsmith_codegen.emit import compile_graph
from weightsmith_core import validate


def nested(inner_repeat: int = 2, outer_repeat: int = 3) -> dict:
    """A residual MLP cell, repeated inside a layer, the layer repeated in the model."""
    cell = {
        "params": {"D": 8},
        "nodes": [
            {"id": "x", "type": "Input", "params": {"shape": ["B", "$D"]}},
            {"id": "fc", "type": "Linear", "params": {"in": "$D", "out": "$D"}},
            {"id": "act", "type": "GELU"},
            {"id": "res", "type": "Add"},
            {"id": "out", "type": "Output"},
        ],
        "edges": [["x.out", "fc.in"], ["fc.out", "act.in"], ["act.out", "res.a"], ["x.out", "res.b"], ["res.out", "out.in"]],
    }
    layer = {
        "params": {"D": 8},
        "nodes": [
            {"id": "x", "type": "Input", "params": {"shape": ["B", "$D"]}},
            {"id": "norm", "type": "LayerNorm", "params": {"dim": "$D"}},
            {"id": "cells", "type": "Subgraph", "params": {"graph": "cell", "repeat": inner_repeat, "args": {"D": "$D"}}},
            {"id": "out", "type": "Output"},
        ],
        "edges": [["x.out", "norm.in"], ["norm.out", "cells.x"], ["cells.out", "out.in"]],
    }
    return {
        "schema": 1,
        "nodes": [
            {"id": "x", "type": "Input", "params": {"shape": ["B", 16], "field": "x"}},
            {"id": "proj", "type": "Linear", "params": {"in": 16, "out": 8}},
            {"id": "layers", "type": "Subgraph", "params": {"graph": "layer", "repeat": outer_repeat}},
            {"id": "head", "type": "Linear", "params": {"in": 8, "out": 4}},
            {"id": "loss", "type": "CrossEntropy"},
        ],
        "edges": [["x.out", "proj.in"], ["proj.out", "layers.x"], ["layers.out", "head.in"], ["head.out", "loss.logits"]],
        "subgraphs": {"layer": layer, "cell": cell},
    }


def test_nested_bodies_analyse_and_count_params():
    a = validate.analyze(nested())
    assert a.ok, a.errors
    cell = 8 * 8 + 8
    layer = 2 * 8 + 2 * cell  # LayerNorm, then the cell twice
    assert a.totals.total == (16 * 8 + 8) + 3 * layer + (8 * 4 + 4)
    assert a.ports["layers.out"].shape == ["B", 8]


def test_nested_code_defines_inner_classes_first_and_runs():
    c = compile_graph(nested())
    src = c.model_py
    assert src.index("class Cell(") < src.index("class Layer(")
    ns: dict = {}
    exec(compile(src, "model.py", "exec"), ns)  # noqa: S102 - our own generated code
    model = ns["Model"]()
    out = model(x=torch.randn(5, 16), y=torch.randint(0, 4, (5,)))
    assert out["loss"].ndim == 0
    assert sum(p.numel() for p in model.parameters()) == validate.analyze(nested()).totals.total


def test_a_body_that_contains_itself_is_an_error_not_a_hang():
    g = nested()
    cell = g["subgraphs"]["cell"]
    cell["nodes"].insert(3, {"id": "again", "type": "Subgraph", "params": {"graph": "layer"}})
    cell["edges"] = [["x.out", "fc.in"], ["fc.out", "act.in"], ["act.out", "again.x"], ["again.out", "res.a"], ["x.out", "res.b"], ["res.out", "out.in"]]
    a = validate.analyze(g)
    msgs = [i.message for i in a.errors]
    assert any("contains itself" in m for m in msgs), msgs
