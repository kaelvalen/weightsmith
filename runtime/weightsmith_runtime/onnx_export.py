"""Standalone ONNX export for Weightsmith graphs and trained runs.

Exports any valid Weightsmith graph (or a trained run from the experiment
store, optionally folding LoRA adapters) to a standard ``.onnx`` file with
dynamic symbolic axes. When ``onnx`` and/or ``onnxruntime`` are installed,
validates the exported model and checks numerical parity against PyTorch.
"""

from __future__ import annotations

import copy
import importlib
import json
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import nn
from weightsmith_codegen.emit import compile_graph
from weightsmith_codegen.project import _load_module
from weightsmith_core import ir, pynode, validate
from weightsmith_core.registry import expand_defaults

from .jobs import merge_adapters
from .store import Store

_DTYPE_MAP = {
    "f32": torch.float32,
    "f16": torch.float32,  # export weights/inputs in fp32 on CPU for broad ORT compatibility
    "bf16": torch.float32,
    "i64": torch.int64,
    "i32": torch.int32,
    "bool": torch.bool,
}


class _OnnxWrapper(nn.Module):
    """Adapts Weightsmith's dict-returning ``Model`` to positional tensor outputs."""

    def __init__(self, model: nn.Module, output_names: list[str]):
        super().__init__()
        self.model = model
        self.output_names = output_names

    def forward(self, *args: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        out = self.model(*args)
        tensors = tuple(out[k] for k in self.output_names)
        return tensors[0] if len(tensors) == 1 else tensors


def _resolve_shape(shape: list[int | str], batch_size: int, seq_len: int) -> tuple[list[int], dict[int, str]]:
    concrete: list[int] = []
    dyn: dict[int, str] = {}
    for axis, dim in enumerate(shape):
        if isinstance(dim, int):
            concrete.append(dim)
        else:
            concrete.append(batch_size if dim == "B" else seq_len)
            dyn[axis] = str(dim)
    return concrete, dyn


def _sample_inputs(
    graph: ir.Graph,
    analysis: validate.Analysis,
    *,
    batch_size: int = 2,
    seq_len: int = 8,
) -> tuple[list[str], tuple[torch.Tensor, ...], dict[str, dict[int, str]]]:
    nodes = ir.node_index(graph)
    names: list[str] = []
    tensors: list[torch.Tensor] = []
    dynamic_axes: dict[str, dict[int, str]] = {}

    for nid in analysis.order:
        node = nodes[nid]
        if node["type"] != "Input":
            continue
        field = expand_defaults("Input", node.get("params", {}))["field"]
        tt = analysis.ports[f"{nid}.out"]
        concrete, dyn = _resolve_shape(tt.shape, batch_size, seq_len)
        dtype = _DTYPE_MAP.get(tt.dtype, torch.float32)
        if dtype in (torch.int64, torch.int32):
            t = torch.randint(0, 2, concrete, dtype=dtype)
        elif dtype is torch.bool:
            t = torch.ones(concrete, dtype=torch.bool)
        else:
            t = torch.randn(concrete, dtype=dtype)
        names.append(field)
        tensors.append(t)
        if dyn:
            dynamic_axes[field] = dyn

    if not names:
        raise ValueError("graph has no Input nodes to export")
    return names, tuple(tensors), dynamic_axes


def _build_model_from_graph(
    graph: ir.Graph,
    state_dict: dict[str, Any] | None = None,
) -> tuple[nn.Module, validate.Analysis]:
    analysis = validate.analyze(graph, pynode.default_bridge())
    if not analysis.ok:
        msgs = "; ".join(i.message for i in analysis.errors)
        raise ValueError(f"graph is invalid: {msgs}")

    emitted = compile_graph(graph)
    with tempfile.TemporaryDirectory() as tmp:
        model_path = Path(tmp) / "model.py"
        model_path.write_text(emitted.model_py, encoding="utf-8")
        mod = _load_module(model_path, f"ws_onnx_{ir.content_hash(graph)[:12]}")
        model = mod.Model()

    if state_dict is not None:
        model.load_state_dict(state_dict)
    model = model.to(device="cpu", dtype=torch.float32)
    model.eval()
    return model, analysis


def _verify_onnx(
    onnx_path: Path,
    input_names: list[str],
    sample_args: tuple[torch.Tensor, ...],
    output_names: list[str],
    torch_outputs: tuple[torch.Tensor, ...],
    atol: float,
) -> dict[str, Any]:
    checked = False
    verified = False
    max_abs_diff: float | None = None
    notes: list[str] = []

    try:
        onnx_mod = importlib.import_module("onnx")
        onnx_mod.checker.check_model(str(onnx_path))
        checked = True
    except ImportError:
        notes.append("onnx not installed (skipped schema check)")

    try:
        ort = importlib.import_module("onnxruntime")
    except ImportError:
        notes.append("onnxruntime not installed (skipped numerical parity check)")
        return {
            "checked": checked,
            "verified": verified,
            "max_abs_diff": max_abs_diff,
            "notes": notes,
        }

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feeds = {name: t.detach().cpu().numpy() for name, t in zip(input_names, sample_args)}
    ort_outs = sess.run(output_names, feeds)

    diffs = [
        float((torch.from_numpy(got) - ref.detach().cpu()).abs().max().item())
        for got, ref in zip(ort_outs, torch_outputs)
    ]
    max_abs_diff = max(diffs, default=0.0)
    if max_abs_diff > atol:
        raise ValueError(
            f"ONNX numerical parity failed: max_abs_diff={max_abs_diff:.3e} exceeds atol={atol:.3e}"
        )
    verified = True
    return {
        "checked": checked,
        "verified": verified,
        "max_abs_diff": max_abs_diff,
        "notes": notes,
    }


def export_graph_onnx(
    graph: ir.Graph,
    dest: Path,
    *,
    state_dict: dict[str, Any] | None = None,
    opset: int = 18,
    batch_size: int = 2,
    seq_len: int = 8,
    atol: float = 1e-4,
    verify: bool = True,
) -> dict[str, Any]:
    """Export a Weightsmith graph (optionally with weights) to an ONNX file."""
    model, analysis = _build_model_from_graph(graph, state_dict=state_dict)
    input_names, sample_args, dynamic_axes = _sample_inputs(
        graph, analysis, batch_size=batch_size, seq_len=seq_len
    )

    with torch.no_grad():
        raw_out = model(*sample_args)
    if not isinstance(raw_out, dict) or not raw_out:
        raise ValueError("Model.forward did not return a non-empty output dict")
    output_names = list(raw_out.keys())
    torch_outputs = tuple(raw_out[k] for k in output_names)

    for oname, otensor in zip(output_names, torch_outputs):
        if otensor.ndim >= 1:
            dynamic_axes[oname] = {0: "B"}

    wrapper = _OnnxWrapper(model, output_names)
    wrapper.eval()

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        importlib.import_module("onnx")
    except ImportError as e:
        raise ValueError(
            "ONNX export requires the 'onnx' extra: run `uv sync --extra onnx`"
        ) from e

    try:
        importlib.import_module("onnxscript")
        use_dynamo = True
    except ImportError:
        use_dynamo = False

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            sample_args,
            str(dest),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=use_dynamo,
        )

    parity = (
        _verify_onnx(dest, input_names, sample_args, output_names, torch_outputs, atol)
        if verify
        else {"checked": False, "verified": False, "max_abs_diff": None, "notes": ["verification disabled"]}
    )

    return {
        "path": str(dest.resolve()),
        "size_bytes": dest.stat().st_size,
        "opset": opset,
        "inputs": {n: list(t.shape) for n, t in zip(input_names, sample_args)},
        "outputs": {n: list(t.shape) for n, t in zip(output_names, torch_outputs)},
        **parity,
    }


def export_run_onnx(
    store: Store,
    rid: str,
    dest: Path,
    *,
    merge: bool = True,
    opset: int = 18,
    batch_size: int = 2,
    seq_len: int = 8,
    atol: float = 1e-4,
    verify: bool = True,
) -> dict[str, Any]:
    """Export a trained run from ``store`` to ONNX, folding LoRA adapters when ``merge=True``."""
    src = store.run_dir(rid)
    graph_path = src / "graph.json"
    if not graph_path.exists():
        raise ValueError(f"run {rid!r} has no graph.json")
    graph = ir.migrate(json.loads(graph_path.read_text(encoding="utf-8")))

    state: dict[str, Any] | None = None
    weights_path = src / "model.pt"
    if weights_path.exists():
        if merge and (src / "adapters.pt").exists():
            _, state = merge_adapters(src, copy.deepcopy(graph))
            bodies = [graph["nodes"]] + [b["nodes"] for b in (graph.get("subgraphs") or {}).values()]
            for nodes in bodies:
                for n in nodes:
                    n["adapt"] = [
                        a for a in n.get("adapt", []) if a["kind"] != "lora" or a.get("disabled")
                    ]
        else:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)

    return export_graph_onnx(
        graph,
        dest,
        state_dict=state,
        opset=opset,
        batch_size=batch_size,
        seq_len=seq_len,
        atol=atol,
        verify=verify,
    )
