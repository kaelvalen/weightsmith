"""Job spec → run folder (model.py, train.py, data.py, config.yaml) and the meta-device smoke test."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import sys
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from weightsmith_core import ir
from weightsmith_core.registry import expand_defaults
from weightsmith_core.shapes import is_symbol

from .emit import Compiled, compile_graph, py_name

DEFAULT_TRAIN: dict[str, Any] = {
    "seed": 0,
    "epochs": 1,
    "max_steps": None,
    "batch_size": 64,
    "optimizer": {"name": "adamw", "lr": 1e-3, "weight_decay": 0.01},
    "scheduler": {"name": "cosine", "warmup_steps": 0},
    # bf16 autocast: the default for the primary test target (RTX 5060 Laptop, 8 GB). See docs/decisions.md.
    "precision": "bf16",
    "grad_clip": 1.0,
    "grad_checkpointing": False,
    "compile": False,
    "device": "auto",
    "log_every": 10,
    "eval_every": None,
    "checkpoint": {"every_steps": None, "keep": 2},
    # trainscope recording under <run>/scope/; not part of the run's identity
    # node_profile: per-node time and memory over a few steps after warm-up ({"start": 5, "steps": 3})
    "diagnostics": {"trainscope": True, "profile": "weightsmith", "node_profile": True},
}

DEFAULT_DATA: dict[str, Any] = {"source": "synthetic", "split": {"val": 0.1, "seed": 0}, "preprocess": []}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def normalize_job(job: dict[str, Any]) -> dict[str, Any]:
    """Job spec = graph + data + train, with every default made explicit (so the hash is stable)."""
    return {
        "graph": ir.migrate(job["graph"]),
        "data": _merge(DEFAULT_DATA, job.get("data", {})),
        "train": _merge(DEFAULT_TRAIN, job.get("train", {})),
        "init": dict(job.get("init") or {}),
    }


def file_sha256(path: str | Path) -> str:
    """Content hash of a (possibly multi-GB) weights file, cached next to it by size and mtime."""
    import hashlib

    p = Path(path).expanduser()
    st = p.stat()
    side = p.with_name(f".{p.name}.sha256.json")
    try:
        c = json.loads(side.read_text())
        if c["size"] == st.st_size and c["mtime"] == st.st_mtime:
            return c["sha256"]
    except (OSError, ValueError, KeyError):
        pass
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    try:
        side.write_text(json.dumps({"size": st.st_size, "mtime": st.st_mtime, "sha256": h.hexdigest()}))
    except OSError:
        pass
    return h.hexdigest()


def job_hashes(job: dict[str, Any]) -> dict[str, str]:
    job = normalize_job(job)
    init = dict(job["init"])
    if init.get("weights"):
        init["sha256"] = file_sha256(init["weights"])
        init.pop("weights")  # the content identifies the run, not where the file lives
    return {
        "graph": ir.content_hash(job["graph"]),
        "config": ir.hash_obj({**{k: v for k, v in job["train"].items() if k not in ("seed", "diagnostics")}, "init": init}),
        "data_spec": ir.hash_obj(job["data"]),
        "seed": str(job["train"]["seed"]),
    }


def _template(name: str) -> str:
    return (resources.files("weightsmith_codegen") / "templates" / name).read_text()


def _config(job: dict[str, Any], compiled: Compiled) -> dict[str, Any]:
    graph = job["graph"]
    nodes = ir.node_index(graph)
    data = copy.deepcopy(job["data"])
    inputs = {}
    for field, nid in compiled.inputs.items():
        p = expand_defaults("Input", nodes[nid].get("params", {}))
        inputs[field] = {"shape": list(p["shape"][1:]), "dtype": p["dtype"]}
    data["inputs"] = inputs
    data["targets"] = [t for t in compiled.targets if t not in inputs]
    metrics: dict[str, Any] = {}
    for lid in compiled.analysis.losses:
        n = nodes[lid]
        if n["type"] == "CrossEntropy":
            src = next((e[0] for e in graph["edges"] if e[1] == f"{lid}.logits"), None)
            tgt = next((e[0] for e in graph["edges"] if e[1] == f"{lid}.target"), None)
            target_field = expand_defaults("CrossEntropy", n.get("params", {}))["target_field"]
            if tgt is not None:
                tn = nodes[ir.split_ref(tgt)[0]]
                target_field = expand_defaults("Input", tn.get("params", {}))["field"] if tn["type"] == "Input" else None
            logits = next((name for name, ref in compiled.outputs.items() if ref == src), None)
            if logits and target_field:
                metrics["accuracy"] = {"logits": logits, "target": target_field}
                break
    lm = {}
    if metrics.get("accuracy"):
        lm = {"logits": metrics["accuracy"]["logits"], "input": next(iter(compiled.inputs), "x")}
    return {"graph_hash": compiled.graph_hash, "data": data, "train": job["train"], "metrics": metrics, "init": job.get("init") or {}, "lm": lm}


def write_run(job: dict[str, Any], out_dir: str | Path, job_hash: str | None = None, python=None) -> Compiled:
    """Emit a self-contained, re-runnable folder: python train.py works without Weightsmith."""
    job = normalize_job(job)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    compiled = compile_graph(job["graph"], python=python)
    cfg = _config(job, compiled)
    if job_hash:
        cfg["job_hash"] = job_hash
    (out / "model.py").write_text(compiled.model_py)
    (out / "model.map.json").write_text(json.dumps({str(k): v for k, v in compiled.line_map.items()}))
    # module attribute -> node id: trainscope layer names start with the attribute
    (out / "module_map.json").write_text(json.dumps({py_name(n["id"]): n["id"] for n in job["graph"]["nodes"]}))
    (out / "train.py").write_text(_template("train.py"))
    (out / "data.py").write_text(_template("data.py"))
    header = f"# Weightsmith job config. graph {compiled.graph_hash[:12]}" + (f" · job {job_hash[:12]}" if job_hash else "") + "\n"
    (out / "config.yaml").write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    (out / "graph.json").write_text(json.dumps(job["graph"], indent=2))
    (out / "README.md").write_text(
        f"# {job['graph'].get('name') or 'graph'}\n\n"
        "Exported by Weightsmith. Re-run without the canvas:\n\n"
        "    pip install torch numpy pyyaml\n    python train.py\n\n"
        "- `model.py`: the model, one `# node:` comment per graph node\n"
        "- `scope/`: trainscope recording of the run (`pip install trainscope`, then `trainscope ui --run scope`)\n"
        "- `config.yaml`: data, optimiser, schedule, precision, seed\n"
        "- `graph.json`: the graph IR this code was generated from\n"
    )
    return compiled


# ------------------------------------------------------------- smoke test


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def concrete(shape: list, probe: dict[str, int]) -> list[int]:
    out = []
    for d in shape:
        if isinstance(d, int):
            out.append(d)
        elif is_symbol(d):
            out.append(probe.setdefault(d, 2 if d == "B" else 8))
        else:  # derived: "T+1", "2*B", "H/2"
            import re

            for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", d):
                probe.setdefault(name, 2 if name == "B" else 8)
            try:
                v = ir.eval_arg(d, probe)
            except ir.ArgError:
                raise ValueError(f"cannot probe derived dimension {d}") from None
            out.append(int(v))
    return out


def smoke_test(model_py: str, compiled: Compiled, graph: ir.Graph, workdir: Path) -> dict[str, Any]:
    """Instantiate on the meta device and run one forward pass with fake tensors.

    Checks that the generated code runs and that output shapes and parameter
    counts match what the analyzer predicted. Nothing is allocated.
    """
    import torch

    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / "model.py"
    path.write_text(model_py)
    mod = _load_module(path, f"ws_smoke_{compiled.graph_hash[:8]}")
    nodes = ir.node_index(graph)
    probe: dict[str, int] = {}
    result: dict[str, Any] = {"ok": True, "issues": [], "params": {}}
    with torch.device("meta"):
        model = mod.Model()
        kwargs = {}
        for field, nid in compiled.inputs.items():
            p = expand_defaults("Input", nodes[nid].get("params", {}))
            dt = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16, "i64": torch.long, "i32": torch.int32, "bool": torch.bool}[p["dtype"]]
            kwargs[field] = torch.empty(concrete(compiled.analysis.ports[f"{nid}.out"].shape, probe), dtype=dt)
        outs = model(**kwargs)

    for name, ref in compiled.outputs.items():
        if name not in outs or ref not in compiled.analysis.ports:
            continue
        want = concrete(compiled.analysis.ports[ref].shape, dict(probe))
        got = list(outs[name].shape)
        if want != got:
            result["ok"] = False
            result["issues"].append({"node": ir.split_ref(ref)[0], "message": f"forward produced {got}, analyzer predicted {want}"})

    from .emit import py_name

    owned: set[int] = set()  # a tied parameter counts for the node that owns it (the first in order)
    for nid in compiled.analysis.order:
        if nid not in compiled.analysis.params:
            continue
        count = compiled.analysis.params[nid]
        mod_name = py_name(nid)
        sub = getattr(model, mod_name, None)
        if not isinstance(sub, torch.nn.Module):
            continue
        router = getattr(model, f"{mod_name}_router", None)  # a Mixture-of-Depths Subgraph's router sits beside its block
        params = [p for m in (sub, router) if isinstance(m, torch.nn.Module) for p in m.parameters() if id(p) not in owned]
        owned |= {id(p) for p in params}
        total = sum(p.numel() for p in params)
        trainable = sum(p.numel() for p in params if p.requires_grad)
        result["params"][nid] = {"total": total, "trainable": trainable}
        if count.known and (total, trainable) != (count.total, count.trainable):
            result["issues"].append(
                {"node": nid, "message": f"parameter count {total}/{trainable} ≠ predicted {count.total}/{count.trainable}", "severity": "warning"}
            )
    result["total"] = sum(p.numel() for p in model.parameters())
    result["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    shutil.rmtree(workdir, ignore_errors=True)
    return result


# --------------------------------------------------------------- budget

_CLASS_LOSSES = {"CrossEntropy", "NLL", "Focal"}  # targets are class indices: the prediction without its last dim
_OPT_STATE_BYTES = {"adamw": 8, "adam": 8, "sgd": 4}  # fp32 state per trained parameter (Adam: m and v; SGD: momentum)


def estimate(job: dict[str, Any], workdir: Path, dims: dict[str, int] | None = None) -> dict[str, Any]:
    """FLOPs and memory of one training step, measured, not modelled.

    The model is built on the meta device and one step (forward + backward) runs under
    FlopCounterMode, with saved_tensors_hooks counting what autograd keeps for the backward pass.
    Nothing is allocated, so a 70B model costs the same to estimate as a tiny one.
    """
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    job = normalize_job(job)
    graph, data, tc = job["graph"], job["data"], job["train"]
    compiled = compile_graph(graph)
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / "model.py"
    path.write_text(compiled.model_py)
    mod = _load_module(path, f"ws_estimate_{compiled.graph_hash[:8]}")
    bs = int(tc.get("batch_size") or 1)
    probe = {"B": bs, "T": int(data.get("length") or data.get("max_length") or 128), **(dims or {})}
    nodes = ir.node_index(graph)
    dtypes = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16, "i64": torch.long, "i32": torch.int32, "bool": torch.bool}
    saved = [0]
    try:
        with torch.device("meta"):
            model = mod.Model().train()
            params = {id(p) for p in model.parameters()}

            def pack(t):
                base = t._base if t._base is not None else t
                if id(t) not in params and id(base) not in params:  # weights are counted once, below
                    saved[0] += t.numel() * t.element_size()
                return t

            kwargs = {}
            for field, nid in compiled.inputs.items():
                p = expand_defaults("Input", nodes[nid].get("params", {}))
                kwargs[field] = torch.zeros(concrete(compiled.analysis.ports[f"{nid}.out"].shape, probe), dtype=dtypes[p["dtype"]])
            kwargs |= _fake_targets(compiled, graph, probe, kwargs)
            # forward and backward counted apart: modules own their forward ops, backward is only a total
            counter, backward = FlopCounterMode(display=False), FlopCounterMode(display=False, depth=0)
            with counter, torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                out = model(**kwargs)
            if "loss" in out and out["loss"].requires_grad:
                with backward:
                    out["loss"].backward()
    except Exception as e:  # noqa: BLE001 - a graph that cannot run on meta (e.g. a Python node) gets a reason, not a 500
        shutil.rmtree(workdir, ignore_errors=True)
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    shutil.rmtree(workdir, ignore_errors=True)

    attr_to_node = {py_name(n["id"]): n["id"] for n in graph["nodes"]}
    counts = {k: int(sum(ops.values())) for k, ops in counter.get_flop_counts().items()}
    by_node: dict[str, int] = {}
    for attr, nid in attr_to_node.items():
        if f"Model.{attr}" in counts:  # counts are inclusive: a module's total holds its children's
            by_node[nid] = counts[f"Model.{attr}"]
        else:  # a ModuleList (untied repeats) is never called itself: sum its blocks
            blocks = [v for k, v in counts.items() if k.startswith(f"Model.{attr}.") and k.count(".") == 2]
            if blocks:
                by_node[nid] = sum(blocks)
    frozen_bytes = {"bf16": 2, "f16": 2}.get(tc.get("weights_dtype"), 4)
    weights = sum(p.numel() * (4 if p.requires_grad else frozen_bytes) for p in model.parameters())
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = (tc.get("optimizer") or {}).get("name", "adamw").lower()
    state = trained * _OPT_STATE_BYTES.get(opt, 8)
    if opt == "sgd" and not (tc.get("optimizer") or {}).get("momentum", 0.9):
        state = 0
    # shortcut: activations are measured in f32 and halved for bf16/f16 autocast (norms and softmax stay f32 there),
    # and grad_checkpointing is not modelled; measure on the device when the margin is thin
    acts = saved[0] // (2 if tc.get("precision") in ("bf16", "f16") else 1)
    accum = max(int(tc.get("grad_accum") or 1), 1)
    forward = counter.get_total_flops()
    step = forward + backward.get_total_flops()
    return {
        "ok": True,
        "dims": probe,
        "flops": {"forward": forward, "micro_batch": step, "step": step * accum, "per_sample": step // bs if bs else step,
                  "forward_by_node": dict(sorted(by_node.items(), key=lambda kv: -kv[1]))},
        "memory": {"weights": weights, "grads": trained * 4, "optimizer": state, "activations": acts,
                   "total": weights + trained * 4 + state + acts},
        "grad_checkpointing": bool(tc.get("grad_checkpointing")),
    }


def _fake_targets(compiled: Compiled, graph: ir.Graph, probe: dict[str, int], given: dict) -> dict[str, Any]:
    """Zero targets for losses that read a dataset field, shaped from the prediction the loss receives."""
    import torch

    out: dict[str, Any] = {}
    for n in graph["nodes"]:
        p = expand_defaults(n["type"], n.get("params", {}))
        field = p.get("target_field")
        if not field or field in given or field in out or field not in compiled.targets:
            continue
        pred = next((compiled.analysis.ports[r] for r in compiled.analysis.ports if r.startswith(f"{n['id']}.") and not r.endswith(".loss")), None)
        if pred is None:
            continue
        shape = concrete(pred.shape, probe)
        out[field] = torch.zeros(shape[:-1], dtype=torch.long) if n["type"] in _CLASS_LOSSES else torch.zeros(shape)
    return out
