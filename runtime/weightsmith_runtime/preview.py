"""Data preview: build a few samples with the run's own data.py and check them against the graph.

Answers "will my data fit this model?" before a run is queued: which fields the dataset
has, their per-sample shapes and dtypes, a peek at the first sample, and what the graph's
Inputs and loss targets expect from it.
"""

from __future__ import annotations

import importlib.util
import math
from importlib import resources
from typing import Any

from weightsmith_codegen.emit import _target_fields
from weightsmith_core import ir, validate
from weightsmith_core.registry import expand_defaults

SAMPLES = 5  # rows shown as a table
ROWS = 512  # enough to see the data, cheap enough to build on every request

_data_mod = None


def _data():
    global _data_mod
    if _data_mod is None:
        path = resources.files("weightsmith_codegen") / "templates" / "data.py"
        spec = importlib.util.spec_from_file_location("weightsmith_preview_data", str(path))
        _data_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_data_mod)
    return _data_mod


def _dtype(t) -> str:
    s = str(t.dtype).removeprefix("torch.")
    return {"float32": "f32", "float16": "f16", "bfloat16": "bf16", "int64": "i64", "int32": "i32", "bool": "bool", "uint8": "u8"}.get(s, s)


def _peek(x) -> str:
    flat = x.flatten()
    if x.dtype.is_floating_point:
        head = ", ".join(f"{v:.3g}" for v in flat[:6].tolist())
        return f"[{head}{', …' if len(flat) > 6 else ''}]  min {x.min().item():.3g} · max {x.max().item():.3g}"
    head = ", ".join(str(v) for v in flat[:8].tolist())
    return f"[{head}{', …' if len(flat) > 8 else ''}]"


def _cell(x) -> str:
    """One sample's field as a short table cell."""
    if x.ndim == 0:
        v = x.item()
        return f"{v:.4g}" if isinstance(v, float) else str(v)
    flat = x.flatten()
    fmt = (lambda v: f"{v:.3g}") if x.dtype.is_floating_point else str
    head = " ".join(fmt(v) for v in flat[:4].tolist())
    return f"[{head}{' …' if len(flat) > 4 else ''}]"


def _stats(x) -> dict[str, Any]:
    """Compact validation of one field over the loaded rows: range, distinct values, non-finite count."""
    import torch

    if x.dtype == torch.bool:
        x = x.to(torch.uint8)
    if not len(x):
        return {}
    if x.dtype.is_floating_point:
        bad = ~torch.isfinite(x)
        ok = x[~bad]
        return {
            "min": ok.min().item() if ok.numel() else None,
            "max": ok.max().item() if ok.numel() else None,
            "nan": int(torch.isnan(x).sum()),
            "inf": int(torch.isinf(x).sum()),
        }
    return {"min": x.min().item(), "max": x.max().item(), "unique": int(torch.unique(x).numel())}


def expects(graph: dict) -> tuple[dict[str, dict], list[str]]:
    """Per-sample shape/dtype of every Input, and the fields loss targets read when unconnected."""
    g = ir.migrate(graph)
    inputs = {}
    for n in g["nodes"]:
        if n["type"] == "Input":
            p = expand_defaults("Input", n.get("params", {}))
            inputs[p["field"]] = {"node": n["id"], "shape": list(p["shape"][1:]), "dtype": p["dtype"]}
    targets: list[str] = []
    try:
        a = validate.analyze(g)
        targets = [t for t in _target_fields(g, a) if t not in inputs]
    except Exception:  # noqa: BLE001, S110 - a broken graph still gets the field listing
        pass
    return inputs, targets


FLOATS = ("f32", "f16", "bf16")


def _token_fix(data: dict, length, vocab) -> dict | None:
    """Generated data can switch to token sequences; files have to be fixed at the source."""
    if data.get("source", "synthetic") != "synthetic" or data.get("kind") == "reverse":
        return None
    patch: dict[str, Any] = {"kind": "reverse"}
    if isinstance(length, int):
        patch["length"] = length
    if isinstance(vocab, int):
        patch["vocab"] = vocab
    return {"label": "Generate token sequences", "patch": patch}


def _value_checks(g: dict, data: dict, fields: dict, inputs: dict) -> list[dict]:
    """What shapes cannot see: real numbers feeding integer Inputs, token ids past an Embedding's table."""
    import torch

    nodes = ir.node_index(g)
    out: list[dict] = []
    for f, spec in inputs.items():
        x = fields.get(f)
        if x is None or spec["dtype"] in FLOATS or not len(x):
            continue
        embs = [nodes[dst.split(".")[0]] for src, dst in g["edges"] if src == f"{spec['node']}.out"]
        embs = [(n["id"], expand_defaults("Embedding", n.get("params", {}))["num"]) for n in embs if n["type"] == "Embedding"]
        vocab = embs[0][1] if embs else None
        if x.dtype.is_floating_point and not torch.equal(x, x.round()):
            out.append({"ok": False, "field": f, "node": spec["node"],
                        "message": f"{f} holds real numbers (e.g. {x.flatten()[0].item():.3g}); {spec['node']} reads {spec['dtype']} ids, so casting would truncate them",
                        "data_fix": _token_fix(data, spec["shape"][0] if len(spec["shape"]) == 1 else None, vocab)})
            continue
        lo, hi = int(x.min()), int(x.max())
        for eid, num in embs:
            if isinstance(num, int) and (lo < 0 or hi >= num):
                out.append({"ok": False, "field": f, "node": eid,
                            "message": f"{f} has ids {lo}…{hi}, {eid} has {num} rows (ids 0…{num - 1}); the GPU would stop with an index assert"})
    return out


def _target_checks(g: dict, fields: dict, inputs: dict) -> list[dict]:
    """Each unconnected loss target, wired to an Input shaped like its field and run through the graph's own shape inference."""
    try:
        a = validate.analyze(g)
    except Exception:  # noqa: BLE001 - graph errors are the inspector's job
        return []
    nodes = ir.node_index(g)
    connected = {dst for _, dst in g["edges"]}
    out: list[dict] = []
    for lid in a.losses:
        if "target" not in a.signatures[lid]["optional"] or f"{lid}.target" in connected:
            continue
        p = expand_defaults(nodes[lid]["type"], nodes[lid].get("params", {}))
        f = p["target_field"]
        x = fields.get(f)
        if x is None or not len(x) or f in inputs:
            continue  # a missing field is reported with the field list; an Input field is reshaped before the loss sees it
        dt = "f32" if x.dtype.is_floating_point else "i64"
        probe = {**g, "nodes": [*g["nodes"], {"id": "__target", "type": "Input", "params": {"shape": ["B", *x.shape[1:]], "dtype": dt, "field": f}}],
                 "edges": [*g["edges"], ["__target.out", f"{lid}.target"]]}
        errs = [i for i in validate.analyze(probe).errors if i.node == lid]
        if errs:
            out.append({"ok": False, "field": f, "node": lid, "message": f"{f} as {lid}'s target: {errs[0].message}"})
            continue
        pred = next((src for src, dst in g["edges"] if dst == f"{lid}.{a.signatures[lid]['inputs'][0]}"), None)
        shape = a.ports[pred].shape if pred in a.ports else []
        # class ids: the target drops the prediction's last (class) dim, every id must index it
        if dt == "i64" and len(shape) == x.ndim + 1 and isinstance(shape[-1], int):
            ids = x[x != p.get("ignore_index", -100)]
            if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= shape[-1]):
                out.append({"ok": False, "field": f, "node": lid,
                            "message": f"{f} has classes {int(ids.min())}…{int(ids.max())}, {lid} scores {shape[-1]} (0…{shape[-1] - 1})"})
    return out


# sources cheap enough to load at submit time (nothing is downloaded)
PREFLIGHT = {"synthetic", "csv", "parquet", "text", "tokens", "sft", "triplets", "preference"}


def preflight(data: dict, graph: dict) -> list[dict]:
    """The value and target errors that would crash a run (an index assert, a loss shape error), checked before it is queued."""
    if data.get("source", "synthetic") not in PREFLIGHT:
        return []
    fields = _load(data)
    if isinstance(fields, str):
        return []  # a data error surfaces in the run itself, with its own traceback
    inputs, _ = expects(graph)
    g = ir.migrate(graph)
    return _value_checks(g, data, fields, inputs) + _target_checks(g, fields, inputs)


def _load(data: dict) -> dict | str:
    """The first ROWS rows of every field, preprocessed; a string is the error."""
    d = _data()
    cfg = dict(data)
    src = cfg.get("source", "synthetic")
    if src not in d.SOURCES:
        return f"unknown data source {src!r}"
    if src == "synthetic":
        cfg["n"] = min(cfg.get("n", 4096), ROWS)
    elif src in ("mnist", "hf", "tokens"):
        cfg["limit"] = min(cfg.get("limit") or ROWS, ROWS)
    try:
        fields = d.SOURCES[src](cfg)
        fields = {k: v[:ROWS] for k, v in fields.items()}
        return d._preprocess(fields, cfg.get("preprocess", []))
    except Exception as e:  # noqa: BLE001 - surface the data error, not a 500
        return f"{type(e).__name__}: {e}"


def preview(data: dict, graph: dict | None) -> dict[str, Any]:
    src = data.get("source", "synthetic")
    fields = _load(data)
    if isinstance(fields, str):
        return {"ok": False, "error": fields}

    out_fields = [
        {"name": k, "shape": list(v.shape[1:]), "dtype": _dtype(v), "peek": _peek(v[0]) if len(v) else ""}
        for k, v in fields.items()
    ]
    for f, (k, v) in zip(out_fields, fields.items()):
        f["stats"] = _stats(v)
    checks: list[dict] = []
    if graph is not None:
        inputs, targets = expects(graph)
        for f, spec in inputs.items():
            x = fields.get(f)
            if x is None:
                checks.append({"ok": False, "field": f, "message": f"Input {spec['node']} reads field {f!r}, the dataset has {', '.join(fields) or 'none'}"})
                continue
            want, have = spec["shape"], list(x.shape[1:])
            notes = []
            if all(isinstance(w, int) for w in want) and have != want:
                if math.prod(have) != math.prod(want):
                    checks.append({"ok": False, "field": f, "node": spec["node"], "have": have, "message": f"{f} is {have} per sample, {spec['node']} expects {want}"})
                    continue
                notes.append(f"reshaped {have} → {want}")
            elif not all(isinstance(w, int) for w in want) and len(have) != len(want):
                checks.append({"ok": False, "field": f, "node": spec["node"], "have": have, "message": f"{f} has {len(have)} dims per sample, {spec['node']} expects {len(want)} ({want})"})
                continue
            if (spec["dtype"] in ("f32", "f16", "bf16")) != x.dtype.is_floating_point:
                notes.append(f"cast {_dtype(x)} → {spec['dtype']}")
            checks.append({"ok": True, "field": f, "message": f"{f} → {spec['node']}" + (f" ({', '.join(notes)})" if notes else "")})
        g = ir.migrate(graph)
        for c in _value_checks(g, data, fields, inputs):
            checks = [k for k in checks if not (k["ok"] and k["field"] == c["field"])]  # the error replaces "x → node"
            checks.append(c)
        bad_targets = _target_checks(g, fields, inputs)
        for t in targets:
            if t not in fields:
                checks.append({"ok": False, "field": t, "message": f"a loss reads target field {t!r}, the dataset has {', '.join(fields)}"})
            elif not any(c["field"] == t for c in bad_targets):
                checks.append({"ok": True, "field": t, "message": f"{t} → loss target"})
        checks += bad_targets
    n = len(next(iter(fields.values()))) if fields else 0
    samples = [{k: _cell(v[i]) for k, v in fields.items()} for i in range(min(SAMPLES, n))]
    # synthetic data knows its full size; file sources were capped at ROWS, so their total is a lower bound
    total = int(data.get("n", 4096)) if src == "synthetic" else n
    val = int(total * (data.get("split") or {}).get("val", 0.1))
    split = {"train": total - val, "val": val, "exact": src == "synthetic" or n < ROWS}
    return {"ok": all(c["ok"] for c in checks), "rows": n, "capped": n >= ROWS, "fields": out_fields, "checks": checks,
            "samples": samples, "split": split}
