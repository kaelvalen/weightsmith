"""Try a trained language model: greedy answers with its adapters on or off.

Loads a run's model.py and model.pt once and keeps the last model on the GPU, so the
canvas can ask several questions in a row without reloading.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import threading
from pathlib import Path
from typing import Any

_lock = threading.Lock()
_cache: dict[str, Any] = {}

# Node types that act on each position on its own, so a cached step (new tokens only) is exact.
# Anything that mixes positions some other way (Cumsum, Reduce over T, ALiBi, Mamba, an RNN, a
# convolution over time...) is not here, and such a model re-runs the whole sequence per token.
PER_POSITION = {
    "Input", "Output", "Embedding", "PositionalEmbedding", "Attention", "Linear", "LayerNorm", "RMSNorm", "DyT", "LayerScale",
    "MLP", "GatedMLP", "MoE", "Dropout", "DropPath", "Add", "Sub", "Mul", "Scale", "AddConst", "GELU", "ReLU", "SiLU", "Swish",
    "Tanh", "Sigmoid", "Softplus", "Mish", "ELU", "LeakyReLU", "Identity", "StopGradient", "Cast", "Clamp", "Subgraph",
    "CrossEntropy",
}


def cacheable(graph: dict) -> bool:
    """True when every node is per-position and every Attention attends plainly (no chunks, bias or mask inputs)."""
    bodies = [(graph["nodes"], graph["edges"])] + [(b["nodes"], b["edges"]) for b in (graph.get("subgraphs") or {}).values()]
    for nodes, edges in bodies:
        fed = {dst for _, dst in edges}
        for n in nodes:
            if n.get("disabled"):
                continue
            if n["type"] not in PER_POSITION:
                return False
            if n["type"] == "Attention" and ((n.get("params") or {}).get("chunk") or f"{n['id']}.bias" in fed or f"{n['id']}.mask" in fed):
                return False
    return True


def cache_ready(model) -> bool:
    """The model's code knows the cache: a run generated before it existed must not be fed one token at a time."""
    mods = [m for m in model.modules() if type(m).__name__ in ("Attention", "PositionalEmbedding")]
    return bool(mods) and all(hasattr(type(m), "kv_cache") for m in mods)


@contextlib.contextmanager
def kv_cache(model):
    """Point every cache-aware module (Attention, PositionalEmbedding) at one shared cache."""
    cache: dict[str, Any] = {"slots": [], "i": 0, "pos": 0}
    mods = [m for m in model.modules() if hasattr(type(m), "kv_cache")]
    for m in mods:
        m.kv_cache = cache
    try:
        yield cache
    finally:
        for m in mods:
            del m.kv_cache  # back to the class attribute, None


def step(model, lm: dict, ids, cache):
    """Logits for `ids`, the tokens after the cached ones; the cache then holds them too."""
    logits = model(**{lm["input"]: ids})[lm["logits"]]
    cache["pos"] += ids.shape[1]
    cache["i"] = 0
    return logits


def _load(run_dir: Path):
    import torch

    key = str(run_dir)
    if _cache.get("key") == key:
        return _cache["model"], _cache["tok"], _cache["cfg"]
    _cache.clear()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    import yaml

    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    sys.path.insert(0, str(run_dir))
    try:
        spec = importlib.util.spec_from_file_location(f"ws_play_{run_dir.name}", run_dir / "train.py")
        train = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train)
    finally:
        sys.path.remove(str(run_dir))
    with train.skip_init():
        model = train.Model()
    state = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    for p in model.parameters():
        if not p.requires_grad and p.ndim >= 2:
            p.data = p.data.to(dtype)
    model = model.to(device).eval()
    tok = train.data.tokenizer(cfg)
    graph = json.loads((run_dir / "graph.json").read_text()) if (run_dir / "graph.json").exists() else None
    _cache.update(key=key, model=model, tok=tok, cfg=cfg, train=train, cacheable=bool(graph) and cacheable(graph) and cache_ready(model))
    return model, tok, cfg


def generate(run_dir: Path, prompt: str, system: str | None = None, adapters: bool = True, max_new_tokens: int = 32,
             use_cache: bool | None = None) -> dict[str, Any]:
    """Greedy answer. use_cache=None caches keys and values when the graph allows it (see cacheable)."""
    import torch

    with _lock:
        model, tok, cfg = _load(run_dir)
        train = _cache["train"]
        lm = cfg.get("lm") or {}
        if not lm:
            raise ValueError("this run is not a language model (no next-token logits output)")
        ids = train.data.chat_prompt_ids(tok, prompt, system)[None].to(next(model.parameters()).device)
        stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} - {None}
        ctx = contextlib.nullcontext() if adapters else train.adapters_off(model)
        out = ids
        dev = ids.device.type
        cached = _cache["cacheable"] if use_cache is None else use_cache and _cache["cacheable"]
        with torch.no_grad(), ctx, torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            with kv_cache(model) if cached else contextlib.nullcontext() as cache:
                feed = out
                for _ in range(max_new_tokens):
                    logits = step(model, lm, feed, cache) if cached else model(**{lm["input"]: out})[lm["logits"]]
                    nxt = logits[0, -1].argmax().view(1, 1)
                    if nxt.item() in stop:
                        break
                    out = torch.cat([out, nxt], 1)
                    feed = nxt  # with the cache, only the new token goes in
        return {"text": tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip(), "adapters": adapters, "cached": cached}
