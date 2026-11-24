"""Build the Loop Transformer project: one pre-LN block applied N times with shared weights, on the reverse task.

    uv run python scripts/build_loop.py [port]               # PUT to the daemon (or write ~/.weightsmith directly)
    uv run python scripts/build_loop.py --write-job out.json
"""

from __future__ import annotations

import copy
import json
import sys
import time
import urllib.request
from pathlib import Path

from weightsmith_core import ir, templates, validate
from weightsmith_core.templates import Body

LOOPS, D, VOCAB, T = 6, 64, 16, 16


def graph() -> dict:
    b = Body()
    b.add("tokens", "Input", shape=["B", T], dtype="i64", field="x")
    b.add("emb", "Embedding", label="token embedding", num=VOCAB, dim=D)
    b.add("pos", "PositionalEmbedding", max_len=64, dim=D)
    b.add("loop", "Subgraph", label=f"{LOOPS}× loop · shared block", graph="block", repeat=LOOPS, tie_weights=True)
    b.add("norm", "LayerNorm", dim=D)
    b.add("head", "Linear", **{"in": D, "out": VOCAB})
    b.add("loss", "CrossEntropy", label="reversed token")
    b.chain("tokens", "emb", "pos")
    b.wire("pos", "loop.x")
    b.chain("loop.out", "norm", "head")
    b.wire("head", "loss.logits")
    block = templates.pre_ln_block(D=D, H=4, F=4 * D, causal=False, dropout=0.0)
    return b.graph(f"Loop Transformer · {LOOPS}× tied block", {"block": block})


def job() -> dict:
    return {
        "data": {"source": "synthetic", "kind": "reverse", "n": 8192, "length": T, "vocab": VOCAB, "split": {"val": 0.1, "seed": 0}},
        "train": {"epochs": 40, "batch_size": 128, "optimizer": {"name": "adamw", "lr": 1e-3},
                  "scheduler": {"name": "cosine", "warmup_steps": 50}, "log_every": 25, "eval_every": 500, "seed": 0},
    }


def project() -> dict:
    g = graph()
    a = validate.analyze(g)
    assert a.ok, [i.message for i in a.errors]
    return {
        "slug": "loop-transformer",
        "name": "Loop Transformer",
        "active": "main",
        "description": f"One pre-LN transformer block looped {LOOPS}× with tied weights: the depth of {LOOPS} layers "
                       "for the parameters of one. Trained on the synthetic reverse task.",
        "variants": {"main": {"graph": g, "parent": None, "created": time.time() * 1000}},
        "job": job(),
    }


def merge_previous(new: dict, old: dict | None) -> dict:
    """Keep the old project's variants whose graph changed in the canvas, so a rebuild never loses edits."""
    if not old:
        return new
    for name, v in (old.get("variants") or {}).items():
        if name in new["variants"] and ir.content_hash(v["graph"]) == ir.content_hash(new["variants"][name]["graph"]):
            continue
        keep = name if name not in new["variants"] else f"{name}-previous"
        kept = copy.deepcopy(v)
        kept["note"] = (kept.get("note") or "") + (" " if kept.get("note") else "") + "Kept from the project before it was rebuilt."
        kept["parent"] = kept.get("parent") if kept.get("parent") in new["variants"] else None
        new["variants"][keep] = kept
    return new


def save(p: dict, port: str) -> None:
    """PUT the project to the daemon on `port`, keeping changed variants; else write the store directly."""
    url, slug = "http://127.0.0.1:" + port, p["slug"]
    try:
        old = json.loads(urllib.request.urlopen(f"{url}/api/projects/{slug}", timeout=5).read())
    except Exception:
        old = None
    p = merge_previous(p, old)
    body = json.dumps(p).encode()
    try:
        req = urllib.request.Request(f"{url}/api/projects/{slug}", data=body, headers={"content-type": "application/json"}, method="PUT")
        urllib.request.urlopen(req, timeout=10).read()
        print(f"saved through {url}: variants {', '.join(p['variants'])}")
    except Exception:
        from weightsmith_runtime.store import Store

        Store().save_project(p)
        print(f"daemon not reachable; wrote ~/.weightsmith/projects/{slug}.json: variants {', '.join(p['variants'])}")


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--write-job":
        p = project()
        Path(sys.argv[2]).write_text(json.dumps({"graph": p["variants"]["main"]["graph"], **p["job"]}, indent=1))
        print(f"wrote the job to {sys.argv[2]}")
        return 0
    save(project(), sys.argv[1] if len(sys.argv) > 1 else "7861")
    return 0


if __name__ == "__main__":
    sys.exit(main())
