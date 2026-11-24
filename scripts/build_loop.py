"""Build the Loop Transformer project: one pre-LN block applied N times with shared weights, on the reverse task.

    uv run python scripts/build_loop.py [port]               # PUT to the daemon (or write ~/.weightsmith directly)
    uv run python scripts/build_loop.py --write-job out.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_cerata as cerata  # noqa: E402
from weightsmith_core import templates, validate  # noqa: E402
from weightsmith_core.templates import Body  # noqa: E402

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


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--write-job":
        p = project()
        Path(sys.argv[2]).write_text(json.dumps({"graph": p["variants"]["main"]["graph"], **p["job"]}, indent=1))
        print(f"wrote the job to {sys.argv[2]}")
        return 0
    cerata.save(project(), sys.argv[1] if len(sys.argv) > 1 else "7861")
    return 0


if __name__ == "__main__":
    sys.exit(main())
