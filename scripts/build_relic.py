"""Build the RELIC project: the default store of ~/relic (branch fix/ledger-integrity, 15cf352) as variants.

    uv run python scripts/build_relic.py [port]                    # PUT to the daemon (or write ~/.weightsmith directly)
    uv run python scripts/build_relic.py --write-job out.json [rung|variant]

RELIC is Cerata renamed and moved on: the default store has no note (entry 143), its adapter is rank 2
with LoRA+ stored in int8 (entries 87, 89), trained on rewrites the base model writes, and retried on a
ladder when the divergence gate rejects it (entry 136). Sources (in ~/relic): relic/adapters.py (R2,
B_MULT, LADDER, fact_pairs, REWRITE_USER), relic/ledger.py (KAPPA, CANARIES, HELDOUT_CANARIES, Ledger),
relic/serving.py (SYSTEM), relic/router.py (RELATION_TAU), README.md (results).
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_cerata as cerata  # noqa: E402
from weightsmith_core import templates, validate  # noqa: E402

SYSTEM = "Answer briefly."  # relic/serving.py: training, KL anchor, divergence and serving (CHANGES.md §1)
KAPPA = 0.968  # p99 of held-out divergence over stored adapters on Qwen2.5-1.5B (SS69)
# relic/adapters.py LADDER: (rung, adapter seed, KL weight, trained on the rewrites); the first under kappa is stored
LADDER = [("A1", 126, 1.0, True), ("R1", 127, 1.0, True), ("L2", 126, 2.0, True), ("L4", 126, 4.0, True),
          ("L8", 126, 8.0, True), ("L16", 126, 16.0, True), ("A0", 126, 1.0, False)]
# CounterFact x0151 of the main store (external_counterfact_n1000.json): relic stored it at rung A1, D = 0.141
# (notless_eval_cf.json, entry 146). The rewrites are the base model's for it: REWRITE_USER through relic's greedy
# chat + parse_rewrites, so they are the ones relic trained on.
FACT = {"subject": "Ed Logg", "probe": "Ed Logg works for", "answer": "Apple", "teach": "Ed Logg works for Apple"}
REWRITES = ["Ed Logg is employed by.", "Ed Logg's job involves working at.", "Ed Logg's occupation entails being a part of."]
RELATION_TAU = {"P103": 0.7835, "P30": 0.7968, "P37": 0.8281, "P495": 0.8128}


def entry_graph() -> dict:
    """Frozen Qwen2.5-1.5B-Instruct with RELIC's R2 adapter: rank 2 (alpha 2r) on q_proj and v_proj, all 28 layers."""
    g = cerata.freeze_all(templates.qwen25_15b())
    g["name"] = "RELIC · fact entry (Qwen2.5-1.5B + LoRA+ r2 q/v)"
    for n in g["subgraphs"]["qwen2_layer"]["nodes"]:
        if n["id"] == "self_attn":
            n["adapt"] = [{"kind": "lora", "r": 2, "alpha": 4, "target": t} for t in ("q_proj", "v_proj")]
    for n in g["nodes"]:
        if n["id"] == "loss":
            n["label"] = "fact pairs + rewrites → answer (+ KL λ to the base on 2 anchors, in the job)"
        if n["id"] == "tokens":
            n["label"] = f'chat prompt, system "{SYSTEM}" (no note)'
    return g


def rung_job(seed: int, kl: float, rewrites: bool) -> dict:
    """One rung of the ladder as a Weightsmith job: 16 passes over the fact's pairs, LoRA+ B at 8× lr."""
    pairs = [(FACT["teach"], f"Noted: {FACT['teach']}"), (FACT["probe"], FACT["answer"])]  # adapters.fact_pairs
    pairs += [(r, FACT["answer"]) for r in REWRITES] if rewrites else []
    return {
        "init": {"weights": str(cerata.WEIGHTS)} if cerata.WEIGHTS.exists() else {},
        "data": {"source": "sft", "tokenizer": cerata.TOKENIZER, "system": SYSTEM, "repeat": 16, "split": {"val": 0.0},
                 "records": [{"prompt": p, "completion": c} for p, c in pairs]},
        "train": {"seed": seed, "epochs": 1, "batch_size": 1, "shuffle": False, "precision": "bf16", "weights_dtype": "bf16",
                  "grad_clip": None, "log_every": 1,
                  # adapters.train_one: torch.optim.AdamW(groups) with torch's defaults, so weight decay 0.01
                  "optimizer": {"name": "adamw", "lr": 3e-4, "weight_decay": 0.01, "b_lr_mult": 8},
                  "scheduler": {"name": "constant", "warmup_steps": 0},
                  "kl_to_base": {"lambda": kl, "prompts": cerata.ANCHORS, "system": SYSTEM},
                  "gate": {"prompts": cerata.HELDOUT, "system": SYSTEM, "kappa": KAPPA}},
    }


def project() -> dict:
    now = time.time() * 1000
    old = cerata.project()
    base = cerata.freeze_all(templates.qwen25_15b())
    base["name"] = "RELIC · base model (router miss)"
    r16 = copy.deepcopy(old["variants"]["fact-entry"])
    r16["graph"]["name"] = "RELIC · earlier entry (LoRA r16 q/v + note)"
    enc = copy.deepcopy(old["variants"]["relation-encoder"])
    enc["graph"]["name"] = "RELIC · relation encoder (all-mpnet-base-v2, MNRL, frozen)"
    variants = {
        "fact-entry": {
            "graph": entry_graph(), "parent": None, "created": now,
            "note": "The default store's entry (entry 143): one adapter per fact, no note. Rank 2, alpha 4 on q and v in all 28 "
                    "layers, trained with LoRA+ (B at 8× the lr of A, AdamW 3e-4), 16 passes over the fact's pairs (statement → "
                    "\"Noted: statement\", edit prompt → answer) and three rewrites by the base model → answer, KL λ=1 to the base "
                    "on 2 anchors, every prompt under \"Answer briefly.\". Stored in int8 rows: 372,960 bytes. Committed if the "
                    "mean Jeffreys divergence on 40 held-out canaries is ≤ κ = 0.968; otherwise the next rung is tried: "
                    + ", ".join(f"{n} (seed {s}, λ={k:g}{'' if r else ', no rewrites'})" for n, s, k, r in LADDER)
                    + ". This job is rung A1; --write-job writes the others. 400 fresh CounterFact / zsRE facts: edit prompts "
                    "0.995 / 0.978, paraphrases 0.893 / 0.943, other-relation leak 0.043; 799 of 800 stored.",
        },
        "base": {
            "graph": base, "parent": "fact-entry", "created": now + 1,
            "note": "What a query gets when the router abstains. A removed fact answers exactly as this model (1.00 of 100 removed); "
                    "0 of 1000 MMLU and ARC questions are routed, so benchmark accuracy is this model's (0.665).",
        },
        "fact-entry-r16-note": {
            **r16, "parent": "fact-entry", "created": now + 2, "job": old["job"],
            "note": "The earlier store, kept for comparison: rank 16 (8.7 MB), note in the system prompt, the legacy prompts "
                    "(LEGACY_PROMPTS: no system turn in training, \"Kısa ve net cevap ver.\" for the anchor and gate). On the "
                    "1000-fact CounterFact store it reaches paraphrases 0.885 against 0.844 without the note, but keeps 0.369 of "
                    "the base model's correct answers on a wrong route against 0.558. Not the default (entry 143).",
        },
        "relation-encoder": {
            **enc, "parent": None, "created": now + 3,
            "note": "The router's relation encoder (SS76): all-mpnet-base-v2 trained offline with MNRL on subject-masked relation "
                    "triplets with hard negatives, 1 epoch, batch 32, AdamW 2e-5, then frozen; no parameter is trained on the store. "
                    "Ledger routes at cos ≥ τ = 0.7501, stricter per relation where an id exists ("
                    + ", ".join(f"{k} {v}" for k, v in RELATION_TAU.items())
                    + "); a different-answer write replaces an entry only at ≥ 0.8985. Paraphrase routing 0.988 on seen phrasings, "
                    "0.960 unseen, 0.838 on relations never trained on. English only (Turkish AUROC 0.532, entry 156). Mean "
                    "pooling here averages padding too; the original masks it.",
        },
    }
    for name, v in variants.items():
        a = validate.analyze(v["graph"])
        assert a.ok, (name, [i.message for i in a.errors])
    return {
        "slug": "relic",
        "name": "RELIC",
        "active": "fact-entry",
        "description": (
            "Revocable Entries for Language model Insertions and Corrections: transactional knowledge updates for a frozen "
            "Qwen2.5-1.5B-Instruct. Each fact is its own entry, a 373 KB low-rank adapter; no stored text enters the prompt. "
            "A router with no parameters trained on the store (subject match + frozen relation encoder) applies at most one "
            "entry per query and otherwise serves the base model, reporting which entry answered. Removing a fact deletes its "
            "entry, and a replaced fact comes back when its replacement is revoked. 1000-fact CounterFact store: edit prompts "
            "0.995, paraphrases 0.844, other-relation leakage 0.038, removal 1.00, retention 0.998. The router, ledger, rewrites "
            "and ladder are not tensor dataflow and live in ~/relic."
        ),
        "variants": variants,
        "job": rung_job(*LADDER[0][1:]),
    }


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--write-job":
        name = sys.argv[3] if len(sys.argv) > 3 else "A1"
        p = project()
        if name in p["variants"]:
            v = p["variants"][name]
            job = {"graph": v["graph"], **(v.get("job") or p["job"])}
        else:
            seed, kl, rewrites = next(r[1:] for r in LADDER if r[0] == name)
            job = {"graph": p["variants"]["fact-entry"]["graph"], **rung_job(seed, kl, rewrites)}
        Path(sys.argv[2]).write_text(json.dumps(job, indent=1))
        print(f"wrote the {name} job to {sys.argv[2]}")
        return 0
    cerata.save(project(), sys.argv[1] if len(sys.argv) > 1 else "7861")
    return 0


if __name__ == "__main__":
    sys.exit(main())
