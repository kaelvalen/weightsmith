"""Try it's KV cache: one token at a time with cached keys gives the logits of re-running everything."""

import importlib.util

import pytest
import torch

from weightsmith_codegen.emit import compile_graph
from weightsmith_core import templates, validate
from weightsmith_core.templates import Body
from weightsmith_runtime.playground import cacheable, kv_cache, step

LM = {"input": "x", "logits": "o"}


def lm_graph(block_params: dict, tied: bool, learned_pos: bool) -> dict:
    b = Body()
    b.add("tokens", "Input", shape=["B", "T"], dtype="i64", field="x")
    b.add("emb", "Embedding", num=50, dim=32)
    b.chain("tokens", "emb")
    prev = "emb"
    if learned_pos:
        b.add("pos", "PositionalEmbedding", max_len=64, dim=32)
        b.chain("emb", "pos")
        prev = "pos"
    b.add("blocks", "Subgraph", graph="blk", repeat=3, tie_weights=tied)
    b.add("head", "Linear", **{"in": 32, "out": 50})
    b.wire(prev, "blocks.x")
    b.chain("blocks.out", "head")
    b.add("o", "Output")
    b.chain("head", "o")
    return b.graph("lm", {"blk": templates.pre_ln_block(**{"D": 32, "H": 4, "F": 64, "causal": True, "dropout": 0.0, **block_params})})


def build(graph, tmp_path, name):
    c = compile_graph(graph, validate.analyze(graph))
    path = tmp_path / f"{name}.py"
    path.write_text(c.model_py)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    return mod, mod.Model().eval()


@pytest.mark.parametrize("name,block,tied,pos", [
    ("gpt_learned_positions", {}, False, True),
    ("tied_loop_learned_positions", {}, True, True),
])
def test_cached_decoding_matches_a_full_rerun(name, block, tied, pos, tmp_path):
    g = lm_graph(block, tied, pos)
    assert cacheable(g)
    _, model = build(g, tmp_path, name)
    ids = torch.randint(0, 50, (1, 7))
    with torch.no_grad():
        with kv_cache(model) as cache:
            got = [step(model, LM, ids[:, :4], cache)[0, -1]]  # a prompt of 4, then one token at a time
            got += [step(model, LM, ids[:, t : t + 1], cache)[0, -1] for t in range(4, 7)]
        full = [model(x=ids[:, : t + 1])["o"][0, -1] for t in range(3, 7)]  # no cache: the whole prefix each time
    for a, b in zip(got, full):
        assert torch.allclose(a, b, atol=1e-5)
    assert all(m.kv_cache is None for m in model.modules() if hasattr(type(m), "kv_cache"))  # cleared afterwards


def test_rope_gqa_softcap_attention_caches_exactly(tmp_path):
    """Attention on its own: RoPE positions, grouped KV heads and capped logits under the cache, prompt of 3 then 2 at once."""
    mod, _ = build(lm_graph({}, True, False), tmp_path, "attn_base")
    torch.manual_seed(0)
    attn = mod.Attention(32, 4, kv_heads=2, causal=True, rope=True, qk_norm="rms", softcap=5.0).eval()
    x = torch.randn(1, 6, 32)
    cache = {"slots": [], "i": 0, "pos": 0}
    attn.kv_cache = cache
    with torch.no_grad():
        first = attn(x[:, :3])
        cache.update(pos=3, i=0)
        rest = attn(x[:, 3:])  # two new queries after three cached keys: the causal mask is offset
        attn.kv_cache = None
        full = attn(x)
    assert torch.allclose(torch.cat([first, rest], 1), full, atol=1e-5)


def test_models_that_mix_positions_are_not_cached():
    g = lm_graph({}, False, True)
    g["nodes"].append({"id": "c", "type": "Cumsum", "params": {"dim": 1}})
    assert not cacheable(g)
    g = lm_graph({}, False, True)
    next(n for n in g["subgraphs"]["blk"]["nodes"] if n["type"] == "Attention")["params"]["chunk"] = 4
    assert not cacheable(g)


def test_code_generated_before_the_cache_is_not_cached(tmp_path):
    from weightsmith_runtime.playground import cache_ready

    mod, model = build(lm_graph({}, False, True), tmp_path, "new")
    assert cache_ready(model)
    del mod.Attention.kv_cache, mod.PositionalEmbedding.kv_cache  # as in an older run's model.py
    assert not cache_ready(model)
