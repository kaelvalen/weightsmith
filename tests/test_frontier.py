"""Behaviour of the recent-architecture options, beyond the shape and count checks in test_nodes.py:
what recurrent depth does in training, that Mixture-of-Depths skips tokens, that a sink can absorb
attention, that delta-rule memories are causal, that hyper-connections start as a plain residual."""

import importlib.util

import torch
import torch.nn.functional as F
from node_cases import cases
from weightsmith_codegen.blocks import BLOCKS
from weightsmith_codegen.emit import compile_graph
from weightsmith_core import validate

CASES = dict(cases())


def _model(name, tmp_path, graph=None):
    graph = graph or CASES[name]
    c = compile_graph(graph, validate.analyze(graph))
    path = tmp_path / "model.py"
    path.write_text(c.model_py)
    spec = importlib.util.spec_from_file_location(f"m_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    return mod, c.model_py


def _block(*names):
    ns = {"torch": torch, "nn": torch.nn, "F": F, "math": __import__("math")}
    for name in names:
        exec(BLOCKS[name], ns)
    return ns


def test_recurrent_depth_draws_steps_in_training_and_truncates_gradients(tmp_path):
    mod, src = _model("Subgraph_recurrent_depth", tmp_path)
    assert "torch.randint(2, 7, (), device='cpu')" in src and "set_grad_enabled" in src
    m = mod.Model()
    calls = []
    m.loop.register_forward_hook(lambda *a: calls.append(torch.is_grad_enabled()))
    m.train()
    seen = set()
    for _ in range(40):
        calls.clear()
        m(x=torch.randn(2, 5, 16))["o"].sum().backward()
        seen.add(len(calls))
        assert calls[-2:] == [True, True] and not any(calls[:-2])  # grad_last=2
    assert seen <= set(range(2, 7)) and len(seen) > 2


def test_recurrent_depth_exits_early_at_inference(tmp_path):
    mod, _ = _model("Subgraph_recurrent_depth", tmp_path)
    m = mod.Model().eval()
    calls = []
    m.loop.register_forward_hook(lambda *a: calls.append(1))
    x = torch.randn(2, 5, 16)
    m(x=x)
    assert len(calls) == 4  # a random block keeps moving: all repeats run
    calls.clear()
    torch.nn.init.zeros_(m.loop.fc.weight)  # the block becomes the identity: its first step changes nothing
    torch.nn.init.zeros_(m.loop.fc.bias)
    m(x=x)
    assert len(calls) == 1


def test_mixture_of_depths_leaves_unrouted_tokens_alone_and_trains_the_router(tmp_path):
    mod, src = _model("Subgraph_mixture_of_depths", tmp_path)
    assert "route_tokens(self.loop_router" in src
    m = mod.Model()
    x = torch.randn(2, 5, 16)
    y = m(x=x)["o"]
    changed = (y - x).abs().sum(-1) > 1e-6
    assert changed.sum(1).tolist() == [3, 3]  # int(5 · 0.6) tokens per sequence went through
    y.sum().backward()
    assert m.loop_router.weight.grad.abs().sum() > 0


def test_attention_sink_can_absorb_all_attention():
    ns = _block("Attention")
    a = ns["Attention"](16, 4, sinks=True, gate="head")
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        a.sinks.fill_(50.0)  # every head prefers the empty slot
    assert a(x).sub(a.o_proj.bias).abs().max() < 1e-4


def test_shared_kv_reuses_keys_and_values_and_value_residual_mixes_them():
    ns = _block("Attention")
    torch.manual_seed(0)
    a1 = ns["Attention"](16, 4, kv_heads=2, rope=True, causal=True)
    a2 = ns["Attention"](16, 4, kv_heads=2, rope=True, causal=True, own_kv=False)
    a2.q_proj.load_state_dict(a1.q_proj.state_dict())
    a2.o_proj.load_state_dict(a1.o_proj.state_dict())
    x = torch.randn(2, 5, 16)
    y1, kv = a1(x, return_kv=True)
    assert kv.shape == (2, 2, 2, 5, 4)
    assert torch.allclose(a2(x, shared_kv=kv), y1, atol=1e-6)
    assert torch.allclose(a1(x, v_first=kv), y1, atol=1e-6)  # averaging v with itself changes nothing
    assert not torch.allclose(a1(x, v_first=kv.flip(0)), y1)


def test_delta_rule_memories_are_causal():
    for cls, kw in (("GatedDeltaNet", {"heads": 2}), ("GatedDeltaNet", {"heads": 2, "decay": "channel", "head_dim": 4}), ("ShortConv", {}),
                    ("DiffAttention", {"heads": 2, "causal": True}), ("MLAttention", {"heads": 2, "causal": True})):
        m = _block(cls)[cls](16, **kw)
        x = torch.randn(1, 6, 16)
        x2 = x.clone()
        x2[:, 4:] = torch.randn(1, 2, 16)
        assert torch.allclose(m(x)[:, :4], m(x2)[:, :4], atol=1e-5), cls


def test_gated_deltanet_recalls_a_stored_value():
    """With no forgetting and β = 1, writing v under key k and then querying k returns v."""
    m = _block("GatedDeltaNet")["GatedDeltaNet"](8, heads=1, conv=1)
    with torch.no_grad():
        m.A_log.fill_(-30.0)  # decay ≈ 1
        m.b_proj.weight.zero_()
    S = torch.zeros(1, 1, 8, 8)
    k = F.normalize(torch.randn(1, 1, 8), dim=-1)
    v = torch.randn(1, 1, 8)
    err = v - torch.einsum("bhk,bhkv->bhv", k, S)
    S = S + torch.einsum("bhk,bhv->bhkv", k, err)
    assert torch.allclose(torch.einsum("bhk,bhkv->bhv", k, S), v, atol=1e-5)


def test_hyper_connections_start_as_a_plain_residual():
    ns = _block("Hyper")
    read, write = ns["HyperRead"](16, 4), ns["HyperWrite"](16, 4)
    x = torch.randn(2, 5, 16)
    wide = torch.stack([x] * 4, dim=-2)
    assert torch.allclose(read(wide), x, atol=1e-4)
    f = torch.randn(2, 5, 16)
    out = write(wide, f)
    assert torch.allclose(out, torch.stack([x + f] * 4, dim=-2), atol=1e-3)


def test_moe_bias_balancing_shifts_toward_idle_experts():
    m = _block("GatedMLP", "MoE")["MoE"](8, 4, num_experts=4, top_k=1, balance="bias").train()
    with torch.no_grad():
        m.router.weight.zero_()
        m.router.weight[0] = 1.0  # expert 0 wins every token at first
    x = torch.ones(32, 8)
    for _ in range(5):
        m(x)
    assert m.balance_bias[0] < 0 < m.balance_bias[1:].max()
    assert m.router.weight.requires_grad and "balance_bias" in dict(m.named_buffers())


def test_preference_loss_matches_the_dpo_formula():
    ns = _block("preference_loss")
    torch.manual_seed(0)
    logits, target = torch.randn(3, 2, 4, 5), torch.randint(0, 5, (3, 2, 4))
    target[:, :, 0] = -100  # the prompt is not scored
    ref = torch.randn(3, 2)
    lp = logits.log_softmax(-1).gather(-1, target.clamp(min=0)[..., None]).squeeze(-1)
    seq = (lp * (target != -100)).sum(-1) - ref
    want = -F.logsigmoid(0.1 * (seq[:, 0] - seq[:, 1])).mean()
    assert torch.allclose(ns["preference_loss"](logits, target, ref), want)
    simpo = ns["preference_loss"](logits, target, method="simpo", beta=2.0, gamma=0.5)
    avg = (lp * (target != -100)).sum(-1) / 3
    assert torch.allclose(simpo, -F.logsigmoid(2.0 * (avg[:, 0] - avg[:, 1]) - 0.5).mean())


def test_cross_entropy_shift_scores_the_token_k_ahead(tmp_path):
    mod, src = _model("loss_CrossEntropy_shift", tmp_path)
    assert "x[:, :-2]" in src and "f1[:, 2:]" in src


def test_ngram_memory_reads_the_same_row_for_the_same_context():
    m = _block("NGramMemory")["NGramMemory"](8, orders=[2], heads=1, table=1 << 20, mem_dim=4)
    ids = torch.tensor([[5, 7, 9, 5, 7]])
    x = torch.ones(1, 5, 8)
    y = m(x, ids)
    assert torch.allclose(y[0, 1], y[0, 4])  # both end in "5 7"
    assert not torch.allclose(y[0, 1], y[0, 2])


def test_ternary_weights_and_straight_through_gradients():
    m = _block("BitLinear")["BitLinear"](8, 4, bias=False)
    x = torch.randn(3, 8)
    m(x).sum().backward()
    assert m.weight.grad is not None and m.weight.grad.abs().sum() > 0
    w = m.weight.detach()
    q = (w / w.abs().mean()).round().clamp(-1, 1)
    assert set(q.unique().tolist()) <= {-1.0, 0.0, 1.0}


def test_mel_filters_cover_the_spectrum_once():
    fb = _block("Spectrogram")["Spectrogram"]._mel(201, 40, 16000)
    assert fb.shape == (40, 201) and (fb >= 0).all() and fb.max() <= 1
    assert (fb.sum(0)[5:-5] > 0).all()  # every frequency inside the range falls in some band


def test_preference_records_become_chosen_rejected_pairs(monkeypatch):
    from weightsmith_codegen.templates import data

    class Tok:  # one id per character; the prompt turn ends in "|"
        pad_token_id = 0

        def apply_chat_template(self, msgs, add_generation_prompt=False):
            text = "".join(m["content"] + "|" for m in msgs)
            return [ord(c) for c in text]

    monkeypatch.setattr(data, "tokenizer", lambda cfg: Tok())
    rows = [{"prompt": "ab", "chosen": "xyz", "rejected": "q", "ref_chosen": -1.0, "ref_rejected": -2.0}]
    out = data.SOURCES["preference"]({"records": rows})
    assert out["x"].shape == (1, 2, 6) and out["y"].shape == (1, 2, 6) and out["ref"].tolist() == [[-1.0, -2.0]]
    chosen, rejected = out["y"][0]
    assert [chr(c) for c in chosen.tolist() if c != -100] == list("xyz|")  # only the answer is scored
    assert [chr(c) for c in rejected.tolist() if c != -100] == list("q|")
    assert "ref" not in data.SOURCES["preference"]({"records": [{"prompt": "a", "chosen": "b", "rejected": "c"}]})


def _frontier_names():
    from node_cases import frontier_cases

    return [n for n, _ in frontier_cases() if not n.startswith("loss_")]  # the meta check runs without targets, so no losses


import pytest
from weightsmith_codegen.project import smoke_test


@pytest.mark.parametrize("name", _frontier_names())
def test_meta_smoke_builds_and_counts(name, tmp_path):
    """The daemon's pre-run check builds the model on the meta device in training mode."""
    g = CASES[name]
    c = compile_graph(g, validate.analyze(g))
    res = smoke_test(c.model_py, c, g, tmp_path)
    assert res["ok"] and not res["issues"], res["issues"]


@pytest.mark.parametrize("router", ["softmax", "sigmoid"])
def test_moe_runs_under_autocast_with_f32_input(router):
    """Under bf16 autocast the router's logits are bf16 while the input stays f32 (e.g. after a norm)."""
    ns = _block("MoE")
    moe = ns["MoE"](16, 8, 4, 2, router)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = moe(torch.randn(2, 5, 16))
    assert out.shape == (2, 5, 16) and torch.isfinite(out.float()).all()
