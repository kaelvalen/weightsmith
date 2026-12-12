"""Recent architecture pieces: delta-rule and differential attention, latent (MLA) and windowed
attention, hashed n-gram and product-key memories, hyper-connections, short convolutions,
ternary linears, spectrograms, graph attention and two sequence losses.

Imported at the end of nodes_extra.py. Same contract: shape rules mirror
web/src/ir/rules_frontier.ts, and `weights` names match the generated nn.Module.
"""

from __future__ import annotations

from .nodes_more import _LOSS, _TARGET, _channels, _rank
from .registry import (
    IN,
    OUT,
    Ins,
    NodeType,
    Outs,
    Param,
    Params,
    Port,
    _float,
    _last_dim,
    _need,
    _rank_at_least,
    register,
)
from .shapes import (
    INT_DTYPES,
    ShapeError,
    SymbolEnv,
    TensorType,
    conv_transpose_out,
    fmt_shape,
)


def _seq(x: TensorType, dim: int, env: SymbolEnv, port: str = "in") -> None:
    _float(x, port)
    _rank(x, 3, port, env, "B×T×D")
    _last_dim(x, dim, port, env, "dim")


def _head_dim(p: Params) -> int:
    if p.get("head_dim"):
        return p["head_dim"]
    if p["dim"] % p["heads"]:
        raise ShapeError(f"dim={p['dim']} is not divisible by heads={p['heads']}", "in")
    return p["dim"] // p["heads"]


def _same_seq(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "in")
    _seq(x, p["dim"], env)
    return {"out": TensorType(list(x.shape), x.dtype)}


# ----------------------------------------------------------------- sequence

register(NodeType("ShortConv", "sequence", "Causal depthwise convolution over time, B×T×D → B×T×D: the short conv in Mamba and DeltaNet, "
                  "and the Canon layers that mix neighbouring tokens cheaply.", IN, OUT,
                  {"dim": Param(None, "int", required=True), "kernel": Param(4, "int"), "act": Param("none", "choice", choices=["none", "silu"]),
                   "bias": Param(False, "bool")},
                  _same_seq, lambda p: {"weight": p["dim"] * p["kernel"], **({"bias": p["dim"]} if p.get("bias") else {})}))


def _gdn_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "in")
    _seq(x, p["dim"], env)
    _head_dim(p)
    return {"out": TensorType(list(x.shape), x.dtype)}


def _gdn_weights(p: Params) -> dict[str, int]:
    d, h, hd = p["dim"], p["heads"], _head_dim(p)
    a = h if p.get("decay", "head") == "head" else h * hd
    return {"q_proj.weight": d * h * hd, "k_proj.weight": d * h * hd, "v_proj.weight": d * h * hd, "a_proj.weight": d * a,
            "b_proj.weight": d * h, "g_proj.weight": d * h * hd, "o_proj.weight": h * hd * d, "A_log": h, "dt_bias": a,
            "conv.weight": 3 * h * hd * p["conv"], "o_norm.weight": hd}


register(NodeType("GatedDeltaNet", "sequence", "Linear attention with the gated delta rule (Yang et al. 2025): a fixed-size state per head "
                  "that decays and is edited per token, O(T). The linear layer of Qwen3-Next; decay=channel is Kimi Delta Attention. Causal.",
                  IN, OUT,
                  {"dim": Param(None, "int", required=True), "heads": Param(4, "int"), "head_dim": Param(None, "int", doc="defaults to dim / heads"),
                   "conv": Param(4, "int", doc="Short causal conv on q, k, v"),
                   "decay": Param("head", "choice", choices=["head", "channel"], doc="One forget gate per head (Gated DeltaNet) or per key channel (KDA)")},
                  _gdn_infer, _gdn_weights,
                  lambda p: {k: (p["dim"], p["heads"] * _head_dim(p)) for k in ("q_proj", "k_proj", "v_proj")} | {"o_proj": (p["heads"] * _head_dim(p), p["dim"])},
                  lambda p: p["dim"]))


# ---------------------------------------------------------------- attention


def _mla_weights(p: Params) -> dict[str, int]:
    d, h, qr, kvr = p["dim"], p["heads"], p["q_lora_rank"], p["kv_lora_rank"]
    qk = p["qk_nope_dim"] + p["qk_rope_dim"]
    q = {"q_a_proj.weight": d * qr, "q_a_layernorm.weight": qr, "q_b_proj.weight": qr * h * qk} if qr else {"q_proj.weight": d * h * qk}
    return q | {"kv_a_proj_with_mqa.weight": d * (kvr + p["qk_rope_dim"]), "kv_a_layernorm.weight": kvr,
                "kv_b_proj.weight": kvr * h * (p["qk_nope_dim"] + p["v_head_dim"]), "o_proj.weight": h * p["v_head_dim"] * d}


def _mla_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "in")
    _seq(x, p["dim"], env)
    if p["qk_rope_dim"] % 2 or p["qk_rope_dim"] <= 0:
        raise ShapeError("qk_rope_dim must be even and positive", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("MLAttention", "attention", "Multi-head latent attention (DeepSeek-V2/V3, Kimi): keys and values come from one small "
                  "latent per token (kv_lora_rank), plus a shared RoPE key; the KV cache stores only that latent.", IN, OUT,
                  {"dim": Param(None, "int", required=True), "heads": Param(8, "int"),
                   "q_lora_rank": Param(0, "int", doc="Low-rank query (0 = full projection)"), "kv_lora_rank": Param(64, "int"),
                   "qk_nope_dim": Param(32, "int"), "qk_rope_dim": Param(16, "int"), "v_head_dim": Param(32, "int"),
                   "rope_theta": Param(10000.0, "float"), "causal": Param(False, "bool")},
                  _mla_infer, _mla_weights, out_features=lambda p: p["dim"]))


def _diff_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "in")
    _seq(x, p["dim"], env)
    if p["dim"] % (2 * p["heads"]):
        raise ShapeError(f"dim={p['dim']} must be divisible by 2·heads={2 * p['heads']}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


def _diff_weights(p: Params) -> dict[str, int]:
    d, hd = p["dim"], p["dim"] // p["heads"]
    return {f"{k}.weight": d * d for k in ("q_proj", "k_proj", "v_proj", "o_proj")} | {
        k: hd // 2 for k in ("lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2")} | {"subln.weight": hd}


register(NodeType("DiffAttention", "attention", "Differential attention (Ye et al. 2025): the difference of two softmax maps cancels "
                  "attention noise; λ is learned, starting from a depth-dependent value.", IN, OUT,
                  {"dim": Param(None, "int", required=True), "heads": Param(4, "int"), "causal": Param(False, "bool"),
                   "depth": Param(0, "int", doc="Layer index, sets λ_init = 0.8 − 0.6·exp(−0.3·depth)")},
                  _diff_infer, _diff_weights,
                  lambda p: {k: (p["dim"], p["dim"]) for k in ("q_proj", "k_proj", "v_proj", "o_proj")}, lambda p: p["dim"]))


def _win_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "in")
    _float(x, "in")
    _rank(x, 4, "in", env, "B×H×W×C (channels last)")
    _last_dim(x, p["dim"], "in", env, "dim")
    w = p["window"]
    for d in env.resolve_shape(x.shape[1:3]):
        if isinstance(d, int) and d % w:
            raise ShapeError(f"spatial size {d} is not divisible by window={w}", "in")
    if not 0 <= p["shift"] < w:
        raise ShapeError(f"shift={p['shift']} must be in 0..window-1", "in")
    if p["dim"] % p["heads"]:
        raise ShapeError(f"dim={p['dim']} is not divisible by heads={p['heads']}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("WindowAttention", "attention", "Swin attention inside non-overlapping windows of a B×H×W×C map, with a learned "
                  "relative position bias; shift > 0 offsets the windows (use window/2 every other block).", IN, OUT,
                  {"dim": Param(None, "int", required=True), "heads": Param(4, "int"), "window": Param(7, "int"), "shift": Param(0, "int")},
                  _win_infer,
                  lambda p: {"qkv.weight": 3 * p["dim"] ** 2, "qkv.bias": 3 * p["dim"], "proj.weight": p["dim"] ** 2, "proj.bias": p["dim"],
                             "relative_position_bias_table": (2 * p["window"] - 1) ** 2 * p["heads"]},
                  lambda p: {"qkv": (p["dim"], 3 * p["dim"]), "proj": (p["dim"], p["dim"])}, lambda p: p["dim"]))


# ------------------------------------------------------------------- memory


def _orders(p: Params) -> list[int]:
    o = p["orders"]
    if not (isinstance(o, list) and o and all(isinstance(n, int) and n >= 1 for n in o)):
        raise ShapeError("orders must be a list of n-gram lengths, e.g. [2, 3]", "ids")
    return o


def _ngram_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x, ids = _need(ins, "in"), _need(ins, "ids")
    _seq(x, p["dim"], env)
    if ids.dtype not in INT_DTYPES:
        raise ShapeError(f"ids must be token ids (i64), got {ids.dtype}", "ids")
    env.unify_shapes(ids.shape, x.shape[:2], "ids", "ids vs in[:2] ")
    _orders(p)
    return {"out": TensorType(list(x.shape), x.dtype)}


def _ngram_weights(p: Params) -> dict[str, int]:
    n = len(_orders(p)) * p["heads"]
    return {"tables.weight": n * p["table"] * p["mem_dim"], "k_proj.weight": n * p["mem_dim"] * p["dim"], "v_proj.weight": n * p["mem_dim"] * p["dim"]}


register(NodeType("NGramMemory", "memory", "Conditional memory (DeepSeek Engram): the last n tokens are hashed into large embedding "
                  "tables, an O(1) lookup, and the result is gated by the hidden state. Output is the memory branch; add it to the stream.",
                  [Port("in", doc="Hidden state B×T×D, decides how much memory to let in"), Port("ids", doc="Token ids B×T")], OUT,
                  {"dim": Param(None, "int", required=True), "orders": Param([2, 3], "json", doc="n-gram lengths to look up"),
                   "heads": Param(4, "int", doc="Hash functions per order (fewer collisions)"), "table": Param(4096, "int", doc="Rows per hash table"),
                   "mem_dim": Param(32, "int", doc="Width of one table row")},
                  _ngram_infer, _ngram_weights, out_features=lambda p: p["dim"]))


def _pkm_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "in")
    _float(x, "in")
    _rank_at_least(x, 2, "in", env)
    _last_dim(x, p["dim"], "in", env, "dim")
    if p["key_dim"] % 2:
        raise ShapeError("key_dim must be even (it splits into two sub-keys)", "in")
    if not 1 <= p["topk"] <= p["keys"]:
        raise ShapeError(f"topk={p['topk']} must be in 1..keys={p['keys']}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("ProductKeyMemory", "memory", "Product-key memory (Lample et al. 2019): keys² value slots searched through two "
                  "half-size key sets, top-k slots mixed by softmax. A large, sparsely read feed-forward replacement.", IN, OUT,
                  {"dim": Param(None, "int", required=True), "keys": Param(64, "int", doc="Sub-keys per half; keys² slots"),
                   "key_dim": Param(64, "int"), "topk": Param(8, "int"), "heads": Param(1, "int")},
                  _pkm_infer,
                  lambda p: {"query.weight": p["dim"] * p["heads"] * p["key_dim"], "keys": p["heads"] * p["keys"] * p["key_dim"],
                             "values.weight": p["keys"] ** 2 * p["dim"]},
                  lambda p: {"query": (p["dim"], p["heads"] * p["key_dim"])}, lambda p: p["dim"]))


# ---------------------------------------------------------------- structure


def _expand_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "in")
    _rank_at_least(x, 2, "in", env)
    return {"out": TensorType([*x.shape[:-1], p["streams"], x.shape[-1]], x.dtype)}


def _stream(s: TensorType, p: Params, env: SymbolEnv, port: str) -> None:
    _float(s, port)
    _rank_at_least(s, 3, port, env)
    _last_dim(s, p["dim"], port, env, "dim")
    if not env.unify(s.shape[-2], p["streams"]):
        raise ShapeError(f"expects …×streams×dim with streams={p['streams']}, got {fmt_shape(env.resolve_shape(s.shape))}", port)


def _read_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    s = _need(ins, "in")
    _stream(s, p, env, "in")
    return {"out": TensorType([*s.shape[:-2], s.shape[-1]], s.dtype)}


def _write_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    s, b = _need(ins, "stream"), _need(ins, "branch")
    _stream(s, p, env, "stream")
    env.unify_shapes(b.shape, [*s.shape[:-2], s.shape[-1]], "branch", "branch vs stream without its streams dim ")
    return {"out": TensorType(list(s.shape), s.dtype)}


_HC = {"dim": Param(None, "int", required=True), "streams": Param(4, "int")}
register(NodeType("HyperExpand", "structure", "Hyper-connections: widen the residual stream to n copies, …×D → …×n×D. "
                  "Read and write it with HyperRead / HyperWrite; collapse it at the end with Reduce (sum over the streams dim).",
                  IN, OUT, {"streams": Param(4, "int")}, _expand_infer))
register(NodeType("HyperRead", "structure", "Hyper-connections: the layer input, a learned input-dependent mix of the n streams "
                  "(mHC, DeepSeek-V4: weights in (0, 1) through a sigmoid), …×n×D → …×D.", IN, OUT, dict(_HC), _read_infer,
                  lambda p: {"proj.weight": p["streams"] * p["dim"] * p["streams"], "bias": p["streams"], "alpha": 1}))
register(NodeType("HyperWrite", "structure", "Hyper-connections: mixes the n streams with a doubly stochastic matrix (Sinkhorn, so the "
                  "signal neither grows nor fades with depth) and adds the layer output to each stream with a learned weight.",
                  [Port("stream", doc="The widened residual stream …×n×D"), Port("branch", doc="The layer's output …×D")], OUT, dict(_HC), _write_infer,
                  lambda p: {"res_proj.weight": p["streams"] * p["dim"] * p["streams"] ** 2, "res_bias": p["streams"] ** 2,
                             "post_proj.weight": p["streams"] * p["dim"] * p["streams"], "post_bias": p["streams"], "alpha_res": 1, "alpha_post": 1}))


# --------------------------------------------------------------------- norm


def _ln2d_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "in")
    _float(x, "in")
    _rank(x, 4, "in", env, "B×C×H×W")
    _channels(x, p["channels"], env, "channels")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("LayerNorm2d", "norm", "LayerNorm over the channels of a B×C×H×W map at each position (ConvNeXt).", IN, OUT,
                  {"channels": Param(None, "int", required=True), "eps": Param(1e-6, "float")}, _ln2d_infer,
                  lambda p: {"weight": p["channels"], "bias": p["channels"]}))


def _film_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x, c = _need(ins, "in"), _need(ins, "cond")
    _float(x, "in")
    _float(c, "cond")
    _rank(c, 2, "cond", env, "B×C")
    _last_dim(c, p["cond_dim"], "cond", env, "cond_dim")
    if p["axis"] == "last":
        _rank_at_least(x, 2, "in", env)
        _last_dim(x, p["dim"], "in", env, "dim")
    else:
        _rank_at_least(x, 3, "in", env)
        _channels(x, p["dim"], env, "dim")
    if not env.unify(x.shape[0], c.shape[0]):
        raise ShapeError("batch of cond differs from input", "cond")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("FiLM", "norm", "Feature-wise linear modulation (Perez et al. 2018): x · (1 + γ) + β with γ, β projected from a "
                  "condition vector; starts as identity.", [Port("in"), Port("cond", doc="Condition B×C")], OUT,
                  {"dim": Param(None, "int", required=True), "cond_dim": Param(None, "int", required=True),
                   "axis": Param("last", "choice", choices=["last", "channel"], doc="Modulate the last dim (tokens) or dim 1 (B×C×… maps)")},
                  _film_infer, lambda p: {"proj.weight": p["cond_dim"] * 2 * p["dim"], "proj.bias": 2 * p["dim"]}))


# ------------------------------------------------------------------- layers


def _bitlinear_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "in")
    _float(x, "in")
    _last_dim(x, p["in"], "in", env, "in")
    return {"out": TensorType([*x.shape[:-1], p["out"]], x.dtype)}


register(NodeType("BitLinear", "layers", "Ternary linear layer (BitNet b1.58): weights quantised to {−1, 0, +1}·scale and activations "
                  "to 8 bits in the forward pass, full-precision gradients through a straight-through estimator.", IN, OUT,
                  {"in": Param(None, "int", required=True), "out": Param(None, "int", required=True), "bias": Param(False, "bool")},
                  _bitlinear_infer, lambda p: {"weight": p["in"] * p["out"], **({"bias": p["out"]} if p.get("bias") else {})},
                  out_features=lambda p: p["out"]))


def _topk_act_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "in")
    _float(x, "in")
    _rank_at_least(x, 1, "in", env)
    last = env.resolve(x.shape[-1])
    if p["k"] < 1 or (isinstance(last, int) and p["k"] > last):
        raise ShapeError(f"k={p['k']} must be in 1..{last}", "in")
    return {"out": TensorType(list(x.shape), x.dtype)}


register(NodeType("KeepTopK", "activation", "Keeps the k largest values of the last dim and zeros the rest (TopK sparse autoencoders).",
                  IN, OUT, {"k": Param(32, "int")}, _topk_act_infer))


# -------------------------------------------------------------- convolution


def _convT(nd: int):
    layout = {1: "B×C×L", 3: "B×C×D×H×W"}[nd]

    def infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
        x = _need(ins, "in")
        _float(x, "in")
        _rank(x, nd + 2, "in", env, layout)
        _channels(x, p["in_channels"], env)
        sp = [conv_transpose_out(env.resolve(d), p["kernel_size"], p["stride"], p["padding"], p["output_padding"]) for d in x.shape[2:]]
        return {"out": TensorType([x.shape[0], p["out_channels"], *sp], x.dtype)}

    return infer


for _nd in (1, 3):
    register(NodeType(f"ConvTranspose{_nd}d", "convolution", f"Transposed {_nd}D convolution (learned upsampling).", IN, OUT,
                      {"in_channels": Param(None, "int", required=True), "out_channels": Param(None, "int", required=True),
                       "kernel_size": Param(2, "int"), "stride": Param(2, "int"), "padding": Param(0, "int"), "output_padding": Param(0, "int"),
                       "bias": Param(True, "bool")},
                      _convT(_nd),
                      lambda p, nd=_nd: {"weight": p["in_channels"] * p["out_channels"] * p["kernel_size"] ** nd,
                                         **({"bias": p["out_channels"]} if p.get("bias", True) else {})}))


# -------------------------------------------------------------------- audio


def _spec_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "in")
    _float(x, "in")
    _rank(x, 2, "in", env, "B×L (waveform)")
    length = env.resolve(x.shape[1])
    frames = length // p["hop"] + 1 if isinstance(length, int) else f"{length}//{p['hop']}+1"
    feats = p["mels"] or p["n_fft"] // 2 + 1
    return {"out": TensorType([x.shape[0], feats, frames], x.dtype)}


register(NodeType("Spectrogram", "audio", "Waveform B×L → power spectrogram B×F×frames (STFT, Hann window, centred), on a mel scale "
                  "when mels > 0, log-compressed when log is on.", IN, OUT,
                  {"n_fft": Param(400, "int"), "hop": Param(160, "int"), "mels": Param(80, "int", doc="Mel bands (0 = linear frequencies, n_fft/2 + 1)"),
                   "sample_rate": Param(16000, "int"), "log": Param(True, "bool")},
                  _spec_infer))


# -------------------------------------------------------------------- graph


def _graph_ins(p: Params, ins: Ins, env: SymbolEnv) -> TensorType:
    x, a = _need(ins, "x"), _need(ins, "adj")
    _float(x, "x")
    _rank(x, 3, "x", env, "B×N×F")
    _last_dim(x, p["in"], "x", env, "in")
    _rank(a, 3, "adj", env, "B×N×N")
    n = x.shape[1]
    if not env.unify(a.shape[0], x.shape[0]) or not env.unify(a.shape[1], n) or not env.unify(a.shape[2], n):
        raise ShapeError(f"adj must be B×N×N for x {fmt_shape(env.resolve_shape(x.shape))}, got {fmt_shape(env.resolve_shape(a.shape))}", "adj")
    return x


def _gat_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _graph_ins(p, ins, env)
    return {"out": TensorType([x.shape[0], x.shape[1], p["heads"] * p["out"] if p["concat"] else p["out"]], x.dtype)}


def _gin_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _graph_ins(p, ins, env)
    return {"out": TensorType([x.shape[0], x.shape[1], p["out"]], x.dtype)}


_GPORTS = [Port("x", doc="Node features B×N×F"), Port("adj", doc="Adjacency B×N×N (0/1)")]
register(NodeType("GAT", "graph", "Graph attention (Veličković et al. 2018): each node attends over its neighbours (and itself), "
                  "several heads concatenated or averaged.", _GPORTS, OUT,
                  {"in": Param(None, "int", required=True), "out": Param(None, "int", required=True), "heads": Param(4, "int"),
                   "concat": Param(True, "bool", doc="Concatenate heads (else average them)")},
                  _gat_infer,
                  lambda p: {"lin.weight": p["in"] * p["heads"] * p["out"], "att_src": p["heads"] * p["out"], "att_dst": p["heads"] * p["out"],
                             "bias": p["heads"] * p["out"] if p["concat"] else p["out"]}))
register(NodeType("GIN", "graph", "Graph isomorphism network layer (Xu et al. 2019): MLP((1 + ε)·x + Σ neighbours), as expressive "
                  "as the Weisfeiler-Lehman test.", _GPORTS, OUT,
                  {"in": Param(None, "int", required=True), "out": Param(None, "int", required=True), "hidden": Param(None, "int", doc="defaults to out")},
                  _gin_infer,
                  lambda p: {"fc1.weight": p["in"] * (p.get("hidden") or p["out"]), "fc1.bias": p.get("hidden") or p["out"],
                             "fc2.weight": (p.get("hidden") or p["out"]) * p["out"], "fc2.bias": p["out"], "eps": 1}))


# --------------------------------------------------------------------- loss


def _ctc_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "logits")
    _float(x, "logits")
    _rank(x, 3, "logits", env, "B×T×C")
    t = ins.get("target")
    if t is not None:
        if t.dtype not in INT_DTYPES:
            raise ShapeError(f"target must be label ids (i64), got {t.dtype}", "target")
        _rank(t, 2, "target", env, "B×S (padded)")
        if not env.unify(t.shape[0], x.shape[0]):
            raise ShapeError("batch of target differs from logits", "target")
    return {"loss": TensorType([], "f32")}


_OPT_T = Port("target", optional=True, doc="Unconnected: dataset field y")
register(NodeType("CTC", "loss", "Connectionist temporal classification (speech, handwriting): aligns a B×T×C frame sequence with a "
                  "shorter label sequence without per-frame labels. Labels are padded with pad; blank is a class of its own.",
                  [Port("logits"), _OPT_T], [Port("loss")],
                  {**_LOSS, **_TARGET, "blank": Param(0, "int"), "pad": Param(-100, "int", doc="Padding value in target")}, _ctc_infer, loss=True))


def _pref_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = _need(ins, "logits")
    _float(x, "logits")
    _rank(x, 4, "logits", env, "B×2×T×V (chosen, rejected)")
    if not env.unify(x.shape[1], 2):
        raise ShapeError(f"dim 1 must hold the pair (2), got {env.resolve(x.shape[1])}", "logits")
    t = ins.get("target")
    if t is not None:
        if t.dtype not in INT_DTYPES:
            raise ShapeError(f"target must be token ids (i64), got {t.dtype}", "target")
        env.unify_shapes(t.shape, x.shape[:3], "target", "target vs logits[:-1] ")
    r = ins.get("ref")
    if r is not None:
        env.unify_shapes(r.shape, x.shape[:2], "ref", "ref vs B×2 ")
    return {"loss": TensorType([], "f32")}


register(NodeType("PreferenceLoss", "loss", "Preference optimisation on (chosen, rejected) pairs: DPO (Rafailov et al. 2023), IPO, or "
                  "reference-free SimPO (length-normalised, margin γ). Positions with ignore_index (the prompt, padding) are not scored.",
                  [Port("logits", doc="B×2×T×V, chosen first"), _OPT_T,
                   Port("ref", optional=True, doc="Reference model log-probabilities of each sequence, B×2 (DPO, IPO; unconnected: reference-free)")], [Port("loss")],
                  {**_LOSS, **_TARGET, "method": Param("dpo", "choice", choices=["dpo", "ipo", "simpo"]),
                   "beta": Param(0.1, "float", doc="DPO ~0.1, SimPO ~2"), "gamma": Param(0.5, "float", doc="SimPO target margin"),
                   "ignore_index": Param(-100, "int")}, _pref_infer, loss=True))
