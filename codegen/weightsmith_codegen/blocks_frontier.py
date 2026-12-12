"""Generated building blocks for the node types in core/weightsmith_core/nodes_frontier.py.

Plain PyTorch, no kernels: each class is meant to be read. Parameter names match the
registry's `weights`, so the analyzer's counts equal what PyTorch builds.
"""

SHORT_CONV = '''
class ShortConv(nn.Conv1d):
    """Causal depthwise convolution over time on B×T×D: each channel sees itself and the kernel - 1 tokens before."""

    def __init__(self, dim: int, kernel: int = 4, act: str = "none", bias: bool = False):
        super().__init__(dim, dim, kernel, groups=dim, padding=kernel - 1, bias=bias)
        self.act = act

    def forward(self, x):
        y = super().forward(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        return F.silu(y) if self.act == "silu" else y
'''

GATED_DELTANET = '''
class GatedDeltaNet(nn.Module):
    """Gated delta rule (Yang et al. 2025), per head a hd×hd state S read by the query:

        S_t = α_t ⊙ S_{t-1} + β_t · k_t (v_t − α_t ⊙ S_{t-1} · k_t)ᵀ,   o_t = S_tᵀ q_t

    α_t forgets (one per head, or per key channel for Kimi Delta Attention), β_t sets how far the
    stored value for k_t moves toward v_t. q and k are L2-normalised; the output is RMS-normed and
    gated by silu(x·W_g). Causal.
    """

    def __init__(self, dim: int, heads: int = 4, head_dim: int | None = None, conv: int = 4, decay: str = "head"):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim or dim // heads
        inner = heads * self.head_dim
        n_decay = heads if decay == "head" else inner
        self.q_proj = nn.Linear(dim, inner, bias=False)
        self.k_proj = nn.Linear(dim, inner, bias=False)
        self.v_proj = nn.Linear(dim, inner, bias=False)
        self.a_proj = nn.Linear(dim, n_decay, bias=False)
        self.b_proj = nn.Linear(dim, heads, bias=False)
        self.g_proj = nn.Linear(dim, inner, bias=False)
        self.o_proj = nn.Linear(inner, dim, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.empty(heads).uniform_(1, 16)))
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(torch.empty(n_decay).uniform_(1e-3, 0.1))))  # softplus⁻¹
        self.conv = nn.Conv1d(3 * inner, 3 * inner, conv, groups=3 * inner, padding=conv - 1, bias=False)
        self.o_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

    def forward(self, x):
        B, T, _ = x.shape
        H, hd = self.heads, self.head_dim
        qkv = torch.cat([self.q_proj(x), self.k_proj(x), self.v_proj(x)], -1)
        qkv = F.silu(self.conv(qkv.transpose(1, 2))[..., :T].transpose(1, 2))
        q, k, v = (t.reshape(B, T, H, hd).float() for t in qkv.chunk(3, -1))
        q, k = F.normalize(q, dim=-1) * hd**-0.5, F.normalize(k, dim=-1)
        beta = torch.sigmoid(self.b_proj(x)).float()
        a = (self.a_proj(x) + self.dt_bias).float()  # B×T×H, or B×T×H·hd per key channel
        log_decay = -self.A_log.exp().repeat_interleave(a.shape[-1] // H) * F.softplus(a)
        decay = log_decay.exp().view(B, T, H, -1, 1)  # broadcasts over hd keys (or is one per key)
        S = x.new_zeros(B, H, hd, hd, dtype=torch.float32)
        out = []
        # shortcut: a step per token, O(T) Python iterations; use a chunked (WY) form or fla kernels for long sequences
        for t in range(T):
            S = S * decay[:, t]
            kt = k[:, t]
            err = v[:, t] - torch.einsum("bhk,bhkv->bhv", kt, S)
            S = S + torch.einsum("bhk,bhv->bhkv", kt, beta[:, t, :, None] * err)
            out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
        o = self.o_norm(torch.stack(out, 1).to(x.dtype)) * F.silu(self.g_proj(x)).view(B, T, H, hd)
        return self.o_proj(o.reshape(B, T, H * hd))
'''

MLA = '''
class MLAttention(nn.Module):
    """Multi-head latent attention (DeepSeek-V2). Keys and values are decompressed from a latent of
    kv_lora_rank per token; position goes through a separate RoPE part shared by all heads.
    Names follow the Hugging Face DeepSeek checkpoints (RoPE here is rotate-half)."""

    def __init__(self, dim: int, heads: int = 8, q_lora_rank: int = 0, kv_lora_rank: int = 64, qk_nope_dim: int = 32,
                 qk_rope_dim: int = 16, v_head_dim: int = 32, rope_theta: float = 10000.0, causal: bool = False):
        super().__init__()
        self.heads, self.nope, self.rope, self.v_dim, self.kv_rank, self.causal = heads, qk_nope_dim, qk_rope_dim, v_head_dim, kv_lora_rank, causal
        qk = qk_nope_dim + qk_rope_dim
        if q_lora_rank:
            self.q_a_proj = nn.Linear(dim, q_lora_rank, bias=False)
            self.q_a_layernorm = nn.RMSNorm(q_lora_rank, eps=1e-6)
            self.q_b_proj = nn.Linear(q_lora_rank, heads * qk, bias=False)
        else:
            self.q_proj = nn.Linear(dim, heads * qk, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(dim, kv_lora_rank + qk_rope_dim, bias=False)
        self.kv_a_layernorm = nn.RMSNorm(kv_lora_rank, eps=1e-6)
        self.kv_b_proj = nn.Linear(kv_lora_rank, heads * (qk_nope_dim + v_head_dim), bias=False)
        self.o_proj = nn.Linear(heads * v_head_dim, dim, bias=False)
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, qk_rope_dim, 2, dtype=torch.float32) / qk_rope_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rotate(self, x, T):
        angles = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), self.inv_freq)
        angles = torch.cat([angles, angles], -1)
        x1, x2 = x.chunk(2, -1)
        return x * angles.cos().to(x.dtype) + torch.cat([-x2, x1], -1) * angles.sin().to(x.dtype)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x))) if hasattr(self, "q_a_proj") else self.q_proj(x)
        q_nope, q_pe = q.view(B, T, self.heads, -1).transpose(1, 2).split([self.nope, self.rope], -1)
        latent, k_pe = self.kv_a_proj_with_mqa(x).split([self.kv_rank, self.rope], -1)
        kv = self.kv_b_proj(self.kv_a_layernorm(latent)).view(B, T, self.heads, -1).transpose(1, 2)
        k_nope, v = kv.split([self.nope, self.v_dim], -1)
        k_pe = self._rotate(k_pe.unsqueeze(1), T).expand(-1, self.heads, -1, -1)
        q = torch.cat([q_nope, self._rotate(q_pe, T)], -1)
        k = torch.cat([k_nope, k_pe], -1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, self.heads * self.v_dim))
'''

DIFF_ATTENTION = '''
class DiffAttention(nn.Module):
    """Differential attention (Ye et al. 2025): softmax(Q₁K₁ᵀ) − λ·softmax(Q₂K₂ᵀ), per head, then a
    per-head RMSNorm scaled by 1 − λ_init."""

    def __init__(self, dim: int, heads: int = 4, causal: bool = False, depth: int = 0):
        super().__init__()
        self.heads, self.causal = heads, causal
        self.head_dim = dim // heads  # two half-width query/key pairs per head
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * depth)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        half = self.head_dim // 2
        self.lambda_q1, self.lambda_k1, self.lambda_q2, self.lambda_k2 = (nn.Parameter(torch.randn(half) * 0.1) for _ in range(4))
        self.subln = nn.RMSNorm(self.head_dim, eps=1e-5)

    def forward(self, x):
        B, T, D = x.shape
        H, hd = self.heads, self.head_dim
        q = self.q_proj(x).view(B, T, 2 * H, hd // 2).transpose(1, 2)
        k = self.k_proj(x).view(B, T, 2 * H, hd // 2).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, hd).transpose(1, 2)
        s = q @ k.transpose(-2, -1) * (hd // 2) ** -0.5
        if self.causal:
            s = s.masked_fill(torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
        a = s.softmax(-1).view(B, H, 2, T, T)
        lam = torch.exp((self.lambda_q1 * self.lambda_k1).sum()) - torch.exp((self.lambda_q2 * self.lambda_k2).sum()) + self.lambda_init
        y = self.subln((a[:, :, 0] - lam * a[:, :, 1]) @ v) * (1 - self.lambda_init)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, D))
'''

WINDOW_ATTENTION = '''
class WindowAttention(nn.Module):
    """Swin attention on B×H×W×C: self-attention inside window×window patches with a learned relative
    position bias. shift > 0 rolls the map first and masks pairs that the roll brought together."""

    def __init__(self, dim: int, heads: int = 4, window: int = 7, shift: int = 0):
        super().__init__()
        self.heads, self.window, self.shift = heads, window, shift
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.relative_position_bias_table = nn.Parameter(torch.randn((2 * window - 1) ** 2, heads) * 0.02)
        c = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")).flatten(1)
        rel = (c[:, :, None] - c[:, None, :]).permute(1, 2, 0) + window - 1
        self.register_buffer("rel_index", rel[..., 0] * (2 * window - 1) + rel[..., 1], persistent=False)

    def _windows(self, x):
        B, H, W, C = x.shape
        w = self.window
        return x.view(B, H // w, w, W // w, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B, -1, w * w, C)

    def forward(self, x):
        B, H, W, C = x.shape
        w, s = self.window, self.shift
        if s:
            x = torch.roll(x, (-s, -s), (1, 2))
        win = self._windows(x)  # B × windows × w² × C
        n = win.shape[1]
        q, k, v = self.qkv(win).view(B, n, w * w, 3, self.heads, C // self.heads).permute(3, 0, 1, 4, 2, 5)
        mask = self.relative_position_bias_table[self.rel_index].permute(2, 0, 1).to(x.dtype)  # heads × w² × w²
        if s:  # label the regions the roll stitched together; attention stays within a region
            region = torch.zeros(1, H, W, 1, device=x.device)
            for i, hs in enumerate((slice(0, -w), slice(-w, -s), slice(-s, None))):
                for j, ws in enumerate((slice(0, -w), slice(-w, -s), slice(-s, None))):
                    region[:, hs, ws] = 3 * i + j
            r = self._windows(region).squeeze(-1)[0]  # windows × w²
            mask = mask + torch.zeros(n, 1, w * w, w * w, dtype=x.dtype, device=x.device).masked_fill((r[:, None, :, None] != r[:, None, None, :]), -100.0)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(2, 3).reshape(B, H // w, W // w, w, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, C)
        y = self.proj(y)
        return torch.roll(y, (s, s), (1, 2)) if s else y
'''

NGRAM_MEMORY = '''
class NGramMemory(nn.Module):
    """Hashed n-gram memory (DeepSeek Engram). For every order n and hash head, the ids of the last n
    tokens are hashed (multiply-XOR) into a row of an embedding table; the rows are concatenated,
    projected to keys and values, and a gate from the hidden state decides how much value to let in.

    shortcut: no tokenizer-level id canonicalisation and no table offloading; add them for vocabularies
    where many ids spell the same word, or tables larger than GPU memory.
    """

    def __init__(self, dim: int, orders: list = (2, 3), heads: int = 4, table: int = 4096, mem_dim: int = 32):
        super().__init__()
        self.orders, self.heads, self.table = list(orders), heads, table
        n = len(self.orders) * heads
        self.tables = nn.Embedding(n * table, mem_dim)
        self.k_proj = nn.Linear(n * mem_dim, dim, bias=False)
        self.v_proj = nn.Linear(n * mem_dim, dim, bias=False)
        g = torch.Generator().manual_seed(0)
        self.register_buffer("mult", torch.randint(1, 2**30, (n, max(self.orders)), generator=g) * 2 + 1, persistent=False)

    def forward(self, x, ids):
        T = ids.shape[1]
        rows, j = [], 0
        for n in self.orders:
            back = [F.pad(ids, (i, 0))[:, :T] for i in range(n)]  # the token i steps back (0 before the start)
            for _ in range(self.heads):
                key = torch.zeros_like(ids)
                for i, tok in enumerate(back):
                    key = key ^ (tok * self.mult[j, i])
                rows.append(self.tables(key % self.table + j * self.table))
                j += 1
        e = torch.cat(rows, -1).to(x.dtype)
        k, v = self.k_proj(e), self.v_proj(e)
        d = x.shape[-1]
        gate = torch.sigmoid((F.rms_norm(x, (d,)) * F.rms_norm(k, (d,))).sum(-1, keepdim=True) / d**0.5)
        return gate * v
'''

PRODUCT_KEY_MEMORY = '''
class ProductKeyMemory(nn.Module):
    """Product-key memory (Lample et al. 2019): the query splits in two halves, each scored against its
    own `keys` sub-keys; the top-k of each combine into k² candidate slots out of keys², and the best
    k slots' values are mixed by a softmax over their scores. Heads add up."""

    def __init__(self, dim: int, keys: int = 64, key_dim: int = 64, topk: int = 8, heads: int = 1):
        super().__init__()
        self.n, self.topk, self.heads, self.key_dim = keys, topk, heads, key_dim
        self.query = nn.Linear(dim, heads * key_dim, bias=False)
        self.keys = nn.Parameter(torch.randn(heads, 2, keys, key_dim // 2) * key_dim**-0.5)
        self.values = nn.EmbeddingBag(keys * keys, dim, mode="sum")
        nn.init.normal_(self.values.weight, std=dim**-0.5)

    def forward(self, x):
        shape = x.shape
        q = self.query(x.reshape(-1, shape[-1])).view(-1, self.heads, 2, self.key_dim // 2)
        s1 = torch.einsum("nhd,hkd->nhk", q[:, :, 0], self.keys[:, 0])
        s2 = torch.einsum("nhd,hkd->nhk", q[:, :, 1], self.keys[:, 1])
        v1, i1 = s1.topk(self.topk, -1)
        v2, i2 = s2.topk(self.topk, -1)
        scores = (v1[..., :, None] + v2[..., None, :]).flatten(-2)
        slots = (i1[..., :, None] * self.n + i2[..., None, :]).flatten(-2)
        best, pick = scores.topk(self.topk, -1)
        slots = slots.gather(-1, pick)
        w = best.softmax(-1).to(self.values.weight.dtype)
        out = self.values(slots.reshape(-1, self.topk), per_sample_weights=w.reshape(-1, self.topk))
        return out.view(-1, self.heads, shape[-1]).sum(1).view(shape).to(x.dtype)
'''

HYPER = '''
class HyperRead(nn.Module):
    """Hyper-connections, read side (mHC): a layer's input is a weighted sum of the n streams, the
    weights sigmoid(α·norm(streams)·W + b), starting at the mean."""

    def __init__(self, dim: int, streams: int = 4):
        super().__init__()
        self.proj = nn.Linear(streams * dim, streams, bias=False)
        nn.init.zeros_(self.proj.weight)
        self.bias = nn.Parameter(torch.full((streams,), -math.log(streams - 1) if streams > 1 else 10.0))
        self.alpha = nn.Parameter(torch.full((1,), 0.01))

    def forward(self, s):
        flat = F.rms_norm(s.flatten(-2), (s.shape[-2] * s.shape[-1],))
        w = torch.sigmoid(self.alpha * self.proj(flat) + self.bias)
        return (w[..., None] * s).sum(-2)


class HyperWrite(nn.Module):
    """Hyper-connections, write side (mHC): streams mix through a doubly stochastic n×n matrix (Sinkhorn
    on exp of the logits, so mixing preserves the signal's scale through depth), then each stream adds
    the layer output times a weight in (0, 2). Starts as n plain residual streams."""

    def __init__(self, dim: int, streams: int = 4, sinkhorn: int = 20):
        super().__init__()
        self.n, self.iters = streams, sinkhorn
        self.res_proj = nn.Linear(streams * dim, streams * streams, bias=False)
        self.post_proj = nn.Linear(streams * dim, streams, bias=False)
        nn.init.zeros_(self.res_proj.weight)
        nn.init.zeros_(self.post_proj.weight)
        self.res_bias = nn.Parameter((torch.eye(streams) * 8.0 - 8.0).flatten())  # ≈ identity after Sinkhorn
        self.post_bias = nn.Parameter(torch.zeros(streams))
        self.alpha_res = nn.Parameter(torch.full((1,), 0.01))
        self.alpha_post = nn.Parameter(torch.full((1,), 0.01))

    def forward(self, s, branch):
        flat = F.rms_norm(s.flatten(-2), (s.shape[-2] * s.shape[-1],))
        logits = (self.alpha_res * self.res_proj(flat) + self.res_bias).float().view(*s.shape[:-2], self.n, self.n)
        m = (logits - logits.amax((-2, -1), keepdim=True)).exp()
        for _ in range(self.iters):
            m = m / m.sum(-1, keepdim=True)
            m = m / m.sum(-2, keepdim=True)
        post = 2 * torch.sigmoid(self.alpha_post * self.post_proj(flat) + self.post_bias)
        return m.to(s.dtype) @ s + post[..., None] * branch.unsqueeze(-2)
'''

LAYER_NORM_2D = '''
class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channels of B×C×H×W, at every position (ConvNeXt)."""

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
'''

FILM = '''
class FiLM(nn.Module):
    """x · (1 + γ) + β, γ and β projected from a condition B×C; zero-initialised, so it starts as identity."""

    def __init__(self, dim: int, cond_dim: int, axis: str = "last"):
        super().__init__()
        self.axis = axis
        self.proj = nn.Linear(cond_dim, 2 * dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, cond):
        gamma, beta = self.proj(cond).chunk(2, -1)
        if self.axis == "last":
            view = (cond.shape[0],) + (1,) * (x.dim() - 2) + (x.shape[-1],)
        else:  # channels at dim 1
            view = (cond.shape[0], x.shape[1]) + (1,) * (x.dim() - 2)
        return x * (1 + gamma.view(view)) + beta.view(view)
'''

BIT_LINEAR = '''
class BitLinear(nn.Linear):
    """BitNet b1.58: weights rounded to {−1, 0, +1} times their mean magnitude, activations to int8 per
    token, both through a straight-through estimator so the full-precision weights still train."""

    def forward(self, x):
        w = self.weight
        scale = w.abs().mean().clamp(min=1e-5)
        wq = w + ((w / scale).round().clamp(-1, 1) * scale - w).detach()
        xs = 127 / x.abs().amax(-1, keepdim=True).clamp(min=1e-5)
        xq = x + ((x * xs).round().clamp(-128, 127) / xs - x).detach()
        return F.linear(xq, wq, self.bias)
'''

SPECTROGRAM = '''
class Spectrogram(nn.Module):
    """Power spectrogram of a B×L waveform (centred STFT, Hann window) → B×F×frames, F = mels (HTK mel
    filters) or n_fft/2 + 1, log(·+1e-6) when log is on."""

    def __init__(self, n_fft: int = 400, hop: int = 160, mels: int = 80, sample_rate: int = 16000, log: bool = True):
        super().__init__()
        self.n_fft, self.hop, self.log = n_fft, hop, log
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.register_buffer("fb", self._mel(n_fft // 2 + 1, mels, sample_rate) if mels else None, persistent=False)

    @staticmethod
    def _mel(n_freqs: int, mels: int, sr: int):
        top = 2595 * math.log10(1 + sr / 2 / 700)  # band edges evenly spaced in mel, in plain Python (works on the meta device)
        pts = torch.tensor([700 * (10 ** (top * i / (mels + 1) / 2595) - 1) for i in range(mels + 2)])
        f = torch.linspace(0, sr / 2, n_freqs)
        up = (f - pts[:-2, None]) / (pts[1:-1, None] - pts[:-2, None])
        down = (pts[2:, None] - f) / (pts[2:, None] - pts[1:-1, None])
        return torch.minimum(up, down).clamp(min=0)  # mels × n_freqs

    def forward(self, x):
        s = torch.stft(x.float(), self.n_fft, self.hop, window=self.window, return_complex=True).abs().pow(2)
        if self.fb is not None:
            s = self.fb @ s
        return (torch.log(s + 1e-6) if self.log else s).to(x.dtype)
'''

GAT = '''
class GAT(nn.Module):
    """Graph attention: e_ij = LeakyReLU(a_dst·h_i + a_src·h_j) over neighbours j of i (self included),
    softmax over j, out_i = Σ α_ij h_j per head."""

    def __init__(self, in_features: int, out_features: int, heads: int = 4, concat: bool = True):
        super().__init__()
        self.heads, self.out, self.concat = heads, out_features, concat
        self.lin = nn.Linear(in_features, heads * out_features, bias=False)
        self.att_src = nn.Parameter(torch.randn(heads, out_features) * out_features**-0.5)
        self.att_dst = nn.Parameter(torch.randn(heads, out_features) * out_features**-0.5)
        self.bias = nn.Parameter(torch.zeros(heads * out_features if concat else out_features))

    def forward(self, x, adj):
        B, N, _ = x.shape
        h = self.lin(x).view(B, N, self.heads, self.out)
        e = (h * self.att_dst).sum(-1)[:, :, None] + (h * self.att_src).sum(-1)[:, None]  # B × i × j × heads
        linked = (adj + torch.eye(N, device=adj.device, dtype=adj.dtype)) > 0
        e = F.leaky_relu(e, 0.2).masked_fill(~linked[..., None], float("-inf"))
        y = torch.einsum("bijh,bjho->biho", e.softmax(2), h)
        return (y.reshape(B, N, -1) if self.concat else y.mean(2)) + self.bias
'''

GIN = '''
class GIN(nn.Module):
    """GIN layer: MLP((1 + ε)·x_i + Σ_{j ∈ N(i)} x_j), ε learned."""

    def __init__(self, in_features: int, out_features: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or out_features
        self.eps = nn.Parameter(torch.zeros(1))
        self.fc1 = nn.Linear(in_features, hidden)
        self.fc2 = nn.Linear(hidden, out_features)

    def forward(self, x, adj):
        return self.fc2(F.relu(self.fc1((1 + self.eps) * x + adj.to(x.dtype) @ x)))
'''

ROUTE_TOKENS = '''
def route_tokens(router, block, x, capacity: float):
    """Mixture-of-Depths (Raposo et al. 2024): the capacity share of tokens with the highest router score
    go through the block, in their original order; the rest pass by unchanged. The score, squashed by a
    sigmoid, weighs the block's update, so the router learns from the loss.

    shortcut: top-k over the whole sequence looks at later tokens; sampling causally needs a small
    predictor of the router's choice (Raposo et al. §3.5), not generated here.
    """
    B, T, D = x.shape
    score = router(x).squeeze(-1)
    idx = score.topk(max(1, int(T * capacity)), dim=1).indices.sort(dim=1).values
    at = idx[..., None].expand(-1, -1, D)
    xs = x.gather(1, at)
    w = torch.sigmoid(score.gather(1, idx))[..., None].to(x.dtype)
    return x.scatter(1, at, xs + w * (block(xs) - xs))
'''

PREFERENCE_LOSS = '''
def preference_loss(logits, target, ref=None, method: str = "dpo", beta: float = 0.1, gamma: float = 0.5, ignore_index: int = -100):
    """DPO / IPO / SimPO on B×2×T×V logits for (chosen, rejected). Sequence log-probability = sum of the
    target tokens' log-probs (SimPO: their mean); ref holds the reference model's, B×2 (zero if None)."""
    keep = target != ignore_index
    lp = logits.float().log_softmax(-1).gather(-1, target.clamp(min=0)[..., None]).squeeze(-1)
    seq = (lp * keep).sum(-1)  # B × 2
    if method == "simpo":
        avg = seq / keep.sum(-1).clamp(min=1)
        return -F.logsigmoid(beta * (avg[:, 0] - avg[:, 1]) - gamma).mean()
    if ref is not None:
        seq = seq - ref.float()
    margin = seq[:, 0] - seq[:, 1]
    if method == "ipo":
        return ((margin - 1 / (2 * beta)) ** 2).mean()
    return -F.logsigmoid(beta * margin).mean()
'''

FRONTIER_BLOCKS = {
    "ShortConv": SHORT_CONV,
    "GatedDeltaNet": GATED_DELTANET,
    "MLAttention": MLA,
    "DiffAttention": DIFF_ATTENTION,
    "WindowAttention": WINDOW_ATTENTION,
    "NGramMemory": NGRAM_MEMORY,
    "ProductKeyMemory": PRODUCT_KEY_MEMORY,
    "Hyper": HYPER,
    "LayerNorm2d": LAYER_NORM_2D,
    "FiLM": FILM,
    "BitLinear": BIT_LINEAR,
    "Spectrogram": SPECTROGRAM,
    "GAT": GAT,
    "GIN": GIN,
    "route_tokens": ROUTE_TOKENS,
    "preference_loss": PREFERENCE_LOSS,
}
