// Mirror of core/weightsmith_core/nodes_frontier.py: delta-rule, latent, differential and window
// attention, hashed n-gram and product-key memories, hyper-connections, short convolutions, ternary
// linears, spectrograms, graph attention and two sequence losses.

import type { Rules } from "./registry";
import { channels, rank } from "./rules_more";
import { P, float, lastDim, need, rankAtLeast, type Ins, type Outs } from "./rulekit";
import { INT_DTYPES, ShapeError, SymbolEnv, TensorType, convTransposeOut, fmtShape } from "./shapes";

const seq = (x: TensorType, dim: number, env: SymbolEnv, port = "in") => {
  float(x, port);
  rank(x, 3, port, env, "B×T×D");
  lastDim(x, dim, port, env, "dim");
};

const headDim = (p: P): number => {
  if (p.head_dim) return p.head_dim;
  if (p.dim % p.heads) throw new ShapeError(`dim=${p.dim} is not divisible by heads=${p.heads}`, "in");
  return p.dim / p.heads;
};

const sameSeq = (p: P, ins: Ins, env: SymbolEnv): Outs => {
  const x = need(ins, "in");
  seq(x, p.dim, env);
  return { out: { shape: [...x.shape], dtype: x.dtype } };
};

const orders = (p: P): number[] => {
  const o = p.orders;
  if (!(Array.isArray(o) && o.length && o.every((n) => Number.isInteger(n) && n >= 1)))
    throw new ShapeError("orders must be a list of n-gram lengths, e.g. [2, 3]", "ids");
  return o;
};

const stream = (s: TensorType, p: P, env: SymbolEnv, port: string) => {
  float(s, port);
  rankAtLeast(s, 3, port, env);
  lastDim(s, p.dim, port, env, "dim");
  if (!env.unify(s.shape[s.shape.length - 2], p.streams))
    throw new ShapeError(`expects …×streams×dim with streams=${p.streams}, got ${fmtShape(env.resolveShape(s.shape))}`, port);
};

const graphIns = (p: P, ins: Ins, env: SymbolEnv): TensorType => {
  const x = need(ins, "x");
  const a = need(ins, "adj");
  float(x, "x");
  rank(x, 3, "x", env, "B×N×F");
  lastDim(x, p.in, "x", env, "in");
  rank(a, 3, "adj", env, "B×N×N");
  const n = x.shape[1];
  if (!env.unify(a.shape[0], x.shape[0]) || !env.unify(a.shape[1], n) || !env.unify(a.shape[2], n))
    throw new ShapeError(`adj must be B×N×N for x ${fmtShape(env.resolveShape(x.shape))}, got ${fmtShape(env.resolveShape(a.shape))}`, "adj");
  return x;
};

const convT = (nd: number): Rules => ({
  infer: (p, ins, env) => {
    const x = need(ins, "in");
    float(x, "in");
    rank(x, nd + 2, "in", env, nd === 1 ? "B×C×L" : "B×C×D×H×W");
    channels(x, p.in_channels, env);
    const sp = x.shape.slice(2).map((d) => convTransposeOut(env.resolve(d), p.kernel_size, p.stride, p.padding, p.output_padding));
    return { out: { shape: [x.shape[0], p.out_channels, ...sp], dtype: x.dtype } };
  },
  weights: (p) => ({ weight: p.in_channels * p.out_channels * p.kernel_size ** nd, ...((p.bias ?? true) ? { bias: p.out_channels } : {}) }),
});

const loss = (): Outs => ({ loss: { shape: [], dtype: "f32" } });

export const FRONTIER_RULES: Record<string, Rules> = {
  ShortConv: { infer: sameSeq, weights: (p) => ({ weight: p.dim * p.kernel, ...(p.bias ? { bias: p.dim } : {}) }) },
  GatedDeltaNet: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      seq(x, p.dim, env);
      headDim(p);
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => {
      const [d, h, hd] = [p.dim, p.heads, headDim(p)];
      const a = (p.decay ?? "head") === "head" ? h : h * hd;
      return {
        "q_proj.weight": d * h * hd, "k_proj.weight": d * h * hd, "v_proj.weight": d * h * hd, "a_proj.weight": d * a, "b_proj.weight": d * h,
        "g_proj.weight": d * h * hd, "o_proj.weight": h * hd * d, A_log: h, dt_bias: a, "conv.weight": 3 * h * hd * p.conv, "o_norm.weight": hd,
      };
    },
    linearTargets: (p) => ({
      q_proj: [p.dim, p.heads * headDim(p)], k_proj: [p.dim, p.heads * headDim(p)], v_proj: [p.dim, p.heads * headDim(p)],
      o_proj: [p.heads * headDim(p), p.dim],
    }),
    outFeatures: (p) => p.dim,
  },

  MLAttention: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      seq(x, p.dim, env);
      if (p.qk_rope_dim % 2 || p.qk_rope_dim <= 0) throw new ShapeError("qk_rope_dim must be even and positive", "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => {
      const [d, h, qr, kvr] = [p.dim, p.heads, p.q_lora_rank, p.kv_lora_rank];
      const qk = p.qk_nope_dim + p.qk_rope_dim;
      const q: Record<string, number> = qr ? { "q_a_proj.weight": d * qr, "q_a_layernorm.weight": qr, "q_b_proj.weight": qr * h * qk } : { "q_proj.weight": d * h * qk };
      return {
        ...q, "kv_a_proj_with_mqa.weight": d * (kvr + p.qk_rope_dim), "kv_a_layernorm.weight": kvr,
        "kv_b_proj.weight": kvr * h * (p.qk_nope_dim + p.v_head_dim), "o_proj.weight": h * p.v_head_dim * d,
      };
    },
    outFeatures: (p) => p.dim,
  },
  DiffAttention: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      seq(x, p.dim, env);
      if (p.dim % (2 * p.heads)) throw new ShapeError(`dim=${p.dim} must be divisible by 2·heads=${2 * p.heads}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => {
      const hd = p.dim / p.heads;
      const w: Record<string, number> = {};
      for (const k of ["q_proj", "k_proj", "v_proj", "o_proj"]) w[`${k}.weight`] = p.dim * p.dim;
      for (const k of ["lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2"]) w[k] = hd / 2;
      w["subln.weight"] = hd;
      return w;
    },
    linearTargets: (p) => Object.fromEntries(["q_proj", "k_proj", "v_proj", "o_proj"].map((k) => [k, [p.dim, p.dim] as [number, number]])),
    outFeatures: (p) => p.dim,
  },
  WindowAttention: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 4, "in", env, "B×H×W×C (channels last)");
      lastDim(x, p.dim, "in", env, "dim");
      for (const d of env.resolveShape(x.shape.slice(1, 3)))
        if (typeof d === "number" && d % p.window) throw new ShapeError(`spatial size ${d} is not divisible by window=${p.window}`, "in");
      if (!(p.shift >= 0 && p.shift < p.window)) throw new ShapeError(`shift=${p.shift} must be in 0..window-1`, "in");
      if (p.dim % p.heads) throw new ShapeError(`dim=${p.dim} is not divisible by heads=${p.heads}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({
      "qkv.weight": 3 * p.dim ** 2, "qkv.bias": 3 * p.dim, "proj.weight": p.dim ** 2, "proj.bias": p.dim,
      relative_position_bias_table: (2 * p.window - 1) ** 2 * p.heads,
    }),
    linearTargets: (p) => ({ qkv: [p.dim, 3 * p.dim], proj: [p.dim, p.dim] }),
    outFeatures: (p) => p.dim,
  },

  NGramMemory: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const ids = need(ins, "ids");
      seq(x, p.dim, env);
      if (!INT_DTYPES.includes(ids.dtype)) throw new ShapeError(`ids must be token ids (i64), got ${ids.dtype}`, "ids");
      env.unifyShapes(ids.shape, x.shape.slice(0, 2), "ids", "ids vs in[:2] ");
      orders(p);
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => {
      const n = orders(p).length * p.heads;
      return { "tables.weight": n * p.table * p.mem_dim, "k_proj.weight": n * p.mem_dim * p.dim, "v_proj.weight": n * p.mem_dim * p.dim };
    },
    outFeatures: (p) => p.dim,
  },
  ProductKeyMemory: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rankAtLeast(x, 2, "in", env);
      lastDim(x, p.dim, "in", env, "dim");
      if (p.key_dim % 2) throw new ShapeError("key_dim must be even (it splits into two sub-keys)", "in");
      if (!(p.topk >= 1 && p.topk <= p.keys)) throw new ShapeError(`topk=${p.topk} must be in 1..keys=${p.keys}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ "query.weight": p.dim * p.heads * p.key_dim, keys: p.heads * p.keys * p.key_dim, "values.weight": p.keys ** 2 * p.dim }),
    linearTargets: (p) => ({ query: [p.dim, p.heads * p.key_dim] }),
    outFeatures: (p) => p.dim,
  },

  HyperExpand: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      rankAtLeast(x, 2, "in", env);
      return { out: { shape: [...x.shape.slice(0, -1), p.streams, x.shape[x.shape.length - 1]], dtype: x.dtype } };
    },
  },
  HyperRead: {
    infer: (p, ins, env) => {
      const s = need(ins, "in");
      stream(s, p, env, "in");
      return { out: { shape: [...s.shape.slice(0, -2), s.shape[s.shape.length - 1]], dtype: s.dtype } };
    },
    weights: (p) => ({ "proj.weight": p.streams * p.dim * p.streams, bias: p.streams, alpha: 1 }),
  },
  HyperWrite: {
    infer: (p, ins, env) => {
      const s = need(ins, "stream");
      const b = need(ins, "branch");
      stream(s, p, env, "stream");
      env.unifyShapes(b.shape, [...s.shape.slice(0, -2), s.shape[s.shape.length - 1]], "branch", "branch vs stream without its streams dim ");
      return { out: { shape: [...s.shape], dtype: s.dtype } };
    },
    weights: (p) => ({
      "res_proj.weight": p.streams * p.dim * p.streams ** 2, res_bias: p.streams ** 2, "post_proj.weight": p.streams * p.dim * p.streams,
      post_bias: p.streams, alpha_res: 1, alpha_post: 1,
    }),
  },

  LayerNorm2d: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 4, "in", env, "B×C×H×W");
      channels(x, p.channels, env, "channels");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ weight: p.channels, bias: p.channels }),
  },
  FiLM: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const c = need(ins, "cond");
      float(x, "in");
      float(c, "cond");
      rank(c, 2, "cond", env, "B×C");
      lastDim(c, p.cond_dim, "cond", env, "cond_dim");
      if (p.axis === "last") {
        rankAtLeast(x, 2, "in", env);
        lastDim(x, p.dim, "in", env, "dim");
      } else {
        rankAtLeast(x, 3, "in", env);
        channels(x, p.dim, env, "dim");
      }
      if (!env.unify(x.shape[0], c.shape[0])) throw new ShapeError("batch of cond differs from input", "cond");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ "proj.weight": p.cond_dim * 2 * p.dim, "proj.bias": 2 * p.dim }),
  },

  BitLinear: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      lastDim(x, p.in, "in", env, "in");
      return { out: { shape: [...x.shape.slice(0, -1), p.out], dtype: x.dtype } };
    },
    weights: (p) => ({ weight: p.in * p.out, ...(p.bias ? { bias: p.out } : {}) }),
    outFeatures: (p) => p.out,
  },
  KeepTopK: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rankAtLeast(x, 1, "in", env);
      const last = env.resolve(x.shape[x.shape.length - 1]);
      if (p.k < 1 || (typeof last === "number" && p.k > last)) throw new ShapeError(`k=${p.k} must be in 1..${last}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
  },
  ConvTranspose1d: convT(1),
  ConvTranspose3d: convT(3),

  Spectrogram: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 2, "in", env, "B×L (waveform)");
      const length = env.resolve(x.shape[1]);
      const frames = typeof length === "number" ? Math.floor(length / p.hop) + 1 : `${length}//${p.hop}+1`;
      const feats = p.mels || Math.floor(p.n_fft / 2) + 1;
      return { out: { shape: [x.shape[0], feats, frames], dtype: x.dtype } };
    },
  },

  GAT: {
    infer: (p, ins, env) => {
      const x = graphIns(p, ins, env);
      return { out: { shape: [x.shape[0], x.shape[1], p.concat ? p.heads * p.out : p.out], dtype: x.dtype } };
    },
    weights: (p) => ({ "lin.weight": p.in * p.heads * p.out, att_src: p.heads * p.out, att_dst: p.heads * p.out, bias: p.concat ? p.heads * p.out : p.out }),
  },
  GIN: {
    infer: (p, ins, env) => {
      const x = graphIns(p, ins, env);
      return { out: { shape: [x.shape[0], x.shape[1], p.out], dtype: x.dtype } };
    },
    weights: (p) => {
      const h = p.hidden || p.out;
      return { "fc1.weight": p.in * h, "fc1.bias": h, "fc2.weight": h * p.out, "fc2.bias": p.out, eps: 1 };
    },
  },

  CTC: {
    infer: (_p, ins, env) => {
      const x = need(ins, "logits");
      float(x, "logits");
      rank(x, 3, "logits", env, "B×T×C");
      const t = ins.target;
      if (t) {
        if (!INT_DTYPES.includes(t.dtype)) throw new ShapeError(`target must be label ids (i64), got ${t.dtype}`, "target");
        rank(t, 2, "target", env, "B×S (padded)");
        if (!env.unify(t.shape[0], x.shape[0])) throw new ShapeError("batch of target differs from logits", "target");
      }
      return loss();
    },
  },
  PreferenceLoss: {
    infer: (_p, ins, env) => {
      const x = need(ins, "logits");
      float(x, "logits");
      rank(x, 4, "logits", env, "B×2×T×V (chosen, rejected)");
      if (!env.unify(x.shape[1], 2)) throw new ShapeError(`dim 1 must hold the pair (2), got ${env.resolve(x.shape[1])}`, "logits");
      const t = ins.target;
      if (t) {
        if (!INT_DTYPES.includes(t.dtype)) throw new ShapeError(`target must be token ids (i64), got ${t.dtype}`, "target");
        env.unifyShapes(t.shape, x.shape.slice(0, 3), "target", "target vs logits[:-1] ");
      }
      const r = ins.ref;
      if (r) env.unifyShapes(r.shape, x.shape.slice(0, 2), "ref", "ref vs B×2 ");
      return loss();
    },
  },
};
