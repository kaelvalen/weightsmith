"""Training loop for the model in model.py, configured by config.yaml.

    python train.py                      # train with config.yaml next to this file
    python train.py --resume checkpoints/step_500.pt

Copied verbatim into every run folder by Weightsmith. With --events it also
speaks the Weightsmith job protocol: JSON events on stdout (lines starting with
"@@ "), control commands (pause/resume/stop/checkpoint) as JSON lines on stdin.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import os
import platform
import queue
import random
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data  # noqa: E402
from model import Model  # noqa: E402

try:  # optional: records per-layer diagnostics under scope/ (pip install trainscope)
    from trainscope import TrainScope
    from trainscope.core.config import load_config
except ImportError:
    TrainScope = None

EVENTS = False


def emit(kind: str, **payload) -> None:
    if EVENTS:
        print("@@ " + json.dumps({"type": kind, **payload}, default=float), flush=True)
    elif kind == "metric":
        parts = [f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in payload.items() if v is not None]
        print("  ".join(parts), flush=True)
    elif kind in ("status", "error", "checkpoint", "eval"):
        print(f"[{kind}] " + json.dumps(payload, default=float), flush=True)


def log(msg: str) -> None:
    if EVENTS:
        emit("log", message=msg)
    else:
        print(msg, flush=True)


# ------------------------------------------------------------------ control


class Control:
    """Reads JSON commands from stdin in a background thread."""

    def __init__(self, enabled: bool):
        self.q: queue.Queue[str] = queue.Queue()
        if enabled:
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin:
            line = line.strip()
            if line:
                try:
                    self.q.put(json.loads(line).get("cmd", ""))
                except json.JSONDecodeError:
                    self.q.put(line)

    def poll(self) -> list[str]:
        out = []
        while not self.q.empty():
            out.append(self.q.get_nowait())
        return out

    def wait(self) -> str:
        return self.q.get()


# -------------------------------------------------------------------- setup


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class NodeProfiler:
    """Time and memory per graph node over a few training steps, emitted once as a "profile" event.

    Forward: pre/post hooks on the model's top-level modules (one per node; a tied loop's calls add up).
    Backward: gradient hooks on each module's output (its backward starts) and input (it ends): tensor
    hooks, so autograd is not rewired the way full backward hooks rewire it. On CUDA every mark is an
    event in stream order, read after the window; elsewhere it is the wall clock.
    shortcut: an input that also feeds other nodes (a residual) gets its gradient only after all of them,
    so that node's backward includes theirs; fine for finding the heavy nodes, not for exact attribution.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device, start: int, steps: int):
        mm = HERE / "module_map.json"
        names = json.loads(mm.read_text()) if mm.exists() else {}
        self.cuda, self.device = device.type == "cuda", device
        self.start, self.stop = start, start + steps
        self.on, self.done = False, False
        self.marks: list[tuple[str, str, object, object]] = []  # node, phase, begin, end
        self.mem: dict[str, float] = {}
        self.steps: list[tuple[object, object]] = []
        self._stack: dict[str, list] = {}
        self.handles = []
        for attr, mod in model.named_children():
            node = names.get(attr, attr)
            self.handles += [mod.register_forward_pre_hook(self._pre(node)), mod.register_forward_hook(self._post(node))]

    def _now(self):
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    def _ms(self, a, b) -> float:
        return a.elapsed_time(b) if self.cuda else (b - a) * 1000

    @staticmethod
    def _tensors(x) -> list[torch.Tensor]:
        if torch.is_tensor(x):
            return [x]
        if isinstance(x, dict):
            x = list(x.values())
        return [t for v in x for t in NodeProfiler._tensors(v)] if isinstance(x, (list, tuple)) else []

    def _pre(self, node: str):
        def hook(_mod, _args):
            if self.on:
                self._stack.setdefault(node, []).append((self._now(), torch.cuda.memory_allocated(self.device) if self.cuda else 0))
        return hook

    def _post(self, node: str):
        def hook(_mod, args, out):
            if not self.on or not self._stack.get(node):
                return
            begin, mem = self._stack[node].pop()
            self.marks.append((node, "forward", begin, self._now()))
            if self.cuda:
                self.mem[node] = self.mem.get(node, 0.0) + (torch.cuda.memory_allocated(self.device) - mem)
            outs = [t for t in self._tensors(out) if t.requires_grad]
            ins = [t for t in self._tensors(args) if t.requires_grad]
            if outs and ins:
                mark: dict = {}
                outs[0].register_hook(lambda g: mark.setdefault("begin", self._now()) and None)
                ins[0].register_hook(lambda g: self.marks.append((node, "backward", mark["begin"], self._now())) if "begin" in mark else None)
        return hook

    def begin(self, step: int) -> None:
        self.on = not self.done and self.start <= step < self.stop
        if self.on:
            self._step_begin = self._now()

    def end(self, step: int) -> None:
        if not self.on:
            return
        self.steps.append((self._step_begin, self._now()))
        self.on = False
        if step + 1 >= self.stop:
            self.finish()

    def finish(self) -> None:
        for h in self.handles:
            h.remove()
        self.done = True
        if not self.steps:
            return
        if self.cuda:
            torch.cuda.synchronize(self.device)
        n = len(self.steps)
        nodes: dict[str, dict] = {}
        for node, phase, a, b in self.marks:
            d = nodes.setdefault(node, {"forward_ms": 0.0, "backward_ms": 0.0})
            d[f"{phase}_ms"] += self._ms(a, b) / n
        for node, m in self.mem.items():
            nodes.setdefault(node, {"forward_ms": 0.0, "backward_ms": 0.0})["memory_mb"] = m / n / 2**20
        step_ms = sum(self._ms(a, b) for a, b in self.steps) / n
        emit("profile", steps=n, device=self.device.type, step_ms=step_ms, nodes=nodes)
        log(f"profile: {n} steps at {step_ms:.1f} ms; slowest node " + max(nodes, key=lambda k: nodes[k]["forward_ms"] + nodes[k]["backward_ms"], default="—"))


def make_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("no trainable parameters: every node is frozen")
    name = cfg.get("name", "adamw").lower()
    lr = cfg.get("lr", 1e-3)
    wd = cfg.get("weight_decay", 0.0)
    if cfg.get("b_lr_mult"):  # LoRA+: every lora_B learns at b_lr_mult × lr
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        b = [p for n, p in named if n.endswith("lora_B")]
        params = [{"params": [p for n, p in named if not n.endswith("lora_B")]}, {"params": b, "lr": lr * cfg["b_lr_mult"]}]
        params = [g for g in params if g["params"]]
        log(f"optimizer: LoRA+, {len(b)} lora_B tensors at {cfg['b_lr_mult']}× lr")
    # one fused kernel for the whole update when every trained tensor is on CUDA
    flat = [p for g in params for p in (g["params"] if isinstance(g, dict) else [g])]
    fused = all(p.is_cuda and p.is_floating_point() for p in flat)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=tuple(cfg.get("betas", (0.9, 0.999))), fused=fused)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd, fused=fused)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=wd, momentum=cfg.get("momentum", 0.9))
    raise ValueError(f"unknown optimizer {name!r}")


def make_scheduler(opt: torch.optim.Optimizer, cfg: dict, total_steps: int):
    name = cfg.get("name", "constant")
    warmup = cfg.get("warmup_steps", 0)
    if name == "lr_find":  # LR range test: start → end, exponentially, over the run
        base, lo, hi = opt.defaults["lr"], cfg.get("start", 1e-7), cfg.get("end", 1.0)
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda step: lo * (hi / lo) ** (step / max(1, total_steps - 1)) / base)

    def factor(step: int) -> float:
        if warmup and step < warmup:
            return (step + 1) / warmup
        if name == "constant":
            return 1.0
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        if name == "cosine":
            return 0.5 * (1 + math.cos(math.pi * progress))
        if name == "linear":
            return 1.0 - progress
        raise ValueError(f"unknown scheduler {name!r}")

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def enable_grad_checkpointing(model: torch.nn.Module) -> None:
    from torch.utils.checkpoint import checkpoint

    for m in model.modules():
        if m is model or not any(p.requires_grad for p in m.parameters(recurse=True)):
            continue
        if type(m).__module__ == "model" and not getattr(m, "_ws_ckpt", False):
            m.forward = functools.partial(checkpoint, m.forward, use_reentrant=False)
            m._ws_ckpt = True


def system_info(device: torch.device) -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(), "device": str(device)}
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        info |= {"gpu": p.name, "vram_mb": p.total_memory // 2**20, "cuda": torch.version.cuda}
    return info


def gpu_stats(device: torch.device) -> dict:
    if device.type != "cuda":
        return {}
    out = {"gpu_mem_mb": torch.cuda.memory_allocated(device) / 2**20, "gpu_mem_peak_mb": torch.cuda.max_memory_allocated(device) / 2**20}
    try:
        out["gpu_util"] = float(torch.cuda.utilization(device))
    except Exception:
        pass
    return out


# -------------------------------------------------------------- checkpoints


def adapter_state(model: torch.nn.Module) -> dict:
    """Only the adaptation weights (LoRA A/B, bottleneck adapters)."""
    keys = ("lora_A", "lora_B", ".down.", ".up.")
    return {k: v for k, v in model.state_dict().items() if any(s in k for s in keys)}


def load_init(model: torch.nn.Module, path: Path) -> None:
    """Start from pretrained weights (e.g. imported from Hugging Face).

    Weights saved for the plain model also load into one with LoRA or adapters: a key
    that is missing as is is looked up without the wrapper's ".base." segment. Only
    adaptation parameters may stay at their initial values.
    """
    if path.suffix == ".safetensors":
        from safetensors import safe_open
        from safetensors.torch import load_file

        sd = load_file(str(path))
        with safe_open(str(path), "pt") as f:
            for k, v in json.loads((f.metadata() or {}).get("weightsmith_aliases", "{}")).items():
                sd[k] = sd[v]
    else:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    own = model.state_dict()
    mapped, used = {}, set()
    for k in own:
        src = k if k in sd else k.replace(".base.", ".")
        if src in sd:
            mapped[k] = sd[src]
            used.add(src)
    adapter = ("lora_A", "lora_B", ".down.", ".up.")
    missing = [k for k in own if k not in mapped and not any(a in k for a in adapter)]
    if missing:
        raise ValueError(f"init weights lack {len(missing)} tensors, e.g. {missing[:3]}")
    model.load_state_dict(mapped, strict=False)
    log(f"init: {len(mapped):,} tensors from {path.name}" + (f", {len(set(sd) - used)} unused" if set(sd) - used else ""))


@contextlib.contextmanager
def skip_init():
    """Build a model without filling its weights (they are about to be loaded)."""
    names = ["kaiming_uniform_", "kaiming_normal_", "uniform_", "normal_", "trunc_normal_", "xavier_uniform_", "xavier_normal_", "zeros_", "ones_"]
    saved = {n: getattr(torch.nn.init, n) for n in names}
    for n in names:
        setattr(torch.nn.init, n, lambda t, *a, **k: t)
    try:
        yield
    finally:
        for n, f in saved.items():
            setattr(torch.nn.init, n, f)


def cast_frozen(model: torch.nn.Module, dtype) -> None:
    """Store frozen matrices in a smaller dtype; trainable parameters and norms stay fp32."""
    for p in model.parameters():
        if not p.requires_grad and p.ndim >= 2:
            p.data = p.data.to(dtype)


@contextlib.contextmanager
def adapters_off(model: torch.nn.Module):
    """Within the block, every LoRA / adapter wrapper behaves like the layer it wraps."""
    mods = [m for m in model.modules() if hasattr(m, "enabled")]
    for m in mods:
        m.enabled = False
    try:
        yield
    finally:
        for m in mods:
            m.enabled = True


def last_logits(model, ids_list, cfg: dict) -> list[torch.Tensor]:
    """Next-token logits at the end of each prompt (fp32)."""
    lm = cfg["lm"]
    out = []
    for ids in ids_list:
        o = model(**{lm["input"]: ids[None].to(next(model.parameters()).device)})
        out.append(o[lm["logits"]][0, -1].float())
    return out


def jeffreys(pa: torch.Tensor, pb: torch.Tensor) -> float:
    a, b = torch.softmax(pa, -1), torch.softmax(pb, -1)
    return float((b * (b / a).log()).sum() + (a * (a / b).log()).sum())


def save_checkpoint(path: Path, model, opt, sched, scaler, step: int, epoch: int, batch_in_epoch: int, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "step": step,
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "job_hash": cfg.get("job_hash"),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    adapters = adapter_state(model)
    if adapters:
        torch.save(adapters, path.with_name(path.stem + ".adapters.pt"))
    keep = cfg["train"].get("checkpoint", {}).get("keep", 2)
    ckpts = sorted(path.parent.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1].split(".")[0]))
    ckpts = [p for p in ckpts if not p.stem.endswith(".adapters")]
    for old in ckpts[:-keep] if keep else []:
        old.unlink(missing_ok=True)
        old.with_name(old.stem + ".adapters.pt").unlink(missing_ok=True)
    emit("checkpoint", step=step, path=str(path.relative_to(HERE)) if path.is_relative_to(HERE) else str(path))


def load_checkpoint(path: Path, model, opt, sched, scaler) -> tuple[int, int, int]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    if scaler is not None and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    return state["step"], state["epoch"], state["batch_in_epoch"]


# ------------------------------------------------------------------- errors


def node_for_traceback(tb) -> str | None:
    """Map the innermost model.py frame back to a graph node id."""
    try:
        line_map = json.loads((HERE / "model.map.json").read_text())
    except OSError:
        return None
    node = None
    for frame in traceback.extract_tb(tb):
        if Path(frame.filename).name == "model.py":
            node = line_map.get(str(frame.lineno), node)
    return node


def classify(exc: BaseException) -> dict:
    msg = str(exc)
    if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in msg.lower():
        return {
            "class": "oom",
            "message": msg.splitlines()[0],
            "suggestions": ["halve batch_size", "enable grad_checkpointing", "use precision bf16", "freeze more nodes or use LoRA"],
        }
    shape_words = ("shape", "size mismatch", "mat1 and mat2", "dimension", "expected input")
    if isinstance(exc, (RuntimeError, ValueError, IndexError)) and any(w in msg for w in shape_words):
        return {"class": "shape", "message": msg.splitlines()[0]}
    return {"class": "runtime", "message": msg.splitlines()[0] if msg else type(exc).__name__}


# --------------------------------------------------------------------- loop


class LRFind:
    """The LR range test's loss curve: smoothed, stopped once it diverges, read for a starting lr."""

    def __init__(self, beta: float = 0.9):
        self.beta, self.avg, self.points, self.best = beta, 0.0, [], math.inf

    def add(self, lr: float, loss: float) -> bool:
        """Record one step; True once the loss has diverged (the rest of the sweep would teach nothing)."""
        if not math.isfinite(loss):
            return True
        self.avg = self.beta * self.avg + (1 - self.beta) * loss
        smooth = self.avg / (1 - self.beta ** (len(self.points) + 1))  # debiased: the first steps are not pulled to 0
        self.points.append((lr, smooth))
        self.best = min(self.best, smooth)
        return len(self.points) > 10 and smooth > 4 * self.best

    def result(self) -> dict:
        if len(self.points) < 5:
            return {"suggestion": None, "curve": self.points}
        lr_min = min(self.points, key=lambda p: p[1])[0]
        stride = max(1, len(self.points) // 100)
        # a tenth of the lr at the loss minimum: still on the descending slope, clear of the blow-up
        return {"suggestion": lr_min / 10, "lr_at_min": lr_min, "curve": self.points[::stride]}


@torch.no_grad()
def evaluate(model, loader, device, amp, metrics: dict) -> dict:
    model.eval()
    total, n, correct, count = 0.0, 0, 0, 0
    nll, tokens = 0.0, 0  # per-position class targets: exact token NLL, for perplexity
    acc = metrics.get("accuracy")
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with amp():
            out = model(**batch)
        bs = next(iter(batch.values())).shape[0]
        total += out["loss"].float().item() * bs
        n += bs
        if acc:
            pred = out[acc["logits"]].argmax(-1)
            target = batch[acc["target"]]
            keep = target != -100  # prompt and padding positions are not scored
            correct += ((pred == target) & keep).sum().item()
            count += keep.sum().item()
            if target.ndim >= 2:  # a sequence of class ids: a language model's perplexity is defined
                logits = out[acc["logits"]].float()
                nll += torch.nn.functional.cross_entropy(logits.flatten(0, -2), target.flatten(), ignore_index=-100, reduction="sum").item()
                tokens += keep.sum().item()
    model.train()
    res = {"val_loss": total / max(n, 1)}
    if acc and count:
        res["val_accuracy"] = correct / count
    if tokens:
        res["val_perplexity"] = math.exp(min(nll / tokens, 50.0))
    return res


def main(argv: list[str] | None = None) -> int:
    global EVENTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--resume", default=None, help="checkpoint to continue from")
    ap.add_argument("--events", action="store_true", help="speak the Weightsmith job protocol")
    ap.add_argument("--out", default=str(HERE), help="where checkpoints and weights go")
    args = ap.parse_args(argv)
    EVENTS = args.events
    cfg = yaml.safe_load(Path(args.config).read_text())
    tc = cfg["train"]
    out_dir = Path(args.out)
    ckpt_dir = out_dir / "checkpoints"
    control = Control(args.events)

    seed_everything(tc.get("seed", 0))
    device = pick_device(tc.get("device", "auto"))
    precision = tc.get("precision", "f32")
    if device.type != "cuda" and precision == "f16":
        precision = "f32"
    amp_dtype = {"bf16": torch.bfloat16, "f16": torch.float16}.get(precision)
    amp = (lambda: torch.autocast(device.type, dtype=amp_dtype)) if amp_dtype else (lambda: torch.autocast(device.type, enabled=False))
    scaler = torch.amp.GradScaler(device.type) if precision == "f16" else None

    emit("status", state="preparing", system=system_info(device))
    train_ds, val_ds = data.build(cfg)
    bs = tc.get("batch_size", 64)
    workers = tc.get("num_workers", 0)
    accum = max(int(tc.get("grad_accum") or 1), 1)  # micro-batches per optimizer step
    pin = device.type == "cuda"  # page-locked host memory: the non_blocking copies below really overlap
    if pin:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True  # f32 matmuls on tensor cores
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=pin) if len(val_ds) else None

    init = cfg.get("init") or {}
    if init.get("weights"):
        t_init = time.perf_counter()
        with skip_init():  # every base tensor is overwritten by the checkpoint
            model = Model()
        load_init(model, Path(init["weights"]).expanduser())
        for m in model.modules():  # adapters are not in the checkpoint: initialise them properly
            if hasattr(m, "reset_adapter"):
                m.reset_adapter()
        log(f"init: model built and loaded in {time.perf_counter() - t_init:.1f}s")
    else:
        model = Model()
    small = {"bf16": torch.bfloat16, "f16": torch.float16}.get(tc.get("weights_dtype") or "")
    if small is not None:
        cast_frozen(model, small)
    model = model.to(device)
    if tc.get("grad_checkpointing"):
        enable_grad_checkpointing(model)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"model: {n_params:,} parameters, {n_train:,} trainable · {len(train_ds):,} train / {len(val_ds):,} val samples · {device}")
    if tc.get("compile"):
        model = torch.compile(model)

    batches_per_epoch = math.ceil(len(train_ds) / bs) if not tc.get("drop_last") else len(train_ds) // bs
    steps_per_epoch = math.ceil(batches_per_epoch / accum)
    epochs = tc.get("epochs", 1)
    total_steps = tc.get("max_steps") or steps_per_epoch * epochs
    opt = make_optimizer(model, tc.get("optimizer", {}))
    sched = make_scheduler(opt, tc.get("scheduler", {}), total_steps)

    step, start_epoch, skip = 0, 0, 0
    if args.resume:
        step, start_epoch, skip = load_checkpoint(Path(args.resume), model, opt, sched, scaler)
        log(f"resumed from {args.resume} at step {step}")

    dc = tc.get("diagnostics") or {}
    scope = None
    if TrainScope is not None and dc.get("trainscope"):
        try:  # diagnostics never stop training
            scope_cfg = load_config({"profile": dc.get("profile"), "run_dir": str(out_dir), "run_name": "scope",
                                     "resume": bool(args.resume)})
            # what run comparison diffs: this job's training settings and graph, not the scope's own config
            job = {"train": {k: v for k, v in tc.items() if k != "diagnostics"}, "graph": cfg.get("graph_hash"), "data": cfg["data"].get("source")}
            # the uncompiled module, so layer names stay the graph's attribute names
            scope = TrainScope(getattr(model, "_orig_mod", model), opt, scope_cfg, scaler=scaler, model_config=job).attach()
        except Exception as exc:
            log(f"trainscope: recording off ({type(exc).__name__}: {exc})")

    prof = None
    np_cfg = dc.get("node_profile")
    if np_cfg:  # diagnostics never stop training
        np_cfg = np_cfg if isinstance(np_cfg, dict) else {}
        try:  # after warm-up (allocator, cuDNN autotune), a few steps
            prof = NodeProfiler(getattr(model, "_orig_mod", model), device, step + int(np_cfg.get("start", 5)), int(np_cfg.get("steps", 3)))
        except Exception as exc:
            log(f"profile: off ({type(exc).__name__}: {exc})")

    log_every = tc.get("log_every", 10)
    eval_every = tc.get("eval_every")
    ckpt_every = tc.get("checkpoint", {}).get("every_steps")
    clip = tc.get("grad_clip")
    metrics_cfg = cfg.get("metrics", {})
    raw_model = getattr(model, "_orig_mod", model)
    ema = None
    if tc.get("ema"):
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        # shortcut: the average is not in checkpoints, a resumed run restarts it; save it there if resumes matter
        ema = AveragedModel(raw_model, multi_avg_fn=get_ema_multi_avg_fn(float(tc["ema"])), use_buffers=True)
        log(f"ema: decay {tc['ema']}, evaluated and saved in place of the raw weights")
    es = tc.get("early_stop") or {}
    best_val, best_step, bad_evals = math.inf, None, 0
    lrf = LRFind() if tc.get("scheduler", {}).get("name") == "lr_find" else None
    stop_reason = None

    # KL to the base model on fixed anchor prompts: the base is this model with adapters off
    klc = tc.get("kl_to_base") or {}
    kl_ids, kl_base = [], []
    if klc.get("lambda") and klc.get("prompts"):
        tok = data.tokenizer(cfg)
        kl_ids = [data.chat_prompt_ids(tok, q, klc.get("system")) for q in klc["prompts"]]
        with torch.no_grad(), adapters_off(model), amp():
            model.eval()
            kl_base = last_logits(model, kl_ids, cfg)
            model.train()
        log(f"kl_to_base: λ={klc['lambda']} on {len(kl_ids)} anchor prompts")

    emit("status", state="running", step=step, total_steps=total_steps, params=n_params, trainable=n_train)
    model.train()
    t_last, samples = time.perf_counter(), 0
    state, epoch, i, last_eval = "completed", start_epoch, 0, None
    try:
        for epoch in range(start_epoch, epochs if not tc.get("max_steps") else 10**9):
            g = torch.Generator().manual_seed(tc.get("seed", 0) + epoch)  # same order on resume
            loader = DataLoader(train_ds, batch_size=bs, shuffle=tc.get("shuffle", True), generator=g, num_workers=workers,
                                drop_last=bool(tc.get("drop_last")), pin_memory=pin)
            for i, batch in enumerate(loader):
                if epoch == start_epoch and i < skip:
                    continue
                micro = i % accum
                # an optimizer step ends after `accum` micro-batches, or at the epoch's last batch
                last_micro = micro == accum - 1 or i == len(loader) - 1
                # commands only at a step boundary: a checkpoint never holds half-accumulated gradients
                for cmd in (control.poll() if micro == 0 else ()):
                    if cmd == "checkpoint":
                        save_checkpoint(ckpt_dir / f"step_{step}.pt", model, opt, sched, scaler, step, epoch, i, cfg)
                    elif cmd == "pause":
                        emit("status", state="paused", step=step)
                        while (c := control.wait()) not in ("resume", "stop"):
                            if c == "checkpoint":
                                save_checkpoint(ckpt_dir / f"step_{step}.pt", model, opt, sched, scaler, step, epoch, i, cfg)
                        if c == "stop":
                            raise KeyboardInterrupt
                        emit("status", state="running", step=step, total_steps=total_steps)
                        t_last, samples = time.perf_counter(), 0
                    elif cmd == "stop":
                        raise KeyboardInterrupt

                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                if prof and micro == 0:
                    prof.begin(step)
                with amp():
                    out = model(**batch)
                loss = out["loss"]
                if kl_base:
                    kl = 0.0
                    with amp():
                        anchored = last_logits(model, kl_ids, cfg)
                    for lg, base in zip(anchored, kl_base):
                        pb = torch.softmax(base, -1)
                        kl = kl + (pb * (pb.log() - torch.log_softmax(lg, -1))).sum()
                    kl = kl / len(kl_base)
                    out["kl_to_base"] = kl.detach()
                    loss = loss + klc["lambda"] * kl
                if not torch.isfinite(loss) and lrf:  # the range test drives lr up until it blows up: that is its end
                    stop_reason = "lr_find"
                    break
                if not torch.isfinite(loss):
                    emit("error", **{"class": "nan", "message": f"loss is {loss.item()} at step {step}", "step": step,
                                     "suggestions": ["lower lr", "enable grad_clip", "use precision f32 or bf16"]})
                    state = "failed"
                    return 2
                if micro == 0:
                    opt.zero_grad(set_to_none=True)
                    step_loss = 0.0
                window = min(accum, len(loader) - (i - micro))  # the epoch's last window may be shorter
                step_loss += loss.detach() / window
                if scaler is not None:
                    scaler.scale(loss / window).backward()
                else:
                    (loss / window).backward()
                samples += next(iter(batch.values())).shape[0]
                if not last_micro:
                    continue
                loss = step_loss  # the mean over the window, for trainscope and the metric
                if scaler is not None:
                    scaler.unscale_(opt)
                trained = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                grad_norm = torch.nn.utils.get_total_norm([p.grad for p in trained])  # before clipping
                spike = None
                if scope:
                    # trainscope reads p.grad itself, so it must see the gradients before they are
                    # clipped; the post-clip norm is what clipping will produce
                    after = min(float(grad_norm), clip) if clip else float(grad_norm)
                    try:
                        spike = scope.step(loss.item(), batch_index=i, grad_norm_after_clip=after)
                    except Exception as exc:
                        log(f"trainscope: recording off at step {step} ({type(exc).__name__}: {exc})")
                        scope = None
                if clip:
                    torch.nn.utils.clip_grads_with_norm_(trained, clip, grad_norm)
                if scaler is not None:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                if ema is not None:
                    ema.update_parameters(raw_model)
                lr_used = sched.get_last_lr()[0]
                sched.step()
                if prof:
                    try:
                        prof.end(step)
                    except Exception as exc:
                        log(f"profile: off ({type(exc).__name__}: {exc})")
                        prof = None
                step += 1
                if lrf and lrf.add(lr_used, float(loss)):
                    stop_reason = "lr_find"
                if spike:
                    emit("spike", step=step, score=float(spike["spike_score"]))

                if step % log_every == 0 or step == 1 or step >= total_steps:
                    now = time.perf_counter()
                    extra = {k: v.item() for k, v in out.items() if k != "loss" and torch.is_tensor(v) and v.ndim == 0}
                    emit(
                        "metric",
                        step=step,
                        epoch=epoch,
                        loss=loss.item(),
                        lr=sched.get_last_lr()[0],
                        grad_norm=float(grad_norm),
                        throughput=samples / max(now - t_last, 1e-9),
                        **{f"loss/{k}": v for k, v in extra.items()},
                        **gpu_stats(device),
                    )
                    t_last, samples = now, 0
                if eval_every and val_loader and step % eval_every == 0:
                    res = evaluate(ema.module if ema is not None else model, val_loader, device, amp, metrics_cfg)
                    emit("eval", step=step, **res)
                    last_eval = step
                    if es:
                        if res["val_loss"] < best_val - es.get("min_delta", 0.0):
                            best_val, best_step, bad_evals = res["val_loss"], step, 0
                            torch.save((ema.module if ema is not None else raw_model).state_dict(), out_dir / "best.pt")
                        else:
                            bad_evals += 1
                            if bad_evals >= es.get("patience", 5):
                                log(f"early stop at step {step}: val_loss has not improved for {bad_evals} evals (best {best_val:.4g} at step {best_step})")
                                stop_reason = "early_stop"
                if ckpt_every and step % ckpt_every == 0:
                    save_checkpoint(ckpt_dir / f"step_{step}.pt", model, opt, sched, scaler, step, epoch, i + 1, cfg)
                if step >= total_steps or stop_reason:
                    break
            skip = 0
            if step >= total_steps or stop_reason:
                break
    except KeyboardInterrupt:
        state = "stopped"
        save_checkpoint(ckpt_dir / f"step_{step}.pt", model, opt, sched, scaler, step, epoch, i, cfg)
    except Exception as exc:  # classified for the canvas
        info = classify(exc)
        info["node"] = node_for_traceback(exc.__traceback__)
        info["traceback"] = traceback.format_exc()
        emit("error", step=step, **info)
        if not EVENTS:
            raise
        return 1
    finally:
        if scope:
            try:
                scope.detach()
            except Exception as exc:
                log(f"trainscope: could not close the recording ({type(exc).__name__}: {exc})")

    if prof and not prof.done:  # the run ended inside the window: report the steps it has
        try:
            prof.finish()
        except Exception as exc:
            log(f"profile: off ({type(exc).__name__}: {exc})")
    raw = getattr(model, "_orig_mod", model)
    if lrf:
        r = lrf.result()
        emit("lr_find", **r)
        log(f"lr finder: suggested lr {r['suggestion']:.3g} (loss lowest at {r['lr_at_min']:.3g})" if r["suggestion"] else "lr finder: too few steps to suggest an lr")
    if ema is not None:  # from here on (gate, model.pt, adapters, export) the averaged weights are the model
        raw.load_state_dict(ema.module.state_dict())
    if stop_reason == "early_stop" and es.get("restore_best", True) and (out_dir / "best.pt").exists():
        raw.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
        log(f"early stop: restored the best weights (step {best_step})")
    if val_loader and state == "completed" and last_eval != step and not lrf:
        emit("eval", step=step, **evaluate(model, val_loader, device, amp, metrics_cfg))
    gate = tc.get("gate") or {}
    if state == "completed" and gate.get("prompts"):
        # divergence gate: held-out prompts, adapted vs base, Jeffreys divergence of the next-token distribution
        tok = data.tokenizer(cfg)
        ids = [data.chat_prompt_ids(tok, q, gate.get("system")) for q in gate["prompts"]]
        raw.eval()
        with torch.no_grad(), amp():
            adapted = last_logits(raw, ids, cfg)
            with adapters_off(raw):
                base = last_logits(raw, ids, cfg)
        ds = [jeffreys(a, b) for a, b in zip(adapted, base)]
        mean = sum(ds) / len(ds)
        passed = mean <= gate.get("kappa", float("inf"))
        emit("gate", mean=mean, max=max(ds), kappa=gate.get("kappa"), passed=passed, prompts=len(ds))
        if not passed:
            state = "rejected"
    torch.save(raw.state_dict(), out_dir / "model.pt")
    if adapter_state(raw):
        torch.save(adapter_state(raw), out_dir / "adapters.pt")
    emit("status", state=state, step=step)
    return 0


if __name__ == "__main__":
    sys.exit(main())
