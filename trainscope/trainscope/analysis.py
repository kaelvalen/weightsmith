"""Signal-signature analysis shared by the UI server and the CLI report.

The early-warning signal signature of a run — which of the four verified
signals fired, which fired first (chronologically), and where the objective
explosion happened — is used both by ``/api/cluster`` (Runs view clustering)
and by ``trainscope report``. Keeping it in one module guarantees the two
consumers never drift apart on the crossing rule or the explosion
definition, both of which mirror the v1.6.0 verification experiments.
"""

import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import anyio

from trainscope.io.writer import read_arrow_rows_sync

logger = logging.getLogger("trainscope")


def read_arrow_sync(path: Path) -> list[dict]:
    """Read an Arrow file into a list of row dicts.

    Handles both on-disk formats (legacy IPC files and the append-only IPC
    streams written since 0.7.0) and gracefully handles in-flight writes when
    a file tail is momentarily incomplete.
    """
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        return read_arrow_rows_sync(path)
    except Exception as exc:
        logger.debug("Transient error reading Arrow file %s: %s", path, exc)
        return []


async def read_arrow(path: Path) -> list[dict]:
    try:
        return await anyio.to_thread.run_sync(read_arrow_sync, path)
    except Exception as exc:
        logger.warning("Transient error reading Arrow file %s: %s", path, exc)
        return []


async def get_spike_steps(run_path: Path) -> set[int]:
    spikes_dir = run_path / "spikes"
    if not await anyio.to_thread.run_sync(spikes_dir.exists):
        return set()
    files = await anyio.to_thread.run_sync(lambda: sorted(spikes_dir.glob("spike_step_*.arrow")))
    steps: set[int] = set()
    for f in files:
        match = re.search(r"spike_step_(\d+)\.arrow", f.name)
        if match:
            steps.add(int(match.group(1)))
    return steps


def _window_threshold(base: list[float]) -> float | None:
    """Robust median + 3σ threshold for a baseline window (std fallback when MAD == 0)."""
    finite = [v for v in base if math.isfinite(v)]
    if not finite:
        return None
    ordered = sorted(finite)
    med = ordered[len(ordered) // 2]
    mad = sorted(abs(v - med) for v in ordered)[len(ordered) // 2]
    if mad > 0.0:
        sigma = mad * 1.4826
    else:
        mean = sum(finite) / len(finite)
        sigma = math.sqrt(sum((v - mean) ** 2 for v in finite) / len(finite))
    return med + 3.0 * sigma


def first_crossing_step(
    values: list[float],
    *,
    warmup: int = 0,
    window: int = 40,
) -> int | None:
    """Row index where ``values`` durably crosses baseline median + 3σ for 3 consecutive steps.

    When ``warmup > 0`` and enough post-warmup samples exist, the baseline skips
    the warmup prefix and uses the first ``window`` post-warmup samples so LR
    warmup does not create false crossings. When warmup is unknown (``warmup == 0``)
    or the series is too short, a trailing sliding window of up to ``window``
    samples (anchored before any in-progress 3-step run) is used instead.
    """
    min_window = 10
    if len(values) < min_window + 3:
        return None

    use_fixed_post_warmup = warmup > 0 and len(values) >= warmup + window + 3
    if use_fixed_post_warmup:
        fixed = _window_threshold(values[warmup : warmup + window])
        if fixed is None:
            return None
        run = 0
        for i in range(warmup + window, len(values)):
            v = values[i]
            if math.isfinite(v) and v > fixed:
                run += 1
            else:
                run = 0
            if run >= 3:
                return i - run + 1
        return None

    start = warmup if warmup > 0 and len(values) >= warmup + min_window + 3 else 0
    avail = len(values) - start
    min_base = min(window, max(min_window, min(20, avail // 2)))
    run = 0
    threshold: float | None = None
    for i in range(start + min_base, len(values)):
        if run == 0:
            threshold = _window_threshold(values[max(start, i - window) : i])
        v = values[i]
        if threshold is not None and math.isfinite(v) and v > threshold:
            run += 1
        else:
            run = 0
        if run >= 3:
            return i - run + 1
    return None


def _read_meta_sync(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _warmup_cutoff_step(meta: dict[str, Any], global_rows: list[dict]) -> int | None:
    """Return the training step where warmup ends, from meta.json or an initial LR ramp."""
    mc = meta.get("model_config")
    warmup_steps: int | None = None
    if isinstance(mc, dict):
        train_cfg = mc.get("train")
        if isinstance(train_cfg, dict):
            sched = train_cfg.get("scheduler")
            if isinstance(sched, dict) and isinstance(sched.get("warmup_steps"), (int, float)):
                warmup_steps = int(sched["warmup_steps"])
        if warmup_steps is None and isinstance(mc.get("warmup_steps"), (int, float)):
            warmup_steps = int(mc["warmup_steps"])
    if warmup_steps is not None and warmup_steps > 0:
        return warmup_steps

    # Infer an initial monotonic LR warmup ramp from global.arrow when metadata omits it.
    if len(global_rows) >= 10:
        lrs = [
            float(v) if isinstance(v := r.get("lr"), (int, float)) else math.nan
            for r in global_rows
        ]
        if all(math.isfinite(v) for v in lrs[:10]):
            peak = 0
            while peak + 1 < len(lrs) and lrs[peak + 1] > lrs[peak]:
                peak += 1
            if (
                0 < peak < len(lrs) // 2
                and lrs[peak] > lrs[0] * 1.05
                and peak + 1 < len(global_rows)
            ):
                step = global_rows[peak + 1].get("step", peak + 1)
                return int(step) if isinstance(step, (int, float)) else peak + 1
    return None


def _warmup_index(steps: list[int], cutoff_step: int | None) -> int:
    if cutoff_step is None or not steps:
        return 0
    for i, s in enumerate(steps):
        if s >= cutoff_step:
            return i
    return len(steps)


def classify_signal_crossing(
    global_rows: list[dict],
    crossing_step: int,
    *,
    has_spike: bool,
    window: int = 20,
) -> str:
    """Classify a non-loss signal crossing as ``'phase_shift'`` or ``'warning'``.

    When a run has no loss spike/explosion and the loss clearly falls across
    the crossing window without spiking upward, the surge reflects a healthy
    learning transition (e.g. grokking) rather than training instability.
    """
    if has_spike or not global_rows:
        return "warning"
    idx = next(
        (
            i
            for i, r in enumerate(global_rows)
            if (int(r["step"]) if r.get("step") is not None else i) >= crossing_step
        ),
        None,
    )
    if idx is None:
        return "warning"

    before = [
        float(r["loss"])
        for r in global_rows[max(0, idx - window) : idx]
        if r.get("loss") is not None and math.isfinite(float(r["loss"]))
    ]
    after_rows = global_rows[idx : min(len(global_rows), idx + max(window * 2, 10))]
    if not before or len(after_rows) < 3:
        return "warning"

    after: list[float] = []
    for r in after_rows:
        val = r.get("loss")
        if val is None or not math.isfinite(float(val)):
            return "warning"
        after.append(float(val))

    pre_sorted = sorted(before)
    pre = pre_sorted[len(pre_sorted) // 2]
    tail = sorted(after[len(after) // 2 :])
    post = tail[len(tail) // 2]
    peak = max(after)

    if pre > 0.0:
        dropped = post < pre * 0.85
        no_upward_spike = peak <= pre * 1.15
    else:
        scale = max(1.0, abs(pre))
        dropped = post < pre - 0.15 * scale
        no_upward_spike = peak <= pre + 0.15 * scale
    return "phase_shift" if (dropped and no_upward_spike) else "warning"


async def run_signal_signature(run_dir: Path) -> dict[str, Any]:
    """Which early-warning signals fired in this run, and which fired first.

    Mirrors the v1.6.0 cascade ordering (kurtosis -> grad norm ->
    concentration -> loss CUSUM): each signal is tested with the same robust
    crossing rule, and the run's *first* signal anchors its cluster label.
    The first signal is the one with the earliest crossing step —
    chronological, not code-order.
    """
    fired: dict[str, int] = {}
    meta = await anyio.to_thread.run_sync(_read_meta_sync, run_dir / "meta.json")
    global_rows = await read_arrow(run_dir / "global.arrow")
    cutoff_step = _warmup_cutoff_step(meta, global_rows)

    if global_rows:
        global_steps = [
            int(r["step"]) if r.get("step") is not None else i for i, r in enumerate(global_rows)
        ]
        grad_norms = [r.get("grad_norm_before_clip") for r in global_rows]
        if any(v is not None for v in grad_norms):
            # first_crossing_step returns a row index; report the training step.
            idx = first_crossing_step(
                [v or 0.0 for v in grad_norms],
                warmup=_warmup_index(global_steps, cutoff_step),
            )
            if idx is not None:
                fired["grad_norm"] = global_steps[idx]

        # Loss signal: a spike recorded by the detector (or a 10x loss jump in
        # the last row, which is what the objective explosion definition uses
        # across the experiments).
        spikes = await get_spike_steps(run_dir)
        if spikes:
            fired["loss"] = min(spikes)
        elif global_rows:
            last_loss = global_rows[-1].get("loss")
            last_step = global_rows[-1].get("step")
            if last_loss is not None and last_step is not None:
                base_mean = sum((r.get("loss") or 0.0) for r in global_rows[:40]) / min(
                    40, len(global_rows)
                )
                if base_mean > 0 and last_loss > 10.0 * base_mean:
                    fired["loss"] = int(last_step)

    # Kurtosis from layer arrows (act_kurtosis, when recorded).
    kurtosis_values: list[float] = []
    kurtosis_steps: list[int] = []
    layers_dir = run_dir / "layers"
    if await anyio.to_thread.run_sync(layers_dir.exists):
        files = await anyio.to_thread.run_sync(lambda: sorted(layers_dir.glob("*.arrow"))[:5])
        for arrow_file in files:
            rows = await read_arrow(arrow_file)
            values = [r.get("act_kurtosis") for r in rows]
            if any(v is not None for v in values):
                kurtosis_values = [v or 0.0 for v in values]
                kurtosis_steps = [int(r.get("step", i)) for i, r in enumerate(rows)]
                break
    if kurtosis_values:
        idx = first_crossing_step(
            kurtosis_values,
            warmup=_warmup_index(kurtosis_steps, cutoff_step),
        )
        if idx is not None:
            fired["kurtosis"] = kurtosis_steps[idx]

    # Concentration from moe.arrow.
    moe_rows = await read_arrow(run_dir / "moe.arrow")
    if moe_rows:
        by_step: dict[int, float] = {}
        for row in moe_rows:
            shares = row.get("shares") or []
            step = row.get("step")
            if shares and step is not None:
                by_step[step] = max(by_step.get(step, 0.0), max(shares))
        concentration_steps = sorted(by_step)
        concentration_values = [by_step[s] for s in concentration_steps]
        idx = first_crossing_step(
            concentration_values,
            warmup=_warmup_index(concentration_steps, cutoff_step),
        )
        if idx is not None:
            fired["concentration"] = concentration_steps[idx]

    # Chronological order: earliest crossing step first.
    fired_names = sorted(fired, key=lambda name: fired[name])

    # Objective explosion step (same definition as the verification
    # experiments): first non-finite loss or a loss > 10x baseline mean.
    explosion_step = None
    if global_rows:
        base_mean = sum((r.get("loss") or 0.0) for r in global_rows[:40]) / min(
            40, len(global_rows)
        )
        for row in global_rows:
            loss = row.get("loss")
            step = row.get("step")
            if step is None:
                continue
            if (
                loss is None
                or not math.isfinite(loss)
                or (base_mean > 0 and loss > 10.0 * base_mean)
            ):
                explosion_step = int(step)
                break

    has_spike = ("loss" in fired) or (explosion_step is not None)
    classifications: dict[str, str] = {}
    for name, step in fired.items():
        if name == "loss":
            classifications[name] = "warning"
        else:
            classifications[name] = classify_signal_crossing(global_rows, step, has_spike=has_spike)

    return {
        "fired": fired_names,
        "first": fired_names[0] if fired_names else None,
        "first_steps": fired,
        "classifications": classifications,
        "explosion_step": explosion_step,
    }


__all__ = [
    "read_arrow",
    "read_arrow_sync",
    "get_spike_steps",
    "first_crossing_step",
    "classify_signal_crossing",
    "run_signal_signature",
]
