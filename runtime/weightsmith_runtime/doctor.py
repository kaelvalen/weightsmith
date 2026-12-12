"""Environment diagnostic report for ``weightsmith doctor``."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from .store import Store

REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("numpy", "numpy"),
    ("pyarrow", "pyarrow"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("pyyaml", "yaml"),
    ("jsonschema", "jsonschema"),
    ("trainscope", "trainscope"),
)

OPTIONAL_GROUPS: dict[str, tuple[tuple[str, str], ...]] = {
    "hf": (
        ("transformers", "transformers"),
        ("safetensors", "safetensors"),
        ("huggingface-hub", "huggingface_hub"),
        ("tokenizers", "tokenizers"),
    ),
    "data": (
        ("pandas", "pandas"),
        ("pillow", "PIL"),
        ("datasets", "datasets"),
    ),
    "onnx": (
        ("onnx", "onnx"),
        ("onnxscript", "onnxscript"),
        ("onnxruntime", "onnxruntime"),
    ),
}

MIN_FREE_GB = 2.0


def _pkg_status(dist_name: str, import_name: str) -> dict[str, Any]:
    try:
        mod = importlib.import_module(import_name)
    except (ImportError, OSError) as e:
        return {"installed": False, "version": None, "error": f"{type(e).__name__}: {e}"}
    version: str | None = None
    try:
        version = importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        version = getattr(mod, "__version__", None)
    return {"installed": True, "version": version}


def _torch_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_version": None,
        "cuda_available": False,
        "mps_available": False,
        "devices": [],
        "accelerator": "none",
    }
    try:
        import torch
    except (ImportError, OSError) as e:
        info["error"] = f"{type(e).__name__}: {e}"
        return info

    info["installed"] = True
    info["version"] = torch.__version__
    info["cuda_version"] = getattr(torch.version, "cuda", None)
    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    info["cuda_available"] = cuda_ok
    info["mps_available"] = mps_ok

    if cuda_ok:
        info["accelerator"] = "cuda"
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            info["devices"].append({
                "index": idx,
                "name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "bf16": bf16_ok,
            })
    elif mps_ok:
        info["accelerator"] = "mps"
    else:
        info["accelerator"] = "cpu"
    return info


def _workspace_info(workspace: Path | None) -> dict[str, Any]:
    root = Store(workspace).root
    writable = False
    error: str | None = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe = root / ".doctor_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        writable = True
    except OSError as e:
        error = f"{type(e).__name__}: {e}"

    free_gb: float | None = None
    try:
        usage = shutil.disk_usage(root if root.exists() else root.parent)
        free_gb = round(usage.free / (1024**3), 2)
    except OSError:
        free_gb = None

    return {
        "path": str(root),
        "writable": writable,
        "free_gb": free_gb,
        "error": error,
    }


def collect_report(workspace: Path | None = None) -> dict[str, Any]:
    """Collect a structured environment and dependency report."""
    try:
        ws_version = importlib.metadata.version("weightsmith")
    except importlib.metadata.PackageNotFoundError:
        ws_version = "dev"

    required = {dist: _pkg_status(dist, mod) for dist, mod in REQUIRED_PACKAGES}
    optional = {
        group: {dist: _pkg_status(dist, mod) for dist, mod in pkgs}
        for group, pkgs in OPTIONAL_GROUPS.items()
    }
    torch_info = _torch_info()
    ws_info = _workspace_info(workspace)
    unsafe_pynode = os.environ.get("WEIGHTSMITH_UNSAFE_PYTHON_NODE") == "1"

    tools = {name: shutil.which(name) for name in ("uv", "node", "pnpm", "git")}

    errors: list[str] = []
    warnings: list[str] = []

    for pkg, st in required.items():
        if not st["installed"]:
            errors.append(f"missing required package: {pkg}")
    if not ws_info["writable"]:
        errors.append(f"workspace not writable: {ws_info['path']} ({ws_info['error']})")

    if torch_info["installed"] and torch_info["accelerator"] == "cpu":
        warnings.append("PyTorch is running CPU-only (no CUDA or MPS device available)")
    if ws_info["free_gb"] is not None and ws_info["free_gb"] < MIN_FREE_GB:
        warnings.append(f"low disk space in workspace: {ws_info['free_gb']:.2f} GB free")
    if unsafe_pynode:
        warnings.append("WEIGHTSMITH_UNSAFE_PYTHON_NODE=1 is set (PythonNode AST/builtin sandbox disabled)")

    return {
        "ok": len(errors) == 0,
        "weightsmith_version": ws_version,
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "torch": torch_info,
        "packages": {"required": required, "optional": optional},
        "workspace": ws_info,
        "sandbox": {"unsafe_override": unsafe_pynode},
        "tools": tools,
        "warnings": warnings,
        "errors": errors,
    }


def format_report(report: dict[str, Any]) -> str:
    """Format a ``collect_report`` dictionary for terminal output."""
    lines: list[str] = []
    py = report["python"]
    plat = report["platform"]
    lines.append(
        f"weightsmith {report['weightsmith_version']} · Python {py['version']} · "
        f"{plat['system']} {plat['machine']}"
    )

    t = report["torch"]
    if t["installed"]:
        acc = t["accelerator"]
        cuda_tag = f" (CUDA {t['cuda_version']})" if t["cuda_version"] else ""
        lines.append(f"torch       ok     {t['version']}{cuda_tag} · accelerator={acc}")
        for d in t["devices"]:
            bf16 = "bf16" if d["bf16"] else "no-bf16"
            lines.append(
                f"  gpu:{d['index']}     ok     {d['name']} · {d['vram_gb']:.2f} GB · "
                f"sm_{d['compute_capability'].replace('.', '')} · {bf16}"
            )
    else:
        lines.append(f"torch       FAIL   not installed ({t.get('error', '')})")

    req = report["packages"]["required"]
    missing_req = [k for k, v in req.items() if not v["installed"]]
    if missing_req:
        lines.append(f"required    FAIL   missing: {', '.join(missing_req)}")
    else:
        versions = ", ".join(f"{k} {v['version'] or '?'}" for k, v in req.items() if k != "torch")
        lines.append(f"required    ok     {versions}")

    for group, pkgs in report["packages"]["optional"].items():
        missing = [k for k, v in pkgs.items() if not v["installed"]]
        if not missing:
            lines.append(f"extra[{group:4}] ok     all installed")
        else:
            lines.append(f"extra[{group:4}] opt    missing {', '.join(missing)} (uv sync --extra {group})")

    ws = report["workspace"]
    free = f"{ws['free_gb']:.2f} GB free" if ws["free_gb"] is not None else "unknown free space"
    ws_status = "ok" if ws["writable"] else "FAIL"
    lines.append(f"workspace   {ws_status:6} {ws['path']} ({free})")

    sb = "WARN (unsafe override active)" if report["sandbox"]["unsafe_override"] else "ok (AST + restricted builtins)"
    lines.append(f"sandbox     {sb}")

    found_tools = [k for k, v in report["tools"].items() if v]
    lines.append(f"tools       ok     {', '.join(found_tools) if found_tools else 'none'}")

    for w in report["warnings"]:
        lines.append(f"warning     {w}")
    for e in report["errors"]:
        lines.append(f"error       {e}")

    lines.append("status      ok" if report["ok"] else "status      FAILED")
    return "\n".join(lines)
