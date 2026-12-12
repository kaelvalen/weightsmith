"""Python node (escape hatch): a user nn.Module plus a shape contract.

The user writes::

    class Block(nn.Module):
        outputs = ("out",)            # optional, default ("out",)
        def __init__(self, dim): ...
        def forward(self, x, mask=None): ...   # parameters → input ports
        @staticmethod
        def infer_shape(inputs):      # {"x": ["B", "T", 256]} → {"out": [...]} or a list
            return {"out": inputs["x"]}

``infer_shape`` may also be a module-level function. It runs on symbolic
shapes; the module itself is then checked on the meta device with fake
tensors, so no memory is allocated and no weights are initialised.

Code is statically checked with an AST allowlist before execution and runs in
an isolated worker process with restricted builtins, core-dump limits,
and a per-request wall-clock timeout. Set ``WEIGHTSMITH_UNSAFE_PYTHON_NODE=1``
(or ``SandboxBridge(allow_unsafe=True)``) to opt out of the static and builtin
restrictions for trusted local scripts.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import threading
from typing import Any

from .shapes import ShapeError, TensorType

TIMEOUT_S = 30.0
MAX_CODE_BYTES = 100_000


class SafetyError(ValueError):
    """Raised when PythonNode code violates the static safety policy."""


ALLOWED_IMPORTS: frozenset[str] = frozenset({
    "__future__",
    "cmath",
    "collections",
    "dataclasses",
    "einops",
    "enum",
    "functools",
    "itertools",
    "math",
    "numbers",
    "numpy",
    "operator",
    "random",
    "statistics",
    "time",
    "torch",
    "typing",
})

BLOCKED_IMPORT_PREFIXES: tuple[str, ...] = (
    "torch.distributed",
    "torch.hub",
    "torch.jit.mobile",
    "torch.multiprocessing",
    "torch.package",
    "torch.serialization",
)

BLOCKED_NAMES: frozenset[str] = frozenset({
    "__builtins__",
    "__cached__",
    "__file__",
    "__import__",
    "__loader__",
    "__package__",
    "__spec__",
    "breakpoint",
    "compile",
    "delattr",
    "eval",
    "exec",
    "getattr",
    "globals",
    "locals",
    "memoryview",
    "open",
    "setattr",
})

BLOCKED_CALLS: frozenset[str] = BLOCKED_NAMES | frozenset({
    "dir",
    "exit",
    "help",
    "input",
    "quit",
    "vars",
})

SAFE_DUNDER_ATTRS: frozenset[str] = frozenset({
    "__annotations__",
    "__call__",
    "__doc__",
    "__getitem__",
    "__init__",
    "__iter__",
    "__len__",
    "__name__",
    "__next__",
    "__repr__",
    "__setitem__",
    "__str__",
})

BLOCKED_TORCH_ATTRS: frozenset[str] = frozenset({
    "hub",
    "load",
    "save",
})


def _check_import_name(name: str, lineno: int) -> None:
    for prefix in BLOCKED_IMPORT_PREFIXES:
        if name == prefix or name.startswith(prefix + "."):
            raise SafetyError(f"line {lineno}: import of {name!r} is not allowed")
    root = name.split(".", 1)[0]
    if root not in ALLOWED_IMPORTS:
        raise SafetyError(
            f"line {lineno}: import of {name!r} is not allowed "
            f"(allowed top-level modules: {', '.join(sorted(ALLOWED_IMPORTS))})"
        )


def check_code(code: str) -> None:
    """Validate user PythonNode source with a static AST safety policy.

    Raises ``SyntaxError`` for invalid Python syntax and ``SafetyError`` for
    disallowed imports, builtins, or dunder-escape attribute access.
    """
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        raise SafetyError(f"code exceeds maximum size of {MAX_CODE_BYTES} bytes")
    tree = ast.parse(code, filename="<python node>")
    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 1)
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_import_name(alias.name, lineno)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                raise SafetyError(f"line {lineno}: relative imports are not allowed")
            _check_import_name(node.module, lineno)
            for alias in node.names:
                _check_import_name(f"{node.module}.{alias.name}", lineno)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and node.id in BLOCKED_NAMES:
                raise SafetyError(f"line {lineno}: access to {node.id!r} is not allowed")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                raise SafetyError(f"line {lineno}: call to {node.func.id}() is not allowed")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__") and attr not in SAFE_DUNDER_ATTRS:
                raise SafetyError(f"line {lineno}: access to dunder attribute {attr!r} is not allowed")
            if isinstance(node.value, ast.Name) and node.value.id == "torch" and attr in BLOCKED_TORCH_ATTRS:
                raise SafetyError(f"line {lineno}: access to torch.{attr} is not allowed")


_WORKER_TEMPLATE = r"""
import builtins, inspect, json, sys, traceback
import torch
from torch import nn
import torch.nn.functional as F

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass

ALLOWED_IMPORTS = frozenset(__ALLOWED_IMPORTS__)
BLOCKED_IMPORT_PREFIXES = __BLOCKED_IMPORT_PREFIXES__

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("relative imports are not allowed")
    for prefix in BLOCKED_IMPORT_PREFIXES:
        if name == prefix or name.startswith(prefix + "."):
            raise ImportError(f"import of {name!r} is not allowed")
    root = name.split(".", 1)[0]
    if root not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name!r} is not allowed")
    if fromlist:
        for item in fromlist:
            full = f"{name}.{item}"
            for prefix in BLOCKED_IMPORT_PREFIXES:
                if full == prefix or full.startswith(prefix + "."):
                    raise ImportError(f"import of {full!r} is not allowed")
    return builtins.__import__(name, globals, locals, fromlist, level)

_SAFE_BUILTIN_NAMES = (
    "__build_class__", "abs", "all", "any", "bin", "bool", "bytes", "callable",
    "chr", "classmethod", "complex", "dict", "divmod", "enumerate", "filter",
    "float", "format", "frozenset", "hasattr", "hash", "hex", "id", "int",
    "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min",
    "next", "object", "oct", "ord", "pow", "print", "property", "range",
    "repr", "reversed", "round", "set", "slice", "sorted", "staticmethod",
    "str", "sum", "super", "tuple", "type", "zip",
    "Ellipsis", "False", "None", "NotImplemented", "True",
)
_SAFE_BUILTINS = {k: getattr(builtins, k) for k in _SAFE_BUILTIN_NAMES if hasattr(builtins, k)}
for _k, _v in vars(builtins).items():
    if isinstance(_v, type) and issubclass(_v, BaseException):
        _SAFE_BUILTINS[_k] = _v
_SAFE_BUILTINS["__import__"] = _safe_import

DT = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16, "i64": torch.long, "i32": torch.int32, "bool": torch.bool}
RDT = {v: k for k, v in DT.items()}

def load(req):
    ns = {"torch": torch, "nn": nn, "F": F, "__name__": "ws_python_node"}
    if not req.get("allow_unsafe", False):
        ns["__builtins__"] = _SAFE_BUILTINS
    exec(compile(req["code"], "<python node>", "exec"), ns)
    def is_module(v):
        return isinstance(v, type) and issubclass(v, nn.Module) and v.__module__ == "ws_python_node"

    name = req.get("class_name") or "Block"
    cls = ns.get(name)
    if not is_module(cls):
        # the class name is stale (e.g. pasted code): take the one class that carries the contract
        mods = [v for v in ns.values() if is_module(v)]
        contract = [v for v in mods if hasattr(v, "infer_shape")] or (mods if "infer_shape" in ns else [])
        if len(contract) == 1:
            cls = contract[0]
        elif not mods:
            raise ValueError("the code defines no nn.Module class")
        else:
            names = ", ".join(v.__name__ for v in (contract or mods))
            raise ValueError(f"class {name!r} not found; set class_name to one of: {names}")
    infer = getattr(cls, "infer_shape", None) or ns.get("infer_shape")
    if infer is None:
        raise ValueError("define infer_shape(inputs) on the class or at module level")
    return cls, infer

def signature(cls):
    params = list(inspect.signature(cls.forward).parameters.values())[1:]
    ins, opt = [], []
    for p in params:
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        ins.append(p.name)
        if p.default is not inspect.Parameter.empty:
            opt.append(p.name)
    ctor = {}
    for p in list(inspect.signature(cls.__init__).parameters.values())[1:]:
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        d = p.default
        ctor[p.name] = None if d is inspect.Parameter.empty else (d if isinstance(d, (int, float, str, bool, type(None))) else repr(d))
    return {"inputs": ins, "optional": opt, "outputs": list(getattr(cls, "outputs", ("out",))),
            "class_name": cls.__name__, "init_params": ctor}

def concrete(shape, probe):
    out = []
    for d in shape:
        if isinstance(d, int):
            out.append(d)
        else:
            out.append(probe.setdefault(d, 2 if d == "B" else 8))
    return out

LAST = {}


def run(req):
    LAST.clear()
    cls, infer = load(req)
    sig = signature(cls)
    LAST["signature"] = sig  # returned even if the constructor or the check fails
    res = {"signature": sig}
    init = req.get("init") or {}
    accepted = res["signature"]["init_params"]
    unknown = [k for k in init if k not in accepted]
    if unknown:
        raise ValueError(f"init has {', '.join(unknown)}, which {cls.__name__}() does not take (it takes: {', '.join(accepted) or 'nothing'})")
    with torch.device("meta"):
        mod = cls(**init)
    res["signature"]["params"] = sum(p.numel() for p in mod.parameters())
    if req["op"] == "signature":
        return res
    ins = req["inputs"]
    shapes = {k: v["shape"] for k, v in ins.items()}
    out = infer(shapes)
    if not isinstance(out, dict):
        out = {sig["outputs"][0]: out}
    first_dtype = next(iter(ins.values()))["dtype"] if ins else "f32"
    outs = {}
    for k, v in out.items():
        if isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], str):
            outs[k] = {"shape": list(v[0]), "dtype": v[1]}
        else:
            outs[k] = {"shape": list(v), "dtype": first_dtype}
    missing = set(sig["outputs"]) - set(outs)
    if missing:
        raise ValueError(f"infer_shape did not return outputs: {', '.join(sorted(missing))}")
    res["outputs"] = outs
    # meta-device check: the module must agree with its own contract
    probe = {}
    with torch.device("meta"):
        fake = {k: torch.empty(concrete(v["shape"], probe), dtype=DT[v["dtype"]]) for k, v in ins.items()}
        got = mod(**fake)
    if not isinstance(got, dict):
        got = {sig["outputs"][0]: got}
    for k, v in outs.items():
        want = concrete(v["shape"], dict(probe))
        have = list(got[k].shape)
        if want != have:
            raise ValueError(f"forward returned {k} with shape {have}, infer_shape says {want} (probe {probe})")
    return res

for line in sys.stdin:
    req = json.loads(line)
    try:
        resp = {"ok": True, **run(req)}
    except Exception as e:
        tb = traceback.format_exc(limit=-3)
        resp = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": tb, **LAST}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""

_WORKER = (
    _WORKER_TEMPLATE
    .replace("__ALLOWED_IMPORTS__", repr(sorted(ALLOWED_IMPORTS)))
    .replace("__BLOCKED_IMPORT_PREFIXES__", repr(BLOCKED_IMPORT_PREFIXES))
)


class SandboxBridge:
    """Persistent worker process + result cache. Thread-safe."""

    def __init__(self, timeout: float = TIMEOUT_S, allow_unsafe: bool | None = None):
        self.timeout = timeout
        self.allow_unsafe = (
            os.environ.get("WEIGHTSMITH_UNSAFE_PYTHON_NODE") == "1"
            if allow_unsafe is None
            else allow_unsafe
        )
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}

    def _ensure(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _WORKER],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        return self._proc

    def _request(self, req: dict[str, Any]) -> dict[str, Any]:
        payload = {**req, "allow_unsafe": self.allow_unsafe}
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        if not self.allow_unsafe:
            try:
                check_code(req.get("code", ""))
            except (SafetyError, SyntaxError) as e:
                resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                self._cache[key] = resp
                return resp
        with self._lock:
            proc = self._ensure()
            assert proc.stdin and proc.stdout
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            result: list[str] = []
            reader = threading.Thread(target=lambda: result.append(proc.stdout.readline()), daemon=True)  # type: ignore[union-attr]
            reader.start()
            reader.join(self.timeout)
            if not result or not result[0]:
                proc.kill()
                self._proc = None
                resp = {"ok": False, "error": f"python node timed out after {self.timeout:.0f}s or crashed"}
            else:
                resp = json.loads(result[0])
        self._cache[key] = resp
        if len(self._cache) > 512:
            self._cache.pop(next(iter(self._cache)))
        return resp

    def _base(self, params: dict[str, Any], op: str) -> dict[str, Any]:
        return {"op": op, "code": params.get("code", ""), "class_name": params.get("class_name") or "Block", "init": params.get("init") or {}}

    def signature(self, params: dict[str, Any]) -> dict[str, Any]:
        resp = self._request(self._base(params, "signature"))
        if not resp["ok"]:
            raise ShapeError(resp["error"])
        return resp["signature"]

    def infer(self, params: dict[str, Any], ins: dict[str, TensorType]) -> dict[str, TensorType]:
        req = self._base(params, "infer")
        req["inputs"] = {k: v.to_json() for k, v in ins.items()}
        resp = self._request(req)
        if not resp["ok"]:
            raise ShapeError(resp["error"])
        return {k: TensorType(v["shape"], v["dtype"]) for k, v in resp["outputs"].items()}

    def analyze(self, params: dict[str, Any], ins: dict[str, dict] | None = None) -> dict[str, Any]:
        """Raw worker response, for the Python node editor."""
        req = self._base(params, "infer" if ins else "signature")
        if ins:
            req["inputs"] = ins
        return self._request(req)

    def close(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc = None


_default: SandboxBridge | None = None


def default_bridge() -> SandboxBridge:
    global _default
    if _default is None:
        _default = SandboxBridge()
    return _default
