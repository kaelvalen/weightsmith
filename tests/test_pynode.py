import pytest
from conftest import load_example
from weightsmith_core import pynode, validate

GOOD = """
class Gate(nn.Module):
    outputs = ("out", "gate")
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
    def forward(self, x, scale=None):
        g = torch.sigmoid(self.proj(x))
        return {"out": x * g, "gate": g.mean(-1)}
    @staticmethod
    def infer_shape(inputs):
        x = inputs["x"]
        return {"out": x, "gate": x[:-1]}
"""

LIAR = """
class Liar(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x[..., :2]
def infer_shape(inputs):
    return inputs["x"]
"""


@pytest.fixture(scope="module")
def bridge():
    b = pynode.SandboxBridge(timeout=60)
    yield b
    b.close()


def test_signature_from_forward_and_outputs(bridge):
    sig = bridge.signature({"code": GOOD, "class_name": "Gate", "init": {"dim": 16}})
    assert sig["inputs"] == ["x", "scale"] and sig["optional"] == ["scale"]
    assert sig["outputs"] == ["out", "gate"]
    assert sig["params"] == 16 * 16 + 16


def test_python_node_in_graph(bridge):
    g = {
        "schema": 1,
        "nodes": [
            {"id": "x", "type": "Input", "params": {"shape": ["B", "T", 16]}},
            {"id": "gate", "type": "PythonModule", "params": {"code": GOOD, "class_name": "Gate", "init": {"dim": 16}}},
            {"id": "head", "type": "Linear", "params": {"in": 16, "out": 2}},
            {"id": "loss", "type": "MSE"},
        ],
        "edges": [["x.out", "gate.x"], ["gate.out", "head.in"], ["head.out", "loss.pred"]],
    }
    a = validate.analyze(g, bridge)
    assert a.ok, a.issues
    assert a.ports["gate.gate"].shape == ["B", "T"]
    assert a.params["gate"].total == 272


def test_meta_check_catches_a_lying_contract(bridge):
    resp = bridge.analyze({"code": LIAR, "class_name": "Liar"}, {"x": {"shape": ["B", 8], "dtype": "f32"}})
    assert not resp["ok"] and "infer_shape says" in resp["error"]


def test_syntax_error_is_reported(bridge):
    resp = bridge.analyze({"code": "class X(:", "class_name": "X"})
    assert not resp["ok"] and "SyntaxError" in resp["error"]


def test_timeout_restarts_worker():
    b = pynode.SandboxBridge(timeout=3)
    try:
        resp = b.analyze({"code": "import time\ntime.sleep(30)\n", "class_name": "X"})
        assert not resp["ok"] and "timed out" in resp["error"]
        assert b.signature({"code": GOOD, "class_name": "Gate", "init": {"dim": 4}})["params"] == 20
    finally:
        b.close()


def test_memory_example_validates(bridge):
    a = validate.analyze(load_example("python_node_memory"), bridge)
    assert a.ok, a.issues


TWO_CLASSES = """
class Helper(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin = nn.Linear(dim, dim)
    def forward(self, x):
        return self.lin(x)

class MyBlock(nn.Module):
    def __init__(self, dim=8, heads=2):
        super().__init__()
        self.inner = Helper(dim)
    def forward(self, x):
        return x + self.inner(x)
    @staticmethod
    def infer_shape(inputs):
        return {"out": inputs["x"]}
"""


def test_pasted_code_with_stale_class_name(bridge):
    """The node template says class_name 'Block'; pasted code names its class differently."""
    sig = bridge.signature({"code": TWO_CLASSES, "class_name": "Block"})
    assert sig["class_name"] == "MyBlock"  # the class carrying infer_shape, not Helper
    assert sig["init_params"] == {"dim": 8, "heads": 2}
    resp = bridge.analyze({"code": TWO_CLASSES, "class_name": "MyBlock", "init": {"width": 3}})
    assert not resp["ok"] and "does not take" in resp["error"]
    assert resp["signature"]["class_name"] == "MyBlock"  # still returned, so the UI can fix init


def test_validator_flags_stale_class_name(bridge):
    g = {
        "schema": 1,
        "nodes": [
            {"id": "x", "type": "Input", "params": {"shape": ["B", 8]}},
            {"id": "py", "type": "PythonModule", "params": {"code": TWO_CLASSES, "class_name": "Block"}},
            {"id": "loss", "type": "MSE"},
        ],
        "edges": [["x.out", "py.x"], ["py.out", "loss.pred"]],
    }
    a = validate.analyze(g, bridge)
    assert any(i.code == "python_node" and "MyBlock" in i.message for i in a.errors)
    g["nodes"][1]["params"]["class_name"] = "MyBlock"
    assert validate.analyze(g, bridge).ok


@pytest.mark.parametrize("bad_code", [
    "import os\n",
    "import subprocess\n",
    "import socket\n",
    "import pathlib\n",
    "import ctypes\n",
    "import shutil\n",
    "import urllib.request\n",
    "from os import system\n",
    "from . import helper\n",
    "import torch.hub\n",
    "from torch import hub\n",
    "import torch.multiprocessing\n",
    "x = open('/etc/passwd').read()\n",
    "f = open\n",
    "eval('1+1')\n",
    "exec('pass')\n",
    "compile('pass', 'x', 'exec')\n",
    "__import__('os')\n",
    "getattr(object, '__subclasses__')\n",
    "setattr(object, 'x', 1)\n",
    "delattr(object, 'x')\n",
    "globals()\n",
    "locals()\n",
    "input()\n",
    "x = ().__class__.__bases__[0].__subclasses__()\n",
    "x = (lambda: 0).__globals__\n",
    "x = __builtins__\n",
    "torch.load('/tmp/a.pt')\n",
    "torch.save({}, '/tmp/a.pt')\n",
])
def test_safety_scanner_rejects_unsafe_code(bad_code):
    with pytest.raises(pynode.SafetyError):
        pynode.check_code(bad_code)


def test_safety_scanner_rejects_oversized_code():
    with pytest.raises(pynode.SafetyError):
        pynode.check_code("x = 1\n" * (pynode.MAX_CODE_BYTES // 5))


def test_safety_scanner_allows_legitimate_pytorch_code(bridge):
    code = """
import math
from typing import Optional
import torch.nn.functional as F

class ScaledBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = 1.0 / math.sqrt(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, input, mask: Optional[torch.Tensor] = None):
        self.eval()
        y = F.silu(self.proj(input)) * self.scale
        return y

    @staticmethod
    def infer_shape(inputs):
        return {"out": inputs["input"]}
"""
    pynode.check_code(code)
    sig = bridge.signature({"code": code, "class_name": "ScaledBlock", "init": {"dim": 8}})
    assert sig["inputs"] == ["input", "mask"]
    assert sig["params"] == 8 * 8 + 8


def test_unsafe_code_fails_fast_without_spawning_worker():
    b = pynode.SandboxBridge(timeout=10)
    try:
        resp = b.analyze({"code": "import os\nos.system('echo pwn')\n", "class_name": "X"})
        assert not resp["ok"]
        assert "SafetyError" in resp["error"]
        assert b._proc is None
    finally:
        b.close()


def test_allow_unsafe_opt_out():
    code = """
import sys

class SysAware(nn.Module):
    def __init__(self):
        super().__init__()
        self.tag = sys.platform
    def forward(self, x):
        return x
    @staticmethod
    def infer_shape(inputs):
        return {"out": inputs["x"]}
"""
    safe_bridge = pynode.SandboxBridge(timeout=10, allow_unsafe=False)
    unsafe_bridge = pynode.SandboxBridge(timeout=60, allow_unsafe=True)
    try:
        resp = safe_bridge.analyze({"code": code, "class_name": "SysAware"})
        assert not resp["ok"] and "SafetyError" in resp["error"]
        sig = unsafe_bridge.signature({"code": code, "class_name": "SysAware"})
        assert sig["class_name"] == "SysAware"
    finally:
        safe_bridge.close()
        unsafe_bridge.close()
