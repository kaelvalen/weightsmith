"""The training template's LR range test: smoothing, divergence stop, the suggested lr."""

import ast
import math
import types
from importlib import resources


def _train():
    """LRFind alone: train.py imports the run's generated model.py, so the class is lifted out of the source."""
    src = (resources.files("weightsmith_codegen") / "templates" / "train.py").read_text()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "LRFind")
    ns: dict = {"math": math}
    exec(compile(ast.Module([cls], []), "train.py", "exec"), ns)  # noqa: S102 - our own template
    return types.SimpleNamespace(LRFind=ns["LRFind"])


def test_lr_find_suggests_a_tenth_of_the_minimum_and_stops_on_divergence():
    t = _train()
    f = t.LRFind()
    lrs = [1e-6 * 10 ** (i / 10) for i in range(60)]  # 1e-6 … 1e-0.1
    stopped = None
    for i, lr in enumerate(lrs):
        # a valley at lr 1e-3, then a blow-up
        loss = 2.0 + (math.log10(lr) + 3) ** 2 if lr <= 1e-2 else 2.0 + 10 ** (math.log10(lr) + 3)
        if f.add(lr, loss):
            stopped = i
            break
    assert stopped is not None and lrs[stopped] > 1e-2  # it ran past the valley, then quit
    r = f.result()
    assert 1e-4 < r["lr_at_min"] < 1e-2 and r["suggestion"] == r["lr_at_min"] / 10


def test_lr_find_non_finite_loss_ends_the_sweep():
    f = _train().LRFind()
    assert f.add(1e-3, float("nan"))
    assert f.result()["suggestion"] is None
