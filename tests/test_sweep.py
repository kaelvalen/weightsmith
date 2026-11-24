import pytest

from conftest import tiny_classifier
from weightsmith_runtime.sweep import MAX_RUNS, expand


def test_grid_expands_to_every_combination_with_names():
    out = expand(tiny_classifier(), {"train.optimizer.lr": [1e-3, 1e-4], "node.fc1.out": [16, 32]})
    assert [n for n, _ in out] == ["lr=0.001 · out=16", "lr=0.001 · out=32", "lr=0.0001 · out=16", "lr=0.0001 · out=32"]
    _, last = out[-1]
    assert last["train"]["optimizer"]["lr"] == 1e-4
    assert next(n for n in last["graph"]["nodes"] if n["id"] == "fc1")["params"]["out"] == 32
    assert next(n for n in tiny_classifier()["graph"]["nodes"] if n["id"] == "fc1")["params"]["out"] == 16  # input untouched


def test_linked_paths_take_the_same_value():
    (_, j), = expand(tiny_classifier(), {"node.fc1.out, node.fc2.in": [64]})
    nodes = {n["id"]: n["params"] for n in j["graph"]["nodes"] if "params" in n}
    assert nodes["fc1"]["out"] == nodes["fc2"]["in"] == 64


def test_bad_grids_are_refused():
    job = tiny_classifier()
    for grid, msg in [({"node.nope.out": [1]}, "no node"), ({"graph.x": [1]}, "sweep train"), ({"train.lr": []}, "non-empty"),
                      ({"train.seed": list(range(MAX_RUNS + 1))}, "at most")]:
        with pytest.raises(ValueError, match=msg):
            expand(job, grid)
