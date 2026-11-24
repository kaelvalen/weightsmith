"""Sweeps: one run per combination of a small parameter grid, for the Compare tab.

A grid maps a path to the values it takes:
    train.optimizer.lr: [1e-3, 3e-4]     any key under train or data, dotted
    node.blocks.repeat: [2, 4, 6]        a node's parameter (top-level or inside a subgraph)
    node.fc1.out,node.fc2.in: [64, 128]  linked: every path takes the same value (a width that must agree)
"""

from __future__ import annotations

import copy
import itertools
from typing import Any

MAX_RUNS = 32


def _node(graph: dict, nid: str) -> dict:
    hits = [n for n in graph["nodes"] if n["id"] == nid]
    hits += [n for b in (graph.get("subgraphs") or {}).values() for n in b["nodes"] if n["id"] == nid]
    if not hits:
        raise ValueError(f"no node {nid!r}")
    if len(hits) > 1:
        raise ValueError(f"node id {nid!r} is in more than one body; sweep a parameter with a unique id")
    return hits[0]


def _set(job: dict, path: str, value: Any) -> None:
    head, *rest = path.split(".")
    if head == "node":
        if len(rest) != 2:
            raise ValueError(f"{path!r}: node paths are node.<id>.<param>")
        _node(job["graph"], rest[0]).setdefault("params", {})[rest[1]] = value
        return
    if head not in ("train", "data") or not rest:
        raise ValueError(f"{path!r}: sweep train.<key>, data.<key> or node.<id>.<param>")
    d = job.setdefault(head, {})
    for k in rest[:-1]:
        d = d.setdefault(k, {})
        if not isinstance(d, dict):
            raise ValueError(f"{path!r}: {k} is not a section")
    d[rest[-1]] = value


def expand(job: dict, grid: dict[str, list]) -> list[tuple[str, dict]]:
    """(name, job) per combination, in grid order; the name lists each swept value."""
    if not grid or any(not isinstance(v, list) or not v for v in grid.values()):
        raise ValueError("every grid entry needs a non-empty list of values")
    combos = list(itertools.product(*grid.values()))
    if len(combos) > MAX_RUNS:
        raise ValueError(f"{len(combos)} combinations; at most {MAX_RUNS} per sweep")
    out = []
    for values in combos:
        j = copy.deepcopy(job)
        for key, v in zip(grid, values):
            for path in key.split(","):
                _set(j, path.strip(), v)
        out.append((" · ".join(f"{k.split(',')[0].rsplit('.', 1)[-1]}={v}" for k, v in zip(grid, values)), j))
    return out
