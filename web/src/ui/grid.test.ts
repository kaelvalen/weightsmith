import { describe, expect, it } from "vitest";
import { expandGrid, parseGrid, runSteps } from "./grid";

describe("parseGrid", () => {
  it("parses numbers, booleans and strings per line, and keeps linked paths as one key", () => {
    expect(parseGrid("train.optimizer.lr: 1e-3, 3e-4\nnode.fc1.out,node.fc2.in: 64, 128\ntrain.compile: true, false\ntrain.optimizer.name: adamw, sgd")).toEqual({
      "train.optimizer.lr": [0.001, 0.0003],
      "node.fc1.out,node.fc2.in": [64, 128],
      "train.compile": [true, false],
      "train.optimizer.name": ["adamw", "sgd"],
    });
  });
  it("skips blank lines and lines without values", () => {
    expect(parseGrid("\ntrain.seed:\nnot a line")).toEqual({});
  });
});

describe("expandGrid", () => {
  it("crosses keys in order, names runs like the daemon and resolves linked paths", () => {
    const runs = expandGrid({ "train.optimizer.lr": [0.1, 0.01], "node.fc1.out,node.fc2.in": [64, 128] });
    expect(runs.map((r) => r.name)).toEqual(["lr=0.1 · out=64", "lr=0.1 · out=128", "lr=0.01 · out=64", "lr=0.01 · out=128"]);
    expect(runs[1].set).toEqual([["train.optimizer.lr", 0.1], ["node.fc1.out", 128], ["node.fc2.in", 128]]);
  });
});

describe("runSteps", () => {
  it("follows train.py: max_steps wins, else batches per epoch over accum times epochs", () => {
    expect(runSteps({ batch_size: 10, epochs: 2 }, 95)).toBe(20);
    expect(runSteps({ batch_size: 10, grad_accum: 3 }, 95)).toBe(4);
    expect(runSteps({ batch_size: 10 }, 95, [["train.batch_size", 50]])).toBe(2);
    expect(runSteps({ max_steps: 7 }, 95)).toBe(7);
  });
});
