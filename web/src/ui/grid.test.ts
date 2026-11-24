import { describe, expect, it } from "vitest";
import { parseGrid } from "./grid";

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
