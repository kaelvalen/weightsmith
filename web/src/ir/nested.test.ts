import { describe, expect, it } from "vitest";
import { analyze } from "./analyze";
import { groupInScope, insertBlock } from "./ops";
import type { Graph } from "./types";

const outer = (): Graph =>
  ({
    schema: 1,
    nodes: [
      { id: "x", type: "Input", params: { shape: ["B", 8], field: "x" } },
      { id: "blk", type: "Subgraph", params: { graph: "outer", repeat: 1 } },
      { id: "out", type: "Output" },
    ],
    edges: [["x.out", "blk.x"], ["blk.out", "out.in"]],
    subgraphs: {
      outer: {
        nodes: [
          { id: "x", type: "Input", params: { shape: ["B", 8] } },
          { id: "a", type: "Linear", params: { in: 8, out: 8 } },
          { id: "b", type: "GELU" },
          { id: "out", type: "Output" },
        ],
        edges: [["x.out", "a.in"], ["a.out", "b.in"], ["b.out", "out.in"]],
      },
    },
  }) as any;

describe("blocks inside blocks", () => {
  it("groups a selection inside a block into a new block that the outer one instantiates", () => {
    const g = outer();
    const ports = analyze(g).subgraphs.outer.ports;
    const next = groupInScope(g, "outer", ["a", "b"], "inner", (ref) => ports[ref] as any);
    expect(next.subgraphs!.inner.nodes.map((n) => n.id)).toEqual(expect.arrayContaining(["a", "b"]));
    expect(next.subgraphs!.outer.nodes.some((n) => n.type === "Subgraph" && (n.params as any).graph === "inner")).toBe(true);
    expect(next.nodes.map((n) => n.id)).toEqual(["x", "blk", "out"]); // the top level is untouched
    const a = analyze(next);
    expect(a.issues.filter((i) => i.severity === "error")).toEqual([]);
    expect(a.ports["blk.out"].shape).toEqual(["B", 8]);
  });

  it("adds a library block inside the block being edited", () => {
    const block = { nodes: [{ id: "x", type: "Input", params: { shape: ["B", 8] } }, { id: "out", type: "Output" }], edges: [["x.out", "out.in"]] };
    const [next, id] = insertBlock(outer(), "outer", "skip", block, { x: 0, y: 0 });
    expect(next.subgraphs!.outer.nodes.find((n) => n.id === id)?.type).toBe("Subgraph");
    expect(next.nodes.some((n) => n.id === id)).toBe(false);
  });
});
