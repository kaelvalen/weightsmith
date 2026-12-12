// The Sweep panel's text, one "path: a, b, c" per line, as the grid the daemon expands (runtime/sweep.py).

const value = (v: string): any => (v === "true" ? true : v === "false" ? false : v !== "" && !Number.isNaN(Number(v)) ? Number(v) : v);

export function parseGrid(text: string): Record<string, any[]> {
  const grid: Record<string, any[]> = {};
  for (const line of text.split("\n")) {
    const i = line.indexOf(":");
    if (i < 0) continue;
    const vals = line.slice(i + 1).split(",").map((v) => v.trim()).filter(Boolean);
    if (vals.length) grid[line.slice(0, i).trim()] = vals.map(value);
  }
  return grid;
}

/** Every combination of the grid, in the daemon's order, with its run name (runtime/sweep.py `expand`). */
export function expandGrid(grid: Record<string, any[]>): { name: string; set: [string, any][] }[] {
  const keys = Object.keys(grid);
  if (!keys.length) return [];
  let combos: any[][] = [[]];
  for (const k of keys) combos = combos.flatMap((c) => grid[k].map((v) => [...c, v]));
  return combos.map((vals) => ({
    name: keys.map((k, i) => `${k.split(",")[0].split(".").pop()}=${vals[i]}`).join(" · "),
    // linked keys "a,b" set every path to the same value
    set: keys.flatMap((k, i) => k.split(",").map((p) => [p.trim(), vals[i]] as [string, any])),
  }));
}

/** Optimizer steps one run takes (train.py): max_steps, else ceil(ceil(train / batch) / accum) * epochs. */
export function runSteps(train: any, trainRows: number, set: [string, any][] = []): number {
  const t = { ...train };
  for (const [p, v] of set) if (p.startsWith("train.") && !p.slice(6).includes(".")) t[p.slice(6)] = v;
  if (t.max_steps) return Number(t.max_steps);
  const bs = Number(t.batch_size ?? 64);
  const accum = Number(t.grad_accum ?? 1);
  const batches = t.drop_last ? Math.floor(trainRows / bs) : Math.ceil(trainRows / bs);
  return Math.ceil(batches / accum) * Number(t.epochs ?? 1);
}
