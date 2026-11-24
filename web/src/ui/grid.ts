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
