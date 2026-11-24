// A small project trains from the canvas; metrics stream in; the run lands in Runs.
import { api, check, open, stage } from "./lib.mjs";

const graph = {
  schema: 1, name: "e2e tiny",
  nodes: [
    { id: "x", type: "Input", params: { shape: ["B", 8] } },
    { id: "fc1", type: "Linear", params: { in: 8, out: 16 } },
    { id: "act", type: "GELU" },
    { id: "fc2", type: "Linear", params: { in: 16, out: 3 } },
    { id: "loss", type: "CrossEntropy" },
  ],
  edges: [["x.out", "fc1.in"], ["fc1.out", "act.in"], ["act.out", "fc2.in"], ["fc2.out", "loss.logits"]],
};
await api("/api/projects/e2e-tiny", { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify({
  name: "e2e tiny", active: "main", variants: { main: { graph, parent: null, created: Date.now() } },
  job: { data: { source: "synthetic", kind: "classification", n: 512, dim: 8, classes: 3 },
         train: { epochs: 3, batch_size: 32, log_every: 2, device: "cpu", precision: "f32" } } }) });

const { browser, page, errors } = await open("/?project=e2e-tiny");
await page.keyboard.press("Control+Enter");
for (let i = 0; i < 60; i++) {
  if (await page.getByText(/^completed$/).count()) break;
  await page.waitForTimeout(500);
}
check(await page.getByText(/^completed$/).count() > 0, "run completes from the canvas");
check(await page.locator("[data-testid=run-strip]", { hasText: "completed" }).count() === 1, "the run strip shows the run from any stage");
await stage(page, "Runs");
const lossFig = page.locator("figure", { hasText: "loss" }).first();
check((await lossFig.locator("canvas").count()) > 0 && Number(await lossFig.getAttribute("data-points")) > 0, "loss curve is drawn");
await page.waitForTimeout(500);
check(await page.locator("tbody tr").count() >= 1, "run is listed in Runs");
for (let i = 0; i < 20 && !(await page.locator("[data-testid=node-profile]").count()); i++) await page.waitForTimeout(300);
check(await page.locator("[data-testid=node-profile]", { hasText: "fc1" }).count() === 1, "the run's node profile lists where time goes");
await page.locator("[data-testid=node-profile] button", { hasText: "paint canvas" }).click();
await page.waitForTimeout(800);
check(await page.locator("[data-profile]").count() === 2, "paint canvas tints the two Linear nodes by their share of step time");
check(await page.locator(".react-flow__node", { hasText: "fc1" }).getByText(/% · .* ms/).count() === 1, "a painted node shows its share and time");
await stage(page, "Train");
for (let i = 0; i < 20 && !(await page.getByText(/FLOP$/).count()); i++) await page.waitForTimeout(300);
check(await page.getByText(/FLOP$/).count() === 1, "the budget shows the FLOPs of a training step");
await page.locator("textarea[aria-label='sweep grid']").fill("train.optimizer.lr: 0.02, 0.005");
await page.locator("button", { hasText: "Run 2 and compare" }).click();
for (let i = 0; i < 20 && !(await page.locator("[role=tab][aria-selected=true]", { hasText: "Compare" }).count()); i++) await page.waitForTimeout(300);
check(await page.locator("[role=tab][aria-selected=true]", { hasText: "Compare" }).count() === 1, "a sweep opens Compare");
for (let i = 0; i < 20 && (await page.locator("table tbody tr").count()) < 2; i++) await page.waitForTimeout(300);
check((await api("/api/runs?project=e2e-tiny")).filter((r) => r.name?.includes("lr=")).length === 2, "the sweep queued one run per value");
check(errors.length === 0, `no page errors (${errors.join(" | ")})`);
await browser.close();
