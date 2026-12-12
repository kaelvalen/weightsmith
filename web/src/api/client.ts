// Thin client for the Weightsmith daemon (runtime/weightsmith_runtime/server.py).

import type { Graph } from "../ir/types";

export interface RunRecord {
  id: string;
  project: string | null;
  variant: string | null;
  name: string | null;
  graph_hash: string;
  config_hash: string;
  data_hash: string;
  seed: number;
  status: string;
  parent: string | null;
  ablation: { nodes: string[]; adapt: { node: string; index: number }[] } | null;
  created: number;
  updated: number;
  summary: Record<string, any>;
  error: Record<string, any> | null;
  existing?: boolean;
  job?: { graph: Graph; data: any; train: any; hashes: Record<string, string> };
  children?: string[];
}

export interface RunEvent {
  seq: number;
  ts: number;
  run: string;
  type: "status" | "metric" | "eval" | "log" | "error" | "checkpoint" | "gate" | "spike";
  [k: string]: any;
}

/** Daemon address: "" is the daemon that served this page; set another for a remote GPU (F6). */
export function daemonBase(): string {
  try {
    return (localStorage.getItem("weightsmith.daemon") ?? "").replace(/\/$/, "");
  } catch {
    return "";
  }
}

export function setDaemonBase(url: string) {
  try {
    if (url) localStorage.setItem("weightsmith.daemon", url.replace(/\/$/, ""));
    else localStorage.removeItem("weightsmith.daemon");
  } catch {
    /* storage unavailable */
  }
}

function wsUrl(path: string): string {
  const base = daemonBase();
  if (base) return base.replace(/^http/, "ws") + path;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${location.host}${path}`;
}

async function req<T>(method: string, path: string, body?: unknown): Promise<T> {
  const r = await fetch(daemonBase() + path, {
    method,
    headers: body !== undefined ? { "content-type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!r.ok) {
    let detail: any = await r.text();
    try {
      detail = JSON.parse(detail).detail ?? detail;
    } catch {
      /* plain text */
    }
    throw new ApiError(r.status, detail);
  }
  const ct = r.headers.get("content-type") ?? "";
  return (ct.includes("json") ? r.json() : r.text()) as Promise<T>;
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public detail: any,
  ) {
    super(typeof detail === "string" ? detail : (detail?.message ?? `HTTP ${status}`));
  }
}

export interface DataPreview {
  ok: boolean;
  error?: string;
  rows?: number;
  capped?: boolean;
  fields?: {
    name: string;
    shape: (number | string)[];
    dtype: string;
    peek: string;
    stats?: { min?: number | null; max?: number | null; unique?: number; nan?: number; inf?: number };
  }[];
  checks?: { ok: boolean; field: string; message: string; node?: string; have?: number[]; data_fix?: { label: string; patch: Record<string, unknown> } | null }[];
  samples?: Record<string, string>[];
  split?: { train: number; val: number; exact: boolean };
}

export interface Health {
  ok: boolean;
  workspace: string;
  workspace_label?: string;
  workspace_default?: boolean;
  workspace_exists?: boolean;
}

export interface Budget {
  ok: boolean;
  error?: string;
  dims?: Record<string, number>;
  flops?: { forward: number; micro_batch: number; step: number; per_sample: number; forward_by_node: Record<string, number> };
  memory?: { weights: number; grads: number; optimizer: number; activations: number; total: number };
  grad_checkpointing?: boolean;
}

export const api = {
  health: () => req<Health>("GET", "/api/health"),
  validate: (graph: Graph) => req<any>("POST", "/api/validate", { graph }),
  compile: (graph: Graph) => req<any>("POST", "/api/compile", { graph }),
  dataPreview: (data: any, graph?: Graph) => req<DataPreview>("POST", "/api/data/preview", { data, graph }),
  estimate: (graph: Graph, data: any, train: any) => req<Budget>("POST", "/api/estimate", { graph, data, train }),
  diff: (a: Graph, b: Graph) => req<{ same: boolean; changes: any[] }>("POST", "/api/diff", { a, b }),
  python: (params: any, inputs?: any) => req<any>("POST", "/api/python/analyze", { params, inputs }),
  projects: () =>
    req<{ slug: string; name: string; variants: string[]; updated: number; description?: string; params?: number; trainable?: number; thumb?: number[][] }[]>(
      "GET",
      "/api/projects",
    ),
  project: (slug: string) => req<any>("GET", `/api/projects/${slug}`),
  saveProject: (slug: string, p: any) => req<{ slug: string }>("PUT", `/api/projects/${slug}`, p),
  deleteProject: (slug: string) => req<any>("DELETE", `/api/projects/${slug}`),
  runs: (project?: string) => req<RunRecord[]>("GET", `/api/runs${project ? `?project=${encodeURIComponent(project)}` : ""}`),
  run: (id: string) => req<RunRecord>("GET", `/api/runs/${id}`),
  deleteRun: (id: string) => req<any>("DELETE", `/api/runs/${id}`),
  createRun: (body: { graph: Graph; data: any; train: any; init?: any; project?: string; variant?: string; name?: string; rerun?: boolean }) =>
    req<RunRecord>("POST", "/api/runs", body),
  sweep: (body: { graph: Graph; data: any; train: any; init?: any; project?: string; variant?: string; name?: string; grid: Record<string, any[]> }) =>
    req<RunRecord[]>("POST", "/api/sweep", body),
  events: (id: string, since = 0) => req<RunEvent[]>("GET", `/api/runs/${id}/events?since=${since}`),
  control: (id: string, cmd: string) => req<RunRecord>("POST", `/api/runs/${id}/control`, { cmd }),
  ablate: (id: string, nodes: string[], adapt: { node: string; index: number }[] = []) =>
    req<RunRecord>("POST", `/api/runs/${id}/ablate`, { nodes, adapt }),
  file: (id: string, name: string) => req<string>("GET", `/api/runs/${id}/files/${name}`),
  exportHfUrl: (id: string) => `${daemonBase()}/api/runs/${id}/export-hf`,
  exportUrl: (id: string, merge = false) => `${daemonBase()}/api/runs/${id}/export${merge ? "?merge=true" : ""}`,
  patchRun: (id: string, patch: { note?: string; name?: string }) => req<RunRecord>("PATCH", `/api/runs/${id}`, patch),
  generate: (id: string, body: { prompt: string; system?: string; adapters: boolean; max_new_tokens?: number }) =>
    req<{ text: string; adapters: boolean }>("POST", `/api/runs/${id}/generate`, body),
  importHf: (source: string, dtype = "bf16", name?: string) =>
    req<{ slug: string; weights: string; model_type: string; nodes: number }>("POST", "/api/import/hf", { source, dtype, name }),
};

/** Sequence-numbered run stream that resumes from the last seen seq after a drop. */
export function streamRun(id: string, since: number, onEvent: (e: RunEvent) => void): () => void {
  let last = since;
  let ws: WebSocket | null = null;
  let closed = false;
  let retry = 250;
  const open = () => {
    ws = new WebSocket(wsUrl(`/ws/runs/${id}?since=${last}`));
    ws.onmessage = (m) => {
      const ev = JSON.parse(m.data) as RunEvent;
      if (ev.seq <= last) return;
      last = ev.seq;
      retry = 250;
      onEvent(ev);
    };
    ws.onclose = () => {
      if (!closed) setTimeout(open, (retry = Math.min(retry * 2, 4000)));
    };
  };
  open();
  return () => {
    closed = true;
    ws?.close();
  };
}

export function streamStatus(onEvent: (e: RunEvent) => void): () => void {
  let ws: WebSocket | null = null;
  let closed = false;
  const open = () => {
    ws = new WebSocket(wsUrl("/ws/status"));
    ws.onmessage = (m) => onEvent(JSON.parse(m.data));
    ws.onclose = () => {
      if (!closed) setTimeout(open, 1500);
    };
  };
  open();
  return () => {
    closed = true;
    ws?.close();
  };
}
