import { Handle, NodeProps, Position } from "@xyflow/react";
import { memo, useState } from "react";
import type { Issue, ParamCount, Signature } from "../ir/analyze";
import type { TensorType } from "../ir/shapes";
import type { Node } from "../ir/types";
import { useStore } from "../state/store";

export interface NodeData extends Record<string, unknown> {
  node: Node;
  sig: Signature;
  ports: Record<string, TensorType | undefined>;
  issues: Issue[];
  count?: ParamCount;
  connected: Set<string>;
  inner?: { body: { nodes: Node[] }; analysis?: { ports?: Record<string, TensorType>; signatures?: Record<string, Signature> } };
}

/** The layers inside a block, listed in place (read-only; double-click opens the block to edit). */
function Peek({ inner }: { inner: NonNullable<NodeData["inner"]> }) {
  const rows = inner.body.nodes.filter((n) => n.type !== "Input" && n.type !== "Output");
  return (
    <div className="num mx-2 mb-1 border-t border-line pt-1 text-[10px] leading-3.5">
      {rows.map((n) => {
        const out = inner.analysis?.signatures?.[n.id]?.outputs?.[0];
        const t = out ? inner.analysis?.ports?.[`${n.id}.${out}`] : undefined;
        return (
          <div key={n.id} className="flex justify-between gap-2" title={n.type}>
            <span className="truncate">
              {n.label || n.id}
              {n.adapt?.length ? <span className="text-accent"> +{n.adapt.length}</span> : null}
            </span>
            <span className="shrink-0 text-muted">{t ? (t.shape.length ? t.shape.join("×") : "scalar") : n.type}</span>
          </div>
        );
      })}
    </div>
  );
}

export const NODE_W = 184;

const shape = (t?: TensorType) => (t ? (t.shape.length ? t.shape.join("×") : "scalar") : "");

function badge(a: NonNullable<Node["adapt"]>[number]) {
  if (a.kind === "lora") return `LoRA r${a.r ?? 8}${a.target && a.target !== "weight" ? ` ${a.target.replace("_proj", "")}` : ""}`;
  if (a.kind === "adapter") return `Adapter ${a.bottleneck ?? 64}`;
  return a.class_name ?? "custom";
}

function NodeViewImpl({ data, selected }: NodeProps & { data: NodeData }) {
  const { node, sig, ports, issues, connected, inner } = data;
  const [open, setOpen] = useState(false);
  const p = (node.params ?? {}) as Record<string, any>;
  const frozen = node.trainable === false;
  const errPorts = new Set(issues.filter((i) => i.port).map((i) => i.port!));
  // any error, port-level too (e.g. a shape mismatch after the Input changed), shows on the node itself
  const firstError = issues.find((i) => i.severity === "error");
  const nodeError = !!firstError;
  const kind =
    node.type === "Subgraph" ? `Subgraph · ${p.graph}${p.repeat > 1 ? ` · ${p.repeat}×${p.tie_weights ? " tied" : ""}` : ""}` : node.type === "PythonModule" ? `Python · ${p.class_name ?? ""}` : node.type;

  // trainscope on the canvas: tint by how far the node's layers drifted (z, 0..6), outline the spike source
  // only the active run's recording: it was computed for that run's graph
  const heat = useStore((s) => (s.diag.paint && s.diag.run === s.activeRun ? s.diag.heat[node.id] : undefined));
  const source = useStore((s) => s.diag.run === s.activeRun && s.diag.source === node.id);
  const tint = heat === undefined ? 0 : Math.round(Math.min(Math.max(heat / 6, 0), 1) * 45);
  // the active run's node profile: share of the step's time spent in this node (forward + backward)
  // numbers, not an object: a fresh object per selection would re-render every node on every store change
  const profMs = useStore((s): number | undefined => {
    const n = s.profPaint ? s.runs.find((r) => r.id === s.activeRun)?.summary?.profile?.nodes?.[node.id] : undefined;
    return n ? n.forward_ms + n.backward_ms : undefined;
  });
  const stepMs = useStore((s): number | undefined => s.runs.find((r) => r.id === s.activeRun)?.summary?.profile?.step_ms);
  const prof = profMs !== undefined && stepMs ? { ms: profMs, share: profMs / stepMs } : undefined;
  const profTint = prof ? Math.round(Math.min(Math.max(prof.share, 0), 1) * 60) : 0;
  const border = selected ? "var(--accent)" : nodeError || source ? "var(--error)" : frozen ? "var(--muted)" : "var(--ink)";
  const slot = (i: number, n: number) => `calc(${(100 * i) / n}% + 12px)`;

  const portRow = (names: string[], dir: "in" | "out") => (
    <div className="num flex h-4 text-label">
      {names.map((port) => {
        const t = ports[`${node.id}.${port}`];
        const opt = sig.optional.includes(port);
        return (
          <span
            key={port}
            className={`min-w-0 flex-1 truncate pl-5 ${errPorts.has(port) ? "text-error" : "text-muted"}`}
            title={`${dir} ${port} ${shape(t)}`}
          >
            {names.length > 1 || opt ? <span className="mr-1">{port}{opt ? "?" : ""}</span> : null}
            <span className={errPorts.has(port) ? "" : "text-ink"}>{shape(t) || (opt && dir === "in" ? "dataset" : "")}</span>
          </span>
        );
      })}
    </div>
  );

  return (
    <div
      className="relative bg-surface"
      data-paint={heat === undefined ? undefined : heat.toFixed(1)}
      data-profile={prof ? prof.share.toFixed(3) : undefined}
      data-spike-source={source || undefined}
      title={source ? "trainscope: this node's layers crossed 3σ first, before the spike" : undefined}
      style={{
        width: NODE_W,
        background: tint
          ? `color-mix(in srgb, var(--error) ${tint}%, var(--surface))`
          : profTint
            ? `color-mix(in srgb, var(--accent) ${profTint}%, var(--surface))`
            : undefined,
        boxShadow: selected ? "0 0 0 1px var(--accent)" : undefined,
        outline: source ? "2px solid var(--error)" : undefined,
        outlineOffset: 2,
        border: `1px ${frozen ? "dashed" : "solid"} ${border}`,
        borderRadius: 2,
        opacity: node.disabled ? 0.45 : 1,
        padding: "4px 0",
      }}
      onDoubleClick={() => node.type === "Subgraph" && window.dispatchEvent(new CustomEvent("ws:enter", { detail: p.graph }))}
    >
      {sig.inputs.length > 0 && portRow(sig.inputs, "in")}
      <div className="px-2 py-1">
        {/* the error takes the kind line's place so the node's height (and the layout around it) doesn't jump */}
        {firstError ? (
          <div className="truncate text-label text-error" title={`${kind}: ${firstError.message}`}>
            {firstError.message}
          </div>
        ) : (
          <div className="truncate text-label text-muted">
            {kind}
            {prof && <span className="num text-ink"> · {(100 * prof.share).toFixed(0)}% · {prof.ms.toFixed(1)} ms</span>}
          </div>
        )}
        <div className="flex items-baseline justify-between gap-2">
          <div className={`truncate font-medium ${node.disabled ? "line-through" : ""}`}>{node.label || node.id}</div>
          {inner && (
            <button
              className="link nodrag shrink-0 text-[10px]!"
              onClick={(e) => {
                e.stopPropagation();
                setOpen(!open);
              }}
              aria-expanded={open}
              title="Show the layers inside"
            >
              {open ? "hide" : "inside"}
            </button>
          )}
        </div>
      </div>
      {inner && open && <Peek inner={inner} />}
      {sig.outputs.length > 0 && portRow(sig.outputs, "out")}
      {sig.inputs.map((port, i) => (
        <Handle
          key={`in-${port}`}
          id={port}
          type="target"
          position={Position.Top}
          className={`${errPorts.has(port) ? "error" : ""} ${connected.has(`${node.id}.${port}`) ? "connected" : ""}`}
          style={{ left: slot(i, sig.inputs.length), top: -4, transform: "none", borderStyle: sig.optional.includes(port) ? "dashed" : "solid" }}
        />
      ))}
      {sig.outputs.map((port, i) => (
        <Handle
          key={`out-${port}`}
          id={port}
          type="source"
          position={Position.Bottom}
          className={`${errPorts.has(port) ? "error" : ""} ${connected.has(`${node.id}.${port}`) ? "connected" : ""}`}
          style={{ left: slot(i, sig.outputs.length), bottom: -4, top: "auto", transform: "none" }}
        />
      ))}
      {!!node.adapt?.length && (
        <div className="absolute right-2 -bottom-2 flex gap-1">
          {node.adapt.map((a, i) => (
            <span
              key={i}
              className="num border bg-bg px-1 text-label leading-3.5"
              style={{ borderColor: selected ? "var(--accent)" : "var(--ink)", textDecoration: a.disabled ? "line-through" : undefined, color: a.disabled ? "var(--muted)" : undefined }}
            >
              {badge(a)}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export const NodeView = memo(NodeViewImpl);
