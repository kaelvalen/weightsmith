import { useState } from "react";
import { daemonBase } from "../api/client";
import logoUrl from "../../logo.png";
import { Select } from "./Select";
import { useIssues, useStore } from "../state/store";
import { Field } from "./Inspector";
import { shortcut } from "./keys";
import { Modal } from "./Modal";
import { toggleTheme } from "./Palette";

function DaemonBadge({ daemon }: { daemon: "unknown" | "online" | "offline" }) {
  const health = useStore((s) => s.health);
  if (daemon === "unknown") return null;
  const online = daemon === "online";
  const where = daemonBase() || location.host;
  const ws = health?.workspace_label ?? health?.workspace;
  const gone = online && health?.workspace_exists === false;
  // the default workspace stays quiet; any other one is named, since runs there are not in ~/.weightsmith
  const named = online && ws && health?.workspace_default === false;
  return (
    <span
      className="num inline-flex items-center gap-1.5 text-label text-muted"
      style={gone ? { color: "var(--error)" } : undefined}
      title={
        !online
          ? "start it with: weightsmith serve"
          : gone
            ? `Connected to ${where}, but its workspace ${ws} no longer exists: runs cannot be saved. Restart the daemon.`
            : `Connected to ${where}; runs and projects are saved in ${ws ?? "its workspace"}`
      }
    >
      <span
        className={`inline-block h-1.5 w-1.5 rounded-full ${online ? "bg-ok" : "bg-muted opacity-50"}`}
        aria-hidden
      />
      {!online ? "daemon offline" : gone ? "workspace deleted" : named ? `daemon ${ws}` : "daemon"}
    </span>
  );
}

function ThemeButton() {
  const [, setTick] = useState(0);
  const dark =
    typeof document !== "undefined" &&
    (document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === "dark"
      : window.matchMedia?.("(prefers-color-scheme: dark)").matches);
  return (
    <button
      className="flex w-6 items-center justify-center !px-0 text-muted hover:text-ink"
      onClick={() => {
        toggleTheme();
        setTick((t) => t + 1);
      }}
      title={dark ? "Switch to light theme" : "Switch to dark theme"}
      aria-label="Toggle theme"
    >
      <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" aria-hidden>
        {dark ? (
          <>
            <circle cx="8" cy="8" r="3" />
            <path d="M8 1.5v2M8 12.5v2M1.5 8h2M12.5 8h2M3.4 3.4l1.4 1.4M11.2 11.2l1.4 1.4M12.6 3.4l-1.4 1.4M4.8 11.2l-1.4 1.4" />
          </>
        ) : (
          <path d="M13.2 10.2A5.5 5.5 0 0 1 5.8 2.8a5.5 5.5 0 1 0 7.4 7.4Z" />
        )}
      </svg>
    </button>
  );
}

function BranchModal({ from, taken, onClose, onCreate }: { from: string; taken: string[]; onClose: () => void; onCreate: (name: string) => void }) {
  const [name, setName] = useState(`${from.replace(/-\d+$/, "")}-2`);
  const clean = name.trim().replace(/\s+/g, "-");
  const clash = taken.includes(clean);
  const create = () => {
    if (!clean || clash) return;
    onCreate(clean);
    onClose();
  };
  return (
    <Modal
      title="Branch a variant"
      onClose={onClose}
      width={400}
      footer={
        <>
          <button onClick={onClose}>Cancel</button>
          <button className="primary" onClick={create} disabled={!clean || clash}>
            Branch
          </button>
        </>
      }
    >
      <div className="flex flex-col gap-2 px-4 pb-3">
        <p className="m-0 text-small text-muted">A copy of {from}'s graph. The diff against {from} shows in the inspector.</p>
        <input id="variant-name" autoFocus type="text" value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && create()} aria-label="Variant name" />
        {clash && <span className="text-small text-error">A variant named {clean} already exists.</span>}
      </div>
    </Modal>
  );
}

export function TopBar() {
  const project = useStore((s) => s.project);
  const rename = useStore((s) => s.renameProject);
  const switchVariant = useStore((s) => s.switchVariant);
  const branch = useStore((s) => s.branchVariant);
  const run = useStore((s) => s.run);
  const validateRemote = useStore((s) => s.validateRemote);
  const notify = useStore((s) => s.notify);
  const setPalette = useStore((s) => s.setPalette);
  const daemon = useStore((s) => s.daemon);
  const local = useStore((s) => s.local);
  const issues = useIssues();
  const runs = useStore((s) => s.runs);
  const live = runs.some((r) => r.status === "running" || r.status === "preparing");
  const [branching, setBranching] = useState(false);
  const errors = issues.filter((i) => i.severity === "error").length;
  const view = useStore((s) => s.view);
  const setView = useStore((s) => s.setView);

  if (view === "projects")
    return (
      <header className="flex h-10 shrink-0 items-center gap-4 border-b border-line bg-surface px-4">
        <span className="flex items-center gap-2 font-medium">
          <img src={logoUrl} alt="Weightsmith" className="h-5 w-5 object-contain [filter:var(--logo-filter)]" />
          Weightsmith
        </span>
        <div className="ml-auto flex items-center gap-2.5">
          <DaemonBadge daemon={daemon} />
          <button className="num text-label text-muted hover:text-ink" onClick={() => setPalette(true)} title={shortcut("K", { verbose: true })}>
            {shortcut("K")}
          </button>
          <ThemeButton />
        </div>
      </header>
    );

  return (
    <header className="flex h-10 shrink-0 items-center gap-3 border-b border-line bg-surface px-4">
      <button
        className="flex shrink-0 items-center !border-0 !bg-transparent !p-0"
        onClick={() => setView("projects")}
        title="Weightsmith Projects"
      >
        <img src={logoUrl} alt="Weightsmith" className="h-5 w-5 object-contain [filter:var(--logo-filter)]" />
      </button>
      <div
        className="min-w-[180px] shrink-0 text-project leading-6 font-medium [&_input]:h-8 [&_input]:border-transparent [&_input]:px-0 [&_input:focus]:border-accent"
        style={{ width: `${Math.min(36, Math.max(12, project.name.length + 1))}ch` }}
      >
        <Field value={project.name} onCommit={(v) => v && rename(v)} />
      </div>
      <div className="flex items-center gap-1">
        <div className="w-44">
          <Select
            value={project.active}
            options={[...Object.keys(project.variants).map((v) => ({ value: v, hint: project.variants[v].parent ? `from ${project.variants[v].parent}` : undefined })), { value: "+", label: "+ branch variant…" }]}
            onChange={(v) => (v === "+" ? setBranching(true) : switchVariant(v))}
            ariaLabel="variant"
          />
        </div>
      </div>
      {branching && <BranchModal from={project.active} taken={Object.keys(project.variants)} onClose={() => setBranching(false)} onCreate={(n) => branch(n)} />}
      <DaemonBadge daemon={daemon} />
      <span className="ml-auto flex items-center gap-2">
        <button className="num text-label text-muted hover:text-ink" onClick={() => setPalette(true)} title={shortcut("K", { verbose: true })}>
          {shortcut("K")}
        </button>
        <ThemeButton />
        <button className="link !text-[13px] px-1" onClick={() => window.dispatchEvent(new CustomEvent("ws:help"))} title="How Weightsmith works (?)">
          Help
        </button>
        {errors > 0 && <span className="text-small text-error">{errors} error{errors > 1 ? "s" : ""}</span>}
        <button
          onClick={async () => {
            await validateRemote();
            const r = useStore.getState().remote;
            const n = (r?.analysis?.issues ?? local.issues).filter((i: any) => i.severity === "error").length;
            notify(n ? `${n} error${n > 1 ? "s" : ""} — see the marked ports` : `valid · graph ${r?.hash?.slice(0, 12) ?? ""}`, n > 0);
          }}
        >
          Validate
        </button>
        <button
          className="primary"
          onClick={() => run()}
          title={shortcut("Enter", { verbose: true })}
          style={live ? { borderColor: "var(--accent)", background: "var(--accent)", color: "#ffffff" } : undefined}
        >
          {live ? "● Run" : "Run"}
        </button>
      </span>
    </header>
  );
}
