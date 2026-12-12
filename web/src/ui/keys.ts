/** Detect macOS / iOS so shortcut labels match the user's keyboard. */
export function isMac(platform?: string): boolean {
  const p =
    platform ??
    (typeof navigator !== "undefined"
      ? (navigator as { userAgentData?: { platform?: string } }).userAgentData?.platform || navigator.platform || navigator.userAgent
      : "");
  return /mac|iphone|ipad|ipod/i.test(p);
}

/** Format a primary-modifier shortcut for the active platform (⌘ on macOS, Ctrl+ on Linux/Windows). */
export function shortcut(key: string, opts?: { shift?: boolean; verbose?: boolean; mac?: boolean }): string {
  const mac = opts?.mac ?? isMac();
  const shift = opts?.shift ?? false;
  if (mac) {
    const k = key === "Enter" && !opts?.verbose ? "↵" : key;
    if (opts?.verbose) return `${shift ? "Shift+" : ""}Cmd+${k}`;
    return `${shift ? "⇧" : ""}⌘${k}`;
  }
  const k = key === "↵" ? "Enter" : key;
  return `${shift ? "Ctrl+Shift+" : "Ctrl+"}${k}`;
}

/** For text fields: keep typing keys inside the field, but let the app-wide shortcuts
 * (Cmd/Ctrl+K for the palette, Cmd/Ctrl+Enter to run) reach the window. */
export function keepTyping(e: React.KeyboardEvent) {
  const mod = e.metaKey || e.ctrlKey;
  if (mod && (e.key.toLowerCase() === "k" || e.key === "Enter")) return;
  e.stopPropagation();
}
