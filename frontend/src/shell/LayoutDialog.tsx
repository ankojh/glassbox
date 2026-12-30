import React, { useCallback, useRef, useState } from "react";
import { useLayout, PRESETS, type LayoutPreset, type SideDock, type TourDock } from "../layout/store";
import { useLab } from "../store";
import { useUi } from "./store";
import { DialogShell, useDialogFocus } from "./Resizer";

const TOUR_DOCKS: { v: TourDock; l: string }[] = [
  { v: "right", l: "Dock right" },
  { v: "left", l: "Dock left" },
  { v: "bottom", l: "Dock bottom" },
  { v: "floating", l: "Floating" },
];

export function LayoutDialog() {
  const open = useUi((s) => s.layoutOpen);
  const setOpen = useUi((s) => s.setLayoutOpen);
  const setNotice = useUi((s) => s.setNotice);
  const { config, saved, applyPreset, update, saveSelection, loadSelection, deleteSelection, reset } = useLayout();
  const tab = useLab((s) => s.tab);
  const lesson = useLab((s) => s.lesson);
  const [name, setName] = useState("");
  const ref = useRef<HTMLDivElement>(null);
  const close = useCallback(() => setOpen(false), [setOpen]);
  useDialogFocus(open, close, ref);
  if (!open) return null;

  const applyAndFocus = (p: LayoutPreset) => {
    applyPreset(p);
    setNotice(`Layout preset: ${p}.`);
  };

  const save = () => {
    const lessonId = lesson !== null ? ["one-token", "temperature", "tokens", "heads", "induction", "lens", "steering", "kv", "patching", "break-teach", "image-tokens", "sparse-features", "prompt-next", "change-head", "cache-error", "build-tiny", "weight-update"][lesson] : null;
    const savedSel = saveSelection(name, { tab, lessonId });
    if (savedSel) {
      setName("");
      setNotice(`Saved layout selection “${savedSel.name}”.`);
    }
  };

  return (
    <DialogShell
      title="Panel layout & saved selections"
      subtitle="Presets change density, text scale and panel placement. Custom changes stay live; save named selections to return later. Nothing moves on its own."
      onClose={close}
      dialogRef={ref}
      wide
      testId="layout-dialog"
    >
      <div className="layout-preset-row" role="group" aria-label="Layout presets">
        {(["beginner", "detailed", "custom"] as LayoutPreset[]).map((p) => (
          <button
            key={p}
            type="button"
            className={`btn ${config.preset === p ? "primary" : ""}`}
            aria-pressed={config.preset === p}
            data-autofocus={p === "beginner" ? true : undefined}
            data-testid={`layout-preset-${p}`}
            onClick={() => applyAndFocus(p)}
          >
            {p === "beginner" ? "Beginner" : p === "detailed" ? "Detailed" : "Custom"}
          </button>
        ))}
        <span className="small muted">
          {config.preset === "beginner"
            ? "Larger text, comfortable spacing, lesson docked right."
            : config.preset === "detailed"
              ? "Compact density with all panels visible."
              : "Your own dock, size, scale and density."}
        </span>
      </div>

      <div className="layout-grid">
        <label className="layout-field">
          <span className="label">Text scale ({Math.round(config.fontScale * 100)}%)</span>
          <input
            type="range"
            min={0.85}
            max={1.6}
            step={0.01}
            value={config.fontScale}
            aria-label="Text scale"
            onChange={(e) => update({ fontScale: parseFloat(e.target.value) })}
          />
        </label>
        <label className="layout-field">
          <span className="label">Your text panel: where it sits</span>
          <select
            className="input"
            aria-label="Your text panel: where it sits"
            value={config.dock}
            onChange={(e) => update({ dock: e.target.value as SideDock })}
          >
            <option value="left">Dock left</option>
            <option value="right">Dock right</option>
            <option value="bottom">Dock bottom</option>
          </select>
        </label>
        <label className="layout-field">
          <span className="label">{config.dock === "bottom" ? "Your text panel height" : "Your text panel width"} ({Math.round(config.sideWidth)} px)</span>
          <input
            type="range"
            min={240}
            max={620}
            step={4}
            value={config.sideWidth}
            aria-label="Your text panel size"
            onChange={(e) => update({ sideWidth: parseFloat(e.target.value) })}
          />
        </label>
        <label className="layout-field">
          <span className="label">Lesson panel dock</span>
          <select
            className="input"
            aria-label="Lesson panel dock"
            value={config.tourDock}
            onChange={(e) => update({ tourDock: e.target.value as TourDock })}
          >
            {TOUR_DOCKS.map((d) => <option key={d.v} value={d.v}>{d.l}</option>)}
          </select>
        </label>
        <label className="layout-field">
          <span className="label">Lesson panel width ({Math.round(config.tourWidth)} px)</span>
          <input
            type="range"
            min={280}
            max={640}
            step={4}
            value={config.tourWidth}
            aria-label="Lesson panel width"
            onChange={(e) => update({ tourWidth: parseFloat(e.target.value) })}
          />
        </label>
        <label className="layout-field">
          <span className="label">Lesson panel height ({Math.round(config.tourHeight)} px)</span>
          <input
            type="range"
            min={180}
            max={560}
            step={4}
            value={config.tourHeight}
            aria-label="Lesson panel height"
            onChange={(e) => update({ tourHeight: parseFloat(e.target.value) })}
          />
        </label>
        <label className="check layout-field">
          <input
            type="checkbox"
            checked={config.compact}
            onChange={(e) => update({ compact: e.target.checked })}
          />
          Compact density
        </label>
      </div>

      <div className="layout-save-row">
        <label className="layout-field" style={{ flex: 1 }}>
          <span className="label">Save current layout &amp; place as selection</span>
          <input
            className="input"
            aria-label="Saved selection name"
            placeholder="e.g. Narrow screen reading"
            value={name}
            maxLength={80}
            onChange={(e) => setName(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); save(); } }}
          />
        </label>
        <button type="button" className="btn primary" disabled={!name.trim()} data-testid="layout-save-selection" onClick={save}>Save selection</button>
        <button type="button" className="btn" data-testid="layout-reset" onClick={() => { reset(); setNotice("Layout reset to default."); }}>Reset layout</button>
      </div>

      <div className="layout-saved-list" data-testid="layout-saved-list">
        <div className="label">Saved selections ({saved.length})</div>
        {saved.length === 0 ? (
          <p className="small faint">No saved selections yet. Choose a layout and save it with a name to reload the same panels, dock, scale and current tab/lesson.</p>
        ) : (
          <ul className="saved-selection-list">
            {saved.map((s) => (
              <li key={s.id} className={`saved-selection${config.preset === s.config.preset ? "" : ""}`}>
                <span>
                  <b>{s.name}</b>{" "}
                  <span className="small faint">
                    {s.config.preset} · {s.config.dock} dock · {Math.round(s.config.fontScale * 100)}% {s.tab ? `· ${s.tab}` : ""}{s.lessonId ? ` · ${s.lessonId}` : ""}
                  </span>
                </span>
                <span className="row" style={{ gap: 4 }}>
                  <button
                    type="button"
                    className="btn sm"
                    data-testid={`layout-load-${s.id}`}
                    onClick={() => {
                      const loaded = loadSelection(s.id);
                      if (loaded) {
                        if (loaded.tab) useLab.getState().setTab(loaded.tab as any);
                        setNotice(`Loaded layout selection “${loaded.name}”.`);
                      }
                    }}
                  >
                    Load
                  </button>
                  <button type="button" className="btn sm ghost" onClick={() => deleteSelection(s.id)}>Delete</button>
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>
      <p className="small faint">
        Tip: focus any dock separator (Tab) and use arrow keys, Shift+arrow or Home/End to resize without a pointer.
        Presets mirror the same shell controls; no animation or onboarding modal is forced.
      </p>
    </DialogShell>
  );
}
