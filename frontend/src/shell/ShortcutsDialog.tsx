import React, { useCallback, useRef } from "react";
import { DialogShell, useDialogFocus } from "./Resizer";
import { useUi } from "./store";

type ShortcutRow = { keys: string[]; what: string };

export const SHORTCUTS: ShortcutRow[] = [
  { keys: ["Ctrl/⌘", "K"], what: "Open command search (tabs, lessons, operations, glossary, layout presets)" },
  { keys: ["?"], what: "Open this shortcut list (when not typing in a field)" },
  { keys: ["Esc"], what: "Close the open menu, popover or dialog. With none open, leave the lesson and restore the workspace you had before it" },
  { keys: ["Tab"], what: "Move focus forward; Shift+Tab moves back (focus stays inside dialogs)" },
  { keys: ["Enter"], what: "Activate the focused button or run the selected command search result" },
  { keys: ["↑", "↓"], what: "Move between command search results or adjust a focused dock resizer" },
  { keys: ["Home", "End"], what: "Jump to first/last result or resize the focused dock to its limit" },
  { keys: ["Shift", "←/→"], what: "Resize a focused dock resizer by a larger step" },
];

export function ShortcutsDialog() {
  const open = useUi();
  const ref = React.useRef<HTMLDivElement>(null);
  const close = useCallback(() => useUi.getState().setShortcutsOpen(false), []);
  useDialogFocus(open.shortcutsOpen, close, ref);
  if (!open.shortcutsOpen) return null;
  return (
    <DialogShell title="Keyboard shortcuts" subtitle="Every workbench and lesson is reachable without a pointer. Shortcuts never fire inside text fields." onClose={close} dialogRef={ref} testId="shortcuts-dialog">
      <ul className="shortcut-list">
        {SHORTCUTS.map((s) => (
          <li key={s.what}>
            <span className="shortcut-keys">
              {s.keys.map((k, i) => (
                <React.Fragment key={k}>
                  {i > 0 && <span className="faint"> + </span>}
                  <kbd className="kbd">{k}</kbd>
                </React.Fragment>
              ))}
            </span>
            <span>{s.what}</span>
          </li>
        ))}
      </ul>
      <p className="small faint">
        Command search also lists role descriptions for screen readers; lesson status changes are announced in a polite live region.
        Panels stay still: there is no autoplay, forced onboarding or automatic camera movement.
      </p>
    </DialogShell>
  );
}
