import { useEffect, useRef, type ReactNode } from "react";
import { focusOn } from "../shell/followSection";
import { useModelShape } from "../model/shape";
import { useLab } from "../store";
import { isControlActiveSnapshot, keepRunAlive, setUpPausedRun } from "./controller";

/** Shown by a tool that reads a paused run while there is none. One button sets it up, after saying what it will do. */
export function NeedsPausedRun({ id, openId, children }: { id: string; openId?: string; children?: ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  const debug = useLab((s) => s.debug);
  const generating = useLab((s) => s.generating);
  const hasText = useLab((s) => (s.state ? s.state.tokens.length > 0 : null));
  const busy = Object.values(debug.pending).some((p) => p.status === "inflight");
  const lost = Object.values(debug.pending).some((p) => p.status === "lost");
  const { special } = useModelShape();
  const wait = special ? "The button is grey because this tool reads ordinary text models, and the loaded model is of another kind."
    : hasText === null ? "The button is grey until your session has opened."
    : !hasText ? "The button is grey because there is no text yet. Write one in the Prompt panel first."
      : generating ? "The button is grey until the model stops writing."
        : lost ? "An earlier step got no answer from the server. Open Debug to send it again." : null;
  // The tool takes the place of the button that was pressed, so the keyboard goes to the title of its fold.
  const pressed = useRef<HTMLElement | null>(null);
  useEffect(() => () => {
    const title = pressed.current;
    if (title) window.setTimeout(() => { if (title.isConnected && (!document.activeElement || document.activeElement === document.body)) focusOn(title); }, 0);
  }, []);
  const setUp = async () => {
    if (busy || wait) return;
    pressed.current = box.current?.closest("details")?.querySelector<HTMLElement>("summary") ?? null;
    if (!(await setUpPausedRun())) pressed.current = null;
  };
  return (
    <div ref={box} className="needs-run" data-testid={`${id}-needs-run`}>
      <p>
        This tool looks inside a run that waits half-way, and none is waiting now. The button starts one: the model reads your text
        once, then waits before it picks the next token. Your text stays as it is. Until you stop the run, editing and
        generating are paused on every page.
      </p>
      <div className="row">
        <button type="button" className="btn primary" data-testid={`${id}-set-up-run`} aria-disabled={busy || wait !== null || undefined} onClick={() => void setUp()}>
          {busy ? "Setting it up…" : "Set up a paused run"}
        </button>
        <button type="button" className="btn" data-testid={openId} onClick={() => useLab.getState().setTab("debug")}>Open Debug instead</button>
      </div>
      {wait && !busy && <p className="small" role="status">{wait}</p>}
      {debug.actionError && !busy && <p className="error" role="alert">The run was not set up. {debug.actionError.message} {debug.actionError.hint}</p>}
      {children}
    </div>
  );
}

/** Heads the tools that need a paused run, and keeps such a run waiting for as long as the reader is on the page. */
export function PausedRunGroup() {
  const waiting = useLab((s) => isControlActiveSnapshot(s.debug.snapshot) && !s.debug.ownershipLost);
  useEffect(() => keepRunAlive(), []);
  return (
    <div className="fold-group">
      <h2>Look inside a paused run</h2>
      <p className="small">{waiting
        ? "A run is waiting, so these tools can read it. It keeps waiting while you are on this page."
        : "These tools read a run that waits half-way. Each has a button that sets one up."}</p>
    </div>
  );
}
