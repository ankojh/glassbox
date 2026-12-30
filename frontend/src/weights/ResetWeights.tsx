import { useEffect, useRef } from "react";
import { DialogShell, useDialogFocus } from "../shell/Resizer";
import { focusOn } from "../shell/followSection";
import { useLab } from "../store";
import { savedWorkspace, useLessonWait } from "../tour/actions";
import { askToResetWeights, cancelWeightReset, resetAllWeights, useWeightReset, weightResetWait } from "./reset";

/** Asks first, then resets training updates and manual weight edits together. */
export function ResetWeightsButton({ small }: { small?: boolean }) {
  const none = useLab((s) => !s.state?.modified_weights.length);
  return (
    <button
      type="button"
      className={small ? "btn ghost sm" : "btn danger"}
      // Not `disabled`: focus has to be able to come back here after the reset.
      aria-disabled={none || undefined}
      title={none ? "No weights have been changed" : undefined}
      data-testid="reset-all-weights"
      onClick={() => { if (!none) askToResetWeights(); }}
    >
      Reset all weight changes…
    </button>
  );
}

export function ResetWeightsDialog() {
  const { open, pending, error } = useWeightReset();
  const changed = useLab((s) => s.state?.modified_weights) ?? [];
  const lesson = useLab((s) => s.lesson);
  useLessonWait();
  const wait = weightResetWait();
  const ref = useRef<HTMLDivElement>(null);
  const again = useRef<HTMLButtonElement>(null);
  useDialogFocus(open, cancelWeightReset, ref);
  // The button that was pressed is disabled while waiting, which drops its focus.
  useEffect(() => { if (error) again.current?.focus(); }, [error]);
  // The button in Active edits goes away with the last change; keep the reader's place there.
  useEffect(() => {
    if (!open) return;
    return () => {
      window.setTimeout(() => { if (document.activeElement === document.body) focusOn(document.getElementById("active-edits")); }, 0);
    };
  }, [open]);
  if (!open) return null;
  const n = `${changed.length} changed tensor${changed.length === 1 ? "" : "s"}`;
  return (
    <DialogShell title="Reset all weight changes?" onClose={cancelWeightReset} dialogRef={ref} testId="reset-weights-dialog">
      {changed.length > 0 ? (
        <>
          <p>This puts <b>{n}</b> in this workspace back to the values the model was loaded with.</p>
          <ul className="reset-scope">
            <li><b>Erased:</b> all training updates and all manual weight edits. Glassbox cannot tell them apart, so it cannot undo training alone.</li>
            <li><b>Kept:</b> your text, interventions, sampler and other model settings.</li>
          </ul>
          <details>
            <summary>Show the {n}</summary>
            <p className="mono small">{changed.slice(0, 40).join(", ")}{changed.length > 40 ? ` and ${changed.length - 40} more` : ""}</p>
          </details>
          <p className="small muted">
            {lesson !== null && savedWorkspace()
              ? "This does not leave the lesson. Leaving it still brings back the weights you had before it. "
              : "To put back a single tensor, use “Reset this tensor” in Weights. "}
          </p>
        </>
      ) : <p>No weights are changed any more, so there is nothing to reset.</p>}
      {error && <div className="error" role="alert">The weights were not reset. {error}</div>}
      <div className="row reset-actions">
        <button type="button" className="btn" data-autofocus disabled={pending} onClick={cancelWeightReset}>Keep my changes</button>
        <button ref={again} type="button" className="btn danger" disabled={pending || wait !== null || !changed.length} data-testid="confirm-reset-weights" onClick={() => void resetAllWeights()}>
          {pending ? "Resetting…" : error ? "Try again" : "Reset all weight changes"}
        </button>
        <span className="small" role="status">{pending ? "" : wait}</span>
      </div>
    </DialogShell>
  );
}
