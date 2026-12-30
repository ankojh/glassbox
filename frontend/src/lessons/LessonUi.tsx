import React, { useEffect, useMemo, useState } from "react";
import { useLab } from "../store";
import { useUi } from "../shell/store";
import { useLessonWait } from "../tour/actions";
import { useLessons } from "./store";
import { sourceOf } from "./source";
import type { ChallengeStatus, ChallengeInputSpec, LessonOperation } from "./api";

/**
 * Keep the lesson numbers current while something on screen shows them: a lesson, the
 * Learn and Guided tour tabs, or command search. Computing them runs the model, so doing
 * it after every token elsewhere would slow generation down. Opening one of these fetches afresh.
 */
export function useLessonsSync() {
  const rev = useLab((s) => s.state?.revision);
  const modelRevision = useLab((s) => s.modelRevision);
  const onLessonPage = useLab((s) => s.lesson !== null || s.tab === "learn" || s.tab === "tour");
  const searching = useUi((s) => s.paletteOpen);
  const shown = onLessonPage || searching;
  const answers = useLab((s) => !s.trouble);
  useEffect(() => {
    if (shown && answers) void useLessons.getState().fetch();
  }, [shown, answers, rev, modelRevision]);
}

function fmtVal(v: any): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return String(v);
    if (v === 0) return "0";
    const a = Math.abs(v);
    if (a < 1e-4 || a >= 1e7) return v.toExponential(3);
    return Number(v.toPrecision(6)).toString();
  }
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

export function StatusPill({ status }: { status: ChallengeStatus["status"] }) {
  const cls = status === "passed" ? "ok" : status === "retry" ? "warn" : status === "unavailable" ? "danger" : "accent";
  const label = status === "passed" ? "passed (computed)" : status === "retry" ? "retry — not yet" : status === "unavailable" ? "unavailable" : "ready";
  return <span className={`pill ${cls}`}>{label}</span>;
}

/** `folds` puts the steps, units, table and caveats behind questions, and leaves the title to the heading above. */
export function OpMath({ opId, compact = false, folds = false }: { opId: string; compact?: boolean; folds?: boolean }) {
  const data = useLessons((s) => s.data);
  const loading = useLessons((s) => s.loading);
  const op: LessonOperation | undefined = data?.operations?.find((o) => o.id === opId);
  if (!op) {
    return (
      <div className="op-math op-math-missing" data-testid={`op-math-${opId}`}>
        <span className="small faint">
          {loading || !data ? "Computing lesson numbers in Python…" : `Operation ${opId} is not available for this model.`}
        </span>
      </div>
    );
  }
  const supported = op.support?.supported !== false;
  const source = sourceOf(op), measured = source?.kind === "measured";
  const part = (question: string, body: React.ReactNode) => folds ? <details className="op-fold"><summary>{question}</summary>{body}</details> : body;
  return (
    <section className={`op-math${compact ? " compact" : ""}`} data-testid={`op-math-${opId}`} aria-label={`${op.title} operation`}>
      <div className="op-head">
        <div>
          {!folds && <><b>{op.title}</b>{" "}</>}
          {measured && <span className="pill mono">rev {op.model_revision} / sess {op.revision}</span>}{" "}
          {supported ? <span className={`pill ${measured ? "ok" : "accent"}`} data-testid={`op-source-${opId}`}>{source?.label ?? "worked example"}</span> : <span className="pill danger">not for this model</span>}
        </div>
      </div>
      {!supported ? (
        <p className="small warn-text">Unavailable on this model: {op.support?.reason || "unsupported architecture"}.</p>
      ) : (
        <>
          {source && <p className="small"><b>{source.note}</b></p>}
          {op.definition && <p className="small muted">{op.definition}</p>}
          {part("Which units and shapes does it use?", <div className="op-meta small">
            {op.units && <div><b>Units:</b> {op.units}</div>}
            {op.shapes?.length ? (
              <div className="op-shapes">
                <b>Shapes:</b>{" "}
                {op.shapes.map((s) => (
                  <span key={s.name} className="pill mono">{s.name}: {s.shape}</span>
                ))}
              </div>
            ) : null}
          </div>)}
          <div className="op-equation">
            <div className="op-expr mono">{op.formula.expression}</div>
            {part("How is it worked out, step by step?", <ol className="op-steps">
              {(op.formula.steps || []).map((st, i) => (
                <li key={`${st.label}-${i}`}>
                  <span className="op-step-label">{st.label}</span>
                  <code>{st.substituted}</code>
                </li>
              ))}
            </ol>)}
            <div className="op-result mono" data-testid={`op-result-${opId}`}>{op.formula.result}</div>
          </div>
          {!compact && (
            <>
              {op.assumptions?.length ? part("What does it assume?",
                <div className="op-list">
                  <b>Assumptions</b>
                  <ul>{op.assumptions.map((a, i) => <li key={i}>{a}</li>)}</ul>
                </div>
              ) : null}
              {op.misconceptions?.length ? part("What do people often get wrong?",
                <div className="op-list op-misconceptions">
                  <b>Common misconceptions</b>
                  <ul>{op.misconceptions.map((a, i) => <li key={i}>{a}</li>)}</ul>
                </div>
              ) : null}
              {op.live_rows?.length ? part("Which numbers are behind it?",
                <div className="op-table-wrap">
                  <table className="t small" data-testid={`op-table-${opId}`}>
                    <thead>
                      <tr>
                        {Object.keys(op.live_rows[0]).map((k) => <th key={k}>{k.replaceAll("_", " ")}</th>)}
                      </tr>
                    </thead>
                    <tbody>
                      {op.live_rows.slice(0, 12).map((row, i) => (
                        <tr key={i}>
                          {Object.keys(op.live_rows![0]).map((k) => (
                            <td key={k} className={typeof row[k] === "number" ? "num" : ""}>
                              {typeof row[k] === "number" ? fmtVal(row[k]) : String(row[k])}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {(op.live_rows.length > 12) && <p className="small faint">Showing first 12 of {op.live_rows.length} rows.</p>}
                </div>
              ) : null}
            </>
          )}
          <p className="small faint op-provenance">
            {op.labels?.kind || "computed in Python"}{measured && ` · bound to model revision ${op.model_revision}`}
            {op.provenance ? ` · ${measured ? op.provenance : op.provenance.replace(/^model revision \S+ · /, "")}` : ""}
          </p>
        </>
      )}
    </section>
  );
}

function defaultInputs(meta: ChallengeStatus): Record<string, any> {
  const out: Record<string, any> = {};
  for (const spec of meta.inputs || []) out[spec.name] = spec.default;
  return out;
}

export function ChallengeBox({ challengeId }: { challengeId: string }) {
  const data = useLessons((s) => s.data);
  const busy = useLessons((s) => s.busy);
  const error = useLessons((s) => (s.change ? null : s.error));
  const wait = useLessonWait();
  const challenge = data?.challenges?.find((c) => c.id === challengeId) || null;
  const [inputs, setInputs] = useState<Record<string, any>>({});
  useEffect(() => {
    if (challenge) setInputs((prev) => ({ ...defaultInputs(challenge), ...prev }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [challengeId, !!challenge]);
  const call = async (action: "check" | "run" | "reset") => {
    try {
      await useLessons.getState().challenge(challengeId, action, action === "run" ? inputs : undefined);
    } catch {}
  };
  if (!challenge) {
    return (
      <div className="challenge-box" data-testid={`challenge-${challengeId}`}>
        <span className="small faint">Loading the exercise…</span>
      </div>
    );
  }
  const isBusy = busy === `challenge:${challengeId}` || busy === "reset";
  const computedEntries = Object.entries(challenge.computed || {}).filter(([k]) =>
    !["steps", "result", "expected_id", "useful"].includes(k),
  );
  return (
    <section className={`challenge-box challenge-${challenge.status}`} data-testid={`challenge-${challengeId}`} aria-label={`Exercise: ${challenge.title}`}>
      <div className="challenge-head">
        <b>{challenge.title}</b>{" "}
        <StatusPill status={challenge.status} />{" "}
        {challenge.kind !== "inputs" && <span className="pill mono">model rev {challenge.model_revision}</span>}
      </div>
      <p className="small muted">{challenge.prompt}</p>
      {challenge.kind === "inputs" && challenge.inputs?.length ? (
        <div className="challenge-inputs">
          {challenge.inputs.map((spec: ChallengeInputSpec) => (
            <label key={spec.name} className="challenge-field">
              <span className="label">{spec.label}</span>
              {spec.type === "select" ? (
                <select
                  className="input"
                  aria-label={spec.label}
                  value={String(inputs[spec.name] ?? spec.default)}
                  onChange={(e) => setInputs({ ...inputs, [spec.name]: Number(e.target.value) })}
                >
                  {(spec.options || []).map((o: any) => <option key={String(o)} value={String(o)}>{String(o)}</option>)}
                </select>
              ) : (
                <input
                  className="input num"
                  type="number"
                  step={spec.step || (spec.type === "int" ? "1" : "any")}
                  min={spec.min}
                  max={spec.max}
                  aria-label={spec.label}
                  value={inputs[spec.name] ?? spec.default}
                  onChange={(e) => setInputs({ ...inputs, [spec.name]: e.target.value === "" ? "" : Number(e.target.value) })}
                />
              )}
            </label>
          ))}
        </div>
      ) : null}
      <div className="row challenge-actions">
        {challenge.kind === "inputs" ? (
          <button type="button" className="btn sm primary" disabled={wait !== null} data-testid={`challenge-run-${challengeId}`} onClick={() => void call("run")}>
            {isBusy ? "working…" : "Work it out"}
          </button>
        ) : (
          <button type="button" className="btn sm primary" disabled={wait !== null} data-testid={`challenge-check-${challengeId}`} onClick={() => void call("check")}>
            {isBusy ? "checking…" : "Check my work"}
          </button>
        )}
        <button type="button" className="btn sm" disabled={wait !== null} data-testid={`challenge-reset-${challengeId}`} onClick={() => void call("reset")}>
          {challenge.reset_label || "Reset challenge"}
        </button>
        <span className="small faint">{challenge.kind === "inputs" ? "Worked out from the values you enter. Your model does not change." : "Checked against your workspace as it is now."} Try as often as you like.</span>
      </div>
      <div className={`challenge-message ${challenge.status}`} role="status" aria-live="polite" data-testid={`challenge-message-${challengeId}`}>
        {challenge.message}
      </div>
      {error && <div className="error small">{error}</div>}
      {computedEntries.length > 0 && (
        <details className="challenge-computed">
          <summary>The numbers behind this check</summary>
          <dl className="kv-list small">
            {computedEntries.map(([k, v]) => (
              <React.Fragment key={k}>
                <dt>{k.replaceAll("_", " ")}</dt>
                <dd className="mono">{fmtVal(v)}</dd>
              </React.Fragment>
            ))}
          </dl>
        </details>
      )}
    </section>
  );
}
