import { useEffect, useState } from "react";
import { useLab } from "../store";
import { Card, TabHead } from "../components/ui";
import { Ctx, LESSONS, Lesson, Step } from "./lessons";
import { openLesson, restoreLessonBaseline } from "./actions";
import { ChallengeBox, OpMath } from "../lessons/LessonUi";
import { useLessons } from "../lessons/store";
import { useLayout } from "../layout/store";
import { Resizer } from "../shell/Resizer";
import { useUi } from "../shell/store";

function useCtx(): Ctx | null {
  const { state, selPos, selLayer, selHead, tourData } = useLab();
  const lessons = useLessons((s) => s.data);
  if (!state) return null;
  return { s: state, selPos, selLayer, selHead, data: tourData, lessons };
}

function challengePassed(l: Lesson, i: number, c: Ctx): boolean {
  const cid = l.steps[i].challenge;
  if (!cid) return false;
  return !!c.lessons?.challenges?.find((x: any) => x.id === cid)?.passed;
}

function stepDone(l: Lesson, i: number, c: Ctx, done: Record<string, boolean>) {
  const st = l.steps[i];
  let auto = false;
  try {
    auto = challengePassed(l, i, c) || !!st.check?.(c);
  } catch {}
  const skipped = !!c.lessons?.step_support?.[l.id]?.[i]?.skipped;
  return auto || skipped || !!done[`${l.id}:${i}`];
}

export function lessonProgress(l: Lesson, c: Ctx | null, done: Record<string, boolean>) {
  if (!c) return 0;
  return l.steps.filter((_, i) => stepDone(l, i, c, done)).length;
}

function StepRow({ l, i, c, current }: { l: Lesson; i: number; c: Ctx; current: boolean }) {
  const { tourDone, tickStep, setTab, tab, generating } = useLab();
  const busy = useLessons((s) => s.busy);
  const actionBusy = useUi((s) => s.lessonActionBusy);
  const [err, setErr] = useState<string | null>(null);
  const st: Step = l.steps[i];
  const key = `${l.id}:${i}`;
  const isDone = stepDone(l, i, c, tourDone);
  const text = typeof st.text === "function" ? st.text(c) : st.text;
  const support = c.lessons?.step_support?.[l.id]?.[i];
  const unsupported = support && !support.supported;
  const skipped = !!(support && support.skipped);
  const firstChallenge = st.challenge && l.steps.findIndex((x) => x.challenge === st.challenge) === i;
  const ch = st.challenge ? c.lessons?.challenges?.find((x: any) => x.id === st.challenge) : null;
  const isBusy = busy === `challenge:${st.challenge}` || busy === "start" || busy === "skip";
  const isActing = actionBusy === key;
  const anyActing = actionBusy !== null;
  return (
    <li className={`tour-step ${isDone ? "done" : ""} ${current ? "current" : ""}`} data-testid={`lesson-step-${l.id}-${i}`}>
      <label className="tour-check">
        <input
          type="checkbox"
          className="sr-only"
          checked={isDone}
          aria-label={`Step ${i + 1} done`}
          onChange={(e) => tickStep(key, e.target.checked)}
        />
        <span className={`tour-check-box${isDone ? " done" : ""}`} aria-hidden="true">
          <svg className="tour-check-svg" width="12" height="12" viewBox="0 0 14 14">
            <path d="M2.5 7.5l3 3 6-7" />
          </svg>
        </span>
      </label>
      <div className="col" style={{ gap: 6 }}>
        <div>{text}</div>
        {st.op && <OpMath opId={st.op} compact />}
        {st.challenge && firstChallenge && <ChallengeBox challengeId={st.challenge} />}
        {st.challenge && !firstChallenge && (
          <div className="row small" style={{ gap: 6 }}>
            <span className={`pill ${ch?.passed ? "ok" : ch?.status === "retry" ? "warn" : "accent"}`}>
              challenge: {ch?.passed ? "passed (computed)" : ch?.status || "pending"}
            </span>
            {ch?.message && <span className="faint">{ch.message}</span>}
          </div>
        )}
        {unsupported && (
          <div className="step-unsupported" role="note">
            <span className="small">
              <b>Unsupported on this model:</b> {support.reason}
            </span>
            <button
              type="button"
              className="btn sm"
              disabled={isBusy || skipped}
              data-testid={`skip-step-${l.id}-${i}`}
              onClick={async () => {
                setErr(null);
                try {
                  await useLessons.getState().skip(l.id, i);
                } catch (e: any) {
                  setErr(String(e?.message || e));
                }
              }}
            >
              {skipped ? `Skipped: ${support.skipped_reason || support.reason}` : "Skip unsupported step"}
            </button>
          </div>
        )}
        {(st.action || (st.tab && st.tab !== tab)) && !skipped && (
          <div className="row" style={{ gap: 6 }}>
            {st.action && (
              <button
                type="button"
                className={`btn sm ${current ? "primary" : ""}`}
                disabled={anyActing || isBusy || generating}
                data-testid={`step-action-${l.id}-${i}`}
                onClick={async () => {
                  setErr(null);
                  useUi.getState().setLessonActionBusy(key);
                  try {
                    await st.action!.run();
                    if (!st.check && !st.challenge) tickStep(key, true);
                  } catch (e: any) {
                    setErr(String(e.message || e));
                  } finally {
                    useUi.getState().setLessonActionBusy(null);
                  }
                }}
              >
                {isActing || busy === "start" ? "working…" : st.action.label}
              </button>
            )}
            {st.tab && st.tab !== tab && (
              <button type="button" className="btn sm ghost" onClick={() => setTab(st.tab!)}>
                open {st.tab} →
              </button>
            )}
          </div>
        )}
        {err && <span className="error small" role="alert">{err}</span>}
      </div>
    </li>
  );
}

/** The floating or docked lesson card that follows you across tabs. */
export function TourPanel() {
  const { lesson, tourOpen, set, setTab, tourDone, tickStep } = useLab();
  const c = useCtx();
  const lessonsData = useLessons((s) => s.data);
  const busy = useLessons((s) => s.busy);
  const layout = useLayout((s) => s.config);
  const updateLayout = useLayout((s) => s.update);

  // a step that has passed its check stays done, even if a later step changes the state it looked at
  useEffect(() => {
    if (lesson === null || !c) return;
    const l = LESSONS[lesson];
    l.steps.forEach((st, i) => {
      const key = `${l.id}:${i}`;
      let ok = false;
      try { ok = challengePassed(l, i, c) || !!st.check?.(c); } catch {}
      if (ok && !tourDone[key]) tickStep(key, true);
    });
  });

  if (lesson === null || !c) return null;
  const l = LESSONS[lesson];
  const n = lessonProgress(l, c, tourDone);
  const current = l.steps.findIndex((_, i) => !stepDone(l, i, c, tourDone));
  const finished = n === l.steps.length;
  const go = (k: number) => { void openLesson(k); };
  const baseline = lessonsData?.baseline;
  const skippedCount = l.steps.filter((_, i) => c.lessons?.step_support?.[l.id]?.[i]?.skipped).length;
  if (!tourOpen) {
    return (
      <button type="button" className="tour-pill" onClick={() => set({ tourOpen: true })} aria-label="Open lesson">
        <span className="pill accent">Lesson {lesson + 1}/{LESSONS.length}</span> {l.title} · {n}/{l.steps.length}
      </button>
    );
  }
  return (
    <aside className={`tour-panel tour-dock-${layout.tourDock}`} aria-label="Guided lesson">
      {layout.tourDock !== "floating" && (
        <Resizer
          orientation={layout.tourDock === "bottom" ? "horizontal" : "vertical"}
          label={`Resize lesson panel (${layout.tourDock} dock)`}
          value={layout.tourDock === "bottom" ? layout.tourHeight : layout.tourWidth}
          min={layout.tourDock === "bottom" ? 180 : 280}
          max={layout.tourDock === "bottom" ? 560 : 640}
          sign={layout.tourDock === "left" ? 1 : -1}
          onChange={(v) => updateLayout(layout.tourDock === "bottom" ? { tourHeight: Math.round(v) } : { tourWidth: Math.round(v) })}
        />
      )}
      <div className="tour-head">
        <div className="col" style={{ gap: 2 }}>
          <span className="faint">
            Lesson {lesson + 1} of {LESSONS.length} · {n}/{l.steps.length} steps
            {skippedCount > 0 ? ` · ${skippedCount} skipped` : ""}
          </span>
          <h3>{l.title}</h3>
          <span className="small faint" data-testid="lesson-baseline-status">
            {baseline?.active
              ? `baseline saved · rev ${baseline.model_revision} · ${baseline.token_count} tokens`
              : "no baseline active for this workspace"}
          </span>
        </div>
        <div className="row" style={{ gap: 2 }}>
          <button type="button" className="btn ghost sm" onClick={() => set({ tourOpen: false })} aria-label="Minimise lesson panel">–</button>
          <button type="button" className="btn ghost sm" onClick={() => void restoreLessonBaseline()} aria-label="Leave lesson and restore baseline">✕</button>
        </div>
      </div>
      <div className="tour-bar"><span style={{ transform: `scaleX(${n / l.steps.length})` }} /></div>
      <div className="tour-body">
        <p className="muted small">{l.goal}</p>
        <ol className="tour-steps">
          {l.steps.map((_, i) => <StepRow key={`${l.id}-${i}`} l={l} i={i} c={c} current={i === current} />)}
        </ol>
        {finished && (
          <div className="tour-takeaway">
            <b>What you just saw.</b> {l.takeaway}
          </div>
        )}
        <div className="sr-only" role="status" aria-live="polite">
          {l.title}: step {Math.min(n + 1, l.steps.length)} of {l.steps.length}. {skippedCount ? `${skippedCount} step skipped with reason.` : ""}
          {lessonsData?.challenges?.map((ch: any) => `${ch.title}: ${ch.status}.`).join(" ") || ""}
        </div>
      </div>
      <div className="tour-foot">
        <button type="button" className="btn sm" disabled={lesson === 0 || !!busy} onClick={() => go(lesson - 1)}>← Previous</button>
        <button type="button" className="btn sm ghost" onClick={() => setTab("tour")}>All lessons</button>
        <span className="spacer" />
        <button
          type="button"
          className="btn sm"
          disabled={!!busy || !baseline?.active}
          data-testid="lesson-restore-baseline"
          onClick={() => void restoreLessonBaseline()}
          title="Restore the pre-lesson workspace baseline (Esc)"
        >
          Restore baseline (Esc)
        </button>
        {lesson < LESSONS.length - 1
          ? <button type="button" className={`btn sm ${finished ? "primary" : ""}`} disabled={!!busy} onClick={() => go(lesson + 1)}>Next lesson →</button>
          : <button type="button" className="btn sm primary" disabled={!!busy} onClick={() => void restoreLessonBaseline()}>Finish tour</button>}
      </div>
    </aside>
  );
}

/** The Tour tab: the list of lessons. */
export function TourIndex() {
  const { set, setTab, tourDone } = useLab();
  const c = useCtx();
  const lessonsData = useLessons((s) => s.data);
  const start = (k: number) => { void openLesson(k); };
  const total = LESSONS.reduce((a, l) => a + l.steps.length, 0);
  const doneSteps = LESSONS.reduce((a, l) => a + lessonProgress(l, c, tourDone), 0);
  const skipped = Object.keys(lessonsData?.skipped || {}).length;
  return (
    <>
      <TabHead
        title="Guided tour"
        sub={`${LESSONS.length} hands-on lessons (${total} steps), each a real experiment on the live model with exact substituted equations, units, shapes, assumptions, misconceptions and resettable computed challenges. A lesson card follows you across tabs; buttons can set things up and steps tick using computed state. Escape restores the pre-lesson workspace.`}
        analogy="Like lab bench notebooks: short experiments you can run in any order, each revealing one piece of how the model works."
      >
        <button type="button" className="btn ghost sm" onClick={() => { set({ tourDone: {}, tourData: {} }); try { localStorage.removeItem("lab-tour"); } catch {} }}>Reset progress</button>
      </TabHead>
      <div className="row faint">
        <span>{doneSteps} of {total} steps done{skipped ? ` · ${skipped} unsupported skipped` : ""}</span>
        <span>· about {LESSONS.reduce((a, l) => a + l.minutes, 0)} minutes in total</span>
        <span>· each lesson starts by capturing a restorable baseline, so they can be taken in any order</span>
      </div>
      <div className="row small faint" style={{ marginTop: -6 }}>
        <span><kbd className="kbd">Ctrl</kbd>+<kbd className="kbd">K</kbd> command search</span>
        <span>· <kbd className="kbd">?</kbd> shortcuts</span>
        <span>· <kbd className="kbd">Esc</kbd> restore baseline</span>
      </div>
      <div className="grid2">
        {LESSONS.map((l, k) => {
          const n = lessonProgress(l, c, tourDone);
          const finished = n === l.steps.length;
          const hasChallenge = l.steps.some((s) => s.challenge);
          const hasOp = l.steps.some((s) => s.op);
          return (
            <Card key={l.id} interactive title={<><span className="num faint">{k + 1}</span> {l.title}</>} hint={`${l.tab} · ~${l.minutes} min · ${l.steps.length} steps`}
              actions={<button type="button" className={`btn sm ${finished ? "" : "primary"}`} data-testid={`start-lesson-${l.id}`} onClick={() => start(k)}>{finished ? "Redo" : n > 0 ? "Resume" : "Start"}</button>}>
              <p className="muted">{l.goal}</p>
              <div className="row" style={{ gap: 8 }}>
                <div className="tour-bar" style={{ flex: 1 }}><span style={{ transform: `scaleX(${n / l.steps.length})` }} /></div>
                <span className="faint num">{n}/{l.steps.length}</span>
                {finished && <span className="pill ok">done</span>}
                {hasOp && <span className="pill accent">equation</span>}
                {hasChallenge && <span className="pill warn">computed challenge</span>}
              </div>
            </Card>
          );
        })}
      </div>
    </>
  );
}
