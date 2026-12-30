import { useEffect, useRef, useState } from "react";
import { useLab } from "../store";
import { Card, TabHead } from "../components/ui";
import { Ctx, isLessonModel, LESSON_MODEL, LESSONS, SUGGESTED_FIRST_THREE, Lesson, Step } from "./lessons";
import { useModelShape } from "../model/shape";
import { leaveWithoutRestoring, lessonWait, openLesson, restoreLessonBaseline, savedWorkspace, useLessonWait } from "./actions";
import { ChallengeBox, OpMath } from "../lessons/LessonUi";
import { useLessons } from "../lessons/store";
import { useLayout } from "../layout/store";
import { Resizer } from "../shell/Resizer";
import { openSection, pageTitle, sectionById } from "../shell/sections";
import { useUi } from "../shell/store";

function useCtx(): Ctx | null {
  const { state, selPos, selLayer, selHead, tourData } = useLab();
  const lessons = useLessons((s) => s.data);
  const m = useModelShape();
  if (!state) return null;
  return { s: state, selPos, selLayer, selHead, data: tourData, m, lessons };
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
  const { tourDone, tickStep, setTab, tab } = useLab();
  const wait = useLessonWait();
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
  const isActing = actionBusy === key;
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
              exercise: {ch?.passed ? "passed" : ch?.status || "not tried yet"}
            </span>
            {ch?.message && <span className="faint">{ch.message}</span>}
          </div>
        )}
        {unsupported && (
          <div className="step-unsupported" role="note">
            <span className="small">
              <b>This step does not fit the loaded model:</b> {support.reason}
            </span>
            <button
              type="button"
              className="btn sm"
              disabled={wait !== null || skipped}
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
              {skipped ? `Skipped: ${support.skipped_reason || support.reason}` : "Skip this step"}
            </button>
          </div>
        )}
        {(st.action || st.section || (st.tab && st.tab !== tab)) && !skipped && (
          <div className="row" style={{ gap: 6 }}>
            {st.action && (
              <button
                type="button"
                className={`btn sm ${current ? "primary" : ""}`}
                disabled={wait !== null || !savedWorkspace()}
                data-testid={`step-action-${l.id}-${i}`}
                onClick={async () => {
                  if (lessonWait() || !savedWorkspace()) return;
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
                {isActing ? "working…" : st.action.label}
              </button>
            )}
            {st.section ? (
              <button type="button" className="btn sm ghost" data-testid={`step-section-${l.id}-${i}`} onClick={() => openSection(st.section!)}>
                Go to {sectionById(st.section).label} →
              </button>
            ) : st.tab && st.tab !== tab && (
              <button type="button" className="btn sm ghost" onClick={() => setTab(st.tab!)}>
                Open {pageTitle(st.tab)} →
              </button>
            )}
          </div>
        )}
        {err && <span className="error small" role="alert">{err}</span>}
      </div>
    </li>
  );
}

/** What the server is doing with the saved workspace, or what went wrong and the ways on from there. */
function LessonNote() {
  const change = useLessons((s) => s.change);
  const lesson = useLab((s) => s.lesson);
  const wait = useLessonWait();
  const first = useRef<HTMLButtonElement>(null);
  const failed = !!change?.error;
  // The button that was pressed is disabled while waiting, which drops its focus.
  useEffect(() => {
    if (failed && document.activeElement === document.body) first.current?.focus();
  }, [failed]);
  if (change && !change.error) {
    return (
      <div className="lesson-note" role="status" data-testid="lesson-note">
        <b>{wait}</b>
        <span>{change.kind === "start"
          ? `“${LESSONS[change.lesson!].title}” opens once a copy is saved, so you can get everything back when you leave.`
          : "The lesson closes once your saved copy is back."}</span>
      </div>
    );
  }
  if (change) {
    const start = change.kind === "start";
    return (
      <div className="lesson-note failed" role="alert" data-testid="lesson-note">
        <b>{start ? `“${LESSONS[change.lesson!].title}” did not start` : "Your workspace was not restored"}</b>
        <span>{start
          ? lesson === null ? "Your workspace could not be saved first, so the lesson has changed nothing." : "The lesson below is still open, and nothing was changed."
          : `${lesson === null ? "" : "The lesson is still open. "}Try again to get back the workspace you had before it.`}</span>
        <span className="small">Reason: {change.error}</span>
        <div className="row">
          <button ref={first} type="button" className="btn sm primary" disabled={wait !== null} data-testid="lesson-retry"
            onClick={() => void (start ? openLesson(change.lesson!) : restoreLessonBaseline())}>Try again</button>
          <button type="button" className="btn sm" onClick={() => useLessons.setState({ change: null })}>
            {lesson === null ? "Close" : "Keep working"}
          </button>
        </div>
      </div>
    );
  }
  if (lesson === null || savedWorkspace()) return null;
  return (
    <div className="lesson-note failed" role="alert" data-testid="lesson-note">
      <b>The copy saved before this lesson is gone</b>
      <span>The model or the server session has changed since then. Steps are paused, because there is nothing to go back to. Your workspace stays as it is now.</span>
      <div className="row">
        <button type="button" className="btn sm primary" disabled={wait !== null} onClick={() => void openLesson(lesson)}>Save a new copy and continue</button>
        <button type="button" className="btn sm" disabled={wait !== null} onClick={leaveWithoutRestoring}>Leave lesson</button>
      </div>
    </div>
  );
}

/** The floating or docked lesson card that follows you across tabs. */
export function TourPanel() {
  const { lesson, tourOpen, set, setTab, tourDone, tickStep } = useLab();
  const c = useCtx();
  const lessonsData = useLessons((s) => s.data);
  const change = useLessons((s) => s.change);
  const wait = useLessonWait();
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

  if (lesson === null || !c) {
    return change && (
      <aside className={`tour-panel tour-dock-${layout.tourDock}`} aria-label="Guided lesson"><LessonNote /></aside>
    );
  }
  const l = LESSONS[lesson];
  const n = lessonProgress(l, c, tourDone);
  const current = l.steps.findIndex((_, i) => !stepDone(l, i, c, tourDone));
  const finished = n === l.steps.length;
  const go = (k: number) => { void openLesson(k); };
  const baseline = savedWorkspace();
  const leave = () => { if (baseline) void restoreLessonBaseline(); else leaveWithoutRestoring(); };
  const skippedCount = l.steps.filter((_, i) => c.lessons?.step_support?.[l.id]?.[i]?.skipped).length;
  if (!tourOpen) {
    return (
      <button type="button" className="tour-pill" onClick={() => set({ tourOpen: true })} aria-label="Open lesson">
        <span className="pill accent">Lesson {lesson + 1}/{LESSONS.length}</span> {change && !change.error ? wait : `${l.title} · ${n}/${l.steps.length}`}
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
            {baseline
              ? `your workspace is saved (${baseline.token_count} tokens) and comes back when you leave`
              : "no saved copy of this workspace"}
          </span>
        </div>
        <div className="row" style={{ gap: 2 }}>
          <button type="button" className="btn ghost sm" onClick={() => set({ tourOpen: false })} aria-label="Minimise lesson panel">–</button>
          <button type="button" className="btn ghost sm" disabled={wait !== null} onClick={leave} aria-label={baseline ? "Leave lesson and restore my workspace" : "Leave lesson"}>✕</button>
        </div>
      </div>
      <div>
        <div className="tour-bar"><span style={{ transform: `scaleX(${n / l.steps.length})` }} /></div>
        <LessonNote />
      </div>
      <div className="tour-body">
        <p className="muted small">{l.goal}</p>
        {c.m.layers !== null && !isLessonModel(c.m) && (
          <p className="small" data-testid="lesson-other-model" style={{ margin: 0 }}>
            The results this lesson describes were measured on {LESSON_MODEL}. You have {c.m.name} loaded, so expect different words and numbers.
          </p>
        )}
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
        <button type="button" className="btn sm" disabled={lesson === 0 || wait !== null} onClick={() => go(lesson - 1)}>← Previous</button>
        <button type="button" className="btn sm ghost" onClick={() => setTab("tour")}>All lessons</button>
        <span className="spacer" />
        <button
          type="button"
          className="btn sm"
          disabled={wait !== null || !baseline}
          data-testid="lesson-restore-baseline"
          onClick={() => void restoreLessonBaseline()}
          title="Leave the lesson and get back the text, edits and settings you had before it (Esc)"
        >
          Restore my workspace (Esc)
        </button>
        {lesson < LESSONS.length - 1
          ? <button type="button" className={`btn sm ${finished ? "primary" : ""}`} disabled={wait !== null} onClick={() => go(lesson + 1)}>Next lesson →</button>
          : <button type="button" className="btn sm primary" disabled={wait !== null} onClick={leave}>Finish tour</button>}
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
  const wait = useLessonWait();
  const starting = useLessons((s) => (s.change?.kind === "start" && !s.change.error ? s.change.lesson : null));
  const total = LESSONS.reduce((a, l) => a + l.steps.length, 0);
  const doneSteps = LESSONS.reduce((a, l) => a + lessonProgress(l, c, tourDone), 0);
  const skipped = Object.keys(lessonsData?.skipped || {}).length;
  return (
    <>
      <TabHead
        title="Guided tour"
        sub={`${LESSONS.length} short lessons you do yourself, on the loaded model. A card tells you what to press and why, and goes with you from page to page. Your workspace is saved first and comes back when you leave with Escape. A few lessons use small made-up examples, and say so.`}
        analogy="Like a set of short science experiments. Take them in any order."
      >
        <button type="button" className="btn ghost sm" onClick={() => { set({ tourDone: {}, tourData: {} }); try { localStorage.removeItem("lab-tour"); } catch {} }}>Reset progress</button>
      </TabHead>
      <div className="row faint">
        <span>{doneSteps} of {total} steps done{skipped ? ` · ${skipped} skipped` : ""}</span>
        <span>· about {LESSONS.reduce((a, l) => a + l.minutes, 0)} minutes in total</span>
      </div>
      <div className="row small faint" style={{ marginTop: -6 }}>
        <span><kbd className="kbd">Ctrl</kbd>+<kbd className="kbd">K</kbd> command search</span>
        <span>· <kbd className="kbd">?</kbd> shortcuts</span>
        <span>· <kbd className="kbd">Esc</kbd> leave a lesson and restore my workspace</span>
      </div>
      <Card title="Suggested first three" hint="~15 minutes in all · no earlier lesson needed">
        <p className="small muted">All three use your own text. Together they explain the loop, the dice and the pieces that every other lesson relies on.</p>
        <div className="tour-first-three">
          {SUGGESTED_FIRST_THREE.map((id) => {
            const k = LESSONS.findIndex((x) => x.id === id);
            const l = LESSONS[k];
            const n = lessonProgress(l, c, tourDone);
            const finished = n === l.steps.length;
            return (
              <div key={id} className="tour-first-item">
                <b>{l.title}</b>
                <span className="small muted">{l.teaches}</span>
                <button type="button" className={`btn sm ${finished ? "" : "primary"}`} disabled={wait !== null} onClick={() => start(k)}>
                  {starting === k ? "Saving…" : finished ? "Redo" : n > 0 ? "Resume" : "Start"} (~{l.minutes} min)
                </button>
              </div>
            );
          })}
        </div>
      </Card>
      <div className="grid2">
        {LESSONS.map((l, k) => {
          const n = lessonProgress(l, c, tourDone);
          const finished = n === l.steps.length;
          const hasChallenge = l.steps.some((s) => s.challenge);
          const hasOp = l.steps.some((s) => s.op);
          return (
            <Card key={l.id} interactive title={<><span className="num faint">{k + 1}</span> {l.title}</>} hint={`${pageTitle(l.tab)} · ~${l.minutes} min · ${l.steps.length} steps`}
              actions={<button type="button" className={`btn sm ${finished ? "" : "primary"}`} data-testid={`start-lesson-${l.id}`} disabled={wait !== null} onClick={() => start(k)}>{starting === k ? "Saving…" : finished ? "Redo" : n > 0 ? "Resume" : "Start"}</button>}>
              <p className="muted"><b>What it teaches:</b> {l.teaches}</p>
              <p className="small faint">{l.goal}</p>
              <div className="row" style={{ gap: 8 }}>
                <div className="tour-bar" style={{ flex: 1 }}><span style={{ transform: `scaleX(${n / l.steps.length})` }} /></div>
                <span className="faint num">{n}/{l.steps.length}</span>
                {finished && <span className="pill ok">done</span>}
                {hasOp && <span className="pill accent">equation</span>}
                {hasChallenge && <span className="pill warn">exercise</span>}
              </div>
            </Card>
          );
        })}
      </div>
    </>
  );
}
