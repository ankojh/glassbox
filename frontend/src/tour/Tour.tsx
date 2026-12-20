import { useEffect, useRef, useState } from "react";
import { useLab } from "../store";
import { Card, TabHead } from "../components/ui";
import { Ctx, LESSONS, Lesson, Step } from "./lessons";

function useCtx(): Ctx | null {
  const { state, selPos, selLayer, selHead, tourData } = useLab();
  if (!state) return null;
  return { s: state, selPos, selLayer, selHead, data: tourData };
}

function stepDone(l: Lesson, i: number, c: Ctx, done: Record<string, boolean>) {
  const st = l.steps[i];
  let auto = false;
  try { auto = !!st.check?.(c); } catch {}
  return auto || !!done[`${l.id}:${i}`];
}

export function lessonProgress(l: Lesson, c: Ctx | null, done: Record<string, boolean>) {
  if (!c) return 0;
  return l.steps.filter((_, i) => stepDone(l, i, c, done)).length;
}

function StepRow({ l, i, c, current }: { l: Lesson; i: number; c: Ctx; current: boolean }) {
  const { tourDone, tickStep, setTab, tab, generating } = useLab();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const st: Step = l.steps[i];
  const key = `${l.id}:${i}`;
  const isDone = stepDone(l, i, c, tourDone);
  const prevDone = useRef(isDone);
  const [justDone, setJustDone] = useState(false);

  useEffect(() => {
    if (isDone && !prevDone.current) {
      setJustDone(true);
      const t = window.setTimeout(() => setJustDone(false), 320);
      prevDone.current = isDone;
      return () => window.clearTimeout(t);
    }
    prevDone.current = isDone;
  }, [isDone]);

  const text = typeof st.text === "function" ? st.text(c) : st.text;
  return (
    <li className={`tour-step ${isDone ? "done" : ""} ${current ? "current" : ""}`}>
      <label className="tour-check">
        <input
          type="checkbox"
          className="sr-only"
          checked={isDone}
          aria-label={`Step ${i + 1} done`}
          onChange={(e) => tickStep(key, e.target.checked)}
        />
        <span className={`tour-check-box${isDone ? " done" : ""}${justDone ? " animate" : ""}`} aria-hidden="true">
          <svg className="tour-check-svg" width="12" height="12" viewBox="0 0 14 14">
            <path d="M2.5 7.5l3 3 6-7" />
          </svg>
        </span>
      </label>
      <div className="col" style={{ gap: 6 }}>
        <div>{text}</div>
        {(st.action || (st.tab && st.tab !== tab)) && (
          <div className="row" style={{ gap: 6 }}>
            {st.action && (
              <button
                type="button"
                className={`btn sm ${current ? "primary" : ""}`}
                disabled={busy || generating}
                onClick={async () => {
                  setBusy(true); setErr(null);
                  try { await st.action!.run(); if (!st.check) tickStep(key, true); }
                  catch (e: any) { setErr(String(e.message || e)); }
                  finally { setBusy(false); }
                }}
              >
                {busy ? "working…" : st.action.label}
              </button>
            )}
            {st.tab && st.tab !== tab && (
              <button type="button" className="btn sm ghost" onClick={() => setTab(st.tab!)}>open {st.tab} →</button>
            )}
          </div>
        )}
        {err && <span className="error small">{err}</span>}
      </div>
    </li>
  );
}

/** The floating lesson card that follows you across tabs. */
export function TourPanel() {
  const { lesson, tourOpen, set, tourDone, setTab, tickStep } = useLab();
  const c = useCtx();
  // a step that has passed its check stays done, even if a later step changes the state it looked at
  useEffect(() => {
    if (lesson === null || !c) return;
    const l = LESSONS[lesson];
    l.steps.forEach((st, i) => {
      const key = `${l.id}:${i}`;
      let ok = false;
      try { ok = !!st.check?.(c); } catch {}
      if (ok && !tourDone[key]) tickStep(key, true);
    });
  });
  if (lesson === null || !c) return null;
  const l = LESSONS[lesson];
  const n = lessonProgress(l, c, tourDone);
  const current = l.steps.findIndex((_, i) => !stepDone(l, i, c, tourDone));
  const finished = n === l.steps.length;
  const go = (k: number) => {
    set({ lesson: k, tourOpen: true });
    setTab(LESSONS[k].tab);
  };
  if (!tourOpen) {
    return (
      <button type="button" className="tour-pill" onClick={() => set({ tourOpen: true })} aria-label="Open lesson">
        <span className="pill accent">Lesson {lesson + 1}/10</span> {l.title} · {n}/{l.steps.length}
      </button>
    );
  }
  return (
    <aside className="tour-panel" aria-label="Guided lesson">
      <div className="tour-head">
        <div className="col" style={{ gap: 2 }}>
          <span className="faint">Lesson {lesson + 1} of {LESSONS.length} · {n}/{l.steps.length} steps</span>
          <h3>{l.title}</h3>
        </div>
        <div className="row" style={{ gap: 2 }}>
          <button type="button" className="btn ghost sm" onClick={() => set({ tourOpen: false })} aria-label="Minimise">–</button>
          <button type="button" className="btn ghost sm" onClick={() => set({ lesson: null })} aria-label="Leave tour">✕</button>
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
      </div>
      <div className="tour-foot">
        <button type="button" className="btn sm" disabled={lesson === 0} onClick={() => go(lesson - 1)}>← Previous</button>
        <button type="button" className="btn sm ghost" onClick={() => setTab("tour")}>All lessons</button>
        <span className="spacer" />
        {lesson < LESSONS.length - 1
          ? <button type="button" className={`btn sm ${finished ? "primary" : ""}`} onClick={() => go(lesson + 1)}>Next lesson →</button>
          : <button type="button" className="btn sm primary" onClick={() => set({ lesson: null })}>Finish tour</button>}
      </div>
    </aside>
  );
}

/** The Tour tab: the list of lessons. */
export function TourIndex() {
  const { set, setTab, tourDone, lesson } = useLab();
  const c = useCtx();
  const start = (k: number) => {
    set({ lesson: k, tourOpen: true });
    setTab(LESSONS[k].tab);
  };
  const total = LESSONS.reduce((a, l) => a + l.steps.length, 0);
  const doneSteps = LESSONS.reduce((a, l) => a + lessonProgress(l, c, tourDone), 0);
  return (
    <>
      <TabHead
        title="Guided tour"
        sub="Ten hands-on lessons, each a real experiment on the live model. A lesson card follows you across tabs; buttons in it can set things up for you, and steps tick themselves off when the lab reaches the right state."
        analogy="Like lab bench notebooks: short experiments you can run in any order, each revealing one piece of how the model works."
      >
        <button type="button" className="btn ghost sm" onClick={() => { set({ tourDone: {}, tourData: {} }); try { localStorage.removeItem("lab-tour"); } catch {} }}>Reset progress</button>
      </TabHead>
      <div className="row faint">
        <span>{doneSteps} of {total} steps done</span>
        <span>· about {LESSONS.reduce((a, l) => a + l.minutes, 0)} minutes in total</span>
        <span>· each lesson starts by resetting the model, so they can be taken in any order</span>
      </div>
      <div className="grid2">
        {LESSONS.map((l, k) => {
          const n = lessonProgress(l, c, tourDone);
          const finished = n === l.steps.length;
          return (
            <Card key={l.id} interactive title={<><span className="num faint">{k + 1}</span> {l.title}</>} hint={`${l.tab} · ~${l.minutes} min`}
              actions={<button type="button" className={`btn sm ${lesson === k ? "" : "primary"}`} onClick={() => start(k)}>{lesson === k ? "Continue" : finished ? "Redo" : n > 0 ? "Resume" : "Start"}</button>}>
              <p className="muted">{l.goal}</p>
              <div className="row" style={{ gap: 8 }}>
                <div className="tour-bar" style={{ flex: 1 }}><span style={{ transform: `scaleX(${n / l.steps.length})` }} /></div>
                <span className="faint num">{n}/{l.steps.length}</span>
                {finished && <span className="pill ok">done</span>}
              </div>
            </Card>
          );
        })}
      </div>
    </>
  );
}
