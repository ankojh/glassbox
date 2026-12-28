import React, { useCallback, useEffect, useRef, useState } from "react";
import { Info } from "../../components/Info";
import { Explain } from "../../components/ui";
import { useJourney } from "./data";
import { PARTS, Quiz, Step, TUTORIALS, Tutorial, numberOf, stepById } from "./steps";

// ---------------------------------------------------------------- progress
type Progress = Record<string, { at: number; done: boolean }>;
const KEY = "lab-flow-tutorials";
function load(): Progress {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) || "{}");
    const out: Progress = {};
    for (const t of TUTORIALS) {
      const p = raw?.[t.id];
      if (p && Number.isInteger(p.at)) out[t.id] = { at: Math.max(0, Math.min(t.steps.length - 1, p.at)), done: !!p.done };
    }
    return out;
  } catch { return {}; }
}

export function useTutorial() {
  const [progress, setProgress] = useState<Progress>(load);
  const [openId, setOpenId] = useState<string | null>(null);
  const open = TUTORIALS.find((t) => t.id === openId) ?? null;
  const save = useCallback((id: string, at: number, done: boolean) => {
    setProgress((p) => {
      const next = { ...p, [id]: { at, done: done || !!p[id]?.done } };
      try { localStorage.setItem(KEY, JSON.stringify(next)); } catch {}
      return next;
    });
  }, []);
  const at = open ? progress[open.id]?.at ?? 0 : 0;
  return {
    progress, open, at,
    start: (id: string) => {
      const p = progress[id];
      const t = TUTORIALS.find((x) => x.id === id)!;
      // Pick up where they left off; a finished tutorial starts over.
      save(id, p && !(p.done && p.at === t.steps.length - 1) ? p.at : 0, false);
      setOpenId(id);
    },
    go: (n: number) => { if (open && n >= 0 && n < open.steps.length) save(open.id, n, false); },
    finish: () => { if (open) save(open.id, open.steps.length - 1, true); setOpenId(null); },
    close: () => setOpenId(null),
  };
}
export type TutorialState = ReturnType<typeof useTutorial>;

// ---------------------------------------------------------------- picker
export function TutorialPicker({ t, disabled }: { t: TutorialState; disabled: boolean }) {
  return (
    <section className="jr-picker" aria-label="Guided tutorials">
      <h2>Guided tutorials</h2>
      <div className="jr-picker-grid">
        {TUTORIALS.map((x) => {
          const p = t.progress[x.id];
          const state = p?.done ? "Done" : p && p.at > 0 ? `Step ${p.at + 1} of ${x.steps.length}` : `${x.steps.length} steps · about ${x.minutes} min`;
          return (
            <button key={x.id} type="button" disabled={disabled} data-tutorial={x.id} className={`jr-pick${p?.done ? " done" : ""}`} onClick={() => t.start(x.id)}>
              <b>{x.title}</b><span>{x.blurb}</span><small>{p?.done ? "✓ " : ""}{state}</small>
            </button>
          );
        })}
      </div>
    </section>
  );
}

// ---------------------------------------------------------------- one step
export function StepMaths({ step, open }: { step: Step; open?: boolean }) {
  const j = useJourney();
  return (
    <Explain key={String(open)} title="The exact details" open={open}>
      <p>{typeof step.maths === "function" ? step.maths(j) : step.maths}</p>
      {step.mixup && <p><b>Easy to mix up:</b> {step.mixup}</p>}
    </Explain>
  );
}

/** The plain explanation of a step, and what it looks like for the current text. */
export function StepIntro({ id }: { id: string }) {
  const j = useJourney();
  const step = stepById[id];
  const now = step.now?.(j);
  return (
    <>
      <p className="jr-plain">{typeof step.plain === "function" ? step.plain(j) : step.plain}</p>
      {now && <p className="jr-now"><b>In your text:</b> {now}</p>}
    </>
  );
}

export function StepBody({ step, detailed }: { step: Step; detailed: boolean }) {
  return (
    <>
      <StepIntro id={step.id} />
      <step.Visual />
      <StepMaths step={step} open={detailed} />
    </>
  );
}

function QuizBox({ quiz }: { quiz: Quiz }) {
  const [pick, setPick] = useState<number | null>(null);
  const chosen = pick === null ? null : quiz.options[pick];
  return (
    <fieldset className="jr-quiz">
      <legend>Quick check</legend>
      <p>{quiz.q}</p>
      {quiz.options.map((o, i) => (
        <button key={i} type="button" aria-pressed={pick === i} className={`btn${pick === i ? (o.ok ? " right" : " wrong") : ""}`} onClick={() => setPick(i)}>
          {pick === i ? (o.ok ? "✓ " : "✗ ") : ""}{o.t}
        </button>
      ))}
      <p role="status" className="jr-quiz-why">{chosen && <><b>{chosen.ok ? "Correct." : "Not quite."}</b> {chosen.why}</>}</p>
    </fieldset>
  );
}

// ---------------------------------------------------------------- player
export function TutorialPlayer({ t, detailed, onTry, actions }: {
  t: TutorialState & { open: Tutorial };
  detailed: boolean;
  /** Leave the tutorial and show this step's controls on the page. */
  onTry: (step: Step) => void;
  /** Extra buttons for a step, such as "Add the word". */
  actions?: (step: Step) => React.ReactNode;
}) {
  const { open: tut, at } = t;
  const step = stepById[tut.steps[at]];
  const last = at === tut.steps.length - 1;
  const headRef = useRef<HTMLHeadingElement>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLElement>(null);
  const next = () => (last ? t.finish() : t.go(at + 1));

  // A new step starts at its top, with focus on the heading for keyboard and screen-reader users.
  useEffect(() => {
    rootRef.current?.scrollIntoView({ block: "start", behavior: "instant" as ScrollBehavior });
    headRef.current?.focus({ preventScroll: true });
    // Keep the current step in view in the list, without moving the page.
    const list = listRef.current, on = list?.querySelector<HTMLElement>("[aria-current]");
    if (list && on) list.scrollTop += on.getBoundingClientRect().top - list.getBoundingClientRect().top - list.clientHeight / 2;
  }, [tut.id, at]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || e.defaultPrevented) return;
      const el = e.target as HTMLElement | null;
      if (el?.closest("input, textarea, select, [contenteditable], [role=dialog]")) return;
      if (e.key === "ArrowRight" && !last) t.go(at + 1);
      else if (e.key === "ArrowLeft") t.go(at - 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  let part = -1;
  return (
    <div className="jr-player" ref={rootRef} data-step={step.id}>
      <nav className="jr-outline" ref={listRef} aria-label={`Steps in ${tut.title}`}>
        <ol>
          {tut.steps.map((id, i) => {
            const s = stepById[id];
            const head = s.part !== part ? PARTS[(part = s.part)].title : null;
            return (
              <li key={id}>
                {head && <small>{head}</small>}
                <button type="button" aria-current={i === at ? "step" : undefined} className={i === at ? "on" : i < at ? "seen" : ""} onClick={() => t.go(i)}>
                  <span className="num">{i + 1}</span>{s.title}
                </button>
              </li>
            );
          })}
        </ol>
      </nav>
      <article className="card jr-stage">
        <div className="jr-stage-head">
          <small>{tut.title} · step {at + 1} of {tut.steps.length} · {PARTS[step.part].title}</small>
          <button type="button" className="btn sm ghost" onClick={t.close}>Close tutorial</button>
        </div>
        <div className="narrator-progress" aria-hidden="true"><span style={{ transform: `scaleX(${(at + 1) / tut.steps.length})` }} /></div>
        <div className="row">
          <h2 ref={headRef} tabIndex={-1}>{step.title}</h2>
          <span className="flow-term">{step.term}<Info term={step.info} /></span>
        </div>
        <StepBody step={step} detailed={detailed} />
        {step.quiz && <QuizBox key={step.id} quiz={step.quiz} />}
        {(step.tryIt || actions?.(step)) && (
          <div className="row">
            {actions?.(step)}
            {step.tryIt && <button type="button" className="btn" onClick={() => onTry(step)}>{step.tryIt} (leaves the tutorial) →</button>}
          </div>
        )}
        <div className="jr-nav">
          <button type="button" className="btn" disabled={at === 0} onClick={() => t.go(at - 1)}>← Back</button>
          <span className="faint">You can also use the ← and → keys</span>
          <button type="button" className="btn primary" onClick={next}>{last ? "Finish" : `Next: ${stepById[tut.steps[at + 1]].title} →`}</button>
        </div>
      </article>
    </div>
  );
}

// ---------------------------------------------------------------- the same step as a station on the page
export function StepStation({ id, stale, detailed, children }: { id: string; stale: boolean; detailed: boolean; children?: React.ReactNode }) {
  const step = stepById[id];
  return (
    <section className={`flow-station${stale ? " stale" : ""}`} id={`flow-step-${id}`} data-step={id}>
      <span className="flow-num">{numberOf(id)}</span>
      <div className="card">
        <div className="card-head">
          <h3>{step.title}</h3>
          <span className="flow-term">{step.term}<Info term={step.info} /></span>
          <span className="spacer" />
          {stale && <span className="pill warn">Out of date</span>}
        </div>
        <StepBody step={step} detailed={detailed} />
        {children}
      </div>
    </section>
  );
}

export function PartHead({ n }: { n: number }) {
  return (
    <header className="jr-part" id={`flow-part-${n + 1}`}>
      <small>Part {n + 1} of {PARTS.length}</small>
      <h2>{PARTS[n].title}</h2>
      <p>{PARTS[n].sub}</p>
    </header>
  );
}
