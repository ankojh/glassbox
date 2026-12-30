import React, { useCallback, useEffect, useRef, useState } from "react";
import { layerName } from "../layerOrder";
import { Info } from "../../components/Info";
import { Explain } from "../../components/ui";
import { LitWords, wordPlaces } from "../glass/pictures";
import { percent } from "../glass/moments";
import { partForStep, partLabel, type PartId } from "../glass/parts";
import { quotedWord } from "../glass/partShared";
import { Journey, useJourney } from "./data";
import { LayerPicker, Note } from "./parts";
import { PARTS, Quiz, Step, TUTORIALS, Tutorial, numberOf, stepFor } from "./steps";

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
    resume: (id: string, stepIndex: number) => {
      const t = TUTORIALS.find((x) => x.id === id);
      if (!t) return;
      const clamped = Math.max(0, Math.min(t.steps.length - 1, stepIndex));
      save(id, clamped, false);
      setOpenId(id);
    },
    go: (n: number) => { if (open && n >= 0 && n < open.steps.length) save(open.id, n, false); },
    finish: () => { if (open) save(open.id, open.steps.length - 1, true); setOpenId(null); },
    close: () => setOpenId(null),
  };
}
export type TutorialState = ReturnType<typeof useTutorial>;

// ---------------------------------------------------------------- part stops in tours
type ResolvedStop = {
  id: string;
  partGroup: string;
  title: string;
  term: string;
  info: string;
  partId: PartId;
  step?: Step;
  plain?: (j: Journey) => React.ReactNode;
  now?: (j: Journey) => React.ReactNode;
  Visual?: React.ComponentType;
};

function MiniMapVisual() {
  const j = useJourney();
  const top = j.flow.top[0];
  return (
    <div className="jr-stack">
      <ol className="jr-flowline">
        <li><b>In</b><span>{j.flow.tokens.length} tokens · {j.dim} numbers each</span></li>
        <li><b>{j.nLayers} layers</b><span>attention + MLP, repeated</span></li>
        <li><b>Out</b><span>{j.vocab.toLocaleString()} scores → {top ? `${quotedWord(top.text)} ${percent(top.p)}` : "next token"}</span></li>
      </ol>
      <Note>Open the map below to see every part laid out on one sheet and click inside any of them.</Note>
    </div>
  );
}

function MiniAttentionVisual() {
  const j = useJourney();
  const d = j.inside;
  const places = wordPlaces(j).slice(-14);
  const byIndex = new Map((d?.query.keys ?? []).map((k) => [k.i, k.w]));
  const best = [...(d?.query.keys ?? [])].sort((a, b) => b.w - a.w)[0];
  return (
    <div className="jr-stack">
      <LayerPicker withHead />
      {d ? (
        <>
          <LitWords places={places} share={(i) => byIndex.get(i) ?? 0} label={`How head ${d.head} in layer ${d.layer} spreads its attention`} />
          {best && (
            <Note>
              In layer {d.layer}, head {d.head} looks hardest at {quotedWord(best.text)} ({percent(best.w)} of its attention). Open Attention to step through all nine moves inside it.
            </Note>
          )}
        </>
      ) : (
        <Note>Loading attention details for this layer…</Note>
      )}
    </div>
  );
}

const PART_STOPS: Record<string, Omit<ResolvedStop, "id">> = {
  "part:transformer": {
    partGroup: "The big picture",
    title: "The whole transformer",
    term: "Transformer",
    info: "layer",
    partId: "transformer",
    plain: () => "Everything between your text and the next token happens inside one transformer. Your text goes in as tokens (words or parts of words), passes through a stack of layers that each look around and think, and comes out as a chance for every possible next token.",
    now: (j) => <>Your text is {j.flow.tokens.length} tokens, runs through {j.nLayers} layers, and ends with {j.vocab.toLocaleString()} chances, one for each token that could come next.</>,
    Visual: MiniMapVisual,
  },
  "part:attention": {
    partGroup: PARTS[2].title,
    title: "Looking back at earlier tokens",
    term: "Attention",
    info: "attention",
    partId: "attention",
    plain: () => "Attention is the only place where tokens can exchange information. Each token looks back at itself and earlier tokens, scores how useful each one is, and blends what they offer.",
    now: (j) => {
      const d = j.inside;
      const best = [...(d?.query.keys ?? [])].sort((a, b) => b.w - a.w)[0];
      return d && best
        ? <>In layer {d.layer}, head {d.head} gives {percent(best.w)} of its attention to {quotedWord(best.text)}.</>
        : null;
    },
    Visual: MiniAttentionVisual,
  },
};

export function resolveTourStop(id: string, j: Journey): ResolvedStop {
  const partStop = PART_STOPS[id];
  if (partStop) return { id, ...partStop };
  const step = stepFor(id, j);
  return {
    id: step.id,
    partGroup: PARTS[step.part].title,
    title: step.title,
    term: step.term,
    info: step.info,
    partId: partForStep(step.id),
    step,
  };
}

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
export function StepMaths({ step: plain, open }: { step: Step; open?: boolean }) {
  const j = useJourney(), step = stepFor(plain.id, j);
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
  const step = stepFor(id, j);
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

export function QuizBox({ quiz }: { quiz: Quiz }) {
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
export function TutorialPlayer({ t, detailed, onTry, onOpenPart, actions }: {
  t: TutorialState & { open: Tutorial };
  detailed: boolean;
  /** Leave the tutorial and show this step's controls on the page. */
  onTry: (step: Step) => void;
  /** Open the real part inside the transformer while keeping the reader's place in the tour. */
  onOpenPart: (partId: PartId) => void;
  /** Extra buttons for a step, such as "Add the token". */
  actions?: (step: Step) => React.ReactNode;
}) {
  const j = useJourney();
  const { open: tut, at } = t;
  const stop = resolveTourStop(tut.steps[at], j);
  const step = stop.step;
  const last = at === tut.steps.length - 1;
  const layerNum = layerName(j.flow.layers, j.slot);
  const openLabel = stop.partId === "transformer" ? "Open the transformer map" : `Open ${partLabel(stop.partId, layerNum)}`;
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

  let prevGroup = "";
  const nextStop = !last ? resolveTourStop(tut.steps[at + 1], j) : null;
  const nowLine = stop.now?.(j);

  return (
    <div className="jr-player" ref={rootRef} data-step={stop.id}>
      <nav className="jr-outline" ref={listRef} aria-label={`Steps in ${tut.title}`}>
        <ol>
          {tut.steps.map((id, i) => {
            const s = resolveTourStop(id, j);
            const head = s.partGroup !== prevGroup ? (prevGroup = s.partGroup) : null;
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
          <small>{tut.title} · step {at + 1} of {tut.steps.length} · {stop.partGroup}</small>
          <button type="button" className="btn sm ghost" onClick={t.close}>Close tutorial</button>
        </div>
        <div className="narrator-progress" aria-hidden="true"><span style={{ transform: `scaleX(${(at + 1) / tut.steps.length})` }} /></div>
        <div className="row">
          <h2 ref={headRef} tabIndex={-1}>{stop.title}</h2>
          <span className="flow-term">{stop.term}<Info term={stop.info} /></span>
        </div>
        {step ? (
          <StepBody step={step} detailed={detailed} />
        ) : (
          <>
            {stop.plain && <p className="jr-plain">{stop.plain(j)}</p>}
            {nowLine && <p className="jr-now"><b>In your text:</b> {nowLine}</p>}
            {stop.Visual && <stop.Visual />}
          </>
        )}
        {step?.quiz && <QuizBox key={step.id} quiz={step.quiz} />}
        <div className="row jr-tour-actions">
          <button
            type="button"
            className="btn"
            data-action="tour-open-part"
            data-part={stop.partId}
            onClick={() => onOpenPart(stop.partId)}
          >
            {openLabel} →
          </button>
          {step && actions?.(step)}
          {step?.tryIt && <button type="button" className="btn ghost" onClick={() => onTry(step)}>{step.tryIt} (leaves the tutorial) →</button>}
        </div>
        <div className="jr-nav">
          <button type="button" className="btn" disabled={at === 0} onClick={() => t.go(at - 1)}>← Back</button>
          <span className="faint">You can also use the ← and → keys</span>
          <button type="button" className="btn primary" onClick={next}>{last ? "Finish" : `Next: ${nextStop!.title} →`}</button>
        </div>
      </article>
    </div>
  );
}

// ---------------------------------------------------------------- the same step as a station on the page
export function StepStation({ id, stale, detailed, children }: { id: string; stale: boolean; detailed: boolean; children?: React.ReactNode }) {
  const step = stepFor(id, useJourney());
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
