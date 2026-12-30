import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { FlowData } from "../samplerPreview";
import { partLabel } from "../glass/parts";
import { useJourney } from "../journey/data";
import { quizFor } from "./quizzes";
import { QuizBox } from "../journey/Tutorials";
import { layerName } from "../layerOrder";
import { useSketch, useWalk, type Walk, type Views, type Controls } from "./data";
import { GLASS_HASH, chaptersOf, clearestLook, progressOf, savedStep, saveStep, walkHash, type StepId } from "./plan";
import { Waiting } from "./kit";
import "./walk.css";

import { views as numbersViews } from "./numbers";
import { views as problemViews } from "./problem";
import { views as lookViews } from "./look";
import { views as thinkViews } from "./think";
import { views as chooseViews } from "./choose";

const ALL_VIEWS: Views = { ...numbersViews, ...problemViews, ...lookViews, ...thinkViews, ...chooseViews };

// Keep the reader's choices while a full page or the glass is open. A new sampler
// result can have a new revision and still be about exactly the same text.
type Choice = { slot: number; head: number };
type Reader = { text: string; choice: Choice | null; sel: number | null; picks: number[] };
export function useReader(flow: FlowData | null) {
  const text = useMemo(() => !flow || flow.empty ? "" :
    [flow.version.model_revision, ...flow.tokens.map((t) => t.id)].join(","), [flow]);
  const [reader, update] = useState<Reader>({ text, choice: null, sel: null, picks: [] });
  if (reader.text !== text) update({ text, choice: null, sel: null, picks: [] });
  return {
    ...reader,
    openLayer: (slot: number, head: number) => update((r) => ({ ...r, choice: { slot, head }, sel: null })),
    resetLayer: () => update((r) => ({ ...r, choice: null, sel: null })),
    setSel: (sel: number) => update((r) => ({ ...r, sel })),
    togglePick: (i: number) => update((r) => ({ ...r, picks: r.picks.includes(i) ? r.picks.filter((p) => p !== i) : [...r.picks, i] })),
  };
}

/** The three ways to see Flow. The explanation stays closed, so the lesson comes first. */
export function FlowModes({ glass, openMap }: { glass?: boolean; openMap: () => void }) {
  return <div className="w-views"><nav className="w-modes" aria-label="Flow views">
    <a href="#flow" aria-current={!glass ? "page" : undefined}>Step by step</a>
    <a href={GLASS_HASH} aria-current={glass ? "page" : undefined}>Glass</a>
    <button type="button" onClick={openMap}>Map</button>
  </nav>
  <details>
    <summary>What are these views?</summary>
    <p>All three show the same model and your own text. <b>Step by step</b> explains one prediction, one idea at a time.{" "}
      <b>Glass</b> is one long scene you slide through, from your text to the next token.{" "}
      <b>Map</b> shows every part of the transformer on one page. Press a part to read about it.</p>
  </details></div>;
}

type Props = Pick<Controls, "acts" | "prompt" | "write" | "openPart"> & {
  requested: StepId | null; reader: ReturnType<typeof useReader>; retry: () => void;
};

export function WalkPage({ requested, reader, retry, ...controls }: Props) {
  const j = useJourney(), sketch = useSketch(j);
  const { pieces, looks } = sketch;
  const choice = reader.choice && reader.choice.slot < j.nLayers && reader.choice.head < j.model.heads ? reader.choice : null;
  const opened = useMemo(() => {
    if (!choice) return clearestLook(j.nLayers, j.flow.pos, pieces, looks);
    const { slot, head } = choice;
    // looks.at is a maximum across heads, so it cannot describe a manual pick.
    const top = j.inside?.slot === slot ? j.inside.heads.find((h) => h.head === head)?.top : null;
    return { slot, head, i: top?.i ?? j.flow.pos, w: top?.w ?? 0 };
  }, [choice, j.nLayers, j.flow, j.inside, pieces, looks]);
  useLayoutEffect(() => {
    if (j.locked || !j.nLayers) return;
    if (j.slot !== opened.slot) j.setSlot(opened.slot);
    if (j.head !== opened.head) j.setHead(opened.head);
  }, [j, opened]);

  const W = useWalk(j, opened, requested ?? savedStep() ?? "job", sketch, { ...controls, ...reader, custom: !!choice });
  const { id, ch } = W.step;
  const [attempt, retryStep] = useState(0);

  useLayoutEffect(() => {
    if (location.hash !== walkHash(id)) history.replaceState(null, "", walkHash(id));
    saveStep(id);
  }, [id, requested]);

  const loading = !j.locked && !W.error && (
    (W.has.attention && !W.ins && ["problem", "look", "think", "layers"].includes(ch)) ||
    (ch === "look" && (!W.more || !W.match)) ||
    (ch === "think" && W.has.neurons && W.mlpStatus === "loading") ||
    (ch === "choose" && !W.out) ||
    ((id === "space" || id === "only-a-place") && !W.space)
  );
  const n = W.steps.indexOf(W.step);
  const back = W.steps[n - 1], next = W.steps[n + 1];
  useEffect(() => {
    const move = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.altKey || e.metaKey || e.ctrlKey || e.shiftKey) return;
      const el = e.target as HTMLElement;
      if (el.isContentEditable || el.closest?.('input,select,textarea,[role="slider"],[role="dialog"],.w-scene')) return;
      const to = e.key === "ArrowLeft" ? back : e.key === "ArrowRight" ? next : null;
      if (to) { e.preventDefault(); location.hash = walkHash(to.id); }
    };
    window.addEventListener("keydown", move);
    return () => window.removeEventListener("keydown", move);
  }, [back, next]);

  return <div className="w-root" data-walk={id}>
    <div className="w-top">
      <FlowModes openMap={() => controls.openPart("transformer")} />
      {n > 0 && <a href={walkHash("job")}>Start again</a>}
    </div>
    <nav className="w-chapters" aria-label="Chapters">
      {chaptersOf(W.steps).map(({ id, name, n: i, steps: [first] }) => {
        const active = id === ch;
        return <a key={id} href={walkHash(first.id)} aria-current={active ? "step" : undefined}
          aria-label={`Chapter ${i}. ${name}`} title={name}
          className={W.steps.indexOf(first) < n && !active ? "passed" : ""}>
          <span>{i}</span><b>{name}</b>
        </a>;
      })}
    </nav>
    {!W.has.attention && <p className="w-note">This run has no attention data. The path skips the layer pictures.</p>}
    {loading && <Waiting forWhat="the model’s numbers" />}
    {W.error && !j.locked && <p role="alert" className="w-note">Some numbers couldn’t be loaded. {W.error} <button className="w-quiet" onClick={retry}>Try again</button></p>}
    <ChapterGuard key={id + attempt} retry={() => retryStep((x) => x + 1)}>
      <Step W={W} views={ALL_VIEWS} />
    </ChapterGuard>
  </div>;
}

function Failed({ retry }: { retry: () => void }) {
  return <p role="alert">This step couldn’t open. <button className="w-quiet" onClick={retry}>Try again</button></p>;
}
class ChapterGuard extends React.Component<React.PropsWithChildren<{ retry: () => void }>, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() { return this.state.failed ? <Failed retry={this.props.retry} /> : this.props.children; }
}

function Step({ W, views }: { W: Walk; views: Views }) {
  const { step, steps } = W;
  const { ch, id, part } = step;
  const view = views[id];
  const chapter = chaptersOf(steps).find((c) => c.id === ch)!;
  const local = chapter.steps, at = local.indexOf(step);
  const n = steps.indexOf(step), back = steps[n - 1], next = steps[n + 1];
  const quiz = step.quiz && quizFor(step.quiz);
  const [lead, rest] = view?.head(W) ?? [id, ""];
  const headline = useRef<HTMLHeadingElement>(null);
  // Only mounting a new step moves the reader. Details, edits and quiz answers
  // can all change the words in the headline without taking focus from a control.
  useLayoutEffect(() => {
    document.querySelector(".main")?.scrollTo({ top: 0, behavior: "instant" });
    headline.current?.focus({ preventScroll: true });
  }, []);
  const aboutLabel = part === "transformer" ? "the transformer"
    : part === "layer" ? "one layer"
    : part === "gate" && !W.j.model.gated ? "the curve"
    : part ? partLabel(part, W.layer) : "";
  const words = view && <>
    <h2>Why it is needed</h2><div>{view.why(W)}</div>
    <h2>What happens</h2><div>{view.what(W)}</div>
  </>;
  return <article className="w-step">
    <div className="w-title">
      <p data-testid="walk-progress">{progressOf(steps, step)}</p>
      <h1 ref={headline} tabIndex={-1}>{lead} <span>{rest}</span></h1>
    </div>
    <div className="w-visual">
      <div className="w-sheet">
        {view ? <view.picture W={W} /> : <p>{id}</p>}
        {ch === "problem" && id === "up-to-here" && <LayerPicker W={W} />}
      </div>
      <nav className="w-steps" aria-label={`Steps in ${chapter.name}`}>
        {local.map((s, i) => {
          const v = views[s.id], value = i < at && v?.value?.(W);
          return <a key={s.id} href={walkHash(s.id)} aria-current={i === at ? "step" : undefined}>
            {v?.term(W) ?? s.id}{value && <b>{value}</b>}
          </a>;
        })}
      </nav>
    </div>
    <div className="w-copy">
      {view && <>
        {view.fold ? <details><summary>{view.fold}</summary><div>{words}</div></details> : words}
        {view.exact && <details><summary>The exact numbers</summary><div>{view.exact(W)}</div></details>}
      </>}
      {quiz && <details><summary>Quick check</summary><QuizBox quiz={quiz} /></details>}
      {part && <button className="w-quiet w-about" onClick={() => W.openPart(part)}>Everything about {aboutLabel} ›</button>}
    </div>
    <nav className="w-actions" aria-label="Move between steps">
      {back && <a href={walkHash(back.id)} className="w-back">Back</a>}
      <a className="w-next" href={walkHash(next?.id ?? "job")}>
        <span>{view?.next(W) ?? (next ? "Next" : "Start again")}</span>
        <span aria-hidden="true">→</span>
      </a>
    </nav>
  </article>;
}

function LayerPicker({ W }: { W: Walk }) {
  const { slot, head } = W.opened;
  return <details className="w-picker">
    <summary>Open another layer instead</summary>
    <label>Layer <select value={slot} disabled={W.j.locked} onChange={(e) => W.openLayer(+e.target.value, head)}>
      {W.j.flow.layers.slice(1).map((_, i) => <option key={i} value={i}>{layerName(W.j.flow.layers, i)}</option>)}
    </select></label>
    <label>Head <select value={head} disabled={W.j.locked} onChange={(e) => W.openLayer(slot, +e.target.value)}>
      {Array.from({ length: W.j.model.heads }, (_, i) => <option key={i}>{i}</option>)}
    </select></label>
    {W.custom && <button className="w-quiet" onClick={W.resetLayer}>Use the clearest look</button>}
  </details>;
}
