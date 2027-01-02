import React, { useEffect, useLayoutEffect, useMemo, useState } from "react";
import type { FlowData } from "../samplerPreview";
import { useJourney } from "../journey/data";
import { Step, WalkTop } from "./StepFrame";
import { useSketch, useWalk, type Views, type Controls } from "./data";
import { clearFromShort, clearestLook, savedFromShort, savedStep, saveFromShort, saveMode, saveStep, shortHash, shortStopsFor, walkHash, isShortStopId, type StepId } from "./plan";
import { Waiting } from "./kit";
import "./walk.css";

import { views as numbersViews } from "./numbers";
import { views as problemViews } from "./problem";
import { views as lookViews } from "./look";
import { views as thinkViews } from "./think";
import { views as everyViews } from "./every";
import { views as chooseViews } from "./choose";

export const ALL_VIEWS: Views = { ...numbersViews, ...problemViews, ...lookViews, ...thinkViews, ...everyViews, ...chooseViews };

// Keep the reader's choices while a full part page is open. A new sampler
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

/** The ways to see Flow. The explanation stays closed, so the step comes first. */
export function FlowModes({ openMap, shortCount, fullCount }: { openMap: () => void; shortCount?: number; fullCount?: number }) {
  return <div className="w-views"><nav className="w-modes" aria-label="Flow views">
    {shortCount !== undefined && <a href="#flow/short" onClick={() => { clearFromShort(); saveMode("short"); }}>Short walk · {shortCount} stops</a>}
    <a href="#flow/walk" aria-current="page" onClick={() => { clearFromShort(); saveMode("walk"); }}>{fullCount !== undefined ? `Every step · ${fullCount}` : "Step by step"}</a>
    <button type="button" onClick={openMap}>Map</button>
  </nav>
  <details>
    <summary>What are these views?</summary>
    <p>Both show the same model and your own text. <b>Step by step</b> explains one prediction, one idea at a time.{" "}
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

  const histFromShort = typeof history.state?.fromShort === "string" && isShortStopId(history.state.fromShort)
    ? history.state.fromShort
    : null;
  const fromShort = histFromShort ?? savedFromShort();
  if (histFromShort && savedFromShort() !== histFromShort) saveFromShort(histFromShort);
  const shortCount = useMemo(() => shortStopsFor(W.has).length, [W.has]);

  useLayoutEffect(() => {
    if (location.hash !== walkHash(id)) history.replaceState(history.state, "", walkHash(id));
    saveStep(id);
    if (requested !== null && !fromShort) saveMode("walk");
  }, [id, requested, fromShort]);

  const loading = !j.locked && !W.error && (
    (W.has.attention && !W.ins && ["problem", "look", "think"].includes(ch)) ||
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
    {fromShort && <a className="w-back-short" href={shortHash(fromShort)} onClick={() => { clearFromShort(); saveMode("short"); }}>← Back to the short walk</a>}
    <WalkTop W={W}><FlowModes openMap={() => controls.openPart("transformer")} shortCount={shortCount} fullCount={W.steps.length} /></WalkTop>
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
