import React, { useState } from "react";
import { Seg, Switch } from "../../components/ui";
import { useLab } from "../../store";
import { layerName, timeOf } from "../layerOrder";
import { useJourney } from "../journey/data";
import { PARTS, STEPS, stepFor } from "../journey/steps";
import { QuizBox } from "../journey/Tutorials";
import { Kind, STEPS_AT, kindOf } from "./moments";
import { partForStep, partLabel, partToHash, type PartId } from "./parts";

const TITLES: Record<Kind, string> = { words: "Words, in detail", numbers: "Numbers, in detail", meaning: "Meaning, in detail", layer: "", answer: "The answer, in detail" };

export type OpenSteps = Record<string, boolean>;
export function Closer({ at, open, setOpen, whole, setWhole, render, isStale, onOpenPart }: {
  at: number;
  open: OpenSteps; setOpen: (o: OpenSteps) => void;
  /** Every step on one page, instead of only those for this moment. */
  whole: boolean; setWhole: (v: boolean) => void;
  render: (id: string) => React.ReactNode;
  isStale: (id: string) => boolean;
  onOpenPart: (id: PartId) => void;
}) {
  const j = useJourney();
  const { flowDetailed, setFlowDetailed } = useLab();
  const kind = kindOf(at, j.nLayers);
  const ids = whole ? STEPS.map((s) => s.id) : STEPS_AT[kind];
  const allOpen = ids.every((id) => open[id]);
  const name = kind === "layer" ? `Inside layer ${layerName(j.flow.layers, at - 3)}` : TITLES[kind];
  const item = (id: string) => (
    <Item
      key={id}
      id={id}
      open={!!open[id]}
      stale={isStale(id)}
      onOpenPart={onOpenPart}
      toggle={() => setOpen({ ...open, [id]: !open[id] })}
    >
      {render(id)}
    </Item>
  );

  return (
    <section className={`closer${flowDetailed ? " detailed" : ""}`} id="flow-closer" aria-label="Look closer">
      <div className="c-bar">
        <h2>{whole ? "Every step" : name}</h2>
        <span className="c-switch">Exact maths <Switch label="Open the exact maths in every step" checked={flowDetailed} onChange={setFlowDetailed} /></span>
        <Seg value={whole ? 1 : 0} onChange={(v) => setWhole(v === 1)} options={[{ v: 0, l: "This moment" }, { v: 1, l: `All ${STEPS.length} steps` }]} />
        <button type="button" className="btn" onClick={() => setOpen(allOpen ? {} : { ...open, ...Object.fromEntries(ids.map((id) => [id, true])) })}>{allOpen ? "Close all" : "Open all"}</button>
      </div>
      {whole ? PARTS.map((p, n) => (
        <div key={n} className="c-group" id={`flow-part-${n + 1}`}>
          <header><h3>{p.title}</h3><p>{p.sub}</p></header>
          <div className="c-list">{STEPS.filter((s) => s.part === n).map((s) => item(s.id))}</div>
        </div>
      )) : <div className="c-list">{ids.map(item)}</div>}
    </section>
  );
}

function Item({
  id, open, stale, onOpenPart, toggle, children,
}: {
  id: string; open: boolean; stale: boolean;
  onOpenPart: (id: PartId) => void;
  toggle: () => void; children: React.ReactNode;
}) {
  const j = useJourney();
  const step = stepFor(id, j);
  const partId = partForStep(id);
  const label = partLabel(partId, layerName(j.flow.layers, j.slot));
  const hash = partToHash(partId, j.flow.layers[j.slot + 1]?.layer ?? j.slot, null, null, null, timeOf(j.flow.layers, j.slot));
  return (
    <div className="c-item" data-step-row={id}>
      <h4 className="c-head">
        <button type="button" className="c-row" aria-expanded={open} aria-controls={`flow-body-${id}`} onClick={toggle}>
          <b>{step.title}</b><small className={stale ? "late" : undefined}>{stale ? "Out of date" : step.term}</small>
          <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true"><path d="M14 8v12M8 14h12" /></svg>
          <span>{step.now?.(j) ?? (typeof step.plain === "function" ? step.plain(j) : step.plain)}</span>
        </button>
      </h4>
      <div className="c-row-link">
        <a
          href={hash}
          className="c-part-link"
          data-open-part={partId}
          onClick={(e) => {
            e.preventDefault();
            onOpenPart(partId);
          }}
        >
          Open {label} ›
        </a>
      </div>
      {open && (
        <div className="c-body" id={`flow-body-${id}`}>
          {children}
          {step.quiz && <QuizBox quiz={step.quiz} />}
        </div>
      )}
    </div>
  );
}

/** The open state of the step list, kept while moving along the glass. */
export function useCloser() {
  const [shown, setShown] = useState(false);
  const [whole, setWhole] = useState(false);
  const [open, setOpen] = useState<OpenSteps>({});
  return { shown, setShown, whole, setWhole, open, setOpen };
}
