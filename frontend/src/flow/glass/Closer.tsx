import React, { useState } from "react";
import { Seg, Switch } from "../../components/ui";
import { useLab } from "../../store";
import { Journey, useJourney } from "../journey/data";
import { visible } from "../journey/parts";
import { PARTS, STEPS, stepById } from "../journey/steps";
import { QuizBox } from "../journey/Tutorials";
import { decode } from "../../api";
import { Kind, STEPS_AT, answerOf, isPart, kindOf, percent, piecesOf } from "./moments";

const q = (text: string) => (isPart(text) ? "part of a character" : `“${visible(text.replace(/^ (?=\S)/, ""))}”`);

/** Three plain numbers for the moment on the glass. */
function factsOf(j: Journey, k: number): [string, string][] {
  const { pieces, unseen } = piecesOf(j.flow, j.turns, false, visible);
  const total = j.flow.tokens.length, last = [...pieces].reverse().find((p) => /\p{L}{2,}/u.test(p.label)) ?? pieces[pieces.length - 1];
  switch (kindOf(k, j.nLayers)) {
    case "words": return [
      [String(total), `${total === 1 ? "piece goes" : "pieces go"} into the model altogether.`],
      [String(unseen), unseen ? "of them are hidden from the glass. They mark who is speaking, and carry any earlier messages." : "are hidden. The model sees exactly what is on the glass."],
      [String(j.written), j.written ? "of them were written by the model itself." : "were written by the model so far."],
    ];
    case "numbers": return [
      [j.vocab.toLocaleString(), "pieces are in the model’s dictionary. Each has its own number."],
      [last ? last.id.toLocaleString() : "–", last ? `is the number for ${q(last.label)}. It is the same in every text.` : "No piece to show."],
      [String(j.flow.pos), "is the place of the last piece. Counting starts at 0."],
    ];
    case "meaning": return [
      [j.dim.toLocaleString(), "numbers describe each piece."],
      ["48", `bars are drawn for each one on the glass. Every bar averages about ${Math.round(j.dim / 48)} of those numbers.`],
      [String(j.nLayers), `${j.nLayers === 1 ? "layer" : "layers"} will now adjust these patterns, one after another.`],
    ];
    case "layer": {
      const slot = k - 3, layer = j.flow.layers[slot + 1], looks = j.flow.looks, w = decode(looks?.w)?.data;
      const best = w ? pieces.reduce((a, b) => (w[slot * total + b.i] > w[slot * total + a.i] ? b : a), pieces[0]) : null;
      const busy = looks?.busy[slot], next = layer.top.slice(1);
      return [
        best && w ? [percent(w[slot * total + best.i]), `of head ${looks!.head[slot][best.i]}’s attention goes to ${q(best.label)}. No other of the ${looks!.heads} heads here looks harder at a word on the glass.`] : ["–", "There is no attention data for this layer."],
        busy != null && looks?.width ? [busy.toLocaleString(), `of its ${looks.width.toLocaleString()} neurons clearly respond.`] : ["–", "There is no neuron data for this layer."],
        [percent(layer.guess.p), `sure the next piece is ${q(layer.guess.text)}, if it had to stop here.${next.length ? ` Next in line: ${next.map((t) => q(t.text)).join(", then ")}.` : ""}`],
      ];
    }
    default: {
      const a = answerOf(j);
      return [
        a ? [a.p === null ? "Rare" : percent(a.p), a.p === null
          ? `is all that can be said for ${q(a.text)}. It is not among the model’s ${j.flow.logits.ids.length} likeliest words.`
          : `is the chance the model gave ${q(a.text)}${a.favourite ? ", its favourite" : a.steered ? ", before your settings" : ""}.`] : ["–", "No word is left to pick."],
        [j.preview.alive.toLocaleString(), `${j.preview.alive === 1 ? "word is" : "words are"} left in the draw after your settings.`],
        j.flow.end ? [percent(j.flow.end.p), "is the chance that it stops here."] : ["–", "This model has no end marker."],
      ];
    }
  }
}

const TITLES: Record<Kind, string> = { words: "Words, in detail", numbers: "Numbers, in detail", meaning: "Meaning, in detail", layer: "", answer: "The answer, in detail" };

export type OpenSteps = Record<string, boolean>;
export function Closer({ at, open, setOpen, whole, setWhole, render, isStale }: {
  at: number;
  open: OpenSteps; setOpen: (o: OpenSteps) => void;
  /** Every step on one page, instead of only those for this moment. */
  whole: boolean; setWhole: (v: boolean) => void;
  render: (id: string) => React.ReactNode;
  isStale: (id: string) => boolean;
}) {
  const j = useJourney();
  const { flowDetailed, setFlowDetailed } = useLab();
  const kind = kindOf(at, j.nLayers);
  const ids = whole ? STEPS.map((s) => s.id) : STEPS_AT[kind];
  const allOpen = ids.every((id) => open[id]);
  const name = kind === "layer" ? `Inside layer ${j.flow.layers[at - 2]?.layer ?? at - 3}` : TITLES[kind];
  const item = (id: string) => <Item key={id} id={id} open={!!open[id]} stale={isStale(id)} toggle={() => setOpen({ ...open, [id]: !open[id] })}>{render(id)}</Item>;

  return (
    <section className={`closer${flowDetailed ? " detailed" : ""}`} id="flow-closer" aria-label="Look closer">
      {!whole && <div className="c-facts">{factsOf(j, at).map(([n, t], i) => <div key={i}><strong>{n}</strong><p>{t}</p></div>)}</div>}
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

function Item({ id, open, stale, toggle, children }: { id: string; open: boolean; stale: boolean; toggle: () => void; children: React.ReactNode }) {
  const j = useJourney();
  const step = stepById[id];
  return (
    <div className="c-item" data-step-row={id}>
      <h4>
        <button type="button" className="c-row" aria-expanded={open} aria-controls={`flow-body-${id}`} onClick={toggle}>
          <b>{step.title}</b><small className={stale ? "late" : undefined}>{stale ? "Out of date" : step.term}</small>
          <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true"><path d="M14 8v12M8 14h12" /></svg>
          <span>{step.now?.(j) ?? (typeof step.plain === "function" ? step.plain(j) : step.plain)}</span>
        </button>
      </h4>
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
