import React from "react";
import { useJourney, type InsideData, type Journey, type KeyRow } from "../journey/data";
import { isPart, percent, piecesOf } from "./moments";
import type { Slice } from "./out";
import { cleanWord, quotedWord } from "./partShared";

/*
 * Leaf picture components shared by the part pages, the Look closer rows, and the tours.
 * Kept free of imports from journey/steps, journey/Tutorials, and journey/visuals so
 * both glass/ and journey/ can import from here without creating a module cycle.
 */

/** A number with a true minus sign. */
export const signed = (v: number, digits: number) => v.toFixed(digits).replace(/^-/, "−");

/**
 * Decimals for a worked sum. Two are enough for most neurons, but rounding both factors can make the
 * shown sum miss its shown result; then more decimals are written, so a reader who checks it is right.
 */
export function decimalsFor(a: number, b: number, result: number, places = 2): number {
  const want = result.toFixed(places);
  for (let k = places; k < 6; k++) if ((Number(a.toFixed(k)) * Number(b.toFixed(k))).toFixed(places) === want) return k;
  return 6;
}
/** Small results need more decimals to be anything but 0.00. */
export const placesFor = (v: number) => (v !== 0 && Math.abs(v) < 0.1 ? 4 : 2);
export const val = (v: number) => signed(v, placesFor(v)).replace(/^−(0\.0+)$/, "$1");

/** The reader's own words (with the reply so far), as places in the text. All tokens when there is no chat. */
export function wordPlaces(j: Journey) {
  const { pieces } = piecesOf(j.flow, j.turns, false, cleanWord);
  return pieces.map((p) => p.i);
}

const nameOfSlice = (text: string) => (isPart(text) ? "part of a character" : cleanWord(text) || "a space");

/** The sum behind one attention score: dot ÷ √head_dim = score. */
export function WorkedScore({ k, d }: { k: KeyRow; d: InsideData }) {
  const root = Math.sqrt(d.dims.head_dim), extra = d.query.scale * root;
  const rootText = Number.isInteger(root) ? String(root) : root.toFixed(2);
  return (
    <div className="fi-eq" data-testid="score-sum" aria-label={`Worked score for ${cleanWord(k.text)}: ${signed(k.dot, 1)} divided by ${rootText} equals ${signed(k.score, 2)}`}>
      <span>{signed(k.dot, 1)}<small>query · key</small></span>
      <u>÷</u>
      <span>{rootText}<small>√{d.dims.head_dim} numbers</small></span>
      {Math.abs(extra - 1) > 1e-6 && <><u>×</u><span>{Number(extra.toFixed(3))}<small>your scale</small></span></>}
      <span className="fi-eq-res"><u>=</u><span>{signed(k.score, 2)}<small>score for {quotedWord(k.text)}</small></span></span>
    </div>
  );
}

/** Your words, lit by how much each one is looked at. */
export function LitWords({ places, share, asking, onPick, label, blocked }: {
  places: number[];
  share: (i: number) => number;
  asking?: number;
  onPick?: (i: number) => void;
  label: string;
  blocked?: (i: number) => boolean;
}) {
  const j = useJourney();
  const many = places.length > 26;
  return (
    <div className={`fi-words fa-words${many ? " many" : ""}`} role="group" aria-label={label}>
      {places.map((i) => {
        const w = share(i), a = Math.min(1, w * 1.1), off = blocked?.(i);
        const style: React.CSSProperties = {
          color: a > 0.03 || i === asking ? `color-mix(in oklab, var(--fi-ink) ${i === asking ? 100 : Math.round(45 + a * 55)}%, var(--fi-dim))` : "var(--fi-dim)",
          background: a > 0.03 ? `radial-gradient(closest-side, color-mix(in srgb, var(--fi-spark) ${Math.round(a * 85)}%, transparent), transparent)` : undefined,
        };
        const cls = `${i === asking ? "asks" : ""}${off ? " off" : ""}`;
        const word = cleanWord(j.flow.tokens[i].text);
        return onPick
          ? <button key={i} type="button" className={cls} style={style} aria-pressed={i === asking} onClick={() => onPick(i)}>{word}</button>
          : <i key={i} className={cls} style={style} title={`${word}: ${percent(w)}`}>{word}</i>;
      })}
    </div>
  );
}

/** Chances laid along a line, each word as wide as its chance. `from` and `to` cut out a stretch to enlarge. */
export function ChanceLine({ slices, from = 0, to = 1, point, hot, also, tall, label }: {
  slices: Slice[]; from?: number; to?: number;
  /** The random point, 0 to 1. */
  point?: number | null;
  /** Token id drawn in orange, and one more in blue. */
  hot?: number; also?: number;
  tall?: boolean; label: string;
}) {
  const w = to - from;
  let k = 0;
  return (
    <div className={`fo-line${tall ? " tall" : ""}`} role="img" aria-label={label}>
      <div className="fo-bar">
        {slices.filter((s) => s.start < to && s.start + s.p > from).map((s, n) => {
          const a = Math.max(from, s.start), b = Math.min(to, s.start + s.p), share = (b - a) / w;
          const thin = share < 0.012;
          const cls = s.id === undefined ? "rest" : s.id === hot ? "hot" : s.id === also ? "also" : k++ % 2 ? "odd" : "";
          // About one character per 1.6% of the line on a phone; a word that does not fit is named below the line instead.
          const text = s.id === undefined ? "others" : nameOfSlice(s.text), wide = text.length * 3.4 + 5;
          // The word moves aside when the point would run through it.
          const pt = point != null && point >= a && point <= b ? ((point - a) / w) * 100 : null, mid = share * 50;
          const clash = pt !== null && Math.abs(pt - mid) < wide / 2, right = clash && pt! <= mid;
          const free = clash ? (right ? share * 100 - pt! : pt!) : share * 100;
          return (
            <span key={n} className={cls + (thin ? " thin" : "")} style={{ left: `${((a - from) / w) * 100}%`, width: `${share * 100}%` }}>
              {tall && free > wide && <b style={clash ? { position: "absolute", [right ? "left" : "right"]: `${((share * 100 - free / 2) / (share * 100)) * 100}%`, transform: `translateX(${right ? "-50%" : "50%"})` } : undefined}>{text}</b>}
            </span>
          );
        })}
      </div>
      {point != null && point >= from && point <= to && <i className="fo-point" style={{ left: `${((point - from) / w) * 100}%` }} />}
    </div>
  );
}

export type WorkedNeuronInput = {
  n: number;
  gate: number | null;
  opened: number | null;
  up: number | null;
  act: number;
};

/** The sum behind one neuron: 1.22 opens to 0.94, × 2.61 = 2.45. */
export function WorkedNeuronSum({ nr }: { nr: WorkedNeuronInput }) {
  if (nr.gate === null) return null;
  if (nr.up === null || nr.opened === null) {
    return (
      <div className="fi-eq fm-eq" data-testid="neuron-sum" aria-label={`Neuron ${nr.n}: ${signed(nr.gate, 2)} goes in, ${val(nr.act)} comes out`}>
        <span>{signed(nr.gate, 2)}<small>goes in</small></span>
        <span className="fi-eq-res"><u>→</u><span>{val(nr.act)}<small>result of neuron {nr.n}</small></span></span>
      </div>
    );
  }
  const places = placesFor(nr.act), k = decimalsFor(nr.opened, nr.up, nr.act, places);
  return (
    <div className="fi-eq fm-eq" data-testid="neuron-sum" aria-label={`Neuron ${nr.n}: gate ${signed(nr.gate, 2)} opens to ${signed(nr.opened, k)}, times content ${signed(nr.up, k)}, equals ${signed(nr.act, places)}`}>
      <span>{signed(nr.gate, 2)}<small>gate</small></span>
      <u>→</u>
      <span>{signed(nr.opened, k)}<small>opened</small></span>
      <u>×</u>
      <span>{signed(nr.up, k)}<small>content</small></span>
      <span className="fi-eq-res"><u>=</u><span>{signed(nr.act, places)}<small>result</small></span></span>
    </div>
  );
}
