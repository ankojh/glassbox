import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, staleDetail, decode } from "../../api";
import { fmt } from "../../lib/color";
import { useLab, type TabId } from "../../store";
import { useJourney, type InsideData, type Journey, type KeyRow } from "../journey/data";
import type { Quiz } from "../journey/steps";
import { QuizBox } from "../journey/Tutorials";
import { layerName } from "../layerOrder";
import { percent } from "./moments";
import type { PartId } from "./parts";
import { SeeAlsoSection, ShapesSection, cleanWord, quotedWord, shapesForPart, isBreak } from "./partShared";
import { LitWords, signed, wordPlaces } from "./pictures";
import type { WeightsSummary } from "./weights";

/* Pieces shared by the attention screen and its nine step pages. */

export { LitWords, signed, wordPlaces };

export type AttnPageProps = { onOpen: (id: PartId) => void; weights: WeightsSummary | null };

const WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"];
/** "Nine", or "16" where a word would be harder to read. */
export const numberWord = (n: number) => WORDS[n] ?? String(n);


/** 0, 1, 2, 3 becomes “0 to 3”; anything with gaps is listed one by one. */
export const listHeads = (hs: number[]) =>
  hs.length > 2 && hs.every((h, i) => i === 0 || h === hs[i - 1] + 1) ? `${hs[0]} to ${hs[hs.length - 1]}` : hs.join(", ");

/** A share in a table, short enough for a narrow column. */
/** A whole row added up. The model stores shares coarsely, so a hair off 100% is rounding, not a different total. */
export const shareTotal = (w: number) => Math.abs(w - 1) < 0.002 ? "100%" : `${Number((w * 100).toFixed(2))}%`;
export const shortShare = (w: number) => (w > 0 && w < 0.005 ? "<1%" : w > 1 || w < 0 ? shareTotal(w) : percent(w));

/**
 * One way to write shares so that a worked sum and the share the model really used read the same:
 * one decimal, or whole percents when the model's own rounding shows in the last digit.
 */
export function sameShare(used: number, worked: number) {
  const fine = (w: number) => `${(w * 100).toFixed(1)}%`;
  const text = fine(used) === fine(worked) || shortShare(used) !== shortShare(worked) ? fine : shortShare;
  return { text, sum: text(worked), agree: text(used) === text(worked) };
}

/** The strongest look among the tokens this one may read. */
export const topLook = (keys: KeyRow[]): KeyRow | undefined =>
  keys.reduce<KeyRow | undefined>((a, b) => (!a || b.w > a.w ? b : a), undefined);
/** The best score. After an edit it need not be the token with the biggest share. */
export const topScore = (keys: KeyRow[]): KeyRow | undefined =>
  keys.filter((k) => k.allowed).reduce<KeyRow | undefined>((a, b) => (!a || b.score > a.score ? b : a), undefined);

/** The token that gives more than half of what is taken home, if there is one. A big share of a small value is not much. */
export function mostlyFrom(keys: KeyRow[]): KeyRow | undefined {
  const total = keys.reduce((s, k) => s + k.gives, 0);
  return total > 0 ? keys.find((k) => k.gives > total / 2) : undefined;
}

/** Who is asking, explained once per page: “↵” means nothing to someone who has not met it. */
export function Asker({ j, mid }: { j: Journey; mid?: boolean }) {
  const text = j.last.text;
  return (
    <>
      the last token, {quotedWord(text)}
      {isBreak(text) ? (j.turns && !j.written ? " (a line break that the chat format adds)" : " (a line break)") : j.last.special ? " (a chat marker)" : ""}{mid && ","}
    </>
  );
}

/** The layer opened up, or null while the numbers of another layer are still on the way. */
export function useAttention() {
  const j = useJourney();
  const arch = useLab((s) => s.info?.arch) as Record<string, any> | undefined;
  // After a layer is skipped the old place may no longer exist, so it must not be asked for.
  const d = j.inside && j.inside.slot === j.slot && j.slot < j.nLayers ? j.inside : null;
  const layerNum = d?.layer ?? j.flow.layers[j.slot + 1]?.layer ?? j.slot;
  /** The same with its turn, when this layer runs more than once. */
  const layerTag = layerName(j.flow.layers, j.slot);
  return { j, d, arch, layerNum, layerTag };
}

const detailCache = new WeakMap<object, Map<string, unknown>>();

export function keepDetail(cache: Map<string, unknown>, key: string, data: unknown) {
  cache.set(key, data);
  // Blocks of the attention map are large, so only the latest twelve are kept.
  const blocks = [...cache.keys()].filter((k) => k.startsWith("/attention\0"));
  for (const old of blocks.slice(0, Math.max(0, blocks.length - 12))) cache.delete(old);
}

/** Load something that goes with the text on screen. Never asks while an edit is waiting to be run. */
export function useDetail<T>(path: string, params: Record<string, unknown>, on = true) {
  const j = useJourney();
  const key = JSON.stringify(params);
  const cacheKey = `${path}\0${key}`;
  const cached = detailCache.get(j.flow)?.get(cacheKey) as T | undefined;
  const [got, setGot] = useState<{ key: string; flow: unknown; data: T } | null>(() =>
    cached !== undefined ? { key, flow: j.flow, data: cached } : null,
  );
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!on || j.locked) return;
    const flow = j.flow;
    const hit = detailCache.get(flow)?.get(cacheKey) as T | undefined;
    if (hit !== undefined) {
      setGot({ key, flow, data: hit });
      setError(null);
      return;
    }
    let live = true;
    api.get<T>(path, JSON.parse(key), { version: flow.version })
      .then((data) => {
        let m = detailCache.get(flow);
        if (!m) {
          m = new Map();
          detailCache.set(flow, m);
        }
        keepDetail(m, cacheKey, data);
        if (live) { setGot({ key, flow, data }); setError(null); }
      })
      .catch((e) => live && !staleDetail(e) && setError(String(e.message || e)));
    return () => { live = false; };
  }, [path, key, cacheKey, on, j.locked, j.flow]);
  const data = cached !== undefined
    ? cached
    : got && got.key === key && got.flow === j.flow
      ? got.data
      : null;
  return { data, error };
}

/**
 * Tokens to list for one question: the reader's words, always with the strongest one, in reading order.
 * Long texts keep the strongest `max`; what is left out is counted so the page can say so.
 */
export function pickRows(keys: KeyRow[], words: number[], max: number) {
  const best = topLook(keys);
  const inWords = new Set(words);
  let rows = keys.filter((k) => inWords.has(k.i));
  if (!rows.length) rows = [...keys];
  if (best && !rows.includes(best)) rows = [best, ...rows];
  if (rows.length > max) rows = [...rows].sort((a, b) => b.w - a.w).slice(0, max);
  rows.sort((a, b) => a.i - b.i);
  const shown = new Set(rows.map((k) => k.i));
  const rest = keys.filter((k) => !shown.has(k.i));
  return { rows, rest: rest.length, restW: rest.reduce((s, k) => s + k.w, 0) };
}

/** Token name for a list, with its place when the same token is listed twice. */
export function RowName({ k, rows }: { k: { i: number; text: string }; rows: { text: string }[] }) {
  const twice = rows.filter((r) => r.text === k.text).length > 1;
  return <>{cleanWord(k.text)}{twice && <small className="fa-place"> at {k.i}</small>}</>;
}

/** Layer and head pickers in one line, the same on every attention page. */
export function AttnBar({ head = true, also, children }: { head?: boolean; also?: string; children?: React.ReactNode }) {
  const { j, d, layerTag } = useAttention();
  const why = j.locked ? "Rerun your change first, so these numbers match the rest of the page" : undefined;
  const loudest = d?.heads.reduce((a, b) => ((b.out_norm ?? 0) > (a.out_norm ?? 0) ? b : a), d.heads[0]);
  return (
    <div className="fi-layer-bar fa-bar" role="group" aria-label={also ? `Choose a layer and ${also}` : head ? "Choose a layer and a head" : "Choose a layer"}>
      <button type="button" className="fi-step-btn named" disabled={j.locked || j.slot <= 0} onClick={() => j.setSlot(j.slot - 1)} aria-label={j.slot > 0 ? `Previous layer, layer ${layerName(j.flow.layers, j.slot - 1)}` : "Previous layer"}>‹{j.slot > 0 && ` Layer ${layerName(j.flow.layers, j.slot - 1)}`}</button>
      <div className={`fi-layer-picker-pill${j.locked ? " is-disabled" : ""}`}>
        <span className="fi-layer-picker-face" aria-hidden="true">Layer {layerTag}<span className="fi-caret">▾</span></span>
        <select className="fi-layer-select" aria-label="Layer" value={j.slot} disabled={j.locked} title={why} onChange={(e) => j.setSlot(Number(e.target.value))}>
          {j.flow.layers.slice(1).map((_, i) => <option key={i} value={i}>Layer {layerName(j.flow.layers, i)}</option>)}
        </select>
      </div>
      <button type="button" className="fi-step-btn named" disabled={j.locked || j.slot >= j.nLayers - 1} onClick={() => j.setSlot(j.slot + 1)} aria-label={j.slot < j.nLayers - 1 ? `Next layer, layer ${layerName(j.flow.layers, j.slot + 1)}` : "Next layer"}>{j.slot < j.nLayers - 1 && `Layer ${layerName(j.flow.layers, j.slot + 1)} `}›</button>
      {head && d && (
        <div className={`fi-layer-picker-pill${j.locked ? " is-disabled" : ""}`}>
          <span className="fi-layer-picker-face" aria-hidden="true">Head {j.waiting ? j.head : d.head}<span className="fi-caret">▾</span></span>
          <select className="fi-layer-select" aria-label="Head" data-testid="attn-head" value={j.waiting ? j.head! : d.head} disabled={j.locked} title={why} onChange={(e) => j.setHead(Number(e.target.value))}>
            {d.heads.map((h) => (
              <option key={h.head} value={h.head}>
                Head {h.head}: {percent(h.top.w)} on {quotedWord(h.top.text)}
                {h.out_norm !== null ? `, adds a list of strength ${fmt(h.out_norm, 1)}${h === loudest ? " (the strongest)" : ""}` : ""}
              </option>
            ))}
          </select>
        </div>
      )}
      {children}
    </div>
  );
}

/** One collapsible section. */
export const Sec = ({ t, open, children }: { t: string; open?: boolean; children: React.ReactNode }) => (
  <details open={open}>
    <summary>{t}</summary>
    <div className="fi-sec-body">{children}</div>
  </details>
);

/** The short text under a picture: at most two sentences. */
export const Say = ({ children }: { children: React.ReactNode }) => <p className="fa-say">{children}</p>;

/** Waiting, or what went wrong. */
export function Waiting({ what }: { what: string }) {
  const { j, layerNum } = useAttention();
  return <p className="fa-say" role="status">{j.locked ? `Rerun your change first, then layer ${layerNum} can be shown.` : j.detailError ? `Could not load layer ${layerNum}: ${j.detailError}` : `Loading ${what} for layer ${layerNum}…`}</p>;
}

/** Whether an edit made this head hand on something else than the blend of its shares. */
export const handsOnOther = (d: InsideData) => !d.checks.mix;

/** Say so when an edit means the steps shown here no longer produce what was added, and where that edit acts. */
export function EditedNote({ d }: { d: InsideData }) {
  const at = new Set(d.query.edits.map((e) => e.where)), lines: React.ReactNode[] = [];
  if (at.has("scores")) lines.push(<>Your edit changes head {d.head}’s <strong>scores</strong> before they become shares. The scores shown are the ones from before it, the shares are the ones really used.</>);
  if (at.has("shares")) lines.push(<>Your edit sets head {d.head}’s <strong>shares</strong> directly, so they no longer follow from its scores.</>);
  if (at.has("result")) lines.push(<>Your edit changes head {d.head}’s <strong>result</strong>, the last step. It still scores and looks as shown, but {d.query.used_norm < 1e-6 ? "then hands on nothing" : <>then hands on a list of strength {fmt(d.query.used_norm, 2)}, not {fmt(d.query.mixed_norm, 2)}</>}.</>);
  if (!lines.length && (!d.checks.attention || !d.checks.mix)) lines.push(<>One of your edits changed this head directly, so its shares no longer follow from its scores alone.</>);
  if (d.stream.attn.norm === 0) lines.unshift(<>Attention is switched off in layer {d.layer}. Its heads still look, but nothing they find is added.</>);
  if (!lines.length) return null;
  return <div className="fi-layer-notice" role="status" data-testid="edited-note">{lines.map((l, i) => <p key={i}>{l}</p>)}</div>;
}

/** Sections every step page ends with, in the order of the ground rules. */
export function StepTail({ partId, onOpen, weights, mixup, quiz, change, noShapes }: AttnPageProps & {
  partId: PartId; mixup?: React.ReactNode; quiz?: Quiz; change?: React.ReactNode; noShapes?: boolean;
}) {
  const { j, arch } = useAttention();
  const shapes = shapesForPart(partId, j, arch, weights);
  return (
    <>
      {shapes && !noShapes && <ShapesSection shapes={shapes} />}
      {mixup && <Sec t="Common mix-up">{mixup}</Sec>}
      {quiz && <Sec t="Quick check"><QuizBox quiz={quiz} /></Sec>}
      {change && <Sec t="Change it">{change}</Sec>}
      <SeeAlsoSection partId={partId} onOpen={onOpen} />
    </>
  );
}

/** A button that leads to the place where something can be changed. */
export function ToolLink({ tab, children }: { tab: TabId; children: React.ReactNode }) {
  const setTab = useLab((s) => s.setTab);
  return <button type="button" className="fi-pill-link tool" onClick={() => setTab(tab)}>{children} ›</button>;
}
export const PartLink = ({ to, onOpen, children }: { to: PartId; onOpen: (id: PartId) => void; children: React.ReactNode }) => (
  <button type="button" className="fi-pill-link" onClick={() => onOpen(to)}>{children} ›</button>
);

/** Width of an element, kept up to date. */
export function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [w, setW] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const read = () => setW(Math.floor(el.clientWidth));
    read();
    const ro = new ResizeObserver(read);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

/** Shares of one block of the attention grid, limited to the places asked for. Rows look, columns are looked at. */
export type Square = { places: number[]; cols: number[]; at: (r: number, c: number) => number };
/** Cut the listed places out of a decoded block that begins at `start` and has `size` columns. Columns can be other places than rows. */
export function squareOf(data: ArrayLike<number>, start: number, size: number, places: number[], offset = 0, cols = places, colStart = start): Square {
  return { places, cols, at: (r, c) => data[offset + (places[r] - start) * size + (cols[c] - colStart)] ?? 0 };
}

/** e to the power of a score, readable at any size: 63,430 or 4.1 × 10⁹. */
export function ExpNumber({ score }: { score: number }) {
  const v = Math.exp(score);
  if (v === 0) return <>0</>;
  if (v >= 1e7 || v < 0.01) {
    const p = Math.floor(score / Math.LN10);
    return <>{Math.exp(score - p * Math.LN10).toFixed(1)} × 10<sup>{p}</sup></>;
  }
  return <>{v >= 100 ? Math.round(v).toLocaleString() : v.toFixed(v >= 10 ? 1 : 2)}</>;
}

/** Every head's shares for the last token. */
export function useHeadRows(d: InsideData | null) {
  return useMemo(() => {
    const a = decode(d?.heads_rows);
    return a ? (h: number, i: number) => a.data[h * a.shape[1] + i] ?? 0 : null;
  }, [d]);
}

export type HeadStats = { prev: number; first: number; self: number; repeat: number | null; spread: number };
/** A head only gets a name when it spends at least this much of its attention, on average, on one job. */
export const JOB_SHARE = 0.5;
/** Repeats are rarer, so a head that finds the earlier copy this often already stands out. */
export const REPEAT_SHARE = 0.3;
/** How even a head's attention must be, against the most even it could be, to be called spread out. */
export const SPREAD_SHARE = 0.75;
export type Job = "repeat" | "prev" | "first" | "self" | "spread" | null;
export function headJob(s: HeadStats): Job {
  if (s.repeat !== null && s.repeat >= REPEAT_SHARE) return "repeat";
  const jobs = [["prev", s.prev], ["self", s.self], ["first", s.first]] as const;
  const top = jobs.reduce((a, b) => (b[1] > a[1] ? b : a));
  if (top[1] >= JOB_SHARE) return top[0];
  return s.spread >= SPREAD_SHARE ? "spread" : null;
}
