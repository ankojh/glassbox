import React from "react";
import type { InsideData, Journey, KeyRow } from "../journey/data";
import { cleanWord } from "./partShared";
import { wordPlaces } from "./pictures";

/* The list of attention scores, drawn the same way wherever it is shown. */

/** The strongest look among the tokens this one may read. */
export const topLook = (keys: KeyRow[]): KeyRow | undefined =>
  keys.reduce<KeyRow | undefined>((a, b) => (!a || b.w > a.w ? b : a), undefined);
/** The best score. After an edit it need not be the token with the biggest share. */
export const topScore = (keys: KeyRow[]): KeyRow | undefined =>
  keys.filter((k) => k.allowed).reduce<KeyRow | undefined>((a, b) => (!a || b.score > a.score ? b : a), undefined);

/**
 * Bars for a small tile: the last `max` tokens, and the strongest one always among them.
 * One further back stands first, before the others.
 */
export function tileLooks(keys: KeyRow[], max: number) {
  const best = topLook(keys), last = keys.slice(-max);
  const rows = !best || last.includes(best) ? last : [best, ...keys.slice(1 - max)];
  return { vals: rows.map((k) => k.w), hot: best ? rows.indexOf(best) : -1, best };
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

/** Drawing every row at once is slow in a very long text, so more of them come with each press. */
export const MORE_ROWS = 200;

/** The rows of the score list: the reader's words, or the strongest `limit` of all tokens. The best score is always there. */
export function scoreRows(j: Journey, d: InsideData, limit = 0) {
  const keys = d.query.keys, best = topScore(keys);
  const { rows } = pickRows(keys, limit ? keys.map((k) => k.i) : wordPlaces(j), limit || 10);
  if (best && !rows.includes(best)) { rows.push(best); rows.sort((a, b) => a.i - b.i); }
  return { rows, best, rest: keys.length - rows.length };
}

/** One bar per token, right of zero for a good fit and left of it for a bad one. With `onPick`, each row opens its sum. */
export function ScoreRows({ rows, best, picked, locked, onPick }: { rows: KeyRow[]; best?: KeyRow; picked?: number; locked?: boolean; onPick?: (i: number) => void }) {
  const vals = rows.filter((r) => r.allowed).map((r) => r.score);
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals, 1e-9), span = hi - lo, zero = (-lo / span) * 100;
  return (
    <div className="fa-rows" role="group" aria-label={onPick ? "Every token’s score. Pick one to see its sum." : "Every token’s score"}>
      {rows.map((r) => {
        const cls = `${r === best ? "hot" : ""}${r.allowed ? "" : " off"}`;
        const inner = (
          <>
            <b><RowName k={r} rows={rows} /></b>
            <span className="fa-track">
              {r.allowed && <i style={r.score >= 0 ? { left: `${zero}%`, width: `${(r.score / span) * 100}%` } : { left: `${zero + (r.score / span) * 100}%`, width: `${(-r.score / span) * 100}%` }} />}
            </span>
            <em>{r.allowed ? r.score.toFixed(2) : "blocked"}</em>
          </>
        );
        return onPick
          ? <button key={r.i} type="button" disabled={!r.allowed || locked} aria-pressed={r.i === picked} className={cls} onClick={() => onPick(r.i)}>{inner}</button>
          : <div key={r.i} className={cls}>{inner}</div>;
      })}
    </div>
  );
}
