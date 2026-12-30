import { create } from "zustand";
import { pct } from "../lib/color";

type Guess = { id: number; text: string; p: number };
/** The guess for the next token, and what became of it when one token was hidden. A null chance: no longer a number. */
export type Without = {
  n_tokens: number; first: number; last: number;
  /** Tokens of a long text that were not tried. */
  skipped: number;
  guess: Guess | null;
  rows: { i: number; text: string; p: number | null; guess: Guess | null; chances: { id: number; text: string; before: number; now: number }[] }[];
};
export type WithoutRow = Without["rows"][number];

/** Share of the guess's chance that went away with the token: 1 is all of it, and below 0 the chance rose. */
export const fall = (d: Without, r: WithoutRow): number => (d.guess && r.p !== null && d.guess.p > 0 ? (d.guess.p - r.p) / d.guess.p : 0);

/** The token whose absence lowered the chance of the guess most. */
export const mattered = (d: Without | null): WithoutRow | null =>
  d?.rows.reduce<WithoutRow | null>((best, r) => (r.p !== null && (best === null || r.p < best.p!) ? r : best), null) ?? null;

/** A twentieth of the chance: less than this is not worth calling a cause. */
export const HARDLY = 0.05;

/** What the picture says about one token, in one sentence. `name` puts a token in words. */
export function said(d: Without, r: WithoutRow, name: (t: string) => string = (t) => `“${t.trim() || t}”`): string {
  if (!d.guess || r.p === null) return `Without ${name(r.text)} the model gives no chances.`;
  const f = fall(d, r), was = pct(d.guess.p), now = pct(r.p);
  if (Math.abs(f) < HARDLY) return `Without ${name(r.text)} the chance of ${name(d.guess.text)} hardly changes: ${was} before, ${now} now.`;
  return `Without ${name(r.text)} the chance of ${name(d.guess.text)} ${f > 0 ? "falls" : "rises"} from ${was} to ${now}.`;
}

/** The token the reader has hidden, by its lasting id, so it is still hidden after a look at another page. */
export const useHidden = create<{ uid: number | null }>(() => ({ uid: null }));
