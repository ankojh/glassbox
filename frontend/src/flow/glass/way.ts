import type { FlowData } from "../samplerPreview";
import type { MergeStep, Turn } from "../journey/data";
import { contentStart } from "./moments";

/* What the pages from text to embedding work out from the tokens on screen. No drawing here. */

type Piece = { text: string; piece?: string };

/** Byte-level tokenizers write every byte as one printable character. This is that table, backwards. */
const BYTE_OF: Map<string, number> = (() => {
  const keep = (b: number) => (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
  const m = new Map<string, number>();
  let n = 0;
  for (let b = 0; b < 256; b++) m.set(String.fromCodePoint(keep(b) ? b : 256 + n++), b);
  return m;
})();

/** The bytes of a piece, or null when it is not written byte by byte (a chat marker, another kind of tokenizer). */
export function bytesOfPiece(piece: string): number[] | null {
  const out: number[] = [];
  for (const c of piece) {
    const b = BYTE_OF.get(c);
    if (b === undefined) return null;
    out.push(b);
  }
  return out;
}
/** The bytes of a token. Its text is not enough when it is only part of a character. */
export const bytesOf = (t: Piece): number[] => (t.piece !== undefined && bytesOfPiece(t.piece)) || [...new TextEncoder().encode(t.text)];

/** Tokens put together again, with characters that were cut into several tokens made whole. */
export const joined = (tokens: Piece[]) => new TextDecoder("utf-8", { ignoreBOM: true }).decode(new Uint8Array(tokens.flatMap(bytesOf)));

/** The text of some bytes, or null when they are not whole characters. */
export function wholeText(bytes: number[]): string | null {
  try {
    return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(new Uint8Array(bytes));
  } catch {
    return null;
  }
}

/** Where a token comes from. `frame` is everything the chat template adds: markers, names, line breaks. */
export type Origin = "you" | "system" | "model" | "frame" | "text";
export function originsOf(flow: FlowData, turns: Turn[] | null): Origin[] {
  if (!turns) return flow.tokens.map((t) => (t.special ? "frame" : "text"));
  const out: Origin[] = flow.tokens.map(() => "frame");
  for (const t of turns) {
    const who: Origin = t.role === "system" ? "system" : t.role === "assistant" ? "model" : "you";
    for (let i = contentStart(flow, t); i <= t.to - (t.closed ? 1 : 0); i++) out[i] = who;
  }
  return out;
}

/** How many tokens each origin gave. */
export function tally(origins: Origin[]): Record<Origin, number> {
  const n = { you: 0, system: 0, model: 0, frame: 0, text: 0 };
  for (const o of origins) n[o]++;
  return n;
}

/** Neighbouring tokens of the same origin, put together. */
export function stretches(flow: FlowData, origins: Origin[]) {
  const out: { origin: Origin; from: number; to: number; text: string }[] = [];
  origins.forEach((origin, i) => {
    const last = out[out.length - 1];
    if (last && last.origin === origin) last.to = i;
    else out.push({ origin, from: i, to: i, text: "" });
  });
  for (const s of out) s.text = joined(flow.tokens.slice(s.from, s.to + 1));
  return out;
}

/** Scripts written without spaces: there, every character can be picked on its own. */
const CLOSE = "\\p{Script=Han}\\p{Script=Hiragana}\\p{Script=Katakana}\\p{Script=Thai}";
/** White space; one character of such a script; a word with its marks and apostrophes; or a run of signs. */
const WORD = new RegExp(`\\s+|[${CLOSE}]\\p{M}*|(?:(?![${CLOSE}])[\\p{L}\\p{N}][\\p{M}\u200c\u200d]*(?:['’](?=\\p{L}))?)+|[^\\s\\p{L}\\p{N}]+`, "gu");
export type Word = { text: string; from: number; to: number; pick: number | null };
/** The words of a stretch of tokens, each with the tokens it became. White space stays, with nothing to pick. */
export function wordsOf(tokens: Piece[], from: number, to: number): Word[] {
  const part = tokens.slice(from, to + 1);
  // Where each token starts in the joined text, counted in the same units a string uses.
  const starts: number[] = [];
  let at = 0;
  for (const t of part) {
    starts.push(at);
    for (const b of bytesOf(t)) if ((b & 0xc0) !== 0x80) at += b >= 0xf0 ? 2 : 1;
  }
  const out: Word[] = [];
  let k = 0;
  for (const m of joined(part).matchAll(WORD)) {
    const a = m.index, b = a + m[0].length;
    // A token that only finishes the character before also "starts" here, so the last one that fits is the right one.
    while (k + 1 < part.length && starts[k + 1] <= a) k++;
    const first = k;
    let last = k;
    while (last + 1 < part.length && starts[last + 1] < b) last++;
    // Those finishing tokens belong to the character they finish.
    while (last + 1 < part.length && starts[last + 1] === b && (bytesOf(part[last + 1])[0] & 0xc0) === 0x80) last++;
    if (/^\s+$/.test(m[0])) { out.push({ text: m[0], from: from + first, to: from + last, pick: null }); continue; }
    let pick = first;
    for (let i = first; i <= last; i++) if (/[\p{L}\p{N}]/u.test(part[i].text)) { pick = i; break; }
    out.push({ text: m[0], from: from + first, to: from + last, pick: from + pick });
  }
  return out;
}

/** At most `n` neighbouring entries of a list, with entry `at` among them. A window that already holds it stays where it is. */
export function windowAround(length: number, at: number, n: number, before = 0): [number, number] {
  if (length <= n) return [0, length];
  let start = Math.max(0, Math.min(before, length - n));
  if (at < start || at >= start + n) start = Math.max(0, Math.min(length - n, at - Math.floor(n / 2)));
  return [start, start + n];
}

/** Tokens that occur more than once, most ordinary first: words, then punctuation, then markers and white space. */
export function repeats(tokens: { id: number; text: string; special: boolean }[]) {
  const at = new Map<number, number[]>();
  tokens.forEach((t, i) => at.set(t.id, [...(at.get(t.id) ?? []), i]));
  const kind = (t: { text: string; special: boolean }) => (t.special || !t.text.trim() ? 2 : /[\p{L}\p{N}]/u.test(t.text) ? 0 : 1);
  return [...at.values()].filter((p) => p.length > 1)
    .map((places) => ({ id: tokens[places[0]].id, text: tokens[places[0]].text, special: tokens[places[0]].special, places }))
    .sort((a, b) => kind(a) - kind(b) || b.places.length - a.places.length);
}

/** The same word as it may turn up elsewhere: with a capital or without, after a space or not. Empty for text without letters. */
export function formsOf(text: string): string[] {
  const bare = text.trim();
  if (!/^\p{L}{2,}$/u.test(bare)) return [];
  const low = bare.toLowerCase(), cap = low.charAt(0).toUpperCase() + low.slice(1);
  return [...new Set([` ${bare}`, bare, ` ${low}`, low, ` ${cap}`, cap])];
}

/** Which part of a step was just made. The same pair can be joined in several places at once. */
export const madeIn = (s: MergeStep) => (s.merged ? s.merged[0] + s.merged[1] : null);

/** Start and end of a text too long to show, cut between words where there are any. */
export function shorten(text: string, head = 150, tail = 90): [string, string] {
  const lone = /^[\uDC00-\uDFFF]|[\uD800-\uDBFF]$/g;
  const a = text.slice(0, head), b = tail > 0 ? text.slice(-tail) : "";
  const stop = a.search(/\s\S*$/), start = b.search(/\s\S/);
  return [(stop > head / 2 ? a.slice(0, stop) : a).replace(lone, ""), (start >= 0 && start < tail / 2 ? b.slice(start + 1) : b).replace(lone, "")];
}

/** A few characters outside plain English, at most two of a script so that one script does not fill the list. */
export function rareChars(text: string, most = 6): string[] {
  const seen = new Map<string, number>();
  return [...new Set([...text])].filter((c) => {
    if (!/[^\x00-\x7f]/.test(c) || !/[\p{L}\p{S}]/u.test(c)) return false;
    const kind = /\p{Script=Han}/u.test(c) ? "han" : /\p{S}/u.test(c) ? "sign" : String(c.codePointAt(0)! >> 7);
    const n = seen.get(kind) ?? 0;
    seen.set(kind, n + 1);
    return n < 2;
  }).slice(0, most);
}
