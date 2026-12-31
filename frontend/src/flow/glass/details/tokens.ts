import type { Turn } from "../../journey/data";
import type { FlowData } from "../../samplerPreview";
import { visible } from "../../journey/parts";
import { contentStart, isPart } from "../moments";
import { originsOf } from "../way";

/** A token's name in prose, readable even for markers, spaces, line breaks and parts of characters. */
export function readableToken(text: string): string {
  if (isPart(text)) return "part of a character";
  if (/^ +$/.test(text)) return text.length === 1 ? "a space" : `${text.length} spaces`;
  if (/^[ \t]*(?:(?:\r\n|\r|\n)[ \t]*)+$/.test(text)) {
    const n = (text.match(/\r\n|\r|\n/g) ?? []).length;
    return n === 1 ? "a line break" : `${n} line breaks`;
  }
  if (/^\s+$/.test(text)) return "whitespace";
  if (/^<\|.*\|>$/.test(text)) return `marker ${text}`;
  return `“${visible(text)}”`;
}

/** Token names for one list; when two still read the same, add each token's number so they can be told apart. */
export function tokenNames(items: { text: string; id?: number | null }[]): string[] {
  const names = items.map((x) => readableToken(x.text));
  const counts = new Map<string, number>();
  for (const name of names) counts.set(name, (counts.get(name) ?? 0) + 1);
  return names.map((name, i) => {
    const id = items[i].id;
    return (counts.get(name) ?? 0) > 1 && typeof id === "number" && Number.isFinite(id)
      ? `${name} · ${id.toLocaleString()}`
      : name;
  });
}

/** The four places a token in the text can come from. */
export type TokenKind = "you" | "reply" | "markers" | "earlier";

export const TOKEN_KINDS: TokenKind[] = ["you", "reply", "markers", "earlier"];

export const TOKEN_KIND_LABEL: Record<TokenKind, string> = {
  you: "Your words",
  reply: "Reply",
  markers: "Markers",
  earlier: "Earlier messages",
};

/** At most this many chips or rows show at first; a button brings the rest. */
export const FIRST_ROWS = 120;

const inTurn = (flow: FlowData, turn: Turn, i: number) => i >= contentStart(flow, turn) && i <= turn.to - (turn.closed ? 1 : 0);

/** One kind for every token the model receives, in the same order as `flow.tokens`. */
export function tokenKinds(flow: FlowData, turns: Turn[] | null): TokenKind[] {
  const origins = originsOf(flow, turns);
  if (!turns) return origins.map((o) => (o === "frame" ? "markers" : "you"));
  let lastUser = -1, reply = -1;
  for (let i = turns.length - 1; i >= 0; i--) {
    if (turns[i].role === "user") { lastUser = i; break; }
  }
  for (let i = turns.length - 1; i > lastUser; i--) {
    if (turns[i].role === "assistant") { reply = i; break; }
  }
  return origins.map((o, i) => {
    if (o === "frame") return "markers";
    if (o === "system" || o === "text") return o === "text" ? "you" : "earlier";
    if (o === "you") return lastUser >= 0 && inTurn(flow, turns[lastUser], i) ? "you" : "earlier";
    return reply >= 0 && inTurn(flow, turns[reply], i) ? "reply" : "earlier";
  });
}

export function splitCounts(kinds: TokenKind[]): Record<TokenKind, number> {
  const n: Record<TokenKind, number> = { you: 0, reply: 0, markers: 0, earlier: 0 };
  for (const k of kinds) n[k]++;
  return n;
}

/** Split rows into columns filled from top to bottom. */
export function columnGroups<T>(items: T[], columns: number): T[][] {
  const count = Math.min(Math.max(1, Math.floor(columns)), Math.max(1, items.length));
  const per = Math.ceil(items.length / count);
  return Array.from({ length: count }, (_, i) => items.slice(i * per, (i + 1) * per)).filter((c) => c.length);
}
