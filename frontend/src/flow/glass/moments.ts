import type { Journey, Turn } from "../journey/data";
import type { FlowData } from "../samplerPreview";

/**
 * A stop's kind: words, numbers, meaning, one per layer, the answer.
 * `k` is a place on that line: 0, 1, 2, then 3 for the first layer, up to `layers + 3` for the answer.
 */
export type Kind = "words" | "numbers" | "meaning" | "layer" | "answer";

export type Piece = {
  /** Place in the whole context. */
  i: number; key: number; id: number; label: string;
  /** Written against the piece before it, with no space. */
  joined: boolean; breakAfter: boolean; startsRow: boolean;
  special: boolean; hidden: boolean; reply: boolean;
};

/** Rare characters are cut into several pieces. One such piece has no letter of its own to show. */
export const PART = "◌";
export const isPart = (text: string) => text === PART || /^[\s·]*\uFFFD+$/.test(text);

/** The most pieces drawn at once when the reader has not asked for the full list. */
export const MAX_PIECES = 120;

/** The first token of what a turn says, after its marker, name and line break. */
export const contentStart = (flow: FlowData, t: Turn) => {
  for (let i = t.from + 1; i <= t.to; i++) if (flow.tokens[i].text.includes("\n")) return i + 1;
  return t.to + 1;
};

/** The pieces shown: the person's last message and the reply so far, or every piece when asked. */
export function piecesOf(flow: FlowData, turns: Turn[] | null, all: boolean, label: (s: string) => string) {
  const last = turns?.[turns.length - 1];
  const user = turns ? [...turns].reverse().find((t) => t.role === "user") : null;
  const wanted: { i: number; reply: boolean }[] = [];
  if (all || !turns || !user) flow.tokens.forEach((_, i) => wanted.push({ i, reply: false }));
  else {
    for (let i = contentStart(flow, user); i <= user.to - (user.closed ? 1 : 0); i++) wanted.push({ i, reply: false });
    if (last && last !== user) for (let i = contentStart(flow, last); i <= last.to; i++) wanted.push({ i, reply: true });
  }
  const cut = Math.max(0, wanted.length - MAX_PIECES);
  const pieces: Piece[] = wanted.slice(cut).map(({ i, reply }, n, arr) => {
    const t = flow.tokens[i];
    const bare = t.text.replace(/^ (?=\S)/, "");
    return {
      i, key: t.uid ?? i, id: t.id, label: isPart(t.text) ? PART : /^[^\s\p{C}](?:.*\S)?$/u.test(bare) ? bare : label(t.text),
      joined: !/^\s/.test(t.text), breakAfter: t.text.includes("\n"),
      startsRow: n > 0 && reply !== arr[n - 1].reply, special: t.special, hidden: t.hidden, reply,
    };
  });
  return { pieces, cut, unseen: flow.tokens.length - wanted.length };
}

/** Attention any one head of a layer gives a token, 0 when the trace has no attention. */
export type Looks = { at: (slot: number, i: number) => number; head: (slot: number, i: number) => number | null };

export const percent = (p: number) =>
  !Number.isFinite(p) ? "–" : p <= 0 ? "0%" : p >= 1 && p <= 1.005 ? "100%" : p > 1.005 ? `${Math.round(p * 100)}%` : p >= 0.995 ? "99%+" : p < 0.005 ? "under 1%" : `${Math.round(p * 100)}%`;

/** Shared chance formatter: whole percent by default, or one digit across a picture comparing small chances. */
export const formatChance = (p: number, digits: 0 | 1 = 0) => {
  if (!Number.isFinite(p)) return "–";
  if (p <= 0) return "0%";
  if (p > 1.005) return `${digits === 1 ? (p * 100).toFixed(1) : Math.round(p * 100)}%`;
  if (p >= 1) return "100%";
  if (digits === 1) return p < 0.0005 ? "under 0.1%" : p >= 0.9995 ? "99.9%+" : `${(p * 100).toFixed(1)}%`;
  return percent(p);
};

export type Answer = {
  text: string; id: number; ends: boolean; favourite: boolean;
  /** The model's own chance, before any settings. Null when the word is too far down the list to be sent. */
  p: number | null;
  /** Bans, boosts or other settings put a different word on top, so it was not chance that beat the favourite. */
  steered: boolean;
} | null;
export function answerOf(j: Journey): Answer {
  const { flow, preview } = j, c = preview.chosen, best = flow.top[0];
  if (!c) return null;
  const n = flow.logits.ids.indexOf(c.id);
  const stop = (flow.stops ?? (flow.end ? [flow.end] : [])).find(e => e.id === c.id);
  const p = flow.top.find((t) => t.id === c.id)?.p ?? stop?.p
    ?? (n >= 0 && best ? best.p * Math.exp(flow.logits.values[n] - best.logit) : null);
  const favourite = c.id === best?.id;
  return {
    text: c.text, id: c.id, p, ends: !!stop && !j.ignoreEnd, favourite,
    steered: !favourite && (preview.greedy || (preview.rows.length > 0 && preview.rows[0].id !== best?.id)),
  };
}

/** Default layer slot for a fresh visit with no layer in the URL or picked yet: just before the middle (13 of 30). */
export function defaultLayerSlot(nLayers: number): number {
  if (nLayers <= 1) return 0;
  return Math.max(0, Math.min(nLayers - 1, Math.round((nLayers - 1) * 0.45)));
}
