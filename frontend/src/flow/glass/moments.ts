import type { Journey, Turn } from "../journey/data";
import type { FlowData } from "../samplerPreview";

/**
 * The glass view is one line of moments: words, numbers, meaning, one per layer, the answer.
 * `k` is a place on that line: 0, 1, 2, then 3 for the first layer, up to `layers + 3` for the answer.
 */
export type Kind = "words" | "numbers" | "meaning" | "layer" | "answer";
export const endOf = (layers: number) => layers + 3;
export const kindOf = (k: number, layers: number): Kind =>
  k <= 0 ? "words" : k === 1 ? "numbers" : k === 2 ? "meaning" : k >= endOf(layers) ? "answer" : "layer";

/** Every step of the full explanation belongs to exactly one moment, so none is out of reach. */
export const STEPS_AT: Record<Kind, string[]> = {
  words: ["text", "wrap", "openturn", "split"],
  numbers: ["ids"],
  meaning: ["lookup", "neighbours", "stream"],
  layer: ["map", "norm", "qkv", "position", "scores", "shares", "blend", "heads", "addattn", "mlp", "neurons", "addmlp", "repeat", "confidence"],
  answer: ["match", "probs", "filter", "dice", "append", "memory", "loop"],
};
export function momentForStep(id: string, at: number, layers: number): number {
  const kind = (Object.keys(STEPS_AT) as Kind[]).find((k) => STEPS_AT[k].includes(id)) ?? "words";
  if (kind === kindOf(at, layers)) return at;
  return { words: 0, numbers: 1, meaning: 2, layer: 3, answer: endOf(layers) }[kind];
}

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

/** The most pieces drawn on the glass at once. The full list is always in "Cut into pieces". */
export const MAX_PIECES = 120;

/** The first token of what a turn says, after its marker, name and line break. */
export const contentStart = (flow: FlowData, t: Turn) => {
  for (let i = t.from + 1; i <= t.to; i++) if (flow.tokens[i].text.includes("\n")) return i + 1;
  return t.to + 1;
};

/** What goes on the glass: the person's last message and the reply so far, or every piece when asked. */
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

/** What one layer looks at hardest: the winner among the words on the glass, and the one that beats it from outside, if any. */
export function strongestLook(slot: number, total: number, pieces: Piece[], looks: Looks) {
  const best = (is: number[]) => is.reduce((a, b) => (looks.at(slot, b) > looks.at(slot, a) ? b : a), is[0]);
  const shown = pieces.length ? best(pieces.map((p) => p.i)) : -1, all = total ? best(Array.from({ length: total }, (_, i) => i)) : -1;
  const look = (i: number) => ({ i, w: looks.at(slot, i), head: looks.head(slot, i) });
  return { shown: look(shown), beyond: all >= 0 && looks.at(slot, all) > looks.at(slot, shown) ? look(all) : null };
}
/** What a piece that is not on the glass is, in a few words. */
export function hiddenAs(flow: FlowData, turns: Turn[] | null, i: number): string {
  if (flow.tokens[i].special) return "a hidden chat marker";
  const t = turns?.find((x) => i >= x.from && i <= x.to);
  return turns && (!t || i < contentStart(flow, t)) ? "a hidden token of the chat markers" : "a hidden token from earlier in the chat";
}

/** Where "Next" stops inside the layers: the layers that look hardest, each at a different piece. */
export function notableLayers(layers: number, pieces: Piece[], looks: Looks): number[] {
  const best = Array.from({ length: layers }, (_, slot) => {
    const p = pieces.reduce((a, b) => (looks.at(slot, b.i) > looks.at(slot, a.i) ? b : a), pieces[0]);
    return { slot, i: p?.i ?? -1, w: p ? looks.at(slot, p.i) : 0 };
  }).sort((a, b) => b.w - a.w);
  const out: typeof best = [];
  for (const b of best) if (b.w >= 0.3 && out.length < 4 && !out.some((o) => o.i === b.i)) out.push(b);
  if (out.length < 2) {
    for (const f of [0, 0.5, 1]) {
      const slot = Math.round((layers - 1) * f);
      if (!out.some((o) => o.slot === slot)) out.push(best.find((b) => b.slot === slot)!);
    }
  }
  return out.map((o) => o.slot).sort((a, b) => a - b);
}

export const percent = (p: number) =>
  p >= 0.995 ? "99%+" : p > 0 && p < 0.005 ? "under 1%" : `${Math.round(p * 100)}%`;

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
