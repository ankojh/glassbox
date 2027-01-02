import type { FlowData } from "../samplerPreview";
import type { Looks, Piece } from "../glass/moments";
import type { PartId } from "../glass/parts";

/* The step-by-step path: its chapters, the order of its steps, and which layer it opens. No drawing here. */

export const CHAPTERS = [
  { id: "job", name: "The job" },
  { id: "numbers", name: "Text to numbers" },
  { id: "problem", name: "The problem" },
  { id: "look", name: "Look back" },
  { id: "think", name: "Think" },
  { id: "layers", name: "Every layer" },
  { id: "choose", name: "Choose a token" },
  { id: "again", name: "Go round" },
] as const;
export type ChapterId = (typeof CHAPTERS)[number]["id"];

/** What the loaded model and the text have, as far as it decides which steps exist. */
export type Has = {
  chat: boolean; several: boolean; rope: boolean; learnedPlaces: boolean; norm: boolean; causal: boolean;
  /** The MLP is one bank of neurons that can be drawn. */
  neurons: boolean; attention: boolean; below: boolean; heads: boolean;
  /** True when the tokenizer has no BPE merge rules and reads single bytes directly. */
  byteOnly?: boolean;
};
type StepPlan = { id: string; ch: ChapterId; part: PartId | null; quiz?: string; when?: (h: Has) => boolean };

/** In the order the model works. Each chapter supplies the words and pictures. */
export const STEPS = [
  { id: "job", ch: "job", part: "transformer" },

  { id: "speakers", ch: "numbers", part: "template", quiz: "openturn", when: (h) => h.chat },
  { id: "pieces", ch: "numbers", part: "tokenizer", quiz: "split" },
  { id: "ids", ch: "numbers", part: "ids" },
  { id: "only-a-place", ch: "numbers", part: "ids" },
  { id: "row", ch: "numbers", part: "embedding" },
  { id: "space", ch: "numbers", part: "embedding", quiz: "neighbours" },
  { id: "places", ch: "numbers", part: "embedding", when: (h) => h.learnedPlaces },
  { id: "notes", ch: "numbers", part: "stream" },

  { id: "alone", ch: "problem", part: "stream" },
  { id: "needed", ch: "problem", part: "attention", when: (h) => h.several },
  { id: "plan", ch: "problem", part: "layer", quiz: "map" },
  { id: "up-to-here", ch: "problem", part: "layers", when: (h) => h.attention },

  { id: "level", ch: "look", part: "norm1", when: (h) => h.norm },
  { id: "equal", ch: "look", part: "attention", when: (h) => h.several },
  { id: "alike", ch: "look", part: "attention", when: (h) => h.several },
  { id: "query", ch: "look", part: "qkv" },
  { id: "key", ch: "look", part: "qkv" },
  { id: "value", ch: "look", part: "qkv", quiz: "qkv" },
  { id: "tables", ch: "look", part: "qkv" },
  { id: "position", ch: "look", part: "position", quiz: "position", when: (h) => h.rope },
  { id: "score", ch: "look", part: "scores" },
  { id: "reach", ch: "look", part: "scores", when: (h) => h.several },
  { id: "scores", ch: "look", part: "scores" },
  { id: "mask", ch: "look", part: "mask", quiz: "scores", when: (h) => h.causal },
  { id: "shares", ch: "look", part: "softmax", quiz: "shares" },
  { id: "take", ch: "look", part: "sum", quiz: "blend" },
  { id: "heads", ch: "look", part: "heads", quiz: "heads", when: (h) => h.heads },
  { id: "join", ch: "look", part: "output" },
  { id: "add", ch: "look", part: "add1", quiz: "addattn" },

  { id: "think", ch: "think", part: "mlp", quiz: "mlp" },
  { id: "widen", ch: "think", part: "widen", when: (h) => h.neurons },
  { id: "bend", ch: "think", part: "gate", when: (h) => h.neurons },
  { id: "answers", ch: "think", part: "neurons", quiz: "neurons", when: (h) => h.neurons },
  { id: "fold", ch: "think", part: "narrow", quiz: "addmlp" },

  { id: "every-layer", ch: "layers", part: "layers", quiz: "confidence", when: (h) => h.attention },

  { id: "one-list", ch: "choose", part: "finalnorm" },
  { id: "compare", ch: "choose", part: "unembedding", quiz: "match" },
  { id: "chances", ch: "choose", part: "probabilities" },
  { id: "settings", ch: "choose", part: "sampling", quiz: "filter" },
  { id: "draw", ch: "choose", part: "draw", quiz: "dice" },

  { id: "append", ch: "again", part: "next" },
  { id: "memory", ch: "again", part: "cache", quiz: "memory" },
  { id: "stop", ch: "again", part: "stopping" },
  { id: "recap", ch: "again", part: null },
] as const satisfies readonly StepPlan[];
export type StepId = (typeof STEPS)[number]["id"];
export type WalkStep = StepPlan & { id: StepId };

export const stepsFor = (h: Has): WalkStep[] => (STEPS as readonly WalkStep[]).filter((s) =>
  (h.attention || !["problem", "look", "think", "layers"].includes(s.ch)) && (!s.when || s.when(h))
);
export const isStepId = (x: string): x is StepId => STEPS.some((s) => s.id === x);

const LEGACY_STEPS: Record<string, StepId> = {
  "why-more": "every-layer",
  "the-rest": "every-layer",
  "whole-way": "every-layer",
};
/** The new step for an old address. */
export const stepIdFor = (x: string): StepId | null => (isStepId(x) ? x : LEGACY_STEPS[x] ?? null);

/**
 * The step to show for an id. A step this model or text does not have gives way to the next one that exists,
 * so a link or a remembered place never leads nowhere.
 */
export function placeIn(steps: WalkStep[], id: StepId | string): number {
  const want = (stepIdFor(id) ?? id) as StepId;
  const own = steps.findIndex((s) => s.id === want);
  if (own >= 0) return own;
  const at = STEPS.findIndex((s) => s.id === want);
  const after = at >= 0 ? STEPS.slice(at) : [];
  const near = after.map((s) => steps.findIndex((x) => x.id === s.id)).find((n) => n >= 0);
  return near ?? Math.max(0, steps.length - 1);
}

// ---------------------------------------------------------------- how far along
/** The chapters this model has, numbered without gaps, each with its own steps. */
export const chaptersOf = (steps: WalkStep[]) =>
  CHAPTERS.map((c) => ({ ...c, steps: steps.filter((s) => s.ch === c.id) })).filter((c) => c.steps.length).map((c, i) => ({ ...c, n: i + 1 }));

/** Where a step stands in the whole walk, and in its chapter. Both count only the steps this model has. */
export function progressOf(steps: WalkStep[], step: WalkStep): string {
  const chapters = chaptersOf(steps), ch = chapters.find((c) => c.id === step.ch)!;
  const part = ch.steps.length > 1 ? ` (${ch.steps.indexOf(step) + 1} of ${ch.steps.length})` : "";
  return `Step ${steps.indexOf(step) + 1} of ${steps.length} · Chapter ${ch.n} of ${chapters.length}: ${ch.name}${part}`;
}

const BOOKMARK = "glassbox.flow.step";
/** The step the reader was last on, or null when they have not started. */
export function savedStep(): StepId | null {
  try {
    const id = localStorage.getItem(BOOKMARK);
    return id ? stepIdFor(id) : null;
  } catch { return null; }
}
export function saveStep(id: StepId) {
  try { localStorage.setItem(BOOKMARK, id); } catch { /* The address still works. */ }
}

// ---------------------------------------------------------------- addresses
export const WALK_HASH = "#flow/walk";
export const walkHash = (id: StepId) => `${WALK_HASH}/${id}`;
const clean = (raw: string) => raw.replace(/^#/, "").split("?")[0].replace(/\/+$/, "").toLowerCase();
/** Which step address means, and the step if it names one. Null when it is a part page or another address. */
export type StartTarget = { view: "walk"; step: StepId | null } | { view: "short"; stop: ShortStopId | null };
export function startFromHash(raw: string): StartTarget | null {
  const h = clean(raw);
  if (h === "flow/glass") return { view: "walk", step: "every-layer" };
  if (h === "" || h === "flow") return { view: "walk", step: null };
  if (h === "flow/walk") return { view: "walk", step: null };
  if (h === "flow/short") return { view: "short", stop: null };
  const s = /^flow\/short\/([a-z-]+)$/.exec(h);
  if (s) return { view: "short", stop: isShortStopId(s[1]) ? s[1] : null };
  const m = /^flow\/walk\/([a-z-]+)$/.exec(h);
  return m ? { view: "walk", step: stepIdFor(m[1]) } : null;
}

// ---------------------------------------------------------------- short walk (12 stops)
export const SHORT_STOPS = [
  { id: "job", pose: 0, telling: "job", steps: ["job"] },
  { id: "tokens", pose: 1, telling: "pieces", steps: ["speakers", "pieces"] },
  { id: "numbers", pose: 2, telling: "row", steps: ["ids", "only-a-place", "row", "space", "places", "notes"] },
  { id: "alone", pose: 3, telling: "alone", steps: ["alone", "needed"] },
  { id: "layers", pose: 4, telling: "up-to-here", steps: ["plan", "up-to-here"] },
  {
    id: "look",
    pose: 5,
    telling: "shares",
    steps: ["level", "equal", "alike", "query", "key", "value", "tables", "position", "score", "reach", "scores", "mask", "shares", "take"],
  },
  { id: "add", pose: 6, telling: "add", steps: ["heads", "join", "add"] },
  { id: "think", pose: 7, telling: "answers", steps: ["think", "widen", "bend", "answers", "fold"] },
  { id: "every", pose: 8, telling: "every-layer", steps: ["every-layer"] },
  { id: "compare", pose: 9, telling: "chances", steps: ["one-list", "compare", "chances"] },
  { id: "pick", pose: 10, telling: "draw", steps: ["settings", "draw"] },
  { id: "again", pose: 11, telling: "append", steps: ["append", "memory", "stop", "recap"] },
] as const satisfies readonly { id: string; pose: number; telling: StepId; steps: readonly StepId[] }[];

export type ShortStopId = (typeof SHORT_STOPS)[number]["id"];
export type ShortStop = { id: ShortStopId; pose: number; telling: StepId; steps: readonly StepId[] };
export type ShortStopLive = ShortStop & { liveSteps: WalkStep[] };

export const isShortStopId = (x: string): x is ShortStopId => SHORT_STOPS.some((s) => s.id === x);
export const SHORT_HASH = "#flow/short";
export const shortHash = (id: ShortStopId) => `${SHORT_HASH}/${id}`;

/** Short stops that have at least one step for this model and text. */
export function shortStopsFor(h: Has): ShortStopLive[] {
  const allowed = new Set(stepsFor(h).map((s) => s.id));
  const byId = new Map(stepsFor(h).map((s) => [s.id, s]));
  return (SHORT_STOPS as readonly ShortStop[])
    .map((stop) => ({
      ...stop,
      liveSteps: stop.steps.filter((id) => allowed.has(id)).map((id) => byId.get(id)!),
    }))
    .filter((stop) => stop.liveSteps.length > 0);
}

export function shortPlaceIn(stops: readonly ShortStopLive[], id: ShortStopId | string | null): number {
  if (!id) return 0;
  const idx = stops.findIndex((s) => s.id === id);
  return idx >= 0 ? idx : 0;
}

const MODE_KEY = "glassbox.flow.mode";
const SHORT_KEY = "glassbox.flow.short";
const FROM_SHORT_KEY = "glassbox.flow.fromShort";
export type FlowMode = "short" | "walk";

export function savedMode(): FlowMode | null {
  try {
    const v = localStorage.getItem(MODE_KEY);
    return v === "short" || v === "walk" ? v : null;
  } catch { return null; }
}
export function saveMode(mode: FlowMode) {
  try { localStorage.setItem(MODE_KEY, mode); } catch { /* The address still works. */ }
}
export function savedShortStop(): ShortStopId | null {
  try {
    const v = localStorage.getItem(SHORT_KEY);
    return v && isShortStopId(v) ? v : null;
  } catch { return null; }
}
export function saveShortStop(id: ShortStopId) {
  try { localStorage.setItem(SHORT_KEY, id); } catch { /* The address still works. */ }
}
/** Remember which short-walk stop opened a full step, across Next/Back and reloads. */
export function savedFromShort(): ShortStopId | null {
  try {
    const v = sessionStorage.getItem(FROM_SHORT_KEY);
    return v && isShortStopId(v) ? v : null;
  } catch { return null; }
}
export function saveFromShort(id: ShortStopId) {
  try { sessionStorage.setItem(FROM_SHORT_KEY, id); } catch { /* history.state still works for the first entry. */ }
}
export function clearFromShort() {
  try { sessionStorage.removeItem(FROM_SHORT_KEY); } catch { /* Nothing to clear. */ }
}

/**
 * True when an unqualified `#flow` (or empty hash) should open the short walk:
 * fresh visitors start at stop 1 of the short walk; readers with a saved step
 * stay in the full walk unless they explicitly chose the short walk.
 */
export function shouldStartShort(rawHash: string): boolean {
  const h = clean(rawHash);
  if (h !== "" && h !== "flow") return false;
  const mode = savedMode();
  if (mode === "short") return true;
  if (mode === "walk") return false;
  return savedStep() === null;
}

// ---------------------------------------------------------------- which layer to open
/** Short words that carry little of what was asked. The path prefers to follow a look at a word that says something. */
const SMALL = new Set(("a an the of to in on at by for from with and or but if as is are was were be been it its this that these those i you he she we they me my your " +
  "do does did not no so than then there here what which who when where why how can will would about into over just").split(" "));
export const saysSomething = (label: string) => /\p{L}{2,}|\p{Lo}|\p{N}/u.test(label) && !SMALL.has(label.toLowerCase());

type Word = Pick<Piece, "i" | "label" | "special"> & { reply?: boolean };
export type Opened = { slot: number; head: number; i: number; w: number };
/** The layer to open: where one search of the asking token looks hardest at a word of the reader's that says something. */
export function clearestLook(layers: number, pos: number, pieces: Word[], looks: Looks): Opened {
  const from = (ps: typeof pieces) => {
    let best: Opened | null = null;
    for (let slot = 0; slot < layers; slot++) for (const p of ps) {
      const w = looks.at(slot, p.i), head = looks.head(slot, p.i);
      if (p.i !== pos && head !== null && w > 0 && (!best || w > best.w + 1e-9)) best = { slot, head, i: p.i, w };
    }
    return best;
  };
  const telling = from(pieces.filter((p) => !p.special && !p.reply && saysSomething(p.label)));
  const found = telling && telling.w >= 0.12 ? telling : from(pieces) ?? telling;
  const slot = Math.floor(layers / 2);
  return found ?? { slot, head: looks.head(slot, pos) ?? 0, i: pos, w: looks.at(slot, pos) };
}

/**
 * The words every picture of the path shows, always the same ones in the same order: the reader's own, the asking
 * token, and any named in `also`. A long text keeps the ones that are looked at most.
 */
export function rowsOf(pos: number, pieces: Word[], weight: (i: number) => number, also: number[], max = 10): number[] {
  const must = [...new Set([pos, ...also])];
  const free = pieces.map((p) => p.i).filter((i) => !must.includes(i));
  const room = Math.max(0, max - must.length);
  const kept = free.length <= room ? free : [...free].sort((a, b) => weight(b) - weight(a)).slice(0, room);
  return [...must, ...kept].sort((a, b) => a - b);
}

/** Layers worth naming on the way: the first clear look at each of the reader's telling words, from the bottom up. */
export function found(layers: number, pos: number, pieces: Word[], looks: Looks, least = 0.35, max = 6): Opened[] {
  const telling = pieces.filter((p) => p.i !== pos && !p.special && !p.reply && saysSomething(p.label));
  const out: Opened[] = [];
  for (let slot = 0; slot < layers; slot++) {
    let best: Opened | null = null;
    for (const p of telling) {
      const w = looks.at(slot, p.i), head = looks.head(slot, p.i);
      if (head !== null && w >= least && (!best || w > best.w)) best = { slot, head, i: p.i, w };
    }
    if (best && !out.some((o) => o.i === best.i)) out.push(best);
  }
  return out.length <= max ? out : [...out].sort((a, b) => b.w - a.w).slice(0, max).sort((a, b) => a.slot - b.slot);
}

/** Chance of the finished answer's favourite after each layer, embedding first. */
export const certainty = (flow: Pick<FlowData, "layers">) => flow.layers.map((l) => l.final_p);
