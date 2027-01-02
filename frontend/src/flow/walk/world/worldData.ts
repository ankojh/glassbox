import { decode, type Enc } from "../../../api";
import { layerName } from "../../layerOrder";
import { lastTokenPhrase, type Walk } from "../data";
import { groupVector } from "../math";

export { lastTokenPhrase };

/** Bars drawn per token list (downsampled from embedding strips via contiguous average). */
export const WORLD_CELLS = 24;
/** Maximum neurons rendered as spheres in the cloud (evenly sampled across the layer width). */
export const WORLD_MAX_NEURONS = 320;
/** Maximum candidate chance bars shown at the end. */
export const WORLD_MAX_TOP = 5;

export type WorldToken = {
  /** Original index in the prompt token sequence. */
  i: number;
  text: string;
  asks: boolean;
  /** Embedding list downsampled to WORLD_CELLS, or null when missing. */
  list: number[] | null;
  /** Attention share from the opened head (0..1), or null when unavailable. */
  share: number | null;
};

export type WorldGuess = {
  text: string;
  /** Plain-language label for the 3D guess pill (matches `guessNoun` on `clearer-flow`). */
  chip?: string;
  p: number;
  layerLabel: string;
};

export type WorldWay = {
  before: number[] | null;
  mid: number[] | null;
  after: number[] | null;
  end: number[] | null;
};

export type WorldNeurons = {
  values: number[];
  peak: number;
  busy: number | null;
  width: number;
  sampled: boolean;
};

export type WorldExperts = {
  count: number;
  topK: number | null;
};

export type WorldChance = {
  id: number;
  text: string;
  p: number;
};

export type WorldLayerLook = {
  /** Token index in `data.tokens` (array index, or original token index matched at build time). */
  from: number;
  share: number;
} | null;

export type WorldData = {
  runKey: string;
  layerKey: string;
  tokens: WorldToken[];
  shownCount: number;
  totalCount: number;
  countLabel: string | null;
  layers: number;
  focusSlot: number;
  layerLabels: string[];
  hasAttention: boolean;
  /** Guess before layer 0 (index 0) and after each slot s (index s + 1). */
  guesses: WorldGuess[];
  /** Strongest look into the current row for each layer slot (0..layers-1), used on `every-layer`. */
  layerLooks?: WorldLayerLook[];
  /** Last token's list along the opened layer and at the final norm. Missing entries stay null. */
  way: WorldWay;
  neurons: WorldNeurons | null;
  experts: WorldExperts | null;
  top: WorldChance[];
  picked: { id: number; text: string; p: number | null } | null;
  /** Screen-reader phrase for the last token, sourced from `data.ts`. */
  lastPhrase: string;
  dim: number;
  vocab: number;
};

/**
 * Pure helper to pick the last token's list for the current layer position.
 * Never substitutes a neighbor list or embedding when the target list is missing.
 */
export function selectOwnList(
  row: number,
  add: number,
  embList: number[] | null,
  way: readonly [number[] | null, number[] | null, number[] | null, number[] | null],
): number[] | null {
  if (row <= -0.5) return embList;
  const a = Math.min(3, Math.max(0, add));
  const idx0 = Math.floor(a);
  const idx1 = Math.min(3, idx0 + 1);
  const frac = a - idx0;
  if (frac <= 0.01) return way[idx0] ?? null;
  if (frac >= 0.99) return way[idx1] ?? null;
  const w0 = way[idx0];
  const w1 = way[idx1];
  if (!w0 || !w1) return null;
  const t = frac * frac * (3 - 2 * frac);
  const out = new Array<number>(Math.min(w0.length, w1.length));
  for (let i = 0; i < out.length; i++) out[i] = w0[i] + (w1[i] - w0[i]) * t;
  return out;
}

export type WorldCache = {
  runKey: string;
  layerKey: string;
  mlpKey: string;
  /** Initial token indices chosen for this run so the row never shifts mid-run when attention loads. */
  rowIndices: number[] | null;
  shares: Map<number, number> | null;
  way: WorldWay;
  neurons: WorldNeurons | null;
  experts: WorldExperts | null;
};

export function createWorldCache(): WorldCache {
  return {
    runKey: "",
    layerKey: "",
    mlpKey: "",
    rowIndices: null,
    shares: null,
    way: { before: null, mid: null, after: null, end: null },
    neurons: null,
    experts: null,
  };
}

function fitList(raw: ArrayLike<number> | null | undefined, cells = WORLD_CELLS): number[] | null {
  if (!raw || raw.length === 0) return null;
  if (raw.length === cells) {
    const out = Array.from({ length: cells }, (_, i) => {
      const v = Number(raw[i] ?? 0);
      return Number.isFinite(v) ? v : 0;
    });
    return out;
  }
  return groupVector(raw, cells).values;
}

function sampleNeurons(enc: Enc | null | undefined, widthHint?: number, busyHint?: number | null, peakHint?: number): WorldNeurons | null {
  const arr = decode(enc);
  if (!arr || arr.data.length === 0) return null;
  const total = arr.data.length;
  const sampled = total > WORLD_MAX_NEURONS;
  const step = sampled ? total / WORLD_MAX_NEURONS : 1;
  const count = sampled ? WORLD_MAX_NEURONS : total;
  const values: number[] = [];
  let maxAbs = 0;
  for (let i = 0; i < count; i++) {
    const idx = Math.min(total - 1, Math.floor(i * step));
    const v = Number(arr.data[idx] ?? 0);
    const safe = Number.isFinite(v) ? v : 0;
    values.push(safe);
    if (Math.abs(safe) > maxAbs) maxAbs = Math.abs(safe);
  }
  const peak = Number.isFinite(peakHint) && (peakHint ?? 0) > 0 ? (peakHint as number) : maxAbs || 1;
  return {
    values,
    peak,
    busy: typeof busyHint === "number" && Number.isFinite(busyHint) ? busyHint : null,
    width: typeof widthHint === "number" && Number.isFinite(widthHint) && widthHint > 0 ? widthHint : total,
    sampled,
  };
}

function safeProb(p: unknown): number {
  const n = Number(p);
  return Number.isFinite(n) ? Math.max(0, Math.min(1, n)) : 0;
}

/** Human-readable guess noun for 3D chips (space, line break, raw byte, or word). */
export function guessChipText(raw: string | undefined): string {
  if (!raw) return "·";
  if (/[\r\n]/.test(raw) || raw === "↵") return "a line break";
  if (/^ +$/.test(raw)) return "a space";
  if (raw.includes("\uFFFD") || raw === "◌") return "a raw byte";
  return cleanWorldLabel(raw.replace(/^ (?=\S)/, ""), "·");
}

export function cleanWorldLabel(label: string | undefined, fallback = "·"): string {
  if (!label) return fallback;
  if (/^ +$/.test(label)) return label.length > 3 ? `·×${label.length}` : "·".repeat(label.length);
  return label
    .replace(/\r\n|\n|\r/g, "↵")
    .replace(/\t/g, "⇥")
    .replace(/\uFFFD+/g, "◌")
    .replace(/^ (?=\S)/, "");
}

/** Shared builder for guesses, top candidates, labels and embedding lists across walk and glass pages. */
export function buildWorldDataCore(opts: {
  flow: Walk["j"]["flow"];
  slot: number;
  head?: number;
  hasAttention: boolean;
  rows: { i: number; label: string; asks: boolean }[];
  shares?: Map<number, number> | null;
  way?: WorldWay;
  neurons?: WorldNeurons | null;
  experts?: WorldExperts | null;
  picked?: { id: number; text: string; p: number | null } | null;
  layerLooks?: WorldLayerLook[];
  dim: number;
  vocab: number;
}): WorldData {
  const { flow, slot, hasAttention, rows, shares = null, dim, vocab } = opts;
  const v = flow.version;
  const runKey = `${v.workspace_id}:${v.model_revision}:${v.revision}`;
  const layerKey = opts.head !== undefined ? `${runKey}|s${slot}|h${opts.head}` : `${runKey}|s${slot}`;
  const emb = decode(flow.embeddings?.strips);
  const embCols = emb && emb.shape.length >= 2 ? emb.shape[1] : emb && flow.tokens.length ? Math.floor(emb.data.length / flow.tokens.length) : 0;
  const listFor = (tokIndex: number): number[] | null => {
    if (!emb || embCols <= 0 || tokIndex < 0) return null;
    const start = tokIndex * embCols;
    const end = start + embCols;
    if (end > emb.data.length) return null;
    return fitList(emb.data.subarray(start, end), WORLD_CELLS);
  };

  const tokens: WorldToken[] = rows.map((r) => ({
    i: r.i,
    text: cleanWorldLabel(r.label),
    asks: r.asks || r.i === flow.pos,
    list: listFor(r.i),
    share: shares && shares.has(r.i) ? shares.get(r.i)! : null,
  }));
  if (tokens.length > 0 && !tokens.some((t) => t.asks)) {
    tokens[tokens.length - 1] = { ...tokens[tokens.length - 1], asks: true };
  }

  const layers = Math.max(0, flow.layers.length - 1);
  const layerLabels = Array.from({ length: layers }, (_, s) => layerName(flow.layers, s));
  const guesses: WorldGuess[] = flow.layers.map((l, idx) => ({
    text: cleanWorldLabel(l.guess?.text?.replace(/^ (?=\S)/, ""), "·"),
    chip: guessChipText(l.guess?.text),
    p: safeProb(l.guess?.p),
    layerLabel: idx === 0 ? "Before any layer" : `Layer ${layerName(flow.layers, idx - 1)}`,
  }));
  if (guesses.length === 0) guesses.push({ text: "·", chip: "·", p: 0, layerLabel: "Before any layer" });

  const top: WorldChance[] = (flow.top ?? []).slice(0, WORLD_MAX_TOP).map((t) => ({
    id: t.id,
    text: cleanWorldLabel(t.text.replace(/^ (?=\S)/, ""), "·"),
    p: safeProb(t.p),
  }));
  const picked = opts.picked
    ? { id: opts.picked.id, text: cleanWorldLabel(opts.picked.text.replace(/^ (?=\S)/, ""), "·"), p: opts.picked.p === null ? null : safeProb(opts.picked.p) }
    : top[0]
      ? { id: top[0].id, text: top[0].text, p: top[0].p }
      : null;

  const shownCount = tokens.length;
  const totalCount = Math.max(shownCount, flow.tokens.length);
  const lastTokRaw = flow.tokens[flow.pos];
  return {
    runKey,
    layerKey,
    tokens,
    shownCount,
    totalCount,
    countLabel: shownCount < totalCount ? `${shownCount} of ${totalCount}` : null,
    layers,
    focusSlot: layers > 0 ? Math.min(layers - 1, slot) : 0,
    layerLabels,
    hasAttention,
    guesses,
    layerLooks: opts.layerLooks,
    way: opts.way ?? { before: null, mid: null, after: null, end: null },
    neurons: opts.neurons ?? null,
    experts: opts.experts ?? null,
    top,
    picked,
    lastPhrase: lastTokenPhrase(lastTokRaw?.text ?? "", Boolean(lastTokRaw?.special)),
    dim,
    vocab,
  };
}

/**
 * Pure conversion from `Walk` into `WorldData`.
 * Keeps chapter-scoped details from the same run in `cache` so nothing vanishes mid-flight,
 * while strictly clearing cached entries whenever the run changes (never mixing two runs).
 */
export function buildWorldData(W: Walk, cache?: WorldCache): WorldData {
  const flow = W.j.flow;
  const v = flow.version;
  const runKey = `${v.workspace_id}:${v.model_revision}:${v.revision}`;
  const slot = Math.max(0, Math.min(Math.max(0, flow.layers.length - 2), W.opened.slot));
  const head = W.opened.head;
  const layerKey = `${runKey}|s${slot}|h${head}`;
  const mlpKey = `${runKey}|s${slot}`;

  if (cache && cache.runKey !== runKey) {
    cache.runKey = runKey;
    cache.layerKey = "";
    cache.mlpKey = "";
    cache.rowIndices = null;
    cache.shares = null;
    cache.way = { before: null, mid: null, after: null, end: null };
    cache.neurons = null;
    cache.experts = null;
  }

  // Decode embedding strips (shape [T, width]).
  const emb = decode(flow.embeddings?.strips);
  const embCols = emb && emb.shape.length >= 2 ? emb.shape[1] : emb && flow.tokens.length ? Math.floor(emb.data.length / flow.tokens.length) : 0;
  const listFor = (tokIndex: number): number[] | null => {
    if (!emb || embCols <= 0 || tokIndex < 0) return null;
    const start = tokIndex * embCols;
    const end = start + embCols;
    if (end > emb.data.length) return null;
    return fitList(emb.data.subarray(start, end), WORLD_CELLS);
  };

  // Opened-head attention shares & last-token stream.
  const hasAttention = Boolean(W.has.attention && flow.looks && flow.looks.heads > 0);
  const matchingIns = W.ins && W.ins.slot === slot && W.ins.head === head ? W.ins : null;

  let shares: Map<number, number> | null = null;
  let before: number[] | null = null;
  let mid: number[] | null = null;
  let after: number[] | null = null;
  let experts: WorldExperts | null = null;

  if (hasAttention && matchingIns) {
    shares = new Map<number, number>();
    for (const k of matchingIns.query.keys) {
      shares.set(k.i, safeProb(k.w));
    }
    before = fitList(matchingIns.stream?.pre?.strip);
    mid = fitList(matchingIns.stream?.mid?.strip);
    after = fitList(matchingIns.stream?.post?.strip);
    if (matchingIns.mlp?.kind === "other" && typeof matchingIns.mlp.experts === "number" && matchingIns.mlp.experts > 0) {
      experts = { count: matchingIns.mlp.experts, topK: matchingIns.mlp.top_k ?? null };
    }
    if (cache) {
      cache.layerKey = layerKey;
      cache.shares = shares;
      cache.way = { ...cache.way, before, mid, after };
      cache.experts = experts;
    }
  } else if (hasAttention && cache && cache.layerKey === layerKey) {
    shares = cache.shares;
    before = cache.way.before;
    mid = cache.way.mid;
    after = cache.way.after;
    experts = cache.experts;
  }

  // Final norm input strip (global to the run, independent of slot/head).
  let end: number[] | null = null;
  if (W.out?.norm?.strip_before?.length) {
    end = fitList(W.out.norm.strip_before);
    if (cache) cache.way = { ...cache.way, end };
  } else if (cache && cache.runKey === runKey) {
    end = cache.way.end;
  }

  // MLP neuron activations (scoped to run + slot).
  let neurons: WorldNeurons | null = null;
  if (hasAttention && W.mlp && W.mlp.slot === slot) {
    neurons = sampleNeurons(W.mlp.acts, W.mlp.width, W.mlp.busy, W.mlp.peak);
    if (cache) {
      cache.mlpKey = mlpKey;
      cache.neurons = neurons;
    }
  } else if (hasAttention && cache && cache.mlpKey === mlpKey && !experts) {
    neurons = cache.neurons;
  }

  // Rows shown by the walk (handles 1 token or 250 tokens cleanly).
  // Keep the first row selection of the run so tiles never jump when attention loads.
  const initialRows = W.rows.length > 0
    ? W.rows
    : flow.tokens.slice(-1).map((t) => ({ i: t.i, name: t.text, label: t.text || "·", asks: t.i === flow.pos }));

  let chosenRows: { i: number; label: string; asks: boolean }[];
  if (cache) {
    if (!cache.rowIndices) {
      cache.rowIndices = initialRows.map((r) => r.i);
    }
    const byIdx = new Map(initialRows.map((r) => [r.i, r]));
    chosenRows = cache.rowIndices
      .filter((i) => i >= 0 && i < flow.tokens.length)
      .map((i) => {
        const hit = byIdx.get(i);
        const tok = flow.tokens[i];
        return {
          i,
          label: hit?.label ?? tok.text ?? "·",
          asks: hit?.asks ?? i === flow.pos,
        };
      });
    if (chosenRows.length === 0) {
      chosenRows = initialRows.map((r) => ({ i: r.i, label: r.label, asks: r.asks }));
    }
  } else {
    chosenRows = initialRows.map((r) => ({ i: r.i, label: r.label, asks: r.asks }));
  }

  // Build per-layer strongest look (index into chosenRows) so every-layer draws an arc as tokens climb.
  const layers = Math.max(0, flow.layers.length - 1);
  let layerLooks: WorldLayerLook[] | undefined;
  if (hasAttention && W.looks && chosenRows.length > 1 && layers > 0) {
    const askTok = flow.pos;
    layerLooks = Array.from({ length: layers }, (_, s) => {
      let bestPos = -1;
      let bestW = 0;
      for (let idx = 0; idx < chosenRows.length; idx++) {
        const ti = chosenRows[idx].i;
        if (ti === askTok) continue;
        const w = safeProb(W.looks.at(s, ti));
        if (w > bestW) { bestW = w; bestPos = idx; }
      }
      return bestPos >= 0 && bestW > 0.01 ? { from: bestPos, share: bestW } : null;
    });
  }

  return buildWorldDataCore({
    flow,
    slot,
    head,
    hasAttention,
    rows: chosenRows,
    shares,
    way: { before, mid, after, end },
    neurons,
    experts,
    picked: W.answer ? { id: W.answer.id, text: W.answer.text, p: W.answer.p } : null,
    layerLooks,
    dim: W.dim,
    vocab: W.vocab,
  });
}

/** Stable signature for detecting when geometry/meshes must update without recreating the canvas. */
export function worldGeometryKey(d: WorldData): string {
  return [
    d.runKey,
    d.layers,
    d.hasAttention ? 1 : 0,
    d.tokens.map((t) => `${t.i}:${t.text}:${t.share ?? ""}:${t.list ? 1 : 0}`).join(","),
    d.way.before ? 1 : 0,
    d.way.mid ? 1 : 0,
    d.way.after ? 1 : 0,
    d.way.end ? 1 : 0,
    d.neurons ? `${d.neurons.width}:${d.neurons.values.length}` : "none",
    d.top.map((c) => `${c.id}:${c.p.toFixed(4)}`).join(","),
    d.picked?.id ?? "",
  ].join("|");
}
