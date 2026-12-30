/* Pure numeric helpers for Flow in 3D attention steps (scores, mask, shares, take, heads).
 * No DOM or Three.js imports so node unit tests can import this directly.
 */
import type { Enc } from "../../api";
import type { InsideData, KeyRow } from "../journey/data";
import { whyBlocked, type Blocked, type MaskRule } from "../glass/MaskPage";
import { sharedAbsScale } from "./math";

export type SoftmaxResult = {
  high: number;
  weights: number[];
  total: number;
  shares: number[];
  allBlocked: boolean;
  allowedCount: number;
};

/**
 * Numerically stable softmax over all keys using either raw dot products or scaled scores.
 * Blocked keys (!k.allowed) are forced to -Infinity and receive share 0.
 * Never re-normalizes over a displayed subset.
 */
export function softmaxByScore(
  keys: readonly Pick<KeyRow, "allowed" | "dot" | "score">[],
  raw = false,
): SoftmaxResult {
  if (!keys.length) {
    return { high: 0, weights: [], total: 0, shares: [], allBlocked: true, allowedCount: 0 };
  }
  let high = -Infinity;
  let allowedCount = 0;
  const masked = keys.map((k) => {
    if (!k.allowed) return -Infinity;
    const v = raw ? k.dot : k.score;
    if (!Number.isFinite(v)) return -Infinity;
    allowedCount++;
    if (v > high) high = v;
    return v;
  });
  if (allowedCount === 0 || !Number.isFinite(high)) {
    return {
      high: -Infinity,
      weights: keys.map(() => 0),
      total: 0,
      shares: keys.map(() => 0),
      allBlocked: true,
      allowedCount: 0,
    };
  }
  const weights = masked.map((s) => (Number.isFinite(s) ? Math.exp(s - high) : 0));
  const total = weights.reduce((acc, w) => acc + w, 0);
  const shares = total > 0 ? weights.map((w) => w / total) : keys.map(() => 0);
  return { high, weights, total, shares, allBlocked: false, allowedCount };
}

export type ScoreScaleStats = {
  /** Shared symmetric magnitude ceiling covering both raw dots and scaled scores on visible rows. */
  sharedScale: number;
  /** Whether any displayed dot or scaled score is negative. */
  hasNegative: boolean;
  /** Number of visible rows that are blocked. */
  blockedShown: number;
  /** Number of visible rows that are allowed with an exact zero value (for the requested mode). */
  zeroShown: number;
};

/**
 * Compute one shared symmetric scale across BOTH raw dot products and scaled scores so toggling
 * raw vs scaled stays visually comparable on the same axis.
 */
export function scoreScaleStats(
  keys: readonly Pick<KeyRow, "allowed" | "dot" | "score">[],
  rowIndices: readonly number[],
  raw = false,
): ScoreScaleStats {
  const dots: number[] = [];
  const scores: number[] = [];
  let hasNegative = false;
  let blockedShown = 0;
  let zeroShown = 0;
  for (const i of rowIndices) {
    const k = keys[i];
    if (!k) continue;
    dots.push(Number.isFinite(k.dot) ? k.dot : 0);
    scores.push(Number.isFinite(k.score) ? k.score : 0);
    if (k.dot < 0 || k.score < 0) hasNegative = true;
    if (!k.allowed) {
      blockedShown++;
    } else {
      const v = raw ? k.dot : k.score;
      if (Number.isFinite(v) && Math.abs(v) === 0) zeroShown++;
    }
  }
  return {
    sharedScale: sharedAbsScale([dots, scores]),
    hasNegative,
    blockedShown,
    zeroShown,
  };
}

export type SubsetShareSummary = {
  shownSum: number;
  omittedSum: number;
  totalSum: number;
  shownCount: number;
  omittedCount: number;
  totalCount: number;
  isPartial: boolean;
  sumsToOne: boolean;
};

/**
 * Summarize attention shares over the displayed subset vs omitted tokens.
 * Never re-normalizes the visible subset.
 */
export function subsetShareSummary(
  shares: readonly number[],
  rowIndices: readonly number[],
): SubsetShareSummary {
  const shown = new Set(rowIndices);
  let shownSum = 0;
  let omittedSum = 0;
  let shownCount = 0;
  let omittedCount = 0;
  for (let i = 0; i < shares.length; i++) {
    const w = Number.isFinite(shares[i]) ? shares[i] : 0;
    if (shown.has(i)) {
      shownSum += w;
      shownCount++;
    } else {
      omittedSum += w;
      omittedCount++;
    }
  }
  const totalSum = shownSum + omittedSum;
  return {
    shownSum,
    omittedSum,
    totalSum,
    shownCount,
    omittedCount,
    totalCount: shares.length,
    isPartial: omittedCount > 0,
    sumsToOne: Math.abs(totalSum - 1) <= 1e-3,
  };
}

export type ShareExample = {
  i: number;
  allowed: boolean;
  score: number;
  /** Points below the highest allowed score, and how many times less weight that gives. Null when blocked. */
  lower: number | null;
  less: number | null;
  byScore: number;
  used: number;
};

/**
 * A few tokens whose scores and shares can be read side by side: the highest score, the token with the largest used
 * share, the reader's choices, then the next highest scores. Shares always come from the whole list of tokens, and
 * `others` holds everything not picked, so the parts still add up to the total.
 */
export function shareExamples(
  keys: readonly Pick<KeyRow, "allowed" | "dot" | "score" | "w">[],
  wanted: readonly (number | null | undefined)[],
  max = 3,
) {
  const soft = softmaxByScore(keys);
  const open = (i: number) => keys[i].allowed && Number.isFinite(keys[i].score);
  const byScore = keys.map((_, i) => i).filter(open).sort((a, b) => keys[b].score - keys[a].score || a - b);
  const known = wanted.filter((i): i is number => i != null && i >= 0 && i < keys.length);
  const picked = [...new Set([...byScore.slice(0, 1), ...known, ...byScore])].slice(0, max);
  const rows: ShareExample[] = picked
    .map((i) => ({
      i, allowed: open(i), score: keys[i].score, byScore: soft.shares[i], used: keys[i].w,
      lower: open(i) ? soft.high - keys[i].score : null,
      less: open(i) ? Math.exp(soft.high - keys[i].score) : null,
    }))
    .sort((a, b) => Number(b.allowed) - Number(a.allowed) || (a.allowed ? b.score - a.score : 0) || a.i - b.i);
  const rest = keys.map((_, i) => i).filter((i) => !picked.includes(i));
  const add = (value: (i: number) => number) => rest.reduce((s, i) => s + (Number.isFinite(value(i)) ? value(i) : 0), 0);
  return {
    rows,
    allBlocked: soft.allBlocked,
    allowedCount: soft.allowedCount,
    others: { count: rest.length, blocked: rest.filter((i) => !open(i)).length, byScore: add((i) => soft.shares[i]), used: add((i) => keys[i].w) },
    /** Width of the score axis in points. It never shrinks below four, so a small gap still looks small. */
    span: Math.max(4, ...rows.map((r) => r.lower ?? 0)),
  };
}

export type MaskCellKind = "open" | "open-zero" | Exclude<Blocked, null>;

/**
 * Determine a mask matrix cell's eligibility state, distinguishing blocked entries
 * from allowed entries that happened to measure 0% share (only known for the asking row).
 */
export function maskCellState(
  rule: MaskRule,
  row: number,
  col: number,
  at: (i: number) => number,
  measuredRow?: number,
  keys?: readonly Pick<KeyRow, "allowed" | "w">[],
): MaskCellKind {
  const reason = whyBlocked(rule, row, col, at);
  if (reason) return reason;
  if (measuredRow !== undefined && row === measuredRow && keys && keys[col]) {
    const k = keys[col];
    if (k.allowed && k.w === 0) return "open-zero";
  }
  return "open";
}

export type MaskRowSummary = {
  total: number;
  allowed: number;
  blocked: number;
  byReason: { later: number; hidden: number; window: number; ahead: number };
  measuredZeroCount: number | null;
};

/**
 * Count eligibility across ALL tokens (not just displayed rows) for a chosen row index.
 */
export function maskRowSummary(
  rule: MaskRule,
  row: number,
  total: number,
  at: (i: number) => number,
  measuredRow?: number,
  keys?: readonly Pick<KeyRow, "allowed" | "w">[],
): MaskRowSummary {
  const byReason = { later: 0, hidden: 0, window: 0, ahead: 0 };
  let allowed = 0;
  let measuredZeroCount = measuredRow !== undefined && row === measuredRow && keys ? 0 : null;
  for (let col = 0; col < total; col++) {
    const reason = whyBlocked(rule, row, col, at);
    if (reason) {
      byReason[reason]++;
    } else {
      allowed++;
      if (measuredZeroCount !== null && keys?.[col]?.allowed && keys[col].w === 0) {
        measuredZeroCount++;
      }
    }
  }
  const blocked = byReason.later + byReason.hidden + byReason.window + byReason.ahead;
  return { total, allowed, blocked, byReason, measuredZeroCount };
}

/**
 * Pure decoder for an Enc payload (matching frontend/src/api.ts `decode`) so node tests
 * and pure helpers can decode uint8 quantized `heads_rows` without DOM globals.
 */
export function decodeEncArray(e: Enc | null | undefined): Float32Array | null {
  if (!e || typeof e.b64 !== "string" || !e.b64.length) return null;
  try {
    const nodeBuf = (globalThis as { Buffer?: { from: (s: string, enc: string) => { toString: (enc: string) => string } } }).Buffer;
    const bin = typeof atob === "function"
      ? atob(e.b64)
      : nodeBuf ? nodeBuf.from(e.b64, "base64").toString("binary") : "";
    if (!bin) return null;
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    if (e.dtype === "u8") {
      const out = new Float32Array(bytes.length);
      const lo = Number.isFinite(e.lo) ? Number(e.lo) : 0;
      const hi = Number.isFinite(e.hi) ? Number(e.hi) : 1;
      for (let i = 0; i < bytes.length; i++) out[i] = lo + (bytes[i] / 255) * (hi - lo);
      return out;
    }
    if (bytes.byteLength % 4 !== 0) return null;
    return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  } catch {
    return null;
  }
}

export type HeadMatrixRow = {
  head: number;
  kvHead: number;
  /** Exact winner across ALL T tokens from `ins.heads`, never from quantized subset. */
  top: { i: number; text: string; w: number };
  selfW: number;
  /** True when the exact winner lies outside the displayed `rowIndices` subset. */
  winnerOutsideRows: boolean;
  /** Approximate (decoded uint8) shares for each displayed column, or null if missing/invalid. */
  values: (number | null)[];
  /** True when at least one displayed cell in this row is missing. */
  hasMissing: boolean;
  /** Sum of non-null displayed shares (approximate, not re-normalized). */
  shownApproxSum: number | null;
};

export type HeadsMatrixResult = {
  rows: HeadMatrixRow[];
  hasDecoded: boolean;
  anyMissing: boolean;
  quantized: boolean;
  isPartial: boolean;
  omittedCols: number;
  totalCols: number;
  /** Effective max share across decoded visible cells (never below 0.05). */
  maxVisible: number;
  singleHead: boolean;
};

/**
 * Decode `ins.heads_rows` safely against `ins.heads` and displayed `rowIndices`.
 * Missing/out-of-range/non-finite entries become `null` (never silently `0`).
 * Winner metadata always comes from the full `ins.heads` summary.
 */
export function buildHeadsMatrix(
  heads: InsideData["heads"],
  headsRowsEnc: Enc | null | undefined,
  totalCols: number,
  rowIndices: readonly number[],
): HeadsMatrixResult {
  const decoded = decodeEncArray(headsRowsEnc);
  const shape = headsRowsEnc?.shape;
  const shapeOk = !shape || shape.length !== 2 || (shape[0] >= heads.length && shape[1] === totalCols);
  const usable = decoded !== null && shapeOk && decoded.length >= heads.length * totalCols ? decoded : null;
  const shownSet = new Set(rowIndices);
  let anyMissing = usable === null;
  let maxVisible = 0;

  const rows: HeadMatrixRow[] = heads.map((h) => {
    let rowMissing = usable === null;
    let sum = 0;
    let validCount = 0;
    const values = rowIndices.map((colIdx) => {
      if (!usable || colIdx < 0 || colIdx >= totalCols) {
        rowMissing = true;
        anyMissing = true;
        return null;
      }
      const flat = h.head * totalCols + colIdx;
      const v = usable[flat];
      if (!Number.isFinite(v)) {
        rowMissing = true;
        anyMissing = true;
        return null;
      }
      const clamped = Math.max(0, v);
      if (clamped > maxVisible) maxVisible = clamped;
      sum += clamped;
      validCount++;
      return clamped;
    });
    return {
      head: h.head,
      kvHead: h.kv_head,
      top: h.top,
      selfW: h.self_w,
      winnerOutsideRows: !shownSet.has(h.top.i),
      values,
      hasMissing: rowMissing,
      shownApproxSum: validCount > 0 ? sum : null,
    };
  });

  const omittedCols = Math.max(0, totalCols - rowIndices.length);
  return {
    rows,
    hasDecoded: usable !== null,
    anyMissing,
    quantized: headsRowsEnc?.dtype === "u8",
    isPartial: omittedCols > 0,
    omittedCols,
    totalCols,
    maxVisible: Math.max(0.05, maxVisible),
    singleHead: heads.length <= 1,
  };
}

/**
 * Pick a readable slice of heads for 3D rendering when a model has many heads.
 * Always keeps both the previewed head and the currently followed head visible.
 */
export function selectHeadSlice(
  allHeads: readonly number[],
  previewHead: number,
  followedHead: number,
  maxHeads = 16,
): { visible: number[]; hiddenCount: number } {
  if (allHeads.length <= maxHeads) {
    return { visible: [...allHeads], hiddenCount: 0 };
  }
  const idxP = Math.max(0, allHeads.indexOf(previewHead));
  const idxF = Math.max(0, allHeads.indexOf(followedHead));
  let start = Math.max(0, Math.min(idxP, allHeads.length - maxHeads));
  if (idxF < start) {
    // Center around preview if both fit, otherwise pin both explicitly.
    const span = idxP - idxF + 1;
    if (span <= maxHeads) start = Math.max(0, idxF - Math.floor((maxHeads - span) / 2));
  } else if (idxF >= start + maxHeads) {
    const span = idxF - idxP + 1;
    if (span <= maxHeads) start = Math.max(0, idxP - Math.floor((maxHeads - span) / 2));
  }
  const slice = allHeads.slice(start, start + maxHeads);
  if (!slice.includes(followedHead) && allHeads.includes(followedHead)) {
    const replaceIdx = slice[0] === previewHead ? slice.length - 1 : 0;
    slice[replaceIdx] = followedHead;
    slice.sort((a, b) => allHeads.indexOf(a) - allHeads.indexOf(b));
  }
  if (!slice.includes(previewHead) && allHeads.includes(previewHead)) {
    const replaceIdx = slice[0] === followedHead ? slice.length - 1 : 0;
    slice[replaceIdx] = previewHead;
    slice.sort((a, b) => allHeads.indexOf(a) - allHeads.indexOf(b));
  }
  return { visible: slice, hiddenCount: Math.max(0, allHeads.length - slice.length) };
}

export type TakeStepInfo = {
  kind: "token" | "rest";
  tokenIndex: number | null;
  weight: number;
  vNorm: number | null;
  /** Exact vector norm of `weight * V` (or projected norm for rest when full rest norm unavailable). */
  exactNorm: number;
  projectedNorm: number;
  start: [number, number, number];
  end: [number, number, number];
  restCount: number;
};

/**
 * Connect tip-to-tail Take arrows directly to their recorded attention shares, value norms,
 * exact weighted part sizes, and the grouped remainder.
 */
export function buildTakeSteps(
  keys: readonly Pick<KeyRow, "w" | "v_norm" | "gives">[],
  blend: InsideData["query"]["blend"] | null | undefined,
  tokens: readonly number[],
  parts: readonly [number, number, number][],
): TakeStepInfo[] {
  const out: TakeStepInfo[] = [];
  let cur: [number, number, number] = [0, 0, 0];
  const restCount = blend?.rest_n ?? Math.max(0, keys.length - tokens.length);
  const restWeight = blend?.rest_w ?? Math.max(0, keys.reduce((s, k, i) => s + (tokens.includes(i) ? 0 : k.w), 0));
  const restExactNorm = blend?.rest
    ? Math.hypot(...blend.rest)
    : null;

  for (let x = 0; x < parts.length; x++) {
    const p = parts[x];
    const next: [number, number, number] = [cur[0] + p[0], cur[1] + p[1], cur[2] + p[2]];
    const projNorm = Math.hypot(p[0], p[1], p[2]);
    if (x < tokens.length) {
      const i = tokens[x];
      const k = keys[i];
      out.push({
        kind: "token",
        tokenIndex: i,
        weight: k?.w ?? 0,
        vNorm: k?.v_norm ?? null,
        exactNorm: k?.gives ?? projNorm,
        projectedNorm: projNorm,
        start: cur,
        end: next,
        restCount: 0,
      });
    } else if (restCount > 0) {
      out.push({
        kind: "rest",
        tokenIndex: null,
        weight: restWeight,
        vNorm: null,
        exactNorm: restExactNorm ?? projNorm,
        projectedNorm: projNorm,
        start: cur,
        end: next,
        restCount,
      });
    }
    cur = next;
  }
  return out;
}
