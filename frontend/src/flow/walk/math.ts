/* Pure numeric mapping and bounding helpers for Flow in 3D. No DOM or Three.js imports. */

export type GroupedSeries = {
  values: number[];
  /** Inclusive-exclusive source index range represented by each displayed slot. */
  ranges: [number, number][];
  grouped: boolean;
  groupSize: number;
  omittedCount: number;
  sourceLength: number;
};

/**
 * Bound a dense vector to at most `maxCols` columns by averaging contiguous buckets.
 * Preserves signed values and reports exact grouping metadata so pictures never hide aggregation.
 */
export function groupVector(values: ArrayLike<number>, maxCols = 48): GroupedSeries {
  const n = values.length;
  if (n <= maxCols || maxCols <= 0) {
    const out = Array.from({ length: n }, (_, i) => {
      const v = Number(values[i] ?? 0);
      return Number.isFinite(v) ? v : 0;
    });
    return {
      values: out,
      ranges: out.map((_, i) => [i, i + 1]),
      grouped: false,
      groupSize: 1,
      omittedCount: 0,
      sourceLength: n,
    };
  }
  const size = Math.ceil(n / maxCols);
  const out: number[] = [];
  const ranges: [number, number][] = [];
  for (let start = 0; start < n; start += size) {
    const end = Math.min(n, start + size);
    let sum = 0;
    let count = 0;
    for (let i = start; i < end; i++) {
      const v = Number(values[i] ?? 0);
      if (Number.isFinite(v)) {
        sum += v;
        count++;
      }
    }
    out.push(count > 0 ? sum / count : 0);
    ranges.push([start, end]);
  }
  return {
    values: out,
    ranges,
    grouped: true,
    groupSize: size,
    omittedCount: 0,
    sourceLength: n,
  };
}

/**
 * Compute one shared symmetric magnitude ceiling across one or more signed series.
 * Ensures zero stays aligned across every series in a comparison.
 */
export function sharedAbsScale(series: ArrayLike<number>[]): number {
  let max = 0;
  for (const s of series) {
    for (let i = 0; i < s.length; i++) {
      const v = Math.abs(Number(s[i] ?? 0));
      if (Number.isFinite(v) && v > max) max = v;
    }
  }
  return max > 1e-12 ? max : 1e-12;
}

/**
 * Compute camera pullback factor for narrow aspect ratios so fitted 3D scenes do not clip.
 */
export function cameraBackoff(width: number, height: number, threshold = 1.45): number {
  const safeW = Number.isFinite(width) && width > 0 ? width : 0;
  const safeH = Number.isFinite(height) && height > 0 ? height : 1;
  const aspect = Math.max(0.4, safeW / safeH);
  return Math.max(1, threshold / aspect);
}

/**
 * Format signed numbers consistently with real minus sign (−) and no -0.
 */
export function fmtSigned(n: number, digits = 3): string {
  if (!Number.isFinite(n)) return n > 0 ? "∞" : n < 0 ? "−∞" : "—";
  const rounded = Number(n.toFixed(digits));
  if (Object.is(rounded, -0) || rounded === 0) {
    if (n !== 0 && Math.abs(n) > 0) return n.toPrecision(2).replace(/^-/, "−");
    return "0";
  }
  return String(rounded).replace(/^-/, "−");
}

/**
 * Decode an attention share from an encoded heads_rows uint8 byte array.
 */
export function decodeQuantizedShare(byte: number, lo: number, hi: number): number {
  if (!Number.isFinite(byte) || !Number.isFinite(lo) || !Number.isFinite(hi)) return 0;
  return lo + ((hi - lo) * byte) / 255;
}

/**
 * Build a stable column index subset keeping pinned pieces (e.g. asking piece, winner, selected)
 * and filling remaining slots by highest score while preserving text order.
 */
export function boundedTokenCols(
  total: number,
  pinned: number[],
  score: (i: number) => number,
  maxCols = 10,
): { cols: number[]; omitted: number } {
  const validPinned = [...new Set(pinned.filter((i) => i >= 0 && i < total))];
  if (total <= maxCols) {
    return { cols: Array.from({ length: total }, (_, i) => i), omitted: 0 };
  }
  const rest: number[] = [];
  for (let i = 0; i < total; i++) if (!validPinned.includes(i)) rest.push(i);
  const room = Math.max(0, maxCols - validPinned.length);
  const kept = rest.sort((a, b) => score(b) - score(a) || a - b).slice(0, room);
  const cols = [...validPinned, ...kept].sort((a, b) => a - b);
  return { cols, omitted: Math.max(0, total - cols.length) };
}

/**
 * Build aligned candidate columns across sampling stages in actual stage order.
 * Absence from a stage's top list is represented as `null` (not zero or removed).
 */
export type StageEntry = { stage: string; label: string; alive: number; top: { id: number; text: string; p: number }[] };
export type AlignedCandidateStages = {
  candidates: { id: number; text: string }[];
  stages: { stage: string; label: string; alive: number; values: (number | null)[] }[];
  omittedCount: number;
};

export function alignCandidatesAcrossStages(
  stages: StageEntry[],
  maxCandidates = 6,
  pinIds: number[] = [],
): AlignedCandidateStages {
  const seen = new Map<number, string>();
  const ordered: number[] = [];
  const push = (id: number, text: string) => {
    if (!seen.has(id)) {
      seen.set(id, text);
      ordered.push(id);
    }
  };
  for (const s of stages) for (const t of s.top) push(t.id, t.text);
  const chosen: number[] = [];
  for (const id of pinIds) if (seen.has(id) && !chosen.includes(id) && chosen.length < maxCandidates) chosen.push(id);
  for (const id of ordered) if (!chosen.includes(id) && chosen.length < maxCandidates) chosen.push(id);
  const candidates = chosen.map((id) => ({ id, text: seen.get(id)! }));
  const stageRows = stages.map((s) => {
    const byId = new Map(s.top.map((t) => [t.id, t.p]));
    return {
      stage: s.stage,
      label: s.label,
      alive: s.alive,
      values: candidates.map((c) => (byId.has(c.id) ? byId.get(c.id)! : null)),
    };
  });
  return {
    candidates,
    stages: stageRows,
    omittedCount: Math.max(0, ordered.length - candidates.length),
  };
}

/**
 * Compute proportional foot-anchored box scale and center position for instanced rendering.
 * Preserves exact nonzero heights (including tiny values below 1e-4) instead of inflating them,
 * and collapses zero/non-finite/degenerate transforms safely to scale (0, 0, 0) during growth.
 */
export function boxPlacement(
  at: readonly [number, number, number],
  size: readonly [number, number, number],
  k = 1,
): { scale: [number, number, number]; pos: [number, number, number]; visible: boolean } {
  const [x, y, z] = at;
  const [sx, sy, sz] = size;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return { scale: [0, 0, 0], pos: [0, 0, 0], visible: false };
  }
  if (!Number.isFinite(sx) || !Number.isFinite(sy) || !Number.isFinite(sz) || !Number.isFinite(k) || k <= 0) {
    return { scale: [0, 0, 0], pos: [x, y, z], visible: false };
  }
  const h = Math.abs(sy) * k;
  const h32 = Math.fround(h);
  const det = Math.abs(sx * h * sz);
  // Keep exact float64->float32 proportional height for nonzero values; collapse only true zero
  // or float32-subnormal/degenerate volumes that would produce singular normal matrices.
  if (sx === 0 || sz === 0 || h <= 0 || h32 <= 0 || !Number.isFinite(h32) || det < 1e-35) {
    return { scale: [0, 0, 0], pos: [x, y, z], visible: false };
  }
  const up = sy >= 0 ? 1 : -1;
  return { scale: [sx, h, sz], pos: [x, y + (up * h) / 2, z], visible: true };
}
