import { create } from "zustand";

export const SCRATCH_HASH = "#train-your-own";
export const SAMPLE_PROMPT = "Once upon a time";
export const TRY_CHIPS = ["Once upon a time", "The king said", "There was an old woman"] as const;
export const CHART_PAD = { left: 26, right: 40, top: 24, bottom: 26 } as const;

export type TextChoice = "grimm" | "alice" | "own";
export type ScratchSizeId = "small" | "medium" | "large";
export type ScratchStatus = "training" | "paused" | "finished" | "failed";

export type ScratchText = {
  id: "grimm" | "alice";
  title: string;
  letters: number;
  extract: string;
};

export type ScratchSize = {
  id: ScratchSizeId;
  label: string;
  params: number;
  layers: number;
  width: number;
  heads: number;
  kv_heads: number;
};

export type ScratchPoint = {
  s: number;
  rounds: number;
  loss: number;
  text: string;
};

export type ScratchRun = {
  run_id: string;
  status: ScratchStatus;
  text: { id: TextChoice; title: string; letters: number };
  size: ScratchSize;
  seconds_done: number;
  seconds_total: number;
  rounds: number;
  threads: number;
  stopped_early: boolean;
  points: ScratchPoint[];
  model_id: string | null;
  model_name: string | null;
  used: boolean;
  used_model_id: string | null;
  previous_model?: { id: string; name: string } | null;
  previous_compose?: Record<string, any> | null;
  error: string | null;
};

export type ScratchOverview = {
  ok: boolean;
  texts: ScratchText[];
  sizes: ScratchSize[];
  own_text_limits: { min_chars: number; max_chars: number };
  run: ScratchRun | null;
  model_revision: number;
  active: any;
  default_model?: { id: string; name: string } | null;
};

export type WriteResult = {
  ok: boolean;
  start: string;
  continuation: string;
  text: string;
  tokens: number;
};

/** Whole seconds for display, since backend points can be fractional (e.g. 2.1 or 20.3). */
export function wholeSeconds(s: number): number {
  if (!Number.isFinite(s)) return 0;
  return Math.max(0, Math.round(s));
}

export function whenLabel(s: number): string {
  const n = wholeSeconds(s);
  if (n <= 0) return "before training";
  return `after ${n} second${n === 1 ? "" : "s"}`;
}

/** Typical chance given to the right next letter, derived from held-out error: exp(-loss). */
export function likelihoodPercent(loss: number): string {
  if (!Number.isFinite(loss)) return "—";
  const pct = Math.min(100, Math.max(0, Math.exp(-loss) * 100));
  return (pct < 1 ? pct.toFixed(1) : String(Math.round(pct))) + "%";
}

/** Replace stray control characters (except newline; tab becomes space) so random 0 s output cannot break layout. */
export function cleanOutputText(text: string): string {
  let out = "";
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const code = text.charCodeAt(i);
    if (ch === "\t") out += " ";
    else if (ch === "\n" || (code >= 32 && code !== 127 && (code < 128 || code > 159))) out += ch;
    else out += "\ufffd";
  }
  return out;
}

/** Given a horizontal pixel position inside the chart SVG, return the nearest recorded point. */
export function pickPointAtX(
  points: readonly ScratchPoint[],
  xPx: number,
  width: number,
  totalSeconds: number,
): ScratchPoint | null {
  if (!points.length) return null;
  const spanW = Math.max(1, width - CHART_PAD.left - CHART_PAD.right);
  const maxS = Math.max(1, totalSeconds);
  const clamped = Math.max(0, Math.min(maxS, ((xPx - CHART_PAD.left) / spanW) * maxS));
  let best = points[0];
  let bestDist = Math.abs(best.s - clamped);
  for (let i = 1; i < points.length; i++) {
    const dist = Math.abs(points[i].s - clamped);
    if (dist < bestDist) {
      best = points[i];
      bestDist = dist;
    }
  }
  return best;
}

/** Up to four earlier milestone points for the "What it wrote earlier" list. */
export function earlierPoints(points: readonly ScratchPoint[], current: ScratchPoint | null, max = 4): ScratchPoint[] {
  if (!current || points.length <= 1) return [];
  const earlier = points.filter((p) => p.rounds < current.rounds);
  if (!earlier.length) return [];
  if (earlier.length <= max) return earlier;
  const targets = [0, 2, 5, 10];
  const chosen: ScratchPoint[] = [];
  for (const t of targets) {
    let best = earlier[0];
    let dist = Math.abs(best.s - t);
    for (const p of earlier) {
      const d = Math.abs(p.s - t);
      if (d < dist) {
        best = p;
        dist = d;
      }
    }
    if (!chosen.some((x) => x.rounds === best.rounds)) chosen.push(best);
  }
  return chosen.length ? chosen : earlier.slice(0, max);
}

/** Immediate browser-side check for pasted/chosen own text. */
export function ownTextProblem(text: string, minChars: number, maxChars: number): string | null {
  const n = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n").trim().length;
  if (n === 0) return null;
  if (n < minChars) {
    return `Too short (${n.toLocaleString("en-US")} characters). Use at least ${minChars.toLocaleString("en-US")} characters.`;
  }
  if (n > maxChars) {
    return `Too long (${n.toLocaleString("en-US")} characters). Use at most ${maxChars.toLocaleString("en-US")} characters.`;
  }
  return null;
}

export function canStartOwnText(text: string, minChars: number, maxChars: number): boolean {
  const n = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n").trim().length;
  return n >= minChars && n <= maxChars;
}

/** True only once for each newly finished trained model. Never switches again after going back. */
export function shouldAutoUse(run: ScratchRun | null, autoUsedIds: ReadonlySet<string>): boolean {
  if (!run || run.status !== "finished" || !run.model_id) return false;
  if (run.used) return false;
  return !autoUsedIds.has(run.model_id);
}

export function sizeNote(id: ScratchSizeId): string {
  if (id === "medium") return ". Learned most in our one-minute test";
  if (id === "large") return ". Needs more time";
  return "";
}

/** Turn API errors into plain wording without internal words. */
export function plainScratchError(err: unknown, fallback: string): string {
  const raw = err instanceof Error ? err.message : typeof err === "string" ? err : "";
  const msg = raw.trim();
  if (!msg) return fallback;
  if (/revision|session|swap/i.test(msg)) return fallback;
  return msg;
}

export function splitStart(fullText: string, start: string): { head: string; tail: string } {
  const cleanFull = cleanOutputText(fullText);
  if (start && cleanFull.startsWith(start)) {
    return { head: start, tail: cleanFull.slice(start.length) };
  }
  return { head: "", tail: cleanFull };
}

type ScratchUiStore = {
  textId: TextChoice;
  ownText: string;
  sizeId: ScratchSizeId;
  choosing: boolean;
  knownRunId: string | null;
  knownRunHadModel: boolean;
  runGone: boolean;
  autoUsedIds: string[];
  tryStart: string;
  tryOutput: WriteResult | null;
  autoWroteForModel: string | null;
  markAutoUsed: (modelId: string) => void;
};

export const useScratch = create<ScratchUiStore>((set) => ({
  textId: "grimm",
  ownText: "",
  sizeId: "medium",
  choosing: false,
  knownRunId: null,
  knownRunHadModel: false,
  runGone: false,
  autoUsedIds: [],
  tryStart: "The king said",
  tryOutput: null,
  autoWroteForModel: null,
  markAutoUsed: (modelId) =>
    set((s) => (s.autoUsedIds.includes(modelId) ? s : { autoUsedIds: [...s.autoUsedIds, modelId] })),
}));
