import type { Journey } from "../journey/data";
import { chance, type FlowData, type LocalSamplerCfg, type SamplerPreview, type SamplerStage } from "../samplerPreview";
import { contentStart } from "./moments";
import { joined } from "./way";

/* What the pages from the last layer to the next word work out. No drawing here. */

/** "Keep going" on this page pauses by itself after this many tokens. */
export const PLAY_LIMIT = 40;
/** Settings that leave the model's own chances as they are. */
export const OWN_CHANCES: LocalSamplerCfg = { mode: "sample", temperature: 1, top_k: 0, top_p: 1, min_p: 0 };
export const isLoose = (c: LocalSamplerCfg) =>
  c.mode === "sample" && c.temperature === 1 && c.top_k === 0 && c.top_p >= 1 && c.min_p <= 0;

export type Candidate = { id: number; text: string; p: number; logit: number; rank: number };
/** A word among the next ones, as the model itself scored it. Null when it is too far down the list to be sent. */
export function candidateOf(flow: FlowData, id: number): Candidate | null {
  const n = flow.logits.ids.indexOf(id), best = flow.top[0];
  if (n >= 0 && best) {
    const row = flow.top.find((t) => t.id === id), logit = flow.logits.values[n];
    return { id, text: row?.text ?? flow.logits.texts?.[n] ?? `#${id}`, p: row?.p ?? best.p * Math.exp(logit - best.logit), logit, rank: n + 1 };
  }
  return flow.end?.id === id ? { ...flow.end } : null;
}

/** The words offered in the picker: the best ones, the one that was picked, and the end marker. */
export function candidates(flow: FlowData, also: (number | null | undefined)[], n = 12): Candidate[] {
  const ids = [...flow.top.slice(0, n).map((t) => t.id), flow.end?.id, ...also];
  return [...new Set(ids)].flatMap((id) => (id == null ? [] : candidateOf(flow, id) ?? [])).sort((a, b) => a.rank - b.rank);
}

/** The sampler steps that are switched on, in the order they run. An estimate lists every step, so those are checked against the settings. */
export function stagesOn(p: SamplerPreview, cfg: LocalSamplerCfg): SamplerStage[] {
  if (p.usingServer) return p.stages;
  const on: Record<string, boolean> = { temperature: cfg.temperature !== 1, top_k: cfg.top_k > 0, top_p: cfg.top_p < 1, min_p: cfg.min_p > 0 };
  return p.stages.filter((s) => (s.stage in on ? !p.greedy && on[s.stage] : true));
}

/** Steps that change the order of the words, after which a word's own rank no longer says who is cut. */
const REORDER = ["bias", "repetition", "frequency", "no_repeat_ngram", "typical", "xtc"];
/** Where a word stands after a step: its chance, removed, further down, or uncertain (waiting on full vocabulary). */
export function standing(stage: SamplerStage, id: number, rank: number | null = null): number | "removed" | "further down" | "uncertain" {
  if (stage.uncertain) return "uncertain";
  const row = stage.top.find((r) => r.id === id);
  if (row) return row.p;
  if (stage.removedIds?.includes(id) || stage.alive <= stage.top.length) return "removed";
  // Steps that cut keep the best ones, so a word ranked below their number is gone.
  return rank !== null && rank > stage.alive ? "removed" : "further down";
}
/** A word at every step. `by` is the step that took it out, when that is certain. */
export function pathOf(stages: SamplerStage[], c: Candidate) {
  const rank = stages.some((s) => REORDER.includes(s.stage)) ? null : c.rank;
  const at = stages.map((s) => standing(s, c.id, rank));
  const k = at.indexOf("removed");
  return { at, out: k >= 0, by: k >= 0 && (rank !== null || k === 0 || at[k - 1] !== "further down") ? stages[k] : null };
}

/** Words a step took away, as far as they are known by name, and how many in all. */
export function lostIn(prev: SamplerStage | undefined, now: SamplerStage) {
  if (!prev) return { n: 0, names: [] as string[] };
  const names = now.removedText?.length ? now.removedText : prev.top.filter((r) => standing(now, r.id) === "removed").map((r) => r.text);
  return { n: Math.max(0, prev.alive - now.alive), names };
}

export type Slice = { id?: number; text: string; p: number; start: number; chosen: boolean };
/** One step's chances laid along a line. What is not listed by name becomes one last stretch. */
export function lineOf(stage: Pick<SamplerStage, "top">): Slice[] {
  const out: Slice[] = [];
  let at = 0;
  for (const r of stage.top) if (r.p > 0) { out.push({ ...r, start: at, chosen: false }); at += r.p; }
  if (at < 1 - 1e-4) out.push({ text: "other", p: 1 - at, start: at, chosen: false });
  return out;
}
/** The word at one point of the line. */
export const sliceAt = (slices: Slice[], u: number): Slice | undefined =>
  slices.find((s) => u >= s.start && u < s.start + s.p) ?? slices[slices.length - 1];

/** The stretch of the line to enlarge around a narrow slice, or null when it is wide enough to see. */
export function zoomOn(slice: Slice | undefined, wide = 0.12): [number, number] | null {
  if (!slice || slice.p >= wide || slice.p <= 0) return null;
  const w = Math.min(1, slice.p * 4), mid = slice.start + slice.p / 2;
  const from = Math.max(0, Math.min(1 - w, mid - w / 2));
  return [from, from + w];
}

/** Whether the reply is over: already closed, or about to be with this pick. Null while it goes on. */
export function endState(j: Pick<Journey, "flow" | "preview" | "turns" | "written"> & { ignoreEnd?: boolean }): "closed" | "about" | null {
  // The settings can say to carry on past the marker. Then it ends nothing.
  if (j.ignoreEnd) return null;
  if (j.flow.finished) return "closed";
  return stopTokens(j.flow).some(e => e.id === j.preview.chosen?.id) ? "about" : null;
}

export const stopTokens = (flow: FlowData) => flow.stops ?? (flow.end ? [flow.end] : []);
export const ownStopChance = (flow: FlowData) => stopTokens(flow).reduce((sum, e) => sum + e.p, 0);

/** Include each stop token once. While settings are changing a word outside the preview has only an upper bound. */
export function stopOdds(j: Pick<Journey, "flow" | "preview" | "cfg"> & { ignoreEnd?: boolean }) {
  const stops = stopTokens(j.flow);
  if (!stops.length) return null;
  const own = ownStopChance(j.flow);
  const is = (p: number, below = false) => ({ own, after: !below && chance(p) === chance(own) ? null : { p, below } });
  if (j.ignoreEnd) return is(0);
  if (j.preview.usingServer && j.flow.stop_after !== undefined) return is(j.flow.stop_after);
  if (j.preview.greedy) return j.preview.chosen ? is(stops.some(e => e.id === j.preview.chosen?.id) ? 1 : 0) : { own, after: null };
  const stages = stagesOn(j.preview, j.cfg), last = stages[stages.length - 1];
  if (stages.length < 2 || last.uncertain) return { own, after: null };
  let sum = 0, below = false;
  for (const e of stops) {
    const at = pathOf(stages, e).at[stages.length - 1];
    if (typeof at === "number") sum += at;
    else if (at !== "removed") {
      sum += Math.min(...last.top.map((r) => r.p));
      below = true;
    }
  }
  return Number.isFinite(sum) ? is(Math.min(1, sum), below) : { own, after: null };
}

/** The chance of stopping after the reader's settings, in words. Null when it is the same as the model's own. */
export function afterSettings(j: Parameters<typeof stopOdds>[0]): string | null {
  const a = stopOdds(j)?.after;
  return a ? `${a.below ? "less than " : ""}${a.p === 0 ? "0%" : chance(a.p)}` : null;
}

/** The text so far, for a reader: the last question and the reply up to here. Without turns it is one text. */
export function talkOf(j: Pick<Journey, "flow" | "turns">) {
  const { flow, turns } = j, last = turns?.[turns.length - 1];
  if (!turns || !last) return { asked: null, said: joined(flow.tokens) };
  const user = [...turns].reverse().find((t) => t.role !== "assistant" && t.role !== "system");
  if (last.role !== "assistant") return { asked: null, said: last.content };
  const to = last.to - (last.closed ? 1 : 0);
  return { asked: user?.content ?? null, said: joined(flow.tokens.slice(contentStart(flow, last), to + 1)) };
}

/** Bytes in everyday units. */
export function size(bytes: number): string {
  if (bytes === 1) return "1 byte";
  const units = ["bytes", "KB", "MB", "GB", "TB"];
  let n = bytes, u = 0;
  while (n >= 999.5 && u < units.length - 1) { n /= 1000; u++; }
  return `${u === 0 || n >= 100 ? Math.round(n) : Number(n.toFixed(1))} ${units[u]}`;
}

/**
 * The random choice that XTC makes before the draw, or null when the settings in use make none.
 * It is read from the server's record, so it holds for the run on the page.
 */
export function xtcChoice(j: { flow: Pick<FlowData, "sampler">; preview: Pick<SamplerPreview, "greedy"> }): { u: number; hit: boolean } | null {
  const x = j.preview.greedy ? null : j.flow.sampler?.uniform_draws?.find?.((d: any) => d.kind === "xtc");
  return x ? { u: Number(x.u), hit: Boolean(x.triggered) } : null;
}

/** Where chance comes in, for the settings in use. */
export function whereChance(j: Parameters<typeof xtcChoice>[0]): string {
  if (j.preview.greedy) return "Greedy mode is on, so nothing is left to chance: every step is arithmetic that comes out the same every time.";
  const x = xtcChoice(j);
  return x
    ? `With your settings chance decides twice. First comes XTC: a random number says whether the most obvious tokens are dropped, and this time it said ${x.hit ? "yes" : "no"}. Then comes this draw. Everything else is arithmetic that comes out the same every time.`
    : "This is the only step where chance decides. Everything before it is arithmetic that comes out the same every time.";
}
