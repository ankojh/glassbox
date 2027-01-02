import { useMemo, type ComponentType, type ReactNode } from "react";
import { decode } from "../../api";
import { useLab } from "../../store";
import { layerName } from "../layerOrder";
import { useDetail } from "../glass/attnShared";
import { answerOf, isPart, piecesOf, type Answer, type Looks, type Piece } from "../glass/moments";
import { isBreak, quotedWord } from "../glass/partShared";
import type { FlowActs } from "../glass/outShared";
import type { PartId } from "../glass/parts";
import type { InsideData, Journey, KeyRow, MatchData, OpenMlp, MlpData, OutData } from "../journey/data";
import { visible } from "../journey/parts";
import { saysSomething, rowsOf, stepsFor, placeIn, type StepId, type Has, type Opened, type WalkStep } from "./plan";

/** GET /api/flow/walk */
export type AttnWalk = {
  empty?: boolean; slot: number; layer: number; head: number; pos: number;
  levels: { before: number[]; after: number[] };
  alike: number[]; query: number[]; notes: number[];
  made: { n: number; parts: { i: number; x: number; w: number; product: number }[]; rest: number; rest_n: number; bias: number; total: number; matches: boolean } | null;
  unplaced: number[] | null;
  reach: { size: number; keys: [number, number, number][] };
  arrows: { size: number; tokens: number[]; parts: [number, number, number][] };
};
/** GET /api/flow/space */
export type SpaceData = {
  empty?: boolean; i: number; id: number; text: string; kept: number;
  points: { id: number; text: string; group: number; own: boolean; at: [number, number, number]; alike: number }[];
  near: { id: number; text: string; alike: number }[]; beside: { id: number; text: string; alike: number }[];
};

export type StepView = {
  /** Short plain name shown first in the step list (falls back to `term`). */
  plain?: (W: Walk) => string;
  term: (W: Walk) => string;
  head: (W: Walk) => [string, ReactNode];
  why: (W: Walk) => ReactNode;
  what: (W: Walk) => ReactNode;
  /** Names a control that holds “why” and “what”, for a step whose picture says enough at first. */
  fold?: string;
  /** Next stands right after the picture and every fold below it. StepFrame.tsx says how to write such a step. */
  lead?: boolean;
  next: (W: Walk) => string;
  value?: (W: Walk) => string | null;
  picture: ComponentType<{ W: Walk }>;
  exact?: (W: Walk) => ReactNode;
};
export type Views = Partial<Record<StepId, StepView>>;

export type Controls = {
  acts: FlowActs; prompt: string; write: (text: string) => void; openPart: (part: PartId) => void;
  openLayer: (slot: number, head: number) => void; resetLayer: () => void; custom: boolean;
  sel: number | null; setSel: (i: number) => void; picks: number[]; togglePick: (i: number) => void;
};

export type Row = { i: number; name: string; label: string; asks: boolean };

/** Everything the steps can say something about. Details of a chapter are null until they arrive. */
export type MlpStatus = "loading" | "ready" | "unavailable";

type RawMlp = MlpData | { empty: true; slot?: number; kind?: "other" };

export type Walk = Omit<Controls, "sel"> & {
  step: WalkStep;
  j: Journey; has: Has; steps: WalkStep[];
  pieces: Piece[]; looks: Looks; opened: Opened;
  T: number; pos: number; layers: number; dim: number; vocab: number;
  /** Effective context length limit (learned table or arch effective_context_limit / max_position_embeddings). */
  contextLimit?: number | null;
  /** The asking token: always the last one. `me` is its quoted name; `last` is the reader-friendly phrase. */
  me: string;
  last: string;
  lastIsBreak: boolean;
  /** Names of the opened layer and head. */
  layer: string; lastLayer: string;
  ins: InsideData | null; more: AttnWalk | null; error: string | null;
  /** What the opened head looks at hardest, and the other token most like the asking one. */
  best: KeyRow | null; bestName: string; twin: number | null;
  rows: Row[]; name: (i: number) => string;
  /** The word being looked at in the pictures, which the reader can change. */
  sel: number; match: MatchData | null;
  space: SpaceData | null; mlp: OpenMlp | null; mlpStatus: MlpStatus; out: OutData | null;
  answer: Answer;
};

export function ordinal(n: number): string {
  const mod100 = n % 100;
  if (mod100 >= 11 && mod100 <= 13) return `${n}th`;
  return `${n}${["th", "st", "nd", "rd"][n % 10] ?? "th"}`;
}

/** Reader-friendly phrase for the token that guesses next: never puts a raw “↵” in titles or buttons. */
export function lastTokenPhrase(text: string, special = false): string {
  if (isBreak(text) || isPart(text) || special) return "the last token";
  if (/^ +$/.test(text)) return text.length === 1 ? "the last token (a space)" : `the last token (${text.length} spaces)`;
  return `the last token (${quotedWord(text)})`;
}

/** One short line explaining 0-based layer numbering for the currently loaded model. */
export function layerZeroText(W: Pick<Walk, "layer" | "layers" | "opened">): string {
  if (W.layers <= 1) return "Counting starts at 0, so layer 0 is the only layer.";
  return `Counting starts at 0, so layer ${W.layer} is the ${ordinal(W.opened.slot + 1)} of ${W.layers}.`;
}

export function useSketch(j: Journey) {
  const arch = useLab((s) => s.info?.arch) as Record<string, any> | undefined;
  const { pieces } = useMemo(() => piecesOf(j.flow, j.turns, false, visible), [j.flow, j.turns]);
  const looks = useMemo<Looks>(() => {
    const d = decode(j.flow.looks?.w), T = j.flow.tokens.length;
    return { at: (s, i) => d?.data[s * T + i] ?? 0, head: (s, i) => (d ? j.flow.looks?.head[s]?.[i] ?? null : null) };
  }, [j.flow]);
  return { arch, pieces, looks };
}

export function useWalk(j: Journey, opened: Opened, requested: StepId, sketch: ReturnType<typeof useSketch>, reader: Controls): Walk {
  const { arch, pieces, looks } = sketch;
  const { flow } = j, T = flow.tokens.length, pos = flow.pos;
  const attention = Boolean(flow.looks && flow.looks.heads);
  const ins = j.inside && j.inside.slot === opened.slot && j.inside.head === opened.head ? j.inside : null;
  const on = attention && !j.locked;
  // Prefer per-layer info where present; only fall back to arch before `ins` arrives.
  const layerHasNeurons = ins ? ins.mlp.kind !== "other" : !(Number(arch?.moe_num_experts ?? 0) > 0);
  const info = useLab((s) => s.info);
  const baseHas: Has = {
    chat: Boolean(j.turns), several: T > 1, rope: j.model.rope && ins?.rope.enabled !== false, learnedPlaces: j.model.learnedPlaces,
    norm: ins?.norm1.enabled !== false, causal: ins?.mask.causal !== false, attention,
    neurons: layerHasNeurons,
    below: opened.slot > 0, heads: j.model.heads > 1,
    byteOnly: Boolean(info?.tokenizer?.byte_only),
  };
  const baseSteps = stepsFor(baseHas);
  const baseChapter = baseSteps[placeIn(baseSteps, requested)].ch;
  const far = baseChapter === "look" || baseChapter === "think";
  const { data: more, error: moreError } = useDetail<AttnWalk>("/flow/walk", { slot: opened.slot, head: opened.head }, on && far);
  const name = (i: number) => quotedWord(flow.tokens[i]?.text ?? "");

  const best = useMemo(() => (ins?.query.keys.length ? ins.query.keys.reduce((a, b) => (b.w > a.w ? b : a)) : null), [ins]);
  const twin = useMemo(() => {
    if (!more || more.empty || T < 2) return null;
    let t = -1;
    more.alike.forEach((v, i) => { if (i !== pos && (t < 0 || v > more.alike[t])) t = i; });
    return t;
  }, [more, T, pos]);
  // The same words in every picture of the chapter. Those that are only found out later must not make the list jump.
  const rows = useMemo<Row[]>(() => {
    const also = [opened.i, ...(best ? [best.i] : []), ...(twin !== null && baseChapter === "look" ? [twin] : [])];
    return rowsOf(pos, pieces, (i) => looks.at(opened.slot, i), also).map((i) => ({ i, name: quotedWord(flow.tokens[i].text), label: visible(flow.tokens[i].text.replace(/^ (?=\S)/, "")), asks: i === pos }));
  }, [flow, pieces, looks, opened.slot, opened.i, best, twin, pos, baseChapter]);

  const usable = (i: number | null): i is number => i !== null && i >= 0 && i < T;
  const sel = usable(reader.sel) ? reader.sel : best?.i ?? opened.i;
  const { data: match, error: matchError } = useDetail<MatchData>("/flow/match", { slot: opened.slot, head: opened.head, i: sel }, on && baseChapter === "look");
  // Gate /flow/mlp until matching `ins` has arrived and confirms this layer is not "other".
  const mlpAllowed = on && baseChapter === "think" && Boolean(ins) && ins!.mlp.kind !== "other";
  const { data: mlpRaw, error: mlpError } = useDetail<RawMlp>("/flow/mlp", { slot: opened.slot }, mlpAllowed);
  const mlpMatch = mlpRaw && (("empty" in mlpRaw && mlpRaw.empty) || mlpRaw.slot === opened.slot) ? mlpRaw : null;
  const mlpUnavailableFromApi = Boolean(
    mlpAllowed && mlpMatch && (("empty" in mlpMatch && mlpMatch.empty) || mlpMatch.kind === "other"),
  );
  const mlp: OpenMlp | null =
    mlpAllowed && mlpMatch && !("empty" in mlpMatch) && mlpMatch.kind !== "other"
      ? mlpMatch
      : null;
  const has: Has = mlpUnavailableFromApi ? { ...baseHas, neurons: false } : baseHas;
  const key = JSON.stringify(has);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const steps = useMemo(() => stepsFor(has), [key]);
  const step = steps[placeIn(steps, requested)];
  const chapter = step.ch;
  const mlpStatus: MlpStatus =
    ins && ins.mlp.kind === "other"
      ? "unavailable"
      : mlpUnavailableFromApi
        ? "unavailable"
        : !on || chapter !== "think"
          ? "unavailable"
          : !ins
            ? "loading"
            : mlp
              ? "ready"
              : mlpError
                ? "unavailable"
                : "loading";
  const { data: out, error: outError } = useDetail<OutData>("/flow/out", {}, chapter === "choose" && !j.locked);
  const words = pieces.filter((p) => p.i !== j.tokIdx && !p.special && saysSomething(p.label)).slice(-4).map((p) => p.i);
  const { data: space, error: spaceError } = useDetail<SpaceData>("/flow/space", { i: j.tokIdx, ...(words.length ? { also: words.join(",") } : {}) }, chapter === "numbers" && !j.locked);

  const rawLimit = Number(arch?.effective_context_limit ?? arch?.max_position_embeddings ?? 0);
  const contextLimit = j.full ?? (Number.isFinite(rawLimit) && rawLimit > 0 ? rawLimit : null);
  const lastTok = flow.tokens[pos];
  const last = lastTok.text;
  return {
    ...reader, j, has, steps, step, pieces, looks, opened, T, pos, layers: j.nLayers, dim: j.dim, vocab: j.vocab, contextLimit,
    me: quotedWord(last),
    last: lastTokenPhrase(last, lastTok.special),
    lastIsBreak: isBreak(last),
    layer: layerName(flow.layers, opened.slot), lastLayer: layerName(flow.layers, j.nLayers - 1),
    ins, more: far && !more?.empty ? more : null,
    error: j.detailError ?? (far && !more ? moreError : null) ?? (chapter === "look" && !match ? matchError : null)
      ?? (chapter === "numbers" && !space ? spaceError : null) ?? (mlpAllowed && !mlpMatch ? mlpError : null)
      ?? (chapter === "choose" && !out ? outError : null),
    best, bestName: best ? name(best.i) : name(opened.i), twin, rows, name,
    sel, match: match?.empty ? null : match,
    space: space?.empty ? null : space, mlp, mlpStatus, out: out?.empty ? null : out, answer: answerOf(j),
  };
}
