import { createContext, useContext, useEffect, useMemo, useRef, useState } from "react";
import { api, staleDetail, type Enc } from "../../api";
import { useLab } from "../../store";
import { defaultLayerSlot } from "../glass/moments";
import { followSlot } from "../layerOrder";
import { joined } from "../glass/way";
import type { FlowData, FlowToken, LocalSamplerCfg, SamplerPreview } from "../samplerPreview";

export type Guess = { id: number; text: string; p: number };
export type NormInfo = {
  enabled: boolean; kind: string; rms: number;
  eps?: number; mean?: number; var?: number;
  before: number; after: number;
  strip_before: number[]; strip_after: number[];
  sample_before: number[]; sample_after: number[];
  sample_gain?: number[] | null;
  sample_bias?: number[] | null;
};
export type KeyRow = {
  i: number; text: string; position: number; allowed: boolean;
  dot: number; score: number; w: number; v_norm: number; gives: number;
};
export type Neuron = { n: number; act: number; gate: number | null; opened: number | null; up: number | null; promotes: string[] };

/** GET /api/flow/inside: one layer opened up, at the token whose successor is being predicted. */
export type InsideData = {
  biases?: string[];
  empty?: boolean;
  slot: number; layer: number; n_slots: number; pos: number; head: number;
  dims: { d_model: number; heads: number; kv_heads: number; head_dim: number };
  norm1: NormInfo;
  query: {
    q: number[]; q_norm: number; scale: number; window: number | null; keys: KeyRow[];
    best_key: number[]; best_value: number[]; own_key: number[]; own_value: number[];
    mixed: number[]; mixed_norm: number;
    /** The tokens that give most, each one's part, and all the others as one last part. They add up to `mixed`. */
    blend: { rows: { i: number; part: number[] }[]; rest: number[]; rest_n: number; rest_w: number };
    /** What the head really handed on, and the edits that act on it for the last token. */
    used: number[]; used_norm: number;
    edits: { where: "scores" | "shares" | "result"; type: string; mode: string | null; id: number | null }[];
  };
  mask: { causal: boolean; window: number | null; hidden: number[] };
  rope: {
    enabled: boolean; position: number; n_pairs?: number;
    /** Turn of each pair for one place, in radians, fastest first. */
    speeds?: number[]; theta?: number; scale?: number;
    pairs?: { pair: number; angle: number; per_token: number; before: [number, number]; after: [number, number] }[];
  };
  heads: { head: number; kv_head: number; top: { i: number; text: string; w: number }; self_w: number; out_norm: number | null }[];
  /** Every head's shares for the last token, heads × tokens. */
  heads_rows: Enc;
  output: {
    /** The heads' results side by side, before the output table; each is averaged down to a few bars. */
    joined: number[][]; joined_norms: number[]; norm: number; strip: number[]; bias_norm: number | null;
    /** `toward` is how far a head pushes along the finished update; these add up to its size. */
    parts: { head: number; strip: number[]; norm: number; toward: number }[] | null;
  };
  mlp: {
    kind: "gated" | "plain" | "other"; norm: NormInfo; width?: number; activation?: string; peak?: number;
    busy?: number; open?: number | null; bars?: number[]; neurons?: Neuron[]; matches?: boolean | null;
    /** Only for a mixture of experts. */
    experts?: number; top_k?: number;
  };
  stream: {
    pre: { norm: number; strip: number[]; top: Guess[] };
    attn: { norm: number; strip: number[]; cos?: number | null; angle_deg?: number | null };
    mid: { norm: number; strip: number[]; top: Guess[] };
    mlp: { norm: number; strip: number[]; cos?: number | null; angle_deg?: number | null };
    post: { norm: number; strip: number[]; top: Guess[] };
    sample: number[][];
  };
  checks: { attention: boolean; mix: boolean; heads_sum: boolean | null };
};

/** GET /api/flow/match: one token's three lists in one head, and the products behind its score. */
export type MatchData = {
  empty?: boolean; slot: number; layer: number; head: number; i: number; text: string;
  query: number[]; key: number[]; value: number[]; own_query: number[];
  products: number[]; dot: number; score: number; w: number;
};

/** One neuron's numbers for the last token. `gate` is what goes into the curve: in a plain MLP that is the widened number itself. */
export type NeuronRow = {
  n: number; act: number; gate: number; opened: number; up: number | null;
  /** Size of the list it writes, and how much of that points along the finished answer. */
  size: number; toward: number;
};
/** GET /api/flow/mlp: every neuron of one layer for the last token, and one neuron followed all the way through. */
export type MlpData = { slot: number; layer: number; pos: number; kind: "other" } | {
  slot: number; layer: number; pos: number; kind: "gated" | "plain";
  width: number; activation: string; d_model: number; peak: number; busy: number; open: number;
  acts: Enc; into: Enc; content: Enc | null;
  input: { list: Enc; strip: number[]; norm: number };
  top: (NeuronRow & { words: string[] })[];
  neuron: NeuronRow & {
    rank: number; size_rank: number; column: number;
    into_row: Enc; into_bias: number; content_row: Enc | null; content_bias: number;
    towards: string[]; away: string[]; over_text: number[];
  };
  writers: (NeuronRow & { strip: number[] })[];
  others: { n: number; size: number; toward: number; strip: number[] };
  bias: { size: number; toward: number; strip: number[] } | null;
  answer: { strip: number[]; norm: number };
  tokens: { bars: Enc; busy: number[] };
  checks: { product: boolean; answer: boolean; added: boolean };
};
export type OpenMlp = Exclude<MlpData, { kind: "other" }>;

/** GET /api/flow/token: one row of the embedding table, asked for by a place in the text or by any token id (`i` is null then). */
export type TokenData = {
  empty?: boolean; i: number | null; id: number; text: string; bytes: number[]; norm: number; sample: number[];
  dim: number; vocab: number; strip: number[]; neighbors: { id: number; text: string; sim: number; dot: number; norm: number }[];
};

/** GET /api/flow/out: the final norm, and one word's score added up from the finished list. */
export type OutData = {
  fresh: boolean;
  empty?: boolean; pos: number;
  /** The last few columns as they leave the final layer; `first` is the place of the first one. */
  columns: { first: number; values: number[][] };
  norm: NormInfo;
  score: {
    id: number; text: string; logit: number; p: number; rank: number;
    list: Enc; row: Enc; products: Enc; scale: number; bias: number | null; row_norm: number;
    sum: number; matches: boolean;
  };
  spread: { bins: number[]; lo: number; hi: number; mean: number; count: number };
  tied: boolean;
};
/** GET /api/cache, as far as the Flow page needs it. */
export type CacheData = { slots: { ghost: boolean; stale: boolean }[]; bytes?: number; k_norm: Enc | null };

/** One step of byte-pair encoding: the pieces so far, and the pair that was just joined. Pieces are written byte by byte. */
export type MergeStep = { parts: string[]; merged: [string, string] | null; rank: number | null };
/** GET /api/flow/word: the word a token was cut from. See `Tok.word_around` for `scope` and `made`. */
export type WordData = {
  empty?: boolean; i: number; from: number; to: number; word: string; special: boolean;
  scope: "word" | "piece"; made: boolean; steps: MergeStep[] | null; n_merges: number;
};
/** POST /api/bpe: any text, cut the same way. */
export type BpeData = { words: { word: string; steps: MergeStep[]; ids: (number | null)[] }[]; n_merges: number };

/** What kind of model is loaded, as far as the explanations depend on it. */
export type ModelTraits = {
  heads: number; kvHeads: number; gated: boolean; activation: string;
  /** Places are marked by turning queries and keys, or by a learned list added at the start. */
  rope: boolean; learnedPlaces: boolean;
  norm: "RMSNorm" | "LayerNorm"; tied: boolean;
};
export function traitsOf(arch: Record<string, any> | undefined, d: InsideData | null): ModelTraits {
  const heads = Number(arch?.n_heads ?? d?.dims.heads ?? 1);
  return {
    heads, kvHeads: Number(arch?.n_kv_heads ?? d?.dims.kv_heads ?? heads),
    gated: Boolean(arch?.supports_gate ?? (d ? d.mlp.kind === "gated" : true)), activation: String(d?.mlp.activation ?? arch?.activation ?? "silu"),
    rope: arch?.supports_rope !== false, learnedPlaces: arch?.position_scheme === "learned_absolute_table",
    norm: (d?.norm1.kind ?? arch?.norm_kind) === "layernorm" ? "LayerNorm" : "RMSNorm", tied: arch?.tied_embeddings !== false,
  };
}
/** How many places a model with a learned list of places has. No token can stand beyond the last one. */
export function placesOf(arch: Record<string, any> | undefined): number | null {
  if (arch?.position_scheme !== "learned_absolute_table") return null;
  const n = Number(arch.position_table_rows ?? arch.effective_context_limit ?? arch.max_position_embeddings);
  return n > 0 ? n : null;
}

export type Journey = {
  flow: FlowData;
  preview: SamplerPreview;
  cfg: LocalSamplerCfg;
  inside: InsideData | null;
  /** True while `inside` still shows the head that was followed before. */
  waiting: boolean;
  /** Set when that takes long enough to notice: whose numbers are shown, and which head is on its way. */
  late: { from: number; to: number } | null;
  token: TokenData | null;
  detailError: string | null;
  slot: number;
  setSlot: (n: number) => void;
  head: number | null;
  setHead: (n: number | null) => void;
  /** The neuron being followed in this layer, or null for the strongest one. Another layer has other neurons, so it starts afresh there. */
  neuron: number | null;
  setNeuron: (n: number, slot?: number) => void;
  /** Token id of the candidate being followed on the way out, or null for the favourite. Another text has other candidates. */
  word: number | null;
  setWord: (id: number) => void;
  tokIdx: number;
  setTokIdx: (n: number) => void;
  /** True while an un-run edit makes new details inconsistent with the page. */
  locked: boolean;
  dim: number;
  vocab: number;
  nLayers: number;
  last: FlowToken;
  turns: Turn[] | null;
  written: number;
  model: ModelTraits;
  /** The number of places when all are taken, so that no token can be added. */
  full: number | null;
  /** The reader’s settings carry on past the end marker. */
  ignoreEnd: boolean;
};

const Ctx = createContext<Journey | null>(null);
export const JourneyProvider = Ctx.Provider;
export function useJourney(): Journey {
  const j = useContext(Ctx);
  if (!j) throw new Error("useJourney must be used inside JourneyProvider");
  return j;
}

export type Turn = { role: string; content: string; closed: boolean; from: number; to: number };

/** Split the context into chat turns using its own marker tokens. Null when it has none. */
export function parseTurns(tokens: { text: string; piece?: string }[]): Turn[] | null {
  const turns: Turn[] = [];
  let cur: { from: number; body: { text: string; piece?: string }[] } | null = null;
  const push = (closed: boolean, to: number) => {
    if (!cur) return;
    const body = joined(cur.body), nl = body.indexOf("\n");
    turns.push({
      role: nl < 0 ? body : body.slice(0, nl),
      content: nl < 0 ? "" : body.slice(nl + 1),
      closed, from: cur.from, to,
    });
    cur = null;
  };
  tokens.forEach((t, i) => {
    if (t.text === "<|im_start|>") {
      push(false, i - 1);
      cur = { from: i, body: [] };
    } else if (t.text === "<|im_end|>") push(true, i);
    else if (cur) cur.body.push(t);
  });
  push(false, tokens.length - 1);
  return turns.length ? turns : null;
}

/** A word worth looking at first: the last ordinary word, not a marker, role name or line break. */
export function defaultToken(flow: FlowData, turns: Turn[] | null): number {
  const turn = turns ? [...turns].reverse().find((t) => t.content.trim()) : null;
  const lo = turn ? turn.from + 2 : 0;
  const hi = turn ? turn.to : flow.tokens.length - 1;
  for (let i = hi; i >= lo; i--) {
    const t = flow.tokens[i];
    if (t && !t.special && /^\s?\p{L}{3,}$/u.test(t.text)) return i;
  }
  return flow.pos;
}

/** Where the chosen token is now: the same token, or the one put in its place. Null when the text is another one. */
export function findPicked(tokens: { uid?: number }[], picked: { i: number; uid?: number; before?: number } | null): number | null {
  if (!picked) return null;
  if (picked.uid === undefined) return picked.i < tokens.length ? picked.i : null;
  const same = tokens.findIndex((t) => t.uid === picked.uid);
  if (same >= 0) return same;
  return picked.i > 0 && picked.i < tokens.length && picked.before !== undefined && tokens[picked.i - 1].uid === picked.before ? picked.i : null;
}

/** Whether an answer was worked out from exactly this text. */
export const sameText = (a: { id: number }[], b: { id: number }[] | undefined) =>
  b !== undefined && a.length === b.length && a.every((t, i) => t.id === b[i].id);

export function matchesFlow(flow: FlowData, state: import("../../store").LabState | null, workspace: string | null, model: number) {
  const v = flow.version;
  return v.workspace_id === workspace && v.model_revision === model && v.revision === state?.revision &&
    sameText(flow.empty ? [] : flow.tokens, state?.tokens);
}

/** What was loaded, with the answer and the layer it was asked for. */
type Loaded<T> = { flow: FlowData; slot: number; data: T };
/** Details are only shown beside the answer and the layer they belong to. */
export const detailFor = <T,>(got: Loaded<T> | null, flow: FlowData | null, slot: number): T | null =>
  got && got.flow === flow && got.slot === slot ? got.data : null;

export const visibleInside = (loaded: InsideData | null, waiting: boolean, failed: boolean) =>
  waiting && failed ? null : loaded;

/** Loads the two detail payloads that go with the current flow and keeps the pickers in step. */
export function useJourneyData(
  flow: FlowData | null, preview: SamplerPreview | null, cfg: LocalSamplerCfg, locked: boolean,
): Journey | null {
  const arch = useLab((s) => s.info?.arch);
  const stateTokens = useLab((s) => s.state?.tokens);
  const ignoreEnd = useLab((s) => Boolean(s.state?.sampler?.ignore_eos));
  const ready = flow && !flow.empty ? flow : null;
  const [pickedSlot, setSlotRaw] = useState<number | null>(null);
  const [head, setHead] = useState<number | null>(null);
  const [followed, setFollowed] = useState<{ slot: number; n: number } | null>(null);
  const [candidate, setCandidate] = useState<{ id: number; at: string } | null>(null);
  // The chosen token is remembered by who it is, not only by its place: another text has another word there.
  const [picked, setPicked] = useState<{ i: number; uid?: number; before?: number } | null>(null);
  const [gotInside, setInside] = useState<Loaded<InsideData> | null>(null);
  const [gotToken, setToken] = useState<Loaded<TokenData> | null>(null);
  const [failed, setFailed] = useState<{ flow: FlowData; text: string } | null>(null);
  const insideSeq = useRef(0);
  const tokenSeq = useRef(0);

  const nSlots = ready ? ready.layers.length - 1 : 0;
  const layer = useLab((s) => s.flowState.selLayerNum);
  const time = useLab((s) => s.flowState.selLayerTime);
  const fallback = pickedSlot ?? defaultLayerSlot(nSlots);
  const useSlot = ready && layer !== null && layer >= 0
    ? followSlot(ready.layers, layer, time, fallback)
    : Math.max(0, Math.min(fallback, Math.max(0, nSlots - 1)));
  const loaded = detailFor(gotInside, ready, useSlot);
  const detailError = failed && failed.flow === ready ? failed.text : null;
  const knownHeads = Number(arch?.n_heads ?? loaded?.dims.heads ?? 0);
  const useHead = head === null ? null : knownHeads > 0 ? Math.min(head, knownHeads - 1) : head;
  const width = Number(arch?.d_ff ?? 0);
  const neuron = followed && followed.slot === useSlot && !(width > 0 && followed.n >= width) ? followed.n : null;
  const turns = useMemo(() => (ready ? parseTurns(ready.tokens) : null), [ready]);
  const tokIdx = useMemo(() => (ready ? findPicked(ready.tokens, picked) ?? defaultToken(ready, turns) : 0), [ready, picked, turns]);
  // Candidates belong to one place in one text, so a new word at the end starts afresh with its favourite.
  const place = ready ? `${ready.tokens.length}:${ready.tokens[ready.pos]?.uid ?? ready.tokens[ready.pos]?.id}` : "";
  // A link can carry any number; one outside the dictionary is no word.
  const word = candidate && candidate.at === place && candidate.id < (arch?.vocab ?? 49152) ? candidate.id : null;
  const setTokIdx = (i: number) => setPicked({ i, uid: ready?.tokens[i]?.uid, before: ready?.tokens[i - 1]?.uid });

  useEffect(() => {
    if (!ready || locked || nSlots < 1) return;
    const my = ++insideSeq.current;
    api.get<InsideData>("/flow/inside", { slot: useSlot, ...(useHead === null ? {} : { head: useHead }) }, { version: ready.version })
      .then((d) => {
        if (my !== insideSeq.current) return;
        setInside(d.empty ? null : { flow: ready, slot: useSlot, data: d });
        setFailed(null);
      })
      .catch((e) => my === insideSeq.current && !staleDetail(e) && setFailed({ flow: ready, text: String(e.message || e) }));
  }, [ready, useSlot, useHead, locked, nSlots]);

  useEffect(() => {
    if (!ready || locked) return;
    const my = ++tokenSeq.current;
    api.get<TokenData>("/flow/token", { i: tokIdx }, { version: ready.version })
      .then((d) => { if (my === tokenSeq.current) setToken(d.empty ? null : { flow: ready, slot: 0, data: d }); })
      .catch((e) => my === tokenSeq.current && !staleDetail(e) && setFailed({ flow: ready, text: String(e.message || e) }));
  }, [ready, tokIdx, locked]);

  const [slow, setSlow] = useState(false);
  const changing = !locked && useHead !== null && loaded !== null && loaded.head !== useHead;
  useEffect(() => {
    setSlow(false);
    if (!changing) return;
    const timer = window.setTimeout(() => setSlow(true), 300);
    return () => window.clearTimeout(timer);
  }, [changing, useHead, loaded]);

  if (!ready || !preview) return null;
  const places = placesOf(arch);
  const rawLimit = Number(arch?.effective_context_limit ?? arch?.max_position_embeddings ?? 0);
  const limit = places ?? (Number.isFinite(rawLimit) && rawLimit > 0 ? rawLimit : null);
  // While another head of the same layer is on its way, the numbers of the one before stay, marked as waiting. They
  // carry their own head number, so the pickers and the page keep their shape. A failed request shows its message instead.
  const waiting = changing && !detailError;
  return {
    flow: ready, preview, cfg, inside: visibleInside(loaded, changing, !!detailError), waiting,
    // Named on the page when it takes long enough to notice. Taking the page away would lose the reader’s place in it.
    late: waiting && slow ? { from: loaded!.head, to: useHead! } : null,
    token: detailFor(gotToken, ready, 0), detailError, locked,
    slot: useSlot,
    setSlot: setSlotRaw,
    head: useHead,
    setHead,
    neuron, setNeuron: (n, slot = useSlot) => setFollowed({ slot, n }),
    word, setWord: (id) => setCandidate({ id, at: place }),
    tokIdx, setTokIdx,
    dim: arch?.d_model ?? 576, vocab: arch?.vocab ?? 49152, nLayers: nSlots,
    last: ready.tokens[ready.pos], turns,
    written: (stateTokens ?? []).filter((t) => t.src === "gen").length,
    model: traitsOf(arch, loaded), full: limit !== null && ready.tokens.length >= limit ? limit : null, ignoreEnd,
  };
}
