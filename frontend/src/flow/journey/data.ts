import { createContext, useContext, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../../api";
import { useLab } from "../../store";
import type { FlowData, FlowToken, LocalSamplerCfg, SamplerPreview } from "../samplerPreview";

type Guess = { id: number; text: string; p: number };
type NormInfo = {
  enabled: boolean; kind: string; rms: number; before: number; after: number;
  strip_before: number[]; strip_after: number[]; sample_before: number[]; sample_after: number[];
};
export type KeyRow = {
  i: number; text: string; position: number; allowed: boolean;
  dot: number; score: number; w: number; v_norm: number; gives: number;
};
type Neuron = { n: number; act: number; gate: number | null; opened: number | null; up: number | null; promotes: string[] };

/** GET /api/flow/inside: one layer opened up, at the token whose successor is being predicted. */
export type InsideData = {
  empty?: boolean;
  slot: number; layer: number; n_slots: number; pos: number; head: number;
  dims: { d_model: number; heads: number; kv_heads: number; head_dim: number };
  norm1: NormInfo;
  query: {
    q: number[]; q_norm: number; scale: number; window: number | null; keys: KeyRow[];
    best_key: number[]; best_value: number[]; own_key: number[]; own_value: number[];
    mixed: number[]; mixed_norm: number;
  };
  rope: {
    enabled: boolean; position: number; n_pairs?: number;
    pairs?: { pair: number; angle: number; per_token: number; before: [number, number]; after: [number, number] }[];
  };
  heads: { head: number; kv_head: number; top: { i: number; text: string; w: number }; self_w: number; out_norm: number | null }[];
  mlp: {
    kind: "gated" | "plain" | "other"; norm: NormInfo; width?: number; activation?: string; peak?: number;
    busy?: number; open?: number | null; bars?: number[]; neurons?: Neuron[]; matches?: boolean | null;
  };
  stream: {
    pre: { norm: number; strip: number[]; top: Guess[] };
    attn: { norm: number; strip: number[] };
    mid: { norm: number; strip: number[]; top: Guess[] };
    mlp: { norm: number; strip: number[] };
    post: { norm: number; strip: number[]; top: Guess[] };
    sample: number[][];
  };
  checks: { attention: boolean; mix: boolean; heads_sum: boolean | null };
};

/** GET /api/flow/token: one context token up close. */
export type TokenData = {
  empty?: boolean; i: number; id: number; text: string; bytes: number[]; norm: number; sample: number[];
  dim: number; vocab: number; strip: number[]; neighbors: { id: number; text: string; sim: number }[];
};

export type Journey = {
  flow: FlowData;
  preview: SamplerPreview;
  cfg: LocalSamplerCfg;
  inside: InsideData | null;
  token: TokenData | null;
  detailError: string | null;
  slot: number;
  setSlot: (n: number) => void;
  setHead: (n: number) => void;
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
export function parseTurns(tokens: { text: string }[]): Turn[] | null {
  const turns: Turn[] = [];
  let cur: { from: number; body: string } | null = null;
  const push = (closed: boolean, to: number) => {
    if (!cur) return;
    const nl = cur.body.indexOf("\n");
    turns.push({
      role: nl < 0 ? cur.body : cur.body.slice(0, nl),
      content: nl < 0 ? "" : cur.body.slice(nl + 1),
      closed, from: cur.from, to,
    });
    cur = null;
  };
  tokens.forEach((t, i) => {
    if (t.text === "<|im_start|>") {
      push(false, i - 1);
      cur = { from: i, body: "" };
    } else if (t.text === "<|im_end|>") push(true, i);
    else if (cur) cur.body += t.text;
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

/** Loads the two detail payloads that go with the current flow and keeps the pickers in step. */
export function useJourneyData(
  flow: FlowData | null, preview: SamplerPreview | null, cfg: LocalSamplerCfg, locked: boolean,
): Journey | null {
  const arch = useLab((s) => s.info?.arch);
  const stateTokens = useLab((s) => s.state?.tokens);
  const ready = flow && !flow.empty ? flow : null;
  const [slot, setSlotRaw] = useState(0);
  const [head, setHead] = useState<number | null>(null);
  const [picked, setPicked] = useState<number | null>(null);
  const [inside, setInside] = useState<InsideData | null>(null);
  const [token, setToken] = useState<TokenData | null>(null);
  const [detailError, setError] = useState<string | null>(null);
  const insideSeq = useRef(0);
  const tokenSeq = useRef(0);

  const nSlots = ready ? ready.layers.length - 1 : 0;
  const useSlot = Math.min(slot, Math.max(0, nSlots - 1));
  const turns = useMemo(() => (ready ? parseTurns(ready.tokens) : null), [ready]);
  const tokIdx = !ready ? 0
    : picked !== null && picked < ready.tokens.length ? picked : defaultToken(ready, turns);

  useEffect(() => {
    if (!ready || locked || nSlots < 1) return;
    const my = ++insideSeq.current;
    api.get<InsideData>("/flow/inside", { slot: useSlot, ...(head === null ? {} : { head }) })
      .then((d) => {
        if (my !== insideSeq.current) return;
        setInside(d.empty ? null : d);
        setError(null);
      })
      .catch((e) => my === insideSeq.current && setError(String(e.message || e)));
  }, [ready, useSlot, head, locked, nSlots]);

  useEffect(() => {
    if (!ready || locked) return;
    const my = ++tokenSeq.current;
    api.get<TokenData>("/flow/token", { i: tokIdx })
      .then((d) => { if (my === tokenSeq.current) setToken(d.empty ? null : d); })
      .catch((e) => my === tokenSeq.current && setError(String(e.message || e)));
  }, [ready, tokIdx, locked]);

  if (!ready || !preview) return null;
  return {
    flow: ready, preview, cfg, inside, token, detailError, locked,
    slot: useSlot,
    setSlot: (n) => { setHead(null); setSlotRaw(n); },
    setHead, tokIdx, setTokIdx: setPicked,
    dim: arch?.d_model ?? 576, vocab: arch?.vocab ?? 49152, nLayers: nSlots,
    last: ready.tokens[ready.pos], turns,
    written: (stateTokens ?? []).filter((t) => t.src === "gen").length,
  };
}
