import React, { useEffect, useMemo, useState } from "react";
import { api, staleDetail, decode } from "../../api";
import type { MlpData, NeuronRow, OpenMlp } from "../journey/data";
import { AttnBar, Say, signed, useAttention } from "./attnShared";
import { isPart } from "./moments";
import { cleanWord, quotedWord } from "./partShared";

/* Pieces shared by the MLP screen and its four step pages. */

/*
 * One answer shared by everything on the page. The picker, the picture and the page around them all read it, so it is
 * asked for once and they change together; and moving between the pages does not start from an empty one.
 */
type Ask = { flow: unknown; key: string };
let kept: (Ask & { data: MlpData }) | null = null;
let failed: (Ask & { text: string }) | null = null;
let asking: Ask | null = null;
const readers = new Set<() => void>();
const same = (a: Ask | null, flow: unknown, key: string) => a !== null && a.flow === flow && a.key === key;

function ask(flow: import("../samplerPreview").FlowData, slot: number, n: number | null, key: string) {
  if (same(asking, flow, key) || (same(kept, flow, key) && !asking)) return;
  const mine: Ask = { flow, key };
  asking = mine;
  api.get<MlpData>("/flow/mlp", n === null ? { slot } : { slot, n }, { version: flow.version }).then(
    (data) => { if (asking === mine) { kept = { ...mine, data }; failed = null; } },
    (e) => { if (asking === mine && !staleDetail(e)) failed = { ...mine, text: String(e?.message || e) }; },
  ).then(() => { if (asking === mine) { asking = null; readers.forEach((r) => r()); } });
}

/** Every neuron of the layer on screen, and the one being followed. */
export function useMlp() {
  const { j, d, arch, layerNum } = useAttention();
  const slot = j.slot, want = j.neuron, key = `${slot}/${want ?? ""}`;
  const [, redraw] = useState(0);
  useEffect(() => {
    const r = () => redraw((x) => x + 1);
    readers.add(r);
    return () => { readers.delete(r); };
  }, []);
  useEffect(() => {
    if (!j.locked && slot < j.nLayers) ask(j.flow, slot, want, key);
  }, [key, slot, want, j.locked, j.flow, j.nLayers]);
  // While another neuron of the same layer is on its way, the page keeps showing the one before.
  const m = kept && kept.flow === j.flow && kept.data.slot === slot ? kept.data : null;
  return { j, d, arch, layerNum, m: m && m.kind !== "other" ? m : null, other: m?.kind === "other", error: same(failed, j.flow, key) ? failed!.text : null };
}

/** What each neuron did, unpacked once per answer. */
export function useNeurons(m: OpenMlp | null) {
  return useMemo(() => (m ? { act: decode(m.acts)!.data, into: decode(m.into)!.data, content: decode(m.content)?.data ?? null } : null), [m]);
}

const CURVES: Record<string, { name: string; gated: string; f: (x: number) => number }> = {
  silu: { name: "SiLU", gated: "SwiGLU", f: (x) => x / (1 + Math.exp(-x)) },
  gelu: { name: "GELU", gated: "GEGLU", f: (x) => (x / 2) * (1 + erf(x / Math.SQRT2)) },
  gelu_new: { name: "GELU", gated: "GEGLU", f: (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x))) },
  gelu_pytorch_tanh: { name: "GELU", gated: "GEGLU", f: (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x))) },
  relu: { name: "ReLU", gated: "ReGLU", f: (x) => Math.max(0, x) },
  sigmoid: { name: "sigmoid", gated: "GLU", f: (x) => 1 / (1 + Math.exp(-x)) },
  tanh: { name: "tanh", gated: "", f: Math.tanh },
  identity: { name: "no curve", gated: "", f: (x) => x },
};
function erf(x: number) {
  // Abramowitz and Stegun 7.1.26; good to seven decimals, far finer than a drawn line.
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x < 0 ? -y : y;
}
/** The curve this model uses. Only the drawing uses `f`; every number shown comes from the model. */
export const curveOf = (activation: string): { name: string; gated: string; f: ((x: number) => number) | null } =>
  CURVES[activation] ?? { name: activation, gated: "", f: null };

/**
 * Decimals for a worked sum. Two are enough for most neurons, but rounding both factors can make the
 * shown sum miss its shown result; then more decimals are written, so a reader who checks it is right.
 */
export function decimalsFor(a: number, b: number, result: number, places = 2): number {
  const want = result.toFixed(places);
  for (let k = places; k < 6; k++) if ((Number(a.toFixed(k)) * Number(b.toFixed(k))).toFixed(places) === want) return k;
  return 6;
}
/** Small results need more decimals to be anything but 0.00. */
export const placesFor = (v: number) => (v !== 0 && Math.abs(v) < 0.1 ? 4 : 2);
export const val = (v: number) => signed(v, placesFor(v)).replace(/^−(0\.0+)$/, "$1");

export const nth = (n: number) => `${n.toLocaleString()}${n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] ?? "th"}`;
/** “the strongest”, “the 5th strongest”. */
export const place = (rank: number, what = "strongest") => (rank === 1 ? `the ${what}` : `the ${nth(rank)} ${what}`);

/** A few word pieces in quotes. Repeats that differ only in a leading space are shown once. */
export function Pieces({ words, max = 3 }: { words: string[]; max?: number }) {
  const list = distinct(words).slice(0, max);
  return <>{list.map((w, i) => <React.Fragment key={i}>{i > 0 && ", "}<span className="fm-piece">{quotedWord(w)}</span></React.Fragment>)}</>;
}
export function distinct(words: string[]) {
  const seen = new Set<string>();
  return words.filter((w) => { const k = cleanWord(w); if (seen.has(k) || isPart(w)) return false; seen.add(k); return true; });
}

/** Layer and neuron pickers in one line, the same on every MLP page. */
export function MlpBar({ neuron = true }: { neuron?: boolean }) {
  const { j, m } = useMlp();
  const now = m?.neuron;
  const listed = now && m.top.some((t) => t.n === now.n);
  const say = (t: NeuronRow, rank: number) => `Neuron ${t.n}: ${val(t.act)}, ${place(rank)}`;
  return (
    <AttnBar head={false} also={neuron && m ? "a neuron" : undefined}>
      {neuron && m && now && (
        <div className={`fi-layer-picker-pill${j.locked ? " is-disabled" : ""}`}>
          <span className="fi-layer-picker-face" aria-hidden="true">Neuron {now.n}<span className="fi-caret">▾</span></span>
          <select className="fi-layer-select" aria-label="Neuron" data-testid="mlp-neuron" value={now.n} disabled={j.locked} onChange={(e) => j.setNeuron(Number(e.target.value))}>
            {!listed && <option value={now.n}>{say(now, now.rank)}</option>}
            {m.top.map((t, i) => <option key={t.n} value={t.n}>{say(t, i + 1)}</option>)}
          </select>
        </div>
      )}
    </AttnBar>
  );
}

export function MlpWaiting() {
  const { j, layerNum, error } = useMlp();
  return <p className="fa-say" role="status">{j.locked ? `Rerun your change first, then layer ${layerNum} can be shown.` : error ? `Could not load layer ${layerNum}: ${error}` : `Loading the neurons of layer ${layerNum}…`}</p>;
}

/** Say so when an edit means the steps shown here no longer produce what was added. */
export function EditedMlp({ m }: { m: OpenMlp }) {
  const { j, d } = useMlp();
  const off = d && d.stream.mlp.norm === 0;
  const text = off ? `The MLP is switched off in layer ${m.layer}. Its neurons still respond, but nothing they write is added.`
    : !m.checks.product ? "One of your edits changed neurons directly, so some results no longer follow from their gate and content."
    : !m.checks.answer || !m.checks.added ? "One of your edits changed what this MLP adds, so it no longer follows from its neurons alone." : null;
  return text && !j.locked ? <div className="fi-layer-notice" role="status"><p>{text}</p></div> : null;
}

/** The part between a narrow list and a wide one. */
export function Flare({ share, close, children }: { share: number; close?: boolean; children?: React.ReactNode }) {
  const a = 50 - share * 50, b = 50 + share * 50;
  return (
    <div className="fm-flare">
      <svg viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">
        <polygon points={close ? `0,0 100,0 ${b},10 ${a},10` : `${a},0 ${b},0 100,10 0,10`} />
      </svg>
      {children && <span>{children}</span>}
    </div>
  );
}

/** One word's way through the MLP in small: narrow, wide with its own neurons lit, narrow. */
export function MiniTie({ bars, share, on }: { bars: number[]; share: number; on?: boolean }) {
  const W = 56, side = W * share, x0 = (W - side) / 2, step = W / bars.length;
  return (
    <svg className={`fm-mini${on ? " on" : ""}`} viewBox={`0 0 ${W} 40`} aria-hidden="true">
      <rect x={x0} y="0" width={side} height="4" rx="2" className="ends" />
      <polygon points={`${x0},6 ${x0 + side},6 ${W},14 0,14`} />
      {bars.map((v, i) => <rect key={i} x={i * step + 0.4} y="15.5" width={step - 0.8} height="9" rx="1" className="cell" style={{ opacity: 0.12 + 0.88 * v }} />)}
      <polygon points={`0,26 ${W},26 ${x0 + side},34 ${x0},34`} />
      <rect x={x0} y="36" width={side} height="4" rx="2" className="ends" />
    </svg>
  );
}

/** Cut a long list into `n` stretches and keep the furthest value of each, sign included. */
export function peaks(data: ArrayLike<number>, n: number) {
  const k = Math.min(n, data.length), out = new Array<number>(k).fill(0);
  for (let i = 0; i < data.length; i++) { const b = Math.floor((i * k) / data.length); if (Math.abs(data[i]) > Math.abs(out[b])) out[b] = data[i]; }
  return out;
}

/** A short, true page for a layer whose MLP is built in a way that cannot be opened up here. */
export function OtherMlp() {
  const { d, layerNum } = useMlp();
  const { experts, top_k: top } = d?.mlp ?? {};
  return (
    <div className="fi-picture">
      <MlpBar neuron={false} />
      {experts ? (
        <Say>
          Layer {layerNum} is a <b>mixture of experts</b>: {experts} smaller MLPs side by side, and a router that sends each token to {top === 1 ? "one of them" : `${top} of them`}.
          Each token is still worked on alone, but there is no single row of neurons to follow here.
        </Say>
      ) : (
        <Say>The MLP of layer {layerNum} is built in a way this page cannot open up. It still works on each token alone and adds its answer to the stream.</Say>
      )}
    </div>
  );
}
