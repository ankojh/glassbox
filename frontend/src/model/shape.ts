import { big } from "../lib/color";
import { useLab, type Info, type LabState } from "../store";

/**
 * What the loaded model is actually built from. Every number is null until the server has
 * described the model, so a view can say something neutral instead of guessing.
 */
export type ModelShape = {
  name: string;
  /** Stored layers, counted once each, whatever order they currently run in. */
  layers: number | null;
  width: number | null;
  heads: number | null;
  kvHeads: number | null;
  headDim: number | null;
  neurons: number | null;
  vocab: number | null;
  positions: number | null;
  params: number | null;
  rope: boolean;
  gated: boolean;
  tied: boolean;
  norm: "RMSNorm" | "LayerNorm";
  /** The activation the MLP was trained with. */
  activation: string;
  /** Stored layers whose MLP is a set of routed experts. */
  expertLayers: number[];
  /** A tensor name in the first layer, which shows how this model names its layers. */
  sampleTensor: string;
  /** Set when the usual attention, MLP and cache views cannot read this kind of model. */
  special: "encoder" | "encoder_decoder" | "state" | null;
};

const count = (v: unknown): number | null => {
  const n = Number(v);
  return v !== null && v !== undefined && Number.isFinite(n) && n > 0 ? n : null;
};

export function modelShape(info: Info | null | undefined): ModelShape {
  const a = info?.arch ?? {};
  const heads = count(a.n_heads);
  const cross = a.cross?.enabled ? a.cross : null;
  return {
    name: String(a.name || info?.model?.name || "this model"),
    layers: count(a.n_layers),
    width: count(a.d_model),
    heads,
    kvHeads: count(a.n_kv_heads) ?? heads,
    headDim: count(a.d_head),
    neurons: count(a.d_ff),
    vocab: count(a.vocab),
    positions: count(a.position_table_rows) ?? count(a.max_position_embeddings),
    params: count(a.params?.total),
    rope: a.supports_rope !== false && a.position_scheme !== "learned_absolute_table",
    gated: a.supports_gate !== false,
    tied: a.tied_embeddings !== false,
    norm: a.norm_kind === "layernorm" ? "LayerNorm" : "RMSNorm",
    activation: String(a.activation || "silu"),
    expertLayers: a.moe?.enabled ? (a.moe.layers ?? a.moe.config?.layers ?? []).map(Number) : [],
    sampleTensor: String(a.sample_tensor || ""),
    special: a.state?.enabled ? "state" : cross ? (cross.arch_mode === "encoder" ? "encoder" : "encoder_decoder") : null,
  };
}

/** The description belongs to the model the state came from, not to one that has just been swapped out. */
export function sameModel(state: LabState | null, info: Info | null): boolean {
  const s = state?.model_revision, i = info?.model_revision ?? info?.model?.model_revision;
  return s === undefined || i === undefined || Number(s) === Number(i);
}

export function useModelShape(): ModelShape {
  const info = useLab((s) => (sameModel(s.state, s.info) ? s.info : null));
  return modelShape(info);
}

/** "576 numbers", or just "numbers" while the size is unknown. */
export const some = (n: number | null, what: string) => (n === null ? what : `${n.toLocaleString()} ${what}`);

// ------------------------------------------------------------------ tensor names

/** Where a layer's tensors live, for example "model.layers.3." or "transformer.h.3.". */
export function layerPrefix(m: ModelShape, layer: number | "*"): string {
  const base = /^(.*?\.)\d+\./.exec(m.sampleTensor)?.[1] ?? "model.layers.";
  return layer === "*" ? `${base}*` : `${base}${layer}.`;
}

export type TensorRow = { name: string; group: string; shape: number[]; numel?: number };

/** The table that turns token ids into vectors, under whichever name this model stores it. */
export function embeddingTensor(tensors: readonly TensorRow[]): TensorRow | null {
  return tensors.find((t) => /(?:^|\.)(?:embed_tokens|wte)\.weight$/.test(t.name)) ?? null;
}

/** The same matrix in every layer, so one edit can be applied to all of them. */
export function sameInEveryLayer(name: string, all: readonly string[]): string[] {
  const m = /^(.*?\.)\d+(\..+)$/.exec(name);
  if (!m) return [name];
  return all.filter((n) => n.startsWith(m[1]) && n.endsWith(m[2]) && /^\d+$/.test(n.slice(m[1].length, n.length - m[2].length)));
}

/** One plain sentence about a tensor, using its own size. */
export function describeTensor(name: string, shape: readonly number[] | undefined, m: ModelShape): string {
  const [r = 0, c = 0] = shape ?? [];
  const n = (v: number, what: string) => (v ? `${v.toLocaleString()} ${what}` : what);
  const heads = m.heads ?? 0, kv = m.kvHeads ?? 0, d = m.headDim ?? 0;
  const is = (...parts: string[]) => parts.some((p) => new RegExp(`(?:^|\\.)${p}(?:\\.|$)`).test(name));
  const expert = /\.experts\.(\d+)\./.exec(name);
  const who = expert ? `Part of expert ${expert[1]}. ` : "";
  // Input × output tables are stored the other way round in GPT-2 style models.
  const flipped = is("attn\\.c_attn", "attn\\.c_proj", "mlp\\.c_fc", "mlp\\.c_proj");

  if (name.endsWith(".bias")) {
    return is("input_layernorm", "post_attention_layernorm", "ln_1", "ln_2", "ln_f", "norm")
      ? `${n(r, "offsets")} added after normalising.`
      : `${who}${n(r, "offsets")}, one added to each output of this step.`;
  }
  if (is("embed_tokens", "wte")) {
    return `One row per vocabulary token: the starting vector for that token. ${m.tied ? "Also used (tied) to score output tokens." : "Output tokens are scored with a separate table."}`;
  }
  if (is("wpe")) return `One row per position, up to ${r.toLocaleString()}: a learned vector added to the token's embedding before the first layer.`;
  if (is("lm_head")) return "One row per vocabulary token: the final vector is compared with every row to score the next token.";
  if (is("attn\\.c_attn")) return `Makes the queries, keys and values together: ${n(c, "columns")}, a third for each${heads ? `, split into ${heads} heads` : ""}.`;
  if (is("q_proj")) return `Turns the normalised residual into ${heads && d ? `${heads} query vectors (${heads} × ${d} = ${n(r, "rows")})` : `query vectors (${n(r, "rows")})`}.`;
  if (is("k_proj")) {
    const share = kv && heads && kv < heads ? ` Shared by groups of ${heads / kv} query heads.` : kv ? " Every query head has its own." : "";
    return `Turns the normalised residual into ${kv && d ? `${kv} key vectors (${kv} × ${d} = ${n(r, "rows")})` : `key vectors (${n(r, "rows")})`}.${share}`;
  }
  if (is("v_proj")) return `Turns the normalised residual into ${kv ? `${kv} value vectors` : "value vectors"} (${n(r, "rows")}): what heads hand over when attended to.`;
  if (is("o_proj", "attn\\.c_proj")) return `Mixes ${heads ? `the ${heads} heads'` : "the heads'"} outputs back into one ${flipped ? n(c, "numbers") : n(r, "numbers")} long update to the residual stream.`;
  if (is("gate_proj")) return `${who}Each of the ${n(r, "rows")} is one neuron's gate: it decides how strongly the neuron fires.`;
  if (is("up_proj")) return `${who}Each of the ${n(r, "rows")} is one neuron's input direction, multiplied by the gate.`;
  if (is("mlp\\.c_fc")) return `Each of the ${n(c, "columns")} is one neuron's input direction. This MLP has no gate.`;
  if (is("down_proj")) return `${who}Each of the ${n(c, "columns")} is one neuron's output direction, added to the residual stream.`;
  if (is("mlp\\.c_proj")) return `Each of the ${n(r, "rows")} is one neuron's output direction, added to the residual stream.`;
  if (is("input_layernorm", "ln_1")) return `${n(r, "gains")} applied after normalising, before attention.`;
  if (is("post_attention_layernorm", "ln_2")) return `${n(r, "gains")} applied after normalising, before the MLP.`;
  if (is("model\\.norm", "ln_f")) return `${n(r, "gains")} of the final norm, right before the logits.`;
  return "";
}

// ------------------------------------------------------------------ training scopes

export type TrainScope = "all" | "mlp" | "attention" | "layer" | "layer_mlp" | "norms" | "embedding";

export const TRAIN_SCOPES: readonly { v: TrainScope; l: string }[] = [
  { v: "all", l: "everything" },
  { v: "mlp", l: "all MLPs" },
  { v: "attention", l: "all attention" },
  { v: "layer", l: "one whole layer" },
  { v: "layer_mlp", l: "one layer's MLP" },
  { v: "norms", l: "norm gains only" },
  { v: "embedding", l: "embedding table" },
];

export const needsLayer = (scope: TrainScope) => scope === "layer" || scope === "layer_mlp";

/** The tensors the server's quick trainer picks for a scope. It matches names, so this uses the same rules. */
export function trainTensors(tensors: readonly TensorRow[], scope: TrainScope, layer: number): TensorRow[] {
  return tensors.filter(({ name }) => {
    switch (scope) {
      case "all": return true;
      case "embedding": return name.includes("embed");
      case "norms": return name.includes("norm");
      case "attention": return name.includes("self_attn");
      case "mlp": return name.includes(".mlp.") || name.includes(".moe.");
      case "layer": return name.includes(`layers.${layer}.`);
      case "layer_mlp": return name.includes(`layers.${layer}.mlp`);
    }
  });
}

/** Whether a scope can work on this model at all, for at least one layer. */
export function scopeAvailable(tensors: readonly TensorRow[], scope: TrainScope, layers: number): boolean {
  if (!needsLayer(scope)) return trainTensors(tensors, scope, 0).length > 0;
  return Array.from({ length: layers }, (_, i) => i).some((l) => trainTensors(tensors, scope, l).length > 0);
}

/** Why this training run would fail, in words for the reader, or null when it can start. */
export function trainBlocked(tensors: readonly TensorRow[], scope: TrainScope, layer: number, m: ModelShape, order: number[] | null): string | null {
  if (m.special) return "Quick training needs an ordinary text model that predicts the next token. This model is a different kind.";
  if (!tensors.length || m.layers === null) return "The button is grey until this model’s list of weights has arrived. That takes a few seconds, or longer when the server is busy.";
  if (needsLayer(scope)) {
    if (!Number.isInteger(layer) || layer < 0 || layer >= m.layers) {
      return m.layers === 1 ? "This model has one layer, layer 0." : `Choose a whole layer number from 0 to ${m.layers - 1}.`;
    }
  }
  if (!trainTensors(tensors, scope, layer).length) {
    if (scope === "layer_mlp" && m.expertLayers.includes(layer)) {
      return `Layer ${layer} uses routed experts instead of one MLP. Choose “one whole layer” or “all MLPs”.`;
    }
    return "Quick training can't pick out this part of this model. Choose “everything” or “all MLPs”.";
  }
  if (needsLayer(scope) && order && !order.includes(layer)) {
    return `Layer ${layer} is skipped in the current layer order, so training can't reach it. Put it back in Surgery, or choose another layer.`;
  }
  return null;
}

export const scopeSize = (tensors: readonly TensorRow[], scope: TrainScope, layer: number) =>
  big(trainTensors(tensors, scope, layer).reduce((a, t) => a + (t.numel ?? t.shape.reduce((x, y) => x * y, 1)), 0));

// ------------------------------------------------------------------ the repeat test

/** The server's induction test repeats 24 token ids drawn from 1,000 to 19,999, after one start token. */
const REPEAT_TEST = { vocab: 20_000, places: 49 };

/** Why the induction test can't run on this model, or null when it can. */
export function repeatTestBlocked(m: ModelShape): string | null {
  if (m.vocab !== null && m.vocab < REPEAT_TEST.vocab) {
    return `The repeat test draws its random tokens from ids up to ${REPEAT_TEST.vocab.toLocaleString()}, and this model only knows ${m.vocab.toLocaleString()} tokens. Load SmolLM2-135M in Overview to run it.`;
  }
  if (!m.rope && m.positions !== null && m.positions < REPEAT_TEST.places) {
    return `The repeat test is ${REPEAT_TEST.places} tokens long, and this model has ${m.positions.toLocaleString()} positions. Load SmolLM2-135M in Overview to run it.`;
  }
  return null;
}

// ------------------------------------------------------------------ layer order

/** Ready-made layer orders, placed by proportion so they suit a model of any depth. */
export function layerPresets(layers: number): { name: string; order: number[] }[] {
  const full = Array.from({ length: layers }, (_, i) => i);
  if (layers < 2) return [{ name: "original", order: full }];
  const at = (share: number) => Math.min(layers - 1, Math.round(layers * share));
  const mid = at(1 / 2), tail = Math.max(1, at(1 / 6)), lo = at(8 / 30), hi = Math.min(at(22 / 30), layers - 2);
  const a = at(1 / 3), b = Math.max(a, at(1 / 2) - 1), s = Math.min(at(0.4), layers - 2), ends = Math.max(1, at(1 / 5));
  const range = (x: number, y: number) => (x === y ? `${x}` : `${x}–${y}`);
  const list = [
    { name: "original", order: full },
    { name: `skip layer ${mid}`, order: full.filter((i) => i !== mid) },
    { name: tail === 1 ? "drop the last layer" : `drop last ${tail}`, order: full.slice(0, layers - tail) },
    { name: "skip every other middle layer", order: full.filter((i) => i < lo || i > hi || i % 2 === 0) },
    { name: `repeat ${range(a, b)} twice`, order: [...full.slice(0, b + 1), ...full.slice(a, b + 1), ...full.slice(b + 1)] },
    { name: `swap ${s} and ${s + 1}`, order: full.map((i) => (i === s ? s + 1 : i === s + 1 ? s : i)) },
    { name: `reverse middle (${range(lo, hi)})`, order: [...full.slice(0, lo), ...full.slice(lo, hi + 1).reverse(), ...full.slice(hi + 1)] },
    { name: `first ${ends} + last ${ends} only`, order: 2 * ends < layers ? [...full.slice(0, ends), ...full.slice(layers - ends)] : full },
  ];
  // On a shallow model several of these come out the same; keep the first of each.
  const seen = new Set<string>();
  return list.filter(({ order }) => {
    const key = order.join();
    return order.length > 0 && !seen.has(key) && !!seen.add(key);
  });
}
