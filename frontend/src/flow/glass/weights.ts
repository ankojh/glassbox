import { useEffect, useState } from "react";
import { api, staleDetail, currentWorkspaceToken } from "../../api";
import { useLab } from "../../store";

export type WeightTensor = {
  name: string;
  group: string;
  shape: number[];
  numel: number;
  modified?: boolean;
};

export type WeightsResponse = {
  tensors: WeightTensor[];
};

export type LayerWeights = {
  layer: number;
  total: number;
  norm1: number;
  norm2: number;
  norms: number;
  attention: number;
  q: number;
  k: number;
  v: number;
  qkv: number;
  o: number;
  mlp: number;
  up: number;
  gate: number;
  down: number;
  /** In a layer with experts: how many there are, their learned numbers, and those of the router that picks among them. */
  experts: number;
  expertNumbers: number;
  shared: number;
  router: number;
  other: number;
};

export type WeightsSummary = {
  total: number;
  embedding: number;
  /** The learned list for every place, in models that have one. */
  positions: number;
  output: number;
  finalNorm: number;
  layersTotal: number;
  allAttention: number;
  allMlp: number;
  allNorms: number;
  other: number;
  layerCount: number;
  byLayer: Record<number, LayerWeights>;
  sampleLayer: LayerWeights | null;
  tensors: WeightTensor[];
};

const emptyLayer = (layer: number): LayerWeights => ({
  layer,
  total: 0,
  norm1: 0,
  norm2: 0,
  norms: 0,
  attention: 0,
  q: 0,
  k: 0,
  v: 0,
  qkv: 0,
  o: 0,
  mlp: 0,
  up: 0,
  gate: 0,
  down: 0,
  experts: 0,
  expertNumbers: 0,
  shared: 0,
  router: 0,
  other: 0,
});

/** Group raw `/api/weights` tensors into exact learned-number totals for any loaded transformer. */
export function summarizeWeights(tensors: readonly WeightTensor[]): WeightsSummary {
  let total = 0;
  let embedding = 0;
  let positions = 0;
  let output = 0;
  let finalNorm = 0;
  let layersTotal = 0;
  let allAttention = 0;
  let allMlp = 0;
  let layerNormsTotal = 0;
  let other = 0;
  const byLayer: Record<number, LayerWeights> = {};

  for (const t of tensors) {
    const n = Number(t.numel) || 0;
    total += n;
    const g = (t.group || "").toLowerCase();
    const name = (t.name || "").toLowerCase();

    const layerMatch = /^layer\s+(\d+)$/.exec(g);
    if (layerMatch) {
      const idx = Number(layerMatch[1]);
      const lw = (byLayer[idx] ??= emptyLayer(idx));
      lw.total += n;
      layersTotal += n;

      if (/(?:^|\.)(?:input_layernorm|ln_1|norm1|attn_norm|attention_norm)\b/.test(name)) {
        lw.norm1 += n;
        lw.norms += n;
        layerNormsTotal += n;
      } else if (/(?:^|\.)(?:post_attention_layernorm|ln_2|norm2|ffn_norm|mlp_norm)\b/.test(name)) {
        lw.norm2 += n;
        lw.norms += n;
        layerNormsTotal += n;
      } else if (/layernorm|rmsnorm|\.norm\b/.test(name)) {
        lw.norms += n;
        layerNormsTotal += n;
      } else if (/(?:self_attn|attention|\.attn\.)/.test(name)) {
        lw.attention += n;
        allAttention += n;
        if (/(?:^|\.)q_proj\b/.test(name)) {
          lw.q += n;
          lw.qkv += n;
        } else if (/(?:^|\.)k_proj\b/.test(name)) {
          lw.k += n;
          lw.qkv += n;
        } else if (/(?:^|\.)v_proj\b/.test(name)) {
          lw.v += n;
          lw.qkv += n;
        } else if (/(?:qkv_proj|c_attn|wqkv)/.test(name)) {
          lw.qkv += n;
        } else if (/(?:o_proj|out_proj|c_proj|wo\b)/.test(name)) {
          lw.o += n;
        }
      } else if (/(?:^|\.)(?:mlp|ffn|feed_forward|moe)\./.test(name)) {
        lw.mlp += n;
        allMlp += n;
        const expert = /(?:^|\.)experts\.(\d+)\./.exec(name);
        if (expert) {
          lw.experts = Math.max(lw.experts, Number(expert[1]) + 1);
          lw.expertNumbers += n;
        } else if (/(?:^|\.)moe\.shared\./.test(name)) {
          lw.shared += n;
        } else if (/(?:^|\.)router\b/.test(name)) {
          lw.router += n;
        }
        if (/(?:gate_proj|w1\b)/.test(name)) {
          lw.gate += n;
        } else if (/(?:up_proj|c_fc|fc1|w3\b)/.test(name)) {
          lw.up += n;
        } else if (/(?:down_proj|c_proj|fc2|w2\b)/.test(name)) {
          lw.down += n;
        }
      } else {
        lw.other += n;
        other += n;
      }
      continue;
    }

    if (/(?:^|\.)(?:wpe|embed_positions|position_embeddings?)\b/.test(name)) {
      positions += n;
    } else if (g.includes("embed") || /(?:embed_tokens|wte|word_embeddings)/.test(name)) {
      embedding += n;
    } else if (g.includes("final") || g.includes("norm") || /(?:^|\.)(?:norm|ln_f)\./.test(name)) {
      finalNorm += n;
    } else if (g.includes("head") || g.includes("output") || /lm_head/.test(name)) {
      output += n;
    } else {
      other += n;
    }
  }

  const layerNums = Object.keys(byLayer).map(Number).sort((a, b) => a - b);
  return {
    total,
    embedding,
    positions,
    output,
    finalNorm,
    layersTotal,
    allAttention,
    allMlp,
    allNorms: layerNormsTotal + finalNorm,
    other,
    layerCount: layerNums.length,
    byLayer,
    sampleLayer: layerNums.length ? byLayer[layerNums[0]] : null,
    tensors: [...tensors],
  };
}

/** Look up learned-number counts for a specific layer, falling back to the first layer. */
export function weightsForLayer(w: WeightsSummary | null, layerNum: number): LayerWeights | null {
  if (!w) return null;
  return w.byLayer[layerNum] ?? w.sampleLayer;
}

export type LayerKind = { layers: number[]; each: LayerWeights };

/** Layers with the same counts go together, so a page can give every layer its own numbers without a long list. */
export function layerKinds(w: WeightsSummary | null): LayerKind[] {
  const kinds = new Map<string, LayerKind>();
  for (const each of Object.values(w?.byLayer ?? {}).sort((a, b) => a.layer - b.layer)) {
    const key = JSON.stringify({ ...each, layer: 0 });
    const kind = kinds.get(key);
    if (kind) kind.layers.push(each.layer);
    else kinds.set(key, { layers: [each.layer], each });
  }
  return [...kinds.values()];
}

/** 0, 1, 2, 5 becomes “Layers 0 to 2 and 5”. */
export function nameLayers(layers: number[]): string {
  const runs: number[][] = [];
  for (const l of layers) {
    const run = runs[runs.length - 1];
    if (run && l === run[1] + 1) run[1] = l;
    else runs.push([l, l]);
  }
  const names = runs.flatMap(([a, b]) => (a === b ? [`${a}`] : b === a + 1 ? [`${a}`, `${b}`] : [`${a} to ${b}`]));
  const list = names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}` : names[0];
  return `${layers.length === 1 ? "Layer" : "Layers"} ${list}`;
}

/** Format a count in compact plain English (e.g. "134.5 million", "884,736"). */
export function fmtCompactLearned(n: number): string {
  if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(2).replace(/\.00$/, "")} billion`;
  if (n >= 1_000_000) {
    const m = n / 1_000_000;
    return `${m >= 100 ? Math.round(m) : Number(m.toFixed(1))} million`;
  }
  return n.toLocaleString();
}

// Kept per workspace and model revision, so `/api/weights` is fetched only once per loaded model.
const cache = new Map<string, WeightsSummary>();
const inflight = new Map<string, Promise<WeightsSummary>>();

/** Fetch `/api/weights` once when enabled for the current model revision. */
export function useModelWeights(enabled: boolean, flow: import("../samplerPreview").FlowData | null): {
  weights: WeightsSummary | null;
  loading: boolean;
  error: string | null;
} {
  const modelRev = useLab((s) => s.modelRevision);
  const modelId = useLab((s) => s.info?.model?.model_id ?? s.info?.arch?.name ?? "");
  const key = `${currentWorkspaceToken() ?? ""}:${modelRev}:${modelId}`;

  // The answer carries the key it was asked for, so the totals of a model that is gone are never shown.
  const [got, setGot] = useState<{ key: string; weights: WeightsSummary } | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!enabled || !flow || flow.empty) return;
    const hit = cache.get(key);
    if (hit) {
      setGot({ key, weights: hit });
      setLoading(false);
      setError(null);
      return;
    }
    let alive = true;
    setLoading(true);
    // The totals belong to a model, but a question belongs to one answer: a refused one must not be shared with the next.
    const ask = `${key}:${JSON.stringify(flow.version ?? null)}`;
    let req = inflight.get(ask);
    if (!req) {
      req = api
        .get<WeightsResponse>("/weights", undefined, { version: flow.version })
        .then((res) => {
          const summary = summarizeWeights(res.tensors ?? []);
          // Another model may have been loaded while this was on its way; then nobody knows which one it counts.
          if (useLab.getState().modelRevision !== modelRev) throw new Error("The model changed while its numbers were being counted.");
          cache.set(key, summary);
          return summary;
        })
        .finally(() => {
          inflight.delete(ask);
        });
      inflight.set(ask, req);
    }
    req.then(
      (summary) => {
        if (!alive) return;
        setGot({ key, weights: summary });
        setLoading(false);
        setError(null);
      },
      (err) => {
        if (!alive) return;
        if (!staleDetail(err)) setError(String(err?.message || err));
        setLoading(false);
      },
    );
    return () => {
      alive = false;
    };
  }, [enabled, key, flow]);

  return { weights: cache.get(key) ?? (got?.key === key ? got.weights : null), loading, error };
}
