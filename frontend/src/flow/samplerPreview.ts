import type { Enc } from "../api";
import type { Intervention } from "../store";
import { tokenCaption } from "./narratorScript";

export type FlowToken = {
  i: number;
  uid?: number;
  id: number;
  text: string;
  /** The token byte by byte, one printable character per byte. */
  piece?: string;
  special: boolean;
  hidden: boolean;
};

export type FlowGuess = {
  id: number;
  text: string;
  p: number;
};

export type FlowLayer = {
  name: string;
  layer: number;
  guess: FlowGuess;
  top: FlowGuess[];
  /** Chance of the eventual favourite if the model had to answer after this layer. */
  final_p: number;
  attn_norm: number | null;
  mlp_norm: number | null;
  attends: { i: number; text: string; w: number }[];
};

export type FlowTopRow = {
  id: number;
  text: string;
  p: number;
  logit: number;
};

export type FlowData = {
  version: import("../api").FlowVersion;
  empty?: boolean;
  pos: number;
  stops: NonNullable<FlowData["end"]>[];
  stop_after: number;
  finished: boolean;
  /** What ended the last writing run. Null when nothing was written, or the text changed since. */
  run_end?: { reason: "stopped" | "eos" | "stop string" | "length" | "context_limit"; phrase: string | null } | null;
  cache_warning: "ahead" | "hidden" | "evicted" | "edited" | null;
  /** The end-of-turn token as a candidate for the next token. */
  end: { id: number; text: string; p: number; logit: number; rank: number } | null;
  /**
   * Set when the answer used saved keys and values that a run from scratch would not have. The layers always come
   * from a run from scratch: `word` is its favourite, and `p` its chance for the word that is on top of the answer.
   */
  fresh?: { stale: number; ghost: number; edited: number; disabled: number; evicted: number; p: number; word: FlowGuess } | null;
  final: { before: number; after: number; winner: { id: number; text: string } };
  compose: { mode: "chat" | "raw"; rendered: string; template_used: boolean };
  tokens: FlowToken[];
  embeddings: { strips: Enc; norms: number[]; /** With the learned place added; null when the model has no place table. */ placed?: Enc | null };
  layers: FlowLayer[];
  /** Per layer: the most attention any one head gives each token, which head, and how many neurons respond. */
  looks?: { w: Enc; head: number[][]; heads: number; busy: (number | null)[]; width: number | null } | null;
  logits: {
    ids: number[];
    values: number[];
    texts?: string[];
    tail_mass?: number;
    tail_count?: number;
    /** Binned tail logits [[meanLogit, count], ...], sorted highest-logit first. */
    tail_bins?: [number, number][];
  };
  top: FlowTopRow[];
  sampler: any;
  ms: number;
};

export type LocalSamplerCfg = {
  mode: "sample" | "greedy";
  temperature: number;
  top_k: number;
  top_p: number;
  min_p: number;
};

export type SamplerStage = {
  removedIds?: number[];
  removedText?: string[];
  complete?: boolean;
  /** True when the browser lacks tail logit bins to compute this stage reliably. */
  uncertain?: boolean;
  stage: string;
  alive: number;
  top: { id: number; text: string; p: number }[];
  note?: string;
};

export type SamplerPreview = {
  stages: SamplerStage[];
  rows: { id: number; text: string; p: number }[];
  alive: number;
  chosen: { id: number; text: string; p: number; rank: number } | null;
  u: number | null;
  greedy: boolean;
  usingServer: boolean;
  serverWarning: string | null;
  approximate: boolean;
};

export const DEFAULT_SAMPLER_ORDER = [
  "bias",
  "repetition",
  "frequency",
  "no_repeat_ngram",
  "temperature",
  "top_k",
  "top_p",
  "min_p",
  "typical",
  "xtc",
];

export function hasNonDefaultOrder(cfg: Record<string, any> | undefined): boolean {
  if (!cfg || !Array.isArray(cfg.order)) return false;
  if (cfg.order.length !== DEFAULT_SAMPLER_ORDER.length) return true;
  return cfg.order.some((s: string, i: number) => s !== DEFAULT_SAMPLER_ORDER[i]);
}

export function hasAdvancedSamplers(cfg: Record<string, any> | undefined): boolean {
  if (!cfg) return false;
  return (
    cfg.mode === "mirostat" ||
    (cfg.repetition_penalty !== undefined && cfg.repetition_penalty !== 1) ||
    (cfg.frequency_penalty !== undefined && cfg.frequency_penalty !== 0) ||
    (cfg.presence_penalty !== undefined && cfg.presence_penalty !== 0) ||
    (cfg.no_repeat_ngram !== undefined && cfg.no_repeat_ngram > 0) ||
    (cfg.typical_p !== undefined && cfg.typical_p < 1) ||
    (cfg.xtc_probability !== undefined && cfg.xtc_probability > 0) ||
    hasNonDefaultOrder(cfg)
  );
}

function hasOutOfTop200Bias(interventions: Intervention[], topIds: Set<number>): boolean {
  for (const iv of interventions) {
    if (iv.enabled && iv.type === "logit_bias") {
      if (!topIds.has(Number(iv.token))) return true;
    }
  }
  return false;
}

/** Initialization must come from /state, not an empty object filled with defaults. */
export function isSamplerInitialized(
  cfg: Record<string, any> | null | undefined,
): cfg is Record<string, any> {
  return (
    !!cfg &&
    ["sample", "greedy", "mirostat"].includes(cfg.mode) &&
    ["temperature", "top_k", "top_p", "min_p"].every(
      (key) => typeof cfg[key] === "number" && Number.isFinite(cfg[key]),
    )
  );
}

export function matchesServerCfg(
  cfg: LocalSamplerCfg,
  serverCfg: Record<string, any> | undefined,
): boolean {
  if (!isSamplerInitialized(serverCfg)) return false;
  const sMode = serverCfg.mode === "greedy" ? "greedy" : "sample";
  if (cfg.mode !== sMode) return false;
  const near = (a: number, b: number) => Math.abs(a - b) < 1e-6;
  return (
    near(cfg.temperature, Number(serverCfg.temperature ?? 0.7)) &&
    Math.round(cfg.top_k) === Math.round(Number(serverCfg.top_k ?? 50)) &&
    near(cfg.top_p, Number(serverCfg.top_p ?? 0.95)) &&
    near(cfg.min_p, Number(serverCfg.min_p ?? 0))
  );
}

function fromServerRecord(
  rec: any,
  serverWarning: string | null,
  interventions: Intervention[] = [],
): SamplerPreview {
  const lastStage = rec?.stages?.[rec.stages.length - 1];
  const rows: { id: number; text: string; p: number }[] = (lastStage?.top ?? []).map((r: any) => ({
    id: r.id,
    text: r.text,
    p: r.p,
  }));
  const chosenId = rec?.chosen?.id;
  const rank = rows.findIndex((r) => r.id === chosenId);
  const chosen = rec?.chosen
    ? {
        id: rec.chosen.id,
        text: rec.chosen.text,
        p: rec.chosen_final_p ?? 0,
        rank: rec.draw?.rank ?? Math.max(0, rank),
      }
    : null;
  return {
    stages: (rec?.stages ?? []).map((stage: SamplerStage) => {
      if (stage.stage !== "bias") return stage;
      const bans = interventions.filter((iv) => iv.enabled && iv.type === "logit_bias" && iv.ban);
      return {
        ...stage,
        removedIds: bans.map((iv) => Number(iv.token)),
        removedText: bans.map((iv) => String(iv.label ?? `#${iv.token}`)),
      };
    }),
    rows,
    alive: rec?.final_alive ?? rows.length,
    chosen,
    u: typeof rec?.draw?.u === "number" ? rec.draw.u : null,
    greedy: Boolean(rec?.draw?.greedy),
    usingServer: true,
    serverWarning,
    approximate: false,
  };
}

type TailBin = { logit: number; count: number };

function softmaxWithBins(
  items: { id: number; text: string; logit: number }[],
  bins: TailBin[],
): {
  items: { id: number; text: string; logit: number; p: number }[];
  binProbs: number[];
  tailProb: number;
  tailCount: number;
} {
  let maxL = -Infinity;
  for (const it of items) {
    if (Number.isFinite(it.logit) && it.logit > maxL) maxL = it.logit;
  }
  for (const b of bins) {
    if (b.count > 0 && Number.isFinite(b.logit) && b.logit > maxL) maxL = b.logit;
  }
  if (!Number.isFinite(maxL)) {
    return {
      items: items.map((it) => ({ ...it, p: 0 })),
      binProbs: bins.map(() => 0),
      tailProb: 0,
      tailCount: 0,
    };
  }
  let sum = 0;
  const itemExps = items.map((it) => {
    if (!Number.isFinite(it.logit)) return 0;
    const e = Math.exp(it.logit - maxL);
    sum += e;
    return e;
  });
  let tailExp = 0;
  let tailCount = 0;
  const binExps = bins.map((b) => {
    if (b.count <= 0 || !Number.isFinite(b.logit)) return 0;
    const e = b.count * Math.exp(b.logit - maxL);
    tailExp += e;
    tailCount += b.count;
    return e;
  });
  sum += tailExp;
  return {
    items: items.map((it, i) => ({ ...it, p: sum > 0 ? itemExps[i] / sum : 0 })),
    binProbs: binExps.map((e) => (sum > 0 ? e / sum : 0)),
    tailProb: sum > 0 ? tailExp / sum : 0,
    tailCount,
  };
}

function softmaxWithTailMass(
  items: { id: number; text: string; logit: number }[],
  tailExpAtRef: number,
  refMax: number,
): { items: { id: number; text: string; logit: number; p: number }[]; tailProb: number } {
  let maxL = -Infinity;
  for (const it of items) {
    if (Number.isFinite(it.logit) && it.logit > maxL) maxL = it.logit;
  }
  if (!Number.isFinite(maxL)) {
    return { items: items.map((it) => ({ ...it, p: 0 })), tailProb: 0 };
  }
  const scaledTail = tailExpAtRef > 0 ? tailExpAtRef * Math.exp(refMax - maxL) : 0;
  let sum = scaledTail;
  const exps = items.map((it) => {
    if (!Number.isFinite(it.logit)) return 0;
    const e = Math.exp(it.logit - maxL);
    sum += e;
    return e;
  });
  return {
    items: items.map((it, i) => ({ ...it, p: sum > 0 ? exps[i] / sum : 0 })),
    tailProb: sum > 0 ? scaledTail / sum : 0,
  };
}

export function computeSamplerPreview(
  flow: FlowData,
  cfg: LocalSamplerCfg,
  interventions: Intervention[],
  serverCfg: Record<string, any> | undefined,
  vocabSize = 49152,
): SamplerPreview {
  const rec = flow.sampler;
  const topIdsSet = new Set(flow.logits.ids);

  // A matching record is the full-vocabulary truth, including bias and custom order.
  if (rec && matchesServerCfg(cfg, serverCfg)) return fromServerRecord(rec, null, interventions);

  const adv = hasAdvancedSamplers(serverCfg);
  const outOfTopBias = hasOutOfTop200Bias(interventions, topIdsSet);
  if (adv || outOfTopBias) {
    const warn =
      outOfTopBias && !adv
        ? "Logit bias outside top 200: showing server result"
        : hasNonDefaultOrder(serverCfg) && serverCfg?.mode !== "mirostat"
          ? "Custom sampler order active: see Sampling tab"
          : "Other samplers active: see Sampling tab";
    return {
      ...fromServerRecord(rec, warn, interventions),
      approximate: true,
      serverWarning: "Sampler update pending: showing the previous confirmed distribution.",
    };
  }

  const greedy = cfg.mode === "greedy" || cfg.temperature <= 0;
  const k200 = flow.logits.ids.length;

  const textMap = new Map<number, string>();
  flow.logits.ids.forEach((id, i) => {
    if (flow.logits.texts?.[i] !== undefined) textMap.set(id, flow.logits.texts[i]);
  });
  for (const r of flow.top) textMap.set(r.id, r.text);
  for (const st of rec?.stages ?? []) {
    for (const r of st.top ?? []) textMap.set(r.id, r.text);
  }

  const biasMap = new Map<number, { ban: boolean; bias: number }>();
  let bannedCount = 0;
  for (const iv of interventions) {
    if (iv.enabled && iv.type === "logit_bias") {
      const tid = Number(iv.token);
      if (iv.label && !textMap.has(tid)) textMap.set(tid, String(iv.label));
      biasMap.set(tid, { ban: Boolean(iv.ban), bias: Number(iv.bias ?? 0) });
      if (iv.ban) bannedCount++;
    }
  }

  const rawItems = flow.logits.ids.map((id, i) => ({
    id,
    text: textMap.get(id) ?? `#${id}`,
    logit: flow.logits.values[i],
  }));
  let items = rawItems.map((it) => {
    const b = biasMap.get(it.id);
    if (!b) return { ...it };
    return { ...it, logit: b.ban ? -Infinity : it.logit + b.bias };
  });

  const rawTailCount = flow.logits.tail_count ?? Math.max(0, vocabSize - k200);
  const rawTailMass = flow.logits.tail_mass ?? 0;
  const rawMax = flow.logits.values.length > 0 ? Math.max(...flow.logits.values) : 0;
  let sumTopRaw = 0;
  for (const v of flow.logits.values) sumTopRaw += Math.exp(v - rawMax);
  const exactTailExpAtRawMax =
    rawTailCount > 0 && rawTailMass > 0 && rawTailMass < 1
      ? sumTopRaw * (rawTailMass / Math.max(1 - rawTailMass, 1e-12))
      : 0;

  // Binned tail distribution from the backend (64 bins, sorted highest-logit first).
  // Without tail_bins, we cannot reliably compute temperature-rescaled or truncated tail probabilities.
  const rawBins: TailBin[] = (flow.logits.tail_bins ?? [])
    .filter((b): b is [number, number] => Array.isArray(b) && Number.isFinite(b[0]) && b[1] > 0)
    .map(([logit, count]) => ({ logit, count }));
  const hasTailBins = rawBins.length > 0 || rawTailCount === 0 || rawTailMass <= 0;

  let bins: TailBin[] = rawBins.map((b) => ({ ...b }));
  let tailUnknown = false;

  const stages: SamplerStage[] = [];
  const pushStage = (
    stage: string,
    alive: number,
    top: { id: number; text: string; p: number }[],
    complete: boolean,
    uncertain = false,
  ) => {
    stages.push({ stage, alive, top, complete, ...(uncertain ? { uncertain: true } : {}) });
  };

  // 0. Raw (exact via rawTailMass)
  {
    const sm = softmaxWithTailMass(rawItems, exactTailExpAtRawMax, rawMax);
    const top = sm.items
      .filter((it) => Number.isFinite(it.logit))
      .sort((a, b) => b.p - a.p)
      .map(({ id, text, p }) => ({ id, text, p }));
    pushStage("raw", vocabSize, top, rawTailCount === 0);
  }

  // 0b. Bias (exact at T=1 because no tail token has bias here)
  if (biasMap.size) {
    const sm = softmaxWithTailMass(items, exactTailExpAtRawMax, rawMax);
    const top = sm.items
      .filter((it) => Number.isFinite(it.logit))
      .sort((a, b) => b.p - a.p)
      .map(({ id, text, p }) => ({ id, text, p }));
    pushStage("bias", vocabSize - bannedCount, top, rawTailCount === 0);
    stages.at(-1)!.removedIds = [...biasMap].filter(([, v]) => v.ban).map(([id]) => id);
    stages.at(-1)!.removedText = stages
      .at(-1)!
      .removedIds!.map((id) => textMap.get(id) ?? `#${id}`);
  }

  let approximate = true;

  const captureActive = (stage: string) => {
    const finiteCount = items.filter((it) => Number.isFinite(it.logit)).length;
    if (tailUnknown) {
      const alive =
        stage === "temperature"
          ? vocabSize - bannedCount
          : cfg.top_k > 0
            ? Math.min(vocabSize - bannedCount, cfg.top_k)
            : vocabSize - bannedCount;
      pushStage(stage, alive, [], false, true);
      return;
    }
    const sm = softmaxWithBins(items, bins);
    const top = sm.items
      .filter((it) => Number.isFinite(it.logit))
      .sort((a, b) => b.p - a.p)
      .map(({ id, text, p }) => ({ id, text, p }));
    const alive =
      stage === "temperature" ? vocabSize - bannedCount : finiteCount + sm.tailCount;
    pushStage(stage, alive, top, sm.tailCount === 0);
  };

  if (!greedy) {
    // 1. Temperature (applies to the full vocabulary before any cut)
    if (cfg.temperature !== 1) {
      items = items.map((it) => ({
        ...it,
        logit: Number.isFinite(it.logit) ? it.logit / cfg.temperature : -Infinity,
      }));
      if (hasTailBins) {
        bins = bins.map((b) => ({ logit: b.logit / cfg.temperature, count: b.count }));
      } else {
        tailUnknown = true;
      }
      captureActive("temperature");
    } else if (!hasTailBins) {
      // T=1 without tail_bins: we still know exact tail mass, only individual tail logits are unknown.
      tailUnknown = true;
    }

    // 2. Top-k
    const finiteItems = items.filter((it) => Number.isFinite(it.logit));
    if (cfg.top_k > 0 && cfg.top_k <= finiteItems.length) {
      const sorted = [...finiteItems].sort((a, b) => b.logit - a.logit);
      const kth = sorted[cfg.top_k - 1].logit;
      items = items.map((it) => (it.logit < kth ? { ...it, logit: -Infinity } : it));
      bins = [];
      tailUnknown = false;
    } else if (cfg.top_k > finiteItems.length && hasTailBins) {
      let rem = cfg.top_k - finiteItems.length;
      const kept: TailBin[] = [];
      for (const b of bins) {
        if (rem <= 0) break;
        const take = Math.min(b.count, rem);
        if (take > 0) kept.push({ logit: b.logit, count: take });
        rem -= take;
      }
      bins = kept;
    }
    captureActive("top_k");

    // 3. Top-p (nucleus)
    if (cfg.top_p < 1 && !tailUnknown) {
      const sm = softmaxWithBins(items, bins);
      const probs = sm.items
        .filter((it) => Number.isFinite(it.logit))
        .sort((a, b) => b.p - a.p);
      let cum = 0;
      const keep = new Set<number>();
      for (const it of probs) {
        const prevCum = cum;
        cum += it.p;
        if (prevCum <= cfg.top_p || keep.size === 0) {
          keep.add(it.id);
        }
      }
      items = items.map((it) => (keep.has(it.id) ? it : { ...it, logit: -Infinity }));
      if (cum >= cfg.top_p) {
        bins = [];
      } else if (bins.length > 0) {
        const kept: TailBin[] = [];
        for (let j = 0; j < bins.length; j++) {
          if (cum >= cfg.top_p) break;
          const bp = sm.binProbs[j];
          const b = bins[j];
          if (bp <= 0 || b.count <= 0) continue;
          if (cum + bp <= cfg.top_p) {
            kept.push({ ...b });
            cum += bp;
          } else {
            const frac = (cfg.top_p - cum) / bp;
            const take = Math.max(1, Math.min(b.count, Math.ceil(frac * b.count)));
            kept.push({ logit: b.logit, count: take });
            cum = cfg.top_p;
            break;
          }
        }
        bins = kept;
      }
    }
    captureActive("top_p");

    // 4. Min-p
    if (cfg.min_p > 0 && !tailUnknown) {
      const sm = softmaxWithBins(items, bins);
      let maxP = 0;
      for (const it of sm.items) if (it.p > maxP) maxP = it.p;
      for (let j = 0; j < bins.length; j++) {
        const perTok = bins[j].count > 0 ? sm.binProbs[j] / bins[j].count : 0;
        if (perTok > maxP) maxP = perTok;
      }
      const cutoff = cfg.min_p * maxP;
      const keep = new Set<number>();
      for (const it of sm.items) {
        if (Number.isFinite(it.logit) && it.p >= cutoff) keep.add(it.id);
      }
      items = items.map((it) => (keep.has(it.id) ? it : { ...it, logit: -Infinity }));
      bins = bins.filter((b, j) => b.count > 0 && sm.binProbs[j] / b.count >= cutoff);
    }
  }

  captureActive("min_p");

  const finalSm = tailUnknown
    ? { items: [], binProbs: [], tailProb: 0, tailCount: 0 }
    : softmaxWithBins(items, bins);
  const final = finalSm.items
    .filter((it) => Number.isFinite(it.logit) && it.p > 0)
    .sort((a, b) => b.p - a.p);

  if (finalSm.tailProb > 1e-4 || tailUnknown) approximate = true;

  const noTruncation = greedy || (cfg.top_k === 0 && cfg.top_p >= 1 && cfg.min_p <= 0);
  const alive = noTruncation
    ? Math.max(final.length, vocabSize - bannedCount)
    : tailUnknown
      ? cfg.top_k > 0
        ? Math.min(vocabSize - bannedCount, cfg.top_k)
        : vocabSize - bannedCount
      : final.length + finalSm.tailCount;

  let chosen: SamplerPreview["chosen"] = null;
  const u: number | null = greedy ? null : typeof rec?.draw?.u === "number" ? rec.draw.u : null;

  if (greedy) {
    // Greedy always picks the single highest-logit token (even if tailUnknown were ever set)
    const best = [...items]
      .filter((it) => Number.isFinite(it.logit))
      .sort((a, b) => b.logit - a.logit)[0];
    if (best) {
      const sm = softmaxWithTailMass(items, exactTailExpAtRawMax, rawMax);
      const p = sm.items.find((it) => it.id === best.id)?.p ?? 1;
      chosen = { id: best.id, text: best.text, p, rank: 0 };
    }
  } else if (final.length > 0) {
    if (u === null) {
      // Switching from greedy -> sample: never invent u = 0.5; show top candidate as approximate until refetch completes.
      approximate = true;
      chosen = { id: final[0].id, text: final[0].text, p: final[0].p, rank: 0 };
    } else {
      const totalP = final.reduce((acc, it) => acc + it.p, 0) + finalSm.tailProb;
      const target = u * totalP;
      let cum = 0;
      let pickIdx = final.length - 1;
      let landedInTail = false;
      for (let i = 0; i < final.length; i++) {
        cum += final[i].p;
        if (cum >= target) {
          pickIdx = i;
          break;
        }
        if (i === final.length - 1 && finalSm.tailProb > 0 && target > cum) {
          landedInTail = true;
        }
      }
      if (landedInTail) {
        approximate = true;
        chosen = { id: final[0].id, text: final[0].text, p: final[0].p, rank: 0 };
      } else {
        const p = final[pickIdx];
        chosen = { id: p.id, text: p.text, p: p.p, rank: pickIdx };
      }
    }
  }

  return {
    stages,
    rows: final.slice(0, 12).map(({ id, text, p }) => ({ id, text, p })),
    alive,
    chosen,
    u,
    greedy,
    usingServer: false,
    serverWarning: null,
    approximate,
  };
}

/** Build one plain-English summary line comparing before vs after top token lists. */
export function summarizeShift(
  beforeRows: { id: number; text: string; p: number }[],
  afterRows: { id: number; text: string; p: number }[],
): string | null {
  if (!beforeRows.length || !afterRows.length) return null;
  const oldTop = beforeRows[0];
  const newTop = afterRows[0];
  const afterOfOld = afterRows.find((r) => r.id === oldTop.id)?.p ?? 0;
  const deltaPts = Math.round((afterOfOld - oldTop.p) * 100);

  if (newTop.id !== oldTop.id) {
    if (deltaPts < 0) {
      return `“${newTop.text}” is now the favourite; “${oldTop.text}” lost ${Math.abs(deltaPts)} points.`;
    }
    return `“${newTop.text}” overtook “${oldTop.text}” as the favourite.`;
  }
  if (Math.abs(deltaPts) >= 1) {
    const dir = deltaPts > 0 ? `gained ${deltaPts}` : `lost ${Math.abs(deltaPts)}`;
    return `“${newTop.text}” is still the favourite (${dir} points).`;
  }
  return "Top chances stayed nearly the same.";
}

/** Sampler stages that changed something, plus the starting chances. */
export function visibleSamplerStages(preview: SamplerPreview) {
  return preview.stages.filter((stage, i, stages) => {
    if (i === 0) return true;
    if (stage.uncertain) return true;
    const previous = stages[i - 1];
    return (
      stage.alive !== previous.alive ||
      stage.top.some(
        (row, j) =>
          row.id !== previous.top[j]?.id || Math.abs(row.p - (previous.top[j]?.p ?? 0)) > 0.00001,
      )
    );
  });
}

export function stageCaption(stage: SamplerStage | undefined, cfg: LocalSamplerCfg) {
  if (!stage) return "The remaining words are ready for the random pick.";
  const { stage: name, alive } = stage;
  const count = alive.toLocaleString();
  if (stage.uncertain) {
    return "Exact chances for this step will appear once the setting is saved.";
  }
  if (name === "raw")
    return `All ${count} tokens are still in play (top 12 shown). These are the starting chances.`;
  if (name === "bias") {
    const banned = stage.removedText?.map((text) => `“${tokenCaption(text)}”`).join(", ");
    return `${banned ? `Ban ${banned}; remove the banned words at this point in the sampler order.` : "Apply the token bans and score adjustments."} ${count} tokens remain in play.`;
  }
  if (name === "temperature" && cfg.temperature === 1)
    return "Temperature is 1, so it does not change these chances.";
  if (name === "top_k" && cfg.top_k === 0) return "Top-k is off; it removes no words.";
  if (name === "temperature")
    return `Temperature ${cfg.temperature} makes the chances ${cfg.temperature > 1 ? "more even" : "sharper"}. All ${count} tokens are still in play (top 12 shown).`;
  const title =
    name === "top_k"
      ? `Keep the ${cfg.top_k} words with the highest scores`
      : name === "top_p"
        ? `Keep the most likely words until their chances add up to ${Math.round(cfg.top_p * 100)}%`
        : name === "min_p"
          ? `Keep words with at least ${Math.round(cfg.min_p * 100)}% of the favourite’s chance`
          : `Apply ${name.replaceAll("_", " ")}`;
  return `${title}. ${count} words remain; their chances now add up to 100%.`;
}

/** Keep the exact chosen interval visible even when it falls beyond the shown leaders. */
export function pickSlices(flow: FlowData, preview: SamplerPreview) {
  type Slice = { id?: number; text: string; p: number; chosen: boolean; start: number };
  const chosen = !preview.approximate ? preview.chosen : null;
  const draw = flow.sampler?.draw;
  let lo: number | undefined, hi: number | undefined;
  if (
    chosen &&
    flow.sampler?.chosen?.id === chosen.id &&
    Number.isFinite(draw?.lo) &&
    Number.isFinite(draw?.hi)
  ) {
    // topk() and the draw's sort() need not order equal probabilities alike.
    // The recorded interval, including for a displayed leader, is authoritative.
    lo = draw.lo;
    hi = draw.hi;
  } else if (chosen) {
    const final = preview.stages.at(-1);
    const rank = final?.top.findIndex((row) => row.id === chosen.id) ?? -1;
    if (final?.complete && rank >= 0) {
      lo = final.top.slice(0, rank).reduce((sum, row) => sum + row.p, 0);
      hi = lo + chosen.p;
    }
  }
  let rows = [...preview.rows];
  if (chosen && lo !== undefined && rows.some((row) => row.id === chosen.id)) {
    const tied = rows.filter((row) => row.p === chosen.p);
    const otherTies = tied.filter((row) => row.id !== chosen.id);
    const higher = rows.filter((row) => row.p > chosen.p);
    const lower = rows.filter((row) => row.p < chosen.p);
    const groupStart = higher.reduce((sum, row) => sum + row.p, 0);
    const slot = Math.max(
      0,
      Math.min(otherTies.length, Math.round((lo - groupStart) / Math.max(chosen.p, 1e-30))),
    );
    otherTies.splice(slot, 0, chosen);
    rows = [...higher, ...otherTies, ...lower];
  }
  const slices: Slice[] = [];
  let cursor = 0,
    inserted = false;
  const insertChosen = () => {
    if (!chosen || lo === undefined || hi === undefined || inserted) return;
    if (cursor < lo) slices.push({ text: "other", p: lo - cursor, chosen: false, start: cursor });
    slices.push({ id: chosen.id, text: chosen.text, p: hi - lo, chosen: true, start: lo });
    cursor = hi;
    inserted = true;
  };
  for (const row of rows) {
    if (row.id === chosen?.id && lo !== undefined) {
      insertChosen();
      continue;
    }
    if (!inserted && lo !== undefined && cursor + row.p > lo + 1e-7) insertChosen();
    slices.push({ ...row, chosen: row.id === chosen?.id, start: cursor });
    cursor += row.p;
  }
  insertChosen();
  if (cursor < 1 - 1e-9)
    slices.push({ text: "other", p: 1 - cursor, chosen: false, start: cursor });
  return slices;
}

/** Keep tiny but real chances readable without inflating their probability slices. */
export function chance(probability: number) {
  if (probability > 0 && probability < 1e-6) return "less than 0.0001%";
  return `${new Intl.NumberFormat(undefined, { maximumSignificantDigits: 3 }).format(probability * 100)}%`;
}
