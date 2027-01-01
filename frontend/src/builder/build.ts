import { create } from "zustand";
import { api } from "../api";
import { useLab } from "../store";

export type Spec = Record<string, any>;
export type SizeId = "small" | "medium" | "large";

/** Three sizes to start from. Every other field of the specification stays as it is. */
export const SIZES: { id: SizeId; label: string; layers: number; width: number; heads: number; kv: number }[] = [
  { id: "small", label: "Small", layers: 2, width: 32, heads: 4, kv: 2 },
  { id: "medium", label: "Medium", layers: 4, width: 64, heads: 4, kv: 2 },
  { id: "large", label: "Large", layers: 6, width: 128, heads: 8, kv: 4 },
];

const sizeFields = (id: SizeId, spec: Spec): Spec => {
  const s = SIZES.find((x) => x.id === id)!;
  return {
    num_hidden_layers: s.layers, hidden_size: s.width, num_attention_heads: s.heads, head_dim: s.width / s.heads,
    // GPT-2 style gives every head its own keys and values.
    num_key_value_heads: spec.family === "gpt2" ? s.heads : s.kv,
    ...(spec.arch_mode === "encoder_decoder" ? { decoder_layers: s.layers } : {}),
  };
};

/** The specification with one of the three sizes. A ready-made name says how many layers there are, so it follows. */
export function withSize(spec: Spec, id: SizeId): Spec {
  const next = { ...spec, ...sizeFields(id, spec) };
  if (/^tiny-/.test(String(spec.name))) next.name = String(spec.name).replace(/-\d+l\b/g, `-${next.num_hidden_layers}l`);
  return next;
}

/** Which of the three sizes this is, or null for sizes of the reader's own. */
export const sizeOf = (spec: Spec | null): SizeId | null =>
  !spec ? null : SIZES.find((s) => Object.entries(sizeFields(s.id, spec)).every(([k, v]) => Number(spec[k]) === v))?.id ?? null;

/** What sets each ready-made style apart. The server calls five of them “llama”. */
export const STYLES: Record<string, { name: string; about: string }> = {
  llama_2l_byte: { name: "Llama style", about: "The plan most text models follow. The page starts with it." },
  llama_2l_moe: { name: "Llama style with experts", about: "The last layer holds four small specialists and uses two of them for each token (mixture of experts)." },
  qwen2_2l_byte: { name: "Qwen2 style", about: "Like Llama, with an extra number added in attention, and a separate table for scoring the next token." },
  mistral_2l_window: { name: "Mistral style", about: "Like Llama, but each token only looks back at the last 16 (sliding window)." },
  gpt2_2l_byte: { name: "GPT-2 style", about: "An older plan: it learns a table of positions, and its MLP has no gate." },
  llama_encoder_tiny: { name: "Encoder", about: "Every token sees the whole text, before and after it. It fills in gaps instead of writing on." },
  llama_encdec_tiny: { name: "Encoder and decoder", about: "One part reads a source text, and a second part writes while looking at it, as in translation." },
  llama_ssm_tiny: { name: "State-space", about: "No attention. Each layer keeps a running summary of what came before (SSM)." },
  llama_hybrid_tiny: { name: "Hybrid", about: "State-space layers and attention layers take turns." },
};

type Component = { block: string; name: string; params: number };
export type Block = { key: string; label: string; count: number; kind: "table" | "layer" | "score"; note?: string };

const LAYER = /^(ssm_|attention_|encoder_|decoder_)?layer_(\d+)$/;
const KIND: Record<string, string> = { ssm_: "running summary", attention_: "attention", encoder_: "reads", decoder_: "writes" };
const TABLES: Record<string, string> = {
  token_embeddings: "Token table", source_embeddings: "Token table for reading", target_embeddings: "Token table for writing", position_embeddings: "Position table",
};

/** The blocks to draw, in the order the text goes through them, and how many numbers sit outside them. */
export function buildBlocks(params: { total: number; components: Component[] }): { blocks: Block[]; rest: number } {
  const blocks: Block[] = [];
  for (const c of params.components) {
    const layer = LAYER.exec(c.block);
    if (layer) blocks.push({ key: c.block, label: `Layer ${layer[2]}`, count: c.params, kind: "layer", note: KIND[layer[1] ?? ""] });
    else if (TABLES[c.block]) blocks.push({ key: c.block, label: TABLES[c.block], count: c.params, kind: "table" });
  }
  // The scores come last, whatever order the server lists them in. A shared table holds no numbers of its own.
  for (const c of params.components) {
    if (/^(unembedding|source_output_head|target_output_head)$/.test(c.block)) {
      const which = c.block === "source_output_head" ? " for reading" : c.block === "target_output_head" ? " for writing" : "";
      const block: Block = { key: c.block, label: `Next-token scores${which}`, count: c.params, kind: "score", note: undefined };
      const at = c.block === "source_output_head" ? blocks.findIndex((b) => b.key === "target_embeddings") : -1;
      if (at >= 0) blocks.splice(at, 0, block); else blocks.push(block);
    }
  }
  return { blocks, rest: params.total - blocks.reduce((a, b) => a + b.count, 0) };
}

/** How wide a block is drawn, in percent: wider when each token carries more numbers. */
export const blockWidth = (hidden: number): number => Math.round(Math.min(100, Math.max(36, 36 + 16 * Math.log2(Math.max(1, hidden) / 16))));

/** The choices, the last model made here and the one it replaced. Kept while the reader looks at other pages. */
export const useBuild = create<{ spec: Spec | null; preset: string; created: any; previous: { id: string; name: string } | null }>(() => ({
  spec: null, preset: "", created: null, previous: null,
}));

/** Refresh app-wide model info and session state after switching to a different model. */
export async function syncAfterModelChange(modelRevision: number, modelId?: string | null, after?: () => Promise<void> | void): Promise<void> {
  const st = useLab.getState();
  st.syncModelRevision(modelRevision, modelId);
  const nextInfo = await api.get<any>("/info");
  st.set({ info: nextInfo });
  st.syncModelRevision(nextInfo?.model_revision ?? nextInfo?.model?.model_revision, nextInfo?.model?.model_id ?? nextInfo?.model_id);
  await st.refresh();
  if (after) await after();
}
