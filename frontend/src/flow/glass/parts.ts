import { STEPS, type StepId } from "../journey/steps";
import type { TabId } from "../../store";
import { defaultLayerSlot, endOf, type Kind } from "./moments";
import { rowOf } from "../layerOrder";
export { defaultLayerSlot };

export type PartPageKind = "map" | "model" | "group" | "step";

export type ExploreLink = {
  tab: TabId;
  group: "Explore" | "Tinker";
  label: string;
};

export type PartDef = {
  readonly id: string;
  /** The real technical name shown everywhere. */
  readonly name: string;
  /** Short everyday line explaining what this part does. */
  readonly line: string;
  /** Parent part id, or null for the root map. */
  readonly parent: string | null;
  /** Sibling order within the parent. */
  readonly order: number;
  /** Which of the 29 steps in journey/steps.tsx belong to this part. */
  readonly steps: readonly StepId[];
  /** Which moment on the glass line matches this part. */
  readonly moment: Kind;
  /** Which layout renders this part. */
  readonly page: PartPageKind;
  /** True when the part is not yet backed by an existing step in steps.tsx. */
  readonly isNew?: boolean;
  /** False for side pages (like the model fact sheet) outside the main Next/Back walk. */
  readonly inWalk?: boolean;
  /** Related Explore / Tinker tabs linked from "See also". */
  readonly explore?: readonly ExploreLink[];
  /** Extra search terms, everyday names and questions kept here so search and A to Z stay synced with the tree. */
  readonly synonyms?: readonly string[];
};

/**
 * Single typed tree of every part of the transformer.
 * The map, breadcrumb, child grids, Next/Back walk, hash links, search and A to Z all read from here.
 */
export const PARTS_TREE = [
  {
    id: "transformer",
    name: "Transformer",
    line: "Everything between your text and the next token.",
    parent: null,
    order: 0,
    steps: [] as const,
    moment: "layer",
    page: "map",
    explore: [
      { tab: "overview", group: "Explore", label: "Overview" },
      { tab: "weights", group: "Tinker", label: "Weights" },
    ],
    synonyms: ["architecture", "model", "map", "whole", "overview", "what is a transformer", "big picture"],
  },
  {
    id: "model",
    name: "This model",
    line: "What kind of transformer is loaded, its sizes, and where its learned numbers sit.",
    parent: "transformer",
    order: -1,
    steps: [] as const,
    moment: "layer",
    page: "model",
    inWalk: false,
    explore: [
      { tab: "overview", group: "Explore", label: "Overview" },
      { tab: "weights", group: "Tinker", label: "Weights" },
      { tab: "training", group: "Tinker", label: "Training" },
    ],
    synonyms: [
      "parameters", "weights", "learned numbers", "facts", "sizes", "architecture", "decoder", "decoder-only",
      "how big is it", "where do weights come from", "training",
    ],
  },
  {
    id: "text",
    name: "Your text",
    line: "Your prompt and any chat markers, joined into one string.",
    parent: "transformer",
    order: 1,
    steps: [] as const,
    moment: "words",
    page: "group",
    explore: [{ tab: "tokens", group: "Explore", label: "Tokens" }],
    synonyms: ["input", "context", "context length", "context window", "longest text", "limit", "plain text"],
  },
  {
    id: "prompt",
    name: "Prompt",
    line: "The words you wrote, and any standing instructions.",
    parent: "text",
    order: 1,
    steps: ["text"] as const,
    moment: "words",
    page: "step",
    explore: [{ tab: "tokens", group: "Explore", label: "Tokens" }],
    synonyms: ["what you wrote", "message", "system message", "system prompt", "instructions", "what the model receives"],
  },
  {
    id: "template",
    name: "Chat template",
    line: "Adds markers that show who is speaking.",
    parent: "text",
    order: 2,
    steps: ["wrap"] as const,
    moment: "words",
    page: "step",
    explore: [{ tab: "tokens", group: "Explore", label: "Tokens" }],
    synonyms: ["chatml", "turns", "roles", "im_start", "im_end", "special tokens", "who is speaking", "chat markers", "plain-text mode"],
  },
  {
    id: "openturn",
    name: "Open turn",
    line: "Leaves the last turn unfinished, so the model carries on.",
    parent: "text",
    order: 3,
    steps: ["openturn"] as const,
    moment: "words",
    page: "step",
    explore: [{ tab: "sampling", group: "Explore", label: "Sampling" }],
    synonyms: ["generation prompt", "end of turn", "end marker", "why is the last turn open", "who writes the end marker"],
  },
  {
    id: "tokenizer",
    name: "Tokenizer",
    line: "Cuts the text into tokens, the short pieces in the model’s dictionary.",
    parent: "transformer",
    order: 2,
    steps: ["split"] as const,
    moment: "words",
    page: "step",
    explore: [
      { tab: "tokens", group: "Explore", label: "Tokens" },
      { tab: "training", group: "Tinker", label: "Train a tokenizer" },
    ],
    synonyms: [
      "tokens", "pieces", "bpe", "byte-pair encoding", "merges", "subwords", "special tokens",
      "emoji", "spelling", "why is spelling hard", "leading spaces", "scripts",
    ],
  },
  {
    id: "ids",
    name: "Token IDs",
    line: "Swaps each token for its fixed dictionary number.",
    parent: "transformer",
    order: 3,
    steps: ["ids"] as const,
    moment: "numbers",
    page: "step",
    explore: [{ tab: "tokens", group: "Explore", label: "Tokens" }],
    synonyms: ["vocabulary", "dictionary", "indices", "numbers", "token numbers"],
  },
  {
    id: "embedding",
    name: "Embedding",
    line: "Looks up a row of learned numbers for each token ID.",
    parent: "transformer",
    order: 4,
    steps: ["lookup", "neighbours"] as const,
    moment: "meaning",
    page: "step",
    explore: [
      { tab: "embeddings", group: "Explore", label: "Embeddings" },
      { tab: "weights", group: "Tinker", label: "Weights" },
    ],
    synonyms: [
      "vectors", "meaning", "lookup table", "cosine similarity", "nearest neighbours", "neighbors",
      "similar words", "opposites", "weight tying", "tied embeddings", "weights",
    ],
  },
  {
    id: "stream",
    name: "Residual stream",
    line: "One column per token that every layer reads from and adds onto.",
    parent: "transformer",
    order: 5,
    steps: ["stream"] as const,
    moment: "meaning",
    page: "step",
    explore: [{ tab: "residual", group: "Explore", label: "Residual" }],
    synonyms: ["hidden state", "notepad", "skip connection", "running total", "column"],
  },
  {
    id: "layers",
    name: "All layers",
    line: "Every layer repeats the same two moves, and a guess takes shape.",
    parent: "transformer",
    order: 6,
    steps: ["repeat", "confidence"] as const,
    moment: "layer",
    page: "step",
    explore: [
      { tab: "residual", group: "Explore", label: "Residual" },
      { tab: "surgery", group: "Tinker", label: "Surgery" },
    ],
    synonyms: ["logit lens", "depth", "confidence", "blocks", "early guess", "early reading", "when does it decide"],
  },
  {
    id: "layer",
    name: "Layer",
    line: "Look around, then think. Both results are added onto the stream.",
    parent: "transformer",
    order: 7,
    steps: ["map"] as const,
    moment: "layer",
    page: "group",
    explore: [
      { tab: "residual", group: "Explore", label: "Residual" },
      { tab: "surgery", group: "Tinker", label: "Surgery" },
    ],
    synonyms: ["transformer block", "decoder layer", "two halves", "one layer"],
  },
  {
    id: "norm1",
    name: "Norm before attention",
    line: "Evens out the numbers before attention reads them.",
    parent: "layer",
    order: 1,
    steps: ["norm"] as const,
    moment: "layer",
    page: "step",
    explore: [{ tab: "surgery", group: "Tinker", label: "Surgery" }],
    synonyms: ["rmsnorm", "layernorm", "pre-norm", "normalization", "normalisation", "volume", "epsilon", "gain"],
  },
  {
    id: "attention",
    name: "Attention",
    line: "Each token looks back at itself and earlier tokens and takes what it needs.",
    parent: "layer",
    order: 2,
    steps: [] as const,
    moment: "layer",
    page: "group",
    explore: [{ tab: "attention", group: "Explore", label: "Attention" }],
    synonyms: ["self-attention", "multi-head", "gqa", "grouped-query", "look back", "words talk to each other", "exchange information"],
  },
  {
    id: "qkv",
    name: "Query, key, value",
    line: "Turns each token into a question, a label and an offer.",
    parent: "attention",
    order: 1,
    steps: ["qkv"] as const,
    moment: "layer",
    page: "step",
    explore: [
      { tab: "attention", group: "Explore", label: "Attention" },
      { tab: "weights", group: "Tinker", label: "Weights" },
    ],
    synonyms: ["projections", "wq", "wk", "wv", "gqa", "grouped-query", "shared keys", "ask label offer", "weights"],
  },
  {
    id: "position",
    name: "Position (RoPE)",
    line: "Turns queries and keys by where each token sits in the text.",
    parent: "attention",
    order: 2,
    steps: ["position"] as const,
    moment: "layer",
    page: "step",
    explore: [{ tab: "surgery", group: "Tinker", label: "Surgery" }],
    synonyms: ["rope", "rotary", "positional encoding", "learned positions", "order", "distance", "dials", "word order", "place"],
  },
  {
    id: "scores",
    name: "Scores",
    line: "Compares the query with every earlier key to score each match.",
    parent: "attention",
    order: 3,
    steps: ["scores"] as const,
    moment: "layer",
    page: "step",
    explore: [{ tab: "attention", group: "Explore", label: "Attention" }],
    synonyms: ["dot product", "scaled dot-product", "qk", "match score", "divide by square root"],
  },
  {
    id: "mask",
    name: "Causal mask",
    line: "Blocks future tokens so no token can peek ahead at the answer.",
    parent: "attention",
    order: 4,
    steps: [] as const,
    moment: "layer",
    page: "step",
    isNew: true,
    explore: [
      { tab: "attention", group: "Explore", label: "Attention" },
      { tab: "surgery", group: "Tinker", label: "Surgery" },
    ],
    synonyms: ["triangle", "autoregressive mask", "sliding window", "minus infinity", "no peeking", "future tokens", "hidden tokens"],
  },
  {
    id: "softmax",
    name: "Softmax",
    line: "Turns the match scores into positive shares that add up to 100%.",
    parent: "attention",
    order: 5,
    steps: ["shares"] as const,
    moment: "layer",
    page: "step",
    explore: [{ tab: "attention", group: "Explore", label: "Attention" }],
    synonyms: ["attention weights", "shares", "percentages", "attention softmax", "score to share"],
  },
  {
    id: "sum",
    name: "Weighted sum",
    line: "Blends each earlier token’s value in proportion to its share.",
    parent: "attention",
    order: 6,
    steps: ["blend"] as const,
    moment: "layer",
    page: "step",
    explore: [{ tab: "attention", group: "Explore", label: "Attention" }],
    synonyms: ["value blend", "context vector", "av", "weighted average", "collect values"],
  },
  {
    id: "heads",
    name: "Heads",
    line: "Runs several searches at once, each looking for something different.",
    parent: "attention",
    order: 7,
    steps: ["heads"] as const,
    moment: "layer",
    page: "step",
    explore: [{ tab: "attention", group: "Explore", label: "Attention" }],
    synonyms: ["multi-head", "gqa", "grouped-query", "grouped-query attention", "shared keys and values", "kv heads"],
  },
  {
    id: "map",
    name: "Attention map",
    line: "Shows where every head looks across the text.",
    parent: "attention",
    order: 8,
    steps: [] as const,
    moment: "layer",
    page: "step",
    isNew: true,
    explore: [{ tab: "attention", group: "Explore", label: "Attention" }],
    synonyms: ["attention pattern", "matrix", "grid", "heatmap", "induction head", "attention sink", "first token", "previous token"],
  },
  {
    id: "output",
    name: "Output",
    line: "Joins the heads and mixes them into one update for the stream.",
    parent: "attention",
    order: 9,
    steps: [] as const,
    moment: "layer",
    page: "step",
    isNew: true,
    explore: [
      { tab: "attention", group: "Explore", label: "Attention" },
      { tab: "weights", group: "Tinker", label: "Weights" },
    ],
    synonyms: ["wo", "o_proj", "output projection", "concat", "join heads", "weights"],
  },
  {
    id: "add1",
    name: "Add to the stream",
    line: "Adds attention’s update onto the residual stream.",
    parent: "layer",
    order: 3,
    steps: ["addattn"] as const,
    moment: "layer",
    page: "step",
    explore: [{ tab: "residual", group: "Explore", label: "Residual" }],
    synonyms: ["residual connection", "skip connection", "addition", "add attention", "vector addition"],
  },
  {
    id: "norm2",
    name: "Norm before the MLP",
    line: "Evens out the updated stream before the MLP reads it.",
    parent: "layer",
    order: 4,
    steps: ["norm"] as const,
    moment: "layer",
    page: "step",
    explore: [{ tab: "surgery", group: "Tinker", label: "Surgery" }],
    synonyms: ["rmsnorm", "layernorm", "post-attention norm", "pre-mlp norm", "normalization", "normalisation"],
  },
  {
    id: "mlp",
    name: "MLP",
    line: "Works on each token alone through a wider bank of neurons.",
    parent: "layer",
    order: 5,
    steps: [] as const,
    moment: "layer",
    page: "group",
    explore: [{ tab: "mlp", group: "Explore", label: "MLP" }],
    synonyms: ["feed-forward", "feedforward", "ffn", "neurons", "where are the facts", "facts", "think"],
  },
  {
    id: "widen",
    name: "Widen",
    line: "Opens each token’s numbers up into a wider list of neurons.",
    parent: "mlp",
    order: 1,
    steps: ["mlp"] as const,
    moment: "layer",
    page: "step",
    explore: [
      { tab: "mlp", group: "Explore", label: "MLP" },
      { tab: "weights", group: "Tinker", label: "Weights" },
    ],
    synonyms: ["up_proj", "fc1", "expand", "feed-forward", "ffn", "weights"],
  },
  {
    id: "gate",
    name: "Gate",
    line: "Decides how wide each neuron opens before its signal passes.",
    parent: "mlp",
    order: 2,
    steps: ["neurons"] as const,
    moment: "layer",
    page: "step",
    explore: [{ tab: "mlp", group: "Explore", label: "MLP" }],
    synonyms: ["swiglu", "silu", "gelu", "relu", "activation", "activation curve", "gate_proj", "nonlinearity"],
  },
  {
    id: "neurons",
    name: "Neurons",
    line: "Shows which neurons respond strongly and what tokens they push towards.",
    parent: "mlp",
    order: 3,
    steps: ["neurons"] as const,
    moment: "layer",
    page: "step",
    explore: [{ tab: "mlp", group: "Explore", label: "MLP" }],
    synonyms: ["activations", "features", "facts", "where are the facts", "knowledge", "stored facts", "memories"],
  },
  {
    id: "narrow",
    name: "Narrow",
    line: "Folds the wider neuron list back down to the stream’s width.",
    parent: "mlp",
    order: 4,
    steps: ["addmlp"] as const,
    moment: "layer",
    page: "step",
    explore: [
      { tab: "mlp", group: "Explore", label: "MLP" },
      { tab: "weights", group: "Tinker", label: "Weights" },
    ],
    synonyms: ["down_proj", "fc2", "project down", "shrink", "weights"],
  },
  {
    id: "add2",
    name: "Add to the stream",
    line: "Adds the MLP’s update onto the residual stream to end the layer.",
    parent: "layer",
    order: 6,
    steps: ["addmlp"] as const,
    moment: "layer",
    page: "step",
    explore: [{ tab: "residual", group: "Explore", label: "Residual" }],
    synonyms: ["residual connection", "skip connection", "layer output", "add mlp", "end of layer"],
  },
  {
    id: "finalnorm",
    name: "Final norm",
    line: "One last levelling of the last token before scoring every token.",
    parent: "transformer",
    order: 8,
    steps: [] as const,
    moment: "answer",
    page: "step",
    isNew: true,
    explore: [
      { tab: "residual", group: "Explore", label: "Residual" },
      { tab: "surgery", group: "Tinker", label: "Surgery" },
    ],
    synonyms: ["final rmsnorm", "final layernorm", "ln_f", "model.norm", "last column"],
  },
  {
    id: "unembedding",
    name: "Unembedding",
    line: "Scores every token in the dictionary against the last token’s final list.",
    parent: "transformer",
    order: 9,
    steps: ["match"] as const,
    moment: "answer",
    page: "step",
    explore: [
      { tab: "sampling", group: "Explore", label: "Sampling" },
      { tab: "weights", group: "Tinker", label: "Weights" },
    ],
    synonyms: ["logits", "lm_head", "output head", "tied embeddings", "weight tying", "word scores", "weights"],
  },
  {
    id: "probabilities",
    name: "Softmax",
    line: "Turns the dictionary scores into next-token chances that sum to 100%.",
    parent: "transformer",
    order: 10,
    steps: ["probs"] as const,
    moment: "answer",
    page: "step",
    explore: [{ tab: "sampling", group: "Explore", label: "Sampling" }],
    synonyms: ["probabilities", "chances", "distribution", "long tail", "next-word softmax", "odds"],
  },
  {
    id: "sampling",
    name: "Sampling",
    line: "Shapes the chances with the settings, then picks the next token.",
    parent: "transformer",
    order: 11,
    steps: ["filter"] as const,
    moment: "answer",
    page: "group",
    explore: [{ tab: "sampling", group: "Explore", label: "Sampling" }],
    synonyms: ["temperature", "top-k", "top-p", "min-p", "nucleus", "penalties", "repetition penalty", "logit bias", "filters"],
  },
  {
    id: "draw",
    name: "The draw",
    line: "A random point on the line of chances picks the token.",
    parent: "sampling",
    order: 1,
    steps: ["dice"] as const,
    moment: "answer",
    page: "step",
    explore: [{ tab: "sampling", group: "Explore", label: "Sampling" }],
    synonyms: ["random", "random point", "chance", "dice", "roll", "greedy", "seed", "which part is chance"],
  },
  {
    id: "next",
    name: "Next token",
    line: "The picked token joins the text and becomes part of what the model reads.",
    parent: "transformer",
    order: 12,
    steps: ["append"] as const,
    moment: "answer",
    page: "group",
    explore: [{ tab: "cache", group: "Explore", label: "KV cache" }],
    synonyms: ["autoregressive", "output token", "append", "next word", "chosen word"],
  },
  {
    id: "loop",
    name: "The loop",
    line: "The whole trip is made again for every single token.",
    parent: "next",
    order: 1,
    steps: ["loop"] as const,
    moment: "answer",
    page: "step",
    explore: [{ tab: "sampling", group: "Explore", label: "Sampling" }],
    synonyms: ["generation loop", "autoregression", "generate", "plan", "no plan", "word by word"],
  },
  {
    id: "cache",
    name: "KV cache",
    line: "Keeps every earlier token’s keys and values so only the new one runs.",
    parent: "next",
    order: 2,
    steps: ["memory"] as const,
    moment: "answer",
    page: "step",
    explore: [{ tab: "cache", group: "Explore", label: "KV cache" }],
    synonyms: ["kv cache", "memory", "how does it remember", "remember", "prefill", "decode", "long-term memory"],
  },
  {
    id: "stopping",
    name: "Stopping",
    line: "The end marker, a limit or a stop phrase ends the reply.",
    parent: "next",
    order: 3,
    steps: [] as const,
    moment: "answer",
    page: "step",
    isNew: true,
    explore: [{ tab: "sampling", group: "Explore", label: "Sampling" }],
    synonyms: [
      "stop", "end", "eos", "end of text", "end marker", "stop phrase", "length limit", "max tokens",
      "why does it stop", "when does it stop", "how does it know when to stop",
    ],
  },
] as const satisfies readonly PartDef[];

export type Part = (typeof PARTS_TREE)[number];
export type PartId = Part["id"];

export type TermFeature =
  | "rope"
  | "learned_positions"
  | "rmsnorm"
  | "layernorm"
  | "gqa"
  | "gated_mlp"
  | "swiglu"
  | "silu"
  | "gelu"
  | "relu"
  | "tied_embeddings"
  | "untied_head"
  | "sliding_window"
  | "moe";

export type ModelArchSnapshot = {
  norm_kind?: string;
  position_scheme?: string;
  supports_rope?: boolean;
  supports_gate?: boolean;
  tied_embeddings?: boolean;
  n_heads?: number;
  n_kv_heads?: number;
  activation?: string;
  moe_layers?: number[] | number;
  variant?: { local_mask?: { sliding_window?: number | null } | null; moe?: unknown } | null;
};

/** True when the loaded model uses a feature; returns true if architecture info has not loaded yet. */
export function isFeatureUsed(feature: TermFeature | undefined, arch: ModelArchSnapshot | null | undefined): boolean {
  if (!feature || !arch) return true;
  const act = String(arch.activation ?? "").toLowerCase();
  const norm = String(arch.norm_kind ?? "").toLowerCase();
  const rope = arch.supports_rope ?? (arch.position_scheme ? arch.position_scheme === "rope" : undefined);
  const gated = arch.supports_gate;
  const nHeads = Number(arch.n_heads ?? 0);
  const nKv = Number(arch.n_kv_heads ?? nHeads);
  const hasMoe = Array.isArray(arch.moe_layers) ? arch.moe_layers.length > 0 : Boolean(arch.moe_layers || arch.variant?.moe);
  const hasWindow = Boolean(arch.variant?.local_mask?.sliding_window);

  switch (feature) {
    case "rope": return rope !== false;
    case "learned_positions": return rope === false || arch.position_scheme === "learned_absolute_table";
    case "rmsnorm": return norm ? norm !== "layernorm" : true;
    case "layernorm": return norm === "layernorm";
    case "gqa": return nHeads > 0 ? nKv < nHeads : true;
    case "gated_mlp": return gated !== false;
    case "swiglu": return gated !== false && (!act || act.includes("silu") || act.includes("swiglu") || act.includes("swish"));
    case "silu": return !act || act.includes("silu") || act.includes("swish");
    case "gelu": return act.includes("gelu");
    case "relu": return act.includes("relu");
    case "tied_embeddings": return arch.tied_embeddings !== false;
    case "untied_head": return arch.tied_embeddings === false;
    case "sliding_window": return hasWindow;
    case "moe": return hasMoe;
  }
}

export type TermDef = {
  readonly id: string;
  /** The technical or everyday term as a reader meets it. */
  readonly name: string;
  /** One plain sentence explaining this specific term. */
  readonly line: string;
  /** The part page that explains this term. */
  readonly partId: PartId;
  /** Optional `<summary>` prefix on that part page to open and scroll to. */
  readonly section?: string;
  /** Extra search words / alternate spellings for this term. */
  readonly aliases?: readonly string[];
  /** Optional feature flag so A to Z and search can mark terms not used by the loaded model. */
  readonly feature?: TermFeature;
};

/**
 * Every bold term readers meet across the pages, kept right next to PARTS_TREE in one place.
 * Both the A to Z directory and "Find a part" / Ctrl K read from here alongside PARTS_TREE.
 */
export const TERMS = [
  {
    id: "term:activation",
    name: "Activation curve",
    line: "A bent curve applied to each neuron so strong matches pass and weak ones fade.",
    partId: "gate",
    section: "Which curve",
    aliases: ["activation function", "nonlinearity", "curve"],
  },
  {
    id: "term:attention-sink",
    name: "Attention sink",
    line: "The first token often catches spare attention share when a head has little else to copy.",
    partId: "softmax",
    section: "Why the first token often wins",
    aliases: ["first token", "sink"],
  },
  {
    id: "term:autoregression",
    name: "Autoregression",
    line: "Feeding each picked token back in as input to predict the next one, one token at a time.",
    partId: "loop",
    section: "What happens",
    aliases: ["autoregressive", "word by word"],
  },
  {
    id: "term:bpe",
    name: "BPE (byte-pair encoding)",
    line: "The method that builds the tokenizer’s dictionary by repeatedly merging common pairs of tokens.",
    partId: "tokenizer",
    section: "How a word is put together",
    aliases: ["byte-pair encoding", "byte pair encoding", "merge", "merges"],
  },
  {
    id: "term:bytes",
    name: "Bytes (byte-level BPE)",
    line: "Any character outside the dictionary falls back to its raw UTF-8 bytes so nothing fails.",
    partId: "tokenizer",
    section: "Emoji and other scripts",
    aliases: ["utf-8", "part of a character", "emoji", "other scripts"],
  },
  {
    id: "term:context-window",
    name: "Context window",
    line: "The longest text (in tokens) the model can read at once; also called context length.",
    partId: "text",
    section: "How long can a text be?",
    aliases: ["context length", "max tokens", "maximum length", "longest text"],
  },
  {
    id: "term:cosine-similarity",
    name: "Cosine similarity",
    line: "Measures how closely two lists of numbers point in the same direction, ignoring their strength.",
    partId: "embedding",
    section: "Which rows are closest?",
    aliases: ["nearest neighbours", "nearest neighbors", "similar words", "direction"],
  },
  {
    id: "term:decode",
    name: "Decode step",
    line: "Running only the newest token through the layers by reusing earlier tokens from the KV cache.",
    partId: "cache",
    section: "What does it save?",
    aliases: ["decode", "decoding"],
  },
  {
    id: "term:decoder-only",
    name: "Decoder-only transformer",
    line: "A transformer that reads left to right with a causal mask and predicts one next token at a time.",
    partId: "model",
    section: "How a decoder-only transformer differs",
    aliases: ["decoder", "encoder", "encoder-decoder"],
  },
  {
    id: "term:dot-product",
    name: "Dot product",
    line: "Multiply matching entries of two lists and add the products up to measure how well they agree.",
    partId: "scores",
    section: "The exact maths",
    aliases: ["scaled dot-product", "scaled dot product", "inner product", "multiply and add"],
  },
  {
    id: "term:embedding-table",
    name: "Embedding table",
    line: "The learned table holding one list of numbers for every token ID in the vocabulary.",
    partId: "embedding",
    section: "What happens",
    aliases: ["lookup table", "wte"],
  },
  {
    id: "term:eos",
    name: "End marker (EOS)",
    line: "A special token the model can pick as its next token to signal that its reply is finished.",
    partId: "stopping",
    section: "What happens",
    aliases: ["end of text", "end of turn", "eos", "im_end", "endoftext"],
  },
  {
    id: "term:ffn",
    name: "Feed-forward network (FFN)",
    line: "Another name for the MLP half of a layer, which works on each token alone.",
    partId: "mlp",
    section: "What happens",
    aliases: ["feedforward", "feed forward", "multilayer perceptron"],
  },
  {
    id: "term:gelu",
    name: "GELU",
    line: "A smooth activation curve used in plain MLPs such as GPT-2.",
    partId: "gate",
    section: "Which curve",
    aliases: ["gelu_new", "gaussian error linear unit"],
    feature: "gelu",
  },
  {
    id: "term:generation-prompt",
    name: "Generation prompt",
    line: "The opening marker of the assistant’s unfinished turn that cues the model to reply.",
    partId: "openturn",
    section: "What happens",
    aliases: ["open turn marker"],
  },
  {
    id: "term:greedy",
    name: "Greedy mode",
    line: "Skips the random draw and always picks the single token with the highest score.",
    partId: "draw",
    section: "What happens",
    aliases: ["greedy", "argmax", "temperature 0", "deterministic"],
  },
  {
    id: "term:gqa",
    name: "Grouped-query attention (GQA)",
    line: "Several query heads share one key and value head to shrink the KV cache.",
    partId: "qkv",
    section: "Shared keys and values",
    aliases: ["gqa", "grouped query", "shared keys", "kv heads"],
    feature: "gqa",
  },
  {
    id: "term:hidden-state",
    name: "Hidden state",
    line: "The list of numbers carried by a token at any point in the residual stream.",
    partId: "stream",
    section: "What happens",
    aliases: ["activation vector", "state", "residual vector"],
  },
  {
    id: "term:induction-heads",
    name: "Induction heads",
    line: "Attention heads that spot a repeated token and copy whatever came right after it earlier.",
    partId: "heads",
    section: "Heads that spot a repeat",
    aliases: ["induction head", "repeat", "copy head"],
  },
  {
    id: "term:key",
    name: "Key",
    line: "The label each token wears in attention so later queries can test whether it matches.",
    partId: "qkv",
    section: "What happens",
    aliases: ["keys", "k_proj", "wk"],
  },
  {
    id: "term:layernorm",
    name: "LayerNorm",
    line: "Centres a token’s numbers around zero, scales them to standard size, and applies a gain and bias.",
    partId: "norm1",
    section: "RMSNorm or LayerNorm?",
    aliases: ["layer norm", "layer normalization", "layer normalisation", "ln_1", "ln_2", "ln_f"],
    feature: "layernorm",
  },
  {
    id: "term:learned-positions",
    name: "Learned position embeddings",
    line: "A learned table with one vector per place (0, 1, 2…) added to token embeddings at the start.",
    partId: "position",
    section: "What happens",
    aliases: ["learned positions", "wpe", "absolute positions", "position table"],
    feature: "learned_positions",
  },
  {
    id: "term:logit-bias",
    name: "Logit bias",
    line: "A manual boost or ban added to specific tokens’ scores before sampling.",
    partId: "sampling",
    section: "Step by step",
    aliases: ["bans and boosts", "ban a word", "boost a word"],
  },
  {
    id: "term:logit-lens",
    name: "Logit lens",
    line: "Reading an early layer’s stream through the final norm and unembedding to see its current guess.",
    partId: "layers",
    section: "What happens",
    aliases: ["early guess", "early reading", "layer guess"],
  },
  {
    id: "term:logits",
    name: "Logits",
    line: "The raw, unscaled match scores the unembedding gives to every token in the dictionary.",
    partId: "unembedding",
    section: "What happens",
    aliases: ["raw scores", "word scores", "score"],
  },
  {
    id: "term:merge",
    name: "Merge (BPE)",
    line: "A learned rule in a BPE tokenizer that joins two adjacent tokens into one longer token.",
    partId: "tokenizer",
    section: "How a word is put together",
    aliases: ["bpe merge", "merges", "merge rank"],
  },
  {
    id: "term:min-p",
    name: "Min-p",
    line: "Drops any token whose chance is below a chosen fraction of the favourite’s chance.",
    partId: "sampling",
    section: "Step by step",
    aliases: ["min p", "min_p"],
  },
  {
    id: "term:moe",
    name: "Mixture of experts (MoE)",
    line: "Replaces one wide MLP with several smaller experts and routes each token to only a few of them.",
    partId: "mlp",
    section: "What happens",
    aliases: ["moe", "experts", "router"],
    feature: "moe",
  },
  {
    id: "term:mha",
    name: "Multi-head attention",
    line: "Running several attention heads in parallel, each with its own query, key and value tables.",
    partId: "heads",
    section: "What happens",
    aliases: ["mha", "multi head"],
  },
  {
    id: "term:mlp-long",
    name: "Multilayer perceptron",
    line: "The full name of the MLP: widen, apply a gate or curve, then narrow back to the stream width.",
    partId: "mlp",
    section: "What happens",
    aliases: ["perceptron"],
  },
  {
    id: "term:output-projection",
    name: "Output projection",
    line: "The learned table (W_O) that mixes all attention heads’ findings into one stream update.",
    partId: "output",
    section: "What happens",
    aliases: ["o_proj", "wo", "c_proj"],
  },
  {
    id: "term:output-table",
    name: "Output table (LM head)",
    line: "A separate table of learned token vectors used only at unembedding when embeddings are not tied.",
    partId: "unembedding",
    section: "A table of its own",
    aliases: ["lm_head", "lm head", "untied head"],
    feature: "untied_head",
  },
  {
    id: "term:parameters",
    name: "Parameters (weights)",
    line: "The fixed learned numbers stored in the model’s tables; they are set during training and stay fixed while you chat.",
    partId: "model",
    section: "Where do the learned numbers come from?",
    aliases: ["weights", "learned numbers", "model size", "training"],
  },
  {
    id: "term:prefill",
    name: "Prefill",
    line: "The first pass that runs every prompt token through the layers and fills the KV cache.",
    partId: "cache",
    section: "What does it save?",
    aliases: ["prompt pass"],
  },
  {
    id: "term:pre-norm",
    name: "Pre-norm",
    line: "Normalising the stream before attention and before the MLP, while keeping the stream itself untouched.",
    partId: "norm1",
    section: "What happens",
    aliases: ["prenorm", "pre norm"],
  },
  {
    id: "term:probabilities",
    name: "Probabilities",
    line: "Next-token chances between 0% and 100% that add up to 100%, produced by softmax from the logits.",
    partId: "probabilities",
    section: "What happens",
    aliases: ["chances", "distribution", "odds"],
  },
  {
    id: "term:query",
    name: "Query",
    line: "The question a token asks in attention to find which earlier tokens are useful to it.",
    partId: "qkv",
    section: "What happens",
    aliases: ["queries", "q_proj", "wq"],
  },
  {
    id: "term:relu",
    name: "ReLU",
    line: "An activation curve that turns negative numbers to zero and leaves positive numbers unchanged.",
    partId: "gate",
    section: "Which curve",
    aliases: ["rectified linear"],
    feature: "relu",
  },
  {
    id: "term:repetition-penalty",
    name: "Repetition penalty",
    line: "Lowers the score of tokens that already appeared in the text so the model repeats itself less.",
    partId: "sampling",
    section: "Step by step",
    aliases: ["frequency penalty", "presence penalty", "no repeat ngram"],
  },
  {
    id: "term:residual-connection",
    name: "Residual connection",
    line: "Adding each half’s update back onto its input so earlier information stays intact across layers.",
    partId: "add1",
    section: "What happens",
    aliases: ["skip connection", "shortcut", "residual add"],
  },
  {
    id: "term:rmsnorm",
    name: "RMSNorm",
    line: "Scales a token’s list by its root-mean-square size and multiplies by a learned gain, without subtracting the mean.",
    partId: "norm1",
    section: "RMSNorm or LayerNorm?",
    aliases: ["rms norm", "root mean square"],
    feature: "rmsnorm",
  },
  {
    id: "term:rope",
    name: "RoPE (rotary position embedding)",
    line: "Turns pairs of numbers in each query and key by an angle proportional to the token’s place in the text.",
    partId: "position",
    section: "What happens",
    aliases: ["rope", "rotary position", "rotary", "theta"],
    feature: "rope",
  },
  {
    id: "term:seed",
    name: "Seed",
    line: "The starting number for the random generator; the same text, settings and seed produce the same draw.",
    partId: "draw",
    section: "Chance, but repeatable",
    aliases: ["random seed", "repeatable"],
  },
  {
    id: "term:silu",
    name: "SiLU",
    line: "A smooth activation curve (x times sigmoid of x) used inside SwiGLU gates.",
    partId: "gate",
    section: "The exact maths",
    aliases: ["swish"],
    feature: "silu",
  },
  {
    id: "term:sliding-window",
    name: "Sliding window",
    line: "An attention mask limit that lets each token look back only a fixed number of places.",
    partId: "mask",
    section: "Why a square is blocked",
    aliases: ["local attention", "window"],
    feature: "sliding_window",
  },
  {
    id: "term:special-token",
    name: "Special token",
    line: "A reserved token such as a turn marker or end marker that the tokenizer never splits.",
    partId: "template",
    section: "The markers, one by one",
    aliases: ["special tokens", "im_start", "im_end", "markers"],
  },
  {
    id: "term:stop-phrase",
    name: "Stop phrase",
    line: "A chosen piece of text that immediately ends generation as soon as the model writes it.",
    partId: "stopping",
    section: "What happens",
    aliases: ["stop sequence", "stop string"],
  },
  {
    id: "term:strength",
    name: "Strength of a list",
    line: "One number for a whole list: the bigger its numbers, the stronger it is. In maths, its norm.",
    partId: "add1",
    section: "What happens",
    aliases: ["strong", "size of a list", "l2 norm", "vector length", "magnitude"],
  },
  {
    id: "term:swiglu",
    name: "SwiGLU",
    line: "A gated MLP where one widened list passes through SiLU and multiplies a second content list.",
    partId: "gate",
    section: "What happens",
    aliases: ["gated mlp", "gate_proj"],
    feature: "swiglu",
  },
  {
    id: "term:system-prompt",
    name: "System prompt",
    line: "Standing instructions placed before your message in the chat template.",
    partId: "prompt",
    section: "What is the system message?",
    aliases: ["system message", "instructions"],
  },
  {
    id: "term:temperature",
    name: "Temperature",
    line: "Divides every score before softmax: below 1 sharpens the lead, above 1 gives lower-scoring tokens more chance.",
    partId: "sampling",
    section: "Step by step",
    aliases: ["temp"],
  },
  {
    id: "term:token",
    name: "Token",
    line: "One short piece of text (a word, part of a word, punctuation or marker) from the model’s dictionary.",
    partId: "tokenizer",
    section: "What happens",
    aliases: ["tokens", "subword", "piece"],
  },
  {
    id: "term:top-k",
    name: "Top-k",
    line: "Keeps only the k highest-scoring tokens and drops every other token before the draw.",
    partId: "sampling",
    section: "Step by step",
    aliases: ["top k", "top_k"],
  },
  {
    id: "term:top-p",
    name: "Top-p (nucleus sampling)",
    line: "Keeps the smallest set of top tokens whose chances add up to p and drops the long tail.",
    partId: "sampling",
    section: "Step by step",
    aliases: ["top p", "top_p", "nucleus", "nucleus sampling"],
  },
  {
    id: "term:value",
    name: "Value",
    line: "The offer each token holds in attention; the weighted sum blends these offers into the update.",
    partId: "qkv",
    section: "What happens",
    aliases: ["values", "v_proj", "wv"],
  },
  {
    id: "term:vocabulary",
    name: "Vocabulary",
    line: "The fixed dictionary of all tokens a model knows, each with one permanent ID number.",
    partId: "ids",
    section: "What happens",
    aliases: ["vocab", "dictionary", "vocab size"],
  },
  {
    id: "term:weight-tying",
    name: "Weight tying (tied embeddings)",
    line: "Reusing the same embedding table on the way in and at unembedding on the way out.",
    partId: "unembedding",
    section: "The same table as at the start",
    aliases: ["tied embeddings", "tied head", "shared table"],
    feature: "tied_embeddings",
  },
  {
    id: "term:weights",
    name: "Weights",
    line: "The learned numbers inside every table of the model, also called parameters.",
    partId: "model",
    section: "Where do the learned numbers come from?",
    aliases: ["parameters", "learned numbers"],
  },
] as const satisfies readonly TermDef[];

export type Term = (typeof TERMS)[number];

// Build-time guarantee: every one of the 29 steps in journey/steps.tsx belongs to at least one part.
type CoveredStepId = (typeof PARTS_TREE)[number]["steps"][number];
type UncoveredStepId = Exclude<StepId, CoveredStepId>;
const _ALL_STEPS_COVERED: [UncoveredStepId] extends [never] ? true : never = true;
void _ALL_STEPS_COVERED;

/** Runtime verification that every step in STEPS (or a provided list) is mapped to at least one part. */
export function findUncoveredSteps(stepIds: readonly string[] = STEPS.map((s) => s.id)): string[] {
  const covered = new Set<string>();
  for (const p of PARTS_TREE) for (const s of p.steps) covered.add(s);
  return stepIds.filter((id) => !covered.has(id));
}

export const partById: Record<PartId, Part> = Object.fromEntries(
  PARTS_TREE.map((p) => [p.id, p]),
) as Record<PartId, Part>;

export const isPartId = (id: string): id is PartId => id in partById;

/** Children of a part in display order (excludes side pages like the model fact page). */
const inWalk = (p: PartDef) => p.inWalk !== false;

export function childrenOf(id: PartId): Part[] {
  return PARTS_TREE.filter((p) => p.parent === id && inWalk(p)).sort((a, b) => a.order - b.order);
}

/** Parent part id, or null for the root map. */
export function parentOf(id: PartId): PartId | null {
  const p = partById[id].parent;
  return p && isPartId(p) ? p : null;
}

/** Ancestors from root ("transformer") down to `id`, inclusive. */
export function trailOf(id: PartId): PartId[] {
  const out: PartId[] = [];
  let cur: PartId | null = id;
  while (cur) {
    out.unshift(cur);
    cur = parentOf(cur);
  }
  return out;
}

/** True when the part lives at or inside a specific layer (so its URL includes `layer-N`). */
export function isLayerScoped(id: PartId): boolean {
  return id === "layer" || trailOf(id).includes("layer");
}

/**
 * Depth-first pre-order walk of the transformer tree.
 * Visits siblings in order, descending into each parent's children before moving to its next sibling,
 * so pressing Next from the first part reaches the last and visits every tree part once.
 */
export const WALK_ORDER: readonly PartId[] = (() => {
  const out: PartId[] = [];
  const visit = (id: PartId) => {
    out.push(id);
    for (const child of childrenOf(id)) visit(child.id);
  };
  visit("transformer");
  return out;
})();

export function nextPart(id: PartId): PartId | null {
  if (id === "model") return "text";
  const i = WALK_ORDER.indexOf(id);
  return i >= 0 && i + 1 < WALK_ORDER.length ? WALK_ORDER[i + 1] : null;
}

export function prevPart(id: PartId): PartId | null {
  if (id === "model") return "transformer";
  const i = WALK_ORDER.indexOf(id);
  return i > 0 ? WALK_ORDER[i - 1] : null;
}

/** What happens inside a layer, in the order it runs. Most models even the numbers out before each half, some after it. */
export const layerOrder = (normPlacement?: unknown): string[] =>
  normPlacement === "post"
    ? ["attention", "add", "norm", "MLP", "add", "norm"]
    : ["norm", "attention", "add", "norm", "MLP", "add"];

/** Position among siblings of the same parent (1-based), or null for root/side pages. */
export function siblingInfo(id: PartId): { index: number; total: number; parent: PartId } | null {
  const parent = parentOf(id);
  if (!parent || !inWalk(partById[id])) return null;
  const sibs = childrenOf(parent);
  const idx = sibs.findIndex((s) => s.id === id);
  return idx >= 0 ? { index: idx + 1, total: sibs.length, parent } : null;
}

/** Display name for a part, filling in the live layer number when appropriate. */
export function partLabel(id: PartId, layerNum?: number | string): string {
  if (id === "layer") return layerNum !== undefined ? `Layer ${layerNum}` : "Layer";
  return partById[id].name;
}

/** Primary part in the tree for any of the 29 journey steps. */
const SHARED_STEP_PART: Partial<Record<StepId, PartId>> = {
  norm: "norm1",
  neurons: "neurons",
  addmlp: "add2",
};

export function partForStep(stepId: string): PartId {
  const pinned = SHARED_STEP_PART[stepId as StepId];
  if (pinned) return pinned;
  const owner = PARTS_TREE.find((p) => (p.steps as readonly string[]).includes(stepId));
  return owner ? owner.id : "transformer";
}

/** Glass-line moment index matching a part, preserving the active layer slot. */
export function momentForPart(id: PartId, slot: number, layers: number): number {
  const kind = partById[id].moment;
  switch (kind) {
    case "words": return 0;
    case "numbers": return 1;
    case "meaning": return 2;
    case "layer": return layers > 0 ? 3 + Math.max(0, Math.min(slot, layers - 1)) : 2;
    case "answer": return endOf(layers);
  }
}

/** The part opened when clicking the context button on a moment of the glass line. */
export function partForMoment(kind: Kind): PartId {
  switch (kind) {
    case "words": return "tokenizer";
    case "numbers": return "ids";
    case "meaning": return "embedding";
    case "layer": return "layer";
    case "answer": return "sampling";
  }
}

/** True for attention and its steps, where a link can also carry the chosen head. */
export function isHeadScoped(id: PartId): boolean {
  return trailOf(id).includes("attention");
}

/** True for the MLP and its steps, where a link can also carry the neuron being followed. */
export function isNeuronScoped(id: PartId): boolean {
  return trailOf(id).includes("mlp");
}

/** True for the parts where one candidate for the next word is followed. */
export function isWordScoped(id: PartId): boolean {
  return id === "unembedding" || id === "probabilities" || trailOf(id).includes("sampling");
}

/** Build the canonical `#flow/...` hash for a part (with its layer, and the head, neuron or candidate word when one was picked). */
export function partToHash(id: PartId, layerNum = 0, head: number | null = null, neuron: number | null = null, word: number | null = null, time = 0): string {
  if (id === "transformer") return "#flow/transformer";
  if (id === "model") return "#flow/model";
  const trail = trailOf(id).slice(1); // drop "transformer"
  const segs = trail.map((seg) => (seg === "layer" ? `layer-${layerNum}${time ? `-time-${time + 1}` : ""}` : seg));
  const pick = head !== null && isHeadScoped(id) ? `?head=${head}` : neuron !== null && isNeuronScoped(id) ? `?neuron=${neuron}`
    : word !== null && isWordScoped(id) ? `?word=${word}` : "";
  return `#flow/${segs.join("/")}${pick}`;
}

/** Sent when the Flow tab is pressed while Flow is already open. */
export const FLOW_HOME = "glassbox:flow-home";

/** True for `#flow/a-z` or `#flow/glossary`. */
export function isAzHash(rawHash: string): boolean {
  const clean = rawHash.replace(/^#/, "").split("?")[0].replace(/\/+$/, "").toLowerCase();
  return clean === "flow/a-z" || clean === "flow/glossary";
}

/** The head named in a link such as `#flow/layer-13/attention/scores?head=6`, or null. */
export function headFromHash(rawHash: string): number | null {
  const m = /[?&]head=(\d+)(?:&|$)/.exec(rawHash);
  return m ? Number(m[1]) : null;
}

/** The neuron named in a link such as `#flow/layer-13/mlp/gate?neuron=691`, or null. */
export function neuronFromHash(rawHash: string): number | null {
  const m = /[?&]neuron=(\d+)(?:&|$)/.exec(rawHash);
  return m ? Number(m[1]) : null;
}

/** The token id of the candidate named in a link such as `#flow/sampling?word=788`, or null. */
export function wordFromHash(rawHash: string): number | null {
  const m = /[?&]word=(\d+)(?:&|$)/.exec(rawHash);
  return m ? Number(m[1]) : null;
}

export type ParsedFlowHash = {
  partId: PartId;
  layerNum: number | null;
  /** Only for a layer that runs more than once: how often it already ran before this place. */
  time?: number;
};

const SEGMENT_ALIASES: Record<string, PartId> = {
  "norm-1": "norm1",
  "norm-2": "norm2",
  "add-1": "add1",
  "add-2": "add2",
  "open-turn": "openturn",
  "final-norm": "finalnorm",
  "kv-cache": "cache",
};

/** Parse a `#flow/...` location hash into a part id and optional requested layer number. */
export function parseFlowHash(rawHash: string): ParsedFlowHash | null {
  const clean = rawHash.replace(/^#/, "").split("?")[0].replace(/\/+$/, "");
  if (!clean.toLowerCase().startsWith("flow/")) return null;
  const segs = clean.slice(5).split("/").filter(Boolean).map((s) => s.toLowerCase());
  if (!segs.length) return null;

  const first = segs[0];
  if (first === "walk" || first === "glass") return null;
  if (first === "transformer") return { partId: "transformer", layerNum: null };
  if (first === "model") return { partId: "model", layerNum: null };

  // Layer-scoped path: #flow/layer-13, #flow/layer-13/attention/scores, etc.
  const layerMatch = /^layer-(-?\d+)(?:-time-(\d+))?$/.exec(first);
  if (layerMatch) {
    const layerNum = Number(layerMatch[1]), again = Number(layerMatch[2] ?? 1) - 1;
    const time = again > 0 ? { time: again } : {};
    if (segs.length === 1) return { partId: "layer", layerNum, ...time };
    const lastSeg = segs[segs.length - 1];
    const resolved = SEGMENT_ALIASES[lastSeg] ?? lastSeg;
    if (isPartId(resolved) && isLayerScoped(resolved)) {
      return { partId: resolved, layerNum, ...time };
    }
    // Check if an intermediate segment matches (e.g. partial known path)
    for (let i = segs.length - 1; i >= 1; i--) {
      const cand = SEGMENT_ALIASES[segs[i]] ?? segs[i];
      if (isPartId(cand) && isLayerScoped(cand)) return { partId: cand, layerNum, ...time };
    }
    return { partId: "layer", layerNum, ...time };
  }

  // Non-layer nested path (e.g. #flow/next/cache) or top-level part (#flow/sampling, #flow/cache)
  const lastSeg = segs[segs.length - 1];
  const resolved = SEGMENT_ALIASES[lastSeg] ?? lastSeg;
  if (isPartId(resolved)) {
    return { partId: resolved, layerNum: null };
  }
  return null;
}

/**
 * Find the nearest existing layer slot for a requested layer number.
 * `flowLayers` is `flow.layers`, where index 0 is the embedding row before layer 0
 * and indices 1..N are the active layers (slot = index - 1).
 */
export function nearestLayerSlot(
  flowLayers: readonly { layer: number }[],
  requestedLayer: number,
  time = 0,
): { slot: number; layer: number } {
  const active = flowLayers.slice(1);
  const row = rowOf(active, requestedLayer, time);
  if (row >= 0) return { slot: row, layer: requestedLayer };
  if (!active.length) return { slot: 0, layer: 0 };
  let bestSlot = 0;
  let bestDiff = Math.abs(active[0].layer - requestedLayer);
  for (let i = 1; i < active.length; i++) {
    const diff = Math.abs(active[i].layer - requestedLayer);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestSlot = i;
    }
  }
  return { slot: bestSlot, layer: active[bestSlot].layer };
}
