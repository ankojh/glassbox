import type { ModelShape } from "../model/shape";
import { useLab, type TabId } from "../store";
import { useUi } from "./store";

/** Said where Sampling has none of its tools. */
const NO_SAMPLING = "This page picks the next token of an ordinary text model.";

/** Every page, in the order of the menus. */
export const DESTINATIONS: { id: TabId; title: string; desc: string }[] = [
  { id: "flow", title: "Flow", desc: "Follow one prediction step by step, from your text to the next token" },
  { id: "debug", title: "Debug", desc: "Run the model one real operation at a time and pause where you like" },
  { id: "overview", title: "Overview", desc: "The model’s architecture on one map, its size, and a 3D skyline" },
  { id: "tokens", title: "Tokens", desc: "See your text cut into tokens and their ID numbers, with byte-pair encoding (BPE)" },
  { id: "embeddings", title: "Embeddings", desc: "The list of numbers (vector) each token starts as, and its nearest neighbours" },
  { id: "attention", title: "Attention", desc: "Which tokens each token looks at, head by head, and what changes without a head" },
  { id: "mlp", title: "MLP", desc: "The small network (multi-layer perceptron) that works on each token alone, and its neurons" },
  { id: "residual", title: "Residual", desc: "Watch the guess change layer by layer: logit lens, steering and direct attribution" },
  { id: "cache", title: "KV cache", desc: "The saved keys and values (KV) that spare the model from redoing earlier tokens" },
  { id: "sampling", title: "Sampling", desc: "How the next token is picked: temperature, top-k, top-p and a random draw" },
  { id: "weights", title: "Weights", desc: "Look at, edit or shrink (quantize) the model’s learned numbers" },
  { id: "surgery", title: "Surgery", desc: "Switch parts off or reorder them: norms, positions (RoPE), causal mask and layers" },
  { id: "builder", title: "Model builder", desc: "Create, save and reload a tiny model of your own" },
  { id: "training", title: "Training", desc: "Teach the model with small gradient steps and measure what changed" },
  { id: "experiments", title: "Experiments", desc: "Compare with and without edits, swap activations (patching) and see which tokens mattered" },
  { id: "learn", title: "Learn", desc: "Start at the beginning, or look up any term, formula or tool" },
  { id: "tour", title: "Guided tour", desc: "Short hands-on lessons that lead you through the tools" },
];

type Entry = {
  id: string;
  tab: TabId;
  group: string;
  label: string;
  /** Other words people search for. */
  words: string;
  /** Other names it goes by, which find it as surely as its label does. */
  names?: readonly string[];
  /** Set when the page leaves this section out for encoders and state-space models. Says why, in plain words. */
  textOnly?: string;
};

/**
 * The places a reader can go to directly inside a tab, in the order the page has them. Command search, Learn and lesson
 * steps use these ids, and so do the lists under the headings of Training and Experiments. Going to one never runs anything.
 */
export const SECTIONS = [
  { id: "quick-training", tab: "training", group: "Start here", label: "Quick training", words: "train teach the model something fact text learning rate steps adam sgd fine-tune" },
  { id: "forgetting", tab: "training", group: "Start here", label: "Check what it forgot", words: "did it forget anything catastrophic forgetting measure loss perplexity" },
  { id: "evaluation", tab: "training", group: "Start here", label: "Evaluation and checkpoints", words: "evaluate held-out compare checkpoint snapshot calibration accuracy" },
  { id: "corpus", tab: "training", group: "Prepare text", label: "Training corpus", words: "data dataset import split duplicates local file" },
  { id: "tokenizer", tab: "training", group: "Prepare text", label: "Train a tokenizer", words: "vocabulary byte pair encoding bpe merges" },
  { id: "batches", tab: "training", group: "Prepare text", label: "Batches and masks", words: "training batches targets padding packing" },
  { id: "loss", tab: "training", group: "One update", label: "Training loss", words: "scalar cross entropy label smoothing" },
  { id: "backward", tab: "training", group: "One update", label: "Backward pass", words: "backpropagation gradient reverse" },
  {
    id: "optimizer", tab: "training", group: "One update", label: "Optimizer step", words: "adamw sgd momentum weight decay update inspector",
    textOnly: "It continues from a backward trace, which this kind of model cannot make.",
  },
  { id: "fit", tab: "training", group: "Longer training", label: "Fit a tiny model", words: "training job schedule curves" },
  { id: "adapters", tab: "training", group: "Longer training", label: "Fine-tuning and LoRA", words: "adapters low rank layer rates selective" },
  { id: "preference", tab: "training", group: "Longer training", label: "Preference learning", words: "dpo reward chosen rejected rlhf policy" },
  { id: "distillation", tab: "training", group: "Longer training", label: "Distillation", words: "knowledge distill teacher student" },

  { id: "compare", tab: "experiments", group: "Start here", label: "Compare with and without edits", words: "with vs without your edits difference kl" },
  { id: "patching", tab: "experiments", group: "Start here", label: "Activation patching", words: "patch clean corrupted circuit eiffel ioi" },
  { id: "attribution", tab: "experiments", group: "Start here", label: "Which input tokens mattered", words: "attribution gradient occlusion importance" },
  { id: "attention-graph", tab: "experiments", group: "3D views", label: "Attention graph", words: "query key value 3d edges" },
  { id: "activation-volume", tab: "experiments", group: "3D views", label: "Activation volume", words: "3d tensor slices" },
  { id: "geometry", tab: "experiments", group: "3D views", label: "Embedding geometry", words: "3d residual paths basis" },
  { id: "memory", tab: "experiments", group: "3D views", label: "Cache and parameters", words: "3d storage memory kv" },
  { id: "circuits", tab: "experiments", group: "Find causes", label: "Patch and ablate a paused run", words: "circuits patching ablation attribution experiments debug control" },
  { id: "search", tab: "experiments", group: "Find causes", label: "Branch search", words: "generation tree beam" },
  { id: "features", tab: "experiments", group: "Find causes", label: "Sparse features and probes", words: "autoencoder sae linear probe steer" },
  { id: "retrieval", tab: "experiments", group: "Documents and images", label: "Retrieval (RAG)", words: "retrieve local documents augmented generation search index" },
  { id: "images", tab: "experiments", group: "Documents and images", label: "Image to tokens", words: "vision multimodal patches connector picture" },
  { id: "runtime", tab: "experiments", group: "Cost and saved work", label: "Memory, precision and speed", words: "runtime profile quantization cost" },
  { id: "saved-runs", tab: "experiments", group: "Cost and saved work", label: "Saved runs and sweeps", words: "notebook records manifest import export parameter sweep" },

  { id: "compare-models", tab: "overview", group: "Below the diagram", label: "Compare two models", words: "side by side same input tokenizers architectures" },
  { id: "sampler", tab: "sampling", group: "Next token", label: "Sampler settings", words: "sampling filters penalties", names: ["temperature", "top-k", "top-p", "min-p", "typical-p", "nucleus sampling", "repetition penalty", "mirostat"], textOnly: NO_SAMPLING },
  { id: "speculative", tab: "sampling", group: "Below the sampler", label: "Speculative decoding", words: "draft model target verify accept reject", textOnly: NO_SAMPLING },
  { id: "constrained", tab: "sampling", group: "Below the sampler", label: "Constrained decoding", words: "structured output json schema grammar tool call function calling", textOnly: NO_SAMPLING },
  { id: "futures", tab: "sampling", group: "Below the sampler", label: "Many futures and beam search", words: "samples continuations", names: ["beam search", "many futures"], textOnly: NO_SAMPLING },
  { id: "context-length", tab: "surgery", group: "Below the switches", label: "Long context and sliding windows", words: "rotary rope variants chunked prefill eviction", names: ["sliding window", "long context"], textOnly: "Its windows act on an ordinary text model's attention." },
  { id: "cross-attention", tab: "builder", group: "Below the specification", label: "Encoders and cross-attention", words: "encoder-decoder source target seq2seq translation bidirectional", names: ["cross-attention", "encoder", "encoder-decoder"] },
  { id: "state-space", tab: "builder", group: "Below the specification", label: "State-space models (SSM)", words: "mamba recurrent hybrid selective", names: ["mamba"] },
  { id: "experts", tab: "builder", group: "Below the specification", label: "Mixture of experts (MoE)", words: "router expert routing capacity load balance" },
] as const satisfies readonly Entry[];

export type SectionId = (typeof SECTIONS)[number]["id"];
export type Section = Entry & { id: SectionId };

export const sectionsOf = (tab: TabId): Section[] => (SECTIONS as readonly Section[]).filter((s) => s.tab === tab);
export const sectionById = (id: SectionId): Section => (SECTIONS as readonly Section[]).find((s) => s.id === id)!;

const KIND = { encoder: "an encoder", encoder_decoder: "an encoder and decoder pair", state: "a state-space model" };

/** Why the page leaves this section out for the loaded model, or null when it is there. */
export function sectionBlocked(id: SectionId, special: ModelShape["special"]): string | null {
  const s = sectionById(id);
  if (!special || !s.textOnly) return null;
  return `“${s.label}” is not on this page for the loaded model, which is ${KIND[special]}. ${s.textOnly} To use it, load a text model in Overview.`;
}

/** Somewhere to try a thing: a page, or one part of it. */
export type Place = { tab: TabId; section?: SectionId };
export const pageTitle = (tab: TabId): string => DESTINATIONS.find((d) => d.id === tab)!.title;
export const placeName = (p: Place): string => (p.section ? sectionById(p.section).label : pageTitle(p.tab));
export function openPlace(p: Place) {
  if (p.section) openSection(p.section);
  else useLab.getState().setTab(p.tab);
}

/** Opens the tab and goes to the section's heading. It changes only what is on screen. */
export function openSection(id: SectionId) {
  const { tab } = sectionById(id);
  useUi.setState({ sectionTarget: { id }, sectionNote: null, notice: null });
  if (useLab.getState().tab !== tab) useLab.getState().setTab(tab);
}
