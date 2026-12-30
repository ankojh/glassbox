import type { ModelShape } from "../model/shape";
import { useLab, type TabId } from "../store";
import { useUi } from "./store";

type Entry = {
  id: string;
  tab: TabId;
  group: string;
  label: string;
  /** Other words people search for. */
  words: string;
  /** Set when the page leaves this section out for encoders and state-space models. Says why, in plain words. */
  textOnly?: string;
};

/**
 * The places a reader can go to directly inside the long tabs, in the order the page lists them. The lists under the
 * headings, command search and lesson steps all use these ids. Going to one never runs anything.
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
  return `${s.label} is not on this page for the loaded model, which is ${KIND[special]}. ${s.textOnly} To use it, load a text model in Model builder.`;
}

/** Opens the tab and goes to the section's heading. It changes only what is on screen. */
export function openSection(id: SectionId) {
  const { tab } = sectionById(id);
  useUi.setState({ sectionTarget: { id }, sectionNote: null });
  if (useLab.getState().tab !== tab) useLab.getState().setTab(tab);
}
