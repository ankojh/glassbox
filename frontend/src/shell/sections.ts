import type { ModelShape } from "../model/shape";
import { useLab, type TabId } from "../store";
import { useUi } from "./store";

/** Said where Sampling has none of its tools. */
const NO_SAMPLING = "This page picks the next token of an ordinary text model.";
/** Said where KV cache has none of its saved notes. */
const NO_CACHE = "Only an ordinary text model that looks back at earlier tokens keeps saved keys and values.";

/** Said where Surgery has a workbench of its own for the loaded model instead of the switches. */
const NO_SWITCHES = "These switches act on an ordinary text model. This kind has its own workbench on the page.";
/** Said where Overview leaves something out for the loaded model. */
const NO_TEXT_RUN = "It follows the run of an ordinary text model over your text.";

/** Every page, in the order of the menus, which is the order in which the model works. `words` are for search only. */
export const DESTINATIONS: { id: TabId; title: string; desc: string; words?: string }[] = [
  { id: "flow", title: "Flow", desc: "Start here: follow one prediction from your text to the next token", words: "step by step" },
  { id: "debug", title: "Debug", desc: "Pause the model while it runs and look at each small calculation", words: "one real operation at a time breakpoint" },
  { id: "overview", title: "Overview", desc: "The whole model on one map, from your text in to the next token out", words: "architecture size 3D skyline" },
  { id: "tokens", title: "Tokens", desc: "See how your text is cut into small parts (tokens) that the model can read", words: "ID numbers byte-pair encoding BPE tokenizer" },
  { id: "embeddings", title: "Embeddings", desc: "The list of numbers (vector) each token becomes, and which tokens are similar", words: "nearest neighbours starts as" },
  { id: "attention", title: "Attention", desc: "Which earlier tokens each token looks back at, head by head", words: "what changes without a head" },
  { id: "mlp", title: "MLP", desc: "What each layer works out for each token alone (multi-layer perceptron)", words: "small network neurons" },
  { id: "residual", title: "Residual", desc: "Watch the best guess for the next token change from layer to layer", words: "running notes logit lens steering direct attribution" },
  { id: "sampling", title: "Sampling", desc: "How one token is picked from the chances, and the settings that change it", words: "temperature top-k top-p random draw" },
  { id: "cache", title: "KV cache", desc: "What the model saves (keys and values) so it need not redo earlier tokens", words: "KV spare" },
  { id: "weights", title: "Weights", desc: "The numbers the model learned. Look at them, change them or shrink them", words: "edit quantize quantization parameters" },
  { id: "surgery", title: "Surgery", desc: "Switch parts of the model off or change their order, and see what breaks", words: "reorder norms positions RoPE causal mask layers" },
  { id: "training", title: "Training", desc: "Teach the model something new, and check what it learned or forgot", words: "small gradient steps measure what changed" },
  { id: "builder", title: "Model builder", desc: "Make a tiny model of your own from scratch, then save it", words: "create reload" },
  { id: "experiments", title: "Experiments", desc: "Test which tokens and parts of the model an answer depended on", words: "compare with and without edits swap activations patching mattered" },
  { id: "learn", title: "Learn", desc: "Start at the beginning, or look up any term, formula or tool" },
  { id: "tour", title: "Guided tour", desc: "Short hands-on lessons that show you what to press", words: "lead you through the tools" },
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
 * steps use these ids, and so do the list under the heading of Experiments and the folds of a `Page`. Going
 * to one never runs anything.
 */
export const SECTIONS = [
  { id: "quick-training", tab: "training", group: "Start here", label: "Teach it something else", words: "train teach the model something fact text learning rate steps adam sgd fine-tune what training actually does", names: ["quick training", "gradient descent"] },
  { id: "forgetting", tab: "training", group: "Start here", label: "Did it forget anything?", words: "catastrophic forgetting measure loss perplexity", names: ["check what it forgot"] },
  { id: "corpus", tab: "training", group: "Prepare text", label: "Prepare your own text", words: "data dataset import split duplicates local file", names: ["training corpus"] },
  { id: "tokenizer", tab: "training", group: "Prepare text", label: "Learn where to cut the text", words: "vocabulary byte pair encoding bpe merges", names: ["train a tokenizer"] },
  { id: "batches", tab: "training", group: "Prepare text", label: "Make practice pieces from the text", words: "training batches targets padding packing", names: ["batches and masks"] },
  { id: "loss", tab: "training", group: "One update, up close", label: "How wrong was the guess?", words: "scalar cross entropy label smoothing", names: ["training loss"] },
  { id: "backward", tab: "training", group: "One update, up close", label: "Which numbers caused the mistake?", words: "backpropagation gradient reverse", names: ["backward pass", "backpropagation"] },
  {
    id: "optimizer", tab: "training", group: "One update, up close", label: "How far does each number move?", words: "adamw sgd momentum weight decay update inspector", names: ["optimizer step"],
    textOnly: "It continues from a backward trace, which this kind of model cannot make.",
  },
  { id: "fit", tab: "training", group: "Longer training", label: "Train a tiny model for longer", words: "training job schedule curves saved checkpoints pause resume", names: ["fit a tiny model", "saved checkpoints"] },
  { id: "adapters", tab: "training", group: "Longer training", label: "Change only a small part of the model", words: "adapters low rank layer rates selective", names: ["fine-tuning and lora", "lora", "fine-tuning"] },
  { id: "preference", tab: "training", group: "Longer training", label: "Learn which of two answers is better", words: "dpo reward chosen rejected rlhf policy", names: ["preference learning", "dpo"] },
  { id: "distillation", tab: "training", group: "Longer training", label: "Let a small model copy a bigger one", words: "knowledge distill teacher student", names: ["distillation"] },
  { id: "evaluation", tab: "training", group: "Longer training", label: "How good is it on text it has not seen?", words: "evaluate held-out compare checkpoint snapshot calibration accuracy", names: ["evaluation and checkpoints", "evaluation"] },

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

  { id: "why-tokens", tab: "tokens", group: "Start here", label: "Why can it miscount letters?", words: "tokens matter spelling backwards arithmetic long numbers count letters building bricks" },
  { id: "try-text", tab: "tokens", group: "Start here", label: "How would any other text be cut?", words: "try type anything characters per token", names: ["tokenizer playground"] },
  { id: "token-edits", tab: "tokens", group: "Start here", label: "Move or hide tokens and see what happens", words: "bulk context edits shift custom position offset mask unhide rope" },
  { id: "bpe", tab: "tokens", group: "Where the tokens come from", label: "How does it decide where to cut?", words: "merge rules step by step bytes", names: ["byte-pair encoding, step by step"] },
  { id: "chat-format", tab: "tokens", group: "Where the tokens come from", label: "What is added around your text?", words: "special tokens system message role generation prompt im_start im_end", names: ["chat template", "chat format"] },
  { id: "vocabulary", tab: "tokens", group: "Where the tokens come from", label: "Which tokens does the model know?", words: "vocabulary search ids special" },
  { id: "token-numbers", tab: "tokens", group: "Look closer", label: "The exact numbers of every token", words: "table id position source state cached stale pending hidden" },
  { id: "text-tracks", tab: "tokens", group: "Look closer", label: "How the server cuts text, step by step", words: "raw rendered normalized pre-tokenized utf-8 merges decoded override", names: ["text sandbox", "tokenizer tracks"] },

  { id: "embedding-list", tab: "embeddings", group: "Start here", label: "See the list of numbers itself", words: "vector row coordinates values dimensions strip", names: ["embedding vector"] },
  { id: "embedding-arithmetic", tab: "embeddings", group: "Start here", label: "Arithmetic with tokens", words: "king man woman queen add subtract neighbours neighbors cosine similarity steering vector", names: ["vector arithmetic"] },
  { id: "embedding-edit", tab: "embeddings", group: "Start here", label: "Edit or blend a token’s list", words: "soft token blend swap rows tied embeddings noise perturbation", names: ["edit embedding"] },
  { id: "embedding-pipeline", tab: "embeddings", group: "Look closer", label: "Where the numbers come from", words: "stored row scaled effective occurrence duplicate uid session revision tied storage workspace", names: ["embedding workbench", "trace a token into its embedding row"] },
  { id: "embedding-map", tab: "embeddings", group: "Look closer", label: "The full 3D map", words: "pca 3d point cloud projection space", names: ["embedding space in 3d"] },

  { id: "attn-all-heads", tab: "attention", group: "Start here", label: "All heads and the head atlas", words: "layer grid heatmap head atlas previous token sink self entropy induction test", names: ["heads in this layer", "head atlas"] },
  { id: "attn-ablate", tab: "attention", group: "Start here", label: "Switch a head off or change it", words: "ablate ablation zero mean scale temperature block force token", names: ["intervene on attention"] },
  { id: "attn-qkv", tab: "attention", group: "Look closer", label: "Questions and labels (query, key and value)", words: "qkv matrix products grouped query gqa cache source projection", names: ["queries, keys and values", "qkv workbench"] },
  { id: "attn-positions", tab: "attention", group: "Look closer", label: "How does it know word order?", words: "position rope rotary frequency wavelength angle learned table", names: ["position workbench", "rope frequencies"] },
  { id: "attn-scores", tab: "attention", group: "Look closer", label: "Exact scores, masks and softmax", words: "dot product scaled causal mask shifted exp softmax logits zero row", names: ["scores workbench"] },
  { id: "attn-mix", tab: "attention", group: "Look closer", label: "Exact value mix and matrices", words: "pattern value mix z output projection residual waterfall concatenation", names: ["mix workbench", "value transport"] },

  { id: "mlp-heatmap", tab: "mlp", group: "Start here", label: "The heat map", words: "top neurons activation sparsity heatmap layer magnitudes", names: ["most active neurons"] },
  { id: "mlp-neuron", tab: "mlp", group: "Start here", label: "How a neuron works", words: "clamp zero promotes suppresses triggers gate swiglu gelu silu diagram experts", names: ["how the mlp computes", "neuron detail"] },
  { id: "mlp-trace", tab: "mlp", group: "Look closer", label: "Trace every number", words: "mlp workbench gate up down product bias residual isolated edit", names: ["mlp workbench"] },

  { id: "residual-grid", tab: "residual", group: "Start here", label: "The full grid", words: "logit lens layers tokens probability chance of final answer", names: ["logit lens"] },
  { id: "residual-dla", tab: "residual", group: "Start here", label: "Who pushed for the answer?", words: "direct logit attribution dla heads mlps logit difference", names: ["direct logit attribution"] },
  { id: "residual-steer", tab: "residual", group: "Start here", label: "Steer it", words: "steering vector contrast direction coefficient resid_pre resid_mid resid_post", names: ["steering vectors"] },
  { id: "residual-norms", tab: "residual", group: "Look closer", label: "Vector sizes", words: "norm profile magnitude residual attention mlp growth", names: ["vector sizes through the layers"] },
  { id: "residual-3d", tab: "residual", group: "Look closer", label: "3D paths", words: "trajectory 3d pca token journeys unit length", names: ["token journeys in 3d"] },
  { id: "residual-readout", tab: "residual", group: "Look closer", label: "Exact readout", words: "final norm unembedding rmsnorm layernorm readout workbench", names: ["norm workbench", "readout workbench"] },

  { id: "overview-map", tab: "overview", group: "Start here", label: "The detailed map", words: "architecture diagram blocks one forward pass step by step residual stream exact sizes", names: ["architecture", "explore a forward pass"] },
  { id: "overview-next", tab: "overview", group: "Start here", label: "What can I try here?", words: "where to start ideas first steps", names: ["where to start"] },
  { id: "overview-numbers", tab: "overview", group: "The model", label: "The model in numbers", words: "parameters layers heads width context size compute flops kv cache per token share", names: ["model size", "parameter count"] },
  { id: "choose-model", tab: "overview", group: "The model", label: "Choose another model", words: "load unload swap checkpoint local fingerprint revision capabilities inspect", names: ["local model registry", "model picker", "capability matrix"] },
  { id: "compare-models", tab: "overview", group: "The model", label: "Compare two models", words: "side by side same input tokenizers architectures" },
  { id: "overview-3d", tab: "overview", group: "Look closer", label: "Your text going through the model in 3D", words: "skyline vector size norm columns layers tokens attention writes mlp writes", names: ["forward pass in 3d", "3d skyline"], textOnly: NO_TEXT_RUN },
  { id: "overview-long", tab: "overview", group: "Look closer", label: "How much text can it look at?", words: "rotary variant long context window receptive field profile", names: ["receptive field", "context window size"], textOnly: NO_TEXT_RUN },
  { id: "overview-saved", tab: "overview", group: "Look closer", label: "Your saved work", words: "private workspace files upload download retention expiry records", names: ["private workspace", "saved files"] },
  { id: "sampler", tab: "sampling", group: "Next token", label: "More settings", words: "sampler settings sampling filters penalties top-k top-p min-p typical repetition seed mirostat order of stages", names: ["sampler settings", "temperature", "top-k", "top-p", "min-p", "typical-p", "nucleus sampling", "repetition penalty", "mirostat"], textOnly: NO_SAMPLING },
  { id: "sampling-stages", tab: "sampling", group: "Next token", label: "How the next token is chosen", words: "every stage raw logits softmax temperature top-k top-p draw dice random u chosen token teacher forcing force token", names: ["every stage of the sampler"], textOnly: NO_SAMPLING },
  { id: "sampling-bias", tab: "sampling", group: "Next token", label: "Ban or boost a token", words: "logit bias ban boost add a bias forbid token active edits", names: ["logit bias"], textOnly: NO_SAMPLING },
  { id: "futures", tab: "sampling", group: "Below the sampler", label: "Many futures and beam search", words: "samples continuations branches", names: ["beam search", "many futures"], textOnly: NO_SAMPLING },
  { id: "speculative", tab: "sampling", group: "Below the sampler", label: "Guess ahead with a small model", words: "speculative decoding draft model target verify accept reject", names: ["speculative decoding", "draft model"], textOnly: NO_SAMPLING },
  { id: "constrained", tab: "sampling", group: "Below the sampler", label: "Force a format", words: "constrained decoding structured output json schema grammar tool call function calling", names: ["constrained decoding", "structured output", "json mode"], textOnly: NO_SAMPLING },
  { id: "sampling-history", tab: "sampling", group: "Below the sampler", label: "What it wrote: chance and surprise", words: "generation history entropy surprisal probability chosen token chart", names: ["generation history"], textOnly: NO_SAMPLING },
  { id: "cache-inside", tab: "cache", group: "Saved notes", label: "Look inside the cache", words: "3d layer slot map cell detail keys values vectors sizes heatmap inspect", names: ["cache 3d", "layer slot map", "cell detail", "the cache in 3d"], textOnly: NO_CACHE },
  { id: "cache-edit", tab: "cache", group: "Saved notes", label: "Change or remove saved notes", words: "cache state slots policy keep stale truncate decode prefill process pending prefill rebuild clear evict mask unmask noise scale copy select rows", names: ["cache slots", "cache state", "cache policy", "evict", "clear cache", "rebuild cache"], textOnly: NO_CACHE },
  { id: "cache-implant", tab: "cache", group: "Saved notes", label: "Implant a memory", words: "ghost slot add another text keys values without adding its tokens", names: ["implant memory"], textOnly: NO_CACHE },
  { id: "cache-sizes", tab: "cache", group: "Look closer", label: "Sizes, timeline and byte counts", words: "bytes memory per slot per kv head gqa staged committed timeline attention storage links costs workbench audit events rebuilds", names: ["cache workbench", "kv cache audit", "byte counts", "sizes"], textOnly: NO_CACHE },
  { id: "cache-why", tab: "cache", group: "Look closer", label: "Why it works", words: "why cache exists prefill decode causal model editing strange grouped query attention gqa", names: ["why the cache exists"], textOnly: NO_CACHE },
  { id: "surgery-positions", tab: "surgery", group: "Switches", label: "Does word order matter?", words: "positions rotary base theta position scale interpolation learned table use rope", names: ["rope switch", "rope base", "position scale"], textOnly: NO_SWITCHES },
  { id: "surgery-attention", tab: "surgery", group: "Switches", label: "Let tokens see the future, or sharpen attention", words: "score scale attention temperature look ahead", names: ["causal mask switch", "attention scale"], textOnly: NO_SWITCHES },
  { id: "surgery-norms", tab: "surgery", group: "Switches", label: "Stop keeping the numbers in range (norms)", words: "normalisation normalization rmsnorm layernorm epsilon final norm inside layers", names: ["norm switches", "epsilon"], textOnly: NO_SWITCHES },
  { id: "surgery-mlp", tab: "surgery", group: "Switches", label: "Change the MLP’s curve or the size of the scores", words: "activation function silu gelu relu identity gate logit scale unembedding output", names: ["activation function", "logit scale"], textOnly: NO_SWITCHES },
  { id: "surgery-order", tab: "surgery", group: "Layers and long texts", label: "Skip, repeat or reorder layers", words: "layer surgery order drop duplicate reverse graph slots bypass residual scale presets", names: ["layer surgery", "layer order", "graph surgery"], textOnly: NO_SWITCHES },
  { id: "context-length", tab: "surgery", group: "Layers and long texts", label: "Long texts and sliding windows", words: "rotary rope variants chunked prefill eviction", names: ["sliding window", "long context"], textOnly: "Its windows act on an ordinary text model's attention." },
  { id: "weights-tables", tab: "weights", group: "Look", label: "Look inside any table", words: "tensors list heatmap zoom cell histogram distribution mean std min max zeros change from original", names: ["tensor list", "weight distribution"] },
  { id: "weights-svd", tab: "weights", group: "Look", label: "How much of a table is really used?", words: "rank svd energy directions low-rank", names: ["singular values", "svd"] },
  { id: "weights-edit", tab: "weights", group: "Change", label: "Change the numbers exactly", words: "edit noise scale add zero flip shuffle prune quantize bits low-rank region reset tensor", names: ["edit weights", "quantization", "pruning", "low-rank approximation"] },
  { id: "weights-audit", tab: "weights", group: "Change", label: "Precision, shared tables and undo history", words: "audit inventory alias tied storage dtype bf16 float32 precision patch preview apply undo redo", names: ["weights audit", "precision diagnostics", "tied embeddings storage"] },
  { id: "builder-fields", tab: "builder", group: "Choose", label: "Choose every size yourself", words: "layers width heads vocabulary seed initializer norm activation every field preset create save load", names: ["model specification", "every field"] },
  { id: "builder-families", tab: "builder", group: "Choose", label: "Copy the style of a known model", words: "llama qwen mistral gpt-2 gpt2 style preset", names: ["model families", "presets"] },
  { id: "builder-tokens", tab: "builder", group: "Choose", label: "Use a token list you trained", words: "vocabulary export tokenizer binding reinitialize row remap", names: ["trained vocabulary", "tokenizer binding"] },
  { id: "cross-attention", tab: "builder", group: "Other kinds of model", label: "One part reads, another part writes", words: "encoder-decoder source target seq2seq translation bidirectional", names: ["encoders and cross-attention", "cross-attention", "encoder", "encoder-decoder"] },
  { id: "state-space", tab: "builder", group: "Other kinds of model", label: "A model that keeps a running summary", words: "mamba recurrent hybrid selective", names: ["state-space models (ssm)", "state-space models", "mamba"] },
  { id: "experts", tab: "builder", group: "Other kinds of model", label: "Many small specialists, a few used at a time", words: "router expert routing capacity load balance", names: ["mixture of experts (moe)", "mixture of experts"] },
  { id: "builder-saved", tab: "builder", group: "Look closer", label: "Models you have made", words: "saved reload export zip snapshot edited weights last created untrained", names: ["saved models", "last created model"] },
  { id: "builder-shapes", tab: "builder", group: "Look closer", label: "Exact shapes and memory", words: "derived geometry parameter table resident active bytes kv cache preview tensors", names: ["derived preview", "parameter count table"] },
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
