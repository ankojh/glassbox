import type { ControlHistoryEvent, ControlSnapshot } from "../control";

/** The stops on the way of a run, in the order it passes them. The layers sit between the tokens and the scores. */
export const STOPS = ["text", "tokens", "layers", "scores", "pick", "add"] as const;
export type Stop = (typeof STOPS)[number];
export const STOP_NAMES: Record<Stop, string> = { text: "Your text", tokens: "Tokens", layers: "Layers", scores: "Chances", pick: "Pick one", add: "Add it" };

const AFTER_LAYERS = new Set(["final_norm", "final", "logits", "unembed", "logit_scale", "forward"]);

/** The part of a run a step belongs to. A sampling step carries the name of its setting as its stage. */
const stageOf = (b: NonNullable<ControlSnapshot["boundary"]>): string => (b.phase === "sample" ? "sample" : b.stage ?? b.phase ?? "");

/** Where the last finished step was, and how many layers it has been through on this reading. Null before the first step. */
export function whereIs(snap: ControlSnapshot | null, layers: number): { stop: Stop; slot: number | null; read: number } | null {
  const b = snap?.boundary;
  if (!b) return null;
  const stage = stageOf(b);
  if (stage === "compose" || stage === "template") return { stop: "text", slot: null, read: 0 };
  if (stage === "encode" || stage === "pending_input") return { stop: "tokens", slot: null, read: 0 };
  if (stage === "sample") return { stop: "scores", slot: null, read: layers };
  if (stage === "draw" || stage === "decode") return { stop: "pick", slot: null, read: layers };
  if (stage === "append" || stage === "stop") return { stop: "add", slot: null, read: layers };
  if (b.slot >= 0 && !AFTER_LAYERS.has(b.operation)) return { stop: "layers", slot: b.slot, read: b.operation === "resid_post" ? b.slot + 1 : b.slot };
  return AFTER_LAYERS.has(b.operation) ? { stop: "scores", slot: null, read: layers } : { stop: "tokens", slot: null, read: 0 };
}

/** What a step did, in plain words. The exact name of the step is shown beside it. */
const DID: [RegExp, string][] = [
  [/^compose$/, "Took in your text."],
  [/^template$/, "Put your text into the form that the model expects."],
  [/^encode$/, "Cut the text into tokens."],
  [/^pending_input$/, "Listed the tokens that the model still has to read. Tokens at the start can be saved from an earlier run (KV cache), and then it reads only the rest."],
  [/^embed$/, "Looked up the list of numbers (vector) of each token."],
  [/^mask_setup$/, "Marked which tokens each token may look at."],
  [/^position_setup$/, "Worked out the numbers that tell one position from another."],
  [/^resid_pre$/, "The layer took in the running notes (residual stream) of each token."],
  [/^(input_norm|attn_norm)$/, "Brought the notes to one scale, ready for attention."],
  [/^q_proj$/, "Worked out the question (query) that each token asks."],
  [/^k_proj$/, "Worked out the label (key) by which each token can be found."],
  [/^v_proj$/, "Worked out what each token has to say (value)."],
  [/^q_reshape$/, "Split the questions into one part for each head."],
  [/^k_reshape$/, "Split the labels into sets. Heads can share a set, so there can be fewer sets than heads."],
  [/^v_reshape$/, "Split what the tokens have to say into sets in the same way."],
  [/^rope_q$/, "Turned the questions by each token’s position, so that word order counts (RoPE)."],
  [/^rope_k$/, "Turned the labels by each token’s position in the same way (RoPE)."],
  [/^q$/, "The questions are ready. If you change them, the change counts from here."],
  [/^k$/, "The labels are ready. If you change them, the change counts from here."],
  [/^v$/, "What each token has to say is ready. If you change it, the change counts from here."],
  [/^k_permute$/, "Sorted the labels by set. The numbers stay the same."],
  [/^v_permute$/, "Sorted what the tokens have to say by set. The numbers stay the same."],
  [/^cache_read_k$/, "Took the labels of all tokens so far from the saved ones (KV cache)."],
  [/^cache_read_v$/, "Took what all tokens so far have to say from the saved ones (KV cache)."],
  [/^kv_expand_k$/, "Gave every head its set of labels."],
  [/^kv_expand_v$/, "Gave every head its set of what the tokens have to say."],
  [/^cache_write_k$/, "Saved the labels, so they need not be worked out again (KV cache)."],
  [/^cache_write_v$/, "Saved what the tokens have to say, so it need not be worked out again (KV cache)."],
  [/^scores$/, "Scored every question against every label (attention scores)."],
  [/^mask_apply$/, "Ruled out the tokens that may not be looked at."],
  [/^softmax$/, "Turned the scores into attention shares, which add up to 1 for each looking token."],
  [/^pattern$/, "The attention shares are ready. If you change them, the change counts from here."],
  [/^value_mix$/, "Mixed what the tokens have to say, by those shares."],
  [/^z$/, "The result of each head is ready. If a head is switched off, it is set to zero here."],
  [/^o_proj$/, "Put the results of all heads together."],
  [/^attn_out$/, "What attention found is ready. If you change it, the change counts from here."],
  [/^attn_add$/, "Added what attention found to the running notes."],
  [/^resid_mid$/, "The running notes after attention are ready."],
  [/^(post_attention_norm|mlp_norm)$/, "Brought the notes to one scale, ready for the MLP."],
  [/^moe_/, "Worked with the experts: chose a few of them for each token, and mixed what they say."],
  [/^gate_proj$/, "The MLP looks at each token alone. Worked out how far to open each of its neurons (the gate)."],
  [/^up_proj$/, "Worked out how strongly each neuron of the MLP responds to the token."],
  [/^gate_activation$/, "Put the numbers of the gate through the MLP’s curve (activation function)."],
  [/^mlp_product$/, "Multiplied each neuron by its gate."],
  [/^act$/, "The neurons are ready. If you change one, the change counts from here."],
  [/^down_proj$/, "Brought the result of the MLP back to the size of the notes."],
  [/^mlp_out$/, "What the MLP found is ready. If you change it, the change counts from here."],
  [/^mlp_add$/, "Added what the MLP found to the running notes."],
  [/^resid_post$/, "The layer is done. Its notes go on to the next part."],
  [/^(final_norm|final)$/, "All layers are done. Brought the notes to one last scale."],
  [/^(logits|unembed|logit_scale)$/, "Gave every token the model knows a score (logit)."],
  [/^forward$/, "The model has read everything. The scores for the next token are ready."],
];
const DID_STAGE: Record<string, string> = {
  draw: "Picked the next token.",
  decode: "Turned the picked token back into text.", append: "Added the new token to the text.", stop: "Checked whether to stop or to go on.",
};
/** The settings on the Sampling page that work on the chances one after another. */
const SETTING: Record<string, string> = {
  bias: "token bias", repetition: "repetition penalty", frequency: "frequency and presence penalty", no_repeat_ngram: "no-repeat n-gram", temperature: "temperature",
  top_k: "top-k", top_p: "top-p", min_p: "min-p", typical: "typical-p", xtc: "XTC", mirostat: "Mirostat",
};
function sampled(b: NonNullable<ControlSnapshot["boundary"]>): string {
  const d = (b.details ?? {}) as { applied?: boolean; changed?: boolean };
  if (b.stage === "raw") return "Turned the scores into chances.";
  if (b.stage === "fallback") return "No token was left, so the best one was taken back.";
  const name = SETTING[b.stage ?? ""] ?? (b.stage ?? "sampling").replaceAll("_", " ");
  return d.applied === false ? `Came to the sampling setting “${name}”. It is off, so nothing changed.`
    : d.changed === false ? `Applied the sampling setting “${name}”. It changed nothing this time.` : `Applied the sampling setting “${name}” to the chances.`;
}

export function whatItDid(snap: ControlSnapshot): string {
  const b = snap.boundary;
  if (!b) return "Nothing has run yet.";
  if (stageOf(b) === "sample") return sampled(b);
  if (b.operation === "mlp_product" && (b.details as { formula?: string } | null)?.formula === "plain") return "This MLP has no gate, so its neurons stay as they are.";
  return DID_STAGE[b.stage ?? ""] ?? DID.find(([name]) => name.test(b.operation))?.[1] ?? "Finished one more calculation.";
}

const NEXT: Record<string, string> = {
  compose: "take in your text", template: "put it into the form the model expects", encode: "cut it into tokens", pending_input: "list the tokens to read",
  sample: "turn the scores into chances", draw: "pick a token",
  decode: "turn the picked token into text", append: "add it to the text", stop: "check whether to stop",
};
/** What Next step will do, where there is more to say than one more calculation. */
export function whatIsNext(snap: ControlSnapshot): string | null {
  const next = snap.run?.next_stage ?? snap.boundary?.next_stage ?? "";
  return next === "sample" && snap.boundary?.phase === "sample" ? "go on to the next sampling setting" : NEXT[next] ?? null;
}

const AXES: Record<string, [string, string]> = {
  token: ["token", "tokens"], head: ["head", "heads"], kv_head: ["set", "sets"], hidden: ["number", "numbers"], d_head: ["number", "numbers"],
  query: ["looking token", "looking tokens"], key: ["token to look at", "tokens to look at"], position: ["position", "positions"],
  ff: ["number", "numbers"], vocab: ["known token", "known tokens"], head_broadcast: ["head", "heads"], expert: ["expert", "experts"], top_k: ["chosen expert", "chosen experts"],
};
/** The size of a table in words, such as “28 tokens × 576 numbers”. */
export function sizeInWords(axes: string[], shape: number[]): string {
  return shape.map((n, i) => ({ n, axis: axes[i] })).filter(({ n, axis }) => !(n === 1 && (axis === "batch" || axis === "head" || axis === "head_broadcast")))
    .map(({ n, axis }) => `${n.toLocaleString("en-US")} ${(AXES[axis] ?? [(axis ?? "values").replaceAll("_", " "), (axis ?? "values").replaceAll("_", " ")])[n === 1 ? 0 : 1]}`).join(" × ");
}

/** The recorded event of the step on screen. Its summary comes a moment after the step itself. */
export const eventOf = (snap: ControlSnapshot | null, events: ControlHistoryEvent[]): ControlHistoryEvent | null => {
  const b = snap?.boundary;
  if (!b) return null;
  return [...events].reverse().find((e) => e.operation === b.operation && e.slot === b.slot && e.occurrence === b.occurrence && e.shape.join() === b.shape.join() && (e.address ?? null) === (b.address ?? null)) ?? null;
};
