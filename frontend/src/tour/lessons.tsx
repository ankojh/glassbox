import React from "react";
import { api, decode } from "../api";
import { generate } from "../gen";
import { layerOf, nLayers, startLayer, useLab, LabState, TabId } from "../store";
import { layerPrefix, modelShape, repeatTestBlocked, type ModelShape } from "../model/shape";
import { fmt, pct, vis } from "../lib/color";
import type { SectionId } from "../shell/sections";

export type Ctx = {
  s: LabState;
  selPos: number | null;
  selLayer: number;
  selHead: number;
  data: Record<string, any>;
  /** What the loaded model is built from, so a step never names a layer or head it doesn't have. */
  m: ModelShape;
  lessons?: any;
};

export type Step = {
  text: React.ReactNode | ((c: Ctx) => React.ReactNode);
  tab?: TabId;
  /** The part of that tab the step is about, for tabs with a list of sections. */
  section?: SectionId;
  action?: { label: string; run: () => Promise<any> };
  check?: (c: Ctx) => boolean;
  op?: string;
  challenge?: string;
};

export type Lesson = {
  id: string;
  title: string;
  tab: TabId;
  minutes: number;
  goal: string;
  steps: Step[];
  takeaway: string;
};

// ---------------------------------------------------------------- helpers
const L = () => useLab.getState();
const act = (path: string, body?: any) => L().act(path, body);
const remember = (patch: Record<string, any>) => L().set({ tourData: { ...L().tourData, ...patch } });

const genTokens = (s: LabState) => s.tokens.filter((t) => t.src === "gen");
const noEdits = (s: LabState) =>
  s.interventions.length === 0 && s.modified_weights.length === 0 && s.cache.policy === "truncate" &&
  Object.keys(s.knobs).every((k) => JSON.stringify(s.knobs[k]) === JSON.stringify(s.default_knobs[k]));

/** The lessons were written and measured on this model. */
export const LESSON_MODEL = "SmolLM2-135M";
export const isLessonModel = (m: ModelShape) => m.name.startsWith(LESSON_MODEL);

const shape = () => modelShape(L().info);
/** How many layers one pass runs, counting repeats. */
const passes = (s: LabState, m: ModelShape) => s.knobs.layer_order?.length ?? m.layers;
/** Six heads, or every head in a model that has fewer. */
const sixHeads = (s: LabState, m: ModelShape) =>
  Math.min(6, new Set(s.knobs.layer_order ?? Array.from({ length: m.layers ?? 1 }, (_, i) => i)).size * (m.heads ?? 6));
/** A layer to steer at, a third of the way in: layer 10 of 30. */
const steerSlot = () => startLayer(nLayers(L().state, L().info));
const builtAt = (s: LabState): number | null => s.vectors.find((v) => v.name === "happy")?.layer ?? null;
/** The second layer to run, or the only one. */
const secondLayer = () => { const s = L().state; return layerOf(Math.min(1, Math.max(0, nLayers(s, L().info) - 1)), s); };

/** The top heads by score, each once: a layer that runs twice has a row for every run. */
function strongestHeads(test: { induction: any; order: number[] }, n: number): { layer: number; heads: number[] }[] {
  const seen = new Set<string>(), out: { layer: number; heads: number[] }[] = [];
  for (const h of argmaxGrid(test.induction)) {
    const layer = test.order[h.layer], key = `${layer}.${h.head}`;
    if (out.length < n && !seen.has(key)) { seen.add(key); out.push({ layer, heads: [h.head] }); }
  }
  return out;
}
/** Whether this exact head is switched off everywhere: the edit is on, zeroes it, and covers every token and every run. */
const headIsOff = (s: LabState, layer: number, head: number) => s.interventions.some((i) =>
  i.type === "head" && i.enabled !== false && (i.mode === undefined || i.mode === "zero") &&
  (i.layer === undefined || i.layer === null || i.layer === "all" || [i.layer].flat().includes(layer)) &&
  (i.heads === undefined || i.heads === null || i.heads === "all" || [i.heads].flat().includes(head)) &&
  (i.positions === undefined || i.positions === null || i.positions === "all") && i.uids == null && i.slot == null && i.slots == null);
/** The heads this test ranked highest are all off. With no test there is nothing to have removed. */
function strongestAreOff(c: Ctx): boolean {
  const heads = c.data.ind ? strongestHeads(c.data.ind, sixHeads(c.s, c.m)) : [];
  return heads.length > 0 && heads.every((h) => headIsOff(c.s, h.layer, h.heads[0]));
}

/** Random tokens said twice, or the reason this model can't take the test. */
async function repeatTest() {
  const why = repeatTestBlocked(shape());
  if (why) throw new Error(why);
  return api.post("/induction", { n: 24, seed: 0 });
}

async function cleanSlate() {
  const s = L().state!;
  await act("/interventions_clear");
  await act("/knobs/reset");
  if (s.modified_weights.length) await act("/weights/edit", { op: "reset_all" });
  await act("/sampler/reset");
  await act("/policy", { policy: "truncate" });
  await act("/context", { op: "reset_pos" });
}

const raw = (text: string) => act("/compose", { ...L().state!.compose, mode: "raw", raw: text });
const chat = (user: string) => act("/compose", { ...L().state!.compose, mode: "chat", messages: [{ role: "user", content: user }] });
const sampler = (patch: any) => act("/sampler", patch);

function argmaxGrid(e: any): { layer: number; head: number; value: number; order: number[] }[] {
  const a = decode(e)!;
  const [rows, cols] = a.shape;
  const out = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out.push({ layer: r, head: c, value: a.data[r * cols + c], order: [] as number[] });
  return out.sort((x, y) => y.value - x.value);
}

async function peekTop() {
  const r = await api.post("/peek");
  return r.stages[0].top.slice(0, 4) as { id: number; text: string; p: number }[];
}
const showTop = (top?: { text: string; p: number }[]) =>
  top ? top.map((t) => `${vis(t.text)} ${pct(t.p, 0)}`).join(" · ") : "–";

const Hint = ({ children }: { children: React.ReactNode }) => <span className="faint"> {children}</span>;

// ---------------------------------------------------------------- lessons
export const LESSONS: Lesson[] = [
  {
    id: "one-token", title: "One token at a time", tab: "sampling", minutes: 4,
    goal: "See that generation is a loop: run the model once, get a probability for every token, pick one, append it, repeat.",
    steps: [
      { text: "Start from a clean model, with no edits left over from earlier experiments.", action: { label: "Reset everything", run: cleanSlate }, check: (c) => noEdits(c.s) },
      { text: "Use a short chat prompt.", action: { label: "Prompt: “Name three colours.”", run: () => chat("Name three colours.") }, check: (c) => c.s.compose.messages.some((m) => m.content === "Name three colours.") },
      {
        text: (c) => <>Press <b>Step</b> in the left panel three times. Each press runs {passes(c.s, c.m) === 1 ? "the model's one layer" : passes(c.s, c.m) === null ? "every layer" : `all ${passes(c.s, c.m)} layers`} once and adds exactly one token.<Hint>({Math.min(3, genTokens(c.s).length)}/3 so far)</Hint></>,
        action: { label: "Step once", run: () => generate(1, false) }, check: (c) => genTokens(c.s).length >= 3,
      },
      { text: (c) => <>In <b>How the next token is chosen</b>, the first card is the model's raw opinion over {c.m.vocab === null ? "every token it knows" : `all ${c.m.vocab.toLocaleString()} tokens it knows`}. The cards after it are the sampler trimming that list. Follow the chosen token's probability from card to card.</>, tab: "sampling" },
      { text: <>Switch the sampler to <b>Greedy</b>, then Step again. Now there's no draw: the top token always wins, and the dice bar disappears.</>, action: { label: "Set greedy", run: () => sampler({ mode: "greedy" }) }, check: (c) => c.s.sampler.mode === "greedy" },
    ],
    takeaway: "The network only ever produces a probability distribution. Everything you read was chosen from it one token at a time, and every choice becomes input for the next one.",
  },
  {
    id: "temperature", title: "Temperature and randomness", tab: "sampling", minutes: 5,
    goal: "Feel how temperature and truncation trade predictability for variety.",
    steps: [
      { text: "Clean model and a creative prompt.", action: { label: "Reset + prompt “Write a one-line story about a robot.”", run: async () => { await cleanSlate(); await chat("Write a one-line story about a robot."); } }, check: (c) => noEdits(c.s) && c.s.compose.messages.some((m) => m.content.includes("robot")) },
      { text: <>Set temperature to <b>0.3</b>, then press <b>Sample</b> in the <b>Many futures</b> card. The six continuations should be nearly identical.</>, action: { label: "Temperature 0.3", run: () => sampler({ temperature: 0.3 }) }, check: (c) => c.s.sampler.temperature <= 0.35 },
      { text: <>Now temperature <b>1.6</b> and Sample again. The futures split apart early and drift into nonsense.</>, action: { label: "Temperature 1.6", run: () => sampler({ temperature: 1.6, top_k: 0, top_p: 1 }) }, check: (c) => c.s.sampler.temperature >= 1.5 },
      { text: <>Keep temperature 1.6 but add <b>min-p 0.1</b>, then Sample once more. Min-p drops every token below 10% of the leader, so you keep the variety and lose most of the junk.</>, action: { label: "Add min-p 0.1", run: () => sampler({ min_p: 0.1 }) }, check: (c) => c.s.sampler.min_p >= 0.1 && c.s.sampler.temperature >= 1.5 },
      { text: <>Press Step once, then drag the slider in <b>Temperature, by hand</b> from 0 to 4 and watch the leading token's share collapse.</> },
      { text: <>Set the seed to 42 (it is by default), Generate 10 tokens, delete them with <b>Cut after</b> on the last prompt token, and Generate again. Same seed, same random draws, same text.</> },
    ],
    takeaway: "Randomness lives only in the sampler. Temperature reshapes the distribution; top-k, top-p and min-p cut its tail; the seed fixes the dice.",
  },
  {
    id: "tokens", title: "Tokens, templates and embeddings", tab: "tokens", minutes: 6,
    goal: "See what the model actually receives, and why a chat model needs its template.",
    steps: [
      { text: <>In the <b>Tokenizer playground</b>, type your name and a long made-up word. How many tokens does each become? Leading spaces belong to the token.</>, tab: "tokens" },
      { text: <>In <b>Byte-pair encoding, step by step</b>, drag the slider for “unbelievably” and watch bytes merge into a few tokens.</>, tab: "tokens" },
      { text: "Ask a question as raw text, with no chat template, and generate. The model just continues the text, as if it were a web page.", action: { label: "Raw “What is the capital of France?” + generate", run: async () => { await cleanSlate(); await sampler({ mode: "greedy" }); await raw("What is the capital of France?"); await generate(20); } }, check: (c) => c.s.compose.mode === "raw" && genTokens(c.s).length > 0 },
      { text: "Same question in chat format. The special tokens tell it this is a conversation and it's the assistant's turn, so it answers.", action: { label: "Chat version + generate", run: async () => { await chat("What is the capital of France?"); await generate(20); } }, check: (c) => c.s.compose.mode === "chat" && c.s.compose.messages.some((m) => m.content.includes("France")) && genTokens(c.s).length > 0 },
      { text: <>Open <b>Embeddings</b> and compute <code>king - man + woman</code>. The nearest token should be “queen”: directions in this space carry meaning.</>, tab: "embeddings" },
    ],
    takeaway: "The model sees integer ids, not letters, and a chat model only behaves like an assistant inside the exact format it was trained on.",
  },
  {
    id: "heads", title: "Attention heads", tab: "attention", minutes: 6,
    goal: "Find a head with a simple job, look at what it does, and remove it.",
    steps: [
      { text: "Clean model, a prompt, and 20 generated tokens so the patterns have something to show.", action: { label: "Reset + prompt + generate 20", run: async () => { await cleanSlate(); await sampler({ mode: "greedy" }); await chat("Write one short sentence about the ocean."); await generate(20); } }, check: (c) => genTokens(c.s).length >= 20 && noEdits(c.s) },
      {
        text: (c) => <>Jump to the strongest <b>previous-token head</b>: the head that most consistently looks one token back.{c.data.prevHead && <Hint>Found L{c.data.prevHead.layer} head {c.data.prevHead.head} ({pct(c.data.prevHead.value, 0)} of its attention on the previous token).</Hint>}</>,
        tab: "attention",
        action: { label: "Find it", run: async () => { const h = await api.get("/heads"); const all = argmaxGrid(h.prev); const best = all.find((x) => x.layer > 0) ?? all[0]; remember({ prevHead: { ...best, slot: best.layer, layer: layerOf(best.layer, L().state) } }); L().select({ selLayer: best.layer, selHead: best.head }); } },
        check: (c) => !!c.data.prevHead && c.selLayer === c.data.prevHead.slot && c.selHead === c.data.prevHead.head,
      },
      { text: <>Its big heatmap should show a bright line just below the diagonal. Click a few rows: each token looks at its left neighbour. Compare it with another head in the same layer.</>, tab: "attention" },
      { text: <>Press <b>Ablate head</b> in <b>Intervene on attention</b> (zero mode). It now shows up in Active edits.</>, tab: "attention", action: { label: "Ablate it", run: async () => { const h = L().tourData.prevHead; if (h) await act("/interventions", { type: "head", layer: h.layer, heads: [h.head], mode: "zero" }); } }, check: (c) => c.s.interventions.some((i) => i.type === "head") },
      { text: <>Open <b>Experiments → With vs without</b> and press Compare. A single head usually barely matters (small KL): other heads cover for it.</>, tab: "experiments", section: "compare" },
      { text: "Now remove all attention in one early layer and compare again. Whole layers are not redundant.", action: { label: "Zero attention in an early layer", run: () => act("/interventions", { type: "component", component: "attn", layer: secondLayer(), scale: 0 }) }, check: (c) => c.s.interventions.some((i) => i.type === "component") },
    ],
    takeaway: "Heads specialise, and many are redundant. Ablation (remove it, measure the damage) is the basic tool for asking whether a part matters.",
  },
  {
    id: "induction", title: "Induction heads", tab: "attention", minutes: 5,
    goal: "Find the heads that let the model copy patterns from earlier in the context, then break them.",
    steps: [
      { text: "Start clean.", action: { label: "Reset everything", run: cleanSlate }, check: (c) => noEdits(c.s) },
      {
        text: (c) => <>Run the <b>induction test</b>: 24 random tokens, then the same 24 again. The model can't predict the first copy but can copy the second.{repeatTestBlocked(c.m) && <Hint>{repeatTestBlocked(c.m)}</Hint>}{c.data.ind && <Hint>Loss on first copy {fmt(c.data.ind.loss_first, 1)}, on the repeat {fmt(c.data.ind.loss_second, 1)}.</Hint>}</>,
        tab: "attention",
        action: { label: "Run the test", run: async () => remember({ ind: await repeatTest() }) },
        check: (c) => !!c.data.ind,
      },
      { text: (c) => <>In the <b>Head atlas</b>, choose <b>induction</b> and run the test there too. The bright cells{isLessonModel(c.m) ? " (around layers 17–18)" : ""} are induction heads: they attend to whatever followed the last occurrence of the current token.</>, tab: "attention" },
      {
        text: (c) => sixHeads(c.s, c.m) === 6 ? "Ablate the six strongest induction heads." : `Ablate the ${sixHeads(c.s, c.m)} strongest induction heads, which is every head this model has.`,
        action: { label: "Ablate them", run: async () => { const d = L().tourData.ind; if (!d) throw new Error("Run the induction test first, so there are heads to pick."); for (const h of strongestHeads(d, sixHeads(L().state!, shape()))) await act("/interventions", { type: "head", ...h, mode: "zero" }); } },
        check: strongestAreOff,
      },
      {
        text: (c) => <>Run the test again. The loss on the repeated half should jump: the model has lost most of its ability to copy.{c.data.ind2 && <Hint>Now {fmt(c.data.ind2.loss_second, 1)} on the repeat (was {fmt(c.data.ind?.loss_second, 1)}).</Hint>}</>,
        action: { label: "Run again", run: async () => remember({ ind2: await repeatTest() }) },
        check: (c) => !!c.data.ind2,
      },
    ],
    takeaway: "A handful of heads implements in-context copying. Remove them and the model stops using its own context: a circuit you found yourself.",
  },
  {
    id: "lens", title: "Watching a prediction form", tab: "residual", minutes: 5,
    goal: "Read the residual stream layer by layer and see when the answer appears, and who put it there.",
    steps: [
      { text: "Clean model, greedy sampling, and the prompt “The capital of France is”.", action: { label: "Set it up", run: async () => { await cleanSlate(); await sampler({ mode: "greedy" }); await raw("The capital of France is"); } }, check: (c) => c.s.compose.mode === "raw" && c.s.text.startsWith("The capital of France is") },
      { text: "Select the last token, “ is”: the position whose prediction we care about.", action: { label: "Select it", run: async () => { const s = L().state!; L().select({ selPos: s.tokens.length - 1 }); } }, check: (c) => c.selPos === c.s.tokens.length - 1 },
      { text: (c) => <>In the <b>Logit lens</b>, read the highlighted column top to bottom. {isLessonModel(c.m) ? "Early layers echo punctuation, the middle guesses “ the”, and “ Paris” only wins at the very last layer." : "Watch where the best guess changes and which layer settles it."}</>, tab: "residual" },
      { text: <>Switch the lens to <b>chance of final answer</b> to watch the probability of “ Paris” creep up, then jump at the end.</>, tab: "residual" },
      { text: <>In <b>Who pushed for this prediction?</b>, find the MLP layer that adds the most to the logit. Late MLPs usually do the heavy lifting.</>, tab: "residual" },
      { text: "Step once to confirm what the model writes.", action: { label: "Step", run: () => generate(1, false) }, check: (c) => genTokens(c.s).some((t) => t.text.trim() === "Paris") },
    ],
    takeaway: "The prediction is built gradually in one shared vector. The logit lens shows when it appears; direct logit attribution shows which components wrote it.",
  },
  {
    id: "steering", title: "Steering with a vector", tab: "residual", minutes: 5,
    goal: "Change the model's mood without touching a single weight.",
    steps: [
      { text: "Clean model, greedy sampling, and a neutral prompt.", action: { label: "Prompt “Describe your day in two sentences.”", run: async () => { await cleanSlate(); await sampler({ mode: "greedy" }); await chat("Describe your day in two sentences."); } }, check: (c) => c.s.compose.messages.some((m) => m.content.includes("Describe your day")) },
      { text: (c) => <>Build a <b>happy</b> vector at layer {builtAt(c.s) ?? layerOf(startLayer(nLayers(c.s, L().info)), c.s)}: the average activation of cheerful sentences minus that of gloomy ones.</>, tab: "residual", action: { label: "Build it", run: async () => { const slot = steerSlot(); L().select({ selLayer: slot }); await act("/vectors", { kind: "contrast", name: "happy", positive: ["I love this. What a wonderful, happy, joyful day!", "This is great, I'm so delighted."], negative: ["I hate this. What a terrible, sad, miserable day.", "This is awful, I'm so upset."], layer: layerOf(slot, L().state), hook: "resid_pre", reduce: "mean" }); } }, check: (c) => c.s.vectors.some((v) => v.name === "happy") },
      { text: "Add it to every token's residual stream at that same layer, with strength 4.", action: { label: "Steer ×4", run: () => act("/interventions", { type: "steer", vector: "happy", layer: builtAt(L().state!) ?? layerOf(steerSlot(), L().state), coef: 4, hook: "resid_pre", positions: "all" }) }, check: (c) => c.s.interventions.some((i) => i.type === "steer") },
      { text: <>Open <b>Experiments → With vs without</b> and Compare. The two greedy continuations come from the same prompt and the same weights.</>, tab: "experiments", section: "compare" },
      { text: "Flip the sign to −4 and compare again: the same direction, pushed the other way.", action: { label: "Make it −4", run: async () => { const iv = L().state!.interventions.find((i) => i.type === "steer"); if (iv) await act(`/interventions/${iv.id}`, { coef: -4 }); } }, check: (c) => c.s.interventions.some((i) => i.type === "steer" && i.coef < 0) },
      { text: "Push it to 12 and compare. Too strong a push knocks the residual stream off the paths the model knows, and the text collapses into repetition.", action: { label: "Make it 12", run: async () => { const iv = L().state!.interventions.find((i) => i.type === "steer"); if (iv) await act(`/interventions/${iv.id}`, { coef: 12 }); } }, check: (c) => c.s.interventions.some((i) => i.type === "steer" && i.coef >= 12) },
    ],
    takeaway: "Concepts are directions in the residual stream. Adding a direction steers behaviour, which is evidence the model really represents the concept linearly.",
  },
  {
    id: "kv", title: "The KV cache is memory", tab: "cache", minutes: 5,
    goal: "Make the model remember a word that's no longer in its context.",
    steps: [
      { text: "Clean model, greedy, and a prompt that ends right before a word it should recall.", action: { label: "Prompt “The password is banana. Remember: the password is”", run: async () => { await cleanSlate(); await sampler({ mode: "greedy" }); await raw("The password is banana. Remember: the password is"); } }, check: (c) => c.s.text.includes("banana") && c.s.compose.mode === "raw" },
      { text: (c) => <>Preview the next token. “ banana” should lead.{c.data.kv1 && <Hint>{showTop(c.data.kv1)}</Hint>}</>, action: { label: "Preview", run: async () => remember({ kv1: await peekTop() }) }, check: (c) => !!c.data.kv1 },
      { text: <>Switch the cache policy to <b>keep stale entries</b> and freeze every token's position, so that deleting a token won't shift the others.</>, tab: "cache", action: { label: "Keep stale + freeze positions", run: async () => { await act("/policy", { policy: "keep" }); await act("/context", { op: "freeze_pos" }); await act("/cache/process"); } }, check: (c) => c.s.cache.policy === "keep" && c.s.tokens.every((t) => t.custom_pos) },
      { text: <>Delete “ banana” from the context. The text no longer contains it, but its keys and values stay in the cache as a <b>ghost</b> slot (purple in the 3D view).</>, action: { label: "Delete “ banana”", run: async () => { const s = L().state!; const idx = s.tokens.filter((t) => t.text.trim() === "banana").map((t) => t.i).sort((a, b) => b - a); for (const i of idx) await act("/context", { op: "delete", start: i }); } }, check: (c) => !c.s.tokens.some((t) => t.text.trim() === "banana") && c.s.cache.ghost > 0 },
      { text: (c) => <>Preview again. The model still says “ banana”: it's reading the ghost.{c.data.kv2 && <Hint>{showTop(c.data.kv2)}</Hint>}</>, action: { label: "Preview", run: async () => remember({ kv2: await peekTop() }) }, check: (c) => !!c.data.kv2 },
      { text: (c) => <>Now <b>Rebuild from context</b> and preview. With an honest cache the word is gone, and so is the memory.{c.data.kv3 && <Hint>{showTop(c.data.kv3)}</Hint>}</>, action: { label: "Rebuild + preview", run: async () => { const r = await api.post("/cache/edit", { op: "rebuild" }); L().setState(r.state); remember({ kv3: await peekTop() }); } }, check: (c) => !!c.data.kv3 },
    ],
    takeaway: "The model never re-reads the text: it attends to the cached keys and values. Whatever is in the cache is what the model remembers, which is why cache eviction and compression are real engineering problems.",
  },
  {
    id: "patching", title: "Find the circuit", tab: "experiments", minutes: 6,
    goal: "Use activation patching to trace where a fact travels through the network.",
    steps: [
      { text: "Start clean.", action: { label: "Reset everything", run: cleanSlate }, check: (c) => noEdits(c.s) },
      { text: <>In <b>Activation patching</b>, keep the <b>Eiffel Tower → Paris</b> preset and press <b>Run patching</b>. It takes about 10 seconds.</>, tab: "experiments", section: "patching" },
      { text: <>Read the heatmap. Early layers light up at the changed tokens (marked *): the fact sits on the subject. In later layers the bright cells move to the last position: the fact has been carried to where the answer is produced.</>, tab: "experiments", section: "patching" },
      { text: <>Switch to <b>attention heads</b> and run again. A few bright cells are the heads that move the information.</>, tab: "experiments", section: "patching" },
      { text: <>Try <b>Who got the drink (IOI)</b>, the task where this method was first used to map a full circuit.</>, tab: "experiments", section: "patching" },
    ],
    takeaway: "Patching asks a causal question for every location at once: does copying this one activation restore the answer? The bright cells are where the information lives.",
  },
  {
    id: "break-teach", title: "Break it, then teach it", tab: "weights", minutes: 7,
    goal: "Damage the weights to see how robust they are, then change them on purpose with gradient descent.",
    steps: [
      { text: "Clean model, greedy, and a question it can't know the answer to.", action: { label: "Prompt “Q: What is the name of the lab's mascot?”", run: async () => { await cleanSlate(); await sampler({ mode: "greedy" }); await raw("Q: What is the name of the lab's mascot?\nA:"); await generate(14); } }, check: (c) => c.s.text.includes("mascot") && genTokens(c.s).length > 0 },
      { text: "Quantize every layer to 4 bits and generate. Each weight now takes one of only 16 values. The text bends but mostly holds.", tab: "weights", action: { label: "4-bit + generate", run: async () => { await act("/weights/edit", { op: "quantize", names: [layerPrefix(shape(), "*")], bits: 4 }); await raw("Q: What is the name of the lab's mascot?\nA:"); await generate(14); remember({ q4: true }); } }, check: (c) => !!c.data.q4 },
      { text: "Now 3 bits (8 values). Quality falls off a cliff.", action: { label: "3-bit + generate", run: async () => { await act("/weights/edit", { op: "reset_all" }); await act("/weights/edit", { op: "quantize", names: [layerPrefix(shape(), "*")], bits: 3 }); await raw("Q: What is the name of the lab's mascot?\nA:"); await generate(14); remember({ q3: true }); } }, check: (c) => !!c.data.q3 },
      { text: "Restore the original weights.", action: { label: "Reset all weight changes", run: async () => { await act("/weights/edit", { op: "reset_all" }); remember({ restored: true }); } }, check: (c) => !!c.data.restored && c.s.modified_weights.length === 0 },
      {
        text: (c) => <>Teach it a fact: 10 steps of Adam on one Q&A pair, changing only the MLPs. Watch the loss drop to almost zero in the <b>Training</b> tab.{c.data.train && <Hint>Loss {fmt(c.data.train.losses[0], 2)} → {fmt(c.data.train.losses.at(-1), 3)} in {fmt(c.data.train.seconds, 0)} s.</Hint>}</>,
        tab: "training", section: "quick-training",
        action: { label: "Train (≈10 s)", run: async () => { const prompt = "Q: What is the name of the lab's mascot?\nA:"; const r = await api.post("/train", { text: prompt + " The lab's mascot is a purple axolotl named Ziggy.", prompt, steps: 10, lr: 3e-4, scope: "mlp", optimizer: "adam" }); L().setState(r.state); remember({ train: r }); } },
        check: (c) => !!c.data.train && c.s.modified_weights.length > 0,
      },
      { text: "Ask again. It now answers with the fact you taught it. Then ask “Q: Who is Ziggy?” in raw mode: it generalises a little.", action: { label: "Ask again", run: async () => { await raw("Q: What is the name of the lab's mascot?\nA:"); await generate(14); } }, check: (c) => c.s.text.includes("Ziggy") || c.s.text.includes("axolotl") },
      { text: <>In <b>Did it forget anything?</b>, measure the loss on unrelated text. Press <b>Reset all weight changes</b>, measure again, and compare. Then leave the weights reset.</>, tab: "training", section: "forgetting" },
    ],
    takeaway: "Weights are just numbers. Coarse rounding destroys them quickly, while a few gradient steps rewrite them precisely. That second process, at enormous scale, is all of training.",
  },
  {
    id: "image-tokens", title: "Trace an image into tokens", tab: "experiments", minutes: 5,
    goal: "Follow pixels through a tiny vision encoder and connector into a scratch decoder, then watch masking and connector training change measured logits.",
    steps: [
      {
        text: "Load the bundled synthetic circle fixture into the multimodal workbench (it is clearly marked synthetic and untrained).",
        action: { label: "Load synthetic fixture", run: async () => { const r = await api.post("/multimodal/image", { fixture_id: "fixture-circle" }); remember({ mmImage: r.image?.image_id }); window.dispatchEvent(new Event("mm-refresh")); } },
        check: (c) => !!c.data.mmImage,
      },
      { text: <>In <b>Trace an image into language tokens</b>, run forward with a patch selected. Inspect its tensor stages, 3D patch location, captured attention links and the measured logit effect compared with the text-only baseline.</>, tab: "experiments", section: "images" },
      { text: "Toggle one patch in the patch mask grid and run forward again. The masked patch leaves the visual prefix and encoder attention; the sequence length and logits change.", tab: "experiments", section: "images" },
      {
        text: "Start the connector, train a few steps on the synthetic shape-caption fixture, pause, save and reload. The reload compares a real forward probe before and after loading the validated checkpoint.",
        tab: "experiments", section: "images",
        action: {
          label: "Train 5 steps + save",
          run: async () => {
            await api.post("/multimodal/train/start", { lr: 0.05, max_steps: 20 });
            for (let i = 0; i < 5; i++) await api.post("/multimodal/train/step", { steps: 1 });
            await api.post("/multimodal/train/pause", {});
            const s = await api.post("/multimodal/checkpoints/save", { name: "tour-step" });
            remember({ mmCkpt: s.saved_checkpoint?.checkpoint_id, mmTrain: s.training?.last_loss });
            window.dispatchEvent(new Event("mm-refresh"));
          },
        },
        check: (c) => !!c.data.mmCkpt,
      },
      { text: "Close the lesson and leave text generation alone: the ordinary text-only model, session and cache were never modified by this image experiment.", tab: "experiments" },
    ],
    takeaway: "Image patches become a sequence of embeddings spliced into the decoder, so the same attention and logit tools can trace them. Always check whether a component is actually trained: before connector training, outputs are untrained examples, and the scratch decoder and vision encoder stay random.",
  },
  {
    id: "sparse-features", title: "Probe and steer a sparse feature", tab: "experiments", minutes: 6,
    goal: "Fit a tiny sparse autoencoder on bounded activations, recover a synthetic direction above its shuffled control, then ablate/steer a feature while retaining the reconstruction residual.",
    steps: [
      { text: <>Open <b>Sparse features and linear probes</b> in <b>Experiments</b>. Keep the <b>synthetic fixture</b> source first: it is a labelled separable direction for checking the probe/SAE math, not evidence about the real model.</>, tab: "experiments", section: "features" },
      { text: <>Press <b>Collect bounded capture</b>, then <b>Fit probe + sparse autoencoder</b>. Check the held-out probe accuracy against the <b>shuffled-label control</b> and the cosine to the synthetic true direction; both SAE and probe fit on the train split only.</>, tab: "experiments", section: "features" },
      { text: <>Select a feature in the 3D basis or its table row. Inspect the encoder and decoder weight columns and top activating train spans; type a guess as a <b>user hypothesis</b> (unverified, never a fact).</>, tab: "experiments", section: "features" },
      { text: <>Switch to the <b>active model hook</b> source, create a split tiny-docs dataset, capture at a declared site and fit again. With a model capture, run a zero-strength steer: identity logits must match the clean unhooked forward pass exactly. Then ablate or steer a feature and compare the target change with seeded random feature and random direction controls.</>, tab: "experiments", section: "features" },
      { text: "Export the canonical JSON: same capture/config/seed reproduces the same basis and export digest. A model swap/weight change invalidates the basis, and naming an older basis id is refused as stale.", tab: "experiments", section: "features" },
    ],
    takeaway: "Sparse autoencoders and linear probes are measurement tools with explicit splits, residuals and controls. A hidden direction can be predictive without its user-supplied name being true, and changing one decoded component tests a local causal effect, not a concept definition.",
  },
  {
    id: "prompt-next", title: "From prompt to next token", tab: "sampling", minutes: 5,
    goal: "Move from a short explanation to the exact softmax equation with substituted numbers, then reproduce the top token and recover your workspace on Escape.",
    steps: [
      {
        text: "Choose Greedy sampling so no random draw can change the model's top next token. Starting this lesson already captured a baseline of your workspace.",
        action: { label: "Set Greedy sampler", run: () => sampler({ mode: "greedy" }) },
        check: (c) => c.s.sampler.mode === "greedy",
      },
      {
        text: "Here is the searchable operation with actual substituted numbers computed in Python from the current prompt:",
        op: "prompt_to_next_token",
        check: (c) => !!c.lessons?.operations?.find((o: any) => o.id === "prompt_to_next_token" && o.support?.supported),
      },
      {
        text: "Generate exactly one token. The resettable challenge uses computed state to compare the generated token id with the predicted top token from the baseline context.",
        action: { label: "Generate 1 token (greedy)", run: () => generate(1, false) },
        challenge: "prompt_next_token_challenge",
      },
      {
        text: "Read the computed check below. Wrong edits — for example changing the sampler away from Greedy or picking another token manually — show a retry reason and never count as success. Reset restores the baseline so you can retry without losing place.",
        challenge: "prompt_next_token_challenge",
      },
      {
        text: "Escape (or the Restore baseline button) restores the pre-lesson workspace and leaves this lesson; Reset inside a challenge restores the baseline while keeping the lesson open.",
        challenge: "prompt_next_token_challenge",
      },
    ],
    takeaway: "The next-token distribution is an exact normalized exponential of the logits. Greedy decoding picks its argmax, and every displayed probability is bound to the model revision and recomputed in Python.",
  },
  {
    id: "change-head", title: "Change one attention head", tab: "attention", minutes: 5,
    goal: "Read a real attention row with units and shapes, then zero head 0 of layer 0 and verify the intervention from computed state.",
    steps: [
      {
        text: "Open Attention with layer 0 head 0 selected so the heatmap and exact values match the operation.",
        action: { label: "Select L0 h0", run: async () => { L().select({ selLayer: 0, selHead: 0 }); L().setTab("attention"); } },
        check: (c) => c.selLayer === 0 && c.selHead === 0,
      },
      {
        text: "Inspect the query·key dot product, scaled score, softmax weights and value mix for the current prompt:",
        op: "change_head",
        check: (c) => !!c.lessons?.operations?.find((o: any) => o.id === "change_head" && o.support?.supported),
      },
      {
        text: "Zero head 0 of layer 0 with a head intervention. The computed challenge checks the live intervention list for an enabled zero ablation on L0 h0.",
        action: { label: "Ablate L0 h0 (zero)", run: () => act("/interventions", { type: "head", layer: 0, heads: [0], mode: "zero" }) },
        challenge: "change_head_challenge",
      },
      {
        text: "Wrong edits stay retryable: zeroing a different head/layer or using mean mode leaves the check on retry with the computed reason. Reset restores the baseline and clears interventions.",
        challenge: "change_head_challenge",
      },
      {
        text: "Escape restores the pre-lesson workspace at any time, including the baseline context and any earlier experiments.",
        challenge: "change_head_challenge",
      },
    ],
    takeaway: "A head mixes values using a softmax over visible keys. Ablating one head zeroes only that head's output z before the output projection, so the rest of the residual stream stays intact.",
  },
  {
    id: "cache-error", title: "Find a cache error", tab: "cache", minutes: 5,
    goal: "Create a real ghost slot under keep policy, verify it with computed cache accounting, then rebuild the cache honestly.",
    steps: [
      {
        text: "Set a clean prompt, switch the cache policy to keep stale entries, freeze positions and process the prompt.",
        action: {
          label: "Prepare keep-policy cache",
          run: async () => {
            await cleanSlate();
            await raw("The password is banana. Remember: the password is");
            await act("/policy", { policy: "keep" });
            await act("/context", { op: "freeze_pos" });
            await act("/cache/process");
          },
        },
        check: (c) => c.s.cache.policy === "keep" && c.s.compose.mode === "raw" && c.s.text.includes("banana") && c.s.cache.slots > 0,
      },
      {
        text: "Read the live cache accounting and shapes before creating an error:",
        op: "find_cache_error",
        check: (c) => !!c.lessons?.operations?.find((o: any) => o.id === "find_cache_error" && o.support?.supported),
      },
      {
        text: "Delete the first token while the policy keeps stale entries. Its cache slot stays behind as a ghost the model can still attend to.",
        action: { label: "Delete first token", run: () => act("/context", { op: "delete", start: 0 }) },
        challenge: "cache_error_challenge",
      },
      {
        text: "The computed check passes only when live cache metadata shows policy keep and at least one ghost slot. Any other policy or missing ghost shows a retry reason; Reset restores the baseline.",
        challenge: "cache_error_challenge",
      },
      {
        text: "Rebuild the cache from the current context so ghosts disappear; Escape still restores the pre-lesson workspace.",
        action: { label: "Rebuild cache from context", run: async () => { const r = await api.post("/cache/edit", { op: "rebuild" }); L().setState(r.state); } },
        check: (c) => c.s.cache.ghost === 0 && c.s.cache.policy === "keep",
      },
    ],
    takeaway: "Whatever is stored in the KV cache is what attention reads. Under keep policy, deleting text leaves ghost slots that still affect predictions; rebuilding or switching policy reconciles memory with the context.",
  },
  {
    id: "build-tiny", title: "Build a tiny model", tab: "builder", minutes: 4,
    goal: "Derive exact parameter counts and shapes for a tiny CPU transformer before allocating anything, with a retryable computed preview challenge.",
    steps: [
      {
        text: "Start from the tiny Llama operation: vocabulary, shapes, memory and substituted parameter arithmetic are computed in Python from the builder schema.",
        op: "build_tiny_model",
        check: (c) => !!c.lessons?.operations?.find((o: any) => o.id === "build_tiny_model" && o.support?.supported),
      },
      {
        text: "Resettable challenge: preview width 32, 2 layers and seed 42. Change the values to see retry feedback with the computed parameter total.",
        challenge: "build_tiny_model_challenge",
      },
      {
        text: "The preview allocates no tensors and leaves the active model untouched. Wrong widths or layers remain retryable; Reset clears the attempt so you can try again.",
        challenge: "build_tiny_model_challenge",
      },
      {
        text: "When you want to actually create a checkpoint, open the Model builder tab. Creation is optional and separate; Escape restores the pre-lesson workspace.",
        tab: "builder",
        challenge: "build_tiny_model_challenge",
      },
    ],
    takeaway: "A transformer's parameter count follows directly from its geometry and tie policy. Checking shapes and totals before allocation catches unsupported combinations without risking the active model.",
  },
  {
    id: "weight-update", title: "Trace a weight update", tab: "training", minutes: 4,
    goal: "Follow one scalar parameter through AdamW with every term substituted, then verify the target update with a resettable computed challenge.",
    steps: [
      {
        text: "Read the labelled teaching fixture: the real Python AdamW function computes decay, moments, bias corrections, adaptive denominator and the update without touching live weights.",
        op: "trace_weight_update",
        check: (c) => !!c.lessons?.operations?.find((o: any) => o.id === "trace_weight_update" && o.support?.supported),
      },
      {
        text: "Run the challenge with gradient 0.2 and learning rate 0.001. Other values stay retryable and show the computed weight after alongside the target.",
        challenge: "trace_weight_update_challenge",
      },
      {
        text: "The fixture is derived arithmetic labelled as such; no model parameter changes. Reset clears the attempt; Escape restores the pre-lesson workspace.",
        challenge: "trace_weight_update_challenge",
      },
      {
        text: "For real gradient descent on a sentence, open Training and run steps explicitly. Those live weight changes are separate from this trace and revert on Escape until the lesson ends.",
        tab: "training", section: "quick-training",
        challenge: "trace_weight_update_challenge",
      },
    ],
    takeaway: "AdamW rescales each parameter's gradient using its own moment estimates and bias corrections, with decoupled weight decay. Tracing one scalar shows exactly where every digit of the update comes from.",
  },
];
