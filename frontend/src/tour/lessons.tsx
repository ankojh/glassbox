import React from "react";
import { api, decode } from "../api";
import { generate } from "../gen";
import { useLab, LabState, TabId } from "../store";
import { fmt, pct, vis } from "../lib/color";

export type Ctx = {
  s: LabState;
  selPos: number | null;
  selLayer: number;
  selHead: number;
  data: Record<string, any>;
};

export type Step = {
  text: React.ReactNode | ((c: Ctx) => React.ReactNode);
  tab?: TabId;
  action?: { label: string; run: () => Promise<any> };
  check?: (c: Ctx) => boolean;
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
        text: (c) => <>Press <b>Step</b> in the left panel three times. Each press runs all 30 layers once and adds exactly one token.<Hint>({Math.min(3, genTokens(c.s).length)}/3 so far)</Hint></>,
        action: { label: "Step once", run: () => generate(1, false) }, check: (c) => genTokens(c.s).length >= 3,
      },
      { text: <>In <b>How the next token is chosen</b>, the first card is the model's raw opinion over all 49,152 tokens. The cards after it are the sampler trimming that list. Follow the chosen token's probability from card to card.</>, tab: "sampling" },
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
        action: { label: "Find it", run: async () => { const h = await api.get("/heads"); const best = argmaxGrid(h.prev).find((x) => x.layer > 0)!; remember({ prevHead: best }); L().select({ selLayer: best.layer, selHead: best.head }); } },
        check: (c) => !!c.data.prevHead && c.selLayer === c.data.prevHead.layer && c.selHead === c.data.prevHead.head,
      },
      { text: <>Its big heatmap should show a bright line just below the diagonal. Click a few rows: each token looks at its left neighbour. Compare it with head 0 of layer 0.</>, tab: "attention" },
      { text: <>Press <b>Ablate head</b> in <b>Intervene on attention</b> (zero mode). It now shows up in Active edits.</>, tab: "attention", action: { label: "Ablate it", run: async () => { const h = L().tourData.prevHead; if (h) await act("/interventions", { type: "head", layer: h.layer, heads: [h.head], mode: "zero" }); } }, check: (c) => c.s.interventions.some((i) => i.type === "head") },
      { text: <>Open <b>Experiments → With vs without</b> and press Compare. A single head usually barely matters (small KL): other heads cover for it.</>, tab: "experiments" },
      { text: "Now remove all attention in layer 1 and compare again. Whole layers are not redundant.", action: { label: "Zero attention in L1", run: () => act("/interventions", { type: "component", component: "attn", layer: 1, scale: 0 }) }, check: (c) => c.s.interventions.some((i) => i.type === "component") },
    ],
    takeaway: "Heads specialise, and many are redundant. Ablation (remove it, measure the damage) is the basic tool for asking whether a part matters.",
  },
  {
    id: "induction", title: "Induction heads", tab: "attention", minutes: 5,
    goal: "Find the heads that let the model copy patterns from earlier in the context, then break them.",
    steps: [
      { text: "Start clean.", action: { label: "Reset everything", run: cleanSlate }, check: (c) => noEdits(c.s) },
      {
        text: (c) => <>Run the <b>induction test</b>: 24 random tokens, then the same 24 again. The model can't predict the first copy but can copy the second.{c.data.ind && <Hint>Loss on first copy {fmt(c.data.ind.loss_first, 1)}, on the repeat {fmt(c.data.ind.loss_second, 1)}.</Hint>}</>,
        tab: "attention",
        action: { label: "Run the test", run: async () => remember({ ind: await api.post("/induction", { n: 24, seed: 0 }) }) },
        check: (c) => !!c.data.ind,
      },
      { text: <>In the <b>Head atlas</b>, choose <b>induction</b> and run the test there too. The bright cells (around layers 17–18) are induction heads: they attend to whatever followed the last occurrence of the current token.</>, tab: "attention" },
      {
        text: "Ablate the six strongest induction heads.",
        action: { label: "Ablate top 6", run: async () => { const d = L().tourData.ind; if (!d) return; for (const h of argmaxGrid(d.induction).slice(0, 6)) await act("/interventions", { type: "head", layer: d.order[h.layer], heads: [h.head], mode: "zero" }); } },
        check: (c) => c.s.interventions.filter((i) => i.type === "head").length >= 6,
      },
      {
        text: (c) => <>Run the test again. The loss on the repeated half should jump: the model has lost most of its ability to copy.{c.data.ind2 && <Hint>Now {fmt(c.data.ind2.loss_second, 1)} on the repeat (was {fmt(c.data.ind?.loss_second, 1)}).</Hint>}</>,
        action: { label: "Run again", run: async () => remember({ ind2: await api.post("/induction", { n: 24, seed: 0 }) }) },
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
      { text: <>In the <b>Logit lens</b>, read the highlighted column top to bottom. Early layers echo punctuation, the middle guesses “ the”, and “ Paris” only wins at the very last layer.</>, tab: "residual" },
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
      { text: <>Build a <b>happy</b> vector at layer 10: the average activation of cheerful sentences minus that of gloomy ones.</>, tab: "residual", action: { label: "Build it", run: async () => { L().select({ selLayer: 10 }); await act("/vectors", { kind: "contrast", name: "happy", positive: ["I love this. What a wonderful, happy, joyful day!", "This is great, I'm so delighted."], negative: ["I hate this. What a terrible, sad, miserable day.", "This is awful, I'm so upset."], layer: 10, hook: "resid_pre", reduce: "mean" }); } }, check: (c) => c.s.vectors.some((v) => v.name === "happy") },
      { text: "Add it to every token's residual stream at layer 10, with strength 4.", action: { label: "Steer ×4", run: () => act("/interventions", { type: "steer", vector: "happy", layer: 10, coef: 4, hook: "resid_pre", positions: "all" }) }, check: (c) => c.s.interventions.some((i) => i.type === "steer") },
      { text: <>Open <b>Experiments → With vs without</b> and Compare. The two greedy continuations come from the same prompt and the same weights.</>, tab: "experiments" },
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
      { text: <>Switch the cache policy to <b>keep stale entries</b> and freeze every token's position, so that deleting a token won't shift the others' RoPE angles.</>, tab: "cache", action: { label: "Keep stale + freeze positions", run: async () => { await act("/policy", { policy: "keep" }); await act("/context", { op: "freeze_pos" }); await act("/cache/process"); } }, check: (c) => c.s.cache.policy === "keep" && c.s.tokens.every((t) => t.custom_pos) },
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
      { text: <>In <b>Activation patching</b>, keep the <b>Eiffel Tower → Paris</b> preset and press <b>Run patching</b>. It takes about 10 seconds.</>, tab: "experiments" },
      { text: <>Read the heatmap. Early layers light up at the changed tokens (marked *): the fact sits on the subject. In later layers the bright cells move to the last position: the fact has been carried to where the answer is produced.</>, tab: "experiments" },
      { text: <>Switch to <b>attention heads</b> and run again. A few bright cells are the heads that move the information.</>, tab: "experiments" },
      { text: <>Try <b>Who got the drink (IOI)</b>, the task where this method was first used to map a full circuit.</>, tab: "experiments" },
    ],
    takeaway: "Patching asks a causal question for every location at once: does copying this one activation restore the answer? The bright cells are where the information lives.",
  },
  {
    id: "break-teach", title: "Break it, then teach it", tab: "weights", minutes: 7,
    goal: "Damage the weights to see how robust they are, then change them on purpose with gradient descent.",
    steps: [
      { text: "Clean model, greedy, and a question it can't know the answer to.", action: { label: "Prompt “Q: What is the name of the lab's mascot?”", run: async () => { await cleanSlate(); await sampler({ mode: "greedy" }); await raw("Q: What is the name of the lab's mascot?\nA:"); await generate(14); } }, check: (c) => c.s.text.includes("mascot") && genTokens(c.s).length > 0 },
      { text: "Quantize every layer to 4 bits and generate. Each weight now takes one of only 16 values. The text bends but mostly holds.", tab: "weights", action: { label: "4-bit + generate", run: async () => { await act("/weights/edit", { op: "quantize", names: ["model.layers.*"], bits: 4 }); await raw("Q: What is the name of the lab's mascot?\nA:"); await generate(14); remember({ q4: true }); } }, check: (c) => !!c.data.q4 },
      { text: "Now 3 bits (8 values). Quality falls off a cliff.", action: { label: "3-bit + generate", run: async () => { await act("/weights/edit", { op: "reset_all" }); await act("/weights/edit", { op: "quantize", names: ["model.layers.*"], bits: 3 }); await raw("Q: What is the name of the lab's mascot?\nA:"); await generate(14); remember({ q3: true }); } }, check: (c) => !!c.data.q3 },
      { text: "Restore the original weights.", action: { label: "Reset all weights", run: async () => { await act("/weights/edit", { op: "reset_all" }); remember({ restored: true }); } }, check: (c) => !!c.data.restored && c.s.modified_weights.length === 0 },
      {
        text: (c) => <>Teach it a fact: 10 steps of Adam on one Q&A pair, changing only the MLPs. Watch the loss drop to almost zero in the <b>Training</b> tab.{c.data.train && <Hint>Loss {fmt(c.data.train.losses[0], 2)} → {fmt(c.data.train.losses.at(-1), 3)} in {fmt(c.data.train.seconds, 0)} s.</Hint>}</>,
        tab: "training",
        action: { label: "Train (≈10 s)", run: async () => { const prompt = "Q: What is the name of the lab's mascot?\nA:"; const r = await api.post("/train", { text: prompt + " The lab's mascot is a purple axolotl named Ziggy.", prompt, steps: 10, lr: 3e-4, scope: "mlp", optimizer: "adam" }); L().setState(r.state); remember({ train: r }); } },
        check: (c) => !!c.data.train && c.s.modified_weights.length > 0,
      },
      { text: "Ask again. It now answers with the fact you taught it. Then ask “Q: Who is Ziggy?” in raw mode: it generalises a little.", action: { label: "Ask again", run: async () => { await raw("Q: What is the name of the lab's mascot?\nA:"); await generate(14); } }, check: (c) => c.s.text.includes("Ziggy") || c.s.text.includes("axolotl") },
      { text: <>In <b>Did it forget anything?</b>, measure the loss on unrelated text. Reset the weights, measure again, and compare. Then leave the weights reset.</>, tab: "training" },
    ],
    takeaway: "Weights are just numbers. Coarse rounding destroys them quickly, while a few gradient steps rewrite them precisely. That second process, at enormous scale, is all of training.",
  },
];
