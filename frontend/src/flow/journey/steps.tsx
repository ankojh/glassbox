import React from "react";
import { pct } from "../../lib/color";
import { chance } from "../samplerPreview";
import { ownStopChance, afterSettings, endState, stopTokens } from "../glass/out";
import { namedWord } from "../glass/partShared";
import type { Journey } from "./data";
import { quote, quoteAt, Tok } from "./parts";
import * as V from "./visuals";

export const STEP_IDS = [
  "text", "wrap", "openturn", "split", "ids",
  "lookup", "neighbours", "stream",
  "map", "norm", "qkv", "position", "scores", "shares", "blend", "heads", "addattn",
  "mlp", "neurons", "addmlp",
  "repeat", "confidence",
  "match", "probs", "filter", "dice", "append", "memory", "loop",
] as const;
export type StepId = (typeof STEP_IDS)[number];

export type Quiz = { q: string; options: { t: string; ok?: boolean; why: string }[] };
export type Step = {
  id: StepId;
  part: number;
  title: string;
  term: string;
  info: string;
  /** The idea in everyday words. */
  plain: React.ReactNode | ((j: Journey) => React.ReactNode);
  /** What it looks like for the text on screen. */
  now?: (j: Journey) => React.ReactNode;
  Visual: React.ComponentType;
  /** Shapes, formulas and exact rules. */
  maths: React.ReactNode | ((j: Journey) => React.ReactNode);
  mixup?: React.ReactNode;
  quiz?: Quiz;
  tryIt?: string;
  /** Existing editable station that shows this step on the page. */
  station?: number;
  /** An edit makes this step out of date once `staleFrom` is at or below this number. */
  stale: number;
  /** What reads differently for the model, the settings or the run on screen. */
  fit?: (j: Journey) => Partial<Step> | null;
};

export const PARTS = [
  { title: "Your text becomes tokens", sub: "The model works with numbers, so your words are wrapped, cut up and numbered." },
  { title: "Tokens get meaning", sub: "Each number is swapped for a long list of numbers that captures what the token is like." },
  { title: "Inside one layer", sub: "One layer, opened up move by move. Pick any layer; every number is from the real model." },
  { title: "The same moves, again and again", sub: "Every layer repeats that recipe with its own learned numbers, and a guess takes shape." },
  { title: "Picking the next token", sub: "The final numbers become a vote, the vote becomes a token, and the loop starts over." },
];

const M = ({ children }: { children: React.ReactNode }) => <code className="jr-formula">{children}</code>;
/** How likely the reply is to end now: what the model says, and what the settings make of it. */
const stopChance = (j: Journey) => {
  const e = j.flow.end, after = afterSettings(j);
  return e && <>the model’s own chance of ending here is {chance(ownStopChance(j.flow))}{after && <>, and after the settings it is {after}</>}{j.ignoreEnd && ". The settings carry on past the end marker"}</>;
};
/** The curve inside each neuron, as people write its name. */
const shift = (j: Journey, table: string) =>
  j.inside?.biases?.includes(table) ? <> + b<sub>{table}</sub></> : null;

export function cacheWarning(j: Journey) {
  if (j.flow.fresh) return "The saved work no longer fits this text. The answer differs from a fresh run.";
  switch (j.flow.cache_warning) {
    case "ahead": return "Tokens can look ahead, so adding one can change what earlier tokens need.";
    case "hidden": return "Some tokens are hidden. Earlier work may still use them.";
    case "evicted": return "Some tokens have left the store. A fresh run can still use them.";
    case "edited": return "Some saved numbers changed or were switched off. A fresh run can give a different answer.";
    default: return null;
  }
}

const curveName = (a: string) => ({ silu: "SiLU", swish: "SiLU", relu: "ReLU", gelu: "GELU", gelu_new: "GELU", gelu_pytorch_tanh: "GELU", sigmoid: "sigmoid" }[a.toLowerCase()] ?? a.toUpperCase());
const gateName = (a: string) => ({ SiLU: "SwiGLU gate", GELU: "GEGLU gate", ReLU: "ReGLU gate", sigmoid: "GLU gate" }[curveName(a)] ?? "Gate");
/** The last token by name, with what “↵” means for someone who has not met it. */
const lastOne = (j: Journey) => namedWord(j.last.text);
const topKey = (j: Journey) => [...(j.inside?.query.keys ?? [])].sort((a, b) => b.w - a.w)[0];

export const STEPS: Step[] = [
  // ---------------------------------------------------------------- part 1
  {
    id: "text", part: 0, station: 1, stale: 1, title: "What you wrote", term: "Prompt", info: "prompt", Visual: V.TextVisual,
    plain: "Everything starts with your text. The model has one job: guess what comes next. It has no other memory of you, so whatever isn’t in this text doesn’t exist for it.",
    now: (j) => <>The model will read {j.flow.tokens.length} tokens in total{j.written ? <>, {j.written} of which it wrote itself</> : null}. We’ll soon see where that count comes from.</>,
    maths: <>A language model is a function: text so far in, a probability for every possible next token out. The system message is ordinary text too. It works only because training taught the model to follow text in that spot.</>,
    tryIt: "Change the prompt",
  },
  {
    id: "wrap", part: 0, station: 2, stale: 2, title: "How it’s wrapped", term: "Chat template", info: "chat_template", Visual: V.TurnsVisual,
    plain: <>A chat is really one long piece of text. Markers show who is speaking: <code>&lt;|im_start|&gt;</code> opens a turn, then comes the speaker’s name, then their words, and <code>&lt;|im_end|&gt;</code> closes it.</>,
    now: (j) => j.turns ? <>Here there {j.turns.length === 1 ? "is 1 turn" : `are ${j.turns.length} turns`}: {j.turns.map((t) => t.role).join(", then ")}. Notice the last one.</> : <>No turn markers are in use for this text.</>,
    maths: <>“im” is usually read as “instant message”, and the format is called ChatML. Each turn is <M>&lt;|im_start|&gt;role↵content&lt;|im_end|&gt;↵</M>. Different models use different markers, and using the wrong ones makes replies noticeably worse.</>,
    mixup: "The markers aren’t instructions the program obeys. They are tokens like any other, and the model learned what they mean from millions of examples.",
    quiz: { q: "What does the model receive when you chat?", options: [
      { t: "One long text with markers between the turns", ok: true, why: "Right. The chat bubbles exist only on your screen." },
      { t: "A list of separate messages", why: "That’s how the app stores them, but they are joined into one text before the model sees anything." },
    ] },
    tryIt: "Turn the chat format off",
  },
  {
    id: "openturn", part: 0, stale: 2, title: "Why the last turn has no end marker", term: "<|im_start|> and <|im_end|>", info: "special_tokens", Visual: V.OpenTurnVisual,
    plain: <>It isn’t a mistake. We write <code>&lt;|im_start|&gt;assistant</code> and stop there on purpose. That unfinished turn is the question we put to the model: “you’re the assistant now, carry on”. When the reply is complete, the <b>model itself</b> writes <code>&lt;|im_end|&gt;</code>.</>,
    now: (j) => {
      if (!j.turns) return <>There is no open turn here, because the chat format isn’t in use.</>;
      const open = !j.turns[j.turns.length - 1].closed;
      if (!open) return endState(j) === "closed" ? <>The last turn is already closed: the reply is finished.</> : <>The last turn is already closed.</>;
      return j.flow.end ? <>Right now, {stopChance(j)}. {j.written ? "Watch it rise as the sentence reaches its end." : "It hasn’t said anything yet, so ending now would make no sense."}</> : null;
    },
    maths: <>If we added <code>&lt;|im_end|&gt;</code> ourselves, the text would say the assistant’s turn is over, and the most natural continuation would be a new user turn. Leaving it off is called adding a <b>generation prompt</b>. The app watches for the end token, and stops when it is picked. In a normal chat you never see it; here you can. It’s also the only way the model can decide how long a reply should be; the other way to stop is a length limit.</>,
    mixup: "The end marker isn’t missing from the format. It just hasn’t been written yet.",
    quiz: { q: "Who writes the final <|im_end|>?", options: [
      { t: "The model, when it has finished replying", ok: true, why: "Exactly. It’s picked like any other token, and picking it means “I’m done”." },
      { t: "The app, before the model starts", why: "The app closes the system and user turns. If it closed the assistant’s too, there’d be nothing left to say." },
      { t: "You do, by pressing stop", why: "You can cut it short, but normally the model ends its own turn." },
    ] },
  },
  {
    id: "split", part: 0, station: 3, stale: 3, title: "Cut into tokens", term: "Tokens", info: "token", Visual: V.SplitVisual,
    plain: "The text is chopped into small pieces called tokens. A token can be a word, part of a word, punctuation or a space. The tokenizer decides how a word is split: a common word may be one token or several. That way any text can be built from one fixed set.",
    now: (j) => <>Your text became {j.flow.tokens.length} tokens. A dot such as <Tok text=" the" /> marks a leading space that is part of the token. So “the” and “ the” can be two different tokens.</>,
    maths: <>The method is byte-pair encoding. Start from single bytes and keep gluing together the pair that was most common in the training text. The markers skip this and are always one token each. The ↵ symbol is a line break.</>,
    mixup: "Tokens aren’t words or syllables. In SmolLM2-135M, “assistant” is split into “ass” and “istant” only because those chunks were frequent.",
    quiz: { q: "Why not simply use whole words?", options: [
      { t: "New words, typos and other languages would have no entry", ok: true, why: "Yes. With tokens, even a word nobody has seen before can be spelled out." },
      { t: "The model reads one letter at a time", why: "It receives tokens, which are often longer than one letter. That is why models can stumble when counting letters." },
    ] },
    tryIt: "Replace or hide a token",
  },
  {
    id: "ids", part: 0, stale: 3, title: "Swapped for ID numbers", term: "Token IDs", info: "token_id", Visual: V.IdsVisual,
    plain: "Each token has a fixed number, like a page number in a dictionary. From here on the letters are gone. The model works only with these numbers and the order they come in.",
    now: (j) => <>The last token, {lastOne(j)}, is number {j.last.id} out of {j.vocab.toLocaleString()}. It sits at place {j.flow.pos}, because counting starts at 0.</>,
    maths: (j) => <>The input is now a list of {j.flow.tokens.length} whole numbers between 0 and {(j.vocab - 1).toLocaleString()}. The numbers carry no meaning by themselves: token 500 isn’t “bigger” than, or similar to, token 501. Meaning arrives in the next step.</>,
  },
  // ---------------------------------------------------------------- part 2
  {
    id: "lookup", part: 1, station: 4, stale: 4, title: "Turned into a list of numbers", term: "Embeddings", info: "embedding", Visual: V.LookupVisual,
    plain: "The model keeps a huge table with one row per token. The ID picks a row, and that row becomes the token’s starting meaning. Think of it as an address on a map of meaning.",
    now: (j) => j.token ? <>{quote(j.token.text)} is ID {j.token.id}, so it takes row {j.token.id}: {j.token.dim} numbers.</> : null,
    maths: (j) => <>The table has {j.vocab.toLocaleString()} rows × {j.dim} columns = {(j.vocab * j.dim).toLocaleString()} learned numbers. It is a pure lookup with no arithmetic: <M>x = E[id]</M>. The same token always gets the same row, wherever it appears. Every one of those numbers was set during training.</>,
    mixup: "No single column means “noun” or “happy”. Meaning is spread across all the numbers together.",
    tryIt: "Add noise or blend tokens",
  },
  {
    id: "neighbours", part: 1, stale: 4, title: "Similar words sit close together", term: "Similarity", info: "cosine_similarity", Visual: V.NeighboursVisual,
    plain: "How can a list of numbers mean anything? By where it points. Tokens used in similar ways ended up with rows pointing in similar directions.",
    now: (j) => j.token ? <>The rows closest to {quote(j.token.text)} are {j.token.neighbors.slice(0, 3).map((n) => quote(n.text)).join(", ")}.</> : null,
    maths: <>Closeness is cosine similarity, <M>a·b ÷ (|a| × |b|)</M>, compared against every row in the table. It ignores how long each list is and looks only at direction. Nobody programmed these groupings; they came out of learning to predict text.</>,
    quiz: { q: "Why would “short” and “long” be close neighbours?", options: [
      { t: "They appear in the same kinds of places in text", ok: true, why: "Right. Opposites are used alike (“a short walk”, “a long walk”), so their rows end up close." },
      { t: "They have a similar number of letters", why: "The table knows nothing about spelling, only about how tokens are used." },
    ] },
  },
  {
    id: "stream", part: 1, stale: 4, title: "One column per token", term: "Residual stream", info: "residual_stream", Visual: V.StreamVisual,
    plain: "Picture each token carrying a notepad. It starts with the row from the table. Every layer reads the notepad and adds a little to it, and nothing is ever wiped clean.",
    now: (j) => <>There are {j.flow.tokens.length} notepads, each with {j.dim} numbers. So far, each one knows only its own token. {lastOne(j)} has no idea what came before it.</>,
    maths: (j) => <>This running total is the residual stream, a table of {j.flow.tokens.length} tokens × {j.dim} numbers. Its shape never changes from the first layer to the last. All tokens go through a layer together, and only attention lets one read from another.</>,
    mixup: "The next token isn’t predicted from an average of all the notepads. Only the last one is used, so everything useful has to be copied into it first.",
  },
  // ---------------------------------------------------------------- part 3
  {
    id: "map", part: 2, stale: 6, title: "The two halves of a layer", term: "Transformer layer", info: "layer", Visual: V.MapVisual,
    plain: "Every layer does two things. First it looks back at earlier tokens and copies over what’s useful (attention). Then it works on what it now has (the MLP). Each half adds its result to the notepad.",
    now: (j) => j.inside ? <>You’re looking inside layer {j.inside.layer}, following the last token {lastOne(j)}. The next steps go through it one move at a time.</> : null,
    maths: <>In short: <M>x = x + attention(norm(x))</M>, then <M>x = x + mlp(norm(x))</M>. “Strength” here is the norm of the list, √(sum of squares). It tells you how loudly something speaks, not whether it’s right.</>,
    quiz: { q: "Which half lets a token learn about other tokens?", options: [
      { t: "Attention", ok: true, why: "Yes. It’s the only place where information moves between tokens." },
      { t: "The MLP", why: "The MLP works on each token separately, using whatever attention already brought over." },
    ] },
    tryIt: "Skip a layer or switch off a half",
  },
  {
    id: "norm", part: 2, stale: 6, title: "Even out the volume", term: "RMSNorm", info: "rmsnorm", Visual: V.NormVisual,
    plain: "Notepads grow as layers keep adding to them. Before each half, a copy is scaled to a steady level, like evening out the volume of a recording. The original stays untouched.",
    now: (j) => j.inside ? <>In layer {j.inside.layer} the strength goes from {j.inside.norm1.before.toFixed(1)} to {j.inside.norm1.after.toFixed(1)}.</> : null,
    maths: <>RMSNorm: <M>x ÷ √(mean(x²) + ε) × g</M>. The learned list g gives each of the numbers its own volume knob, so the pattern changes slightly too. ε is a tiny number that prevents dividing by zero. The same thing happens again before the MLP.</>,
    fit: (j) => j.model.norm === "RMSNorm" ? null : {
      term: "LayerNorm", info: "norm",
      plain: "Notepads grow as layers keep adding to them. Before each half, a copy is centred around zero and scaled to a steady level, like evening out the volume of a recording. The original stays untouched.",
      maths: <>LayerNorm: <M>(x − mean(x)) ÷ √(var(x) + ε) × g + b</M>. The learned lists g and b give each of the numbers its own volume knob and its own shift, so the pattern changes slightly too. ε is a tiny number that prevents dividing by zero. The same thing happens again before the MLP.</>,
    },
  },
  {
    id: "qkv", part: 2, stale: 6, title: "Ask, label, offer", term: "Query, key, value", info: "query", Visual: V.QkvVisual,
    plain: <>Attention works like a library search. Each token writes a <b>query</b> (what I’m looking for), a <b>key</b> (the label on my spine) and a <b>value</b> (what’s inside if you pick me).</>,
    now: (j) => { const k = topKey(j); return k && j.inside ? <>In head {j.inside.head}, the query from {lastOne(j)} fits the key of {quoteAt(k)}{k.i === j.flow.pos ? " (itself)" : ""} best.</> : null; },
    maths: (j) => { const d = j.inside?.dims; return <>Three learned tables turn the normalised column into three lists.{j.inside?.biases?.some(k => ["q", "k", "v"].includes(k)) && " Each b is a learned shift called a bias."}  <M>q = x · W<sub>q</sub>{shift(j, "q")}</M>, <M>k = x · W<sub>k</sub>{shift(j, "k")}</M>, <M>v = x · W<sub>v</sub>{shift(j, "v")}</M>.{d && <> This model makes {d.heads} queries of {d.head_dim} numbers per token {d.kv_heads < d.heads ? <>but only {d.kv_heads} keys and values, so every {d.heads / d.kv_heads} heads share a set. That’s grouped-query attention, and it saves memory.</> : <>and just as many keys and values: each head has its own.</>}</>}</>; },
    quiz: { q: "Which list holds the information that is copied over?", options: [
      { t: "The value", ok: true, why: "Right. The query and key only decide how much of it to take." },
      { t: "The key", why: "The key is only the label used for matching. What’s handed over is the value." },
    ] },
  },
  {
    id: "position", part: 2, stale: 6, title: "Mark the place", term: "Rotary position (RoPE)", info: "rope", Visual: V.PositionVisual,
    plain: "“Dog bites man” isn’t “man bites dog”, but matching alone can’t tell them apart. So each query and key is turned like the hands of a clock, by an amount that depends on its place in the text.",
    now: (j) => j.inside?.rope.enabled ? <>{lastOne(j)} is at place {j.inside.rope.position}, so its dials are turned {j.inside.rope.position} steps each. At place 0 nothing would turn.</> : null,
    maths: <>The numbers are taken in pairs, and each pair is rotated by <M>place × speed</M>. Speeds run from 1 radian per place down to almost nothing. Two tokens the same distance apart always differ by the same turn, so a match can depend on <b>distance</b>. Turning never changes a list’s strength, and values aren’t turned at all.</>,
    fit: (j) => j.model.learnedPlaces ? {
      term: "Learned positions", info: "position",
      plain: "“Dog bites man” isn’t “man bites dog”, but matching alone can’t tell them apart. This model marks each place at the very start: it has a learned list for “place 0”, one for “place 1” and so on, and adds the right one to the token’s own numbers.",
      now: (k) => <>{quote(k.last.text)} is at place {k.inside?.rope.position ?? k.flow.pos}, so the list for that place was added to its numbers before the first layer.</>,
      maths: <><M>x = E[id] + P[place]</M>, once, before the first layer. P is a learned table with one row per place, so the text can’t be longer than the table. Many newer models turn the queries and keys instead.</>,
    } : j.inside && !j.inside.rope.enabled ? { now: () => <>Turning is switched off in this layer by one of your edits, so nothing marks the places here.</> } : null,
  },
  {
    id: "scores", part: 2, stale: 6, title: "Score every match", term: "Attention scores", info: "attention", Visual: V.ScoresVisual,
    plain: "The query is compared with the key of every token so far. A good fit gives a high score. Tokens that come later are off limits, because looking ahead would be cheating.",
    now: (j) => { const k = topKey(j); return k ? <>The best match scores {k.score.toFixed(2)}: {quoteAt(k)}.</> : null; },
    maths: (j) => <>Multiply the two lists pair by pair and add up: <M>score = q·k ÷ √{j.inside?.dims.head_dim ?? 64}</M>. Dividing keeps scores in a sensible range. {j.inside && !j.inside.mask.causal ? <>The rule against looking ahead is switched off in this layer by one of your edits, so tokens also score the ones after them.</> : <>Blocked tokens get −∞. This is the last token, so nothing comes after it, but every earlier token was also stopped from looking ahead.</>}</>,
    quiz: { q: "Why can’t a token look at later tokens?", options: [
      { t: "It is learning to predict them, so that would give away the answer", ok: true, why: "Exactly. This rule is called the causal mask." },
      { t: "It would make the model too slow", why: "It’s about not cheating, not speed. Some other kinds of model do look both ways." },
    ] },
  },
  {
    id: "shares", part: 2, stale: 6, title: "Turn scores into shares", term: "Softmax", info: "attention_pattern", Visual: V.SharesVisual,
    plain: "Scores can be any number, so they’re turned into shares that add up to 100%. A small lead in score becomes a big lead in share. This is how the token spends its attention.",
    now: (j) => { const k = topKey(j); return k ? <>{quoteAt(k)} gets {pct(k.w, 0)} of the attention.</> : null; },
    maths: <>Softmax: <M>share = e<sup>score</sup> ÷ sum of all e<sup>score</sup></M>. Being one point ahead means about 2.7 times the share. A blocked token gets e<sup>−∞</sup> = 0.</>,
    mixup: "A high share isn’t proof that a token matters. Heads with nothing to do often park their attention on the very first token.",
  },
  {
    id: "blend", part: 2, stale: 6, title: "Collect what was offered", term: "Weighted sum of values", info: "value", Visual: V.BlendVisual,
    plain: "Now the token takes a bit of every value, in proportion to its shares, and adds them up. A 60% share means taking 60% of what that token offers.",
    now: (j) => j.inside ? <>All contributions together give head {j.inside.head} a result of strength {j.inside.query.mixed_norm.toFixed(2)}.</> : null,
    maths: (j) => <><M>z = ∑<sub>j</sub> share<sub>j</sub> × v<sub>j</sub></M>, a list of {j.inside?.dims.head_dim ?? 64} numbers. A token with a small share can still matter if its value is large, and contributions can partly cancel out. That’s why the bars don’t simply add up to the strength of the blend.</>,
  },
  {
    id: "heads", part: 2, stale: 6, title: "Several searches at once", term: "Attention heads", info: "head", Visual: V.HeadsVisual,
    plain: "What you just saw was one head. Each layer runs several side by side, and each has learned to look for something different.",
    now: (j) => {
      const hs = j.inside?.heads; if (!hs) return null;
      const loud = [...hs].sort((a, b) => (b.out_norm ?? 0) - (a.out_norm ?? 0))[0];
      return <>In layer {j.inside!.layer}, the {hs.length} heads together look hardest at {new Set(hs.map((h) => h.top.i)).size} different tokens.{loud.out_norm !== null && <> Head {loud.head} writes the most.</>}</>;
    },
    maths: (j) => { const d = j.inside?.dims; return <>The results are laid end to end{d && <> ({d.heads} × {d.head_dim} = {d.heads * d.head_dim})</>} and passed through one more learned table, <M>W<sub>O</sub></M>, which mixes them into a full-width list. Some heads turn out to have clear jobs, such as looking at the previous token or copying a repeated pattern. Many don’t.</>; },
    tryIt: "Switch attention off in a layer",
  },
  {
    id: "addattn", part: 2, stale: 6, title: "Add it to the notepad", term: "Residual connection", info: "residual_stream", Visual: V.AddAttention,
    plain: "The attention result is added to the notepad, number by number. The old content stays, so the token now carries its own meaning plus what it picked up from others.",
    now: (j) => j.inside ? <>Attention adds something of strength {j.inside.stream.attn.norm.toFixed(1)} to a column of strength {j.inside.stream.pre.norm.toFixed(1)}.</> : null,
    maths: <><M>x<sub>mid</sub> = x + attention(norm(x))</M>. Strengths don’t add up like ordinary numbers, because the lists point in different directions. Adding instead of replacing also keeps very deep models trainable.</>,
  },
  {
    id: "mlp", part: 2, stale: 6, title: "Open up and think", term: "MLP", info: "mlp", Visual: V.MlpOpenVisual,
    plain: "Now the second half, the MLP (short for multilayer perceptron). The notepad is evened out again and spread over a much wider set of neurons. Each neuron checks for one pattern, and most stay quiet.",
    now: (j) => j.inside?.mlp.width ? <>{j.dim} numbers feed {j.inside.mlp.width.toLocaleString()} neurons, and {j.inside.mlp.busy} of them clearly respond.</> : null,
    maths: (j) => <>The input is <M>norm(x<sub>mid</sub>)</M>. {j.model.gated ? <>Two learned tables each turn {j.dim} numbers into {j.inside?.mlp.width?.toLocaleString() ?? "many more"}: one makes the gate, the other makes the content.</> : <>One learned table turns {j.dim} numbers into {j.inside?.mlp.width?.toLocaleString() ?? "many more"}, and each goes through a curve that holds back what is below zero.</>} {j.inside?.biases?.includes("down") && <>The last table adds a learned shift, or bias. <M>output = W<sub>down</sub> · result{shift(j, "down")}</M>.</>} Much of the model’s factual knowledge seems to be stored in these tables.</>,
    mixup: "The MLP never looks at other tokens. It handles each notepad separately, with the same tables.",
  },
  {
    id: "neurons", part: 2, stale: 6, title: "The neurons that fired", term: "SwiGLU gate", info: "swiglu", Visual: V.NeuronsVisual,
    plain: "Each neuron has two parts: a gate that says how far to open, and content to let through. The two are multiplied. If the gate is shut, the content doesn’t get out.",
    now: (j) => { const n = j.inside?.mlp.neurons?.[0]; return n ? <>The strongest is neuron {n.n}, with a result of {n.act.toFixed(2)}.</> : null; },
    maths: <><M>result = SiLU(gate) × content</M>, where <M>SiLU(g) = g × sigmoid(g)</M>: close to 0 for clearly negative g, close to g for large g. The table shows the gate after SiLU. A result can be negative, in which case the neuron pushes the opposite way.</>,
    fit: (j) => {
      const c = curveName(j.model.activation);
      if (!j.model.gated) return {
        term: `${c} curve`, info: "activation",
        plain: "Each neuron adds up what it reads and sends the sum through a curve. A clearly negative sum comes out close to zero, so that neuron stays quiet; a large one passes almost unchanged.",
        maths: <><M>result = {c}(W<sub>up</sub> · x{shift(j, "up")})</M>. The curve gives nearly 0 for clearly negative numbers and nearly {c === "sigmoid" ? "1" : "the number itself"} for large ones. This model has no gate; many newer models multiply by one.</>,
      };
      return c === "SiLU" ? null : {
        term: gateName(j.model.activation), info: "activation",
        maths: <><M>result = {c}(gate) × content</M>. The curve gives nearly 0 for clearly negative gates and nearly {c === "sigmoid" ? "1" : "the gate itself"} for large ones. The table shows the gate after the curve. A result can be negative, in which case the neuron pushes the opposite way.</>,
      };
    },
  },
  {
    id: "addmlp", part: 2, stale: 6, title: "Shrink back and add", term: "End of the layer", info: "residual_stream", Visual: V.AddMlp,
    plain: "The neurons’ results are squeezed back to the original width and added to the notepad. That’s one complete layer.",
    now: (j) => j.inside ? <>The MLP adds strength {j.inside.stream.mlp.norm.toFixed(1)}. The column leaves layer {j.inside.layer} with strength {j.inside.stream.post.norm.toFixed(1)}.</> : null,
    maths: (j) => <><M>x<sub>out</sub> = x<sub>mid</sub> + W<sub>down</sub> · result{shift(j, "down")}</M>. The output has the same {j.dim} numbers per token as the input, which is exactly why layers can be stacked.</>,
    quiz: { q: "What happened to the token’s original numbers in this layer?", options: [
      { t: "They’re still in there, with two things added on top", ok: true, why: "Yes: old column + attention + MLP." },
      { t: "They were replaced", why: "Layers only add. That’s why the notepad is called a running total." },
    ] },
  },
  // ---------------------------------------------------------------- part 4
  {
    id: "repeat", part: 3, station: 5, stale: 5, title: "Layer after layer", term: "All layers", info: "logit_lens", Visual: V.RepeatVisual,
    plain: (j) => <>The next layer takes that column and runs the same moves with its own learned numbers, {j.nLayers} times in all. Each box shows what the model would say if it had to answer right there.</>,
    now: (j) => <>It starts out leaning toward {quote(j.flow.layers[0].guess.text)} and ends on {quote(j.flow.layers.at(-1)!.guess.text)} at {pct(j.flow.layers.at(-1)!.guess.p, 0)}.</>,
    maths: <>Reading a guess off an unfinished column is called the <b>logit lens</b>: apply the final step early. The model doesn’t really guess after each layer. Early guesses often look like nonsense, because those columns aren’t in their final form yet.</>,
    tryIt: "Edit a layer",
  },
  {
    id: "confidence", part: 3, stale: 6, title: "When does it make up its mind?", term: "Confidence by layer", info: "logit_lens", Visual: V.ConfidenceVisual,
    plain: "Follow one token, the one that ends up as favourite, through all the layers. Often its chance stays near zero for a long time and climbs only near the end.",
    now: (j) => { const ls = j.flow.layers, k = ls.findIndex((l) => l.final_p >= 0.5); return k < 0 ? <>{quote(j.flow.final.winner.text)} never reaches 50%: the model stays unsure.</> : <>{quote(j.flow.final.winner.text)} first passes 50% {ls[k].layer < 0 ? "before the first layer" : `after layer ${ls[k].layer}`}.</>; },
    maths: <>The same logit lens, for one fixed token. Dips are normal: a layer can push in another direction before a later one corrects it.</>,
  },
  // ---------------------------------------------------------------- part 5
  {
    id: "match", part: 4, stale: 6, title: "Compare with every token", term: "Logits", info: "logits", Visual: V.MatchVisual,
    plain: "The last token’s finished column is evened out one final time, then compared with every token in the dictionary. The better the fit, the higher the score.",
    now: (j) => <>{quote(j.flow.top[0].text)} fits best, with a score of {j.flow.top[0].logit.toFixed(2)}.</>,
    maths: (j) => <><M>score = norm(x) · row of that token</M>, for all {j.vocab.toLocaleString()} rows. These raw scores are called logits. {j.model.tied ? <>In this model the rows are the <b>same table</b> used in the lookup step (“tied embeddings”), so the way in and the way out share one map of meaning.</> : <>This model keeps a second table for this, apart from the one in the lookup step.</>} Only differences between scores matter, not their absolute height.</>,
    quiz: { q: "Whose column is used to predict the next token?", options: [
      { t: "Only the last token’s", ok: true, why: "Right. Attention has already gathered what it needs from the others." },
      { t: "The average of all tokens", why: "The other columns are ignored here. They did their work through attention." },
    ] },
  },
  {
    id: "probs", part: 4, station: 6, stale: 6, title: "Scores become chances", term: "Probabilities", info: "softmax", Visual: V.ProbsVisual,
    plain: "The same trick as in attention turns the scores into chances that add up to 100%. This is the model’s complete answer: not one token, but a chance for every token.",
    now: (j) => <>{quote(j.flow.top[0].text)} has {pct(j.flow.top[0].p, 1)}, followed by {quote(j.flow.top[1].text)} with {pct(j.flow.top[1].p, 1)}.</>,
    maths: <><M>chance = e<sup>score</sup> ÷ sum of all e<sup>score</sup></M>. A high chance means “this is how such a text usually continues”, not “this is true”. That gap is one reason models can state wrong things confidently.</>,
    tryIt: "Ban or boost a token",
  },
  {
    id: "filter", part: 4, stale: 7, title: "Reshape the odds", term: "Temperature and filters", info: "temperature", Visual: V.FilterVisual,
    plain: "The model is finished; now the settings take over. Temperature makes the odds sharper or flatter. Filters remove unlikely tokens, and what remains is scaled back up to 100%.",
    now: (j) => j.preview.greedy ? <>Greedy mode skips this and takes the top token.</> : <>With temperature {j.cfg.temperature}, {j.preview.alive.toLocaleString()} {j.preview.alive === 1 ? "token is" : "tokens are"} left in the draw.</>,
    maths: <>Temperature divides every score before the softmax: <M>e<sup>score ÷ T</sup></M>. Below 1 favours the leader, above 1 helps the others. <b>Top-k</b> keeps the k best, <b>top-p</b> keeps the smallest group whose chances reach p, and <b>min-p</b> drops anything far behind the leader. None of this changes the model.</>,
    tryIt: "Change the temperature",
  },
  {
    id: "dice", part: 4, station: 7, stale: 7, title: "The draw", term: "Sampling", info: "sample_mode", Visual: V.DiceVisual,
    plain: "Lay the remaining tokens along a line, each as wide as its chance. Pick a random point on the line. Whichever token it lands in comes next.",
    now: (j) => j.preview.chosen ? <>The pick is {quote(j.preview.chosen.text)}, which had a {chance(j.preview.chosen.p)} chance.</> : null,
    maths: <>The random number comes from a seeded generator, so the same seed and settings give the same text again. All of the randomness in a reply comes from this one step. Everything before it is plain arithmetic.</>,
    quiz: { q: "You ask the same question twice and get different answers. Why?", options: [
      { t: "The random point landed elsewhere", ok: true, why: "Yes. The chances for the first token were identical, and different picks then lead down different paths." },
      { t: "The model learned from the first question", why: "It learns nothing while you chat. Its numbers are fixed." },
    ] },
    tryIt: "Try greedy mode",
  },
  {
    id: "append", part: 4, station: 8, stale: 8, title: "Add the new token", term: "Output token", info: "autoregressive", Visual: V.AppendVisual,
    plain: "The chosen token goes on the end of the text. The model can’t take it back: from now on its own token is part of what it reads.",
    now: (j) => endState(j) === "closed" ? <>The model has already closed its turn, so a chat app would stop here. You can still add {quote(j.preview.chosen?.text ?? "")} to see what it would write next.</> : j.preview.chosen ? <>{quote(j.preview.chosen.text)} would be added. It’s still a preview; press <b>Add the token</b> to make it real.</> : null,
    maths: <>Feeding output back in as input is called autoregression. It’s why an unlucky early pick can steer a whole reply, and why asking for step-by-step reasoning can help: the written steps become input for later ones.</>,
  },
  {
    id: "memory", part: 4, stale: 8, title: "What it keeps for next time", term: "KV cache", info: "kv_cache", Visual: V.MemoryVisual,
    plain: "Reading everything again for each new token would be wasteful. So every layer keeps the keys and values it already worked out, and next time only the new token goes through the layers.",
    now: (j) => <>{j.flow.tokens.length} tokens are remembered, so the next step handles 1 token instead of {j.flow.tokens.length + 1}.</>,
    maths: <>Earlier tokens can’t see later ones, so their keys and values never change and are safe to reuse. Queries aren’t kept, because only the newest token asks. The cache grows with every token, which is why long chats need more memory. It changes the speed, not the result.</>,
    fit: (j) => {
      const warning = cacheWarning(j);
      return warning ? {
        maths: <>{warning}</>,
        plain: "The model keeps earlier keys and values so it can use them again.",
        now: () => <>{warning}</>,
      } : null;
    },
    mixup: "This isn’t long-term memory. It’s a saved copy of work on the current text, and it’s thrown away afterwards.",
  },
  {
    id: "loop", part: 4, stale: 8, title: "Go round again", term: "Generation loop", info: "generate", Visual: V.LoopVisual,
    plain: (j) => <>All of that produced one token. To write a sentence, the whole trip is repeated for every token until the model picks {stopTokens(j.flow).length > 1 ? "an" : "its"} end marker{stopTokens(j.flow).map((e, i) => <React.Fragment key={e.id}>{i ? " or " : ", "}<code>{e.text}</code></React.Fragment>)}.{j.turns && j.flow.end && <> <code>{j.flow.end.text}</code> is what we left out of the last turn at the start.</>}</>,
    now: (j) => endState(j) === "closed" ? <>The model picked its end marker, so this reply is finished. That’s the loop done.</> : j.flow.end ? <>At this point, {stopChance(j)}.</> : null,
    maths: <>There’s no plan for the full sentence stored anywhere you can point to. There is only the text so far and the next choice. Generation also stops at a length limit or at a stop phrase you set.</>,
    quiz: { q: "How does the model know when to stop?", options: [
      { t: "It picks the end marker as its next token", ok: true, why: "Exactly, and that closes the turn we left open in part 1." },
      { t: "It plans the length before it starts", why: "Nothing in this process sets a length. Stopping is just another token choice." },
    ] },
  },
];

export const stepById = Object.fromEntries(STEPS.map((s) => [s.id, s])) as Record<string, Step>;
/** A step as it reads for the model, the settings and the run on screen. */
export const stepFor = (id: string, j: Journey): Step => ({ ...stepById[id], ...stepById[id].fit?.(j) });
export const numberOf = (id: string) => STEPS.findIndex((s) => s.id === id) + 1;

export type Tutorial = { id: string; title: string; blurb: string; minutes: number; steps: string[] };
export const TUTORIALS: Tutorial[] = [
  { id: "quick", title: "The short version", minutes: 4, blurb: "The whole idea in 11 steps, from the transformer map into a layer and attention. Start here if this is all new.", steps: ["part:transformer", "text", "split", "lookup", "map", "part:attention", "shares", "repeat", "probs", "dice", "loop"] },
  { id: "full", title: "The full journey", minutes: 15, blurb: "Every single step, from your text to the next token.", steps: STEPS.map((s) => s.id) },
  { id: "chat", title: "Chat markers explained", minutes: 3, blurb: "What <|im_start|> means, and why the last <|im_end|> isn’t there.", steps: ["text", "wrap", "openturn", "split", "ids", "loop"] },
  { id: "attention", title: "Attention, move by move", minutes: 6, blurb: "How a token looks back and decides what matters.", steps: ["stream", "map", "norm", "qkv", "position", "scores", "shares", "blend", "heads", "addattn"] },
  { id: "thinking", title: "The rest of the layer", minutes: 5, blurb: "Neurons, the running total, and how a guess forms.", steps: ["map", "addattn", "mlp", "neurons", "addmlp", "repeat", "confidence"] },
  { id: "picking", title: "Picking the token", minutes: 5, blurb: "Scores, chances, temperature, the draw and memory.", steps: ["match", "probs", "filter", "dice", "append", "memory", "loop"] },
];
