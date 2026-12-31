// The Glass details: three true facts for the stop, and the Words and Numbers panels built from the server's data.
import test, { after } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { load, close } from "./load.mjs";

const FX = JSON.parse(readFileSync(new URL("./glass-details.fixtures.json", import.meta.url), "utf8"));
const { JourneyProvider, traitsOf, parseTurns } = await load("/src/flow/journey/data.ts");
const { Details } = await load("/src/flow/glass/Details.tsx");
const { Glass } = await load("/src/flow/glass/Glass.tsx");
const { factsOf } = await load("/src/flow/glass/facts.ts");
const { Closer } = await load("/src/flow/glass/Closer.tsx");
const { STEPS } = await load("/src/flow/journey/steps.tsx");
after(close);

const decode = (s) => s
  .replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, "\"")
  .replace(/&#x27;/g, "'").replace(/&#39;/g, "'").replace(/&amp;/g, "&");
const plain = (html) => decode(html.replace(/<!--.*?-->/g, "").replace(/<[^>]+>/g, " ")).replace(/\s+/g, " ").replace(/ ([.,:)])/g, "$1").trim();
const bareText = (html) => decode(html.replace(/<!--.*?-->/g, "").replace(/<[^>]+>/g, "")).replace(/\s+/g, " ").trim();
const attr = (attrs, name) => {
  const m = new RegExp(`(?:^|\\s)${name}="([^"]*)"`).exec(attrs);
  return m ? decode(m[1]) : null;
};
const buttons = (html) => [...html.matchAll(/<button\b([^>]*)>([\s\S]*?)<\/button>/g)].map((m) => ({
  attrs: m[1], label: attr(m[1], "aria-label"), pressed: attr(m[1], "aria-pressed"),
  disabled: /(?:^|\s)disabled(?:=|\s|$)/.test(m[1]), text: decode(m[2].replace(/<[^>]+>/g, "")),
}));
const factBlocks = (html) => (html.match(/class="gd-facts c-facts/g) ?? []).length;
const factPairs = (html) => [...html.matchAll(/<strong>([\s\S]*?)<\/strong><p>([\s\S]*?)<\/p>/g)].map((m) => [decode(m[1]), decode(m[2])]);

const shown = (t) => {
  if (/^[\s·]*$/.test(t.text) && !t.special) {
    if (/^[\r\n]+$/.test(t.text)) return "↵".repeat(t.text.length);
    if (/^ +$/.test(t.text)) return t.text.length > 4 ? `· ×${t.text.length}` : "·".repeat(t.text.length);
  }
  return t.text.replace(/\n/g, "↵").replace(/\t/g, "⇥").replace(/^ /, "·").replace(/ $/, "·") || "∅";
};

const layers = (n) => [0, ...Array.from({ length: n }, (_, i) => i + 1)].map((layer, i) => ({
  name: i ? `Layer ${layer - 1}` : "Embedding", layer: layer - 1,
  guess: { id: 7, text: " Paris", p: 0.5 },
  top: [{ id: 7, text: " Paris", p: 0.5 }, { id: 8, text: " a", p: 0.2 }],
  final_p: 0.5, attn_norm: null, mlp_norm: null, attends: [],
}));

function journey(tokens, {
  tokIdx = 0, token = "match", written = 0, vocab = 49152, dim = 576, nLayers = 2, locked = false,
  turns = parseTurns(tokens), flow = {}, preview = {}, inside = null,
  cfg = { mode: "sample", temperature: 1, top_k: 0, top_p: 1, min_p: 0 },
  model = traitsOf({ n_heads: 1, n_kv_heads: 1 }, null),
} = {}) {
  const pos = tokens.length - 1;
  const picked = tokens[tokIdx];
  const top = [{ id: 7, text: " Paris", p: 0.7, logit: 9 }, { id: 8, text: " a", p: 0.3, logit: 8 }];
  const f = {
    version: {}, pos, tokens, top, stops: [], stop_after: 0, finished: false, end: null, run_end: null,
    cache_warning: null, fresh: null, layers: layers(nLayers), final: { before: 1, after: 1, winner: { id: 7, text: " Paris" } },
    logits: { ids: [7, 8], values: [9, 8] },
    compose: { mode: turns ? "chat" : "raw", rendered: "", template_used: Boolean(turns) },
    embeddings: { strips: { shape: [0], dtype: "f32", b64: "" }, norms: [] },
    looks: null, sampler: { uniform_draws: [{ kind: "final", u: 0.4 }], stages: [] }, ms: 1, ...flow,
  };
  const bytes = new TextEncoder().encode(picked?.text ?? "");
  const t = token === "match" && picked
    ? { empty: false, i: tokIdx, id: picked.id, text: picked.text, bytes: [...bytes], norm: 1, sample: [], dim, vocab, strip: [], neighbors: [] }
    : token;
  return {
    flow: f,
    preview: { stages: [], rows: top, alive: 2, chosen: { id: 7, text: " Paris", p: 0.7, rank: 1 }, u: 0.4, greedy: false, usingServer: true, serverWarning: null, approximate: false, ...preview },
    cfg,
    inside, waiting: false, late: null, token: t, detailError: null, slot: 0, setSlot() {}, head: null, setHead() {},
    neuron: null, setNeuron() {}, word: null, setWord() {}, tokIdx, setTokIdx() {}, locked,
    dim, vocab, nLayers, last: tokens[pos], turns, written, model,
    full: null, ignoreEnd: false,
  };
}

const showDetails = (j, props = {}) => renderToString(h(JourneyProvider, { value: j }, h(Details, { at: 0, openPart() {}, ...props })));
const showGlass = (j, props = {}) => renderToString(h(JourneyProvider, { value: j }, h(Glass, {
  j, ref: null, at: 0, onSettle() {}, prompt: "", onWrite: async () => {}, busy: false, onAdd() {}, onPlay() {},
  onStop() {}, playing: false, canAdd: true, foot: null, ...props,
})));
const pickedLine = (html) => bareText(html.match(/<p class="gd-picked-line"[\s\S]*?<\/p>/)?.[0] ?? "");

const classify = (tokens, expectedSplit) => {
  const actual = { "Your words": 0, "Reply": 0, "Markers": 0, "Earlier messages": 0 };
  for (const b of tokens) {
    const m = /^(.+?), place \d+: /.exec(b.label ?? "");
    assert.ok(m, `chip has a readable label: ${b.label}`);
    assert.ok(m[1] in actual, `known label: ${m[1]}`);
    actual[m[1]]++;
  }
  for (const [label, n] of Object.entries(expectedSplit)) assert.equal(actual[label], n, `chips labelled ${label}`);
};
const checkWordChips = (html, tokens, expectedSplit) => {
  const chips = buttons(html).filter((b) => /, place \d+: /.test(b.label ?? ""));
  assert.equal(chips.length, tokens.length);
  const pressed = chips.filter((b) => b.pressed === "true");
  const j = chips.length;
  assert.ok(j > 0);
  tokens.forEach((t, i) => {
    const c = chips[i];
    assert.ok(c.label.endsWith(`, place ${i}: ${shown(t)}`), `chip ${i} names place and visible text: ${c.label}`);
    assert.equal(c.text, shown(t), `chip ${i} shows the visible token`);
    assert.equal(c.pressed, i === chips.findIndex((x) => x.pressed === "true") ? "true" : "false");
  });
  assert.equal(pressed.length, 1);
  classify(chips, expectedSplit);
};

const splitText = (html) => plain(html.match(/<div class="gd-split"[\s\S]*?<\/div>/)?.[0] ?? "");
const numberRows = (html) => buttons(html)
  .filter((b) => /^Place \d+: /.test(b.label ?? ""))
  .map((b) => {
    const m = /^Place (\d+): (.*), number ([\d,]+)(?:, hidden)?$/.exec(b.label);
    return { i: Number(m[1]), text: m[2], id: m[3], pressed: b.pressed, disabled: b.disabled, label: b.label };
  });

/* ------------------------------------------------------------------ facts */
test("factsOf tells the truth for each kind of stop from the model's own data", () => {
  const j = journey(FX.default, { tokIdx: 20 });
  const words = factsOf(j, 0);
  assert.deepEqual(words.map((x) => x[0]), ["28", "20", "0"]);
  assert.match(words[0][1], /28|tokens go/);
  assert.match(words[1][1], /hidden from the glass/);
  assert.match(words[2][1], /written by the model/);
  const numbers = factsOf(j, 1);
  assert.deepEqual(numbers.map((x) => x[0]), ["49,152", "5,065", "27"]);
  assert.match(numbers[1][1], /“ocean”/);
  const meaning = factsOf(j, 2);
  assert.deepEqual(meaning.slice(0, 2).map((x) => x[0]), ["576", "48"]);
  assert.equal(meaning[2][0], "2");
  const layer = factsOf(j, 3);
  assert.equal(layer[0][1], "There is no attention data for this layer.");
  assert.equal(layer[1][1], "There is no neuron data for this layer.");
  assert.equal(layer[2][0], "50% sure");
  assert.match(layer[2][1], /“Paris”/);
  const answer = factsOf(j, 5);
  assert.deepEqual(answer.map((x) => x[0]), ["70%", "2", "–"]);
  assert.match(answer[0][1], /“Paris”, its favourite/);
  assert.match(answer[2][1], /no end marker/i);
});

test("three facts sit in the glass pane on a wide stage, and in the panel once on a narrow stage", () => {
  const j = journey(FX.default, { tokIdx: 20 });
  for (const at of [0, 1, 2, 3, 4, 5]) {
    const want = factsOf(j, at);
    assert.equal(want.length, 3);
    const wideGlass = showGlass(j, { at, narrow: false });
    assert.equal(factBlocks(wideGlass), 1, `glass facts at ${at}`);
    assert.ok(wideGlass.indexOf('class="g-front') < wideGlass.indexOf('class="gd-facts'), `facts are inside the front pane at ${at}`);
    assert.deepEqual(factPairs(wideGlass), want, `glass fact text at ${at}`);
    assert.equal(factBlocks(showGlass(j, { at, narrow: true })), 0, `no facts in the glass on a narrow stage at ${at}`);
    assert.equal(factBlocks(showDetails(j, { at, narrow: false })), 0, `no facts in the panel on a wide stage at ${at}`);
    const narrowPanel = showDetails(j, { at, narrow: true });
    assert.equal(factBlocks(narrowPanel), 1, `facts in the panel on a narrow stage at ${at}`);
    assert.deepEqual(factPairs(narrowPanel), want, `panel fact text at ${at}`);
    const body = at === 0 ? "gd-chips" : at === 1 ? "gd-list-cols" : at === 2 ? "gd-meaning" : at <= 4 ? "gd-layer" : "gd-answer";
    assert.ok(narrowPanel.indexOf("gd-facts") < narrowPanel.indexOf(body), `facts are the first area of the panel at ${at}`);
    assert.equal(showDetails(j, { at, narrow: false }).includes("gd-facts"), false);
    assert.equal(showDetails(j, { at, narrow: true, writing: true }).includes("gd-facts"), false, `facts hidden while writing at ${at}`);
  }
});

/* ------------------------------------------------------------------ words */
test("Words panel matches the server's tokens for the default prompt", () => {
  const tokens = FX.default, j = journey(tokens, { tokIdx: 20 });
  const html = showDetails(j, { at: 0 });
  assert.match(plain(html), /^Words, in detail/);
  checkWordChips(html, tokens, { "Your words": 8, "Reply": 0, "Markers": 14, "Earlier messages": 6 });
  const split = splitText(html);
  for (const s of ["Your words 8", "Reply 0", "Markers 14", "Earlier messages 6", "= 28 tokens"]) assert.ok(split.includes(s), `split shows ${s}: ${split}`);
  assert.equal(pickedLine(html), "Place 20: “·ocean” is a whole word and takes 6 bytes.");
  assert.match(html, /href="#flow\/tokenizer"/);
  assert.match(plain(html), /· is a space, ↵ is a line break/);
  assert.match(html, /aria-pressed="true"[^>]*>·ocean<|class="gd-chip[^"]*gd-picked[^"]*"[^>]*aria-pressed="true"/);
  // The picked token alone is marked, and the bytes wait for the token row that matches it.
  const wrong = showDetails(journey(tokens, { tokIdx: 20, token: { empty: false, i: 0, id: 1, text: "<|im_start|>", bytes: [1], dim: 576, vocab: 49152, strip: [], neighbors: [] } }), { at: 0 });
  assert.equal(pickedLine(wrong), "Place 20: “·ocean” is a whole word.");
});

test("Words panel matches the server's tokens for a one-word prompt and for raw text", () => {
  const one = FX["one-word"], j1 = journey(one, { tokIdx: 24 });
  const h1 = showDetails(j1, { at: 0 });
  checkWordChips(h1, one, { "Your words": 1, "Reply": 0, "Markers": 14, "Earlier messages": 16 });
  assert.match(splitText(h1), /= 31 tokens/);
  assert.equal(pickedLine(h1), "Place 24: “Ocean” is a whole word and takes 5 bytes.");

  const raw = FX.raw, j2 = journey(raw, { tokIdx: 3 });
  const h2 = showDetails(j2, { at: 0 });
  checkWordChips(h2, raw, { "Your words": 9, "Reply": 0, "Markers": 0, "Earlier messages": 0 });
  assert.match(splitText(h2), /Your words 9 Reply 0 Markers 0 Earlier messages 0 = 9 tokens/);
  assert.equal(pickedLine(h2), "Place 3: “·ocean” is a whole word and takes 6 bytes.");
  assert.doesNotMatch(plain(h2), /is a line break/);
});

test("a reply is told apart from earlier messages, and a part of a word is described as such", () => {
  const tokens = [
    ...FX.default,
    { i: 28, uid: 29, id: 260, text: " the", piece: "Ġthe", special: false, hidden: false },
    { i: 29, uid: 30, id: 5065, text: " ocean", piece: "Ġocean", special: false, hidden: false },
  ];
  const j = journey(tokens, { tokIdx: 28, written: 2 });
  const html = showDetails(j, { at: 0 });
  const chips = buttons(html).filter((b) => /, place \d+: /.test(b.label ?? ""));
  assert.equal(chips.length, 30);
  assert.match(chips[28].label, /^Reply, place 28: ·the$/);
  assert.match(chips[29].label, /^Reply, place 29: ·ocean$/);
  assert.match(splitText(html), /Reply 2/);
  assert.match(splitText(html), /= 30 tokens/);

  // A token cut from a longer word is not called a whole word.
  const cut = [
    { i: 0, uid: 1, id: 50, text: "cap", piece: "cap", special: false, hidden: false },
    { i: 1, uid: 2, id: 51, text: "ital", piece: "ital", special: false, hidden: false },
  ];
  const jc = journey(cut, { tokIdx: 0, turns: null });
  const hc = showDetails(jc, { at: 0 });
  assert.equal(pickedLine(hc), "Place 0: “cap” is part of the word “capital” and takes 3 bytes.");
});

test("Words panel never draws more than 120 chips or rows and offers the rest", () => {
  const tokens = [];
  const add = (text, id, special = false) => tokens.push({ i: tokens.length, uid: tokens.length + 1, id, text, piece: text, special, hidden: false });
  add("<|im_start|>", 1, true); add("system", 9690); add("\n", 198);
  for (const [text, id] of [["You", 2683], [" are", 359], [" a", 253], [" helpful", 5356], [" assistant", 11173], [".", 30]]) add(text, id);
  add("<|im_end|>", 2, true); add("\n", 198); add("<|im_start|>", 1, true); add("user", 4093); add("\n", 198);
  const pool = [[" wave", 100], [" the", 260], [" sea", 5065], [" and", 200], [" ocean", 5066]];
  while (tokens.length < 244) {
    const [text, id] = pool[tokens.length % pool.length];
    add(text, id);
  }
  add("<|im_end|>", 2, true); add("\n", 198); add("<|im_start|>", 1, true); add("ass", 520); add("istant", 9531); add("\n", 198);
  assert.equal(tokens.length, 250);
  const jw = journey(tokens, { tokIdx: 240 });
  const words = showDetails(jw, { at: 0 });
  const chips = buttons(words).filter((b) => /, place \d+: /.test(b.label ?? ""));
  assert.equal(chips.length, 120);
  assert.equal(chips.filter((b) => b.pressed === "true").length, 1);
  assert.ok(chips.some((b) => b.pressed === "true" && b.label.includes("place 240:")), "the picked token is among the chips drawn");
  assert.ok(chips.every((b, k) => b.label.includes(`place ${Number(/place (\d+):/.exec(chips[0].label)[1]) + k}:`)), "chips stay in order");
  assert.match(plain(words), /Show all 250 tokens/);
  assert.match(splitText(words), /Your words 230 Reply 0 Markers 14 Earlier messages 6 = 250 tokens/);

  const numbers = showDetails(jw, { at: 1 });
  const rows = numberRows(numbers);
  assert.equal(rows.length, 120);
  assert.equal(rows.filter((r) => r.pressed === "true").length, 1);
  assert.ok(rows.some((r) => r.pressed === "true" && r.i === 240), "the picked token row is drawn");
  assert.ok(rows.every((r, k) => r.i === rows[0].i + k), "rows stay in order");
  assert.match(plain(numbers), /Show all 250 tokens/);
});

/* ------------------------------------------------------------------ numbers */
function checkNumbers(html, tokens, picked, shownPlaces, vocab = 49152) {
  const rows = numberRows(html);
  assert.equal(rows.length, shownPlaces.length);
  shownPlaces.forEach((place, k) => {
    const t = tokens[place];
    assert.equal(rows[k].i, place);
    assert.equal(rows[k].text, shown(t));
    assert.equal(rows[k].id, t.id.toLocaleString());
    assert.equal(rows[k].pressed, String(place === picked));
  });
  const tok = tokens[picked];
  const max = vocab - 1;
  const wantPct = (tok.id / max) * 100;
  const mark = /class="gd-scale-mark" style="left:([\d.]+)%"/.exec(html);
  assert.ok(mark, "the dictionary line has a mark");
  assert.ok(Math.abs(Number(mark[1]) - wantPct) < 1e-6, `mark sits at ${wantPct}%: ${mark[1]}`);
  const text = plain(html);
  assert.ok(text.includes(`0 ${max.toLocaleString()}`), "line runs from 0 to vocab - 1");
  assert.ok(text.includes(`Token number ${tok.id.toLocaleString()} sits on this line from 0 to ${max.toLocaleString()}`));
  assert.match(text, /A number’s position carries no meaning/);
  assert.match(html, /href="#flow\/ids"/);
}

test("Numbers panel starts with the dictionary line, lists the tokens on the glass in columns, then repeats", () => {
  const cases = [
    ["default", 20, Array.from({ length: 8 }, (_, i) => i + 14), 28],
    ["one-word", 24, [24], 31],
    ["raw", 3, Array.from({ length: 9 }, (_, i) => i), 9],
  ];
  for (const [name, picked, shownPlaces, total] of cases) {
    const tokens = FX[name], j = journey(tokens, { tokIdx: picked });
    const html = showDetails(j, { at: 1 });
    assert.match(plain(html), /^Numbers, in detail/, name);
    checkNumbers(html, tokens, picked, shownPlaces);
    const dict = html.indexOf("gd-vocab");
    const list = html.indexOf("gd-list-cols");
    assert.ok(dict >= 0 && dict < list, `${name}: dictionary line comes before the list`);
    if (name !== "raw") {
      assert.ok(list < html.indexOf("gd-repeats"), `${name}: repeats come after the list`);
      assert.match(plain(html), new RegExp(`Show all ${total} tokens`), `${name}: button shows every token`);
    } else {
      assert.doesNotMatch(plain(html), /Show all \d+ tokens/, "raw text already shows every token");
    }
  }
});

test("Numbers panel reports repeated tokens with all their places, and leaves the block out when nothing repeats", () => {
  const tokens = FX.default;
  const html = showDetails(journey(tokens, { tokIdx: 20 }), { at: 1 });
  const got = {};
  tokens.forEach((t, i) => (got[t.id] ??= { text: shown(t), places: [] }).places.push(i));
  for (const [id, r] of Object.entries(got)) {
    if (r.places.length < 2) continue;
    assert.ok(plain(html).includes(`${r.text} number ${Number(id).toLocaleString()} places ${r.places.join(", ")}`), `repeat row for ${id}: ${plain(html)}`);
  }
  assert.match(plain(html), /The same token always has the same number/);

  const raw = FX.raw;
  const noRepeats = showDetails(journey(raw, { tokIdx: 3 }), { at: 1 });
  assert.equal(noRepeats.includes("gd-repeats"), false);
  assert.doesNotMatch(plain(noRepeats), /same token|more than once/);
});

/* ------------------------------------------------------------------ meaning */
const meaningToken = (overrides = {}) => ({
  empty: false, i: 20, id: 5065, text: " ocean", bytes: [32, 111, 99, 101, 97, 110], norm: 1,
  dim: 12, vocab: 49152, strip: [0.5, -0.25, 0, 1], sample: [1.25, -0.5, 0.25],
  neighbors: [
    { id: 1, text: "<|im_start|>", sim: 0.91, dot: 0, norm: 1 },
    { id: 2, text: " ", sim: 0.82, dot: 0, norm: 1 },
    { id: 3, text: "\n", sim: 0.73, dot: 0, norm: 1 },
    { id: 4, text: "\uFFFD", sim: 0.64, dot: 0, norm: 1 },
    { id: 5, text: " Ocean", sim: 0.55, dot: 0, norm: 1 },
  ],
  ...overrides,
});

test("Meaning panel shows the picked token's numbers, samples and neighbours from the token data", () => {
  const j = journey(FX.default, { tokIdx: 20, dim: 12, token: meaningToken() });
  const html = showDetails(j, { at: 2 });
  const text = plain(html);
  for (const s of ["12 numbers", "4 bars", "about 3 numbers each", "1.25", "−0.50", "0.25", "0.91", "0.82", "0.73", "0.64", "0.55"]) {
    assert.ok(text.includes(s), `meaning panel shows ${s}: ${text.slice(0, 500)}`);
  }
  for (const n of ["marker <|im_start|>", "a space", "a line break", "part of a character", "“·Ocean”"]) {
    assert.ok(text.includes(n), `neighbour named readably: ${n}`);
  }
  for (const n of ["NaN", "undefined", "null"]) assert.equal(text.includes(n), false);
  assert.match(html, /role="img" aria-label="[^"]*: similarity 0\.91"/);
  assert.match(html, /style="width:91%"/);
  assert.match(html, /href="#flow\/embedding"/);
  assert.match(text, /Word order comes in later, inside attention/);
  const learned = plain(showDetails(journey(FX.default, { tokIdx: 20, dim: 12, token: meaningToken(), model: { ...j.model, learnedPlaces: true, rope: false } }), { at: 2 }));
  assert.match(learned, /learned list for the place/);
  assert.doesNotMatch(learned, /Word order comes in later/);
  const plainModel = plain(showDetails(journey(FX.default, { tokIdx: 20, dim: 12, token: meaningToken(), model: { ...j.model, learnedPlaces: false, rope: false } }), { at: 2 }));
  assert.doesNotMatch(plainModel, /Word order comes in later|learned list for the place/);
});

test("Meaning panel waits for the picked token, hides old numbers, and survives missing data", () => {
  const stale = journey(FX.default, { tokIdx: 19, dim: 12, token: meaningToken({ i: 20 }) });
  const waiting = showDetails(stale, { at: 2 });
  const waitText = plain(waiting);
  assert.match(waiting, /aria-busy="true"/);
  assert.match(waitText, /Loading this token’s numbers/);
  assert.doesNotMatch(waitText, /0\.91|1\.25|Ocean/);

  const missing = journey(FX.default, { tokIdx: 20, dim: 12, token: meaningToken({ strip: undefined, sample: undefined, neighbors: undefined }) });
  const htmlMissing = showDetails(missing, { at: 2 });
  const missingText = plain(htmlMissing);
  for (const bad of ["NaN", "undefined", "null"]) assert.equal(missingText.includes(bad), false);
  assert.match(missingText, /No pattern is available/);
  assert.match(missingText, /No neighbours are available/);

  const noToken = showDetails(journey(FX.default, { tokIdx: 20, dim: 12, token: null }), { at: 2 });
  assert.match(plain(noToken), /Loading this token’s numbers/);
});

/* ------------------------------------------------------------------ layer attention */
const encF32 = (values) => {
  const buf = Buffer.alloc(values.length * 4);
  values.forEach((v, i) => buf.writeFloatLE(v, i * 4));
  return { shape: [1, values.length], dtype: "f32", b64: buf.toString("base64") };
};
const layerData = ({ head = 1, heads = 2, keys, lookVals = [0.78, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05] } = {}) => {
  const T = FX.default.length;
  const w = new Array(2 * T).fill(0);
  const lookHead = new Array(T).fill(0);
  [[23, 3], [20, 1], [15, 2], [8, 4], [22, 5], [0, 6], [1, 7]].forEach(([place, h], k) => {
    w[place] = lookVals[k] ?? 0;
    lookHead[place] = h;
  });
  const flowLooks = { w: encF32(w), head: [lookHead, new Array(T).fill(0)], heads, busy: [1, 2], width: 4 };
  const k = keys ?? [
    [23, "\n", 0.6], [20, " ocean", 0.2], [3, "You", 0.1], [2, "\n", 0.05],
    [22, "<|im_end|>", 0.03], [0, "<|im_start|>", 0.015], [1, "system", 0.003], [8, ".", 0.002],
  ];
  return {
    flowLooks,
    inside: {
      slot: 0, layer: 0, n_slots: 2, pos: 27, head,
      dims: { d_model: 576, heads, kv_heads: heads, head_dim: 64 },
      query: { keys: k.map(([i, text, ww], n) => ({ i, text, position: i, allowed: true, dot: 0, score: 0, w: ww, v_norm: 1, gives: 0 })) },
      heads: Array.from({ length: heads }, (_, h) => ({ head: h, kv_head: 0, top: { i: h === head ? 23 : 20, text: h === head ? "\n" : " ocean", w: h === head ? 0.6 : 0.25 }, self_w: 0, out_norm: null })),
    },
  };
};

test("Layer panel shows the strongest looks and the followed head's shares from the data", () => {
  const { flowLooks, inside } = layerData();
  const j = journey(FX.default, { inside, flow: { looks: flowLooks } });
  const html = showDetails(j, { at: 3 });
  const text = plain(html);
  const lists = [...html.matchAll(/<ul class="gd-share-list"[\s\S]*?<\/ul>/g)].map((m) => plain(m[0]));
  assert.equal(lists.length, 2);
  assert.equal((lists[0].match(/head \d+/g) ?? []).length, 6, "up to six looks");
  for (const s of ["78%", "head 3", "a hidden token of the chat markers", "50%", "head 1", "20%", "head 5", "a hidden chat marker"]) {
    assert.ok(lists[0].includes(s), `look shows ${s}: ${lists[0]}`);
  }
  assert.equal((lists[1].match(/· place \d+/g) ?? []).length, 3, "followed head starts folded to three rows");
  for (const s of ["60%", "20%", "10%"]) assert.ok(lists[1].includes(s), `followed head shows ${s}: ${lists[1]}`);
  assert.match(plain(html), /Show more/);
  assert.match(html, /href="#flow\/layer-0\/attention"/);
  assert.match(html, /href="#flow\/layer-0\/attention\/heads"/);
  assert.match(html, /href="#flow\/layer-0\/mlp"/);
  assert.match(html, /href="#flow\/stream"/);
  const headButtons = buttons(html).filter((b) => /class="gd-head"/.test(b.attrs));
  assert.equal(headButtons.length, 2);
  const pressedHeads = headButtons.filter((b) => b.pressed === "true").map((b) => plain(b.text));
  assert.equal(pressedHeads.length, 1);
  assert.match(pressedHeads[0], /^Head 1/);
  assert.match(pressedHeads[0], /a line break/);
  assert.match(pressedHeads[0], /60%/);
  for (const bad of ["NaN", "undefined", "null"]) assert.equal(text.includes(bad), false);
});

test("Layer panel handles one head and shows no attention data without breaking", () => {
  const one = layerData({ head: 0, heads: 1, keys: [[23, "\n", 1]] });
  const jOne = journey(FX.default, { inside: one.inside, flow: { looks: one.flowLooks } });
  const hOne = showDetails(jOne, { at: 3 });
  const pressedOne = buttons(hOne).filter((b) => /class="gd-head"/.test(b.attrs) && b.pressed === "true").map((b) => plain(b.text));
  assert.equal(pressedOne.length, 1);
  assert.match(pressedOne[0], /^Head 0/);
  assert.match(plain(hOne), /100%/);

  const jNone = journey(FX.default, { flow: { looks: null }, inside: null });
  const hNone = showDetails(jNone, { at: 3 });
  assert.ok(hNone.includes("gd-layer"));
  assert.doesNotMatch(plain(hNone), /NaN|undefined|null/);
  assert.doesNotMatch(hNone, /gd-head[^-]/);
  assert.match(plain(hNone), /This stop follows the last token/);

  const jLoad = journey(FX.default, { flow: { looks: layerData().flowLooks }, inside: null });
  const hLoad = showDetails(jLoad, { at: 3 });
  assert.match(hLoad, /aria-busy="true"/);
  assert.match(plain(hLoad), /Loading layer 0/);
  assert.doesNotMatch(plain(hLoad), /NaN|undefined|null/);
});

const streamData = (postId = 1) => ({
  pre: { norm: 100, top: [{ id: 1, text: " sea", p: 0.5 }, { id: 2, text: " the", p: 0.25 }, { id: 3, text: ".", p: 0.125 }] },
  attn: { norm: 10 },
  mid: { norm: 110, top: [{ id: 1, text: " sea", p: 0.6 }, { id: 2, text: " the", p: 0.2 }, { id: 3, text: ".", p: 0.1 }] },
  mlp: { norm: 20 },
  post: { norm: 120, top: [{ id: postId, text: postId === 1 ? " sea" : " the", p: postId === 1 ? 0.8 : 0.7 }, { id: 2, text: " the", p: 0.1 }, { id: 3, text: ".", p: 0.05 }] },
});
const neurons = [
  { n: 50, act: 4, gate: null, opened: null, up: null, promotes: [" sea", "\n"] },
  { n: 12, act: -1.5, gate: null, opened: null, up: null, promotes: [" the"] },
  { n: 3, act: 0.5, gate: null, opened: null, up: null, promotes: [] },
  { n: 4, act: 0.4, gate: null, opened: null, up: null, promotes: ["."] },
  { n: 5, act: 0.3, gate: null, opened: null, up: null, promotes: ["a"] },
];

test("Layer panel shows the neural half for gated and plain models", () => {
  const base = layerData();
  for (const kind of ["gated", "plain"]) {
    const inside = { ...base.inside, mlp: { kind, width: 100, busy: 7, activation: kind === "gated" ? "silu" : "gelu_new", peak: 4, neurons }, stream: streamData() };
    const html = showDetails(journey(FX.default, { inside, flow: { looks: base.flowLooks } }), { at: 3 });
    const text = plain(html);
    assert.match(text, /7 of 100 neurons clearly respond/);
    assert.match(text, /7%/);
    assert.match(text, /at least 5%/);
    assert.match(text, /Neuron 50/);
    assert.match(text, /4\.00/);
    assert.match(text, /“·sea”/);
    assert.match(text, /a line break/);
    assert.match(text, /not what the neuron means/);
    assert.equal((html.match(/gd-neuron-list[\s\S]*?<\/ul>/)?.[0].match(/<li/g) ?? []).length, 3, "neurons start folded to three rows");
    assert.match(text, /Show more/);
    for (const bad of ["NaN", "undefined", "null"]) assert.equal(text.includes(bad), false);
  }
});

test("Stream notes show the three guesses on one scale, the norms, and when the top guess stayed", () => {
  const base = layerData();
  const inside = {
    ...base.inside,
    mlp: { kind: "gated", width: 100, busy: 7, neurons },
    stream: streamData(),
  };
  const html = showDetails(journey(FX.default, { inside, flow: { looks: base.flowLooks } }), { at: 3 });
  const text = plain(html);
  for (const s of ["Before the layer", "After attention", "After the MLP", "50%", "60%", "80%", "The top guess did not change through this layer", "early, as if this were the last layer"]) {
    assert.ok(text.includes(s), `stream shows ${s}: ${text.slice(0, 500)}`);
  }
  for (const w of ["width:62.5%", "width:75%", "width:100%"]) assert.ok(html.includes(w), `shared scale bar ${w}`);
  assert.match(text, /Attention adds 10\.0 to notes of 100\.0, making 110\.0\./);
  assert.match(text, /MLP adds 20\.0 to notes of 110\.0, making 120\.0\./);
  const changed = showDetails(journey(FX.default, { inside: { ...inside, stream: streamData(2) }, flow: { looks: base.flowLooks } }), { at: 3 });
  assert.doesNotMatch(plain(changed), /top guess did not change/);
});

test("Mixture of experts shows what is known and leaves the neurons out", () => {
  const base = layerData();
  const inside = { ...base.inside, mlp: { kind: "other", experts: 8, top_k: 2 }, stream: streamData() };
  const html = showDetails(journey(FX.default, { inside, flow: { looks: base.flowLooks } }), { at: 3 });
  const text = plain(html);
  assert.match(text, /2 of 8 experts are chosen for each token/);
  assert.doesNotMatch(text, /clearly respond|Neuron 50/);
  assert.doesNotMatch(text, /NaN|undefined|null/);
  const unknown = showDetails(journey(FX.default, { inside: { ...inside, mlp: { kind: "other" } }, flow: { looks: base.flowLooks } }), { at: 3 });
  assert.match(plain(unknown), /does not open up into a single list of neurons/);
  assert.doesNotMatch(plain(unknown), /NaN|undefined|null/);
});

/* ------------------------------------------------------------------ answer */
const answerFixture = (over = {}) => {
  const probs = [0.5, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001];
  const texts = [" the", " sea", " ocean", " wave", ".", "\n", "light", "blue", "deep", "calm"];
  const top = probs.map((p, i) => ({ id: 100 + i, text: texts[i], p, logit: 10 - i * 0.5 }));
  top[4] = { id: 2, text: "<|im_end|>", p: 0.03, logit: 9 };
  top[5] = { id: 105, text: "\n", p: 0.02, logit: 8 };
  const logits = { ids: top.map((t) => t.id), values: top.map((t) => t.logit), texts: top.map((t) => t.text) };
  const end = { id: 2, text: "<|im_end|>", p: 0.03, logit: 9, rank: 5 };
  const flow = {
    top, logits, end, stops: [end], stop_after: 0.01,
    sampler: { uniform_draws: [{ kind: "final", u: 0.4 }], stages: [] },
    ...over.flow,
  };
  const preview = {
    stages: [
      { stage: "raw", alive: 1000, top: [{ id: 100, text: " the", p: 0.5 }, { id: 101, text: " sea", p: 0.2 }], complete: true },
      { stage: "temperature", alive: 1000, top: [{ id: 100, text: " the", p: 0.6 }, { id: 101, text: " sea", p: 0.25 }], complete: true },
      { stage: "top_k", alive: 50, top: [{ id: 100, text: " the", p: 0.65 }, { id: 101, text: " sea", p: 0.2 }], complete: true },
      { stage: "top_p", alive: 2, top: [{ id: 100, text: " the", p: 0.65 }, { id: 101, text: " sea", p: 0.2 }], complete: true },
    ],
    rows: [{ id: 100, text: " the", p: 0.65 }, { id: 101, text: " sea", p: 0.2 }, { id: 102, text: " ocean", p: 0.05 }],
    alive: 2,
    chosen: { id: 100, text: " the", p: 0.6, rank: 0 },
    u: 0.4, greedy: false, usingServer: true, serverWarning: null, approximate: false,
    ...over.preview,
  };
  const cfg = { mode: "sample", temperature: 0.7, top_k: 50, top_p: 0.95, min_p: 0, ...over.cfg };
  return journey(FX.default, { flow, preview, cfg, vocab: 1000 });
};

test("Answer panel lists ten rows and others adding to 100%, marking the picked token and end marker", () => {
  const j = answerFixture();
  const html = showDetails(j, { at: 5 });
  const text = plain(html);
  const rows = [...html.matchAll(/<li class="gd-answer-row[^"]*"[^>]*>([\s\S]*?)<\/li>/g)].map((m) => plain(m[1]));
  assert.equal(rows.length, 11);
  const picked = rows.filter((r) => /picked/.test(r));
  assert.equal(picked.length, 1);
  assert.match(picked[0], /“·the”/);
  assert.match(picked[0], /50%/);
  assert.match(picked[0], /10\.00/);
  assert.match(rows[4], /marker <\|im_end\|>/);
  assert.match(rows[4], /ends the reply/);
  assert.match(rows[10], /All other tokens/);
  assert.match(rows[10], /8%/);
  const shownProbs = [0.5, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001, 0.082];
  assert.ok(Math.abs(shownProbs.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  assert.match(text, /The pick/);
  assert.match(text, /“·the”/);
  assert.match(text, /50%/);
  assert.match(text, /3% before the settings/);
  assert.match(text, /1% after them/);
  for (const bad of ["NaN", "undefined", "null"]) assert.equal(text.includes(bad), false);
});

test("Answer panel lists the settings, the draw point and its token", () => {
  const j = answerFixture();
  const html = showDetails(j, { at: 5 });
  const text = plain(html);
  for (const s of ["Temperature 0.7", "Top-k 50", "Top-p 0.95", "2 tokens left", "50 tokens left"]) assert.ok(text.includes(s), `settings show ${s}`);
  assert.match(html, /class="fo-line tall"/);
  assert.match(html, /class="fo-point" style="left:40%"/);
  assert.match(text, /The point at 0\.400 landed on “·the”/);
  assert.match(html, /href="#flow\/probabilities"/);
  assert.match(html, /href="#flow\/sampling"/);
  assert.match(html, /href="#flow\/sampling\/draw"/);
});

test("Answer panel respects greedy, approximate and uncertain settings and hides missing stops", () => {
  const greedy = answerFixture({ preview: { greedy: true, u: null }, cfg: { mode: "greedy" } });
  const gt = plain(showDetails(greedy, { at: 5 }));
  assert.match(gt, /Greedy picking: the top token always wins/);
  assert.doesNotMatch(gt, /The point at/);

  const approx = answerFixture({ preview: { approximate: true } });
  const at = plain(showDetails(approx, { at: 5 }));
  assert.match(at, /This is an estimate\. The exact numbers follow as soon as your settings are saved\./);
  assert.match(at, /most likely pick/);
  assert.doesNotMatch(at, /The point at/);

  const uncertain = answerFixture({
    preview: { stages: [{ stage: "temperature", alive: 1000, top: [], complete: false, uncertain: true }] },
  });
  const ut = plain(showDetails(uncertain, { at: 5 }));
  assert.match(ut, /Exact chances appear once saved/);
  assert.doesNotMatch(ut, /The point at/);

  const noStop = answerFixture({ flow: { end: null, stops: [], stop_after: undefined } });
  assert.doesNotMatch(plain(showDetails(noStop, { at: 5 })), /Will it stop here/);
});

test("Guess growth chart marks the current layer, groups guess runs and notes a fresh run", () => {
  const layers = [
    { ...layerData().flowLooks ? {} : {}, name: "embed", layer: -1, guess: { id: 1, text: " the", p: 0.1 }, top: [], final_p: 0.05, attn_norm: null, mlp_norm: null, attends: [] },
    { name: "L0", layer: 0, guess: { id: 1, text: " the", p: 0.2 }, top: [], final_p: 0.2, attn_norm: null, mlp_norm: null, attends: [] },
    { name: "L1", layer: 1, guess: { id: 1, text: " the", p: 0.25 }, top: [], final_p: 0.3, attn_norm: null, mlp_norm: null, attends: [] },
    { name: "L2", layer: 2, guess: { id: 2, text: " sea", p: 0.5 }, top: [], final_p: 0.7, attn_norm: null, mlp_norm: null, attends: [] },
  ];
  const j = journey(FX.default, {
    nLayers: 3,
    flow: { layers, final: { before: 1, after: 1, winner: { id: 2, text: " sea" } } },
  });
  const layerHtml = showDetails(j, { at: 3 });
  const layerText = plain(layerHtml);
  assert.match(layerText, /Chance of “·sea” if the model had to answer at each point/);
  assert.match(layerText, /Where the best guess changed/);
  assert.match(layerText, /Layers 0 to 1: “·the”/);
  assert.match(layerText, /Layer 2: “·sea”/);
  assert.match(layerText, /Layer 0: 20%/);
  assert.equal((layerHtml.match(/class="gd-growth-bar on"/g) ?? []).length, 1);
  assert.match(layerHtml, /role="slider"[^>]*tabindex="0"/);
  assert.match(layerHtml, /aria-valuenow="1"/);
  assert.equal(layerHtml.match(/gd-growth-plot/g).length, 1);

  const answerHtml = showDetails(j, { at: 6 });
  assert.match(plain(answerHtml), /Layer 2: 70%/);
  assert.match(answerHtml, /aria-valuenow="3"/);

  const fresh = journey(FX.default, {
    nLayers: 3,
    flow: { layers, fresh: { stale: 0, ghost: 0, edited: 0, disabled: 0, evicted: 0, p: 0.2, word: { id: 1, text: " the", p: 0.2 } }, final: { before: 1, after: 1, winner: { id: 2, text: " sea" } } },
  });
  assert.match(plain(showDetails(fresh, { at: 3 })), /layers come from a new run from scratch/);
});

test("Guess growth works for a one-layer model and leaves a missing chance out", () => {
  const layers = [
    { name: "embed", layer: -1, guess: { id: 1, text: " a", p: 0.2 }, top: [], final_p: 0.01, attn_norm: null, mlp_norm: null, attends: [] },
    { name: "L0", layer: 0, guess: { id: 2, text: " b", p: 0.4 }, top: [], final_p: Number.NaN, attn_norm: null, mlp_norm: null, attends: [] },
  ];
  const j = journey(FX.default, {
    nLayers: 1,
    flow: { layers, final: { before: 1, after: 1, winner: { id: 2, text: " b" } } },
  });
  const html = showDetails(j, { at: 4 });
  const text = plain(html);
  assert.match(text, /Chance of “·b” if the model had to answer at each point · Layer 0: –/);
  assert.equal((html.match(/<i class="gd-growth-bar/g) ?? []).length, 2);
  assert.equal((html.match(/<i class="gd-growth-bar on"/g) ?? []).length, 1);
  assert.match(html, /aria-valuenow="1"/);
  for (const bad of ["NaN", "undefined", "null"]) assert.equal(text.includes(bad), false);
});

test("A finished reply says so in the glass and answer panel, without a next-token draw", () => {
  const end = { i: 28, uid: 29, id: 2, text: "<|im_end|>", piece: "<|im_end|>", special: true, hidden: false };
  const tokens = [...FX.default, end];
  const j = journey(tokens, {
    nLayers: 2, written: 3,
    flow: { finished: true, end: { id: 2, text: "<|im_end|>", p: 0.01, logit: 1, rank: 1 }, stops: [{ id: 2, text: "<|im_end|>", p: 0.01, logit: 1, rank: 1 }] },
  });
  assert.deepEqual(factsOf(j, 5).map((x) => x[0]), ["3", "29", "0"]);
  assert.match(factsOf(j, 5)[1][1], /including the end marker/);
  const details = showDetails(j, { at: 5 });
  const panel = plain(details);
  assert.match(panel, /The reply is finished\. The model added <\|im_end\|>, an end marker\./);
  for (const head of ["The likeliest next tokens", "What the settings do", "The draw", "Will it stop here"]) {
    assert.equal(details.includes(`<h3>${head}</h3>`), false, `finished reply leaves out ${head}`);
  }
  assert.match(panel, /How the guess grew/);
  const glass = plain(showGlass(j, { at: 5 }));
  assert.match(glass, /The reply is finished/);
  assert.match(glass, /No next token/);
});

/* ------------------------------------------------------------------ shared states */
test("Words and Numbers panels name the stop, link to their parts, and mark stale details as out of date", () => {
  const j = journey(FX.default, { tokIdx: 20 });
  const w = showDetails(j, { at: 0 });
  const n = showDetails(j, { at: 1 });
  assert.match(w, /<h2[^>]*>Words, in detail<\/h2>/);
  assert.match(n, /<h2[^>]*>Numbers, in detail<\/h2>/);
  const lockedW = showDetails(journey(FX.default, { tokIdx: 20, locked: true }), { at: 0 });
  assert.ok(buttons(lockedW).filter((b) => /, place \d+: /.test(b.label ?? "")).every((b) => b.disabled), "chips cannot be pressed while out of date");
  assert.match(plain(lockedW), /Out of date/);
  const lockedN = showDetails(journey(FX.default, { tokIdx: 20, locked: true }), { at: 1 });
  assert.ok(numberRows(lockedN).every((r) => r.disabled), "rows cannot be pressed while out of date");
});

test("Look closer still lists every step and no longer repeats the facts", () => {
  const j = journey(FX.default, { tokIdx: 20 });
  const one = renderToString(h(JourneyProvider, { value: j }, h(Closer, {
    at: 0, open: {}, setOpen() {}, whole: false, setWhole() {}, render: (id) => h("span", null, id),
    isStale: () => false, onOpenPart() {},
  })));
  assert.equal(one.includes("c-facts"), false);
  const all = renderToString(h(JourneyProvider, { value: j }, h(Closer, {
    at: 0, open: {}, setOpen() {}, whole: true, setWhole() {}, render: (id) => h("span", null, id),
    isStale: () => false, onOpenPart() {},
  })));
  assert.equal(all.includes("c-facts"), false);
  assert.equal((all.match(/data-step-row=/g) ?? []).length, STEPS.length);
  assert.equal(STEPS.length, 29);
});
