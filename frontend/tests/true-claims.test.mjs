// The page must say what is true for the run on it: what ended it, where chance comes in, and what is left to work out.
import test, { after } from "node:test";
import assert from "node:assert/strict";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { load, close } from "./load.mjs";

const { resolveStopReason, views } = await load("/src/flow/walk/choose.tsx");
const { JourneyProvider, traitsOf } = await load("/src/flow/journey/data.ts");
const { ScoresVisual, MemoryVisual } = await load("/src/flow/journey/visuals.tsx");
const { stepFor } = await load("/src/flow/journey/steps.tsx");
const R = await load("/src/flow/glass/scoreRows.tsx");
const { ScoresPage, moreLabel } = await load("/src/flow/glass/ScoresPage.tsx");
const { DrawPage } = await load("/src/flow/glass/DrawPage.tsx");
const { StoppingPage } = await load("/src/flow/glass/StoppingPage.tsx");
const { CachePage } = await load("/src/flow/glass/CachePage.tsx");
const { ModelFacts, LayerCounts } = await load("/src/flow/glass/ModelFacts.tsx");
const { shapesForPart } = await load("/src/flow/glass/partShared.tsx");
const W = await load("/src/flow/glass/weights.ts");
after(close);

const plain = (html) => html.replace(/<!--.*?-->/g, "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").replace(/ ([.,:)])/g, "$1").trim();

function run({ text = ["The", " capital", " of", " France", " is"], flow = {}, preview = {}, keys, ...rest } = {}) {
  const tokens = text.map((t, i) => ({ i, uid: i + 1, id: 100 + i, text: t, piece: t, special: false, hidden: false }));
  const pos = tokens.length - 1;
  keys ??= tokens.map((t) => ({ i: t.i, text: t.text, w: t.i === 1 ? 0.6 : 0.1, score: t.i === 1 ? 3 : -t.i, dot: t.i === 1 ? 12 : -4 * t.i, allowed: true, gives: 0.1, v_norm: 1 }));
  const inside = {
    slot: 0, layer: 0, pos, head: 0, dims: { heads: 1, kv_heads: 1, head_dim: 16 }, checks: { attention: true }, edits: [],
    heads: [{ head: 0, top: { i: 1, w: 0.6, text: " capital" }, out_norm: 1 }], heads_rows: null,
    mask: { causal: true }, stream: Object.fromEntries(["pre", "attn", "mid", "mlp", "post"].map((k) => [k, { norm: 1, strip: [1], sample: [] }])), query: { keys, scale: 0.25, edits: [], edited: false }, mlp: { kind: "gated", activation: "silu", bars: [] }, norm1: { kind: "rmsnorm" },
  };
  const top = [{ id: 7, text: " Paris", p: 0.7, logit: 9 }, { id: 8, text: " a", p: 0.3, logit: 8 }];
  return {
    flow: {
      version: {}, pos, tokens, top, stops: [], stop_after: 0, finished: false, end: null, run_end: null, cache_warning: null, fresh: null,
      layers: [{ layer: -1 }, { layer: 0, guess: { text: " Paris", p: 0.5 } }], final: { before: 1, after: 1, winner: { id: 7, text: " Paris" } },
      logits: { ids: [7, 8], values: [9, 8] }, sampler: { uniform_draws: [{ kind: "final", u: 0.4 }], stages: [] }, ...flow,
    },
    preview: { stages: [], rows: top, alive: 2, chosen: { id: 7, text: " Paris", p: 0.7, rank: 1 }, u: 0.4, greedy: false, usingServer: true, serverWarning: null, approximate: false, ...preview },
    cfg: { mode: "sample", temperature: 1, top_k: 0, top_p: 1, min_p: 0 },
    inside, waiting: false, late: null, token: null, detailError: null, slot: 0, setSlot() {}, head: null, setHead() {}, neuron: null, setNeuron() {},
    word: null, setWord() {}, tokIdx: 1, setTokIdx() {}, locked: false, dim: 16, vocab: 1000, nLayers: 1, last: tokens[pos], turns: null, written: 0,
    model: traitsOf({ n_heads: 1, n_kv_heads: 1 }, null), full: null, ignoreEnd: false, ...rest,
  };
}
const show = (j, page, props = {}) => renderToString(h(JourneyProvider, { value: j }, h(page, { onOpen() {}, weights: null, stations: {}, acts: { busy: false }, ...props })));

/* ------------------------------------------------------------------ 1: what ended the run */
test("a stop phrase in the reader's own text ends nothing", () => {
  assert.equal(resolveStopReason(run(), 0, 5).kind, "continue");
  assert.equal(resolveStopReason(run({ flow: { run_end: { reason: "length", phrase: null } } }), 0, 5).kind, "continue");
});
test("Stop names what really ended the run", () => {
  const ended = (reason, phrase = null, more = {}) => resolveStopReason(run({ flow: { run_end: { reason, phrase } }, ...more }), 0, 5);
  const hit = ended("stop string", " capital");
  assert.equal(hit.kind, "stop_phrase"); assert.ok(hit.halted); assert.match(hit.label, /capital/);
  assert.equal(ended("stopped").kind, "you");
  assert.equal(ended("stopped", null, { ignoreEnd: true }).kind, "you");
  assert.match(ended("length").detail, /as many tokens as it was asked for/);
  assert.equal(ended("length", null, { full: 5 }).kind, "context_limit");
  const said = (run_end) => plain(renderToString(views.stop.what({ j: run({ flow: { run_end } }), T: 5, contextLimit: 0 })));
  assert.match(said({ reason: "stop string", phrase: "now" }), /wrote your stop phrase “now”/);
  assert.match(said({ reason: "stopped", phrase: null }), /You pressed Stop/);
  assert.doesNotMatch(said(null), /stop phrase/);
});

test("the full Stopping page says the same", () => {
  const you = (run_end) => { const s = plain(show(run({ flow: { run_end } }), StoppingPage)); return s.slice(s.indexOf("You or the app stop it")).slice(0, 160); };
  assert.match(you({ reason: "stop string", phrase: "now" }), /“now” is your stop phrase\. The model wrote it, so the last run ended/);
  assert.match(you({ reason: "stopped", phrase: null }), /Stopped by you/);
  assert.match(you(null), /Not set/);
});

/* ------------------------------------------------------------------ 2 and 3: every token counts */
const many = (n, strong) => Array.from({ length: n }, (_, i) => ({ i, text: ` w${i}`, w: i === strong ? 0.5 : 0.5 / (n - 1) + i * 1e-9, score: i === strong ? 4 : -i / n, dot: 0, allowed: true, gives: 0, v_norm: 1 }));
test("the layer tile finds the strongest match anywhere in the text", () => {
  const far = R.tileLooks(many(254, 3), 28);
  assert.equal(far.best.i, 3); assert.equal(far.vals.length, 28); assert.equal(far.hot, 0); assert.equal(far.vals[far.hot], 0.5);
  const near = R.tileLooks(many(254, 250), 28);
  assert.equal(near.best.i, 250); assert.equal(near.hot, 24);
  assert.equal(R.tileLooks(many(5, 2), 28).hot, 2);
  assert.deepEqual(R.tileLooks([], 28), { vals: [], hot: -1, best: undefined });
});
test("every one of 254 tokens can be reached in the score list", () => {
  const keys = many(254, 3), j = run({ text: keys.map((k) => k.text), keys }), d = j.inside;
  const first = R.scoreRows(j, d, R.MORE_ROWS), all = R.scoreRows(j, d, 2 * R.MORE_ROWS);
  assert.ok(first.rest >= 53 && first.rest <= 54, String(first.rest));
  assert.equal(moreLabel(254, first.rest, R.MORE_ROWS), `Show the next ${first.rest} of 254 tokens`);
  assert.equal(moreLabel(254, 244, 0), "Show the strongest 200 of 254 tokens"); assert.equal(moreLabel(29, 19, 0), "Show all 29 tokens");
  assert.equal(all.rest, 0); assert.deepEqual(all.rows.map((k) => k.i), keys.map((k) => k.i));
});

/* ------------------------------------------------------------------ 4: where chance decides */
const xtc = { sampler: { stages: [], uniform_draws: [{ kind: "xtc", u: 0.2, triggered: true }, { kind: "final", u: 0.4 }] } };
test("with XTC on, no page calls the draw the only random step", () => {
  const only = /only (step|place) (where|that)|only the draw|from this one step|nowhere else/i;
  const said = (j) => [
    plain(show(j, DrawPage)), plain(show(j, ModelFacts, { loading: false })), plain(renderToString(views.draw.exact({ j, T: 5, me: "is" }))),
    plain(renderToString(stepFor("dice", j).maths(j))), String(shapesForPart("draw", j, {}, null).learned),
  ];
  for (const s of said(run())) assert.match(s, only);
  for (const s of said(run({ flow: xtc }))) { assert.doesNotMatch(s, only); assert.match(s, /XTC/); }
  assert.match(said(run({ flow: xtc }))[0], /chance decides twice.*this time it said yes/);
  // greedy mode makes no random choice at all, whatever the settings for the others say
  for (const s of said(run({ flow: xtc, preview: { greedy: true, u: null } }))) assert.doesNotMatch(s, only);
});

/* ------------------------------------------------------------------ 5: what the saved work is good for */
test("with looks ahead allowed, the cache picture never says one token is enough", () => {
  const one = /only .{0,30}has to be worked out|1 token to work out|only the new token|1 new token/i;
  const fine = show(run(), CachePage), ahead = show(run({ flow: { cache_warning: "ahead" } }), CachePage);
  assert.match(fine, one); assert.match(fine, /aria-label="1 token to work out next instead of 6"/);
  assert.doesNotMatch(ahead, one); assert.match(ahead, /aria-label="6 tokens to work out for an exact answer"/);
  assert.match(ahead, /aria-label="0 sets of keys and values are kept\. Tokens can look ahead/); assert.match(plain(ahead), /K\s?\?/);
  assert.match(plain(show(run(), MemoryVisual)), one);
  assert.doesNotMatch(plain(show(run({ flow: { cache_warning: "ahead" } }), MemoryVisual)), /\b1 new token/);
});

/* ------------------------------------------------------------------ 6: layers that differ */
test("Model facts counts each kind of layer and names the experts", () => {
  const t = (name, layer, numel) => ({ name: `model.layers.${layer}.${name}`, group: `Layer ${layer}`, shape: [numel], numel });
  const dense = (l) => [t("self_attn.q_proj.weight", l, 100), t("mlp.up_proj.weight", l, 400)];
  const moe = (l) => [t("self_attn.q_proj.weight", l, 100), t("moe.router.weight", l, 30), t("moe.experts.0.up_proj.weight", l, 70), t("moe.experts.1.up_proj.weight", l, 70)];
  const said = (ts) => plain(renderToString(h(LayerCounts, { weights: W.summarizeWeights(ts), gated: true, normKind: "RMSNorm" })));
  const mixed = [...dense(0), ...moe(1), ...dense(2)];
  assert.match(said(mixed), /Layers 0 and 2: 500 learned numbers each/);
  assert.match(said(mixed), /Layer 1: 270 learned numbers\..*140 in 2 smaller MLPs, the experts, and 30 in the router/);
  assert.match(said([...dense(0), ...dense(1)]), /^Each of the 2 layers holds 500 learned numbers/);
  const facts = plain(show(run(), ModelFacts, { weights: W.summarizeWeights(mixed), loading: false }));
  assert.match(facts, /not all built the same way/); assert.doesNotMatch(facts, /Other ·/); assert.match(facts, /MLP, with its experts · 970/);
});

/* ------------------------------------------------------------------ 7: one sum, one picture */
test("the small and the full Scores page draw the same bars in the same order", () => {
  const bars = (html) => html.slice(html.indexOf('class="fa-rows"')).match(/<i style="[^"]*"/g);
  const j = run(), small = bars(show(j, ScoresVisual)), full = bars(show(j, ScoresPage)).slice(0, small.length);
  assert.equal(small.length, 5); assert.deepEqual(small, full);
  assert.ok(small.some((s) => /left:0%/.test(s)) && small.some((s) => !/left:0%/.test(s)), "bars go both ways from zero");
});
