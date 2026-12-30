import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { close, load } from "./load.mjs";

let Sampling, chanceRows, Cache, useLab, sectionsOf, sectionById, SECTIONS, LESSONS, CONCEPTS, LEARN_STORIES;
before(async () => {
  ({ Sampling, chanceRows } = await load("/src/tabs/Sampling.tsx"));
  ({ Cache } = await load("/src/tabs/Cache.tsx"));
  ({ useLab } = await load("/src/store.ts"));
  ({ sectionsOf, sectionById, SECTIONS } = await load("/src/shell/sections.ts"));
  ({ LESSONS } = await load("/src/tour/lessons.tsx"));
  ({ CONCEPTS } = await load("/src/concepts.ts"));
  ({ LEARN_STORIES } = await load("/src/learn/stories.tsx"));
});
after(() => close());

const clean = (html) => html.replace(/<!--.*?-->/g, "");
const sampleState = (over = {}) => ({
  revision: 1,
  tokens: [{ uid: 1, i: 0, id: 100, text: "The", pos: 0 }, { uid: 2, i: 1, id: 200, text: " cat", pos: 1 }],
  text: "The cat",
  cache: { slots: 0, ghost: 0, stale: 0, disabled: 0, edited: 0, bytes: 0, hits: 0, misses: 0, policy: "truncate", window: null, evicted: 0 },
  sampler: { mode: "sample", temperature: 0.7, top_k: 50, top_p: 0.95, min_p: 0 },
  knobs: { causal: true },
  compose: { mode: "chat", messages: [], raw: "" },
  interventions: [],
  vectors: [],
  modified_weights: [],
  ...over,
});
const normalInfo = { model_revision: 1, arch: { d_model: 576, n_layers: 30, n_heads: 9, n_kv_heads: 3, d_head: 64, n_ff: 1536, supports_rope: true } };

function withState(patch, fn) {
  const first = useLab.getInitialState();
  const kept = { state: first.state, info: first.info, tab: first.tab };
  Object.assign(first, patch);
  try { return fn(); } finally { Object.assign(first, kept); }
}
function renderSampling(state = sampleState()) {
  return withState({ state, info: normalInfo, tab: "sampling" }, () => clean(renderToString(h(Sampling))));
}
function renderCache(state = sampleState()) {
  return withState({ state, info: normalInfo, tab: "cache" }, () => clean(renderToString(h(Cache))));
}

test("Sampling opens with the live chances picture, one draw action, Preview next and closed lazy folds", () => {
  const html = renderSampling();
  assert.ok(html.includes("The model gives every token a chance. These settings decide how one gets picked."));
  assert.ok(html.includes('class="samp-pic"'), "picture");
  assert.ok(html.includes("Draw a token"), "primary draw action");
  assert.ok(html.includes("Preview next"), "Preview next stays reachable");
  assert.ok(html.includes('aria-label="temperature"'), "temperature slider in the picture");
  assert.ok(!html.includes("Press Step or Generate on the left"), "no empty left-panel message");
  for (const heavy of ["speculate-workbench", "structured-workbench", "search-beam", "many-samplers"]) {
    assert.ok(!html.includes(heavy), `${heavy} must wait inside its fold`);
  }
  for (const s of sectionsOf("sampling")) assert.ok(html.includes(`data-section="${s.id}"`), `missing fold ${s.id}`);
  for (const id of ["sampler", "sampling-stages", "sampling-bias", "futures", "speculative", "constrained", "sampling-history"]) {
    assert.ok(sectionsOf("sampling").some((s) => s.id === id), `missing sampling section ${id}`);
  }
});

test("KV cache opens with tokens marked saved or new, work compared, and closed lazy folds", () => {
  const zero = renderCache(sampleState());
  assert.ok(zero.includes("The model saves its work on earlier tokens so it doesn&#x27;t redo it.") || zero.includes("The model saves its work on earlier tokens so it doesn't redo it."));
  assert.ok(zero.includes('class="cache-pic"'), "picture");
  assert.ok(zero.includes("Generate one token"), "0-slot primary action");
  assert.ok(zero.includes("Nothing is saved yet"));
  assert.ok(!zero.includes("cache-workbench"));
  assert.ok(!zero.includes("viewport-cache"));
  assert.ok(!zero.includes("three-wrap"));
  assert.ok(!zero.includes("Implant as ghost slots"));
  for (const s of sectionsOf("cache")) assert.ok(zero.includes(`data-section="${s.id}"`), `missing fold ${s.id}`);

  const saved = renderCache(sampleState({
    tokens: [
      { uid: 1, i: 0, id: 100, text: "The", pos: 0, cached: true },
      { uid: 2, i: 1, id: 200, text: " cat", pos: 1, cached: true },
      { uid: 3, i: 2, id: 300, text: " sat", pos: 2, cached: false },
    ],
    cache: { slots: 2, ghost: 0, stale: 0, disabled: 0, edited: 0, bytes: 10, hits: 2, misses: 2, policy: "truncate", window: null, evicted: 0 },
  }));
  assert.ok(saved.includes("Generate one more token"), "saved cache offers one more token");
  assert.ok(saved.includes(">saved<") && saved.includes(">new<"), "saved/new written out, not by colour alone");
  assert.ok(saved.includes("With saving") && saved.includes("Without saving"));
});

test("Sampling and cache catalog entries keep existing IDs and add the new folds in page order", () => {
  assert.deepEqual(sectionsOf("sampling").map((s) => s.id), ["sampler", "sampling-stages", "sampling-bias", "futures", "speculative", "constrained", "sampling-history"]);
  assert.deepEqual(sectionsOf("cache").map((s) => s.id), ["cache-inside", "cache-edit", "cache-implant", "cache-sizes", "cache-why"]);
  for (const id of ["sampler", "futures", "constrained", "speculative"]) assert.equal(sectionById(id).tab, "sampling");
  for (const id of ["cache-inside", "cache-edit", "cache-implant", "cache-sizes", "cache-why"]) assert.equal(sectionById(id).tab, "cache");
  assert.equal(new Set(SECTIONS.map((s) => s.id)).size, SECTIONS.length);
});

test("lessons 1, 2, 8, 13 and 15 target valid Sampling and KV cache sections", () => {
  const byId = new Map(LESSONS.map((l) => [l.id, l]));
  assert.equal(byId.get("one-token").tab, "sampling");
  assert.ok(byId.get("one-token").steps.some((s) => s.tab === "sampling" && s.section === "sampling-stages"));
  assert.equal(byId.get("temperature").tab, "sampling");
  assert.ok(byId.get("temperature").steps.some((s) => s.tab === "sampling" && s.section === "futures"));
  const tempSlider = byId.get("temperature").steps.find((s) => s.tab === "sampling" && typeof s.text !== "function" && /temperature.*slider/i.test(renderToString(s.text).replace(/<[^>]+>/g, "")));
  assert.ok(tempSlider, "lesson 2 points at the temperature slider on Sampling");
  assert.equal(byId.get("prompt-next").tab, "sampling");
  assert.equal(byId.get("kv").tab, "cache");
  assert.ok(byId.get("kv").steps.some((s) => s.tab === "cache" && s.section === "cache-edit"));
  assert.ok(byId.get("kv").steps.some((s) => s.tab === "cache" && s.section === "cache-inside"));
  assert.equal(byId.get("cache-error").tab, "cache");
  assert.ok(byId.get("cache-error").steps.some((s) => s.tab === "cache" && s.section === "cache-edit"));
  for (const id of ["one-token", "temperature", "kv", "prompt-next", "cache-error"]) {
    for (const step of byId.get(id).steps) {
      if (step.section) assert.equal(sectionById(step.section).tab, step.tab, `${id}: ${step.section}`);
    }
  }
});

test("Learn try-its and concepts that point at Sampling still resolve to registered folds", () => {
  const targets = new Set();
  for (const c of CONCEPTS) {
    if (c.tab !== "sampling") continue;
    if (c.section) { assert.equal(sectionById(c.section).tab, "sampling", c.id); targets.add(c.section); }
  }
  for (const s of Object.values(LEARN_STORIES)) {
    for (const t of s.tryIts ?? []) {
      const p = t.place;
      if (!p || p.tab !== "sampling") continue;
      if (p.section) { assert.equal(sectionById(p.section).tab, "sampling", s.id); targets.add(p.section); }
    }
  }
  for (const id of ["sampler", "futures", "constrained"]) assert.ok(targets.has(id), `missing Learn target ${id}`);
  assert.ok(targets.has("speculative"));
});

test("the temperature picture shows each token's real share of the whole vocabulary", () => {
  const scores = [5, 4, 3.5, 3, 2.5, ...Array(200).fill(0)], step = 0.05;
  const free = Array.from({ length: 61 }, (_, i) => (i === 0 ? 5 : i * step * Math.log(scores.reduce((a, s) => a + Math.exp(s / (i * step)), 0))));
  const rec = { stages: [{ top: scores.slice(0, 10).map((logit, id) => ({ id, text: `t${id}`, logit, p: 0 })) }], temperature_curve: { step, free } };
  for (const T of [0.3, 0.7, 0.73, 1, 2.98, 3]) {
    const z = scores.reduce((a, s) => a + Math.exp(s / T), 0);
    chanceRows(rec, T).forEach((r, i) => assert.ok(Math.abs(r.p - Math.exp(scores[i] / T) / z) < 1e-3, `T=${T} token ${i}`));
  }
  assert.deepEqual(chanceRows(rec, 0).map((r) => r.p), [1, 0, 0, 0, 0]);
  assert.ok(chanceRows(rec, 3).reduce((a, r) => a + r.p, 0) < 0.2, "the five do not pretend to be everything");
});
