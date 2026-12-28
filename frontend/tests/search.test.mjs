import test, { after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { load, close } from "./load.mjs";

const S = await load("/src/flow/glass/search.ts");
const P = await load("/src/flow/glass/parts.ts");
const SP = await load("/src/flow/samplerPreview.ts");
after(close);

const top = (q, n = 5) => S.searchParts(q, n).map((m) => `${m.title}@${m.part.id}`);
const has = (q, re, n = 5) => assert.ok(top(q, n).some((s) => re.test(s)), `${q} -> ${top(q, n).join(" | ")}`);

test("real names find their part first", () => {
  assert.match(top("softmax")[0], /^Softmax@/);
  assert.match(top("unembedding")[0], /^Unembedding@unembedding/);
});

test("synonyms and everyday words find the right page", () => {
  has("FFN", /@mlp/);
  has("weights", /@model/);
  has("logit lens", /^Logit lens@layers/);
  has("weight tying", /^Weight tying.*@unembedding/);
  has("grouped-query", /^Grouped-query attention.*@qkv/);
  has("dice", /@draw/);
});

test("plain questions land on the page that answers them", () => {
  has("why does it stop", /@stopping/);
  has("how does it remember", /@cache/);
  has("where are the facts", /@(mlp|neurons)/);
});

test("an unknown query matches nothing, and an empty one too", () => {
  assert.deepEqual(S.searchParts("qzxqzx"), []);
  assert.deepEqual(S.searchParts("   "), []);
});

test("every term and glossary entry points at a real part", () => {
  for (const t of P.TERMS) assert.ok(P.partById[t.partId], `${t.id} -> ${t.partId}`);
  for (const e of S.GLOSSARY_ENTRIES) assert.ok(P.partById[e.partId], `${e.id} -> ${e.partId}`);
});

test("A to Z is sorted and covers all parts and terms", () => {
  const entries = S.GLOSSARY_ENTRIES;
  assert.equal(entries.length, P.PARTS_TREE.length + P.TERMS.length);
  for (const p of P.PARTS_TREE) assert.ok(entries.some((e) => e.id === p.id), p.id);
  for (const t of P.TERMS) assert.ok(entries.some((e) => e.id === t.id), t.id);
  const letters = S.GLOSSARY_GROUPS.map((g) => g.letter);
  assert.deepEqual(letters, [...letters].sort());
  for (const g of S.GLOSSARY_GROUPS) {
    const names = g.entries.map((e) => e.name);
    assert.deepEqual(names, [...names].sort((a, b) => a.localeCompare(b, "en", { sensitivity: "base" })));
    for (const e of g.entries) assert.equal(e.name.charAt(0).toUpperCase(), g.letter);
  }
  const names = entries.map((e) => e.name.toLowerCase());
  for (const want of ["logits", "dot product", "rope", "residual connection", "hidden state", "parameters", "temperature",
    "top-k", "top-p", "min-p", "seed", "greedy", "logit lens", "weight tying", "grouped-query attention", "context window",
    "vocabulary", "bpe", "special token", "autoregression", "silu", "swiglu", "rmsnorm", "layernorm", "cosine similarity"]) {
    assert.ok(names.some((n) => n.includes(want)), `missing glossary entry: ${want}`);
  }
});

test("model flags mark terms the loaded model does not use", () => {
  const used = (feature, arch) => P.isFeatureUsed(feature, arch);
  assert.equal(used("rope", { supports_rope: false }), false);
  assert.equal(used("rope", { supports_rope: true }), true);
  assert.equal(used("gated_mlp", { supports_gate: false }), false);
  assert.equal(used("swiglu", { supports_gate: false }), false);
  assert.equal(used("tied_embeddings", { tied_embeddings: false }), false);
  assert.equal(used("untied_head", { tied_embeddings: false }), true);
  assert.equal(used("gqa", { n_heads: 8, n_kv_heads: 8 }), false);
  assert.equal(used("gqa", { n_heads: 8, n_kv_heads: 2 }), true);
  assert.equal(used("rmsnorm", { norm_kind: "layernorm" }), false);
  assert.equal(used("layernorm", { norm_kind: "layernorm" }), true);
  assert.equal(used("rope", null), true); // not loaded yet: nothing is greyed out
  const gpt2 = { supports_rope: false, supports_gate: false, tied_embeddings: false, n_heads: 4, n_kv_heads: 4, norm_kind: "layernorm" };
  const notUsed = (q) => S.searchParts(q, 8, gpt2).filter((m) => m.notUsed).map((m) => m.title);
  assert.ok(notUsed("rope").some((t) => /RoPE/.test(t)));
  assert.ok(notUsed("grouped-query").some((t) => /Grouped-query/.test(t)));
  assert.ok(notUsed("weight tying").some((t) => /Weight tying/.test(t)));
  assert.ok(!S.searchParts("grouped-query", 8, null).some((m) => m.notUsed));
});

// ---- sampler preview ----
const VOCAB = 10;
const values = [5, 4, 3, 2];
const BINS = [[0, 4], [-1, 2]]; // six tail tokens, highest first
const flow = (bins) => {
  const z = values.reduce((a, v) => a + Math.exp(v), 0) + BINS.reduce((a, [m, c]) => a + c * Math.exp(m), 0);
  const tailMass = BINS.reduce((a, [m, c]) => a + c * Math.exp(m), 0) / z;
  return {
    pos: 3, tokens: [], layers: [], top: [], sampler: null,
    logits: { ids: [0, 1, 2, 3], values, texts: ["a", "b", "c", "d"], tail_mass: tailMass, tail_count: 6, ...(bins ? { tail_bins: bins } : {}) },
  };
};
const cfg = (o = {}) => ({ mode: "sample", temperature: 1, top_k: 0, top_p: 1, min_p: 0, ...o });
const run = (f, c, iv = []) => SP.computeSamplerPreview(f, c, iv, undefined, VOCAB);
const stage = (pv, name) => pv.stages.find((s) => s.stage === name);
const prob = (st, id) => st.top.find((t) => t.id === id)?.p;

test("temperature uses the scaled tail when tail_bins are present", () => {
  const T = 1.6;
  const pv = run(flow(BINS), cfg({ temperature: T }));
  const z = values.reduce((a, v) => a + Math.exp(v / T), 0) + BINS.reduce((a, [m, c]) => a + c * Math.exp(m / T), 0);
  const st = stage(pv, "temperature");
  assert.ok(!st.uncertain);
  assert.ok(Math.abs(prob(st, 0) - Math.exp(5 / T) / z) < 1e-9);
  // Ignoring the tail's own scaling would give a visibly larger number.
  const zUnscaledTail = values.reduce((a, v) => a + Math.exp(v / T), 0) + BINS.reduce((a, [m, c]) => a + c * Math.exp(m), 0);
  assert.ok(Math.abs(prob(st, 0) - Math.exp(5 / T) / zUnscaledTail) > 1e-3);
});

test("without tail_bins a hotter temperature is flagged as uncertain and approximate", () => {
  const pv = run(flow(null), cfg({ temperature: 1.6 }));
  assert.equal(stage(pv, "temperature").uncertain, true);
  assert.equal(pv.approximate, true);
});

test("greedy picks the single best token", () => {
  for (const c of [cfg({ mode: "greedy" }), cfg({ temperature: 0 })]) {
    const pv = run(flow(BINS), c);
    assert.equal(pv.greedy, true);
    assert.equal(pv.chosen.id, 0);
    assert.equal(pv.u, null);
  }
});

test("top-k, top-p and min-p cut the list", () => {
  const f = flow(BINS);
  const k = run(f, cfg({ top_k: 2 }));
  assert.deepEqual(k.rows.map((r) => r.id), [0, 1]);
  assert.ok(Math.abs(k.rows.reduce((a, r) => a + r.p, 0) - 1) < 1e-9);
  const p = run(f, cfg({ top_p: 0.5 }));
  assert.deepEqual(p.rows.map((r) => r.id), [0]);
  const m = run(f, cfg({ min_p: 0.3 }));
  assert.deepEqual(m.rows.map((r) => r.id).slice(0, 2), [0, 1]);
  assert.ok(!m.rows.some((r) => r.id === 2));
});

test("bans remove a token and boosts move it up", () => {
  const f = flow(BINS);
  const ban = run(f, cfg({ top_k: 3 }), [{ id: 1, type: "logit_bias", enabled: true, token: 0, ban: true }]);
  assert.ok(!ban.rows.some((r) => r.id === 0));
  assert.equal(ban.rows[0].id, 1);
  const boost = run(f, cfg({ top_k: 3 }), [{ id: 2, type: "logit_bias", enabled: true, token: 3, bias: 4 }]);
  assert.equal(boost.rows[0].id, 3);
  const off = run(f, cfg({ top_k: 3 }), [{ id: 3, type: "logit_bias", enabled: false, token: 3, bias: 4 }]);
  assert.equal(off.rows[0].id, 0);
});

// ---- one voice ----
const FLOW_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../src/flow");
const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]));

test("one voice: the phrase for what we are not is never used, and 'dice' is not reader-facing", () => {
  const files = walk(FLOW_DIR).filter((f) => /\.(tsx?|css)$/.test(f));
  assert.ok(files.length > 20);
  for (const f of files) assert.ok(!/black box/i.test(fs.readFileSync(f, "utf8")), f);
  for (const name of ["Glass.tsx", "StationSampler.tsx", "Closer.tsx", "steps.tsx", "DrawPage.tsx", "SamplingPage.tsx"]) {
    const f = files.find((x) => x.endsWith(path.sep + name));
    assert.ok(f, name);
    // Identifiers and ids such as stepById.dice or "flow-step-dice" are fine; words a reader sees are not.
    const src = fs.readFileSync(f, "utf8");
    const shown = src.match(/(?<![\w.\-"'])dice(?![\w\-"':?(])/gi);
    assert.equal(shown, null, `${name} shows the word dice`);
  }
});

test("a bare \"stop\" leads to the page about stopping, not to one of its terms", () => {
  assert.equal(top("stop")[0], "Stopping@stopping");
});

test("the strength of a list can be looked up", () => {
  for (const word of ["strength", "magnitude"]) {
    assert.ok(P.TERMS.some((t) => t.id === "term:strength" && [t.name, ...t.aliases].some((x) => x.toLowerCase().includes(word))), word);
  }
});
