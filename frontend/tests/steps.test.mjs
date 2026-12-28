import test, { after } from "node:test";
import assert from "node:assert/strict";
import { renderToStaticMarkup } from "react-dom/server";
import { load, close } from "./load.mjs";

const S = await load("/src/flow/journey/steps.tsx");
const D = await load("/src/flow/journey/data.ts");
after(close);

const arch = {
  llama: { n_heads: 9, n_kv_heads: 3, supports_gate: true, activation: "silu", supports_rope: true, position_scheme: "rope", norm_kind: "rmsnorm", tied_embeddings: true },
  gpt2: { n_heads: 4, n_kv_heads: 4, supports_gate: false, activation: "gelu_new", supports_rope: false, position_scheme: "learned_absolute_table", norm_kind: "layernorm", tied_embeddings: false },
};
const journey = (a, more = {}) => ({
  model: D.traitsOf(a, null), dim: 8, vocab: 100, nLayers: 2, written: 0, turns: null, cfg: { mode: "sample", temperature: 1, top_k: 0, top_p: 1, min_p: 0 },
  last: { text: " is", id: 5 },
  inside: { layer: 0, head: 0, dims: { heads: a.n_heads, kv_heads: a.n_kv_heads, head_dim: 2 }, rope: { enabled: a.supports_rope, position: 4 }, mask: { causal: true, window: null, hidden: [] }, query: { keys: [] }, heads: [], mlp: { width: 32 } },
  flow: { tokens: [{ text: " is", id: 5 }], pos: 4, fresh: null, end: null }, preview: { stages: [], chosen: null },
  ...more,
});
const text = (id, j) => {
  const s = S.stepFor(id, j), of = (x) => (typeof x === "function" ? x(j) : x);
  return `${s.term} ${renderToStaticMarkup([of(s.plain), of(s.maths)].map((x, i) => (typeof x === "string" ? x : { ...x, key: i })))}`.replace(/<[^>]+>/g, "");
};

test("the steps describe the parts the loaded model has", () => {
  const a = journey(arch.llama), b = journey(arch.gpt2);
  const says = [
    ["norm", /RMSNorm/, /LayerNorm/], ["qkv", /3 heads share a set/, /each head has its own/], ["position", /Rotary/, /Learned positions/],
    ["mlp", /makes the gate/, /One learned table/], ["neurons", /SwiGLU gate/, /GELU curve/], ["match", /same table/, /second table/],
  ];
  for (const [id, llama, gpt] of says) {
    assert.match(text(id, a), llama, id); assert.match(text(id, b), gpt, id);
    assert.doesNotMatch(text(id, a), gpt, id); assert.doesNotMatch(text(id, b), llama, id);
  }
});

test("the memory step does not promise the same result when the kept work is out of date", () => {
  const j = journey(arch.llama);
  assert.match(text("memory", j), /not the result/);
  const old = text("memory", { ...j, flow: { ...j.flow, fresh: { top: [] } } });
  assert.doesNotMatch(old, /not the result/); assert.match(old, /differs/);
});

test("the scores step says so when the rule against looking ahead is off", () => {
  const j = journey(arch.llama);
  assert.match(text("scores", j), /stopped from looking ahead/);
  assert.match(text("scores", { ...j, inside: { ...j.inside, mask: { ...j.inside.mask, causal: false } } }), /switched off in this layer/);
});

test("the cache warning follows the rule and entries even when the answer matches", () => {
  const j = journey(arch.llama);
  for (const cache_warning of ["ahead", "hidden", "evicted", "edited"])
    assert.doesNotMatch(text("memory", { ...j, flow: { ...j.flow, cache_warning } }), /not the result/);
});

test("only the tables with a learned shift add one", () => {
  const j = journey(arch.gpt2);
  j.inside.biases = ["q", "k", "v", "up", "down"];
  assert.match(text("qkv", j), /bq.*bk.*bv/);
  assert.match(text("neurons", j), /bup/);
  assert.match(text("mlp", j), /bdown/);
  assert.doesNotMatch(text("qkv", journey(arch.llama)), /bq/);
  assert.match(text("neurons", journey({ ...arch.llama, activation: "gelu" })), /GEGLU/);
});
