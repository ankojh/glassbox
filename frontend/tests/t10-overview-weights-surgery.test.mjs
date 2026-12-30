import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { after, before, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { close, load } from "./load.mjs";

let Overview, Surgery, firstSwitch, changedSwitches, Weights, weightParts, shareText, effectRows, cacheEditsLost, fewModelsNote, useLab, sectionsOf, sectionById, LESSONS, CONCEPTS;
before(async () => {
  ({ Overview } = await load("/src/tabs/Overview.tsx"));
  ({ Surgery, firstSwitch, changedSwitches } = await load("/src/tabs/Surgery.tsx"));
  ({ Weights, weightParts, shareText } = await load("/src/tabs/Weights.tsx"));
  ({ effectRows, cacheEditsLost } = await load("/src/components/BeforeAfter.tsx"));
  ({ fewModelsNote } = await load("/src/compare/CompareWorkbench.tsx"));
  ({ useLab } = await load("/src/store.ts"));
  ({ sectionsOf, sectionById } = await load("/src/shell/sections.ts"));
  ({ LESSONS } = await load("/src/tour/lessons.tsx"));
  ({ CONCEPTS } = await load("/src/concepts.ts"));
});
after(() => close());

const KNOBS = { use_rope: true, rope_theta: 100000, final_norm: true, layer_norms: true, causal: true, attn_scale: 1, layer_order: null, graph: null };
const labState = (over = {}) => ({
  revision: 1,
  tokens: [{ uid: 1, i: 0, id: 100, text: "The", pos: 0 }, { uid: 2, i: 1, id: 200, text: " cat", pos: 1 }],
  text: "The cat",
  cache: { slots: 0, ghost: 0, stale: 0, disabled: 0, edited: 0, bytes: 0, hits: 0, misses: 0, policy: "truncate", window: null, evicted: 0 },
  sampler: { mode: "sample", temperature: 0.7, top_k: 50, top_p: 0.95, min_p: 0 },
  knobs: { ...KNOBS }, default_knobs: { ...KNOBS },
  compose: { mode: "chat", messages: [], raw: "" }, interventions: [], vectors: [], modified_weights: [],
  ...over,
});
const info = {
  model_revision: 1, activations: ["silu", "gelu", "relu"], model: {},
  arch: { d_model: 576, n_layers: 30, n_heads: 9, n_kv_heads: 3, d_head: 64, n_ff: 1536, vocab: 49152, vocab_size: 49152, params: { total: 134515008 }, supports_rope: true, supports_gate: true, tied_embeddings: true },
};
function render(Page, tab, state = labState()) {
  const first = useLab.getInitialState();
  const kept = { state: first.state, info: first.info, tab: first.tab };
  Object.assign(first, { state, info, tab });
  try { return renderToString(h(Page)).replace(/<!--.*?-->/g, "").replaceAll("&#x27;", "'"); } finally { Object.assign(first, kept); }
}

test("each page opens with its sentence and one primary button, and every fold is closed and empty", () => {
  const pages = [
    [Overview, "overview", "This is the whole model on one map, from your text to its next token.", "Open the first part: Tokens"],
    [Surgery, "surgery", "Switch a part off and see what breaks.", "Switch off word order"],
    [Weights, "weights", "Everything the model learned is stored in 134,515,008 numbers, called weights.", "Blur this table"],
  ];
  for (const [Page, tab, sentence, button] of pages) {
    const html = render(Page, tab);
    assert.ok(html.includes(sentence), `${tab}: sentence`);
    assert.ok(html.includes(button), `${tab}: ${button}`);
    assert.equal(html.match(/btn primary/g)?.length, 1, `${tab}: one primary button`);
    for (const s of sectionsOf(tab)) assert.ok(html.includes(`data-section="${s.id}"`), `missing fold ${s.id}`);
    for (const heavy of ["weights-workbench", "surgery-workbench", "compare-workbench", "context-workbench", "model-picker", "three-wrap", "Singular values", "RoPE base"]) {
      assert.ok(!html.includes(heavy), `${tab}: ${heavy} must wait inside its fold`);
    }
  }
});

test("Surgery links to Overview's model chooser and comparison instead of repeating them", () => {
  const html = render(Surgery, "surgery");
  assert.ok(html.includes("Choose another model →") && html.includes("Compare two models →"));
  assert.equal(sectionById("choose-model").tab, "overview");
  assert.equal(sectionById("compare-models").tab, "overview");
});

test("the first switch fits the model, and the same button undoes it", () => {
  const d = { ...KNOBS };
  const rope = firstSwitch({ rope: true, layers: 30 }, d, d);
  assert.deepEqual([rope.off, rope.patch], [false, { use_rope: false }]);
  assert.deepEqual(firstSwitch({ rope: true, layers: 30 }, { ...d, use_rope: false }, d).patch, { use_rope: true });
  const learned = firstSwitch({ rope: false, layers: 4 }, d, d);
  assert.deepEqual(learned.patch, { layer_order: [0, 1, 2] });
  assert.ok(learned.why.includes("3 of its 4 layers"));
  const undo = firstSwitch({ rope: false, layers: 4 }, { ...d, layer_order: [0, 1, 2] }, d);
  assert.deepEqual([undo.off, undo.patch], [true, { layer_order: null }]);
  assert.deepEqual(firstSwitch({ rope: false, layers: 1 }, d, d).patch, { final_norm: false });
});

test("“Put every switch back” names what it undoes, and warns about KV cache edits only when there are some", () => {
  assert.deepEqual(changedSwitches(KNOBS, KNOBS), []);
  assert.deepEqual(changedSwitches({ ...KNOBS, use_rope: false, attn_scale: 2, layer_order: [0] }, KNOBS), ["word order off", "attention score scale changed", "layer order changed"]);
  const html = render(Surgery, "surgery", labState({ knobs: { ...KNOBS, use_rope: false } }));
  assert.ok(html.includes("Switch word order back on") && html.includes("Changed: word order off."));
  const cache = labState().cache;
  assert.equal(cacheEditsLost(labState()), "");
  assert.ok(cacheEditsLost(labState({ cache: { ...cache, edited: 1 } })).includes("erases your edits to the KV cache"));
  assert.equal(cacheEditsLost(labState({ cache: { ...cache, edited: 1, policy: "keep" } })), "");
});

test("the parts on Weights add up to every number in the model", () => {
  const t = (name, group, ...shape) => ({ name, group, shape, numel: shape.reduce((a, b) => a * b, 1) });
  const tensors = [
    t("model.embed_tokens.weight", "embedding", 100, 8), t("model.layers.0.self_attn.q_proj.weight", "layer 0", 8, 8),
    t("model.layers.0.mlp.up_proj.weight", "layer 0", 16, 8), t("model.layers.0.input_layernorm.weight", "layer 0", 8), t("model.norm.weight", "final norm", 8),
  ];
  const all = tensors.reduce((a, x) => a + x.numel, 0);
  const sum = (parts) => parts.reduce((a, p) => a + p.count, 0);
  const parts = weightParts(tensors, { special: false, layers: 1 });
  assert.deepEqual(parts.map((p) => p.key), ["embedding", "attention", "mlp", "norms"]);
  assert.equal(sum(parts), all);
  assert.ok(parts.every((p) => tensors.some((x) => x.name === p.first)), "every part opens one of its own tables");
  const odd = [...tensors, t("model.something_else", "extra", 5)];
  assert.equal(sum(weightParts(odd, { special: false, layers: 1 })), all + 5);
  assert.equal(sum(weightParts(odd, { special: true, layers: 1 })), all + 5, "other kinds of model use their own groups");
  assert.equal(shareText(35136 / 134515008), "under 0.1%");
  assert.equal(shareText(0.21), "21.0%");
});

test("Weights offers undo for the table on screen and says what it erases", () => {
  const quiet = render(Weights, "weights");
  assert.match(quiet, /data-testid="weights-unblur" aria-disabled="true"/);
  assert.ok(!quiet.includes("before-after-weights"), "nothing to compare before a change");
});

test("before and after keep both leading tokens on screen", () => {
  const tokens = [1, 2, 3, 4].map((id) => ({ id, text: `t${id}` }));
  const e = { of: "knobs", changed: true, n_tokens: 2, tokens, before: { top: tokens[0], rows: [0.8, 0.1, 0.05, 0.0001] }, now: { top: tokens[3], rows: [0.01, 0.02, 0.03, 0.04] } };
  const rows = effectRows(e, 3);
  assert.equal(rows.length, 3);
  assert.deepEqual(rows.map((r) => r.id), [1, 2, 4]);
  assert.deepEqual(effectRows({ ...e, now: null }, 2).map((r) => r.now), [null, null], "a broken side has no chances");
});

test("Compare two models says so when there are no models, one model, or only one trained model", () => {
  const a = { id: "a", name: "A" }, b = { id: "b", name: "B" };
  assert.ok(fewModelsNote([]).title.includes("no models"));
  assert.equal(fewModelsNote([a]).title, "Only one model is installed");
  assert.ok(fewModelsNote([a, { ...b, untrained: true }]));
  assert.equal(fewModelsNote([a, b]), null);
});

test("the break-and-teach lesson and the Learn entries open the right folds", () => {
  const lesson = LESSONS.find((l) => l.id === "break-teach");
  assert.equal(lesson.tab, "weights");
  assert.ok(lesson.steps.some((s) => s.section === "weights-edit"));
  const want = { transformer: "overview-map", rmsnorm: "surgery-norms", layers: "surgery-order", quant: "weights-edit", pruning: "weights-edit", lowrank: "weights-svd" };
  for (const [id, section] of Object.entries(want)) {
    const c = CONCEPTS.find((x) => x.id === id);
    assert.equal(c.section, section, id);
    assert.equal(sectionById(section).tab, c.tab, `${id} opens the page its section is on`);
  }
});

test("no page reads the store through a selector that builds a new list or object each time", () => {
  // Such a selector crashes the page (React error 185) whenever its fallback is used, for example before the first state arrives.
  const bad = [];
  const walk = (dir) => {
    for (const f of readdirSync(dir, { withFileTypes: true })) {
      const path = `${dir}/${f.name}`;
      if (f.isDirectory()) walk(path);
      else if (/\.tsx?$/.test(f.name)) {
        readFileSync(path, "utf8").split("\n").forEach((line, i) => {
          if (/use(Lab|Ui)\(\(\w+\) => (\(\{|\[|[^()]*(\?\?|\|\|) *[[{])/.test(line)) bad.push(`${path}:${i + 1}`);
        });
      }
    }
  };
  walk(fileURLToPath(new URL("../src", import.meta.url)));
  assert.deepEqual(bad, []);
});
