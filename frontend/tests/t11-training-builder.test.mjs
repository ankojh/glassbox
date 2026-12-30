import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { close, load } from "./load.mjs";

let Training, Builder, TeachPicture, lossText, teach, build, BuildPicture, EvalNeeds, useLab, splitTrouble, sectionsOf, LESSONS, CONCEPTS, api, firstTeach, firstBuild;
before(async () => {
  ({ Training } = await load("/src/tabs/Training.tsx"));
  ({ Builder } = await load("/src/tabs/Builder.tsx"));
  ({ TeachPicture, lossText } = await load("/src/training/TeachPicture.tsx"));
  teach = await load("/src/training/teach.ts");
  build = await load("/src/builder/build.ts");
  ({ BuildPicture } = await load("/src/builder/BuildPicture.tsx"));
  ({ EvalNeeds } = await load("/src/eval/EvaluationWorkbench.tsx"));
  ({ useLab } = await load("/src/store.ts"));
  ({ splitTrouble } = await load("/src/data/changed.ts"));
  ({ sectionsOf } = await load("/src/shell/sections.ts"));
  ({ LESSONS } = await load("/src/tour/lessons.tsx"));
  ({ CONCEPTS } = await load("/src/concepts.ts"));
  ({ api } = await load("/src/api.ts"));
  firstTeach = teach.useTeach.getState();
  firstBuild = build.useBuild.getState();
});
beforeEach(() => { teach.useTeach.setState(firstTeach, true); build.useBuild.setState(firstBuild, true); });
after(() => close());

const labState = (over = {}) => ({
  revision: 1, model_revision: 1, weights_version: 5, tokens: [], text: "", cache: { slots: 0 }, sampler: {}, interventions: [], vectors: [], modified_weights: [],
  knobs: { layer_order: null }, default_knobs: { layer_order: null }, compose: { mode: "chat", messages: [], raw: "" }, ...over,
});
const info = { model_revision: 1, model: { model_id: "m", name: "SmolLM2-135M-Instruct" }, arch: { name: "SmolLM2-135M-Instruct", d_model: 576, n_layers: 30, n_heads: 9, vocab: 49152 } };
const clean = (html) => html.replace(/<!--.*?-->/g, "").replaceAll("&#x27;", "'").replaceAll("&quot;", '"').replaceAll("&amp;", "&");
/** Renders with these stores: on the server Zustand reads the state each store started with. */
function render(node, { state = labState(), tab = "training", teachState, buildState } = {}) {
  const parts = [[useLab.getInitialState(), { state, info, tab }], [teach.useTeach.getInitialState(), teachState ?? {}], [build.useBuild.getInitialState(), buildState ?? {}]];
  const kept = parts.map(([first, patch]) => Object.fromEntries(Object.keys(patch).map((k) => [k, first[k]])));
  parts.forEach(([first, patch]) => Object.assign(first, patch));
  try { return clean(renderToString(node)); } finally { parts.forEach(([first], i) => Object.assign(first, kept[i])); }
}
const result = (over = {}) => ({
  losses: [2, 1, 0.5], loss_after: 0.25, grad_norms: [3, 2, 1], before: [1, 2], after: [0.1, 0.2], tokens: ["a", "b", "c"], params: 1234, seconds: 2,
  guess: { before: { text: " no idea", ended: false }, after: { text: " yes", ended: false } }, ...over,
});
const run = (over = {}) => ({ request: { text: "Q: yes?\nA: yes", prompt: "Q: yes?\nA:", steps: 3, lr: 3e-4, scope: "mlp", optimizer: "adam" }, result: result(), model: 1, version: 5, runs: 1, undone: false, ...over });

test("both pages open with one sentence and one primary button, and every fold is closed and empty", () => {
  for (const [Page, tab, sentence, button] of [
    [Training, "training", "Show the model a sentence and nudge its numbers until it expects that sentence.", "Teach it this sentence"],
    [Builder, "builder", "Choose a size and build a tiny model from scratch.", "Create this model"],
  ]) {
    const html = render(h(Page), { tab });
    assert.ok(html.includes(sentence) && html.includes(button), tab);
    assert.equal(html.match(/btn primary/g)?.length, 1, `${tab}: one primary button`);
    for (const s of sectionsOf(tab)) assert.ok(html.includes(`data-section="${s.id}"`), `missing fold ${s.id}`);
    for (const heavy of ["fit-workbench", "eval-workbench", "pref-status", "training text", "builder-preview", "builder-field-", "builder-saved-table"]) assert.ok(!html.includes(heavy), `${tab}: ${heavy} waits inside its fold`);
  }
});

test("the grey button on Training says why", () => {
  const html = render(h(Training));
  assert.match(html, /aria-disabled="true"[^>]*>Teach it this sentence/);
  assert.match(html, /data-testid="train-blocked".*The button is grey until this model’s list of weights has arrived/);
});

test("nothing can be taught before the session is known, because undo could not be exact", () => {
  assert.equal(teach.runsAfter(null, null), null);
  assert.match(render(h(Training), { state: null }), /aria-disabled="true"[^>]*>Teach it this sentence/);
});

test("before a run the picture is a labelled example; after it, the reader's own numbers", () => {
  const example = render(h(TeachPicture, { run: null }));
  assert.ok(example.includes(">Example<") && example.includes("Recorded earlier on SmolLM2-135M"));
  const own = render(h(TeachPicture, { run: run() }));
  assert.ok(!own.includes(">Example<") && own.includes("This is your run: 1,234 of the model's numbers were nudged 3 times"));
  assert.ok(own.includes("no idea…") && own.includes(">yes<"), "a cut-off answer is marked, a finished one is not");
  const far = render(h(TeachPicture, { run: run({ result: result({ loss_after: 1.5, seconds: 0.4, guess: { before: { text: "::", ended: false }, after: { text: "::", ended: false } } }) }) }));
  assert.ok(far.includes("in under a second. It does not expect the sentence yet.") && !own.includes("does not expect"));
  assert.equal(own.match(/style="height:/g).length, 4, "one bar before the first step and one after each");
});

test("a run that broke the model or made things worse says so", () => {
  const broke = render(h(TeachPicture, { run: run({ result: result({ losses: [2, null, null], loss_after: null, guess: { before: { text: "a", ended: true }, after: null } }) }) }));
  assert.ok(broke.includes("broke the model") && broke.includes("not a number") && broke.includes("smaller learning rate"));
  assert.ok(render(h(TeachPicture, { run: run({ result: result({ loss_after: 9 }) }) })).includes("The loss went up"));
  assert.ok(render(h(TeachPicture, { run: run({ undone: true }) })).includes("Undone. Every learned number is back"));
  assert.ok(render(h(TeachPicture, { run: run() }), { state: labState({ weights_version: 6 }) }).includes("changed in other ways since"));
  assert.deepEqual([lossText(2.0828), lossText(0.0021), lossText(0.0003), lossText(0.00002), lossText(0), lossText(null)], ["2.083", "0.0021", "0.0003", "under 0.0001", "0.0000", "not a number"]);
});

test("one-click undo is offered only when training is the only change", () => {
  const { runsAfter, stillHolds } = teach;
  const dirty = labState({ modified_weights: ["w"] });
  assert.equal(runsAfter(null, labState()), 1);
  assert.equal(runsAfter(null, dirty), null, "somebody edited the weights by hand first");
  assert.equal(runsAfter(run(), dirty), 2);
  assert.equal(runsAfter(run({ runs: null }), dirty), null);
  assert.equal(runsAfter(run(), { ...dirty, weights_version: 6 }), null, "edited between two runs");
  assert.equal(stillHolds(run({ version: undefined }), labState({ weights_version: undefined })), false, "an old server says nothing about it");
  const page = (r, state) => render(h(Training), { state, teachState: { run: r } });
  assert.match(page(run(), dirty), /data-testid="teach-undo"[^>]*>Undo</);
  assert.match(page(run({ runs: 3 }), dirty), /data-testid="teach-undo"[^>]*>Undo all 3 runs</);
  const mixed = page(run({ runs: null }), dirty);
  assert.ok(!mixed.includes("teach-undo") && mixed.includes("Reset all weight changes…") && mixed.includes("can’t be undone alone"));
  assert.ok(!page(run({ model: 2 }), labState()).includes("This is your run"), "a result of another model is not shown");
});

test("a run is kept outside the page, and a refused one trains nothing and says why", async () => {
  const post = api.post, bodies = [];
  const { teach: go, useTeach, FIRST_LESSON } = teach;
  useLab.setState({ state: labState() });
  try {
    api.post = async (path, body) => { bodies.push([path, body]); assert.equal(useTeach.getState().running, true); return { ...result(), state: labState({ modified_weights: ["w"], weights_version: 7 }) }; };
    await go(FIRST_LESSON);
    assert.equal(bodies[0][0], "/train");
    assert.equal(bodies[0][1].guess, true);
    assert.deepEqual([useTeach.getState().run.version, useTeach.getState().run.runs, useTeach.getState().running], [7, 1, false]);
    useLab.setState({ state: labState({ weights_version: 8 }) });
    assert.equal(useTeach.getState().run.undone, true, "the last weight change went away");
    api.post = async () => ({ error: "Text too short" });
    await assert.rejects(go(FIRST_LESSON), /Text too short/);
    assert.deepEqual([useTeach.getState().error, useTeach.getState().running, useTeach.getState().run.undone], ["Text too short", false, true]);
  } finally { api.post = post; useLab.setState({ state: null }); }
});

test("evaluation lists what is missing, ticks off what is there, and leads to it", () => {
  const html = (env, error = null) => render(h(EvalNeeds, { env, error, onRetry() {} }));
  const none = html({ datasets: [] });
  assert.ok(none.includes("There is nothing to evaluate yet.") && none.includes("Prepare your own text →") && none.includes("Train a tiny model for longer →") && !none.includes("Done ✓"));
  assert.equal(html({ datasets: [{ split_ready: true, split_stale: false }] }).match(/Done ✓/g).length, 1);
  assert.ok(html(null, "offline").includes("Try again"));
  assert.ok(html({ datasets: [{ name: "docs", split_ready: false, split_counts: { train: 7 } }] }).includes("nearly the same rows ended up on both sides"));
  assert.equal(splitTrouble([{ name: "a", split_ready: false, split_counts: { train: 1 } }, { name: "b", split_ready: true }]), null);
  assert.equal(splitTrouble([{ name: "a", split_ready: false, split_counts: null }]), null, "not split yet is a different thing");
});

const SPEC = { name: "tiny-llama-2l", family: "llama", arch_mode: "decoder", num_hidden_layers: 2, hidden_size: 32, num_attention_heads: 4, num_key_value_heads: 2, head_dim: 8, decoder_layers: 2, seed: 42 };
test("the three sizes change only the sizes, and are recognised again", () => {
  const { withSize, sizeOf } = build;
  assert.equal(sizeOf(SPEC), "small");
  const large = withSize(SPEC, "large");
  assert.deepEqual([large.name, large.num_hidden_layers, large.hidden_size, large.head_dim, large.seed, sizeOf(large)], ["tiny-llama-6l", 6, 128, 16, 42, "large"]);
  assert.equal(withSize({ ...SPEC, name: "my model" }, "medium").name, "my model");
  const gpt2 = withSize({ ...SPEC, family: "gpt2", num_key_value_heads: 4 }, "large");
  assert.deepEqual([gpt2.num_key_value_heads, sizeOf(gpt2)], [8, "large"]);
  assert.equal(withSize({ ...SPEC, arch_mode: "encoder_decoder" }, "medium").decoder_layers, 4);
  assert.equal(sizeOf({ ...SPEC, num_hidden_layers: 3 }), null);
});

test("the drawn parts and the rest add up to the server's total", () => {
  const params = { total: 26816, components: [{ block: "token_embeddings", name: "", params: 8224 }, { block: "unembedding", name: "", params: 0 }, { block: "layer_0", name: "", params: 9280 }, { block: "layer_1", name: "", params: 9280 }, { block: "final_norm", name: "", params: 32 }] };
  const { blocks, rest } = build.buildBlocks(params);
  assert.deepEqual(blocks.map((b) => b.label), ["Token table", "Layer 0", "Layer 1", "Next-token scores"]);
  assert.equal(rest, 32);
  const data = { valid: true, preview: { params, resolved: { hidden_size: 32 }, memory: { loaded_inference_model_bytes: 214528, checkpoint_f32_bytes: 107264 } } };
  const html = render(h(BuildPicture, { data, busy: false }));
  assert.ok(html.includes("26,816") && html.includes("209.5 KB") && html.includes("uses the token table"));
  assert.ok(build.blockWidth(32) < build.blockWidth(64) && build.blockWidth(4096) === 100);
  const both = build.buildBlocks({ total: 10, components: ["source_embeddings", "source_output_head", "encoder_layer_0", "target_embeddings", "target_output_head", "decoder_layer_0"].map((block) => ({ block, name: "", params: 1 })) });
  assert.deepEqual(both.blocks.map((b) => b.key), ["source_embeddings", "encoder_layer_0", "source_output_head", "target_embeddings", "decoder_layer_0", "target_output_head"]);
});

test("every ready-made style has a name of its own", () => {
  const names = Object.values(build.STYLES).map((s) => s.name);
  assert.equal(new Set(names).size, names.length);
});

test("lessons and Learn lead to the new places", () => {
  const step = LESSONS.find((l) => l.id === "break-teach").steps.find((s) => s.section === "quick-training");
  assert.ok(step.action);
  assert.equal(CONCEPTS.find((c) => c.id === "families").section, "builder-families");
  assert.ok(!CONCEPTS.some((c) => /Quick training|Training corpus|Check what it forgot/.test(c.try ?? "")));
});
