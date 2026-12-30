import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { close, load } from "./load.mjs";

let Experiments, Debug, NeedsPausedRun, PausedRunGroup, RunPicture, DebugBanner, M, W, useLab, sectionsOf, firstHidden;
before(async () => {
  ({ Experiments } = await load("/src/tabs/Experiments.tsx"));
  ({ Debug } = await load("/src/tabs/Debug.tsx"));
  ({ NeedsPausedRun, PausedRunGroup } = await load("/src/debug/PausedRun.tsx"));
  ({ RunPicture } = await load("/src/debug/RunPicture.tsx"));
  ({ DebugBanner } = await load("/src/shell/DebugBanner.tsx"));
  M = await load("/src/experiments/mattered.ts");
  W = await load("/src/debug/where.ts");
  ({ useLab } = await load("/src/store.ts"));
  ({ sectionsOf } = await load("/src/shell/sections.ts"));
  firstHidden = M.useHidden.getState();
});
beforeEach(() => M.useHidden.setState(firstHidden, true));
after(() => close());

const labState = (over = {}) => ({
  revision: 1, model_revision: 1, weights_version: 5, tokens: [], text: "", cache: { slots: 0 }, sampler: {}, interventions: [], vectors: [], modified_weights: [],
  knobs: { layer_order: null }, default_knobs: { layer_order: null }, compose: { mode: "raw", messages: [], raw: "The sky is" }, prompt: { own: [0, 0], holds: true, marks: 0 }, ...over,
});
const info = { model_revision: 1, model: { model_id: "m", name: "SmolLM2-135M-Instruct" }, arch: { name: "SmolLM2-135M-Instruct", d_model: 576, n_layers: 30, n_heads: 9, vocab: 49152 } };
const clean = (html) => html.replace(/<!--.*?-->/g, "").replaceAll("&#x27;", "'").replaceAll("&quot;", '"').replaceAll("&amp;", "&");
/** Renders with these stores: on the server Zustand reads the state each store started with. */
function render(node, { state = labState(), tab = "debug", debug = {}, model = info, ...more } = {}) {
  const first = useLab.getInitialState();
  const patch = { state, info: model, tab, debug: { ...first.debug, ...debug }, ...more };
  const kept = Object.fromEntries(Object.keys(patch).map((k) => [k, first[k]]));
  Object.assign(first, patch);
  try { return clean(renderToString(node)); } finally { Object.assign(first, kept); }
}
const boundary = (over = {}) => ({ operation: "q_proj", phase: "prefill", stage: "forward", slot: 2, source_layer: 2, occurrence: 0, axes: ["batch", "token", "hidden"], shape: [1, 28, 576], details: {}, ...over });
const snap = (over = {}) => ({
  control_id: "c1", state: "paused", closed: false, revision: 3, cursor: "x", session_revision: 1, compute_revision: 1, run_id: "r", branch: 0, sequence: 3,
  lease: { seconds: 30, remaining_ms: 30000 }, valid_actions: ["step", "run_until", "cancel"], boundary: boundary(), run: { next_stage: "forward", output: { text: "" } }, ...over,
});
const row = (i, text, p, over = {}) => ({ i, text, p, guess: { id: 9, text: " blue", p }, chances: [], ...over });
const without = (over = {}) => ({ n_tokens: 3, first: 0, last: 3, skipped: 0, guess: { id: 9, text: " blue", p: 0.8 }, rows: [row(0, "The", 0.78), row(1, " sky", 0.2)], ...over });

test("the token that mattered most is the one whose absence costs the guess most", () => {
  const d = without();
  assert.equal(M.mattered(d).i, 1);
  assert.equal(M.fall(d, d.rows[1]).toFixed(2), "0.75");
  assert.match(M.said(d, d.rows[1]), /Without “sky” the chance of “blue” falls from 80(\.0)?% to 20(\.0)?%/);
  assert.match(M.said(d, d.rows[0]), /hardly changes/);
  assert.match(M.said(d, row(1, " sky", 0.95)), /rises/);
});

test("no tokens, no chances and chances that rose are all handled", () => {
  assert.equal(M.mattered(null), null);
  assert.equal(M.mattered(without({ rows: [] })), null);
  assert.equal(M.mattered(without({ rows: [row(0, "a", null)] })), null, "a chance that is no number is not a cause");
  assert.equal(M.fall(without({ guess: null }), row(0, "a", 0.1)), 0);
  assert.ok(M.fall(without(), row(0, "a", 0.9)) < 0);
  assert.match(M.said(without(), row(0, "a", null)), /gives no chances/);
});

test("where a run is: every stage has its stop, and layers count only finished ones", () => {
  const at = (over) => W.whereIs(snap({ boundary: boundary(over) }), 30);
  assert.equal(W.whereIs(null, 30), null);
  assert.equal(W.whereIs(snap({ boundary: null }), 30), null);
  for (const [stage, stop] of [["compose", "text"], ["template", "text"], ["encode", "tokens"], ["pending_input", "tokens"], ["sample", "scores"], ["draw", "pick"], ["decode", "pick"], ["append", "add"], ["stop", "add"]]) {
    assert.equal(at({ stage, operation: stage, slot: -1 }).stop, stop, stage);
  }
  assert.deepEqual(at({}), { stop: "layers", slot: 2, read: 2 });
  assert.equal(at({ operation: "resid_post" }).read, 3);
  assert.equal(at({ operation: "embed", slot: -1 }).stop, "tokens");
  assert.equal(at({ operation: "logits", slot: -1 }).stop, "scores");
});

test("the sampling settings are steps on the way to the chances, each said by its name", () => {
  const step = (stage, details, next = "sample") => snap({ boundary: boundary({ operation: "sample", phase: "sample", stage, slot: -1, axes: [], shape: [], details }), run: { next_stage: next } });
  assert.equal(W.whereIs(step("top_k", {}), 30).stop, "scores");
  assert.equal(W.whatItDid(step("raw", { applied: true })), "Turned the scores into chances.");
  assert.match(W.whatItDid(step("top_k", { applied: false })), /“top-k”. It is off/);
  assert.match(W.whatItDid(step("temperature", { applied: true, changed: true })), /Applied the sampling setting “temperature” to the chances/);
  assert.equal(W.whatIsNext(step("raw", {})), "go on to the next sampling setting");
  assert.equal(W.whatIsNext(step("xtc", {}, "draw")), "pick a token");
});

test("every calculation of a layer is said in its own words, so no two steps in a row read the same", () => {
  const ops = ["resid_pre", "input_norm", "q_proj", "q_reshape", "rope_q", "q", "k_proj", "k_reshape", "rope_k", "k", "v_proj", "v_reshape", "v", "cache_write_k", "cache_write_v",
    "k_permute", "v_permute", "cache_read_k", "cache_read_v", "kv_expand_k", "kv_expand_v", "scores", "mask_apply", "softmax", "pattern", "value_mix", "z", "o_proj", "attn_out",
    "attn_add", "resid_mid", "post_attention_norm", "gate_proj", "up_proj", "gate_activation", "mlp_product", "act", "down_proj", "mlp_out", "mlp_add", "resid_post"];
  const words = ops.map((operation) => W.whatItDid(snap({ boundary: boundary({ operation }) })));
  words.forEach((w, i) => { assert.notEqual(w, "Finished one more calculation.", ops[i]); if (i) assert.notEqual(w, words[i - 1], ops[i]); });
  assert.match(W.whatItDid(snap({ boundary: boundary({ operation: "mlp_product", details: { formula: "plain" } }) })), /no gate/);
});

test("a table's size is said in words, without the parts that are always one", () => {
  assert.equal(W.sizeInWords(["batch", "token", "hidden"], [1, 28, 576]), "28 tokens × 576 numbers");
  assert.equal(W.sizeInWords(["batch", "token", "vocab"], [1, 1, 49152]), "1 token × 49,152 known tokens");
});

test("Experiments and Debug open with one sentence and one primary button, and every fold is closed and empty", () => {
  for (const [Page, tab, sentence, heavy] of [
    [Experiments, "experiments", "Change one thing and measure what happens.", ["patch-", "rag-", "geom-", "vol-", "mm-"]],
    [Debug, "debug", "Run the model one step at a time and look inside.", ["dbg-run\"", "dbg-layer", "dbg-log", "dbg-status-card"]],
  ]) {
    const html = render(h(Page), { tab });
    assert.ok(html.includes(sentence), tab);
    assert.equal(html.match(/btn primary/g)?.length, 1, `${tab}: one primary button`);
    for (const s of sectionsOf(tab)) assert.ok(html.includes(`data-section="${s.id}"`), `missing fold ${s.id}`);
    for (const part of heavy) assert.ok(!html.includes(part), `${tab}: ${part} waits inside its fold`);
  }
});

test("Debug before a run: the text and Start, no greyed-out controls, and the reason when Start is grey", () => {
  const ready = render(h(Debug), { debug: { promptDraft: "The sky is" } });
  assert.ok(ready.includes('id="dbg-prompt"') && ready.includes('id="dbg-start"'));
  assert.ok(!ready.includes(" disabled"), "nothing on the first screen is disabled");
  assert.ok(!/id="dbg-start"[^>]*aria-disabled/.test(ready));
  assert.ok(!ready.includes('id="dbg-step"'));
  const empty = render(h(Debug));
  assert.ok(/id="dbg-start"[^>]*aria-disabled="true"/.test(empty) && empty.includes("because there is no text"));
  assert.ok(render(h(Debug), { state: null }).includes("until your session has opened"));
  assert.ok(render(h(Debug), { debug: { promptDraft: "a" }, generating: true }).includes("until the model stops writing"));
});

test("Debug with a run: where it is, Next step and the numbers", () => {
  const html = render(h(Debug), { debug: { snapshot: snap(), capability: "k" } });
  assert.ok(html.includes('id="dbg-step"') && html.includes('id="dbg-stop"') && !html.includes('id="dbg-start"'));
  assert.ok(html.includes("now in layer 3") && html.includes("28 tokens × 576 numbers"));
  assert.ok(html.includes('data-control-state="paused"'));
  const over = render(h(Debug), { debug: { snapshot: snap({ state: "cancelled", closed: true }), capability: "k", promptDraft: "a" } });
  assert.ok(over.includes("The run was stopped.") && over.includes("Start a new run") && !over.includes('id="dbg-stop"'));
});

test("other kinds of models get their own stepping tool and the same words as before", () => {
  const cross = render(h(Debug), { model: { ...info, arch: { ...info.arch, cross: { enabled: true, arch_mode: "encoder" } } } });
  assert.ok(cross.includes("debug-cross-disabled") && cross.includes("Encoder-only model · causal generation disabled"));
  const state = render(h(Debug), { model: { ...info, arch: { ...info.arch, state: { enabled: true, arch_mode: "pure" } } } });
  assert.ok(state.includes("debug-state-disabled") && state.includes("Open its stepping tool"));
});

test("a tool that needs a paused run says what its one button will do", () => {
  const tokens = [{ i: 0, text: "a" }];
  const ok = render(h(NeedsPausedRun, { id: "geom", openId: "geom-open-debug" }), { state: labState({ tokens }) });
  assert.ok(ok.includes("geom-set-up-run") && ok.includes("geom-open-debug") && ok.includes("Your text stays as it is"));
  assert.ok(!ok.includes("aria-disabled"));
  const none = render(h(NeedsPausedRun, { id: "geom" }));
  assert.ok(none.includes('aria-disabled="true"') && none.includes("there is no text yet"));
  assert.ok(render(h(NeedsPausedRun, { id: "geom" }), { state: null }).includes("until your session has opened"));
  assert.ok(render(h(PausedRunGroup), { debug: { snapshot: snap() } }).includes("A run is waiting"));
});

test("the picture of a run says what happened, and never shows numbers while a step is under way", () => {
  const pic = (props) => render(h(RunPicture, { layers: 30, ...props }));
  assert.ok(pic({ snap: null }).includes("Nothing has run yet"));
  const busy = pic({ snap: snap(), busy: "Running…" });
  assert.ok(busy.includes("Running…") && !busy.includes("known tokens") && !busy.includes("28 tokens"));
  assert.ok(pic({ snap: snap({ state: "expired" }) }).includes("ended by itself"));
});

test("tools offer a new run when there is none to read: none yet, one being set up, or one that was stopped", async () => {
  const { noRunToRead } = await load("/src/debug/controller.ts");
  assert.ok(noRunToRead({ snapshot: null }) && noRunToRead({ snapshot: snap(), settingUp: true }) && noRunToRead({ snapshot: snap({ state: "cancelled" }) }) && noRunToRead({ snapshot: snap({ state: "expired" }) }));
  assert.ok(!noRunToRead({ snapshot: snap() }) && !noRunToRead({ snapshot: snap({ state: "complete" }) }));
});

test("the 3D block starts with as many bins as the server allows", async () => {
  const { fitBins } = await load("/src/volume/ActivationVolumeWorkbench.tsx");
  assert.deepEqual([0, 6 * 30, 38 * 30, 28 * 30, 5000].map(fitBins), [8, 8, 3, 4, 1]);
});

test("the banner on other pages explains the lock and can end the run", () => {
  const banner = (props) => clean(renderToString(h(DebugBanner, { snapshot: snap(), open() {}, ...props })));
  assert.ok(banner({ stop() {} }).includes("banner-stop-run") && !banner({}).includes("banner-stop-run"));
});
