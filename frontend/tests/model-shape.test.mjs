import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { close, load } from "./load.mjs";

// ------------------------------------------------------------------ fixtures, as the server describes them

const range = (n) => Array.from({ length: n }, (_, i) => i);

function llama({ name, layers, d, H, Hkv, ff, V, positions, revision }) {
  const dh = d / H;
  const tensors = [["model.embed_tokens.weight", [V, d]], ["model.norm.weight", [d]]];
  for (const i of range(layers)) {
    for (const [part, shape] of [
      ["input_layernorm", [d]], ["post_attention_layernorm", [d]],
      ["self_attn.q_proj", [H * dh, d]], ["self_attn.k_proj", [Hkv * dh, d]], ["self_attn.v_proj", [Hkv * dh, d]], ["self_attn.o_proj", [d, H * dh]],
      ["mlp.gate_proj", [ff, d]], ["mlp.up_proj", [ff, d]], ["mlp.down_proj", [d, ff]],
    ]) tensors.push([`model.layers.${i}.${part}.weight`, shape]);
  }
  return {
    tensors: tensors.map(([n, shape]) => ({ name: n, group: "g", shape })),
    info: {
      model_revision: revision,
      arch: {
        name, n_layers: layers, d_model: d, n_heads: H, n_kv_heads: Hkv, d_head: dh, d_ff: ff, vocab: V,
        tied_embeddings: true, position_scheme: "rope", supports_rope: true, supports_gate: true,
        norm_kind: "rmsnorm", activation: "silu", max_position_embeddings: positions, params: { total: 1000 },
        moe: { enabled: false }, sample_tensor: "model.layers.0.mlp.down_proj.weight",
      },
    },
  };
}

function gpt2({ layers, d, H, ff, V, positions, revision }) {
  const tensors = [["transformer.wte.weight", [V, d]], ["transformer.wpe.weight", [positions, d]],
    ["transformer.ln_f.weight", [d]], ["transformer.ln_f.bias", [d]]];
  for (const i of range(layers)) {
    for (const [part, weight, bias] of [
      ["ln_1", [d], d], ["ln_2", [d], d], ["attn.c_attn", [d, 3 * d], 3 * d], ["attn.c_proj", [d, d], d],
      ["mlp.c_fc", [d, ff], ff], ["mlp.c_proj", [ff, d], d],
    ]) tensors.push([`transformer.h.${i}.${part}.weight`, weight], [`transformer.h.${i}.${part}.bias`, [bias]]);
  }
  return {
    tensors: tensors.map(([n, shape]) => ({ name: n, group: "g", shape })),
    info: {
      model_revision: revision,
      arch: {
        name: "tiny-gpt2-2l", n_layers: layers, d_model: d, n_heads: H, n_kv_heads: H, d_head: d / H, d_ff: ff, vocab: V,
        tied_embeddings: true, position_scheme: "learned_absolute_table", position_table_rows: positions,
        supports_rope: false, supports_gate: false, norm_kind: "layernorm", activation: "gelu_new",
        max_position_embeddings: positions, params: { total: 1000 }, sample_tensor: "transformer.h.0.attn.c_attn.weight",
      },
    },
  };
}

const SMALL = { layers: 2, d: 32, H: 4, Hkv: 2, ff: 64, V: 257, positions: 128 };
const bundled = llama({ name: "SmolLM2-135M-Instruct", layers: 30, d: 576, H: 9, Hkv: 3, ff: 1536, V: 49152, positions: 8192, revision: 1 });
const small = llama({ name: "tiny-llama-2l", ...SMALL, revision: 2 });
const gpt = gpt2({ ...SMALL, revision: 3 });
const oneLayer = llama({ name: "tiny-llama-1l", ...SMALL, layers: 1, revision: 4 });
// Few heads, but enough tokens for the server's repeat test to run.
const fewHeads = llama({ name: "tiny-llama-1l-wide-vocab", ...SMALL, layers: 1, V: 32000, revision: 5 });
const MODELS = { bundled, llama_2l_byte: small, gpt2_2l_byte: gpt };

// ------------------------------------------------------------------ setup

const originalFetch = globalThis.fetch;
let shape, store, useLab, LESSONS, initial;
/** The mocked server: what /api/state returns, the /api/heads grid, and every POST with its body. */
let server, heads, sent;

const labState = (patch = {}) => ({
  tokens: [], cache: { policy: "truncate", ghost: 0 }, interventions: [], vectors: [], modified_weights: [],
  sampler: {}, compose: { mode: "chat", messages: [], raw: "" }, knobs: {}, default_knobs: {}, ...patch,
});

async function mockFetch(url, init = {}) {
  if (url === "/api/workspace/open") return Response.json({ workspace_id: "mine" });
  const body = init.body ? JSON.parse(init.body) : undefined;
  if (init.method === "POST") sent.push([url, body]);
  if (url === "/api/heads") return Response.json({ prev: heads });
  if (url === "/api/induction") return Response.json({ loss_first: 2, loss_second: 1 });
  if (url === "/api/generate") return new Response(`${JSON.stringify({ type: "done" })}\n`);
  if (url === "/api/vectors") server.vectors = [{ name: body.name, layer: body.layer }];
  if (url === "/api/interventions") server.interventions = [...server.interventions, { id: server.interventions.length + 1, ...body }];
  return Response.json(structuredClone(server));
}

before(async () => {
  shape = await load("/src/model/shape.ts");
  store = await load("/src/store.ts");
  ({ useLab } = store);
  ({ LESSONS } = await load("/src/tour/lessons.tsx"));
  initial = useLab.getState();
  globalThis.fetch = mockFetch;
});
beforeEach(() => reset());
after(() => { globalThis.fetch = originalFetch; return close(); });

function reset() {
  useLab.setState(initial, true);
  server = labState();
  heads = null;
  sent = [];
}

// ------------------------------------------------------------------ model shape

test("modelShape reports what each model is built from", () => {
  const small2 = { layers: 2, width: 32, heads: 4, headDim: 8, neurons: 64, vocab: 257, positions: 128, tied: true };
  for (const [name, want] of Object.entries({
    bundled: { layers: 30, width: 576, heads: 9, kvHeads: 3, headDim: 64, neurons: 1536, vocab: 49152, tied: true, rope: true, gated: true, norm: "RMSNorm", special: null },
    llama_2l_byte: { ...small2, kvHeads: 2, rope: true, gated: true, norm: "RMSNorm", special: null },
    gpt2_2l_byte: { ...small2, kvHeads: 4, rope: false, gated: false, norm: "LayerNorm", special: null },
  })) {
    const m = shape.modelShape(MODELS[name].info);
    assert.deepEqual(Object.fromEntries(Object.keys(want).map((k) => [k, m[k]])), want, name);
    assert.deepEqual(m.expertLayers, [], name);
  }
});

test("modelShape guesses no size before the server has described the model", () => {
  for (const info of [null, undefined, {}, { arch: null }]) {
    const m = shape.modelShape(info);
    for (const k of ["layers", "width", "heads", "kvHeads", "headDim", "neurons", "vocab", "positions", "params"]) assert.equal(m[k], null, k);
  }
});

test("modelShape recognises expert layers and models the usual views cannot read", () => {
  const of = (extra) => shape.modelShape({ arch: { ...small.info.arch, ...extra } });
  assert.deepEqual(of({ moe: { enabled: true, layers: [1] } }).expertLayers, [1]);
  for (const [want, extra] of [
    ["encoder", { cross: { enabled: true, arch_mode: "encoder" } }],
    ["encoder_decoder", { cross: { enabled: true, arch_mode: "encoder_decoder" } }],
    ["state", { state: { enabled: true, arch_mode: "ssm" } }],
  ]) assert.equal(of(extra).special, want);
});

test("sameModel is false only when the state and the description name different revisions", () => {
  for (const [state, info, want] of [
    [{ model_revision: 1 }, { model_revision: 1 }, true],
    [{ model_revision: 2 }, { model_revision: 1 }, false],
    [{ model_revision: 2 }, { model: { model_revision: 1 } }, false],
    [{}, { model_revision: 1 }, true],
    [{ model_revision: 2 }, null, true],
  ]) assert.equal(shape.sameModel(state, info), want, JSON.stringify([state, info]));
});

// ------------------------------------------------------------------ tensor names

test("layer prefixes and the embedding table follow the model's own naming", () => {
  for (const [model, base, embedding] of [
    [bundled, "model.layers.", "model.embed_tokens.weight"],
    [gpt, "transformer.h.", "transformer.wte.weight"],
  ]) {
    const m = shape.modelShape(model.info);
    assert.equal(shape.layerPrefix(m, "*"), `${base}*`);
    assert.equal(shape.layerPrefix(m, 1), `${base}1.`);
    assert.equal(shape.embeddingTensor(model.tensors).name, embedding);
  }
  assert.equal(shape.embeddingTensor([{ name: "model.norm.weight", group: "g", shape: [4] }]), null);
  const layer1 = shape.layerPrefix(shape.modelShape(bundled.info), 1);
  assert.equal(bundled.tensors.filter((t) => t.name.startsWith(layer1)).length, 9, "layer 1 only, not 10 to 19");
});

test("sameInEveryLayer picks exactly one tensor per layer", () => {
  for (const [model, base, part] of [[bundled, "model.layers.", "mlp.up_proj.weight"], [gpt, "transformer.h.", "attn.c_proj.weight"]]) {
    const names = [...model.tensors.map((t) => t.name), `${base}1.mlp.experts.0.${part}`];
    const layers = model.info.arch.n_layers;
    assert.deepEqual(shape.sameInEveryLayer(`${base}1.${part}`, names), range(layers).map((i) => `${base}${i}.${part}`), part);
  }
  assert.deepEqual(shape.sameInEveryLayer("model.norm.weight", ["model.norm.weight"]), ["model.norm.weight"]);
});

test("describeTensor quotes only sizes that belong to the tensor or its model", () => {
  const numbers = (text) => (text.match(/\d[\d,]*/g) ?? []).map((n) => Number(n.replaceAll(",", "")));
  for (const [name, model] of Object.entries(MODELS)) {
    const m = shape.modelShape(model.info);
    const own = [m.heads, m.kvHeads, m.headDim, m.heads / m.kvHeads];
    for (const t of model.tensors) {
      const text = shape.describeTensor(t.name, t.shape, m);
      assert.ok(text, `${name} ${t.name}`);
      const strays = numbers(text).filter((n) => ![...t.shape, ...own].includes(n));
      assert.deepEqual(strays, [], `${name} ${t.name}: ${text}`);
      if (/\.mlp\./.test(t.name) && t.name.endsWith(".weight")) assert.ok(numbers(text).includes(m.neurons), `${name} ${t.name}: ${text}`);
    }
  }
});

// ------------------------------------------------------------------ training scopes

const SCOPES = ["all", "mlp", "attention", "layer", "layer_mlp", "norms", "embedding"];
// GPT-2 names its parts differently, so the server's quick trainer can only find these.
const USABLE = { bundled: SCOPES, llama_2l_byte: SCOPES, gpt2_2l_byte: ["all", "mlp"] };

test("training offers exactly the scopes the quick trainer can fill", () => {
  for (const [name, { info, tensors }] of Object.entries(MODELS)) {
    const m = shape.modelShape(info);
    for (const scope of SCOPES) {
      const usable = USABLE[name].includes(scope), label = `${name} ${scope}`;
      assert.equal(shape.scopeAvailable(tensors, scope, m.layers), usable, label);
      assert.equal(shape.trainTensors(tensors, scope, 1).length > 0, usable, label);
      assert.equal(shape.trainBlocked(tensors, scope, 1, m, null) === null, usable, label);
    }
  }
  const layer1 = shape.trainTensors(bundled.tensors, "layer", 1);
  assert.equal(layer1.length, 9);
  assert.ok(layer1.every((t) => t.name.startsWith("model.layers.1.")));
});

test("training blocks a layer the model does not have, only for one-layer scopes", () => {
  for (const [name, { info, tensors }] of Object.entries(MODELS)) {
    const m = shape.modelShape(info);
    for (const layer of [-1, m.layers, 1.5, NaN]) {
      for (const scope of USABLE[name]) {
        assert.equal(shape.trainBlocked(tensors, scope, layer, m, null) !== null, shape.needsLayer(scope), `${name} ${scope} ${layer}`);
      }
    }
  }
});

test("training blocks a layer the current order skips", () => {
  const m = shape.modelShape(small.info);
  for (const [scope, order, blocked] of [
    ["layer", [0], true], ["layer_mlp", [0, 0], true], ["layer", [1, 0], false], ["layer_mlp", [1, 0, 1], false], ["all", [0], false],
  ]) assert.equal(shape.trainBlocked(small.tensors, scope, 1, m, order) !== null, blocked, `${scope} ${order}`);
});

test("an expert layer can be trained whole but has no single MLP", () => {
  const tensors = small.tensors.map((t) => ({ ...t, name: t.name.replace("model.layers.1.mlp.", "model.layers.1.moe.experts.0.") }));
  const m = shape.modelShape({ arch: { ...small.info.arch, moe: { enabled: true, layers: [1] } } });
  for (const [scope, layer, blocked] of [["layer_mlp", 1, true], ["layer_mlp", 0, false], ["layer", 1, false], ["mlp", 1, false]]) {
    assert.equal(shape.trainBlocked(tensors, scope, layer, m, null) !== null, blocked, `${scope} ${layer}`);
  }
  assert.equal(shape.scopeAvailable(tensors, "layer_mlp", 2), true);
  assert.match(shape.trainBlocked(tensors, "layer_mlp", 1, m, null), /expert/i);
});

test("training is blocked until the model is known, and for other kinds of model", () => {
  const state = shape.modelShape({ arch: { ...small.info.arch, state: { enabled: true } } });
  for (const [tensors, m] of [[small.tensors, shape.modelShape(null)], [[], shape.modelShape(small.info)], [small.tensors, state]]) {
    assert.notEqual(shape.trainBlocked(tensors, "all", 0, m, null), null);
  }
});

test("layer presets only use real layers, never repeat one another and start with the original", () => {
  for (const layers of [1, 2, 3, 30]) {
    const presets = shape.layerPresets(layers);
    assert.deepEqual(presets[0].order, range(layers), `${layers} layers`);
    for (const { name, order } of presets) {
      assert.ok(order.length > 0 && order.every((l) => Number.isInteger(l) && l >= 0 && l < layers), `${layers} layers, ${name}: ${order}`);
    }
    assert.equal(new Set(presets.map((p) => p.order.join())).size, presets.length, `${layers} layers`);
  }
});

// ------------------------------------------------------------------ the picked layer and head

const lab = () => useLab.getState();
const picked = () => [lab().selLayer, lab().selHead];
const stateOf = (model, order) => labState({ model_revision: model.info.model_revision, knobs: order ? { layer_order: order } : {} });
function open(model, order) {
  server = stateOf(model, order);
  lab().setState(structuredClone(server));
  lab().set({ info: model.info });
}

test("a newly described model starts a third of the way in", () => {
  assert.equal(store.nLayers(null, null), 0);
  for (const [model, slot] of [[bundled, 10], [small, 1], [gpt, 1], [oneLayer, 0]]) {
    reset();
    open(model);
    assert.deepEqual(picked(), [slot, 0], model.info.arch.name);
    assert.equal(store.startLayer(store.nLayers(null, model.info)), slot);
  }
});

test("switching models and back never leaves a layer or head the model lacks", () => {
  const arrivals = {
    stateFirst: (model) => { lab().setState(stateOf(model)); lab().set({ info: model.info }); },
    infoFirst: (model) => { lab().set({ info: model.info }); lab().setState(stateOf(model)); },
  };
  for (const [name, arrive] of Object.entries(arrivals)) {
    reset();
    open(bundled);
    lab().select({ selLayer: 20, selHead: 8 });
    assert.deepEqual(picked(), [20, 8], name);
    // Loading a model again gives it a new revision.
    for (const [model, revision] of [[small, 2], [bundled, 3], [gpt, 4]]) {
      arrive({ ...model, info: { ...model.info, model_revision: revision } });
      const [layer, head] = picked();
      assert.ok(layer < model.info.arch.n_layers && head < model.info.arch.n_heads, `${name} revision ${revision}: ${picked()}`);
      lab().select({ selLayer: 99, selHead: 99 });
      assert.deepEqual(picked(), [model.info.arch.n_layers - 1, model.info.arch.n_heads - 1], `${name} revision ${revision}`);
    }
  }
});

test("a reordered model is picked by slot and each slot names its stored layer", () => {
  open(small, [1, 0, 1]);
  const { state, info } = lab();
  assert.equal(store.nLayers(state, info), 3);
  assert.deepEqual(range(3).map((slot) => store.layerOf(slot, state)), [1, 0, 1]);
  lab().select({ selLayer: 2 });
  assert.equal(lab().selLayer, 2);
  lab().setState(stateOf(small, [1]));
  assert.equal(lab().selLayer, 0);
});

// ------------------------------------------------------------------ lessons

const step = (id, i) => LESSONS.find((l) => l.id === id).steps[i];
const run = (id, i) => step(id, i).action.run();
const check = (id, i) => {
  const { state, info, selPos, selLayer, selHead, tourData } = lab();
  return step(id, i).check({ s: state, selPos, selLayer, selHead, data: tourData, m: shape.modelShape(info) });
};
const bodies = (url) => sent.filter(([u]) => u === url).map(([, body]) => body);
const grid = (rows, cols, value) => {
  const data = new Float32Array(rows * cols).map((_, i) => value(Math.floor(i / cols), i % cols));
  return { shape: [rows, cols], dtype: "f32", b64: Buffer.from(data.buffer).toString("base64") };
};

test("the heads lesson finds a slot and ablates the layer stored there", async () => {
  for (const [name, model, order, best, layer] of [
    ["original order", small, null, [1, 2], 1],
    ["swapped layers", small, [1, 0], [1, 2], 0],
    ["one layer", oneLayer, null, [0, 3], 0],
  ]) {
    reset();
    open(model, order);
    heads = grid(order?.length ?? model.info.arch.n_layers, 4, (r, c) => (r === best[0] && c === best[1] ? 0.9 : 0.1));
    await run("heads", 1);
    assert.deepEqual(picked(), best, name);
    assert.equal(check("heads", 1), true, name);
    await run("heads", 3);
    assert.deepEqual(bodies("/api/interventions"), [{ type: "head", layer, heads: [best[1]], mode: "zero" }], name);
  }
});

async function ablateInductionHeads(model, order, value) {
  reset();
  open(model, order);
  const slots = order ?? range(model.info.arch.n_layers);
  lab().set({ tourData: { ind: { induction: grid(slots.length, model.info.arch.n_heads, value), order: slots } } });
  await run("induction", 3);
  return bodies("/api/interventions").map((b) => `${b.layer}.${b.heads.join()}`);
}

test("the induction lesson ablates six heads, or every head of a model with fewer", async () => {
  for (const [name, model, count] of [["bundled", bundled, 6], ["two layers", small, 6], ["one layer", fewHeads, 4]]) {
    const ablated = await ablateInductionHeads(model, null, (r, c) => r * 10 + c);
    assert.equal(ablated.length, count, name);
    assert.equal(new Set(ablated).size, count, name);
    assert.equal(check("induction", 3), true, name);
    const all = lab().state.interventions;
    useLab.setState({ state: { ...lab().state, interventions: all.slice(1) } });
    assert.equal(check("induction", 3), false, `${name}, one short`);
  }
});

test("the induction lesson ablates distinct heads when a layer runs twice", async () => {
  // Layer 0 runs twice, so this model has four heads, each shown in two slots.
  const ablated = await ablateInductionHeads(fewHeads, [0, 0], (_, c) => c);
  assert.deepEqual([...ablated].sort(), ["0.0", "0.1", "0.2", "0.3"]);
  assert.equal(check("induction", 3), true);
});

test("the induction ablate step passes only when every target head is zeroed everywhere", () => {
  // Scores rise with layer then head, so the six targets are all of layer 1 and heads 2 and 3 of layer 0.
  const ind = { induction: grid(2, 4, (r, c) => r * 10 + c), order: [0, 1] };
  const edit = (layer, heads, extra) => ({ type: "head", layer, heads, mode: "zero", ...extra });
  const exact = [[1, 0], [1, 1], [1, 2], [1, 3], [0, 2], [0, 3]].map(([l, h]) => edit(l, [h]));
  const lastAs = (extra) => [...exact.slice(0, -1), { ...exact.at(-1), ...extra }];
  for (const [name, interventions, passes, test = ind] of [
    ["exactly the targets", exact, true],
    ["several heads in one edit", [edit(1, [0, 1, 2, 3]), edit(0, [2, 3])], true],
    ["every head of each layer", [edit(1, "all"), edit(0, "all")], true],
    ["every layer", [edit("all", [0, 1, 2, 3])], true],
    ["every head everywhere", [edit("all", "all")], true],
    ["one disabled", lastAs({ enabled: false }), false],
    ["one scaled", lastAs({ mode: "scale" }), false],
    ["one mean-ablated", lastAs({ mode: "mean" }), false],
    ["one on the last token only", lastAs({ positions: "last" }), false],
    ["one on listed tokens only", lastAs({ positions: [0, 1] }), false],
    ["six other heads", [0, 1, 2, 3].map((h) => edit(0, [h])).concat(edit(1, [0]), edit(1, [1])), false],
    ["one twice, one missing", [...exact.slice(0, -1), exact[0]], false],
    ["no test result", exact, false, null],
    ["an empty grid", exact, false, { induction: grid(0, 4, () => 0), order: [] }],
  ]) {
    reset();
    open(small);
    lab().setState({ ...lab().state, interventions });
    lab().set({ tourData: test ? { ind: test } : {} });
    assert.equal(check("induction", 3), passes, name);
  }
});

test("the repeat test needs enough tokens, and enough learned positions", () => {
  for (const [vocab, positions, rope, blocked] of [
    [19999, 8192, true, true], [20000, 8192, true, false], [20000, 48, false, true], [20000, 49, false, false],
    [20000, 48, true, false], [null, null, true, false],
  ]) {
    const m = { ...shape.modelShape(bundled.info), vocab, positions, rope };
    assert.equal(shape.repeatTestBlocked(m) !== null, blocked, `${vocab} ${positions} ${rope}`);
  }
});

test("the induction lesson sends the repeat test only to a model that can run it", async () => {
  for (const [name, model, runs] of [["bundled", bundled, true], ["llama_2l_byte", small, false], ["gpt2_2l_byte", gpt, false]]) {
    reset();
    open(model);
    for (const i of [1, 4]) {
      if (runs) await run("induction", i);
      else await assert.rejects(run("induction", i), name);
    }
    assert.deepEqual(bodies("/api/induction"), runs ? [{ n: 24, seed: 0 }, { n: 24, seed: 0 }] : [], name);
    assert.equal(check("induction", 1), runs, name);
    assert.equal(check("induction", 4), runs, name);
  }
});

test("ablating induction heads before the test has run is refused and sends nothing", async () => {
  open(bundled);
  await assert.rejects(run("induction", 3));
  assert.deepEqual(sent, []);
});

test("the steering lesson builds and applies its vector at the same existing layer", async () => {
  for (const [name, model, order, layer] of [["bundled", bundled, null, 10], ["two layers", small, null, 1], ["swapped layers", small, [1, 0], 0], ["one layer", oneLayer, null, 0]]) {
    reset();
    open(model, order);
    await run("steering", 1);
    lab().select({ selLayer: 0 }); // looking elsewhere must not move the intervention
    await run("steering", 2);
    assert.equal(bodies("/api/vectors")[0].layer, layer, name);
    assert.equal(bodies("/api/interventions")[0].layer, layer, name);
  }
});

test("the break-teach lesson quantizes the layers under the model's own names", async () => {
  for (const [model, names] of [[bundled, "model.layers.*"], [small, "model.layers.*"], [gpt, "transformer.h.*"]]) {
    reset();
    open(model);
    for (const i of [1, 2]) await run("break-teach", i);
    const quantized = bodies("/api/weights/edit").filter((b) => b.op === "quantize");
    assert.deepEqual(quantized.map((b) => [b.names, b.bits]), [[[names], 4], [[names], 3]], model.info.arch.name);
    assert.equal(lab().error, null);
  }
});
