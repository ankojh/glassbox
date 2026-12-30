import test, { after } from "node:test";
import assert from "node:assert/strict";
import { load, close } from "./load.mjs";

const W = await load("/src/flow/glass/weights.ts");
after(close);
const t = (name, group, shape) => ({ name, group, shape, numel: shape.reduce((a, b) => a * b, 1) });

function llama(layers, { tied }) {
  const out = [t("model.embed_tokens.weight", "Embedding", [100, 16])];
  for (let i = 0; i < layers; i++) {
    const g = `Layer ${i}`, p = `model.layers.${i}.`;
    out.push(
      t(p + "input_layernorm.weight", g, [16]),
      t(p + "self_attn.q_proj.weight", g, [16, 16]),
      t(p + "self_attn.k_proj.weight", g, [8, 16]),
      t(p + "self_attn.v_proj.weight", g, [8, 16]),
      t(p + "self_attn.o_proj.weight", g, [16, 16]),
      t(p + "post_attention_layernorm.weight", g, [16]),
      t(p + "mlp.gate_proj.weight", g, [32, 16]),
      t(p + "mlp.up_proj.weight", g, [32, 16]),
      t(p + "mlp.down_proj.weight", g, [16, 32]),
    );
  }
  out.push(t("model.norm.weight", "Final norm", [16]));
  if (!tied) out.push(t("lm_head.weight", "Output head", [100, 16]));
  return out;
}
const sum = (a) => a.reduce((x, y) => x + y.numel, 0);

test("SmolLM2-style: tied embeddings, GQA, gated MLP, RMSNorm", () => {
  const ts = llama(3, { tied: true });
  const s = W.summarizeWeights(ts);
  assert.equal(s.total, sum(ts));
  assert.equal(s.embedding, 1600);
  assert.equal(s.output, 0);
  assert.equal(s.finalNorm, 16);
  assert.equal(s.layerCount, 3);
  const l = s.byLayer[1];
  assert.equal(l.norm1, 16); assert.equal(l.norm2, 16); assert.equal(l.norms, 32);
  assert.deepEqual([l.q, l.k, l.v, l.o], [256, 128, 128, 256]);
  assert.equal(l.qkv, 512); assert.equal(l.attention, 768);
  assert.deepEqual([l.gate, l.up, l.down], [512, 512, 512]);
  assert.equal(l.mlp, 1536);
  assert.equal(l.total, 768 + 1536 + 32);
  assert.equal(l.other, 0);
  assert.equal(s.layersTotal, 3 * l.total);
  assert.equal(s.allAttention, 3 * 768);
  assert.equal(s.allMlp, 3 * 1536);
  assert.equal(s.allNorms, 3 * 32 + 16);
  assert.equal(s.other, 0);
  assert.equal(s.total, s.embedding + s.output + s.finalNorm + s.layersTotal);
  assert.equal(s.sampleLayer.layer, 0);
});

test("untied lm_head counts as output, not embedding", () => {
  const ts = llama(2, { tied: false });
  const s = W.summarizeWeights(ts);
  assert.equal(s.output, 1600);
  assert.equal(s.embedding, 1600);
  assert.equal(s.total, s.embedding + s.output + s.finalNorm + s.layersTotal);
});

test("plain MLP (fc1/fc2) with LayerNorm (ln_1/ln_2/ln_f), fused qkv", () => {
  const ts = [t("transformer.wte.weight", "Embedding", [50, 8]), t("transformer.wpe.weight", "Embedding", [10, 8])];
  for (let i = 0; i < 2; i++) {
    const g = `Layer ${i}`, p = `transformer.h.${i}.`;
    ts.push(
      t(p + "ln_1.weight", g, [8]), t(p + "ln_1.bias", g, [8]),
      t(p + "attn.c_attn.weight", g, [8, 24]),
      t(p + "attn.c_proj.weight", g, [8, 8]),
      t(p + "ln_2.weight", g, [8]), t(p + "ln_2.bias", g, [8]),
      t(p + "mlp.fc1.weight", g, [8, 32]),
      t(p + "mlp.fc2.weight", g, [32, 8]),
    );
  }
  ts.push(t("transformer.ln_f.weight", "Final norm", [8]), t("transformer.ln_f.bias", "Final norm", [8]));
  const s = W.summarizeWeights(ts);
  const l = s.byLayer[0];
  assert.equal(s.embedding, 400); assert.equal(s.positions, 80);
  assert.equal(s.finalNorm, 16);
  assert.equal(l.norm1, 16); assert.equal(l.norm2, 16);
  assert.equal(l.qkv, 192); assert.equal(l.o, 64); assert.equal(l.attention, 256);
  assert.equal(l.gate, 0); assert.equal(l.up, 256); assert.equal(l.down, 256); assert.equal(l.mlp, 512);
  assert.equal(l.other, 0);
  assert.equal(s.total, s.embedding + s.positions + s.output + s.finalNorm + s.layersTotal + s.other);
});

test("experts in some layers: each layer keeps its own count, and nothing lands under Other", () => {
  const ts = llama(4, { tied: true }).filter((x) => !/layers\.[13]\.mlp\./.test(x.name));
  for (const i of [1, 3]) {
    const p = `model.layers.${i}.moe.`, g = `Layer ${i}`;
    ts.push(t(p + "router.weight", g, [3, 16]), t(p + "shared.up_proj.weight", g, [8, 16]));
    for (let e = 0; e < 3; e++) for (const [n, shape] of [["gate", [8, 16]], ["up", [8, 16]], ["down", [16, 8]]]) ts.push(t(`${p}experts.${e}.${n}_proj.weight`, g, shape));
  }
  const s = W.summarizeWeights(ts);
  assert.equal(s.other, 0); assert.equal(s.byLayer[1].other, 0);
  assert.deepEqual([s.byLayer[1].experts, s.byLayer[1].expertNumbers, s.byLayer[1].router, s.byLayer[1].shared], [3, 1152, 48, 128]);
  assert.equal(s.byLayer[1].mlp, 1152 + 48 + 128);
  assert.equal(s.byLayer[0].experts, 0); assert.equal(s.byLayer[0].mlp, 1536);
  assert.equal(s.allMlp, 2 * 1536 + 2 * 1328);
  assert.equal(s.total, s.embedding + s.finalNorm + s.layersTotal);
  assert.deepEqual(W.layerKinds(s).map((k) => k.layers), [[0, 2], [1, 3]]);
  assert.deepEqual(W.layerKinds(null), []);
  assert.deepEqual([[4], [0, 1], [0, 1, 2, 5], [1, 3, 4, 6, 7, 8]].map(W.nameLayers), ["Layer 4", "Layers 0 and 1", "Layers 0 to 2 and 5", "Layers 1, 3, 4 and 6 to 8"]);
});

test("empty list and zero-size tensors", () => {
  const s = W.summarizeWeights([]);
  assert.equal(s.total, 0); assert.equal(s.layerCount, 0); assert.equal(s.sampleLayer, null);
  assert.equal(s.allNorms, 0);
  const z = W.summarizeWeights([{ name: "x", group: "Layer 0", shape: [0], numel: 0 }, { name: "y", group: "?", shape: [], numel: NaN }]);
  assert.equal(z.total, 0);
  assert.equal(W.weightsForLayer(null, 0), null);
  assert.equal(W.weightsForLayer(s, 3), null);
});

test("unknown tensors are kept in 'other' so totals stay exact", () => {
  const s = W.summarizeWeights([t("rotary.inv_freq", "Misc", [32]), t("model.layers.0.weird", "Layer 0", [5])]);
  assert.equal(s.total, 37); assert.equal(s.other, 37);
  assert.equal(s.byLayer[0].other, 5);
});

test("weightsForLayer falls back to first layer; fmtCompactLearned", () => {
  const s = W.summarizeWeights(llama(2, { tied: true }));
  assert.equal(W.weightsForLayer(s, 1).layer, 1);
  assert.equal(W.weightsForLayer(s, 77).layer, 0);
  assert.equal(W.fmtCompactLearned(134_515_008), "135 million");
  assert.equal(W.fmtCompactLearned(884_736), "884,736");
  assert.equal(W.fmtCompactLearned(2_500_000_000), "2.50 billion");
});

test("the learned list of places is counted by name, not as part of the word table", () => {
  const s = W.summarizeWeights([
    t("transformer.wte.weight", "Embedding", [50, 8]), t("transformer.wpe.weight", "Embedding", [10, 8]), t("transformer.ln_f.weight", "Final norm", [8]),
  ]);
  assert.equal(s.embedding, 400);
  assert.equal(s.positions, 80);
  assert.equal(s.other, 0);
  assert.equal(s.total, s.embedding + s.positions + s.finalNorm);
});
