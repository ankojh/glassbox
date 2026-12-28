import test, { after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { load, close } from "./load.mjs";

const P = await load("/src/flow/glass/parts.ts");
const SH = await load("/src/flow/glass/partShared.tsx");
const W = await load("/src/flow/glass/weights.ts");
after(close);
const read = (f) => fs.readFileSync(new URL(`../src/flow/glass/${f}`, import.meta.url), "utf8");

const T2 = ["layer", "norm1", "norm2", "add1", "add2", "stream", "layers"];

test("defaultLayerSlot", () => {
  for (const [n, s] of [[30, 13], [12, 5], [1, 0], [0, 0]]) assert.equal(P.defaultLayerSlot(n), s);
});

test("hash round trip for Ticket 2 parts keeps the layer", () => {
  for (const id of T2) {
    const r = P.parseFlowHash(P.partToHash(id, 7));
    assert.equal(r.partId, id);
    assert.equal(r.layerNum, P.isLayerScoped(id) ? 7 : null, id);
  }
  assert.equal(P.partToHash("norm1", 7), "#flow/layer-7/norm1");
  assert.equal(P.partToHash("stream"), "#flow/stream");
  assert.equal(P.parseFlowHash("#flow/layer-7/add-2").partId, "add2");
});

test("labels and the walk through a layer", () => {
  assert.equal(P.partLabel("layer", 13), "Layer 13");
  assert.equal(P.partLabel("layer"), "Layer");
  for (const id of T2) assert.ok(P.partLabel(id, 3));
  assert.deepEqual(P.trailOf("norm1"), ["transformer", "layer", "norm1"]);
  assert.deepEqual(P.trailOf("layer"), ["transformer", "layer"]);
  const w = P.WALK_ORDER;
  const order = ["stream", "layers", "layer", "norm1", "attention", "add1", "norm2", "mlp", "add2"];
  const idx = order.map((id) => w.indexOf(id));
  assert.ok(idx.every((i) => i >= 0), String(idx));
  assert.deepEqual([...idx].sort((a, b) => a - b), idx, "layer parts appear in circuit order");
  for (const id of order.slice(0, -1)) assert.equal(P.prevPart(P.nextPart(id)), id);
  assert.equal(P.nextPart("stream"), "layers");
  assert.equal(P.nextPart("layers"), "layer");
  assert.equal(P.nextPart("layer"), "norm1");
  assert.equal(P.nextPart("norm1"), "attention");
});

const j = (inside) => ({ flow: { tokens: ["a", "b", "c", "d", "e"], layers: [{ layer: -1 }, { layer: 0 }, { layer: 1 }] }, slot: 1, dim: 16, vocab: 100, nLayers: 2, inside });
const tensor = (name, group, shape) => ({ name, group, shape, numel: shape.reduce((a, b) => a * b, 1) });

function weightsFor(d, ln) {
  const out = [tensor("model.embed_tokens.weight", "Embedding", [100, d])];
  for (let i = 0; i < 2; i++) {
    const g = `Layer ${i}`, p = `model.layers.${i}.`;
    out.push(tensor(p + "input_layernorm.weight", g, [d]), tensor(p + "post_attention_layernorm.weight", g, [d]));
    if (ln) out.push(tensor(p + "input_layernorm.bias", g, [d]), tensor(p + "post_attention_layernorm.bias", g, [d]));
    out.push(tensor(p + "self_attn.q_proj.weight", g, [d, d]), tensor(p + "mlp.up_proj.weight", g, [2 * d, d]));
  }
  return W.summarizeWeights(out);
}

for (const [kind, ln] of [["rmsnorm", false], ["layernorm", true]]) {
  test(`shapesForPart for ${kind} uses the model's own dimensions`, () => {
    for (const d of [16, 40]) {
      const arch = { d_model: d, n_heads: 4, n_kv_heads: 2, norm_kind: kind, n_layers: 2, vocab: 100 };
      const w = weightsFor(d, ln);
      const lw = W.weightsForLayer(w, 0);
      for (const id of T2) {
        const s = SH.shapesForPart(id, j(undefined), arch, w);
        assert.ok(s && s.rows.length && s.learned, id);
        assert.ok(s.rows.some((r) => r.shape.includes(String(d))), `${id} mentions d=${d}`);
        assert.ok(!/\b(576|1,?536)\b/.test(JSON.stringify(s)) || d === 576, id);
      }
      const n1 = SH.shapesForPart("norm1", j(undefined), arch, w);
      assert.ok(n1.learned.includes(lw.norm1.toLocaleString()));
      assert.equal(lw.norm1, ln ? 2 * d : d);
      assert.equal(n1.rows[1].label, ln ? "Gain & bias" : "Gain vector");
      assert.equal(n1.rows[1].shape, ln ? `2 × ${d}` : String(d));
      const n2 = SH.shapesForPart("norm2", j(undefined), arch, w);
      assert.ok(n2.learned.includes(lw.norm2.toLocaleString()));
      assert.ok(SH.shapesForPart("layer", j(undefined), arch, w).learned.includes(lw.total.toLocaleString()));
      assert.ok(SH.shapesForPart("layers", j(undefined), arch, w).learned.includes(w.layersTotal.toLocaleString()));
      for (const id of ["add1", "add2", "stream"]) assert.match(SH.shapesForPart(id, j(undefined), arch, w).learned, /None/);
    }
  });
}

test("learned counts show a loading state until weights arrive", () => {
  const arch = { d_model: 16, n_heads: 4, norm_kind: "rmsnorm" };
  assert.match(SH.shapesForPart("norm1", j(undefined), arch, null).learned, /Loading/);
});

test("contract: structure of the Ticket 2 screens", () => {
  for (const f of ["LayerPage.tsx", "NormPage.tsx", "AddStreamPage.tsx", "StreamPage.tsx", "AllLayersPage.tsx", "TransformerMap.tsx", "inside.css"]) {
    assert.ok(!/black box/i.test(read(f)), f);
  }
  assert.ok(!/(^|[\s,}])\.main\s*[{,]/m.test(read("inside.css")), "no bare .main rule");
  const map = read("TransformerMap.tsx");
  assert.ok(map.includes("fi-m-placeholder"));
  assert.ok(!/flow\.looks/.test(map), "map must not draw the looks average");
  const layer = read("LayerPage.tsx");
  assert.ok(layer.includes("Residual stream"));
  assert.ok(layer.includes("+ 0.0"));
  assert.ok(layer.includes("Switched off"));
  for (const k of ["pre", "mid", "post"]) assert.ok(layer.includes(`stream.${k}`) || layer.includes(`.${k}.top`) || layer.includes(`"${k}"`), k);
  for (const f of ["norm", "attention", "mlp"]) assert.ok(/norm/i.test(layer) && layer.toLowerCase().includes(f));
  assert.ok(layer.includes('data-testid="layer-formula"'));
  for (const id of ["stream", "add1", "add2", "attention", "norm1", "norm2", "mlp"]) assert.ok(layer.includes(`onOpen("${id}")`), `formula links to ${id}`);
  const stream = read("StreamPage.tsx");
  assert.ok(stream.includes("useDetail<NormsPayload>") && read("attnShared.tsx").includes("if (!on || j.locked) return"));
  assert.ok(stream.includes('"/norms"'));
  const all = read("AllLayersPage.tsx");
  assert.ok(/logit lens/i.test(all) && /Early readings/.test(all));
  const addp = read("AddStreamPage.tsx");
  assert.ok(/angle_deg|\.cos\b/.test(addp), "add page uses the computed angle");
});
