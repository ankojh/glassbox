import test, { after } from "node:test";
import assert from "node:assert/strict";
import { load, close } from "./load.mjs";

after(close);

const C = await load("src/flow/walk/choose.tsx");
const O = await load("src/flow/glass/out.ts");
const S = await load("src/flow/samplerPreview.ts");

function makeFlow() {
  const ids = [1, 2, 3];
  const texts = [" The", " In", " A"];
  const values = [31.0, 28.0, 27.5];
  const max = Math.max(...values);
  const exps = values.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  // Leave a small tail mass outside the top 3 to exercise "another token".
  const scale = 0.96 / sum;
  const top = ids.map((id, i) => ({ id, text: texts[i], logit: values[i], p: exps[i] * scale }));
  return {
    version: { model_revision: "r1" },
    tokens: [{ i: 0, id: 10, text: "Hi", special: false, hidden: false }],
    pos: 0,
    top,
    logits: { ids, values, texts, tail_mass: 0.04, tail_count: 20, tail_bins: [[25.5, 20]] },
    layers: [{ layer: -1, guess: top[0], final_p: top[0].p }],
    final: { winner: top[0], before: 10, after: 10 },
  };
}

test("try-out draw picks within top tokens, returns 'another token' for tail, and does not mutate input", () => {
  const flow = makeFlow();
  const snap = JSON.stringify(flow);
  const first = C.drawFromTrial(flow, 1.0, 0.01, 5000);
  assert.equal(first.isOther, false);
  assert.equal(first.label, "The");
  const tail = C.drawFromTrial(flow, 1.0, 0.995, 5000);
  assert.equal(tail.isOther, true);
  assert.equal(tail.label, "another token");
  assert.equal(JSON.stringify(flow), snap);
});

test("try-out draw probabilities match direct temperature-scaled softmax", () => {
  const flow = makeFlow();
  const T = 0.7;
  const preview = S.computeSamplerPreview(flow, { ...O.OWN_CHANCES, temperature: T }, [], undefined, 5000);
  const res = C.drawFromTrial(flow, T, 0.1, 5000);
  assert.equal(res.rows.length, preview.rows.length);
  for (let i = 0; i < res.rows.length; i++) {
    assert.ok(Math.abs(res.rows[i].p - preview.rows[i].p) < 1e-12);
  }
  const vals = flow.logits.values;
  const scaled = vals.map((v) => v / T);
  const m = Math.max(...scaled);
  const ex = scaled.map((v) => Math.exp(v - m));
  const total = ex.reduce((a, b) => a + b, 0);
  // Ratio of first two probabilities matches exp((l0 - l1) / T) within tail tolerance.
  assert.ok(Math.abs(res.rows[0].p / res.rows[1].p - ex[0] / ex[1]) < 1e-6);
  void total;
});
