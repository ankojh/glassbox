import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { close, load } from "./load.mjs";

let likelihoodPercent, pickPointAtX, shouldAutoUse, CHART_PAD;

before(async () => {
  ({ likelihoodPercent, pickPointAtX, shouldAutoUse, CHART_PAD } = await load("/src/scratch/scratch.ts"));
});
after(() => close());

test("likelihoodPercent converts held-out error via exp(-error)", () => {
  assert.equal(likelihoodPercent(1.21), "30%");
  assert.equal(likelihoodPercent(1.47), "23%");
  assert.equal(likelihoodPercent(5.55), "0.4%");
  assert.equal(likelihoodPercent(0), "100%");
  assert.equal(likelihoodPercent(Number.NaN), "—");
});

test("pickPointAtX selects the nearest recorded point along the chart", () => {
  const points = [
    { s: 0, rounds: 0, loss: 5.55, text: "a" },
    { s: 10, rounds: 200, loss: 1.9, text: "b" },
    { s: 25, rounds: 500, loss: 1.4, text: "c" },
    { s: 60, rounds: 1400, loss: 1.2, text: "d" },
  ];
  const W = 400;
  const span = W - CHART_PAD.left - CHART_PAD.right;
  const xFor = (s) => CHART_PAD.left + (s / 60) * span;

  assert.equal(pickPointAtX([], 100, W, 60), null);
  assert.equal(pickPointAtX(points, -50, W, 60)?.rounds, 0);
  assert.equal(pickPointAtX(points, xFor(12), W, 60)?.rounds, 200);
  assert.equal(pickPointAtX(points, xFor(23), W, 60)?.rounds, 500);
  assert.equal(pickPointAtX(points, W + 50, W, 60)?.rounds, 1400);
});

test("shouldAutoUse switches once per finished model and not again after going back", () => {
  const finished = (over = {}) => ({
    run_id: "r1",
    status: "finished",
    text: { id: "grimm", title: "Grimms’ fairy tales", letters: 515968 },
    size: { id: "medium", label: "Medium", params: 164480, layers: 4, width: 64, heads: 4, kv_heads: 2 },
    seconds_done: 60,
    seconds_total: 60,
    rounds: 1500,
    threads: 4,
    stopped_early: false,
    points: [],
    model_id: "built-m1",
    model_name: "Grimms fairy tales - Medium",
    used: false,
    used_model_id: null,
    error: null,
    ...over,
  });

  assert.equal(shouldAutoUse(null, new Set()), false);
  assert.equal(shouldAutoUse(finished({ status: "training", model_id: null }), new Set()), false);
  assert.equal(shouldAutoUse(finished({ status: "failed", model_id: "built-m1" }), new Set()), false);
  assert.equal(shouldAutoUse(finished(), new Set()), true);
  // Once switched (even if the user went back to SmolLM2 so it is no longer active), do not switch again.
  assert.equal(shouldAutoUse(finished(), new Set(["built-m1"])), false);
  assert.equal(shouldAutoUse(finished({ used: true, used_model_id: "built-m1" }), new Set()), false);
  // A new model from "Train 1 more minute" switches once again.
  assert.equal(shouldAutoUse(finished({ model_id: "built-m2", used: false }), new Set(["built-m1"])), true);
});
