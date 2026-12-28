import test, { after } from "node:test";
import assert from "node:assert/strict";
import { load, close } from "./load.mjs";

const P = await load("/src/flow/glass/parts.ts");
const M = await load("/src/flow/glass/mlpShared.tsx");
after(close);

const IN_MLP = P.WALK_ORDER.filter((id) => P.isNeuronScoped(id));
const OUTSIDE = P.WALK_ORDER.filter((id) => !P.isNeuronScoped(id));

test("isNeuronScoped is true for the MLP and its steps only", () => {
  assert.ok(IN_MLP.includes("mlp") && IN_MLP.includes("widen") && IN_MLP.length === 5, IN_MLP.join());
  for (const id of ["transformer", "model", "layer", "attention", "scores", "norm2", "add2", "sampling"]) {
    assert.equal(P.isNeuronScoped(id), false, id);
  }
});

test("a picked neuron survives the hash round trip, neuron 0 included", () => {
  for (const id of IN_MLP) {
    for (const n of [0, 691, 2559]) {
      const hash = P.partToHash(id, 13, null, n);
      assert.equal(P.neuronFromHash(hash), n, hash);
      assert.deepEqual(P.parseFlowHash(hash), { partId: id, layerNum: 13 });
    }
    assert.equal(P.neuronFromHash(P.partToHash(id, 13)), null);
    assert.equal(P.neuronFromHash(P.partToHash(id, 13, null, null)), null);
  }
  assert.equal(P.partToHash("mlp", 13, null, 0), "#flow/layer-13/mlp?neuron=0");
  for (const id of OUTSIDE) assert.doesNotMatch(P.partToHash(id, 3, null, 5), /neuron=/, id);
});

test("a link never carries both a head and a neuron", () => {
  for (const id of P.WALK_ORDER) {
    const hash = P.partToHash(id, 2, 4, 7);
    assert.equal(P.headFromHash(hash) !== null && P.neuronFromHash(hash) !== null, false, hash);
    if (P.isNeuronScoped(id)) assert.equal(P.neuronFromHash(hash), 7, hash);
    if (P.isHeadScoped(id)) assert.equal(P.headFromHash(hash), 4, hash);
  }
});

test("nonsense neuron values read as no neuron", () => {
  for (const q of ["", "?neuron=", "?neuron=x", "?neuron=-1", "?neuron=1.5", "?neuron=3a", "?aneuron=3", "?neuron", "?head=3"]) {
    assert.equal(P.neuronFromHash(`#flow/layer-1/mlp${q}`), null, q);
  }
  assert.equal(P.neuronFromHash("#flow/layer-1/mlp?x=1&neuron=4&y=2"), 4);
});

/** A repeatable random stream, so a failure can be looked at again. */
function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

test("decimalsFor: the shown factors multiply to the shown result", () => {
  const rnd = random(4);
  const pick = () => (rnd() * 2 - 1) * 10 ** Math.floor(rnd() * 4 - 2);
  let longer = 0, checked = 0;
  for (let i = 0; i < 20000; i++) {
    const a = pick(), b = pick(), r = a * b;
    for (const places of [2, 4]) {
      const k = M.decimalsFor(a, b, r, places);
      assert.ok(k >= places && k <= 6, `${k}`);
      if (k === 6) continue; // the most that is ever written
      checked++;
      if (k > places) longer++;
      const shown = (Number(a.toFixed(k)) * Number(b.toFixed(k))).toFixed(places);
      assert.equal(shown, r.toFixed(places), `${a} × ${b} at ${k}`);
    }
  }
  assert.ok(checked > 30000 && longer > 100, `${checked} ${longer}`);
});

test("decimalsFor gives sizes a model really produces a sum that checks out", () => {
  const rnd = random(5);
  for (let i = 0; i < 20000; i++) {
    const a = (rnd() * 2 - 1) * 4, b = (rnd() * 2 - 1) * 4, r = a * b, places = M.placesFor(r);
    const k = M.decimalsFor(a, b, r, places);
    assert.equal((Number(a.toFixed(k)) * Number(b.toFixed(k))).toFixed(places), r.toFixed(places), `${a} × ${b} at ${k}`);
  }
});

test("decimalsFor adds decimals only when two are not enough", () => {
  assert.equal(M.decimalsFor(1.5, 2, 3), 2);
  assert.equal(M.decimalsFor(1.234, 5.678, 1.234 * 5.678) > 2, true);
});

test("placesFor and val", () => {
  assert.equal(M.placesFor(0), 2);
  assert.equal(M.placesFor(1.2), 2);
  assert.equal(M.placesFor(0.1), 2);
  assert.equal(M.placesFor(-0.1), 2);
  assert.equal(M.placesFor(0.0999), 4);
  assert.equal(M.placesFor(-0.003), 4);
  assert.equal(M.val(1.234), "1.23");
  assert.match(M.val(-1.234), /^[−-]1\.23$/);
  assert.match(M.val(-0.0123), /^[−-]0\.0123$/);
  // A negative that rounds to nothing is not written with a minus sign.
  assert.equal(M.val(-0.000001), "0.0000");
  assert.match(M.val(0), /^\+?0\.00$/);
});

test("nth and place", () => {
  const want = { 1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 11: "11th", 12: "12th", 13: "13th", 21: "21st", 22: "22nd", 23: "23rd", 101: "101st", 111: "111th", 112: "112th" };
  for (const [n, word] of Object.entries(want)) assert.equal(M.nth(Number(n)), word, n);
  assert.equal(M.nth(1001), `${(1001).toLocaleString()}st`);
  assert.equal(M.place(1), "the strongest");
  assert.equal(M.place(5), "the 5th strongest");
  assert.equal(M.place(2, "longest"), "the 2nd longest");
});

test("distinct drops repeats that differ only in a leading space, keeping order", () => {
  assert.deepEqual(M.distinct([" Paris", "Paris", " London", " Paris", "Rome"]), [" Paris", " London", "Rome"]);
  assert.deepEqual(M.distinct([]), []);
});

test("peaks keeps the furthest value of each stretch, sign included", () => {
  assert.deepEqual(M.peaks([1, -3, 2, 2, -1, 5, -6, 4], 4), [-3, 2, 5, -6]);
  assert.deepEqual(M.peaks([-2, 1], 10), [-2, 1]);
  assert.deepEqual(M.peaks([], 5), []);
  const rnd = random(6), data = Float32Array.from({ length: 2560 }, () => rnd() * 2 - 1);
  data[1234] = -9;
  const out = M.peaks(data, 96);
  assert.equal(out.length, 96);
  assert.ok(out.includes(-9));
  for (const v of out) assert.ok(data.includes(v));
});

test("curveOf draws the model's curve", () => {
  const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, `${a} != ${b}`);
  const xs = [-3, -1, 0, 0.5, 2];
  const known = {
    silu: [-0.14227761953, -0.26894142137, 0, 0.31122966561, 1.76159415596],
    gelu: [-0.0040496940949, -0.15865525393, 0, 0.34573123063, 1.95449973610],
    relu: [0, 0, 0, 0.5, 2],
  };
  for (const [name, want] of Object.entries(known)) {
    const curve = M.curveOf(name);
    xs.forEach((x, i) => near(curve.f(x), want[i]));
  }
  assert.equal(M.curveOf("silu").name, "SiLU");
  const other = M.curveOf("mystery");
  assert.equal(other.f, null);
  assert.equal(other.name, "mystery");
});
