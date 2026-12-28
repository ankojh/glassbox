import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { close, load } from "./load.mjs";

let O, P, D;
before(async () => { O = await load("/src/flow/layerOrder.ts"); P = await load("/src/flow/glass/parts.ts"); D = await load("/src/flow/journey/data.ts"); });
after(close);

const rows = [-1, 0, 2, 0, 3].map((layer) => ({ layer }));

test("a layer that runs twice has two places", () => {
  assert.deepEqual([0, 1, 2, 3].map((s) => O.timeOf(rows, s)), [0, 0, 1, 0]);
  assert.equal(O.rowOf(rows, 0), 1);
  assert.equal(O.rowOf(rows, 0, 1), 3);
  assert.equal(O.rowOf(rows, 0, 5), 3, "fewer runs than asked for: the last one");
  assert.equal(O.rowOf(rows, 7), -1);
  assert.equal(O.rowOf(rows, -1), 0);
  assert.deepEqual([0, 1, 2, 3].map((s) => O.layerName(rows, s)), ["0", "2", "0, second time", "3"]);
});

test("links keep the time of a repeated layer, and only then", () => {
  assert.equal(P.partToHash("scores", 0, 3, null, null, 1), "#flow/layer-0-time-2/attention/scores?head=3");
  assert.equal(P.partToHash("scores", 0, null, null, null, 0), "#flow/layer-0/attention/scores");
  assert.deepEqual(P.parseFlowHash("#flow/layer-0-time-2/attention/scores"), { partId: "scores", layerNum: 0, time: 1 });
  assert.deepEqual(P.parseFlowHash("#flow/layer-0/attention/scores"), { partId: "scores", layerNum: 0 });
  assert.deepEqual(P.nearestLayerSlot(rows, 0, 1), { slot: 2, layer: 0 });
  assert.deepEqual(P.nearestLayerSlot(rows, 0), { slot: 0, layer: 0 });
  assert.equal(P.partLabel("layer", "0, second time"), "Layer 0, second time");
});

test("a skipped layer goes back exactly where it was", () => {
  const cut = (order, l) => order.filter((x) => x !== l);
  assert.deepEqual(O.putBack([0, 1], [2, 0, 2, 1], 2), [2, 0, 2, 1]);
  for (const order of [[0, 1, 2, 3], [3, 1, 0], [1, 1, 2, 1], [2, 0, 0, 2, 2, 1]]) {
    for (const l of new Set(order)) assert.deepEqual(O.putBack(cut(order, l), order, l), order, `${order} without ${l}`);
  }
  // Two layers skipped one after the other, then the first one put back: the second stays out.
  assert.deepEqual(O.putBack([0, 3], [0, 1, 2, 3], 1), [0, 1, 3]);
  // Unskipping puts a layer in its usual place without sorting the rest.
  assert.deepEqual(O.putBack([2, 0], [0, 1, 2], 1), [2, 0, 1]);
});

test("an answer belongs to the text on screen or to none", () => {
  const t = (...ids) => ids.map((id) => ({ id }));
  assert.equal(D.sameText(t(1, 2, 3), t(1, 2, 3)), true);
  assert.equal(D.sameText(t(1, 2), t(1, 2, 3)), false);
  assert.equal(D.sameText(t(1, 9, 3), t(1, 2, 3)), false);
  assert.equal(D.sameText([], []), true);
  assert.equal(D.sameText(t(1), undefined), false);
});

test("details are tied to their answer, layer and token", () => {
  const flow = {}, other = {};
  const got = { flow, slot: 4, data: { slot: 4, head: 2 } };
  assert.equal(D.detailFor(got, flow, 4), got.data);
  assert.equal(D.detailFor(got, other, 4), null, "another text");
  assert.equal(D.detailFor(got, flow, 5), null, "another layer");
  assert.equal(D.detailFor(null, flow, 4), null);
});

test("a reordered layer follows the same occurrence, or the nearest remaining place", () => {
  const moved = [-1, 2, 0, 3, 0].map(layer => ({ layer }));
  assert.equal(O.followSlot(moved, 0, 1, 2), 3);
  assert.equal(O.followSlot(moved.slice(0, 4), 0, 1, 2), 2);
  assert.equal(O.followSlot(moved.slice(0, 3), 3, 0, 3), 1);
});

test("heads only show places in this text", async () => {
  const { headPlaces } = await load("/src/flow/glass/HeadsPage.tsx");
  assert.deepEqual(headPlaces([5, -1], [0, 1], 1), [0]);
});

test("the page stays while a new head is on its way, and goes only when it failed", () => {
  const d = { head: 2 };
  assert.equal(D.visibleInside(d, true, false), d);
  assert.equal(D.visibleInside(d, true, true), null);
});
