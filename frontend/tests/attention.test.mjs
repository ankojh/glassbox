import test, { after } from "node:test";
import assert from "node:assert/strict";
import { load, close } from "./load.mjs";

const P = await load("/src/flow/glass/parts.ts");
const M = await load("/src/flow/glass/MaskPage.tsx");
const A = await load("/src/flow/glass/attnShared.tsx");
const Q = await load("/src/flow/glass/QkvPage.tsx");
after(close);

const IN_ATTENTION = ["attention", "qkv", "position", "scores", "mask", "softmax", "sum", "heads", "map", "output"];
const OUTSIDE = ["transformer", "model", "layer", "norm1", "add1", "mlp", "widen", "sampling", "cache"];

test("isHeadScoped is true for attention and its steps only", () => {
  for (const id of IN_ATTENTION) assert.equal(P.isHeadScoped(id), true, id);
  for (const id of OUTSIDE) assert.equal(P.isHeadScoped(id), false, id);
});

test("a picked head survives the hash round trip, head 0 included", () => {
  for (const id of IN_ATTENTION) {
    for (const head of [0, 6, 12]) {
      const hash = P.partToHash(id, 13, head);
      assert.equal(P.headFromHash(hash), head, hash);
      assert.deepEqual(P.parseFlowHash(hash), { partId: id, layerNum: 13 });
    }
    assert.equal(P.headFromHash(P.partToHash(id, 13)), null);
    assert.equal(P.headFromHash(P.partToHash(id, 13, null)), null);
  }
  assert.equal(P.partToHash("scores", 13, 0), "#flow/layer-13/attention/scores?head=0");
});

test("parts outside attention carry no head", () => {
  for (const id of OUTSIDE) assert.doesNotMatch(P.partToHash(id, 3, 5), /head=/, id);
});

test("nonsense head values read as no head", () => {
  for (const q of ["", "?head=", "?head=x", "?head=-1", "?head=1.5", "?head=3a", "?ahead=3", "?head"]) {
    assert.equal(P.headFromHash(`#flow/layer-1/attention${q}`), null, q);
  }
  assert.equal(P.headFromHash("#flow/layer-1/attention?x=1&head=4&y=2"), 4);
});

test("whyBlocked: causal mask, hidden token, mask off", () => {
  const causal = { causal: true, window: null, hidden: [] };
  assert.equal(M.whyBlocked(causal, 0, 0), null);
  assert.equal(M.whyBlocked(causal, 3, 0), null);
  assert.equal(M.whyBlocked(causal, 2, 3), "later");
  const hid = { causal: true, window: null, hidden: [1] };
  assert.equal(M.whyBlocked(hid, 3, 1), "hidden");
  assert.equal(M.whyBlocked(hid, 0, 1), "later");
  assert.equal(M.whyBlocked(hid, 1, 1), null); // a token always reads itself
  const off = { causal: false, window: null, hidden: [2] };
  assert.equal(M.whyBlocked(off, 0, 3), null);
  assert.equal(M.whyBlocked(off, 0, 2), "hidden");
});

test("whyBlocked: sliding window counts places in the text", () => {
  const win = { causal: true, window: 3, hidden: [] };
  assert.equal(M.whyBlocked(win, 5, 3), null);
  assert.equal(M.whyBlocked(win, 5, 2), "window");
  assert.equal(M.whyBlocked(win, 2, 5), "later");
  assert.equal(M.whyBlocked({ ...win, causal: false }, 2, 5), "later");
  assert.equal(M.whyBlocked({ ...win, window: 1 }, 5, 4), "window");
  const at = (i) => [0, 1, 2, 10, 11][i];
  assert.equal(M.whyBlocked(win, 3, 2, at), "window");
  assert.equal(M.whyBlocked(win, 4, 3, at), null);
});

const s = (o) => ({ prev: 0, first: 0, self: 0, repeat: null, spread: 0, ...o });

test("headJob names a head only when a job is clear", () => {
  assert.equal(A.headJob(s({ prev: 0.6, self: 0.2 })), "prev");
  assert.equal(A.headJob(s({ self: 0.5 })), "self");
  assert.equal(A.headJob(s({ first: 0.9, prev: 0.1 })), "first");
  assert.equal(A.headJob(s({ repeat: 0.3, prev: 0.9 })), "repeat");
  assert.equal(A.headJob(s({ repeat: 0.29, prev: 0.9 })), "prev");
  assert.equal(A.headJob(s({ prev: 0.49, spread: 0.75 })), "spread");
  assert.equal(A.headJob(s({ prev: 0.49, spread: 0.74 })), null);
  assert.equal(A.headJob(s({})), null);
});

const key = (i, w) => ({ i, w, text: `t${i}`, position: i, allowed: true, dot: 0, score: 0, v_norm: 0, gives: 0 });
const places = (r) => r.rows.map((k) => k.i);

test("pickRows lists the words and the strongest token in reading order", () => {
  const keys = [key(0, 0.5), key(1, 0.1), key(2, 0.15), key(3, 0.25)];
  const r = A.pickRows(keys, [1, 2, 3], 8);
  assert.deepEqual(places(r), [0, 1, 2, 3]); // 0 is added because it is the strongest
  assert.equal(r.rest, 0);
  assert.equal(r.restW, 0);
  const cut = A.pickRows(keys, [1, 2, 3], 2);
  assert.deepEqual(places(cut), [0, 3]);
  assert.equal(cut.rest, 2);
  assert.ok(Math.abs(cut.restW - 0.25) < 1e-12);
  assert.deepEqual(keys.map((k) => k.i), [0, 1, 2, 3]); // input untouched
});

test("pickRows: no words, one token, empty list", () => {
  assert.deepEqual(places(A.pickRows([key(0, 0.4), key(1, 0.6)], [], 8)), [0, 1]);
  assert.deepEqual(places(A.pickRows([key(0, 1)], [0], 8)), [0]);
  assert.deepEqual(A.pickRows([], [], 8), { rows: [], rest: 0, restW: 0 });
});

test("topLook and shortShare", () => {
  assert.equal(A.topLook([]), undefined);
  assert.equal(A.topLook([key(0, 1)]).i, 0);
  assert.equal(A.topLook([key(0, 0.2), key(1, 0.7), key(2, 0.1)]).i, 1);
  assert.equal(A.shortShare(0), "0%");
  assert.equal(A.shortShare(0.004), "<1%");
  assert.equal(A.shortShare(0.005), "1%");
  assert.equal(A.shortShare(0.42), "42%");
  assert.equal(A.shortShare(1), "100%");
});

test("squareOf cuts the listed places out of a block", () => {
  const data = Array.from({ length: 16 }, (_, i) => i); // 4 x 4 starting at token 10
  const sq = A.squareOf(data, 10, 4, [11, 13]);
  assert.deepEqual([sq.at(0, 0), sq.at(0, 1), sq.at(1, 0), sq.at(1, 1)], [5, 7, 13, 15]);
  const second = A.squareOf([9, 9, 9, 9, 1, 2, 3, 4], 0, 2, [0, 1], 4); // second head in one buffer
  assert.deepEqual([second.at(0, 1), second.at(1, 0)], [2, 3]);
  assert.equal(A.squareOf([0.5], 7, 1, [7]).at(0, 0), 0.5);
  assert.deepEqual(A.squareOf([], 0, 0, []).places, []);
});

test("tableOf reads the right layer's table", () => {
  const t = (layer, which, cols, rows) => ({ name: `model.layers.${layer}.self_attn.${which}_proj.weight`, shape: [rows, cols], numel: rows * cols });
  const weights = { tensors: [t(21, "q", 8, 21), t(11, "q", 8, 11), t(1, "q", 8, 1), t(1, "k", 8, 2)] };
  for (const layer of [1, 11, 21]) assert.deepEqual(Q.tableOf(weights, layer, "q"), { from: 8, to: layer, count: 8 * layer });
  assert.deepEqual(Q.tableOf(weights, 1, "k"), { from: 8, to: 2, count: 16 });
  assert.equal(Q.tableOf({ tensors: weights.tensors.slice(0, 2) }, 1, "q"), null);
  assert.equal(Q.tableOf(weights, 1, "v"), null);
  assert.equal(Q.tableOf({ tensors: [] }, 0, "q"), null);
  assert.equal(Q.tableOf(null, 0, "q"), null);
});

test("the weighted sum names the token that gives most, not the one with the biggest share", () => {
  const key = (token, w, gives) => ({ token, w, gives });
  assert.equal(A.mostlyFrom([key("first", 0.16, 0.9), key("the", 0.76, 0.2)]).token, "first");
  assert.equal(A.mostlyFrom([key("a", 0.5, 0.4), key("b", 0.3, 0.4), key("c", 0.2, 0.2)]), undefined);
  assert.equal(A.mostlyFrom([key("a", 1, 0)]), undefined);
});

test("a share worked out on the page never contradicts the one the model used", () => {
  const near = A.sameShare(0.8587, 0.8583);
  assert.equal(near.agree, true);
  assert.equal(near.text(0.8587), near.sum);
  assert.equal(A.sameShare(0.5, 0.2).agree, false);
});

test("squareOf takes columns from another stretch than the rows", () => {
  const data = [1, 2, 3, 4, 5, 6]; // rows 40 and 41, columns 0 to 2
  const sq = A.squareOf(data, 40, 3, [40, 41], 0, [0, 1, 2], 0);
  assert.deepEqual([sq.at(0, 0), sq.at(1, 0), sq.at(1, 2)], [1, 4, 6]);
  assert.deepEqual([sq.places, sq.cols], [[40, 41], [0, 1, 2]]);
});

test("whyBlocked follows the rule the layer used, not only the order of the words", () => {
  const rule = (r) => ({ causal: true, window: null, hidden: [], ...r });
  assert.equal(M.whyBlocked(rule({}), 1, 3), "later");
  assert.equal(M.whyBlocked(rule({ causal: false }), 1, 3), null);
  assert.equal(M.whyBlocked(rule({ causal: false, hidden: [3] }), 1, 3), "hidden");
  // Custom positions: the window counts place numbers, while "later" still goes by the order in the text.
  const at = (i) => [0, 9, 2, 3][i];
  assert.equal(M.whyBlocked(rule({ window: 2 }), 2, 1, at), "ahead");
  assert.equal(M.whyBlocked(rule({ window: 2 }), 1, 0, at), "window");
  assert.equal(M.whyBlocked(rule({}), 2, 1, at), null);
  assert.equal(M.whyBlocked(rule({ window: 2 }), 1, 1, at), null);
});

test("the small mask follows hidden tokens and position numbers", async () => {
  const { maskCell } = await load("/src/flow/glass/AttentionPage.tsx");
  const d = { mask: { causal: false, hidden: [1], window: 2 }, query: { keys: [5, 4, 1, 4].map(position => ({ position })) } };
  assert.equal(maskCell(d, 0, 3), -1);
  assert.equal(maskCell(d, 3, 1), null);
  assert.equal(maskCell(d, 3, 2), null);
});
test("a rival outside the known chances has no number", async () => {
  const { rivalChance } = await load("/src/flow/glass/AllLayersPage.tsx");
  assert.equal(rivalChance(), "–");
  assert.notEqual(rivalChance(0), "–");
});

test("map blocks have a bounded history without losing the other details", () => {
  const cache = new Map([["/flow/out", {}]]);
  for (let i = 0; i < 30; i++) A.keepDetail(cache, "/attention\0" + i, i);
  assert.equal(cache.size, 13);
  assert.ok(cache.has("/flow/out"));
  assert.equal(cache.get("/attention\0" + 29), 29);
});

test("a row that is only rounded adds up to 100%, an edited one shows its real total", () => {
  assert.equal(A.shareTotal(0.9998), "100%");
  assert.equal(A.shareTotal(1.5), "150%");
  assert.equal(A.shareTotal(0.95), "95%");
});
