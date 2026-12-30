import test, { after } from "node:test";
import assert from "node:assert/strict";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { load, close } from "./load.mjs";

const M = await load("/src/flow/walk/math.ts");
const A = await load("/src/flow/walk/attentionMath.ts");
const P = await load("/src/flow/walk/plan.ts");
const L = await load("/src/flow/walk/look.tsx");
const Q = await load("/src/flow/walk/qkv3d.tsx");
const C = await load("/src/flow/walk/cache3d.tsx");
const D = await load("/src/flow/walk/look3d.tsx");
const R = await load("/src/flow/walk/residual3d.tsx");
const T = await load("/src/flow/walk/think3d.tsx");
const { quizFor } = await load("/src/flow/walk/quizzes.ts");
after(close);

/* ---------------------------------------------------------------- math.ts: mapping and clamping */
test("groupVector keeps short vectors exactly and guards non-finite values", () => {
  const g = M.groupVector([1, -2, NaN, Infinity, 0], 48);
  assert.deepEqual(g.values, [1, -2, 0, 0, 0]);
  assert.equal(g.grouped, false);
  assert.equal(g.groupSize, 1);
  assert.deepEqual(g.ranges[4], [4, 5]);
  assert.deepEqual(M.groupVector([], 4).values, []);
  assert.equal(M.groupVector([1, 2, 3], 0).grouped, false); // a non-positive cap never divides by zero
});
test("groupVector averages contiguous buckets, preserves sign and reports exact ranges", () => {
  const src = Array.from({ length: 10 }, (_, i) => (i < 5 ? -1 : 1) * (i + 1));
  const g = M.groupVector(src, 4);
  assert.equal(g.grouped, true);
  assert.equal(g.groupSize, 3);
  assert.deepEqual(g.ranges, [[0, 3], [3, 6], [6, 9], [9, 10]]);
  assert.ok(g.values.length <= 4);
  assert.ok(g.values[0] < 0 && g.values[2] > 0, "negative and positive buckets stay apart");
  assert.equal(g.values[0], -2);
  assert.equal(g.sourceLength, 10);
  // every source index is covered exactly once
  const covered = g.ranges.flatMap(([a, b]) => Array.from({ length: b - a }, (_, k) => a + k));
  assert.deepEqual(covered, src.map((_, i) => i));
  // a bucket of only non-finite numbers becomes 0, not NaN
  assert.deepEqual(M.groupVector([NaN, NaN, NaN, NaN, 5, 5], 2).values, [0, 5]);
});
test("sharedAbsScale is symmetric, shared, never zero and ignores non-finite values", () => {
  assert.equal(M.sharedAbsScale([[1, -3], [2]]), 3);
  assert.equal(M.sharedAbsScale([[-5], [4]]), 5);
  assert.equal(M.sharedAbsScale([]), 1e-12);
  assert.equal(M.sharedAbsScale([[0, 0, -0]]), 1e-12);
  assert.equal(M.sharedAbsScale([[1e-15]]), 1e-12, "tiny values never produce a smaller divisor");
  assert.equal(M.sharedAbsScale([[NaN, Infinity, -Infinity, 2]]), 2);
  assert.equal(M.sharedAbsScale([[1e30, -1e30]]), 1e30);
  const s = M.sharedAbsScale([[0.5, -2]]);
  assert.ok(Math.abs(-2) / s <= 1 && Math.abs(0.5) / s <= 1, "bar heights stay within the clamp");
});
test("cameraBackoff only pulls back for narrow views and survives bad sizes", () => {
  assert.equal(M.cameraBackoff(1600, 800), 1);
  assert.ok(M.cameraBackoff(390, 600) > 1);
  assert.ok(M.cameraBackoff(0, 0) <= 1.45 / 0.4 + 1e-9);
  for (const [w, h] of [[NaN, NaN], [-5, 10], [100, 0], [Infinity, 5]]) {
    const v = M.cameraBackoff(w, h);
    assert.ok(Number.isFinite(v) && v >= 1, `${w}x${h}`);
  }
  assert.ok(M.cameraBackoff(300, 600) <= 1.45 / 0.4 + 1e-9, "extreme aspect is clamped");
});
test("fmtSigned uses a real minus, never -0 and keeps tiny values visible", () => {
  assert.equal(M.fmtSigned(-1.5), "−1.5");
  assert.equal(M.fmtSigned(1.5), "1.5");
  assert.equal(M.fmtSigned(0), "0");
  assert.equal(M.fmtSigned(-0), "0");
  assert.equal(M.fmtSigned(-0.00001), "−0.000010", "tiny negatives never collapse to 0");
  assert.equal(M.fmtSigned(0.00001), "0.000010");
  assert.notEqual(M.fmtSigned(1e-9), "0");
  assert.equal(M.fmtSigned(Infinity), "∞");
  assert.equal(M.fmtSigned(-Infinity), "−∞");
  assert.equal(M.fmtSigned(NaN), "—");
  assert.equal(M.fmtSigned(-2.34567, 1), "−2.3");
  for (const n of [-3, -0.4, 0.4, 3]) assert.ok(!M.fmtSigned(n).includes("-"));
});
test("decodeQuantizedShare maps bytes onto the range and refuses bad inputs", () => {
  assert.equal(M.decodeQuantizedShare(0, 0, 1), 0);
  assert.equal(M.decodeQuantizedShare(255, 0, 1), 1);
  assert.ok(Math.abs(M.decodeQuantizedShare(51, 0, 1) - 0.2) < 1e-9);
  assert.equal(M.decodeQuantizedShare(255, -1, 1), 1);
  assert.equal(M.decodeQuantizedShare(NaN, 0, 1), 0);
  assert.equal(M.decodeQuantizedShare(10, NaN, 1), 0);
  assert.equal(M.decodeQuantizedShare(10, 0, Infinity), 0);
});

/* ---------------------------------------------------------------- truncation */
test("boundedTokenCols always keeps pinned tokens and reports exactly what is left out", () => {
  assert.deepEqual(M.boundedTokenCols(4, [9], () => 0, 10), { cols: [0, 1, 2, 3], omitted: 0 });
  assert.deepEqual(M.boundedTokenCols(0, [], () => 0), { cols: [], omitted: 0 });
  const r = M.boundedTokenCols(100, [99, 0, 99, -1, 100, 500], (i) => (i === 50 ? 9 : 0), 5);
  assert.ok(r.cols.includes(99) && r.cols.includes(0), "the asking token is never dropped");
  assert.ok(r.cols.includes(50), "the strongest remaining token fills a slot");
  assert.equal(r.cols.length, 5);
  assert.equal(r.omitted, 95);
  assert.deepEqual(r.cols, [...r.cols].sort((a, b) => a - b), "text order");
  assert.equal(new Set(r.cols).size, r.cols.length, "no duplicates");
  // more pins than room: pins win, nothing else is added
  const crowded = M.boundedTokenCols(50, [1, 2, 3, 4, 5, 6], () => 1, 3);
  assert.deepEqual(crowded.cols, [1, 2, 3, 4, 5, 6]);
  assert.equal(crowded.omitted, 44);
  // ties go to the earlier token
  assert.deepEqual(M.boundedTokenCols(20, [], () => 1, 3).cols, [0, 1, 2]);
});
test("rowsOf keeps the asked piece and required pieces whatever the cap", () => {
  const words = Array.from({ length: 60 }, (_, i) => ({ label: `w${i}`, i }));
  const rows = P.rowsOf(59, words, (i) => (i === 7 ? 5 : 0), [30], 8);
  assert.ok(rows.includes(59) && rows.includes(30) && rows.includes(7));
  assert.ok(rows.length <= 8);
  assert.deepEqual(rows, [...rows].sort((a, b) => a - b));
  const few = P.rowsOf(2, words.slice(0, 3), () => 0, [], 10);
  assert.deepEqual(few, [0, 1, 2]);
});
test("selectHeadSlice keeps the previewed and the followed head within the cap", () => {
  const all = Array.from({ length: 32 }, (_, i) => i);
  assert.deepEqual(A.selectHeadSlice(all.slice(0, 4), 1, 2), { visible: [0, 1, 2, 3], hiddenCount: 0 });
  for (const [p, f] of [[0, 31], [31, 0], [15, 16], [20, 3], [5, 5], [31, 31], [0, 0]]) {
    const r = A.selectHeadSlice(all, p, f, 16);
    assert.equal(r.visible.length, 16, `${p},${f}`);
    assert.ok(r.visible.includes(p) && r.visible.includes(f), `${p},${f}`);
    assert.equal(r.hiddenCount, 16);
    assert.deepEqual(r.visible, [...r.visible].sort((a, b) => a - b));
  }
  // heads that do not exist fall back to the first slice instead of throwing
  assert.equal(A.selectHeadSlice(all, 99, -4, 16).visible.length, 16);
});
test("subsetShareSummary never re-normalises and counts omitted mass", () => {
  const s = A.subsetShareSummary([0.5, 0.25, 0.125, 0.125], [0, 1]);
  assert.equal(s.shownSum, 0.75);
  assert.equal(s.omittedSum, 0.25);
  assert.ok(s.isPartial && s.sumsToOne);
  assert.equal(s.omittedCount, 2);
  const none = A.subsetShareSummary([], []);
  assert.deepEqual([none.totalCount, none.isPartial, none.sumsToOne], [0, false, false]);
  const bad = A.subsetShareSummary([NaN, 1], [0, 1]);
  assert.equal(bad.shownSum, 1);
  assert.equal(A.subsetShareSummary([0.5, 0.5], [7]).omittedCount, 2, "out-of-range rows select nothing");
});

/* ---------------------------------------------------------------- attention math */
const key = (dot, score, allowed = true, extra = {}) => ({ dot, score, allowed, ...extra });
test("softmaxByScore is stable, masked keys get zero and shares sum to one", () => {
  const r = A.softmaxByScore([key(1, 1), key(2, 2), key(3, 3)]);
  assert.ok(Math.abs(r.shares.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  assert.ok(r.shares[2] > r.shares[1] && r.shares[1] > r.shares[0]);
  const huge = A.softmaxByScore([key(0, 1000), key(0, 1001), key(0, -1e9)]);
  assert.ok(huge.shares.every(Number.isFinite));
  assert.ok(Math.abs(huge.shares[0] + huge.shares[1] - 1) < 1e-9);
  const masked = A.softmaxByScore([key(5, 5, false), key(1, 1), key(1, 1)]);
  assert.equal(masked.shares[0], 0);
  assert.equal(masked.shares[1], 0.5);
  assert.equal(masked.allowedCount, 2);
  const rawMode = A.softmaxByScore([key(0, 10), key(5, 0)], true);
  assert.ok(rawMode.shares[1] > rawMode.shares[0], "raw mode reads dots, not scores");
  const none = A.softmaxByScore([key(1, 1, false), key(1, 1, false)]);
  assert.deepEqual([none.allBlocked, none.shares, none.total], [true, [0, 0], 0]);
  assert.equal(A.softmaxByScore([]).allBlocked, true);
  const nan = A.softmaxByScore([key(NaN, NaN), key(1, 1)]);
  assert.deepEqual(nan.shares, [0, 1], "a non-finite score is treated as blocked");
  const neg = A.softmaxByScore([key(-3, -3), key(-1, -1)]);
  assert.ok(neg.shares[1] > neg.shares[0] && neg.shares[0] > 0, "negative scores still order correctly");
});
test("scoreScaleStats shares one scale across dots and scores and counts blocked/zero rows", () => {
  const keys = [key(-4, -2), key(1, 0.5), key(0, 0), key(9, 9, false)];
  const s = A.scoreScaleStats(keys, [0, 1, 2, 3]);
  assert.equal(s.sharedScale, 9);
  assert.equal(s.hasNegative, true);
  assert.equal(s.blockedShown, 1);
  assert.equal(s.zeroShown, 1);
  assert.equal(A.scoreScaleStats(keys, [1]).sharedScale, 1);
  assert.equal(A.scoreScaleStats(keys, [99, -1]).sharedScale, 1e-12, "out-of-range rows are ignored");
  assert.equal(A.scoreScaleStats([key(0, 0)], [0], true).zeroShown, 1);
  assert.equal(A.scoreScaleStats([key(Infinity, NaN)], [0]).sharedScale, 1e-12);
});
test("mask cell and row summaries count every token, not only the shown ones", () => {
  const rule = { causal: true, window: null, hidden: [1] };
  assert.equal(A.maskCellState(rule, 3, 3, (i) => i), "open", "a token can always read itself");
  assert.equal(A.maskCellState(rule, 1, 3, (i) => i), "later");
  assert.equal(A.maskCellState(rule, 3, 1, (i) => i), "hidden");
  assert.equal(A.maskCellState(rule, 3, 2, (i) => i, 3, [{ allowed: true, w: 0 }, {}, { allowed: true, w: 0 }, {}]), "open-zero");
  assert.equal(A.maskCellState(rule, 2, 0, (i) => i, 3, [{ allowed: true, w: 0 }]), "open", "zero is only known for the measured row");
  const s = A.maskRowSummary(rule, 3, 6, (i) => i);
  assert.deepEqual(s.byReason, { later: 2, hidden: 1, window: 0, ahead: 0 });
  assert.equal(s.allowed, 3);
  assert.equal(s.blocked, 3);
  assert.equal(s.allowed + s.blocked, s.total);
  assert.equal(s.measuredZeroCount, null);
  const w = A.maskRowSummary({ causal: true, window: 2, hidden: [] }, 5, 6, (i) => i);
  assert.equal(w.byReason.window, 4);
  assert.equal(w.allowed, 2);
  const off = A.maskRowSummary({ causal: false, window: null, hidden: [] }, 0, 4, (i) => i);
  assert.equal(off.allowed, 4);
  assert.equal(A.maskRowSummary(rule, 0, 0, (i) => i).total, 0);
});

const b64 = (bytes) => Buffer.from(bytes).toString("base64");
test("decodeEncArray reads u8 ranges and f32, and refuses broken payloads", () => {
  assert.equal(A.decodeEncArray(null), null);
  assert.equal(A.decodeEncArray({ b64: "" }), null);
  const u8 = A.decodeEncArray({ b64: b64([0, 255, 51]), dtype: "u8", lo: -1, hi: 1 });
  assert.deepEqual([...u8].map((x) => +x.toFixed(4)), [-1, 1, -0.6]);
  const f = new Float32Array([1.5, -2]);
  assert.deepEqual([...A.decodeEncArray({ b64: b64(new Uint8Array(f.buffer)), dtype: "f32" })], [1.5, -2]);
  assert.equal(A.decodeEncArray({ b64: b64([1, 2, 3]), dtype: "f32" }), null, "length not a multiple of 4");
  const dflt = A.decodeEncArray({ b64: b64([255]), dtype: "u8", lo: NaN, hi: NaN });
  assert.equal(dflt[0], 1, "bad range falls back to 0..1");
});
test("buildHeadsMatrix reports gaps as null, keeps exact winners and never invents zeros", () => {
  const heads = [
    { head: 0, kv_head: 0, top: { i: 3, text: "d", w: 0.9 }, self_w: 0.1 },
    { head: 1, kv_head: 0, top: { i: 0, text: "a", w: 0.6 }, self_w: 0.2 },
  ];
  const enc = { b64: b64([255, 0, 0, 51, 0, 255, 0, 0]), dtype: "u8", lo: 0, hi: 1, shape: [2, 4] };
  const m = A.buildHeadsMatrix(heads, enc, 4, [0, 3]);
  assert.equal(m.hasDecoded, true);
  assert.equal(m.quantized, true);
  assert.equal(m.isPartial, true);
  assert.equal(m.omittedCols, 2);
  assert.equal(m.rows[0].values[0], 1);
  assert.ok(Math.abs(m.rows[0].values[1] - 0.2) < 1e-6);
  assert.equal(m.rows[0].winnerOutsideRows, false);
  assert.equal(m.rows[1].winnerOutsideRows, false);
  assert.equal(m.rows[1].top.i, 0);
  assert.equal(m.singleHead, false);
  // missing payload: nulls, not zeros
  const none = A.buildHeadsMatrix(heads, null, 4, [0, 1]);
  assert.equal(none.hasDecoded, false);
  assert.ok(none.anyMissing);
  assert.deepEqual(none.rows[0].values, [null, null]);
  assert.equal(none.rows[0].shownApproxSum, null);
  assert.equal(none.maxVisible, 0.05);
  // wrong shape is rejected instead of misread
  assert.equal(A.buildHeadsMatrix(heads, { ...enc, shape: [2, 5] }, 4, [0]).hasDecoded, false);
  // an out-of-range displayed column is a gap
  assert.deepEqual(A.buildHeadsMatrix(heads, enc, 4, [0, 9]).rows[0].values, [1, null]);
  assert.equal(A.buildHeadsMatrix([heads[0]], enc, 4, [0]).singleHead, true);
  assert.equal(A.buildHeadsMatrix(heads, enc, 4, [0]).rows[0].winnerOutsideRows, true);
});
test("buildTakeSteps lays the arrows tip to tail and keeps the grouped rest", () => {
  const keys = [{ w: 0.5, v_norm: 2, gives: 1 }, { w: 0.25, v_norm: 4, gives: 1 }, { w: 0.25, v_norm: 1, gives: 0.25 }];
  const steps = A.buildTakeSteps(keys, null, [0, 1], [[1, 0, 0], [0, -2, 0], [0, 0, 3]]);
  assert.equal(steps[0].kind, "token");
  assert.deepEqual(steps[1].start, [1, 0, 0]);
  assert.deepEqual(steps[1].end, [1, -2, 0], "a negative component stays negative");
  assert.equal(steps[0].weight, 0.5);
  const last = steps[steps.length - 1];
  assert.equal(last.kind, "rest");
  assert.deepEqual(last.end, [1, -2, 3]);
  assert.equal(last.restCount, 1);
  assert.deepEqual(A.buildTakeSteps([], null, [], []), []);
});

/* ---------------------------------------------------------------- sampler stage alignment */
test("alignCandidatesAcrossStages keeps absence as null, honours pins and caps", () => {
  const stages = [
    { stage: "raw", label: "Raw", alive: 5, top: [{ id: 1, text: "a", p: 0.5 }, { id: 2, text: "b", p: 0.3 }, { id: 3, text: "c", p: 0.2 }] },
    { stage: "top_k", label: "Top k", alive: 2, top: [{ id: 1, text: "a", p: 0.6 }, { id: 4, text: "d", p: 0.4 }] },
  ];
  const r = M.alignCandidatesAcrossStages(stages, 3);
  assert.deepEqual(r.candidates.map((c) => c.id), [1, 2, 3]);
  assert.equal(r.omittedCount, 1);
  assert.deepEqual(r.stages[1].values, [0.6, null, null], "not in a stage's list is null, never 0");
  assert.deepEqual(r.stages.map((s) => s.stage), ["raw", "top_k"], "stage order is preserved");
  const pinned = M.alignCandidatesAcrossStages(stages, 2, [4, 99, 4]);
  assert.deepEqual(pinned.candidates.map((c) => c.id), [4, 1], "a pinned winner leads; unknown pins are ignored");
  assert.deepEqual(M.alignCandidatesAcrossStages([], 6), { candidates: [], stages: [], omittedCount: 0 });
  assert.equal(M.alignCandidatesAcrossStages(stages, 0).candidates.length, 0);
});

/* ---------------------------------------------------------------- RoPE / signed values */
const rope = (speeds, keys) => ({ rope: { enabled: true, speeds }, query: { keys } });
test("unrotate undoes the turn, is length-preserving and leaves other models alone", () => {
  const speeds = [1, 0.5];
  const pos = 3;
  const d = rope(speeds, [{ position: 0 }, { position: 0 }, { position: 0 }, { position: pos }]);
  const orig = [1, -2, 0.5, 4];
  const half = 2;
  // apply the forward turn the model would apply
  const turned = orig.slice();
  speeds.forEach((s, j) => {
    const a = pos * s, c = Math.cos(a), si = Math.sin(a);
    turned[j] = orig[j] * c - orig[j + half] * si;
    turned[j + half] = orig[j + half] * c + orig[j] * si;
  });
  const back = Q.unrotate(turned, d, 3);
  back.forEach((v, k) => assert.ok(Math.abs(v - orig[k]) < 1e-9, `component ${k}`));
  assert.deepEqual(turned.length, back.length);
  assert.notStrictEqual(Q.unrotate(turned, d, 3), turned, "copy, not the same array");
  // preserves vector magnitude
  const norm = (v) => Math.hypot(...v);
  assert.ok(Math.abs(norm(back) - norm(turned)) < 1e-9);
  // position 0 is identity
  assert.deepEqual(Q.unrotate(orig, d, 0), orig);
  // no rope / learned places / missing key → unchanged
  assert.strictEqual(Q.unrotate(orig, { rope: { enabled: false, speeds }, query: { keys: [{ position: 3 }] } }, 0), orig);
  assert.strictEqual(Q.unrotate(orig, { rope: { enabled: true, speeds: null }, query: { keys: [{ position: 3 }] } }, 0), orig);
  assert.strictEqual(Q.unrotate(orig, d, 99), orig);
  assert.strictEqual(Q.unrotate(orig, d, -1), orig);
});
test("flowScopeKey changes with every input a picture depends on", () => {
  const W = (o = {}) => ({
    j: { flow: { tokens: [{ id: 1 }, { id: 2 }], version: { model_revision: "r1" } } },
    opened: { slot: 2, head: 1 }, pos: 1, sel: 0, ...o,
  });
  const base = Q.flowScopeKey(W());
  assert.equal(base, Q.flowScopeKey(W()));
  const variants = [
    W({ opened: { slot: 3, head: 1 } }), W({ opened: { slot: 2, head: 0 } }), W({ pos: 0 }), W({ sel: 1 }),
    W({ j: { flow: { tokens: [{ id: 1 }, { id: 3 }], version: { model_revision: "r1" } } } }),
    W({ j: { flow: { tokens: [{ id: 1 }, { id: 2 }, { id: 3 }], version: { model_revision: "r1" } } } }),
    W({ j: { flow: { tokens: [{ id: 1 }, { id: 2 }], version: { model_revision: "r2" } } } }),
  ];
  for (const v of variants) assert.notEqual(Q.flowScopeKey(v), base);
  assert.equal(Q.flowScopeKey(W({ sel: 5 }), false), Q.flowScopeKey(W({ sel: 0 }), false), "selection-free key ignores sel");
  assert.notEqual(Q.flowScopeKey(W({ sel: 5 }), true), Q.flowScopeKey(W({ sel: 0 }), true));
  assert.ok(Q.flowScopeKey(W({ j: { flow: { tokens: [], version: { model_revision: "r" } } } })).startsWith("r::"));
});

/* ---------------------------------------------------------------- cache helpers */
test("classifyCacheSlot separates preview-only states from reusable ones", () => {
  assert.deepEqual(C.classifyCacheSlot({}), { primary: "reusable", flags: [], reusable: true, label: "Reusable" });
  const g = C.classifyCacheSlot({ ghost: true, stale: true });
  assert.equal(g.primary, "ghost");
  assert.deepEqual(g.flags, ["ghost", "stale"]);
  assert.equal(g.reusable, false);
  assert.equal(g.label, "Ghost · Stale");
  assert.equal(C.classifyCacheSlot({ hidden: true }).reusable, true, "hidden alone does not make a cache entry unusable");
  assert.equal(C.classifyCacheSlot({ hidden: true }).primary, "hidden");
  for (const f of ["ghost", "disabled", "stale", "edited"]) assert.equal(C.classifyCacheSlot({ [f]: true }).reusable, false, f);
});
test("decodeCacheNorms validates the shape and returns null for gaps", () => {
  const k = { shape: [2, 2, 3], data: Array.from({ length: 12 }, (_, i) => i) };
  const v = { shape: [2, 2, 3], data: Array.from({ length: 12 }, (_, i) => -i) };
  const d = C.decodeCacheNorms(k, v);
  assert.equal(d.kAt(1, 0, 2), 8);
  assert.equal(d.vAt(1, 0, 2), -8);
  for (const [l, h, s] of [[-1, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 3]]) assert.equal(d.kAt(l, h, s), null);
  assert.equal(C.decodeCacheNorms(null, v), null);
  assert.equal(C.decodeCacheNorms(k, { ...v, shape: [2, 2, 4] }), null);
  assert.equal(C.decodeCacheNorms({ shape: [2, 2], data: [] }, v), null);
  assert.equal(C.decodeCacheNorms({ shape: [0, 2, 3], data: [] }, { shape: [0, 2, 3], data: [] }), null);
  assert.equal(C.decodeCacheNorms({ ...k, data: [1, 2] }, v), null, "short data");
  assert.equal(C.decodeCacheNorms({ shape: [1, 1, 1], data: [NaN] }, { shape: [1, 1, 1], data: [1] }).kAt(0, 0, 0), null);
});
test("layerSlotInfos labels reordered, repeated and removed layers from the plan", () => {
  assert.deepEqual(C.layerSlotInfos(2, {}).map((x) => x.label), ["Layer 0", "Layer 1"]);
  const swapped = C.layerSlotInfos(2, { order: [1, 0] });
  assert.equal(swapped[0].label, "Slot 0 → Layer 1");
  assert.ok(swapped.every((x) => x.moved));
  const repeat = C.layerSlotInfos(3, { order: [0, 0, 1] });
  assert.equal(repeat[1].occurrence, 1);
  assert.equal(repeat[1].label, "Slot 1 → Layer 0 (run 2)");
  assert.equal(repeat[1].shortLabel, "Slot 1 → Layer 0 ×2");
  assert.equal(repeat[0].moved, false);
  // a stale order with the wrong length is ignored, not misapplied
  assert.deepEqual(C.layerSlotInfos(3, { order: [2, 1] }).map((x) => x.source), [0, 1, 2]);
  const plan = C.layerSlotInfos(2, { scope: { graph_plan: [{ source: 1, occurrence: 0 }, { source: 1, occurrence: 1 }] } });
  assert.deepEqual(plan.map((x) => x.source), [1, 1]);
  assert.equal(plan[1].occurrence, 1);
  assert.deepEqual(C.layerSlotInfos(0, {}), []);
});
test("kvSetInfos groups query heads by the real mapping, then by ratio, then falls back", () => {
  const W = (heads, n) => ({ ins: heads ? { heads } : null, j: { model: { heads: n } } });
  const h = (head, kv_head) => ({ head, kv_head });
  const real = C.kvSetInfos(2, W([h(0, 0), h(1, 0), h(2, 1), h(3, 1)], 4));
  assert.deepEqual(real.map((x) => x.queryHeads), [[0, 1], [2, 3]]);
  assert.equal(real[0].source, "heads");
  assert.equal(real[0].label, "KV 0 · Q 0, 1");
  assert.equal(C.kvSetInfos(1, W([h(0, 0), h(1, 0), h(2, 0), h(3, 0)], 4))[0].label, "KV 0 · Q 0–3");
  assert.equal(C.kvSetInfos(1, W([h(0, 0), h(2, 0), h(5, 0)], 6))[0].label, "KV 0 · Q 0,2,5");
  assert.equal(C.kvSetInfos(2, W([h(0, 0), h(1, 7)], 2))[1].label, "KV 1 · no Q heads", "out-of-range kv_head is ignored");
  const ratio = C.kvSetInfos(2, W(null, 4));
  assert.equal(ratio[0].source, "ratio");
  assert.deepEqual(ratio.map((x) => x.queryHeads), [[0, 1], [2, 3]]);
  assert.equal(C.kvSetInfos(3, W(null, 0))[2].source, "none");
  assert.deepEqual(C.kvSetInfos(0, W(null, 4)), []);
  assert.equal(C.kvSetInfos(1, W([], 4))[0].source, "ratio", "an empty head list falls back");
});
test("findMissingTokens and resolveActiveKvSet recover after the data changes", () => {
  const ctx = [{ i: 0, text: "a" }, { i: 1, text: "b" }, { i: 2, text: "c" }];
  const slot = (c, extra = {}) => ({ slot: c, text: "", ctx: c, ...extra });
  assert.deepEqual(C.findMissingTokens(ctx, [slot(0), slot(2)]).map((t) => t.i), [1]);
  assert.deepEqual(C.findMissingTokens(ctx, [slot(0, { ghost: true })]).map((t) => t.i), [0, 1, 2], "a ghost slot is not a present token");
  assert.deepEqual(C.findMissingTokens(ctx, [{ slot: 0, text: "", ctx: null }]).length, 3);
  assert.deepEqual(C.findMissingTokens([], [slot(0)]), []);
  assert.deepEqual(C.findMissingTokens(ctx, [slot(9)]).length, 3, "a slot for a token that is gone covers nothing");

  const W = (heads, head, n = 8) => ({ ins: heads ? { heads } : null, opened: { head }, j: { model: { heads: n } } });
  assert.equal(C.resolveActiveKvSet(W([{ head: 5, kv_head: 1 }], 5), 2), 1);
  assert.equal(C.resolveActiveKvSet(W([{ head: 5, kv_head: 9 }], 5), 2), 1, "bad mapping falls back to the ratio, clamped");
  assert.equal(C.resolveActiveKvSet(W(null, 7), 2), 1);
  assert.equal(C.resolveActiveKvSet(W(null, 0), 2), 0);
  assert.equal(C.resolveActiveKvSet(W(null, 99), 2), 1, "a head that no longer exists clamps to the last set");
  assert.equal(C.resolveActiveKvSet(W(null, -3), 2), 0);
  assert.equal(C.resolveActiveKvSet(W(null, 1, 0), 2), 0);
  assert.equal(C.resolveActiveKvSet(W(null, 1), 0), 0);
});

/* ---------------------------------------------------------------- residual helpers */
test("checkSampleEquality tolerates rounding but not a wrong sum, nor non-finite values", () => {
  const ok = R.checkSampleEquality([[1, 2, 3], [-1, -1, -2], [1e6, 1, 1e6 + 1]]);
  assert.equal(ok.allMatch, true);
  const bad = R.checkSampleEquality([[1, 2, 3], [1, 2, 4], [NaN, 1, 1]]);
  assert.deepEqual(bad.mismatches, [false, true, true]);
  assert.equal(bad.allMatch, false);
  assert.equal(R.checkSampleEquality([[1, 1, Infinity]]).allMatch, false);
  assert.equal(R.checkSampleEquality([]).allMatch, true);
  assert.equal(R.checkSampleEquality([[-2, 1, -1]]).allMatch, true, "signs are kept");
});
test("formatAngleBetween describes direction without hiding missing data", () => {
  for (const [c, a] of [[null, 10], [0.5, null], [undefined, undefined], [NaN, 5], [0.1, Infinity]]) {
    assert.equal(R.formatAngleBetween(c, a).hasAngle, false);
  }
  assert.ok(R.formatAngleBetween(1, 0).summary.includes("mostly the same way"));
  assert.ok(R.formatAngleBetween(-1, 180).summary.includes("opposite"));
  assert.ok(R.formatAngleBetween(0, 90).summary.includes("straight sideways"));
  assert.equal(R.formatAngleBetween(-0.5, 120).label, "120.0° (cos −0.5)");
  assert.ok(!R.formatAngleBetween(-0.5, 120).label.includes("-"));
});
test("stop labels stay unambiguous for default, reordered and single-layer models", () => {
  const dflt = [0, 0, 1, 2].map((layer) => ({ layer })); // index 0 is the embedding stop
  assert.equal(R.stopLabel(dflt, 0), "Embedding");
  assert.equal(R.stopLabel(dflt, 99).endsWith("(last)"), true, "an index past the end clamps to the last stop");
  assert.equal(R.stopLabel(dflt, -4), "Embedding");
  assert.equal(R.shortStopLabel(dflt, 0), "Embed");
  assert.equal(R.stopLabel([{ layer: 0 }], 3), R.stopLabel([{ layer: 0 }], 3));
  assert.equal(R.isCustomLayerOrder([{ layer: 0 }, { layer: 0 }, { layer: 1 }]), false);
  assert.equal(R.isCustomLayerOrder([{ layer: 0 }, { layer: 1 }, { layer: 0 }]), true);
  assert.equal(R.isCustomLayerOrder([]), false);
  assert.equal(R.isCustomLayerOrder([{ layer: 0 }]), false);
});

/* ---------------------------------------------------------------- MLP: signed fields and selection */
const encF32 = (arr) => {
  const f = new Float32Array(arr);
  return { b64: Buffer.from(new Uint8Array(f.buffer)).toString("base64"), dtype: "f32", shape: [arr.length] };
};
const mlp = (over = {}) => ({
  kind: "gated", width: 4, activation: "silu", peak: 2,
  into: encF32([-3, 1, 0, 2]), acts: encF32([-0.1, 0.7, 0, 1.9]), content: encF32([1, -1, 1, 1]),
  top: [{ n: 3, gate: 2, up: 1, act: 1.9, opened: 1.9, size: 1, toward: 1, words: [] }],
  writers: [{ n: 1, gate: 1, up: -1, act: 0.7, opened: 0.7, size: 1, toward: -1 }],
  neuron: { n: 3, gate: 2, up: 1, act: 1.9, opened: 1.9, size: 1, toward: 1, towards: ["x"], away: ["y"], rank: 1, size_rank: 2 },
  ...over,
});
test("decodeMlp builds one symmetric scale across signed arrays and flags all-zero data", () => {
  assert.equal(T.decodeMlp(null), null);
  const d = T.decodeMlp(mlp());
  assert.equal(d.fieldScale, 3, "the negative gate sets the shared ceiling");
  assert.equal(d.hasAnyNonZero, true);
  assert.ok(d.into[0] < 0 && d.into[3] > 0, "signs survive decoding");
  const zero = T.decodeMlp(mlp({ into: encF32([0, 0, 0, 0]), acts: encF32([0, 0, 0, 0]), content: encF32([0, 0, 0, 0]) }));
  assert.equal(zero.hasAnyNonZero, false);
  assert.equal(zero.fieldScale, 1e-12, "an all-zero field never divides by zero");
  const plain = T.decodeMlp(mlp({ kind: "plain" }));
  assert.equal(plain.content, null, "a non-gated MLP has no content field");
  assert.equal(T.decodeMlp(mlp({ kind: "plain", into: encF32([1e-14, 0, 0, 0]), acts: encF32([0, 0, 0, 0]) })).hasAnyNonZero, false);
});
test("resolveNeuron never attaches the detailed breakdown to a different neuron", () => {
  const m = mlp();
  const dec = T.decodeMlp(m);
  const detailed = T.resolveNeuron(m, dec, 3);
  assert.equal(detailed.isDetailed, true);
  assert.deepEqual(detailed.words, ["x"]);
  const other = T.resolveNeuron(m, dec, 0);
  assert.equal(other.isDetailed, false);
  assert.equal(other.words, null);
  assert.equal(other.away, null);
  assert.equal(other.rank, null);
  assert.equal(other.gate, -3);
  assert.equal(other.isNegAct, true);
  assert.equal(other.isTop, false);
  assert.equal(T.resolveNeuron(m, dec, 2).isZeroAct, true);
  assert.equal(T.resolveNeuron(m, dec, 1).isWriter, true);
  // a selection left over from a wider layer falls back to the top neuron
  for (const stale of [4, 99, -1, 1.5, NaN, null]) assert.equal(T.resolveNeuron(m, dec, stale).n, 3, String(stale));
  // no decoded arrays: values come from real rows only, never invented
  const noDec = T.resolveNeuron(m, null, 1);
  assert.equal(noDec.gate, 1);
  assert.equal(noDec.up, -1);
  assert.equal(T.resolveNeuron(m, null, 0).gate, null);
  assert.equal(T.resolveNeuron(m, null, 0).act, null);
  assert.equal(T.resolveNeuron(m, null, 0).productOk, null);
  assert.equal(T.resolveNeuron(mlp({ kind: "plain" }), T.decodeMlp(mlp({ kind: "plain" })), 3).up, null);
});

/* ---------------------------------------------------------------- plan.ts: every conditional step */
const FULL = {
  attention: true, chat: true, several: true, rope: true, learnedPlaces: true,
  norm: true, causal: true, neurons: true, below: true, above: true, heads: true,
};
const ids = (h) => P.stepsFor(h).map((s) => s.id);
const conditional = P.STEPS.filter((s) => s.when).map((s) => s.id);
test("the plan has 47 unique step ids and every step has a chapter", () => {
  assert.equal(P.STEPS.length, 47);
  assert.equal(new Set(P.STEPS.map((s) => s.id)).size, 47);
  const chapters = new Set(P.CHAPTERS.map((c) => c.id));
  for (const s of P.STEPS) assert.ok(chapters.has(s.ch), s.id);
});
const gates = {
  chat: ["speakers"], several: ["needed", "equal", "alike", "reach"], rope: ["position"], learnedPlaces: ["places"],
  norm: ["level"], causal: ["mask"], neurons: ["widen", "bend", "answers"], heads: ["heads"],
};
for (const [flag, expected] of Object.entries(gates)) {
  test(`switching ${flag} off removes exactly its steps and nothing else`, () => {
    const off = ids({ ...FULL, [flag]: false });
    const all = ids(FULL);
    assert.deepEqual(all.filter((x) => !off.includes(x)), expected);
    assert.deepEqual(off, all.filter((x) => !expected.includes(x)), "order of the rest is untouched");
  });
}
test("below/above gate the layer chapter, and attention gates four chapters", () => {
  assert.ok(ids(FULL).includes("why-more") && ids(FULL).includes("the-rest"));
  const noAbove = ids({ ...FULL, above: false });
  assert.ok(noAbove.includes("why-more") && !noAbove.includes("the-rest"));
  const noBelow = ids({ ...FULL, below: false });
  assert.ok(noBelow.includes("why-more") && noBelow.includes("the-rest"));
  const single = ids({ ...FULL, below: false, above: false });
  assert.ok(!single.includes("why-more") && !single.includes("the-rest"));
  assert.ok(single.includes("whole-way"), "whole-way depends on attention, not on neighbours");
  const none = P.stepsFor({ ...FULL, attention: false });
  assert.deepEqual([...new Set(none.map((s) => s.ch))], ["job", "numbers", "choose", "again"]);
  assert.ok(!none.some((s) => ["query", "think", "up-to-here", "whole-way"].includes(s.id)));
  assert.ok(!ids({ ...FULL, attention: false, above: true }).includes("the-rest"));
});
test("every combination of flags yields an ordered, unique, non-empty walk that always ends on the recap", () => {
  const keys = Object.keys(FULL);
  const order = P.STEPS.map((s) => s.id);
  for (let mask = 0; mask < 1 << keys.length; mask++) {
    const h = Object.fromEntries(keys.map((k, b) => [k, !!(mask >> b & 1)]));
    const got = ids(h);
    assert.ok(got.length >= 10, `mask ${mask}`);
    assert.equal(got[0], "job");
    assert.equal(got[got.length - 1], "recap");
    assert.equal(new Set(got).size, got.length);
    assert.deepEqual(got, order.filter((x) => got.includes(x)), "plan order");
    // placeIn never lands outside the list, whichever step was remembered
    const steps = P.stepsFor(h);
    for (const id of order) {
      const at = P.placeIn(steps, id);
      assert.ok(at >= 0 && at < steps.length, `${id} @ ${mask}`);
      if (steps.some((s) => s.id === id)) assert.equal(steps[at].id, id);
      else assert.ok(order.indexOf(steps[at].id) > order.indexOf(id), `${id} gives way forward, mask ${mask}`);
    }
  }
});
test("single token, single head and single layer shapes read sensibly", () => {
  const singleToken = ids({ ...FULL, several: false });
  assert.ok(!singleToken.includes("needed") && !singleToken.includes("reach") && singleToken.includes("query"));
  const singleHead = ids({ ...FULL, heads: false });
  assert.ok(!singleHead.includes("heads") && singleHead.includes("join"));
  const tiny = ids({ ...FULL, below: false, above: false, several: false, heads: false });
  assert.ok(tiny.includes("think") && tiny.includes("recap"));
  assert.equal(conditional.length, new Set(conditional).size);
  assert.equal(conditional.length, 17, "17 steps carry their own `when` gate; the rest only depend on attention");
});
test("every step maps to a quiz and part that exist, and a step beyond the end resolves to the last", () => {
  for (const s of P.STEPS) if (s.quiz) assert.ok(quizFor(s.quiz), s.quiz);
  const short = P.stepsFor({ ...FULL, attention: false });
  assert.equal(short[P.placeIn(short, "recap")].id, "recap");
  assert.equal(short[P.placeIn(short, "query")].id, "one-list", "a look-back link lands on the next step that exists");
  assert.equal(P.isStepId("recap"), true);
  assert.equal(P.isStepId("nope"), false);
  assert.equal(P.walkHash("ids"), "#flow/walk/ids");
});

/* ---------------------------------------------------------------- boxPlacement (tiny, zero, signed, non-finite) */
test("boxPlacement keeps tiny nonzero heights proportional instead of flooring them", () => {
  for (const h of [1e-3, 1e-4, 5e-5, 1e-6, 1e-9]) {
    const p = M.boxPlacement([1, 2, 3], [0.1, h, 0.1], 1);
    assert.equal(p.visible, true, String(h));
    assert.equal(p.scale[1], h, "height is exactly the value, no 1e-4 floor");
    assert.equal(p.pos[1], 2 + h / 2);
    assert.deepEqual([p.scale[0], p.scale[2], p.pos[0], p.pos[2]], [0.1, 0.1, 1, 3]);
  }
  // two different tiny values stay different and ordered
  assert.ok(M.boxPlacement([0, 0, 0], [1, 2e-6, 1]).scale[1] < M.boxPlacement([0, 0, 0], [1, 3e-6, 1]).scale[1]);
});
test("boxPlacement keeps the foot fixed and the sign of the height", () => {
  const up = M.boxPlacement([0, 5, 0], [1, 2, 1]);
  assert.deepEqual([up.scale, up.pos], [[1, 2, 1], [0, 6, 0]]);
  const down = M.boxPlacement([0, 5, 0], [1, -2, 1]);
  assert.deepEqual(down.scale, [1, 2, 1], "scale is a magnitude, never negative");
  assert.deepEqual(down.pos, [0, 4, 0], "a negative value hangs below the foot");
  const tinyDown = M.boxPlacement([0, 0, 0], [1, -1e-7, 1]);
  assert.equal(tinyDown.visible, true);
  assert.ok(tinyDown.pos[1] < 0 && tinyDown.scale[1] > 0);
  assert.equal(Object.is(tinyDown.pos[1], -0), false);
});
test("boxPlacement scales the height with the growth factor and collapses at zero", () => {
  assert.deepEqual(M.boxPlacement([0, 0, 0], [1, 2, 1], 0.5), { scale: [1, 1, 1], pos: [0, 0.5, 0], visible: true });
  assert.equal(M.boxPlacement([0, 0, 0], [2, 4, 2], 0.25).scale[1], 1);
  assert.deepEqual(M.boxPlacement([1, 2, 3], [1, 2, 1], 0), { scale: [0, 0, 0], pos: [1, 2, 3], visible: false });
  assert.equal(M.boxPlacement([0, 0, 0], [1, 2, 1], -1).visible, false);
  assert.equal(M.boxPlacement([0, 0, 0], [1, 2, 1], undefined).visible, true, "default growth is full");
  assert.equal(M.boxPlacement([0, 0, 0], [1, 2, 1], 2).scale[1], 4, "overshoot is not clamped here");
});
test("boxPlacement collapses exact zero and degenerate shapes to a safe zero scale", () => {
  const safe = (p) => p.scale.every((v) => v === 0) && p.visible === false;
  assert.ok(safe(M.boxPlacement([0, 0, 0], [1, 0, 1])));
  assert.ok(safe(M.boxPlacement([0, 0, 0], [1, -0, 1])));
  assert.ok(safe(M.boxPlacement([0, 0, 0], [0, 1, 1])), "zero X");
  assert.ok(safe(M.boxPlacement([0, 0, 0], [1, 1, 0])), "zero Z");
  assert.ok(safe(M.boxPlacement([0, 0, 0], [1, 1e-320, 1])), "float32 underflow");
  assert.ok(safe(M.boxPlacement([0, 0, 0], [1e-20, 1e-20, 1e-20])), "tiny determinant would make a singular normal matrix");
  assert.equal(M.boxPlacement([0, 0, 0], [1, 1e-30, 1]).visible, true);
  assert.ok(M.boxPlacement([4, 5, 6], [0, 1, 1]).pos.join() === "4,5,6", "a collapsed box stays at its anchor");
  assert.ok(Object.is(M.boxPlacement([0, 0, 0], [1, 0, 1]).pos[1], 0));
});
test("boxPlacement never lets a non-finite number reach the matrix", () => {
  const bad = [NaN, Infinity, -Infinity];
  for (const v of bad) {
    for (const p of [
      M.boxPlacement([v, 0, 0], [1, 1, 1]), M.boxPlacement([0, v, 0], [1, 1, 1]), M.boxPlacement([0, 0, v], [1, 1, 1]),
      M.boxPlacement([0, 0, 0], [v, 1, 1]), M.boxPlacement([0, 0, 0], [1, v, 1]), M.boxPlacement([0, 0, 0], [1, 1, v]),
      M.boxPlacement([0, 0, 0], [1, 1, 1], v),
    ]) {
      assert.equal(p.visible, false);
      assert.deepEqual(p.scale, [0, 0, 0]);
      assert.ok([...p.pos].every(Number.isFinite), "position is finite too");
    }
  }
  assert.deepEqual(M.boxPlacement([NaN, 1, 1], [1, 1, 1]).pos, [0, 0, 0]);
  // a huge but finite height whose float32 would overflow is not drawn as Infinity
  const huge = M.boxPlacement([0, 0, 0], [1, 1e300, 1]);
  assert.ok(huge.scale.every(Number.isFinite));
});

/* ---------------------------------------------------------------- ticket 02: shareExamples, shares and level views */
const plain = (html) => html.replace(/<!--.*?-->/g, "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");
const skey = (score, w = 0, allowed = true) => ({ dot: score, score, w, allowed });

test("shareExamples picks highest first, keeps wanted low scores, ignores bad entries and never re-normalises", () => {
  const keys = [skey(2), skey(5), skey(0), skey(-1), skey(3)];
  const r = A.shareExamples(keys, [3, 3, null, undefined, -1, 99]);
  assert.deepEqual(r.rows.map((x) => x.i), [1, 4, 3]);
  assert.equal(r.rows.length, 3);
  assert.equal(r.others.count, 2);
  const sum = r.rows.reduce((s, x) => s + x.byScore, 0) + r.others.byScore;
  assert.ok(Math.abs(sum - 1) < 1e-12);
  assert.deepEqual(A.shareExamples(keys, [3], 2).rows.map((x) => x.i), [1, 3]);
});

test("shareExamples matches softmax ratios and score gaps including negatives, with span at least 4", () => {
  const small = A.shareExamples([skey(-1), skey(-1.5)], []);
  assert.equal(small.span, 4);
  const [hi, lo] = small.rows;
  assert.ok(Math.abs(lo.lower - 0.5) < 1e-12);
  assert.ok(Math.abs(lo.less - hi.byScore / lo.byScore) < 1e-12);

  const wide = A.shareExamples([skey(2), skey(-4)], []);
  assert.ok(Math.abs(wide.span - 6) < 1e-12);
  assert.ok(Math.abs(wide.rows[1].lower - 6) < 1e-12);
  assert.ok(Math.abs(wide.rows[1].less - wide.rows[0].byScore / wide.rows[1].byScore) < 1e-9);
});

test("shareExamples handles blocked, allowed-zero, all-blocked and single-token lists", () => {
  const mixed = A.shareExamples([skey(3, 0.9), skey(1, 0, true), skey(9, 0, false), skey(5, 0, false)], [2]);
  assert.deepEqual(mixed.rows.map((x) => x.i), [0, 1, 2]);
  const zero = mixed.rows[1], blocked = mixed.rows[2];
  assert.equal(zero.allowed, true);
  assert.ok(zero.byScore > 0 && Number.isFinite(zero.lower) && Number.isFinite(zero.less));
  assert.equal(blocked.allowed, false);
  assert.deepEqual([blocked.lower, blocked.less, blocked.byScore], [null, null, 0]);
  assert.equal(mixed.others.blocked, 1);
  assert.equal(mixed.others.byScore, 0);

  const none = A.shareExamples([skey(1, 0, false), skey(2, 0, false)], [0]);
  assert.equal(none.allBlocked, true);
  assert.equal(none.allowedCount, 0);

  const single = A.shareExamples([skey(2, 1)], []);
  assert.equal(single.rows.length, 1);
  assert.deepEqual([single.rows[0].byScore, single.rows[0].lower, single.rows[0].less], [1, 0, 1]);
  assert.equal(single.others.count, 0);
});

test("shareExamples keeps used and byScore separate and sums negative or unnormalised edited rest", () => {
  const keys = [skey(2, 1.2), skey(1, 0.3), skey(0, -0.2), skey(-1, 0.5)];
  const r = A.shareExamples(keys, [], 1);
  const soft = A.softmaxByScore(keys);
  assert.equal(r.rows[0].used, 1.2);
  assert.ok(Math.abs(r.rows[0].byScore - soft.shares[0]) < 1e-12);
  assert.notEqual(r.rows[0].used, r.rows[0].byScore);
  assert.ok(Math.abs(r.others.used - 0.6) < 1e-12);
  assert.ok(Math.abs(r.others.byScore - (soft.shares[1] + soft.shares[2] + soft.shares[3])) < 1e-12);
});

const walkFor = (words, over = {}) => {
  const tokens = words.map((text, i) => ({ i, id: i, text }));
  return {
    steps: [{ id: "level", ch: "look" }],
    T: words.length,
    pos: words.length - 1,
    sel: words.length > 1 ? 1 : 0,
    picks: [],
    opened: { slot: 0, head: 0, i: words.length - 1 },
    me: `“${words[words.length - 1]}”`,
    rows: words.map((label, i) => ({ i, label, name: `“${label}”`, asks: i === words.length - 1 })),
    name: (i) => `“${words[i]}”`,
    setSel() {},
    j: { flow: { tokens }, model: { norm: "RMSNorm" } },
    ...over,
  };
};

test("shares fold, picture and what cover score-to-share wording, blocked vs 0%, edited and single-token cases", () => {
  assert.equal(L.views.shares.fold, "How does a score become a share?");
  const words = ["top", "zero", "later", "rest"];
  const keys = [
    { ...skey(3, 0.6), i: 0 },
    { ...skey(1, 0, true), i: 1 },
    { ...skey(9, 0, false), i: 2 },
    { ...skey(0.5, 0.4), i: 3 },
  ];
  const base = (extra = {}) => walkFor(words, {
    sel: 2,
    picks: [1],
    best: keys[0],
    bestName: "“top”",
    ins: {
      slot: 0,
      head: 0,
      checks: { attention: true },
      query: { keys, edits: [] },
    },
    ...extra,
  });

  const html = renderToString(h(L.views.shares.picture, { W: base() }));
  const visible = plain(html);
  assert.match(visible, /1 tick = 1 point/);
  assert.doesNotMatch(visible, /\blower\b|× less|same share/i);
  assert.doesNotMatch(visible, /not the chance of the next token/i);
  assert.match(visible, /A higher score takes a larger part of 100%\. Each extra point makes a part about 2\.7 times as large\./);
  assert.match(visible, /all 4 tokens = 100% of attention/);
  assert.match(visible, /1 other: /);
  assert.match(visible, /Attention share blocked/);
  assert.match(visible, /Attention share 0%/);
  assert.match(visible, /Score 3\b/);
  assert.match(visible, /Score 1\b/);
  assert.match(visible, /Score blocked/);
  assert.match(visible, /60%/);
  assert.doesNotMatch(html, /w-scene/, "3D waits in its fold");
  const table = renderToString(h(D.Shares3D, { W: base() })).match(/<div class="w-scene-list"[\s\S]*?<\/table>/)?.[0] ?? "";
  for (const s of ["score 3", "score 1", "score 0.5"]) assert.ok(table.includes(s), s);

  const expectedRatio = Math.exp(3 - 1).toFixed(2);
  const what = plain(renderToString(h("div", null, L.views.shares.what(base()))));
  assert.match(what, /every score affects every share/);
  assert.match(what, /This is attention to tokens in the text, not the chance of the next token\./);
  assert.ok(what.includes(`Here “zero” scores 2 below “top”. Softmax gives “top” ${expectedRatio} times the share of “zero”.`));
  assert.ok(!what.includes("before the edit"));

  const editedKeys = [
    { ...skey(3, 1.2), i: 0 },
    { ...skey(1, -0.1, true), i: 1 },
    { ...skey(9, 0, false), i: 2 },
    { ...skey(0.5, 0.2), i: 3 },
  ];
  const editedW = base({
    best: editedKeys[0],
    ins: {
      slot: 0,
      head: 0,
      checks: { attention: false },
      query: { keys: editedKeys, edits: [{ where: "shares", type: "scale" }] },
    },
  });
  const editedHtml = renderToString(h(L.views.shares.picture, { W: editedW }));
  const editedText = plain(editedHtml);
  assert.match(editedText, /Edited · scale/);
  assert.match(editedText, /By score, a higher score takes a larger part of 100%\./);
  const editedSection = plain(editedHtml.match(/<section class="wl-compare[^>]*>[\s\S]*?<\/section>/)?.[0] ?? "");
  assert.match(editedSection, /Share by score/);
  assert.match(editedSection, /Share used/);
  assert.doesNotMatch(editedSection, /Used share\b/);
  assert.match(editedText, /By score, all 4 tokens = 100% of attention/);
  assert.doesNotMatch(editedText, /Used after the edit,/);
  assert.equal((editedHtml.match(/class="wl-whole"/g) ?? []).length, 1);
  assert.match(editedText, /Used shares add up to 130% after the edit, so they are not parts of one whole\./);
  const editedWhat = plain(renderToString(h("div", null, L.views.shares.what(editedW))));
  assert.ok(editedWhat.includes(`Softmax gives “top” ${expectedRatio} times the share of “zero”, before the edit.`));

  const editedSumKeys = [
    { ...skey(3, 0.5), i: 0 },
    { ...skey(1, 0.2, true), i: 1 },
    { ...skey(9, 0, false), i: 2 },
    { ...skey(0.5, 0.3), i: 3 },
  ];
  const editedSumHtml = renderToString(h(L.views.shares.picture, {
    W: base({
      best: editedSumKeys[0],
      ins: { slot: 0, head: 0, checks: { attention: false }, query: { keys: editedSumKeys, edits: [] } },
    }),
  }));
  assert.match(plain(editedSumHtml), /Used after the edit, all 4 tokens = 100% of attention/);
  assert.equal((editedSumHtml.match(/class="wl-whole"/g) ?? []).length, 2);

  // A negative share can still leave a 100% total, so the total alone must not be given as the reason.
  const negativeKeys = [1.1, -0.1, 0, 0].map((w, i) => ({ ...editedSumKeys[i], w }));
  const negativeHtml = renderToString(h(L.views.shares.picture, {
    W: base({
      best: negativeKeys[0],
      ins: { slot: 0, head: 0, checks: { attention: false }, query: { keys: negativeKeys, edits: [] } },
    }),
  }));
  assert.match(plain(negativeHtml), /The edit left a used share below 0%, so the used shares are not parts of one whole\./);
  assert.doesNotMatch(plain(negativeHtml), /add up to 100% after the edit/);
  assert.equal((negativeHtml.match(/class="wl-whole"/g) ?? []).length, 1);

  const blockedKeys = [{ ...skey(1, 0, false), i: 0 }, { ...skey(2, 0, false), i: 1 }];
  const blockedHtml = renderToString(h(L.views.shares.picture, {
    W: walkFor(["a", "b"], {
      best: blockedKeys[0],
      bestName: "“a”",
      ins: { slot: 0, head: 0, checks: { attention: true }, query: { keys: blockedKeys, edits: [] } },
    }),
  }));
  assert.match(plain(blockedHtml), /Every token is blocked, so the scores give no shares\./);
  assert.equal((blockedHtml.match(/class="wl-whole"/g) ?? []).length, 0);

  const oneKey = [{ ...skey(2, 1), i: 0 }];
  const oneW = walkFor(["only"], {
    best: oneKey[0],
    bestName: "“only”",
    ins: { slot: 0, head: 0, checks: { attention: true }, query: { keys: oneKey, edits: [] } },
  });
  const oneHtml = renderToString(h(L.views.shares.picture, { W: oneW }));
  assert.match(plain(oneHtml), /Only one token is available, so it gets all 100%\./);
  assert.ok(!oneHtml.includes("<select"));
  const oneWhat = plain(renderToString(h("div", null, L.views.shares.what(oneW))));
  assert.doesNotMatch(oneWhat, /Here .* scores .* below/);
});

test("level fold, picture and what show ratios on one scale, update with sel, note omitted largest in 3D and hide picker for one token", () => {
  assert.equal(L.views.level.fold, "Why level the lists first?");
  const words = ["huge", "mid", "ask"];
  const levels = { before: [100, 40, 20], after: [12, 10, 10] };
  const make = (sel, rows) => walkFor(words, {
    sel,
    me: "“ask”",
    ins: { norm1: { before: 20, after: 10 } },
    more: { slot: 0, head: 0, pos: 2, levels },
    ...(rows ? { rows } : {}),
  });
  const partialRows = [1, 2].map((i) => ({ i, label: words[i], name: `“${words[i]}”`, asks: i === 2 }));
  const html = renderToString(h(L.views.level.picture, { W: make(1, partialRows) }));
  const visible = plain(html);
  assert.match(visible, /Same scale: 0 to 40/);
  assert.match(visible, /The largest list was 5 times the size of the smallest\. After levelling, it is 1\.2 times\s*\./);
  assert.doesNotMatch(visible, /Largest, not drawn here/);
  const in3d = (W) => plain(renderToString(h(Q.Level3D, { W, ...levels, mode: "both", other: W.sel })));
  assert.match(in3d(make(1, partialRows)), /The largest, “huge” \(#1\), is not drawn\./);
  assert.match(visible, /Before 20/);
  assert.match(visible, /After 10/);
  assert.match(visible, /Before 40/);
  const widths = [...html.matchAll(/class="wl-pair-track"><i style="width:([^;"]+)/g)].map((m) => m[1]);
  assert.deepEqual(widths, ["50%", "25%", "100%", "25%"]);

  const what = plain(renderToString(h("div", null, L.views.level.what(make(1)))));
  assert.match(what, /Across all 3 tokens, sizes run from 20 to 100 before, and from 10 to 12 after\./);

  const switched = plain(renderToString(h(L.views.level.picture, { W: make(0) })));
  assert.match(switched, /Same scale: 0 to 100/);
  assert.match(switched, /“huge” #1 · compared/);
  assert.doesNotMatch(in3d(make(0)), /is not drawn/);

  const single = renderToString(h(L.views.level.picture, {
    W: walkFor(["only"], { more: { slot: 0, head: 0, pos: 0, levels: { before: [20], after: [10] } } }),
  }));
  assert.ok(!single.includes("Compare with") && !single.includes("<select"));
  assert.doesNotMatch(plain(single), /The largest list was/);

  const equalW = make(1);
  equalW.more = { ...equalW.more, levels: { before: [100, 40, 20], after: [10, 10, 10] } };
  assert.match(plain(renderToString(h(L.views.level.picture, { W: equalW }))), /After levelling, it is 1 time\s*\./);
});
