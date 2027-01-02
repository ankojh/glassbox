import test, { after } from "node:test";
import assert from "node:assert/strict";
import { load, close } from "./load.mjs";

const { buildWorldData, createWorldCache, guessChipText, selectOwnList, lastTokenPhrase, WORLD_CELLS, WORLD_MAX_NEURONS } = await load("/src/flow/walk/world/worldData.ts");
const { buildPose, gapFor } = await load("/src/flow/walk/world/poses.ts");
after(close);

function encF32(arr, shape) {
  const f32 = Float32Array.from(arr);
  const bytes = new Uint8Array(f32.buffer);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return { shape, dtype: "f32", b64: btoa(bin) };
}

function makeWalk(over = {}) {
  const layers = over.layers ?? 4;
  const tokens = over.tokens ?? ["Write", "one", "ocean", "↵"].map((text, i) => ({
    i, id: 10 + i, text, special: i === 3, hidden: false,
  }));
  const T = tokens.length;
  const pos = T - 1;
  const rows = over.rows ?? tokens.map((t) => ({ i: t.i, name: t.text, label: t.text, asks: t.i === pos }));
  const layerOrder = over.layerOrder ?? Array.from({ length: layers }, (_, i) => i);
  const flowLayers = [
    { name: "emb", layer: -1, guess: { id: 1, text: "↵", p: 0.9 }, top: [], final_p: 0.01, attn_norm: null, mlp_norm: null, attends: [] },
    ...layerOrder.map((layer, idx) => ({
      name: `L${layer}`, layer, guess: { id: 2, text: idx === layers - 1 ? "The" : "a", p: (idx + 1) / (layers + 1) },
      top: [], final_p: (idx + 1) / (layers + 1), attn_norm: 1, mlp_norm: 1, attends: [],
    })),
  ];
  const strips = over.strips === null ? null : encF32(Array.from({ length: T * 48 }, (_, k) => Math.sin(k * 0.2)), [T, 48]);
  const top = over.top ?? [
    { id: 100, text: "The", p: 0.82, logit: 10 },
    { id: 101, text: "A", p: 0.10, logit: 8 },
    { id: 102, text: "In", p: 0.05, logit: 7 },
  ];
  const hasAttention = over.hasAttention ?? true;
  const opened = over.opened ?? { slot: Math.min(1, Math.max(0, layers - 1)), head: 0, i: 0, w: 0.5 };
  return {
    opened,
    has: { attention: hasAttention },
    T,
    dim: over.dim ?? 576,
    vocab: over.vocab ?? 49152,
    rows,
    ins: over.ins === undefined ? null : over.ins,
    mlp: over.mlp === undefined ? null : over.mlp,
    out: over.out === undefined ? null : over.out,
    answer: over.answer === undefined ? { id: top[0].id, text: top[0].text, p: top[0].p, ends: false, favourite: true, steered: false } : over.answer,
    j: {
      flow: {
        version: over.version ?? { workspace_id: "w1", model_revision: 1, revision: 1 },
        pos,
        tokens,
        embeddings: { strips },
        layers: flowLayers,
        looks: hasAttention ? { w: encF32([0.5], [1, 1]), head: [[0]], heads: 4, busy: [10], width: 128 } : null,
        top,
      },
    },
  };
}

test("shares and chances match the run and strips downsample to WORLD_CELLS", () => {
  const ins = {
    slot: 1, head: 0,
    query: { keys: [{ i: 0, w: 0.12 }, { i: 2, w: 0.78 }, { i: 3, w: 0.10 }] },
    stream: {
      pre: { strip: Array(48).fill(0.2) },
      mid: { strip: Array(48).fill(0.5) },
      post: { strip: Array(48).fill(0.9) },
    },
    mlp: { kind: "gated" },
  };
  const out = { norm: { strip_before: Array(48).fill(-0.4) } };
  const W = makeWalk({ ins, out });
  const d = buildWorldData(W);
  assert.equal(d.tokens[2].share, 0.78);
  assert.equal(d.tokens[1].share, null);
  assert.equal(d.tokens[0].list.length, WORLD_CELLS);
  assert.equal(d.top[0].text, "The");
  assert.equal(d.top[0].p, 0.82);
  assert.equal(d.way.before.length, WORLD_CELLS);
  assert.ok(Math.abs(d.way.end[0] + 0.4) < 1e-6);
});

test("same-run cache preserves details across chapters, and two runs never mix", () => {
  const cache = createWorldCache();
  const ins = {
    slot: 1, head: 0,
    query: { keys: [{ i: 2, w: 0.65 }] },
    stream: { pre: { strip: Array(48).fill(1) }, mid: { strip: Array(48).fill(2) }, post: { strip: Array(48).fill(3) } },
    mlp: { kind: "gated" },
  };
  const mlp = { slot: 1, width: 600, busy: 42, peak: 3, acts: encF32(Array.from({ length: 600 }, (_, i) => i / 200), [600]) };
  const out = { norm: { strip_before: Array(48).fill(0.75) } };

  // Load details on one chapter, then drop them as later chapters would.
  buildWorldData(makeWalk({ ins, mlp, out }), cache);
  const later = buildWorldData(makeWalk({ ins: null, mlp: null, out: null }), cache);
  assert.equal(later.tokens[2].share, 0.65);
  assert.equal(later.neurons.values.length, WORLD_MAX_NEURONS);
  assert.ok(Math.abs(later.way.end[0] - 0.75) < 1e-6);

  // Changing slot drops slot-scoped details but keeps run-global end strip.
  const otherSlot = buildWorldData(makeWalk({ opened: { slot: 2, head: 0, i: 0, w: 0.5 }, ins: null, mlp: null, out: null }), cache);
  assert.equal(otherSlot.tokens[2].share, null);
  assert.equal(otherSlot.neurons, null);
  assert.ok(Math.abs(otherSlot.way.end[0] - 0.75) < 1e-6);

  // Changing rows within the same run (e.g. attention adding extra rows) keeps the initial row stable.
  const sameRunExpanded = buildWorldData(makeWalk({
    rows: [0, 1, 2, 3].map((i) => ({ i, name: `t${i}`, label: `t${i}`, asks: i === 3 })),
    tokens: [0, 1, 2, 3].map((i) => ({ i, id: 10 + i, text: `t${i}`, special: false, hidden: false })),
  }), cache);
  assert.deepEqual(sameRunExpanded.tokens.map((t) => t.i), [0, 1, 2, 3]);
  const shrunk = buildWorldData(makeWalk({
    rows: [{ i: 3, name: "t3", label: "t3", asks: true }],
    tokens: [0, 1, 2, 3].map((i) => ({ i, id: 10 + i, text: `t${i}`, special: false, hidden: false })),
  }), cache);
  assert.deepEqual(shrunk.tokens.map((t) => t.i), [0, 1, 2, 3]);

  // New run clears everything — zero cross-run leakage.
  const nextRun = buildWorldData(makeWalk({ version: { workspace_id: "w1", model_revision: 1, revision: 2 }, ins: null, mlp: null, out: null }), cache);
  assert.equal(nextRun.tokens[2].share, null);
  assert.equal(nextRun.way.before, null);
  assert.equal(nextRun.way.end, null);
  assert.equal(nextRun.neurons, null);
});

test("odd models and texts build without crashing", () => {
  // 1 token
  const one = buildWorldData(makeWalk({ tokens: [{ i: 0, id: 5, text: "Hi", special: false, hidden: false }], rows: [{ i: 0, name: "Hi", label: "Hi", asks: true }] }));
  assert.equal(one.tokens.length, 1);
  assert.equal(one.countLabel, null);

  // 250 tokens, showing 10
  const many = Array.from({ length: 250 }, (_, i) => ({ i, id: i, text: `t${i}`, special: false, hidden: false }));
  const rows10 = many.slice(-10).map((t) => ({ i: t.i, name: t.text, label: t.text, asks: t.i === 249 }));
  const long = buildWorldData(makeWalk({ tokens: many, rows: rows10 }));
  assert.equal(long.shownCount, 10);
  assert.equal(long.totalCount, 250);
  assert.equal(long.countLabel, "10 of 250");

  // 1 layer, 2 layers, 60 layers, changed order
  for (const n of [1, 2, 60]) {
    const d = buildWorldData(makeWalk({ layers: n }));
    assert.equal(d.layers, n);
    assert.ok(gapFor(n) > 0 && gapFor(n) <= 1.1);
  }
  const reordered = buildWorldData(makeWalk({ layers: 3, layerOrder: [2, 0, 2] }));
  assert.deepEqual(reordered.layerLabels, ["2", "0", "2, second time"]);

  // No attention data
  const noAttn = buildWorldData(makeWalk({ hasAttention: false }));
  assert.equal(noAttn.hasAttention, false);
  assert.ok(noAttn.tokens.every((t) => t.share === null));

  // MoE experts instead of neurons
  const moe = buildWorldData(makeWalk({
    ins: { slot: 1, head: 0, query: { keys: [] }, stream: null, mlp: { kind: "other", experts: 8, top_k: 2 } },
  }));
  assert.equal(moe.neurons, null);
  assert.deepEqual(moe.experts, { count: 8, topK: 2 });

  // Single letters, emoji, RTL, ordinary last token
  const intl = buildWorldData(makeWalk({
    tokens: ["a", "🌍", "مرحبا", "ocean"].map((text, i) => ({ i, id: i, text, special: false, hidden: false })),
  }));
  assert.deepEqual(intl.tokens.map((t) => t.text), ["a", "🌍", "مرحبا", "ocean"]);
  assert.equal(intl.tokens[3].asks, true);
});

test("all 12 poses return finite numbers and honor layer override", () => {
  for (let i = 0; i < 12; i++) {
    const p = buildPose(i, { layers: 30, focusSlot: 13 });
    assert.ok(p.cam.every(Number.isFinite));
    assert.ok(p.look.every(Number.isFinite));
    assert.ok(Number.isFinite(p.row));
  }
  const custom = buildPose(5, { layers: 30, focusSlot: 13, layer: 4 });
  assert.equal(custom.row, 4);
});

test("selectOwnList uses layer 0 list and never substitutes a missing list", () => {
  const emb = [1, 1];
  const pre = [2, 2];
  const mid = [3, 3];
  const post = [4, 4];
  const end = [5, 5];
  // Before any layer: embedding.
  assert.deepEqual(selectOwnList(-1, 0, emb, [pre, mid, post, end]), emb);
  // Layer 0 (row = 0): MUST use layer list, NOT embedding!
  assert.deepEqual(selectOwnList(0, 0, emb, [pre, mid, post, end]), pre);
  assert.deepEqual(selectOwnList(0, 1, emb, [pre, mid, post, end]), mid);
  assert.deepEqual(selectOwnList(0, 2, emb, [pre, mid, post, end]), post);
  assert.deepEqual(selectOwnList(0, 3, emb, [pre, mid, post, end]), end);
  // Missing target list (e.g. end not loaded yet): MUST return null, never fallback to post or embedding.
  assert.equal(selectOwnList(0, 3, emb, [pre, mid, post, null]), null);
  assert.equal(selectOwnList(0, 2.5, emb, [pre, mid, post, null]), null);
  // Missing pre list at layer 0: returns null.
  assert.equal(selectOwnList(0, 0, emb, [null, mid, post, end]), null);
  // Screen-reader / label phrase uses data.ts's `lastTokenPhrase` ("the last token").
  assert.equal(lastTokenPhrase("\n"), "the last token");
  assert.equal(lastTokenPhrase("ocean"), "the last token, “ocean”");
});

test("guessChipText spells spaces, line breaks, and raw bytes in plain words", () => {
  assert.equal(guessChipText(" "), "a space");
  assert.equal(guessChipText("  "), "a space");
  assert.equal(guessChipText("\n"), "a line break");
  assert.equal(guessChipText("↵"), "a line break");
  assert.equal(guessChipText("\uFFFD"), "a raw byte");
  assert.equal(guessChipText("◌"), "a raw byte");
  assert.equal(guessChipText(" ocean"), "ocean");
  assert.equal(guessChipText(undefined), "·");
});
