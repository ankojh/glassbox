import test, { after } from "node:test";
import assert from "node:assert/strict";
import { load, close } from "./load.mjs";

const P = await load("/src/flow/glass/parts.ts");
const S = await load("/src/flow/journey/steps.tsx");
after(close);
const { PARTS_TREE, WALK_ORDER, partById } = P;
const ids = PARTS_TREE.map((p) => p.id);
const treeIds = PARTS_TREE.filter((p) => p.id !== "model").map((p) => p.id);

test("all 29 steps are covered by some part", () => {
  assert.equal(S.STEP_IDS.length, 29);
  assert.deepEqual(P.findUncoveredSteps(S.STEP_IDS), []);
  assert.deepEqual(P.findUncoveredSteps(["text", "not-a-step"]), ["not-a-step"]);
});

test("ids are unique and every parent exists, rooted at transformer", () => {
  assert.equal(new Set(ids).size, ids.length);
  for (const p of PARTS_TREE) {
    if (p.id === "transformer") { assert.equal(p.parent, null); continue; }
    assert.ok(partById[p.parent], `${p.id} has parent ${p.parent}`);
    assert.equal(P.trailOf(p.id)[0], "transformer", p.id);
  }
});

test("every part has a name, a line, and every step id is real", () => {
  for (const p of PARTS_TREE) {
    assert.ok(p.name && p.line, p.id);
    for (const s of p.steps) assert.ok(S.STEP_IDS.includes(s), `${p.id}: ${s}`);
  }
  assert.ok(!/black box/i.test(JSON.stringify(PARTS_TREE)));
});

test("WALK_ORDER visits all 39 tree parts once and excludes model", () => {
  assert.equal(treeIds.length, 39);
  assert.equal(WALK_ORDER.length, 39);
  assert.equal(new Set(WALK_ORDER).size, 39);
  assert.deepEqual([...WALK_ORDER].sort(), [...treeIds].sort());
  assert.ok(!WALK_ORDER.includes("model"));
  assert.equal(WALK_ORDER[0], "transformer");
  assert.equal(WALK_ORDER.at(-1), "stopping");
  assert.deepEqual(WALK_ORDER.slice(-9), ["finalnorm", "unembedding", "probabilities", "sampling", "draw", "next", "loop", "cache", "stopping"]);
});

test("next/prev walk: boundaries and model", () => {
  assert.equal(P.prevPart("transformer"), null);
  assert.equal(P.nextPart("stopping"), null);
  assert.equal(P.nextPart("cache"), "stopping");
  assert.equal(P.nextPart("transformer"), "text");
  assert.equal(P.prevPart("text"), "transformer");
  assert.deepEqual(["text", "prompt", "template", "openturn", "tokenizer"].map((id) => P.nextPart(id)), ["prompt", "template", "openturn", "tokenizer", "ids"]);
  assert.equal(P.prevPart("tokenizer"), "openturn");
  assert.equal(P.nextPart("model"), "text");
  assert.equal(P.prevPart("model"), "transformer");
  let cur = "transformer", n = 1;
  while ((cur = P.nextPart(cur))) n++;
  assert.equal(n, 39);
  for (const id of WALK_ORDER.slice(1)) assert.equal(P.nextPart(P.prevPart(id)), id);
});

test("siblingInfo", () => {
  assert.equal(P.siblingInfo("transformer"), null);
  assert.equal(P.siblingInfo("model"), null);
  const s = P.siblingInfo("scores");
  assert.equal(s.parent, "attention");
  assert.ok(s.index >= 1 && s.index <= s.total);
  assert.equal(s.total, P.childrenOf("attention").length);
  assert.equal(P.siblingInfo("text").index, 1);
});

test("trailOf and isLayerScoped", () => {
  assert.deepEqual(P.trailOf("scores"), ["transformer", "layer", "attention", "scores"]);
  assert.deepEqual(P.trailOf("transformer"), ["transformer"]);
  assert.equal(P.isLayerScoped("layer"), true);
  assert.equal(P.isLayerScoped("scores"), true);
  assert.equal(P.isLayerScoped("neurons"), true);
  assert.equal(P.isLayerScoped("sampling"), false);
  assert.equal(P.isLayerScoped("transformer"), false);
});

test("hash round trip for every part", () => {
  for (const id of ids) {
    const h = P.partToHash(id, 13);
    const r = P.parseFlowHash(h);
    assert.ok(r, `${id} -> ${h}`);
    assert.equal(r.partId, id, h);
    assert.equal(r.layerNum, P.isLayerScoped(id) ? 13 : null, h);
  }
  assert.equal(P.partToHash("scores", 13), "#flow/layer-13/attention/scores");
  assert.equal(P.partToHash("layer", 0), "#flow/layer-0");
  assert.equal(P.partToHash("sampling"), "#flow/sampling");
  assert.equal(P.partToHash("transformer"), "#flow/transformer");
});

test("hash aliases and tolerant forms", () => {
  for (const [a, id] of [["norm-1", "norm1"], ["norm-2", "norm2"], ["add-1", "add1"], ["add-2", "add2"]]) {
    assert.equal(P.parseFlowHash(`#flow/layer-4/${a}`).partId, id);
  }
  assert.equal(P.parseFlowHash("#flow/final-norm").partId, "finalnorm");
  assert.equal(P.parseFlowHash("#flow/kv-cache").partId, "cache");
  assert.equal(P.parseFlowHash("#flow/next/cache").partId, "cache");
  assert.deepEqual(P.parseFlowHash("#flow/layer-99/attention/scores"), { partId: "scores", layerNum: 99 });
  assert.deepEqual(P.parseFlowHash("#flow/LAYER-5/"), { partId: "layer", layerNum: 5 });
  assert.deepEqual(P.parseFlowHash("flow/sampling"), { partId: "sampling", layerNum: null });
  assert.deepEqual(P.parseFlowHash("#flow/model"), { partId: "model", layerNum: null });
});

test("invalid or empty hashes return null", () => {
  for (const h of ["", "#", "#flow", "#flow/", "#flow/nope", "#flow/layer-1x", "#overview", "#explore/sampling", "#flow/layer-3/attention/bogus-x"]) {
    const r = P.parseFlowHash(h);
    // an unknown tail under a valid layer degrades to the layer; all others are null
    if (h === "#flow/layer-3/attention/bogus-x") assert.equal(r.partId, "attention");
    else assert.equal(r, null, h);
  }
});

test("nearestLayerSlot clamps and picks nearest", () => {
  const rows = [{ layer: -1 }, ...[0, 1, 2, 3].map((layer) => ({ layer }))];
  assert.deepEqual(P.nearestLayerSlot(rows, 2), { slot: 2, layer: 2 });
  assert.deepEqual(P.nearestLayerSlot(rows, 99), { slot: 3, layer: 3 });
  assert.deepEqual(P.nearestLayerSlot(rows, -5), { slot: 0, layer: 0 });
  assert.deepEqual(P.nearestLayerSlot([{ layer: 0 }], 4), { slot: 0, layer: 0 });
  // pruned model: layers 0,5,9 only
  const sparse = [{ layer: -1 }, { layer: 0 }, { layer: 5 }, { layer: 9 }];
  assert.deepEqual(P.nearestLayerSlot(sparse, 7), { slot: 1, layer: 5 });
  assert.deepEqual(P.nearestLayerSlot(sparse, 8), { slot: 2, layer: 9 });
});

test("momentForPart and partForMoment", () => {
  assert.equal(P.momentForPart("text", 0, 30), 0);
  assert.equal(P.momentForPart("ids", 0, 30), 1);
  assert.equal(P.momentForPart("embedding", 0, 30), 2);
  assert.equal(P.momentForPart("scores", 12, 30), 15);
  assert.equal(P.momentForPart("scores", 99, 30), 32);
  assert.equal(P.momentForPart("scores", -3, 30), 3);
  assert.equal(P.momentForPart("sampling", 5, 30), 33);
  assert.equal(P.momentForPart("layer", 5, 0), 2);
  assert.equal(P.partForMoment("words"), "tokenizer");
  assert.equal(P.partForMoment("numbers"), "ids");
  assert.equal(P.partForMoment("meaning"), "embedding");
  assert.equal(P.partForMoment("layer"), "layer");
  assert.equal(P.partForMoment("answer"), "sampling");
  assert.equal(P.partLabel("layer", 13), "Layer 13");
});

test("defaultLayerSlot picks just before the middle and stays in range", () => {
  assert.equal(P.defaultLayerSlot(30), 13);
  assert.equal(P.defaultLayerSlot(12), 5);
  assert.equal(P.defaultLayerSlot(24), 10);
  assert.equal(P.defaultLayerSlot(2), 0);
  assert.equal(P.defaultLayerSlot(1), 0);
  assert.equal(P.defaultLayerSlot(0), 0);
});

test("Your text is a group of prompt, template and openturn", () => {
  assert.deepEqual(P.childrenOf("text").map((p) => p.id), ["prompt", "template", "openturn"]);
  assert.deepEqual(WALK_ORDER.slice(0, 6), ["transformer", "text", "prompt", "template", "openturn", "tokenizer"]);
  for (const id of ["prompt", "template", "openturn"]) {
    assert.equal(P.parentOf(id), "text");
    assert.deepEqual(P.trailOf(id), ["transformer", "text", id]);
    assert.equal(P.isLayerScoped(id), false);
    assert.equal(P.siblingInfo(id).total, 3);
  }
  assert.deepEqual(["prompt", "template", "openturn"].map((id) => P.siblingInfo(id).index), [1, 2, 3]);
  assert.deepEqual(P.partToHash("text"), "#flow/text");
});

test("the new text parts have addresses and the open-turn alias", () => {
  for (const id of ["prompt", "template", "openturn"]) {
    assert.equal(P.partToHash(id, 7), `#flow/text/${id}`);
    assert.deepEqual(P.parseFlowHash(`#flow/text/${id}`), { partId: id, layerNum: null });
  }
  assert.equal(P.parseFlowHash("#flow/text/open-turn").partId, "openturn");
  assert.equal(P.parseFlowHash("#flow/open-turn").partId, "openturn");
  assert.equal(P.parseFlowHash("#flow/text/OPEN-TURN/").partId, "openturn");
});

test("every step belongs to one part, except three told across two", () => {
  const shared = { norm: ["norm1", "norm2"], neurons: ["gate", "neurons"], addmlp: ["narrow", "add2"] };
  for (const step of S.STEP_IDS) {
    const owners = PARTS_TREE.filter((p) => p.steps.includes(step)).map((p) => p.id);
    if (shared[step]) assert.deepEqual(owners, shared[step], step);
    else assert.equal(owners.length, 1, `${step}: ${owners}`);
  }
});

test("the way out: sampling holds draw, next holds loop, cache and stopping", () => {
  assert.equal(partById.sampling.page, "group");
  assert.deepEqual(P.childrenOf("sampling").map((p) => p.id), ["draw"]);
  assert.equal(partById.next.page, "group");
  assert.deepEqual(P.childrenOf("next").map((p) => p.id), ["loop", "cache", "stopping"]);
  assert.deepEqual(P.childrenOf("transformer").slice(-5).map((p) => p.id), ["finalnorm", "unembedding", "probabilities", "sampling", "next"]);
  assert.deepEqual(P.trailOf("draw"), ["transformer", "sampling", "draw"]);
  assert.equal(P.partToHash("draw"), "#flow/sampling/draw");
  assert.equal(P.partToHash("stopping"), "#flow/next/stopping");
});

test("old addresses still open", () => {
  const old = {
    "#flow/final-norm": "finalnorm", "#flow/finalnorm": "finalnorm", "#flow/unembedding": "unembedding",
    "#flow/probabilities": "probabilities", "#flow/sampling": "sampling", "#flow/draw": "draw",
    "#flow/next": "next", "#flow/loop": "loop", "#flow/next/loop": "loop", "#flow/cache": "cache",
    "#flow/kv-cache": "cache", "#flow/next/cache": "cache", "#flow/stopping": "stopping",
  };
  for (const [hash, id] of Object.entries(old)) assert.deepEqual(P.parseFlowHash(hash), { partId: id, layerNum: null }, hash);
});

const WORD_PAGES = ["unembedding", "probabilities", "sampling", "draw"];

test("the followed word is carried on the pages that have one", () => {
  assert.deepEqual(ids.filter((id) => P.isWordScoped(id)).sort(), [...WORD_PAGES].sort());
  for (const id of WORD_PAGES) {
    for (const word of [0, 788, 49151]) {
      const hash = P.partToHash(id, 13, null, null, word);
      assert.equal(hash, `${P.partToHash(id)}?word=${word}`);
      assert.equal(P.wordFromHash(hash), word, hash);
      assert.deepEqual(P.parseFlowHash(hash), { partId: id, layerNum: null }, hash);
    }
    assert.equal(P.partToHash(id, 13, null, null, null), P.partToHash(id), id);
  }
});

test("the followed word is left out on pages without one", () => {
  for (const id of ids.filter((id) => !WORD_PAGES.includes(id))) {
    const hash = P.partToHash(id, 13, null, null, 788);
    assert.equal(hash, P.partToHash(id, 13), id);
    assert.equal(P.wordFromHash(hash), null, id);
  }
  // a head or neuron given alongside does not reach a word page
  assert.equal(P.partToHash("draw", 13, 6, 691, 5), "#flow/sampling/draw?word=5");
});

test("rubbish word values are ignored, and the page still opens", () => {
  for (const q of ["?word=abc", "?word=-1", "?word=", "?word", "?word=1.5", "?word=12x", "?sword=4", ""]) {
    assert.equal(P.wordFromHash(`#flow/sampling${q}`), null, q);
    assert.equal(P.parseFlowHash(`#flow/sampling${q}`).partId, "sampling", q);
  }
});

test("the order inside a layer follows where the model puts its norms", () => {
  assert.deepEqual(P.layerOrder("pre"), ["norm", "attention", "add", "norm", "MLP", "add"]);
  assert.deepEqual(P.layerOrder(), P.layerOrder("pre"));
  assert.deepEqual(P.layerOrder("post"), ["attention", "add", "norm", "MLP", "add", "norm"]);
});
