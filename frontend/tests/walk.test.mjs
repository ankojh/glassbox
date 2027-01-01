import test, { after } from "node:test";
import assert from "node:assert/strict";
import { load, close } from "./load.mjs";

const P = await load("/src/flow/walk/plan.ts");
const parts = await load("/src/flow/glass/parts.ts");
const { quizFor } = await load("/src/flow/walk/quizzes.ts");
const E = await load("/src/flow/walk/every.tsx");
after(close);

const full = {
  attention: true, chat: true, several: true, rope: true, learnedPlaces: true,
  norm: true, causal: true, neurons: true, below: true, above: true, heads: true,
};
test("the script runs in order and every part and quiz exists", () => {
  const all = P.stepsFor(full);
  assert.deepEqual(all.map((s) => s.id), (
    "job speakers pieces ids only-a-place row space places notes alone needed plan up-to-here " +
    "level equal alike query key value tables position score reach scores mask shares take heads join add " +
    "think widen bend answers fold every-layer one-list compare chances settings draw append memory stop recap"
  ).split(" "));
  assert.deepEqual([...new Set(all.map((s) => s.ch))], P.CHAPTERS.map((c) => c.id));
  for (const s of all) {
    if (s.part) assert.ok(parts.isPartId(s.part), s.id);
    if (s.quiz) assert.ok(quizFor(s.quiz), s.id);
  }
});

test("step links never open identically named glass parts", () => {
  for (const { id } of P.STEPS) {
    const hash = P.walkHash(id);
    assert.deepEqual(P.startFromHash(hash), { view: "walk", step: id });
    assert.equal(parts.parseFlowHash(hash), null);
  }
  for (const hash of ["", "#flow", "flow/walk/", "#flow/walk/unknown"]) {
    assert.deepEqual(P.startFromHash(hash), { view: "walk", step: null });
  }
  assert.equal(P.startFromHash("#FLOW/WALK/IDS/?x=1").step, "ids");
  assert.deepEqual(P.startFromHash("#flow/glass"), { view: "walk", step: "every-layer" });
  for (const hash of ["#flow/transformer", "#flow/layer-0/attention", "#flow/a-z"]) {
    assert.equal(P.startFromHash(hash), null);
  }
});

test("missing steps move forward to the next available step", () => {
  const short = P.stepsFor({ ...full, chat: false, several: false, rope: false, heads: false,
    norm: false, causal: false, neurons: false, above: false, below: false });
  for (const [id, to] of Object.entries({ speakers: "pieces", places: "places", needed: "plan", level: "query",
    position: "score", reach: "scores", mask: "shares", heads: "join", bend: "fold" })) {
    assert.equal(short[P.placeIn(short, id)].id, to);
  }
  assert.equal(short[P.placeIn(short, "every-layer")].id, "every-layer");
  const plain = P.stepsFor({ ...full, learnedPlaces: false, attention: false });
  assert.equal(plain[P.placeIn(plain, "places")].id, "notes");
  assert.equal(plain[P.placeIn(plain, "alone")].id, "one-list");
});

test("old layer addresses and saved places open the every layer step", () => {
  for (const old of ["why-more", "the-rest", "whole-way"]) {
    assert.deepEqual(P.startFromHash(`#flow/walk/${old}`), { view: "walk", step: "every-layer" });
    assert.equal(P.placeIn(P.stepsFor(full), old), P.placeIn(P.stepsFor(full), "every-layer"));
  }
  const get = globalThis.localStorage.getItem;
  globalThis.localStorage.getItem = (k) => (k === "glassbox.flow.step" ? "the-rest" : null);
  try { assert.equal(P.savedStep(), "every-layer"); } finally { globalThis.localStorage.getItem = get; }
});

test("layer guesses keep leading spaces distinct and chances round like the screen", () => {
  assert.equal(E.wordName("The"), "“The”");
  assert.equal(E.wordName(" The"), "“·The”");
  assert.notEqual(E.wordName("The"), E.wordName(" The"));
  assert.equal(E.wordName("\n"), "a line break");
  assert.equal(E.wordName(" "), "a space");
  assert.equal(E.wordName("\uFFFD"), "part of a character");
  assert.equal(E.share(0.995), "99%+");
  assert.equal(E.share(0.009), "under 1%");
  assert.equal(E.share(0.3864), "39%");
  assert.equal(E.share(Number.NaN), "–");
});

const words = ["the", "sea", "blue", "sand", "end", "reply", "last"].map((label, i) =>
  ({ label, i, special: i === 4, reply: i === 5 }));
const looks = (data) => ({
  at: (s, i) => data[s]?.[i] ?? 0,
  head: (s, i) => data[s]?.[i] == null ? null : (s + i) % 4,
});
test("the clearest look favours a telling reader word and uses a real fallback", () => {
  const d = looks([[.99, .4, .2, .01, 1, .91, 1], [.8, .7, .9]]);
  assert.deepEqual(P.clearestLook(2, 6, words, d), { slot: 1, head: 3, i: 2, w: .9 });
  assert.deepEqual(P.clearestLook(1, 0, words.slice(0, 1), looks([[1]])), { slot: 0, head: 0, i: 0, w: 1 });
  assert.deepEqual(P.clearestLook(0, 6, [], looks([])), { slot: 0, head: 0, i: 6, w: 0 });
  assert.equal(P.clearestLook(1, 6, words, looks([[.8, .02]])).i, 0);
});

test("rows keep required pieces once, select by weight and read in text order", () => {
  assert.deepEqual(P.rowsOf(6, words, (i) => i, [2, 2, 0, 6], 5), [0, 2, 4, 5, 6]);
  assert.deepEqual(P.rowsOf(6, words.slice(1, 3), () => 0, [4]), [1, 2, 4, 6]);
});

test("found keeps a word’s first clear look and returns strong ones in run order", () => {
  const d = looks([[.9, .4], [0, .2, .7], [0, .9], [0, 0, 0, .8, .9, 1], [0, 0, 0, .01]]);
  assert.deepEqual(P.found(5, 6, words, d).map((x) => x.i), [1, 2, 3]);
  assert.deepEqual(P.found(5, 6, words, d, .35, 2).map((x) => x.slot), [1, 3]);
  assert.deepEqual(P.found(1, 6, words, looks([])), []);
});
