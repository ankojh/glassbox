import test, { after } from "node:test";
import assert from "node:assert/strict";
import { load, close } from "./load.mjs";

const O = await load("/src/flow/glass/out.ts");
const D = await load("/src/flow/journey/data.ts");
after(close);
const near = (a, b, msg) => assert.ok(Math.abs(a - b) < 1e-9, `${msg ?? ""} ${a} != ${b}`);

test("isLoose is true only when the model's own chances are left alone", () => {
  assert.equal(O.isLoose(O.OWN_CHANCES), true);
  assert.equal(O.isLoose({ ...O.OWN_CHANCES, top_p: 1.2, min_p: -1 }), true);
  for (const change of [{ mode: "greedy" }, { temperature: 0.7 }, { temperature: 1.5 }, { top_k: 50 }, { top_p: 0.95 }, { min_p: 0.05 }])
    assert.equal(O.isLoose({ ...O.OWN_CHANCES, ...change }), false, JSON.stringify(change));
});

const flow = () => ({
  top: [{ id: 10, text: " Paris", p: 0.5, logit: 5 }, { id: 11, text: " the", p: 0.2, logit: 4 }],
  logits: { ids: [10, 11, 12, 13], values: [5, 4, 3, 2], texts: [" Paris", " the", " a"] },
  end: { id: 99, text: "<|im_end|>", p: 0.001, logit: -1, rank: 700 },
});

test("candidateOf reads the model's own numbers", () => {
  const f = flow();
  assert.deepEqual(O.candidateOf(f, 11), { id: 11, text: " the", p: 0.2, logit: 4, rank: 2 });
  // past the listed top: chance worked out from the favourite and the score gap
  const third = O.candidateOf(f, 12);
  assert.deepEqual([third.id, third.text, third.logit, third.rank], [12, " a", 3, 3]);
  near(third.p, 0.5 * Math.exp(-2));
  assert.equal(O.candidateOf(f, 13).text, "#13");
  assert.deepEqual(O.candidateOf(f, 99), f.end);
  assert.notEqual(O.candidateOf(f, 99), f.end); // a copy
  assert.equal(O.candidateOf(f, 500), null);
  assert.equal(O.candidateOf({ ...f, end: null }, 99), null);
});

test("candidates: the best, the picked one and the end marker, once each, by rank", () => {
  const f = flow();
  assert.deepEqual(O.candidates(f, []).map((c) => c.id), [10, 11, 99]);
  assert.deepEqual(O.candidates(f, [13, 10, 99, 13, null, undefined, 500]).map((c) => c.id), [10, 11, 13, 99]);
  assert.deepEqual(O.candidates(f, [12], 1).map((c) => c.id), [10, 12, 99]);
  assert.deepEqual(O.candidates({ ...f, end: null }, []).map((c) => c.id), [10, 11]);
  // the end marker among the best is listed once
  assert.deepEqual(O.candidates({ ...f, end: { ...f.end, id: 10 } }, []).map((c) => c.id), [10, 11]);
});

const stage = (name, alive, rows, extra = {}) => ({ stage: name, alive, top: rows.map(([id, p]) => ({ id, p, text: `w${id}` })), ...extra });
const cfg = (change = {}) => ({ mode: "sample", temperature: 1, top_k: 0, top_p: 1, min_p: 0, ...change });
const ALL = ["raw", "temperature", "top_k", "top_p", "min_p"].map((s) => stage(s, 100, []));
const names = (list) => list.map((s) => s.stage);

test("stagesOn keeps every step of a server record", () => {
  assert.deepEqual(names(O.stagesOn({ usingServer: true, greedy: true, stages: ALL }, cfg())), names(ALL));
});

test("stagesOn checks an estimate's steps against the settings", () => {
  const p = { usingServer: false, greedy: false, stages: ALL };
  assert.deepEqual(names(O.stagesOn(p, cfg())), ["raw"]);
  assert.deepEqual(names(O.stagesOn(p, cfg({ temperature: 0.7 }))), ["raw", "temperature"]);
  assert.deepEqual(names(O.stagesOn(p, cfg({ top_k: 5 }))), ["raw", "top_k"]);
  assert.deepEqual(names(O.stagesOn(p, cfg({ top_p: 0.9, min_p: 0.1 }))), ["raw", "top_p", "min_p"]);
  // with the favourite always taken, none of the four runs
  assert.deepEqual(names(O.stagesOn({ ...p, greedy: true }, cfg({ temperature: 0.7, top_k: 5, top_p: 0.9, min_p: 0.1 }))), ["raw"]);
});

test("standing: a chance, removed, or further down", () => {
  const s = stage("top_k", 50, [[1, 0.6], [2, 0.4]]);
  assert.equal(O.standing(s, 1), 0.6);
  assert.equal(O.standing(stage("x", 5, [[1, 0]]), 1), 0);
  assert.equal(O.standing(s, 7), "further down");
  assert.equal(O.standing(s, 7, 50), "further down");
  assert.equal(O.standing(s, 7, 51), "removed");
  assert.equal(O.standing({ ...s, removedIds: [7] }, 7), "removed");
  assert.equal(O.standing(stage("top_k", 2, [[1, 0.6], [2, 0.4]]), 7), "removed"); // every survivor is listed
});

const word = (id, rank) => ({ id, rank, text: `w${id}`, p: 0.01, logit: 0 });

test("pathOf names the step that took a word out when the rank shows it", () => {
  const stages = [stage("raw", 1000, [[1, 0.5]]), stage("top_k", 50, [[1, 0.9]]), stage("top_p", 1, [[1, 1]])];
  const r = O.pathOf(stages, word(7, 200));
  assert.deepEqual(r.at, ["further down", "removed", "removed"]);
  assert.equal(r.out, true);
  assert.equal(r.by, stages[1]);
  const kept = O.pathOf(stages, word(1, 1));
  assert.deepEqual([kept.at, kept.out, kept.by], [[0.5, 0.9, 1], false, null]);
});

test("pathOf does not name a step it cannot be certain of", () => {
  // a reordering step: the word's own rank no longer says who is cut
  for (const reorder of ["bias", "repetition", "frequency", "no_repeat_ngram", "typical", "xtc"]) {
    const stages = [stage(reorder, 1000, [[1, 0.5]]), stage("top_k", 50, [[1, 0.9]]), stage("top_p", 1, [[1, 1]])];
    const r = O.pathOf(stages, word(7, 200));
    assert.deepEqual(r.at, ["further down", "further down", "removed"], reorder);
    assert.equal(r.out, true);
    assert.equal(r.by, null, reorder);
  }
});

test("pathOf still names the step with reordering when it is certain", () => {
  const first = [stage("bias", 1000, [[1, 0.5]], { removedIds: [7] }), stage("top_k", 50, [[1, 1]])];
  assert.equal(O.pathOf(first, word(7, 3)).by, first[0]);
  const seen = [stage("bias", 1000, [[7, 0.5]]), stage("top_k", 1, [[1, 1]])];
  assert.equal(O.pathOf(seen, word(7, 3)).by, seen[1]);
  const none = O.pathOf([], word(7, 3));
  assert.deepEqual([none.at, none.out, none.by], [[], false, null]);
});

test("lostIn counts what a step took and names what it can", () => {
  const prev = stage("raw", 100, [[1, 0.5], [2, 0.3], [3, 0.2]]);
  assert.deepEqual(O.lostIn(undefined, prev), { n: 0, names: [] });
  assert.deepEqual(O.lostIn(prev, stage("top_k", 2, [[1, 0.6], [2, 0.4]])), { n: 98, names: ["w3"] });
  // the step's own list wins
  assert.deepEqual(O.lostIn(prev, stage("bias", 99, [], { removedText: ["x"], removedIds: [5] })), { n: 1, names: ["x"] });
  // further down is not named as lost, and the count never goes below zero
  assert.deepEqual(O.lostIn(prev, stage("temperature", 101, [[1, 1]])), { n: 0, names: [] });
});

test("lineOf lays the chances end to end with one last stretch for the rest", () => {
  const line = O.lineOf(stage("raw", 100, [[1, 0.5], [2, 0], [3, 0.3]]));
  assert.deepEqual(line.map((s) => s.text), ["w1", "w3", "other"]);
  assert.deepEqual(line.map((s) => s.start), [0, 0.5, 0.8]);
  near(line[2].p, 0.2);
  assert.equal(line[2].id, undefined);
  assert.ok(line.every((s) => s.chosen === false));
  assert.deepEqual(O.lineOf(stage("top_k", 2, [[1, 0.75], [2, 0.25]])).map((s) => s.text), ["w1", "w2"]);
  assert.equal(O.lineOf(stage("top_k", 1, [[1, 0.99995]])).length, 1); // rounding leftovers are not a stretch
});

test("sliceAt finds the word at a point, including both ends", () => {
  const line = O.lineOf(stage("raw", 100, [[1, 0.5], [3, 0.25]]));
  assert.equal(O.sliceAt(line, 0).id, 1);
  assert.equal(O.sliceAt(line, 0.4999999).id, 1);
  assert.equal(O.sliceAt(line, 0.5).id, 3); // an edge belongs to the stretch that starts there
  assert.equal(O.sliceAt(line, 0.75).text, "other");
  assert.equal(O.sliceAt(line, 0.9999999).text, "other");
  assert.equal(O.sliceAt(line, 1).text, "other");
  const full = O.lineOf(stage("top_k", 2, [[1, 0.5], [2, 0.49999999]]));
  assert.equal(O.sliceAt(full, 1).id, 2); // rounding must not leave u without a word
  assert.equal(O.sliceAt([], 0.5), undefined);
});

const slice = (start, p) => ({ start, p, text: "w", chosen: false });

test("zoomOn enlarges only narrow slices", () => {
  assert.equal(O.zoomOn(undefined), null);
  assert.equal(O.zoomOn(slice(0.2, 0.5)), null);
  assert.equal(O.zoomOn(slice(0.2, 0.12)), null);
  assert.equal(O.zoomOn(slice(0.2, 0)), null);
  assert.equal(O.zoomOn(slice(0.2, 0.2), 0.1), null);

  const [a, b] = O.zoomOn(slice(0.5, 0.02));
  near(a, 0.47); near(b, 0.55); // four times as wide, centred
  const left = O.zoomOn(slice(0, 0.02));
  near(left[0], 0); near(left[1], 0.08);
  const right = O.zoomOn(slice(0.98, 0.02));
  near(right[0], 0.92); near(right[1], 1);
  const whole = O.zoomOn(slice(0.1, 0.4), 0.5);
  near(whole[0], 0); near(whole[1], 1);
});

test("zoomOn stays within the line and holds the slice", () => {
  for (const p of [1e-6, 0.001, 0.03, 0.119])
    for (const start of [0, 0.0001, 0.3, 0.5, 1 - p - 0.0001, 1 - p]) {
      const [a, b] = O.zoomOn(slice(start, p));
      assert.ok(a >= 0 && b <= 1 + 1e-12, `${start} ${p}: ${a} ${b}`);
      assert.ok(a <= start + 1e-12 && b >= start + p - 1e-12, `${start} ${p}: ${a} ${b}`);
      near(b - a, 4 * p);
    }
});

test("endState: closed, about to close, or still going", () => {
  const end = { id: 99 };
  const j = (closed, written, chosen, turns = [{ closed }], e = end) => ({ turns, written, flow: { end: e, finished: !!(turns?.at(-1)?.closed && written) }, preview: { chosen } });
  assert.equal(O.endState(j(true, 3, { id: 1 })), "closed");
  assert.equal(O.endState(j(false, 3, { id: 99 })), "about");
  assert.equal(O.endState(j(false, 3, { id: 1 })), null);
  assert.equal(O.endState(j(false, 0, null)), null);
  assert.equal(O.endState(j(false, 0, null, null, null)), null);
  // a closed last turn with nothing written is the text as it was given, not a finished reply
  assert.equal(O.endState(j(true, 0, { id: 1 })), null);
  assert.equal(O.endState(j(true, 0, { id: 99 })), "about");
  // only the last turn counts
  assert.equal(O.endState(j(false, 3, { id: 1 }, [{ closed: true }, { closed: false }])), null);
});

const tokens = (...texts) => texts.map((text, i) => ({ i, id: i, text, special: text.startsWith("<|"), hidden: false }));
const talk = (...texts) => {
  const t = tokens(...texts);
  return { flow: { tokens: t }, turns: D.parseTurns(t) };
};
const turn = (role, ...body) => ["<|im_start|>", role, "\n", ...body, "<|im_end|>", "\n"];

test("talkOf: the last question and the reply so far", () => {
  const open = ["<|im_start|>", "assistant", "\n", "Hel", "lo"];
  assert.deepEqual(O.talkOf(talk(...turn("system", "be brief"), ...turn("user", "first"), ...turn("assistant", "ok"), ...turn("user", "se", "cond"), ...open)),
    { asked: "second", said: "Hello" });
  // a closed reply is told without its end marker
  assert.deepEqual(O.talkOf(talk(...turn("user", "hi"), "<|im_start|>", "assistant", "\n", "yes", "<|im_end|>")), { asked: "hi", said: "yes" });
  // a reply with nothing in it yet
  assert.deepEqual(O.talkOf(talk(...turn("user", "hi"), "<|im_start|>", "assistant", "\n")), { asked: "hi", said: "" });
  assert.deepEqual(O.talkOf(talk("<|im_start|>", "assistant", "\n", "a")), { asked: null, said: "a" });
});

test("talkOf: a last turn that is not a reply, and plain text", () => {
  assert.deepEqual(O.talkOf(talk("<|im_start|>", "user", "\n", "half")), { asked: null, said: "half" });
  assert.deepEqual(O.talkOf(talk("The", " capital", " is")), { asked: null, said: "The capital is" });
  assert.equal(talk("The").turns, null);
});

test("hitPhrase finds a stop phrase in the words written", () => {
  assert.equal(O.hitPhrase("one two three", ["four", "two", "three"]), "two");
  assert.equal(O.hitPhrase("one", ["two"]), null);
  assert.equal(O.hitPhrase("one", ["", 3, null]), null);
  assert.equal(O.hitPhrase("one 3", [3, "3"]), "3");
  assert.equal(O.hitPhrase("", ["a"]), null);
  for (const none of [undefined, null, "one", {}, []]) assert.equal(O.hitPhrase("one", none), null);
});

test("size in everyday units", () => {
  const cases = [
    [0, "0 bytes"], [512, "512 bytes"], [999, "999 bytes"], [1000, "1 KB"], [1500, "1.5 KB"], [12_340, "12.3 KB"],
    [123_456, "123 KB"], [999_499, "999 KB"], [999_500, "1 MB"], [269_000_000, "269 MB"], [1_500_000_000, "1.5 GB"],
    [2e12, "2 TB"], [5e15, "5000 TB"],
  ];
  for (const [bytes, want] of cases) assert.equal(O.size(bytes), want, String(bytes));
});

test("endState: a marker the settings carry on past ends nothing", () => {
  const j = { ignoreEnd: true, turns: [{ closed: true }], written: 3, flow: { finished: true, end: { id: 99 } }, preview: { chosen: { id: 99 } } };
  assert.equal(O.endState(j), null);
  assert.equal(O.endState({ ...j, ignoreEnd: false }), "closed");
});

test("the chance of stopping: the model's own, and the one the settings leave", () => {
  const stage = (stage, top, alive, removedIds = []) => ({ stage, top, alive, removedIds });
  const raw = stage("raw", flow().top, 1000);
  const odds = (preview, cfg = {}) => O.stopOdds({ flow: flow(), cfg: { ...O.OWN_CHANCES, ...cfg }, preview: { usingServer: true, greedy: false, chosen: { id: 10 }, stages: [raw], ...preview } });
  // nothing changed: one chance, said once
  assert.deepEqual(odds({}), { own: 0.001, after: null });
  // banned or cut away
  assert.deepEqual(odds({ stages: [raw, stage("top_k", flow().top, 2, [99])] }).after, { p: 0, below: false });
  // boosted
  assert.deepEqual(odds({ stages: [raw, stage("bias", [{ id: 99, text: "<|im_end|>", p: 0.9 }, ...flow().top], 1000)] }).after, { p: 0.9, below: false });
  // too far down the list to be sent: an upper limit
  assert.deepEqual(odds({ stages: [raw, stage("temperature", flow().top, 1000)] }).after, { p: 0.2, below: true });
  // greedy takes one word, so it is all or nothing
  assert.deepEqual(odds({ greedy: true }).after, { p: 0, below: false });
  assert.deepEqual(odds({ greedy: true, chosen: { id: 99 } }).after, { p: 1, below: false });
  assert.equal(O.stopOdds({ flow: { ...flow(), end: null }, cfg: {}, preview: {} }), null);
});

test("both stop tokens count, and a generated zero closes raw text", () => {
  const stops = [{ id: 99, p: 0.125 }, { id: 0, p: 0.25 }];
  const j = { flow: { end: stops[0], stops, stop_after: 0.25, finished: false }, turns: null, written: 0, cfg: {}, preview: { usingServer: true, stages: [], chosen: { id: 0 } } };
  assert.equal(O.endState(j), "about");
  assert.deepEqual(O.stopOdds(j), { own: 0.375, after: { p: 0.25, below: false } });
  assert.equal(O.endState({ ...j, flow: { ...j.flow, finished: true }, written: 1 }), "closed");
});
