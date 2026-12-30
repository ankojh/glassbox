import test, { after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { load, close } from "./load.mjs";

after(close);

const F = await load("src/flow/walk/StepFrame.tsx");
const D2 = await load("src/flow/walk/look2d.tsx");
const P = await load("src/flow/walk/plan.ts");
const all = Object.assign({}, ...(await Promise.all(["numbers", "problem", "look"].map((f) => load(`src/flow/walk/${f}.tsx`)))).map((m) => m.views));
const HAS = { chat: true, several: true, rope: true, learnedPlaces: true, norm: true, causal: true, neurons: true, attention: true, below: true, above: true, heads: true };
const steps = P.stepsFor(HAS);
const text = (html) => html.replace(/<[^>]*>/g, "").replace(/&amp;/g, "&").replace(/\s+/g, " ");
const at = (id) => ({ step: steps.find((s) => s.id === id), steps, layer: "3", opened: { slot: 0, head: 0 }, j: { model: { heads: 1 }, flow: { layers: [{ layer: -1 }, { layer: 0 }] } }, openPart() {} });

test("the top of every step is one line with the step, its chapter and one closed menu", () => {
  for (const step of steps) {
    const html = renderToString(h(F.WalkTop, { W: at(step.id) }, h("i", null, "views")));
    const line = text(html.match(/<p[^>]*data-testid="walk-progress">(.*?)<\/p>/)[1]);
    assert.equal(line, P.progressOf(steps, step), step.id);
    assert.equal(html.match(/<details/g).length, 1);
    assert.doesNotMatch(html.match(/<details[^>]*>/)[0], /open/);
    assert.equal(html.includes("Start again"), step.id !== "job", step.id);
    const menu = html.slice(html.indexOf("<details"), html.indexOf("</details>"));
    assert.ok(menu.includes("views"));
    for (const c of P.chaptersOf(steps)) assert.ok(menu.includes(`aria-label="Chapter ${c.n}. ${c.name}"`), c.name);
  }
});

test("every step of chapters 1 to 4 leads with its picture: Next comes before the folds, and the words have a question", () => {
  for (const { id, ch } of steps.filter((s) => ["job", "numbers", "problem", "look"].includes(s.ch))) {
    const v = all[id];
    assert.ok(v.lead, id);
    assert.match(v.fold, /\?$/, id);
    assert.ok(v.exact, `${id} has its exact numbers`);
    const fake = { ...v, head: () => ["A", "B"], why: () => "why", what: () => "what", next: () => "on", term: () => ch, value: undefined, exact: () => "exact", picture: () => h("p", null, "the picture") };
    const html = renderToString(h(F.Step, { W: at(id), views: { [id]: fake } }));
    const order = ["<h1", "the picture", "w-next", v.fold.slice(0, 12), "The exact numbers"].map((x) => html.indexOf(x));
    assert.ok(order.every((x) => x >= 0), `${id} ${order}`);
    assert.deepEqual(order, [...order].sort((a, b) => a - b), id);
  }
});

test("a fold beside a picture makes its content only once it is opened", () => {
  let made = 0;
  const html = renderToString(h(F.Extra, { title: "See it in 3D" }, h(() => { made++; return "scene"; })));
  assert.equal(made, 0);
  assert.match(html, /<summary>See it in 3D<\/summary>/);
  for (const f of ["numbers", "problem", "look"]) {
    const src = fs.readFileSync(new URL(`../src/flow/walk/${f}.tsx`, import.meta.url), "utf8");
    const outside = src.replace(/<Extra [\s\S]*?<\/Extra>/g, "").replace(/^import.*$/gm, "");
    assert.doesNotMatch(outside, /<\w*(3D|SpacePicture|NotesPicture|TowerPicture|TurnPicture|ReachPicture|TakePicture|ResidualAddition)\b/, `${f}: 3D stays in its fold`);
  }
});

const lookIds = steps.filter((s) => s.ch === "look").map((s) => s.id);
const searching = (over = {}) => ({ T: 3, pos: 2, me: "“is”", bestName: "“Paris”", best: { i: 1, w: 0.86, score: 11.06, allowed: true }, ...over });
const pathOf = (W, at) => renderToString(h(D2.Path, { W, at }));

test("every step of chapter 4 carries the same path, lit where the step belongs and filled in as answers are found", () => {
  const early = ["level", "equal", "alike"];
  for (const id of lookIds) {
    const html = pathOf(searching(), id), line = text(html);
    assert.equal((html.match(/<li/g) ?? []).length, 6, id);
    assert.match(line, /Which earlier token helps “is” most\?/);
    assert.equal(/is-now/.test(html), !early.includes(id), id);
    const late = lookIds.indexOf(id) >= lookIds.indexOf("scores");
    assert.equal(line.includes("11.06"), late, `${id}: the score shows once it is found`);
    assert.equal(line.includes("86%"), lookIds.indexOf(id) >= lookIds.indexOf("shares"), `${id}: the share shows once it is found`);
    assert.equal(line.includes("Paris"), lookIds.indexOf(id) >= lookIds.indexOf("key"), id);
  }
});

test("the path asks a true question for a token that picks itself, for a single token and before the run is there", () => {
  assert.match(text(pathOf(searching({ best: { i: 2, w: 1, score: 1, allowed: true } }), "query")), /Which token helps “is” most\?/);
  assert.match(text(pathOf(searching({ T: 1, pos: 0 }), "query")), /What does “is” find\?/);
  assert.match(text(pathOf(searching({ best: null, bestName: "" }), "add")), /Which token helps “is” most\?/);
  assert.match(text(pathOf(searching({ best: { i: 1, w: 0, score: 3, allowed: false } }), "scores")), /blocked/);
});

test("question, label and offer have words of their own, and the page says the words are ours", () => {
  const card = (kind) => text(renderToString(h(D2.Card, { kind, owner: "“Paris”", values: [1, -2] })));
  assert.match(card("q"), /Question from “Paris”.*What would help me next\?/);
  assert.match(card("k"), /Label on “Paris”.*what I can help with/);
  assert.match(card("v"), /Offer inside “Paris”.*what you take from me/);
  assert.match(text(renderToString(h(D2.OurWords))), /The words are our reading\. The model wrote only the numbers/);
});

test("heights always show the question, the chosen token and the best one, also outside the shown rows", () => {
  const reach = [1, 5, -2, 3, 0.5, 4];
  const row = (i) => ({ i, name: `“t${i}”`, label: `t${i}`, asks: false });
  const html = renderToString(h(D2.Heights, { W: { sel: 5, best: { i: 1 }, rows: [0, 1, 2, 3, 4].map(row), name: (i) => `“t${i}”` }, size: 17.08, reach: (i) => reach[i] }));
  const line = text(html.replace(/<\/li>/g, " "));
  assert.equal((html.match(/<li/g) ?? []).length, 5);
  for (const part of ["17.08", "t5", "t1", "−2"]) assert.ok(line.includes(part), part);
  assert.match(html, /is-down/);
});
