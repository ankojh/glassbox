import test, { after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { load, close } from "./load.mjs";

after(close);

const F = await load("src/flow/walk/StepFrame.tsx");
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

test("every step of chapters 1 to 3 leads with its picture: Next comes before the folds, and the words have a question", () => {
  for (const { id, ch } of steps.filter((s) => ["job", "numbers", "problem"].includes(s.ch))) {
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
  for (const f of ["numbers", "problem"]) {
    const src = fs.readFileSync(new URL(`../src/flow/walk/${f}.tsx`, import.meta.url), "utf8");
    const outside = src.replace(/<Extra [\s\S]*?<\/Extra>/g, "").replace(/^import.*$/gm, "");
    assert.doesNotMatch(outside, /<\w*(3D|SpacePicture|NotesPicture|TowerPicture)\b/, `${f}: 3D stays in its fold`);
  }
});
