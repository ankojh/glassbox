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
const L = await load("src/flow/walk/look.tsx");
const all = Object.assign({}, ...(await Promise.all(["numbers", "problem", "look", "think", "every", "choose"].map((f) => load(`src/flow/walk/${f}.tsx`)))).map((m) => m.views));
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

test("every step of chapters 1 to 8 leads with its picture: Next comes before the folds, and the words have a question", () => {
  for (const { id, ch } of steps) {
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
  for (const f of ["numbers", "problem", "look", "think", "every", "choose"]) {
    const src = fs.readFileSync(new URL(`../src/flow/walk/${f}.tsx`, import.meta.url), "utf8");
    const outside = src.replace(/<Extra [\s\S]*?<\/Extra>/g, "").replace(/^import.*$/gm, "");
    assert.doesNotMatch(outside, /<\w*(3D|SpacePicture|NotesPicture|TowerPicture|TurnPicture|ReachPicture|TakePicture|ResidualAddition|FieldPicture)\b/, `${f}: 3D stays in its fold`);
  }
});

const lookIds = steps.filter((s) => s.ch === "look").map((s) => s.id);
const searching = (over = {}) => ({ steps, j: { flow: { tokens: ["Hi", "Paris", "is"].map((t) => ({ text: t })) } }, T: 3, pos: 2, me: "“is”", bestName: "“Paris”", best: { i: 1, w: 0.86, score: 11.06, allowed: true }, ...over });
const pathOf = (W, at) => renderToString(h(D2.Path, { W, at }));

test("every step of chapter 4 carries the same path, lit where the step belongs and filled in as answers are found", () => {
  const early = ["level", "equal", "alike"];
  for (const id of lookIds) {
    const html = pathOf(searching(), id), line = text(html);
    assert.equal((html.match(/<li/g) ?? []).length, 6, id);
    assert.match(line, /Which earlier token does “is” look at most\?/);
    assert.equal(/is-now/.test(html), !early.includes(id), id);
    const late = lookIds.indexOf(id) >= lookIds.indexOf("scores");
    assert.equal(line.includes("11.06"), late, `${id}: the score shows once it is found`);
    assert.equal(line.includes("86%"), lookIds.indexOf(id) >= lookIds.indexOf("shares"), `${id}: the share shows once it is found`);
    assert.equal(line.includes("Paris"), lookIds.indexOf(id) >= lookIds.indexOf("key"), id);
  }
});

test("the path asks a true question for a token that picks itself, for a single token and before the run is there", () => {
  assert.match(text(pathOf(searching({ best: { i: 2, w: 1, score: 1, allowed: true } }), "query")), /Which token does “is” look at most\?/);
  assert.match(text(pathOf(searching({ T: 1, pos: 0 }), "query")), /What can “is” look at\?/);
  assert.match(text(pathOf(searching({ best: null, bestName: "" }), "add")), /Which token does “is” look at most\?/);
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

test("a line break is named where chapter 4 starts, and only there", () => {
  const breaks = { me: "“↵”", last: "the last token", j: { flow: { tokens: ["Hi", "Paris", "\n"].map((t) => ({ text: t })) } } };
  for (const id of lookIds) {
    assert.equal(/↵ is a line break\./.test(text(pathOf(searching(breaks), id))), id === lookIds[0], id);
    assert.doesNotMatch(text(pathOf(searching(), id)), /line break/, id);
  }
});

// Seven tokens. The largest share (token 0) hands over little, so the server's list by size leaves it out.
const shares = [.4, .15, .14, .13, .12, .05, .01], lengths = [.1, 6, 5, 4, 3, 2, 1];
const offer = (i) => [0, 1, 2].map((k) => (k === i % 3 ? lengths[i] : 0));
const mixed = [0, 1, 2].map((k) => shares.reduce((a, w, i) => a + w * offer(i)[k], 0));
const names = ["The", "a", "b", "c", "d", "e", "is"];
const taking = (sel, over = {}) => {
  const rows = names.map((_, i) => ({ i, part: offer(i).map((v) => v * shares[i]) })).sort((a, b) => Math.hypot(...b.part) - Math.hypot(...a.part)).slice(0, 5);
  return {
    steps, T: 7, pos: 6, sel, me: "“is”", best: { i: 0, w: shares[0], score: 1, allowed: true }, bestName: "“The”", name: (i) => `“${names[i]}”`,
    opened: { slot: 0, head: 0 }, has: { several: true, heads: true }, dim: 576,
    match: { slot: 0, head: 0, i: sel, w: shares[sel], value: offer(sel) },
    ins: { slot: 0, head: 0, query: { keys: shares.map((w, i) => ({ i, w })), blend: { rows, rest_n: 2, rest_w: .06 }, best_value: offer(0), own_value: offer(6), mixed, used: mixed, mixed_norm: 1, used_norm: 1 } },
    ...over,
  };
};

test("the sum always shows the largest share first, then the largest other parts, and the token the reader picked", () => {
  assert.ok(!taking(0).ins.query.blend.rows.some((r) => r.i === 0), "the case under test: the largest share is not in the list by size");
  assert.deepEqual(L.takeRows(taking(0)).map((r) => r.i), [0, 1, 2]);
  assert.deepEqual(L.takeRows(taking(5)).map((r) => r.i), [0, 1, 5], "a picked token takes the place of the smallest");
  assert.deepEqual(L.takeRows(taking(6)).map((r) => r.i), [0, 1, 6]);
  for (const sel of [0, 5, 6]) for (const { i, part } of L.takeRows(taking(sel)))
    part.forEach((v, k) => assert.ok(Math.abs(v - shares[i] * offer(i)[k]) < 1e-9, `token ${i} hands over its own part`));
});

test("the exact numbers name the label and offer set of the head the reader looks at", () => {
  const W = { T: 7, pos: 6, opened: { slot: 0, head: 0 }, ins: { slot: 0, head: 0, dims: { heads: 4, kv_heads: 2 }, heads: [0, 1, 2, 3].map((n) => ({ head: n, kv_head: n >> 1 })) } };
  assert.match(text(renderToString(h(L.HeadSet, { W }))), /Head 0 uses label and offer set 0, shared with head 1\./);
  // The server render reads the store's first state, so the look itself is checked through the function behind it.
  assert.equal(L.headSetText(W.ins.heads, 3), "Head 3 uses label and offer set 1, shared with head 2.");
  assert.equal(L.headSetText([{ head: 0, kv_head: 0 }], 0), "Head 0 uses label and offer set 0, which no other head uses.");
});

// The line under a picture, for a walk made by hand.
const lineOf = (id, W) => text(renderToString(h(all[id].picture, { W })).match(/<p class="w-line[^>]*>(.*?)<\/p>/s)?.[1] ?? "");
const flow = { version: { model_revision: "r" }, tokens: names.map((t, i) => ({ id: i, text: t })) };

test("the clock says how far its own hand turns, and speaks of going round only when it does", () => {
  const turning = (speed, sel) => ({ ...taking(sel), j: { flow }, rows: [], ins: { ...taking(sel).ins, query: { keys: names.map((_, i) => ({ i, w: 0, position: i * 2 })) }, rope: { enabled: true, speeds: [speed], n_pairs: 1 } } });
  const fast = lineOf("position", turning(1, 1));
  assert.match(fast, /Each place turns this hand 57° further\. After 10 places it has gone round more than once, and the two hands end up 147° apart/);
  assert.match(lineOf("position", turning(1, 4)), /After 4 places that makes 229°, so the shorter way round the two hands are 131° apart/);
  const slow = lineOf("position", turning(.01, 1));
  assert.match(slow, /turns this hand 0\.57° further\. After 10 places the two hands are 5\.73° apart/);
  assert.doesNotMatch(slow, /more than once/);
});

test("with one head, the last table speaks of one head", () => {
  const joining = (heads) => ({ ...taking(0), j: { flow, model: { heads } }, has: { several: true, heads: heads > 1 }, ins: { slot: 0, head: 0, dims: { heads, kv_heads: heads, head_dim: 64 }, checks: { heads_sum: true }, output: { joined: Array(heads).fill([1, 2]), joined_norms: Array(heads).fill(1), parts: Array.from({ length: heads }, (_, head) => ({ head, toward: 1, norm: 1 })), strip: [1, 2], norm: 1, bias_norm: null } } });
  assert.match(lineOf("join", joining(9)), /^9 heads gave 64 numbers each\. One more table makes one list of 576 numbers, the same length as the notes\./);
  const one = joining(1), v = all.join;
  assert.match(lineOf("join", one), /^The head gave 64 numbers\./);
  for (const part of [renderToString(h(v.picture, { W: one })), renderToString(h("p", null, v.why(one))), renderToString(h("p", null, v.what(one)))])
    assert.doesNotMatch(text(part), /each head|heads|end to end/i);
});

test("recap links every chapter from text to next token, names next places, and folds the step list", () => {
  const W = {
    ...at("recap"),
    T: 4, pos: 3, layers: 2, dim: 8, vocab: 100, prompt: "Hi", acts: { busy: false },
    j: { full: null, written: 0, last: { id: 1, text: "!" }, flow: { tokens: [{ text: "Hi" }], run_end: null, top: [{ id: 2, text: " there", p: 0.6, logit: 1 }] }, model: { gated: true }, preview: { greedy: false, alive: 2, approximate: false, usingServer: true, rows: [] } },
    openPart() {}, write() {},
  };
  const html = renderToString(h(all.recap.picture, { W }));
  for (const c of P.chaptersOf(steps)) assert.ok(html.includes(`href="${P.walkHash(c.steps[0].id)}"`), c.name);
  for (const phrase of ["Change something", "See how models are made", "Explore by topic", `All ${steps.length} steps`]) {
    assert.ok(html.includes(phrase), phrase);
  }
  assert.doesNotMatch(html.match(/<details class="w-extra"[^>]*>/)?.[0] ?? "", /open/);
});

test("settings leads with before-and-after bars and folds the stages away", () => {
  const top = { id: 1, text: " Paris", p: 0.6, logit: 2 };
  const row2 = { id: 2, text: " London", p: 0.4, logit: 1.5 };
  const W = {
    ...at("settings"),
    T: 3, pos: 2, vocab: 100, acts: { busy: false, loosen() {}, restore: null, drawAgain() {}, canAdd: true, playing: false, add() {}, play() {}, stop() {} },
    j: {
      cfg: { temperature: 0.8, top_k: 0, top_p: 1, min_p: 0 },
      flow: { top: [top, row2], tokens: [{ text: "Capital" }] },
      preview: { greedy: false, alive: 2, approximate: false, usingServer: true, rows: [{ ...top, p: 0.7 }, { ...row2, p: 0.3 }], stages: [{ stage: "raw", alive: 100, top: [top, row2] }, { stage: "temperature", alive: 2, top: [{ ...top, p: 0.7 }] }] },
    },
    openPart() {},
  };
  const html = renderToString(h(all.settings.picture, { W }));
  assert.ok(html.includes("Before your settings") && html.includes("After your settings"));
  assert.ok(html.indexOf("wc-before-after") < html.indexOf("See each setting stage by stage"));
  assert.doesNotMatch(html.match(/<details class="w-extra"[^>]*>/)?.[0] ?? "", /open/);
});

test("fold keeps norm sizes out of the main picture and explains why they do not add up in exact numbers", () => {
  const W = {
    ...at("fold"),
    T: 3, pos: 2, dim: 4, me: "“is”", mlp: null,
    ins: {
      slot: 0, head: 0, mlp: { kind: "other", experts: 4, top_k: 1 },
      stream: {
        mid: { strip: [1, 2], norm: 114, top: [{ id: 1, text: " a", p: 0.5 }] },
        mlp: { strip: [0.5, -1], norm: 34.8, cos: 0, angle_deg: 90 },
        post: { strip: [1.5, 1], norm: 129, top: [{ id: 1, text: " a", p: 0.6 }] },
        sample: [[0, 0, 1, 0.5, 1.5]],
      },
    },
  };
  const pic = text(renderToString(h(all.fold.picture, { W })));
  assert.doesNotMatch(pic, /114|34\.8|129/);
  const exact = text(renderToString(h("div", null, all.fold.exact(W))));
  assert.match(exact, /114.*34\.8.*129/);
  assert.match(exact, /Sizes don’t simply add up, because the lists point different ways\./);
});
