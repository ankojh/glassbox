import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { close, load } from "./load.mjs";

let Page, Fold, openAround, focusOn, ownText, withOwnText, ownTokens, commandItems, searchItems, closestItems, searchLearn, EVERYDAY, CONCEPTS, sectionsOf;
before(async () => {
  ({ Page, Fold } = await load("/src/shell/Page.tsx"));
  ({ openAround, focusOn } = await load("/src/shell/followSection.ts"));
  ({ ownText, withOwnText, ownTokens } = await load("/src/lib/ownText.ts"));
  ({ commandItems, searchItems, closestItems } = await load("/src/shell/CommandPalette.tsx"));
  ({ searchLearn } = await load("/src/lib/catalog.ts"));
  ({ EVERYDAY } = await load("/src/lib/everyday.ts"));
  ({ CONCEPTS } = await load("/src/concepts.ts"));
  ({ sectionsOf } = await load("/src/shell/sections.ts"));
});
after(() => close());
const clean = (html) => html.replace(/<!--.*?-->/g, "");

test("a page shows its sentence, picture and next step before its closed folds", () => {
  const html = clean(renderToString(h(Page, { tab: "tokens", sentence: "SENTENCE", picture: h("i", null, "PICTURE"), next: h("button", null, "NEXT") },
    h(Fold, { id: "bpe", hint: "HINT", holds: ["vocabulary", "try-text"] }, "INSIDE"))));
  const at = ["<h1", "SENTENCE", "PICTURE", "NEXT", "data-sections-of=\"tokens\"", "<details"].map((s) => html.indexOf(s));
  assert.deepEqual(at, [...at].sort((a, b) => a - b));
  assert.ok(at.every((i) => i >= 0), JSON.stringify(at));
  const fold = html.slice(html.indexOf("<details"));
  assert.match(fold, /^<details class="fold" data-section="bpe" data-holds="vocabulary try-text"><summary><h2>/);
  assert.ok(fold.includes(sectionsOf("tokens").find((s) => s.id === "bpe").label) && fold.includes("HINT"));
  assert.ok(!html.includes("INSIDE"), "a closed fold makes nothing");
});

test("a fold that has something to show starts open", () => {
  const html = clean(renderToString(h(Fold, { title: "Changes", openWhen: true }, "INSIDE")));
  assert.match(html, /<details class="fold" open=""/);
  assert.ok(html.includes("INSIDE") && html.includes("<h2>Changes</h2>"));
});

test("focus opens every closed fold around its target first", () => {
  const outer = { open: false, closest: () => (outer.open ? null : outer) };
  const inner = { open: false, closest: () => (!inner.open ? inner : outer.closest()) };
  const log = [];
  const el = { tagName: "H3", tabIndex: 0, hasAttribute: () => false, closest: () => inner.closest(), focus: () => log.push([inner.open, outer.open, el.tabIndex]) };
  focusOn(el);
  assert.deepEqual(log, [[true, true, -1]]);
  const title = { tagName: "SUMMARY", tabIndex: 0, hasAttribute: () => false, closest: () => null, focus() {} };
  focusOn(title);
  assert.equal(title.tabIndex, 0, "the title of a fold stays in the Tab order");
  openAround(title);
});

test("the reader's own words are found and replaced without touching the rest of the chat", () => {
  const chat = { mode: "chat", raw: "old raw", messages: [{ role: "user", content: "first" }, { role: "assistant", content: "yes" }, { role: "user", content: "last" }, { role: "assistant", content: "ok" }] };
  assert.equal(ownText(chat), "last");
  const next = withOwnText(chat, "new");
  assert.deepEqual(next.messages.map((m) => m.content), ["first", "yes", "new", "ok"]);
  assert.equal(chat.messages[2].content, "last");
  assert.deepEqual(withOwnText({ mode: "chat", raw: "", messages: [{ role: "system", content: "s" }] }, "hi").messages, [{ role: "system", content: "s" }, { role: "user", content: "hi" }]);
  const raw = { ...chat, mode: "raw" };
  assert.equal(ownText(raw), "old raw");
  assert.deepEqual(withOwnText(raw, "x"), { ...raw, raw: "x" });
  assert.equal(ownText(undefined), "");
});

test("the picture holds only the tokens of the reader's latest words", () => {
  const template = { start: "<s>", after_role: "\n", end: "<e>" };
  const toks = (...texts) => texts.map((text, i) => ({ i, uid: i, text, src: text.startsWith("GEN") ? "gen" : "prompt" }));
  const tokens = toks("<s>", "user", "\n", "a", "<e>", "\n", "<s>", "user", "\n", "The", " sea", "<e>", "\n", "<s>", "assistant", "\n", "GEN1", "<e>");
  const texts = (list) => list.map((t) => t.text);
  assert.deepEqual(texts(ownTokens(tokens, { mode: "chat", messages: [] }, template)), ["The", " sea"]);
  assert.deepEqual(texts(ownTokens(toks("x", "y", "GEN"), { mode: "raw", raw: "xy" }, template)), ["x", "y"]);
  // With a template that cannot be told apart, everything that was written is shown.
  assert.deepEqual(texts(ownTokens(toks("x", "y", "GEN"), { mode: "chat", messages: [] }, null)), ["x", "y"]);
});

test("everyday questions lead to the topic that answers them, in command search and in Learn", () => {
  const items = commandItems(undefined, null), ids = new Set(CONCEPTS.map((c) => c.id)), missed = [];
  for (const [id, questions] of Object.entries(EVERYDAY)) {
    assert.ok(ids.has(id), `no topic ${id}`);
    for (const q of questions) {
      const found = searchItems(items, q);
      if (!found.slice(0, 3).some((i) => i.id === `topic:${id}`)) missed.push(`${q} -> ${found.slice(0, 3).map((i) => i.id)}, not ${id}`);
      if (!searchLearn(q, []).concepts.slice(0, 2).some((x) => x.item.id === id)) missed.push(`Learn: ${q}`);
    }
  }
  assert.deepEqual(missed, []);
  assert.equal(searchItems(items, "Why does it make things up?")[0].id, "topic:llm");
});

test("a search without a match offers Learn and the closest topics", () => {
  const items = commandItems(undefined, null), ids = (q) => closestItems(items, q).map((i) => i.id);
  for (const q of ["qzxqzxvv", "temprature", "my embeddings zzzz"]) {
    assert.deepEqual(searchItems(items, q), [], q);
    assert.equal(ids(q)[0], "tab:learn");
    assert.equal(ids(q).length, 5);
  }
  assert.equal(ids("temprature")[1], "topic:temperature");
  assert.equal(ids("my embeddings zzzz")[1], "topic:embedding");
});
