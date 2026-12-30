import assert from "node:assert/strict";
import fs from "node:fs";
import { after, before, test } from "node:test";
import { close, load } from "./load.mjs";

let defaultToken, useLab;
before(async () => {
  ({ defaultToken } = await load("/src/tabs/Embeddings.tsx"));
  ({ useLab } = await load("/src/store.ts"));
});
after(() => close());

const toks = (...texts) => texts.map((text, i) => ({ uid: i + 1, i, id: i + 10, text }));
const chat = toks("<|im_start|>", "user", "\n", "Write", " about", " the", " ocean", ".", "<|im_end|>", "\n", "<|im_start|>", "ass", "istant", "\n");

test("Embeddings starts on the last real word of a chat, not on a marker or a line break", () => {
  assert.equal(defaultToken(chat).text, " ocean");
  assert.equal(defaultToken(toks("?", "\n")).text, "\n", "without any word the last token is still there");
  assert.equal(defaultToken([]), null);
});

test("a token or head counts as picked only once somebody picked it", () => {
  const s = () => useLab.getState();
  const state = (tokens) => ({ tokens, revision: 1, knobs: {}, cache: {}, interventions: [] });
  s().setState(state(chat));
  assert.equal(s().selPos, chat.length - 1);
  assert.deepEqual([s().pickedToken, s().pickedHead], [false, false]);
  s().select({ selLayer: 3 });
  assert.deepEqual([s().pickedToken, s().pickedHead], [false, true]);
  s().select({ selPos: 12 });
  assert.equal(s().pickedToken, true);
  s().setState(state(chat.slice(0, 5)));
  assert.deepEqual([s().selPos, s().pickedToken], [4, false], "a shorter text starts over");
});

test("no store selector makes a new list or object each time, which would render without end", () => {
  const bad = [];
  const walk = (dir) => { for (const f of fs.readdirSync(dir, { withFileTypes: true })) {
    const at = `${dir}/${f.name}`;
    if (f.isDirectory()) walk(at);
    else if (/\.tsx?$/.test(f.name)) for (const m of fs.readFileSync(at, "utf8").matchAll(/use(?:Lab|Ui)\(\((\w+)\) => (?:[^()\n]*(?:\?\?|\|\|) *(?:\[\]|\{\})|\[|\(\{)/g)) bad.push(`${f.name}: ${m[0]}`);
  } };
  walk(new URL("../src", import.meta.url).pathname);
  assert.deepEqual(bad, []);
});
