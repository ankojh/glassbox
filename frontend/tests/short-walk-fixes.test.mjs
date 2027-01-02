import test, { after } from "node:test";
import assert from "node:assert/strict";
import { load, close } from "./load.mjs";

after(close);

const P = await load("src/flow/walk/plan.ts");
const D = await load("src/flow/walk/data.ts");

test("way back to the short walk persists in sessionStorage and clears cleanly", () => {
  const store = new Map();
  const prev = globalThis.sessionStorage;
  globalThis.sessionStorage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  };
  try {
    assert.equal(P.savedFromShort(), null);
    P.saveFromShort("look");
    assert.equal(P.savedFromShort(), "look");
    // Stays across repeated reads until explicitly cleared.
    assert.equal(P.savedFromShort(), "look");
    P.clearFromShort();
    assert.equal(P.savedFromShort(), null);
  } finally {
    globalThis.sessionStorage = prev;
  }
});

test("invalid stored short-walk return stop reads as null", () => {
  const prev = globalThis.sessionStorage;
  globalThis.sessionStorage = {
    getItem: () => "not-a-stop",
    setItem() {},
    removeItem() {},
  };
  try {
    assert.equal(P.savedFromShort(), null);
  } finally {
    globalThis.sessionStorage = prev;
  }
});

test("lastTokenPhrase formats ordinary words in parentheses and hides line breaks", () => {
  assert.equal(D.lastTokenPhrase("The", false), "the last token (“The”)");
  assert.equal(D.lastTokenPhrase("e", false), "the last token (“e”)");
  assert.equal(D.lastTokenPhrase("\n", false), "the last token");
  assert.equal(D.lastTokenPhrase("<|im_start|>", true), "the last token");
  assert.equal(D.lastTokenPhrase(" ", false), "the last token (a space)");
});
