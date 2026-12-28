import test, { after } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { load, close } from "./load.mjs";

const W = await load("/src/flow/glass/way.ts");
const D = await load("/src/flow/journey/data.ts");
after(close);
// Real tokens from the backend tokenizer (backend/lab/tokenizer.py, through /api/flow).
const FX = JSON.parse(readFileSync(new URL("./way.fixtures.json", import.meta.url), "utf8"));
const enc = (s) => [...new TextEncoder().encode(s)];
const texts = ["emoji", "hindi", "chinese", "code", "lines", "long"];

test("bytesOfPiece reads the byte table backwards", () => {
  assert.deepEqual(W.bytesOfPiece("Ġare"), enc(" are"));
  assert.deepEqual(W.bytesOfPiece("Ċ"), [10]);
  assert.deepEqual(W.bytesOfPiece("ĉ"), [9]);
  assert.deepEqual(W.bytesOfPiece("ĠðŁĺ"), [32, 0xf0, 0x9f, 0x98]);
  assert.deepEqual(W.bytesOfPiece(""), []);
  assert.deepEqual(W.bytesOfPiece("<|im_start|>"), enc("<|im_start|>")); // markers are plain ASCII
  assert.equal(W.bytesOfPiece("<|im end|>"), null); // a space is not in the table
  assert.equal(W.bytesOfPiece("日"), null);
});

test("bytesOf prefers the piece and falls back to the text", () => {
  assert.deepEqual(W.bytesOf({ text: "\ufffd", piece: "Ģ" }), W.bytesOfPiece("Ģ"));
  assert.equal(W.bytesOf({ text: "\ufffd", piece: "Ģ" }).length, 1);
  assert.deepEqual(W.bytesOf({ text: " are" }), enc(" are"));
  assert.deepEqual(W.bytesOf({ text: "<|im_end|>", piece: "<|im_end|>" }), enc("<|im_end|>"));
  assert.deepEqual(W.bytesOf({ text: "é", piece: "Ã©" }), enc("é"));
});

test("joined restores every text, including characters cut across tokens", () => {
  for (const k of texts) assert.equal(W.joined(FX[k].tokens), FX[k].text, k);
  // the shown text of a cut token is a replacement character; only the bytes make it whole
  assert.ok(FX.emoji.tokens.some((t) => t.text.includes("\ufffd")));
  assert.equal(W.joined(FX.emoji.tokens.slice(0, 0)), "");
  const emoji = FX.emoji.tokens.filter((t) => W.bytesOf(t).some((b) => b >= 0x80));
  assert.ok(emoji.length >= 2);
});

test("joined of half a character is a replacement character, not a crash", () => {
  const cut = FX.chinese.tokens.find((t) => t.text.includes("\ufffd"));
  assert.match(W.joined([cut]), /\ufffd/);
});

test("wholeText", () => {
  assert.equal(W.wholeText(enc("你好")), "你好");
  assert.equal(W.wholeText([]), "");
  assert.equal(W.wholeText(enc("你").slice(0, 2)), null);
  assert.equal(W.wholeText([0xff]), null);
  assert.equal(W.wholeText([0xef, 0xbb, 0xbf, 65]), "\ufeffA");
});

test("tokens that are one character in several pieces rejoin through wholeText", () => {
  const t = FX.emoji.tokens;
  const i = t.findIndex((x) => x.piece === "Ģ");
  assert.ok(i > 0);
  assert.equal(W.wholeText([...W.bytesOf(t[i - 1]), ...W.bytesOf(t[i])]), " 😀");
});

const chat = FX.chat.tokens;
const flow = { tokens: chat };

test("parseTurns reads roles, content, closure and places", () => {
  const turns = D.parseTurns(chat);
  assert.deepEqual(turns.map((t) => [t.role, t.closed]), [["system", true], ["user", true], ["assistant", true], ["user", true], ["assistant", false]]);
  assert.equal(turns[0].from, 0);
  assert.equal(turns[0].to, 19);
  assert.equal(turns[1].content, "hi 😀");
  assert.equal(turns[2].content, "你好");
  assert.equal(turns[3].content, "ok");
  assert.equal(turns[4].role, "assistant");
  assert.equal(turns[4].content, "");
  assert.equal(turns[4].to, chat.length - 1);
  assert.equal(turns[4].from, chat.length - 4);
});

test("parseTurns: the role name 'assistant' is two tokens and still one role", () => {
  const t = D.parseTurns(chat).at(-1);
  assert.equal(chat[t.from + 1].piece, "ass");
  assert.equal(chat[t.from + 2].piece, "istant");
  assert.equal(t.role, "assistant");
});

test("parseTurns: null without markers, open turn without an end, empty list", () => {
  for (const k of texts) assert.equal(D.parseTurns(FX[k].tokens), null, k);
  assert.equal(D.parseTurns([]), null);
  const open = D.parseTurns(chat.slice(0, 26));
  assert.equal(open.length, 2);
  assert.equal(open[1].closed, false);
  assert.equal(open[1].to, 25);
  assert.equal(open[1].role, "user");
  // two markers in a row: the first turn is empty and left open
  const two = D.parseTurns([chat[0], chat[0]]);
  assert.equal(two.length, 2);
  assert.equal(two[0].closed, false);
  assert.equal(two[0].to, 0);
});

test("originsOf and tally", () => {
  const turns = D.parseTurns(chat);
  const o = W.originsOf(flow, turns);
  assert.equal(o.length, chat.length);
  assert.equal(o[0], "frame");
  assert.equal(o[3], "system"); // "You"
  assert.equal(o[18], "system"); // " Face"
  assert.equal(o[19], "frame"); // <|im_end|>
  assert.deepEqual(o.slice(24, 27), ["you", "you", "you"]);
  assert.equal(o[27], "frame");
  assert.deepEqual(o.slice(33, 37), ["model", "model", "model", "model"]);
  assert.equal(o.at(-1), "frame"); // line break after the open assistant marker
  assert.equal(o.at(-2), "frame");
  const n = W.tally(o);
  assert.equal(n.text, 0);
  assert.equal(n.you + n.system + n.model + n.frame, chat.length);
  assert.deepEqual([n.you, n.model, n.system], [3 + 1, 4, 16]);
});

test("originsOf without turns: markers are frame, the rest is plain text", () => {
  const o = W.originsOf({ tokens: FX.code.tokens }, null);
  assert.ok(o.every((x) => x === "text"));
  const mixed = [{ text: "<|endoftext|>", special: true }, { text: "a", special: false }];
  assert.deepEqual(W.originsOf({ tokens: mixed }, null), ["frame", "text"]);
  assert.deepEqual(W.tally([]), { you: 0, system: 0, model: 0, frame: 0, text: 0 });
});

test("an open turn's last token is still its own content", () => {
  const cut = chat.slice(0, 27); // user turn, never closed
  const turns = D.parseTurns(cut);
  const o = W.originsOf({ tokens: cut }, turns);
  assert.equal(o[26], "you");
});

test("stretches join neighbours of one origin, even a cut character", () => {
  const turns = D.parseTurns(chat);
  const s = W.stretches(flow, W.originsOf(flow, turns));
  assert.equal(s.reduce((n, x) => n + x.to - x.from + 1, 0), chat.length);
  for (let k = 1; k < s.length; k++) {
    assert.equal(s[k].from, s[k - 1].to + 1);
    assert.notEqual(s[k].origin, s[k - 1].origin);
  }
  assert.equal(s.find((x) => x.origin === "you" && x.from === 24).text, "hi 😀");
  assert.equal(s.find((x) => x.origin === "model" && x.from === 33).text, "你好");
  assert.deepEqual(W.stretches({ tokens: [] }, []), []);
});

test("wordsOf: every token belongs to some word and the text is rebuilt", () => {
  for (const k of texts) {
    const t = FX[k].tokens, hi = t.length - 1;
    const words = W.wordsOf(t, 0, hi);
    assert.equal(words.map((w) => w.text).join(""), W.joined(t), k);
    const seen = new Set();
    for (const w of words) {
      assert.ok(w.from <= w.to, k);
      for (let i = w.from; i <= w.to; i++) seen.add(i);
      if (w.pick !== null) assert.ok(w.pick >= w.from && w.pick <= w.to, `${k} ${w.text}`);
      else assert.match(w.text, /^\s+$/);
    }
    assert.equal(seen.size, t.length, k);
  }
});

test("wordsOf: plain words, white space with nothing to pick", () => {
  const t = [{ text: "The", piece: "The" }, { text: " cat", piece: "Ġcat" }, { text: " sat", piece: "Ġsat" }];
  const w = W.wordsOf(t, 0, 2);
  assert.deepEqual(w.map((x) => x.text), ["The", " ", "cat", " ", "sat"]);
  assert.deepEqual(w.filter((x) => x.pick === null).length, 2);
  assert.deepEqual(w.filter((x) => x.pick !== null).map((x) => x.pick), [0, 1, 2]);
});

test("wordsOf: Chinese picks every character; one character in two tokens is one word", () => {
  const t = FX.chinese.tokens;
  const words = W.wordsOf(t, 0, t.length - 1).filter((w) => w.pick !== null);
  const chars = [...FX.chinese.text].filter((c) => /\p{Script=Han}/u.test(c));
  assert.equal(words.filter((w) => /\p{Script=Han}/u.test(w.text)).length, chars.length);
  // a character that was cut over two tokens
  const split = words.find((w) => w.to > w.from);
  assert.ok(split, "some character spans two tokens");
  assert.equal([...split.text].length, 1);
});

test("wordsOf: an emoji cut across tokens is one word", () => {
  const t = FX.emoji.tokens;
  const w = W.wordsOf(t, 0, t.length - 1);
  const e = w.find((x) => x.text === "😀");
  assert.ok(e && e.to > e.from, JSON.stringify(w));
  assert.ok(e.pick >= e.from && e.pick <= e.to);
});

test("wordsOf: Hindi stays together as words", () => {
  const t = FX.hindi.tokens;
  const w = W.wordsOf(t, 0, t.length - 1).filter((x) => x.pick !== null).map((x) => x.text);
  assert.deepEqual(w, ["नमस्ते", "दुनिया"]);
});

test("wordsOf: code indentation and line breaks are white space", () => {
  const t = FX.code.tokens;
  const w = W.wordsOf(t, 0, t.length - 1);
  assert.ok(w.some((x) => x.pick === null && x.text.includes("\n")));
  assert.ok(w.some((x) => x.text === "\n    "));
  assert.ok(w.every((x) => x.pick === null || !/^\s+$/.test(x.text)));
  const l = W.wordsOf(FX.lines.tokens, 0, FX.lines.tokens.length - 1);
  assert.deepEqual(l.map((x) => x.text), ["one", "\n\n", "two", "\r\n", "three", "\n"]);
});

test("wordsOf over a sub-range keeps absolute places", () => {
  const t = chat;
  const w = W.wordsOf(t, 24, 26);
  assert.equal(w[0].text, "hi");
  assert.equal(w[0].from, 24);
  assert.equal(w.at(-1).to, 26);
  assert.deepEqual(W.wordsOf(t, 5, 4), []);
});

test("wordsOf on 900+ tokens is complete and fast", () => {
  const t = FX.long.tokens;
  assert.ok(t.length >= 900);
  const t0 = performance.now();
  const w = W.wordsOf(t, 0, t.length - 1);
  assert.ok(performance.now() - t0 < 1000);
  assert.equal(w.map((x) => x.text).join(""), FX.long.text);
  assert.equal(w.filter((x) => x.text === "fox").length, 100);
});

test("windowAround", () => {
  assert.deepEqual(W.windowAround(5, 2, 10), [0, 5]);
  assert.deepEqual(W.windowAround(0, 0, 10), [0, 0]);
  assert.deepEqual(W.windowAround(1000, 500, 100), [450, 550]);
  assert.deepEqual(W.windowAround(1000, 0, 100), [0, 100]);
  assert.deepEqual(W.windowAround(1000, 999, 100), [900, 1000]);
  assert.deepEqual(W.windowAround(1000, 120, 100, 50), [50, 150]); // already inside: stays
  assert.deepEqual(W.windowAround(1000, 400, 100, 50), [350, 450]); // outside: recentred
  const [a, b] = W.windowAround(1000, 5, 100, 5000);
  assert.ok(a <= 5 && 5 < b && b - a === 100);
  assert.deepEqual(W.windowAround(1000, 20, 100, -7), [0, 100]);
});

test("repeats: words first, punctuation, then markers and spaces; most frequent first", () => {
  const t = FX.chat.tokens;
  const r = W.repeats(t);
  assert.ok(r.every((x) => x.places.length > 1));
  const kinds = r.map((x) => (x.special || !x.text.trim() ? 2 : /[\p{L}\p{N}]/u.test(x.text) ? 0 : 1));
  assert.deepEqual(kinds, [...kinds].sort((a, b) => a - b));
  assert.ok(r.some((x) => x.text === "user" || x.text === "ass" || x.text === "istant"));
  const marker = r.find((x) => x.text === "<|im_start|>");
  assert.equal(marker.places.length, 5);
  assert.equal(marker.special, true);
  assert.deepEqual(W.repeats([{ id: 1, text: "a", special: false }, { id: 2, text: "b", special: false }]), []);
  const long = W.repeats(FX.long.tokens);
  assert.equal(long[0].places.length >= 100, true);
});

test("formsOf", () => {
  assert.deepEqual(new Set(W.formsOf(" cat")), new Set([" cat", "cat", " Cat", "Cat"]));
  assert.deepEqual(new Set(W.formsOf("The")), new Set([" The", "The", " the", "the"]));
  assert.deepEqual(W.formsOf("é"), []);
  assert.deepEqual(W.formsOf(" 12"), []);
  assert.deepEqual(W.formsOf("a"), []);
  assert.deepEqual(W.formsOf(","), []);
  assert.deepEqual(W.formsOf(""), []);
  assert.deepEqual(W.formsOf("\n"), []);
  assert.deepEqual(W.formsOf("don't"), []);
  assert.ok(W.formsOf("नमस्ते").length === 0);
  assert.equal(new Set(W.formsOf("DOG")).has(" Dog"), true);
  assert.equal(new Set(W.formsOf(" über")).has(" Über"), true);
});

test("madeIn", () => {
  assert.equal(W.madeIn({ parts: ["as", "s"], merged: ["as", "s"], rank: 3 }), "ass");
  assert.equal(W.madeIn({ parts: ["a"], merged: null, rank: null }), null);
});

test("findPicked: by place, by who, and what survives an edit", () => {
  const toks = [{ uid: 10 }, { uid: 11 }, { uid: 12 }];
  assert.equal(D.findPicked(toks, null), null);
  assert.equal(D.findPicked(toks, { i: 2 }), 2);
  assert.equal(D.findPicked(toks, { i: 3 }), null);
  assert.equal(D.findPicked([], { i: 0 }), null);
  // same word, moved (text grew by one at the front)
  assert.equal(D.findPicked([{ uid: 9 }, ...toks], { i: 1, uid: 11 }), 2);
  // same word, same place
  assert.equal(D.findPicked(toks, { i: 1, uid: 11, before: 10 }), 1);
  // the word was replaced by another one: its neighbour before is still there, so the place is kept
  assert.equal(D.findPicked([{ uid: 10 }, { uid: 99 }, { uid: 12 }], { i: 1, uid: 11, before: 10 }), 1);
  // replaced and the neighbour before changed too: lost
  assert.equal(D.findPicked([{ uid: 5 }, { uid: 99 }, { uid: 12 }], { i: 1, uid: 11, before: 10 }), null);
  // no neighbour remembered (the first token): lost once replaced
  assert.equal(D.findPicked([{ uid: 99 }, { uid: 12 }], { i: 0, uid: 10 }), null);
  // text shortened so the place no longer exists
  assert.equal(D.findPicked([{ uid: 10 }], { i: 2, uid: 12, before: 11 }), null);
  // text grew by one at the end: the picked word keeps its place
  assert.equal(D.findPicked([...toks, { uid: 13 }], { i: 2, uid: 12, before: 11 }), 2);
  // the very first slot can never be recovered by place
  assert.equal(D.findPicked([{ uid: 77 }], { i: 0, uid: 10, before: undefined }), null);
});

test("findPicked on 900+ tokens", () => {
  const toks = FX.long.tokens.map((_, i) => ({ uid: 1000 + i }));
  assert.equal(D.findPicked(toks, { i: 950, uid: 1950, before: 1949 }), 950);
  const grown = [{ uid: 1 }, ...toks];
  assert.equal(D.findPicked(grown, { i: 950, uid: 1950, before: 1949 }), 951);
});

test("shorten cuts a long text between words, and never through a character", () => {
  const [head, tail] = W.shorten("the quick brown fox jumps over a lazy dog. ".repeat(40).trim());
  assert.ok(head.length <= 150 && /(^| )(the|quick|brown|fox|jumps|over|a|lazy|dog\.)$/.test(head), head);
  assert.ok(tail.length <= 90 && /^(the|quick|brown|fox|jumps|over|a|lazy|dog\.) /.test(tail), tail);
  assert.equal(W.shorten("one two three four", 9, 0)[1], "");
  for (const pad of ["", "a"]) for (const part of W.shorten(pad + "😀".repeat(400))) assert.ok(part.isWellFormed() && part.length > 80);
  assert.equal(W.shorten("你好世界".repeat(100))[0].length, 150);
});

test("rareChars shows at most two characters of a script", () => {
  assert.deepEqual(W.rareChars("Hi 😀 नमस्ते दुनिया, 你好世界。 x + 1"), ["😀", "न", "म", "你", "好"]);
  assert.deepEqual(W.rareChars("plain (code) + 1"), []);
  assert.equal(W.rareChars("éà дж αβ 你好 नम 😀🎉").length, 6);
});
