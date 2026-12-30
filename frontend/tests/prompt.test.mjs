// The reader's own text: read from the live context, sent one at a time, and never lost while it is on its way.
import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { close, load } from "./load.mjs";

let ownInput, withOwnText, startDraft, sendable, rebaseDraft, sendText, waitReason, useLab, moveChip;
before(async () => {
  ({ ownInput, withOwnText } = await load("/src/lib/ownText.ts"));
  ({ startDraft, sendable, rebaseDraft, sendText, waitReason } = await load("/src/lib/promptDraft.ts"));
  ({ useLab } = await load("/src/store.ts"));
  ({ moveChip } = await load("/src/components/cellMoves.ts"));
});
after(() => close());

const chatML = { start: "<|im_start|>", after_role: "\n", end: "<|im_end|>", after_end: "\n", default_system: "SYS", generation_prompt: true };
/** Tokens split at spaces and markers. A part "gen:..." was written by the model. `text` can differ from the tokens, as with an emoji. */
const live = (compose, parts, text) => {
  const tokens = parts.flatMap((p) => {
    const gen = p.startsWith("gen:");
    return (gen ? p.slice(4) : p).split(/(<\|im_\w+\|>|\n| (?=\S))/).filter(Boolean).map((t) => ({ text: t, src: gen ? "gen" : "prompt" }));
  }).map((t, i) => ({ ...t, i, uid: i }));
  return { compose, tokens, text: text ?? tokens.map((t) => t.text).join("") };
};
const chat = (...messages) => ({ mode: "chat", raw: "", messages: messages.map(([role, content]) => ({ role, content })) });
const turn = (role, content) => `<|im_start|>${role}\n${content}<|im_end|>\n`;
const opened = "<|im_start|>assistant\n";
const texts = (list) => list.map((t) => t.text).join("");
const said = (c) => c.messages.map((m) => `${m.role}: ${m.content}`);

test("text and tokens come from the same message, also after Reply as user", () => {
  const saved = chat(["user", "The sea"]);
  const first = [turn("system", "SYS"), turn("user", "The sea"), opened, "gen:is blue<|im_end|>"];
  const one = ownInput(live(saved, first), chatML);
  assert.equal(one.text, "The sea");
  assert.equal(texts(one.tokens), "The sea");
  assert.deepEqual(said(one.compose), ["user: The sea"], "the answer to the last message is not part of the prompt");

  const two = ownInput(live(saved, [...first, "\n", turn("user", "And the sky?"), opened]), chatML);
  assert.equal(two.text, "And the sky?");
  assert.equal(texts(two.tokens), "And the sky?");
  assert.deepEqual(said(withOwnText(two.compose, "And the sun?")), ["user: The sea", "assistant: is blue", "user: And the sun?"]);
  // Three markers and a line break around each of the turns, and nothing of what was said.
  assert.ok(two.around > 0 && !live(saved, []).tokens.length);
});

test("a cut or edited message shows what is left of it", () => {
  const cut = ownInput(live(chat(["user", "The deep sea"]), [turn("system", "SYS"), "<|im_start|>user\nThe deep"]), chatML);
  assert.equal(cut.text, "The deep");
  assert.equal(texts(cut.tokens), "The deep");
  assert.deepEqual(cut.compose.messages, [{ role: "user", content: "The deep" }], "sending it ends the message");
  // What the model invents as the user's next words is not the reader's text.
  const madeUp = ownInput(live(chat(["user", "Hi"]), [turn("user", "Hi"), opened, "gen:Hello<|im_end|>\n<|im_start|>user\nBye<|im_end|>"]), chatML);
  assert.equal(madeUp.text, "Hi");
  assert.deepEqual(said(madeUp.compose), ["user: Hi"]);
});

test("a character spread over several tokens does not shift the text", () => {
  const s = live(chat(["user", "Hi \uFFFD\uFFFD you"]), [turn("user", "Hi \uFFFD\uFFFD you"), opened], `${turn("user", "Hi 🧪 you")}${opened}`);
  const own = ownInput(s, chatML);
  assert.equal(own.text, "Hi 🧪 you");
  assert.equal(texts(own.tokens), "Hi \uFFFD\uFFFD you");
  // Raw text, while the model writes: the tokens are ahead of the text.
  const raw = { mode: "raw", raw: "old", messages: [] };
  for (const text of ["A 🧪", "A 🧪 red"]) assert.equal(ownInput(live(raw, ["A \uFFFD\uFFFD", "gen: red"], text), null).text, "A 🧪");
});

test("a chat format whose turns cannot be read back shows the whole prompt", () => {
  const saved = chat(["system", "Be kind"], ["user", "Hi"]);
  const same = ownInput(live(saved, ["<s>[INST] Be kind\n\nHi [/INST]", "gen: Hello"]), { kind: "mistral_instruct", start: "[INST] ", after_role: "", end: " [/INST]" });
  assert.equal(same.text, "<s>[INST] Be kind\n\nHi [/INST]");
  assert.equal(texts(same.tokens), same.text);
  assert.equal(same.compose, saved, "nothing was added, so the messages can still be edited");
  const more = ownInput(live(saved, ["<s>[INST] Be kind\n\nHi [/INST]", "gen: Hello", " more words"]), { kind: "mistral_instruct" });
  assert.equal(more.compose.mode, "raw");
  assert.equal(more.compose.raw, "<s>[INST] Be kind\n\nHi [/INST] Hello more words", "a later turn is not dropped");
});

test("saving one field elsewhere keeps an unsent edit of another field", () => {
  const before = chat(["system", "Be kind"], ["user", "Hi"]);
  const draft = startDraft(before);
  draft.messages[0] = { ...draft.messages[0], content: "Be rude" };
  // Tokens saves the reader's words, and the Prompt panel has another system message.
  const next = rebaseDraft(before, draft, chat(["system", "Be kind"], ["user", "Bye"]));
  assert.deepEqual(said(sendable(next)), ["system: Be rude", "user: Bye"]);
  // The other way round: the words are the edit.
  assert.deepEqual(said(sendable(rebaseDraft(before, withOwnText(startDraft(before), "Yo"), chat(["system", "Be calm"], ["user", "Hi"])))), ["system: Be calm", "user: Yo"]);
  // Added and removed messages, with a turn that was added to the live chat meanwhile.
  const added = { ...startDraft(before), messages: [startDraft(before).messages[1], { role: "assistant", content: "Mine" }] };
  const live = chat(["system", "Be kind"], ["user", "Bye"], ["assistant", "Ok"], ["user", "More"]);
  assert.deepEqual(said(sendable(rebaseDraft(before, added, live))), ["user: Bye", "assistant: Ok", "user: More", "assistant: Mine"]);
  assert.ok(sendable(startDraft(before)).messages.every((m) => !("from" in m)));
});

test("words typed while a text is on its way are still there when it arrives", () => {
  const sent = chat(["user", "One"]), typed = withOwnText(startDraft(sent), "One two");
  assert.deepEqual(said(sendable(rebaseDraft(sent, typed, sent))), ["user: One two"]);
});

test("no new text is sent while the model writes, or while another text is on its way", async () => {
  const was = useLab.getState(), calls = [];
  let arrive;
  try {
    useLab.setState({ state: { compose: chat() }, generating: true, act: (path) => { calls.push(path); return new Promise((r, no) => { arrive = { r, no }; }); } });
    assert.equal(await sendText("/compose", {}), false);
    useLab.setState({ generating: false });
    const first = sendText("/compose", {});
    assert.equal(await sendText("/context", {}), false);
    arrive.r();
    assert.equal(await first, true);
    const failed = sendText("/compose", {});
    arrive.no(new Error("too long"));
    await assert.rejects(failed, /too long/);
    const again = sendText("/compose", {});
    arrive.r();
    assert.equal(await again, true, "a failed one does not block the next");
    assert.equal(calls.length, 3);
  } finally { useLab.setState({ state: was.state, generating: was.generating, act: was.act }); }
  assert.match(waitReason(true, false), /model stops writing/);
  assert.equal(waitReason(false, false), null);
});

test("arrow keys move between tokens on several lines", () => {
  const box = (left, top, width = 20) => ({ left, top, width });
  const boxes = [box(0, 0), box(22, 0, 60), box(84, 0), box(0, 26, 40), box(42, 26), box(0, 52)];
  const go = (at, key, ctrl = false) => moveChip(at, key, ctrl, boxes);
  assert.deepEqual([go(0, "ArrowRight"), go(5, "ArrowRight"), go(0, "ArrowLeft"), go(3, "ArrowLeft")], [1, 5, 0, 2]);
  assert.deepEqual([go(2, "ArrowDown"), go(4, "ArrowUp"), go(4, "ArrowDown"), go(1, "ArrowUp"), go(5, "ArrowDown")], [4, 1, 5, 1, 5]);
  assert.deepEqual([go(3, "Home"), go(3, "End"), go(3, "Home", true), go(3, "End", true)], [0, 5, 0, 5]);
  assert.deepEqual([go(3, "Enter"), go(3, "Tab"), go(3, "a"), go(3, "PageDown")], [null, null, null, null]);
});
