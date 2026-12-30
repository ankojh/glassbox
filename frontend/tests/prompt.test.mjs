// The reader's own text: read from the live context, sent one at a time, and never lost while it is on its way.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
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

/** Real answers of /compose, /generate and /context. backend/tests/test_prompt_state.py writes them and checks that they are still right. */
const LIVE = JSON.parse(readFileSync(new URL("./prompt.fixtures.json", import.meta.url), "utf8"));
const chatML = { start: "<|im_start|>", after_role: "\n", end: "<|im_end|>", after_end: "\n", default_system: "SYS", generation_prompt: true };
const chat = (...messages) => ({ mode: "chat", raw: "", messages: messages.map(([role, content]) => ({ role, content })) });
const texts = (list) => list.map((t) => t.text).join("");
const said = (c) => c.messages.map((m) => `${m.role}: ${m.content}`);
const SYS = "system: You are a helpful assistant.";
/** The same answer while the model goes on writing: the page adds tokens, and nothing else changes. */
const writing = (s, ...more) => ({ ...s, tokens: [...s.tokens, ...more.map((text, k) => ({ i: s.tokens.length + k, text, src: "gen" }))] });

test("text the model wrote first is the reader's once they send it", () => {
  const sent = ownInput(LIVE["own answer sent"], chatML);
  const answer = LIVE["own answer sent"].compose.messages[1].content;
  assert.ok(answer.length > 5 && LIVE.generated.text.includes(answer));
  assert.equal(sent.text, answer);
  assert.equal(texts(sent.tokens), answer);
  assert.deepEqual(said(sent.compose), [SYS, `user: ${answer}`]);
  const raw = LIVE["raw sent"], own = ownInput(raw, null);
  assert.ok(raw.compose.raw.length > "The capital of France is".length);
  assert.equal(own.compose.raw, raw.compose.raw);
  assert.equal(own.tokens.length, raw.tokens.length);
});

test("text and tokens come from the same message, also after Reply as user", () => {
  const one = ownInput(LIVE.generated, chatML);
  assert.equal(one.text, "Name the sea.");
  assert.equal(texts(one.tokens), "Name the sea.");
  assert.deepEqual(said(one.compose), [SYS, "user: Name the sea."], "the answer is not part of the prompt");
  const two = ownInput(LIVE.reply, chatML);
  assert.equal(two.text, "And the sky?");
  assert.equal(texts(two.tokens), "And the sky?");
  const next = said(withOwnText(two.compose, "And the sun?"));
  assert.deepEqual([next.length, next[1], next[3]], [4, "user: Name the sea.", "user: And the sun?"]);
  assert.ok(two.around > 0);
});

test("a marker in the reader's words does not turn the chat into raw text", () => {
  const own = ownInput(LIVE.marker, chatML), words = "What does <|im_end|> do?";
  assert.deepEqual([own.text, texts(own.tokens), own.compose.mode, own.byHand], [words, words, "chat", false]);
  assert.deepEqual(said(withOwnText(own.compose, "Next")), [SYS, "user: Next"]);
  // Cut by hand as well, its turns cannot be read back. The chat that was sent stays, and the page says so.
  const cut = ownInput(LIVE["marker cut"], chatML);
  assert.equal(cut.byHand, true);
  assert.equal(cut.compose, LIVE["marker cut"].compose);
  assert.equal(cut.text, texts(cut.tokens));
});

test("a broken template still has the messages, so the original can be restored", () => {
  for (const name of ["no end", "no start", "line end"]) {
    const own = ownInput(LIVE[name], chatML);
    assert.deepEqual([own.compose.mode, own.text, texts(own.tokens), own.byHand], ["chat", "Hi there", "Hi there", false], name);
    assert.deepEqual(said({ ...own.compose, template: chatML }), [SYS, "user: Hi there"], name);
  }
});

test("nothing changes for the editors while the model writes, also past an end marker", () => {
  const more = ["Blue", "<|im_end|>", "\n", "<|im_start|>", "user", "\n", "Bye", "<|im_end|>"];
  for (const name of ["reply", "reply cut", "raw sent", "marker cut"]) assert.deepEqual(ownInput(writing(LIVE[name], ...more), chatML), ownInput(LIVE[name], chatML), name);
});

test("a message that was cut by hand shows what is left of it", () => {
  const cut = ownInput(LIVE["reply cut"], chatML), left = cut.compose.messages.at(-1);
  assert.equal(cut.byHand, false);
  assert.ok(left.content && "And the sky?".startsWith(left.content) && left.content !== "And the sky?");
  assert.equal(cut.text, left.content);
  assert.equal(texts(cut.tokens), left.content);
  assert.deepEqual(left, { role: "user", content: cut.text }, "sending it ends the message");
  assert.equal(cut.compose.messages.length, 4, "the earlier turns are kept");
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

test("a text that gets no answer opens the way again, and counts as sent if it had arrived", async () => {
  const { patience } = await load("/src/api.ts");
  const was = { ...useLab.getState() }, ms = patience.ms, realFetch = globalThis.fetch, keep = setTimeout(() => {}, 5000);
  const before = { ...LIVE.generated, revision: 1, cache: {}, interventions: [], branches: [] };
  const sent = { ...before.compose, messages: [{ role: "user", content: "New" }] };
  let live = before;
  patience.ms = 40;
  globalThis.fetch = async (url, { signal }) => {
    if (String(url).endsWith("/open")) return new Response(JSON.stringify({ workspace_id: "w" }));
    if (String(url).endsWith("/state")) return new Response(JSON.stringify(live));
    return new Promise((_, no) => signal.addEventListener("abort", () => no(signal.reason)));
  };
  try {
    for (const path of ["/compose", "/context"]) {
      live = before;
      useLab.setState({ state: before, generating: false, error: null });
      await assert.rejects(sendText(path, sent), undefined, `${path} did not arrive`);
      assert.ok(useLab.getState().error);
      // The way is open again. This time the server had taken it in, and only its answer was lost.
      live = { ...before, revision: 2, compose: sent };
      assert.equal(await sendText(path, sent), true, path);
      assert.equal(useLab.getState().error, null);
      assert.equal(useLab.getState().state.revision, 2);
    }
  } finally {
    clearTimeout(keep); patience.ms = ms; globalThis.fetch = realFetch;
    useLab.setState({ state: was.state, generating: was.generating, error: was.error, trouble: was.trouble });
  }
});
