import assert from "node:assert/strict";
import { after, afterEach, before, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { close, load } from "./load.mjs";

let api, C, useLab;
before(async () => {
  api = await load("/src/api.ts");
  C = await load("/src/shell/Connection.tsx");
  ({ useLab } = await load("/src/store.ts"));
});
const realFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = realFetch; });
after(close);

const answer = (status, body) => async () => new Response(typeof body === "string" ? body : JSON.stringify(body), { status });
const FULL = { detail: "Glassbox is full right now. A place opens up when somebody leaves.", error: { code: "quota_exceeded", details: { reason: "workspace_quota_exceeded" } } };
const words = (el) => renderToString(el).replace(/<!--.*?-->/g, "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
const screen = (trouble, page = true, host = "glassbox.example") => words(h(C.ConnectionTrouble, { trouble, page, host, retry: async () => {} }));
const caught = async (p) => { try { await p; } catch (e) { return e; } assert.fail("should have been refused"); };

test("each way of getting no answer is told apart and said in plain words", async () => {
  const heard = [];
  const stop = api.onTrouble((t) => heard.push(t));
  globalThis.fetch = async () => { throw new TypeError("Failed to fetch"); };
  let e = await caught(api.api.get("/state"));
  assert.equal(api.troubleOf(e), "unreachable");
  assert.doesNotMatch(e.message, /fetch|workspace/i);
  globalThis.fetch = answer(502, "<html>Bad gateway</html>");
  e = await caught(api.api.get("/state"));
  assert.equal(api.troubleOf(e), "unreachable");
  assert.doesNotMatch(e.message, /502|gateway/i);
  globalThis.fetch = answer(429, FULL);
  assert.equal(api.troubleOf(await caught(api.api.get("/state"))), "full");
  globalThis.fetch = answer(500, "oops");
  e = await caught(api.api.get("/state"));
  assert.equal(api.troubleOf(e), "failed");
  assert.doesNotMatch(e.message, /500|Internal/);
  assert.deepEqual(heard, ["unreachable", "unreachable", "full"]);
  stop();
});

test("another limit is not mistaken for a full server, and keeps its own words", async () => {
  globalThis.fetch = answer(429, { detail: "file quota reached", error: { details: { reason: "file_quota" } } });
  const e = await caught(api.api.get("/files"));
  assert.notEqual(api.troubleOf(e), "full");
  assert.equal(e.message, "file quota reached");
});

test("an opening that fails in any way can be tried again", async () => {
  for (const bad of [answer(200, "<html>hello</html>"), answer(200, {}), answer(503, "down")]) {
    globalThis.fetch = bad;
    await caught(api.ensureWorkspace(true));
    globalThis.fetch = answer(200, { workspace_id: "again" });
    assert.equal(await api.ensureWorkspace(), "again");
    globalThis.fetch = bad;
  }
});

test("an answer that never comes is given up and asked for again, also while opening", async () => {
  const usual = api.patience.ms;
  api.patience.ms = 30;
  const keep = setTimeout(() => {}, 5000); // The limit alone does not keep Node running.
  const never = (url, { signal }) => new Promise((_, no) => {
    if (signal.aborted) no(signal.reason);
    else signal.addEventListener("abort", () => no(signal.reason));
  });
  try {
    globalThis.fetch = never;
    assert.equal(api.troubleOf(await caught(api.ensureWorkspace(true))), "unreachable");
    globalThis.fetch = answer(200, { workspace_id: "w2" });
    assert.equal(await api.ensureWorkspace(), "w2");
    globalThis.fetch = never;
    for (const path of ["/info", "/state"]) assert.equal(api.troubleOf(await caught(api.api.get(path))), "unreachable");
    const stop = new AbortController();
    const asked = caught(api.api.get("/state", undefined, { signal: stop.signal }));
    stop.abort();
    assert.equal((await asked).name, "AbortError");
  } finally {
    clearTimeout(keep);
    api.patience.ms = usual;
  }
});

test("a cancelled request is not trouble", async () => {
  const heard = [];
  const stop = api.onTrouble((t) => heard.push(t));
  globalThis.fetch = async (url) => {
    if (String(url).endsWith("/open")) return new Response(JSON.stringify({ workspace_id: "w1" }));
    throw new DOMException("aborted", "AbortError");
  };
  assert.equal((await caught(api.api.get("/state"))).name, "AbortError");
  assert.deepEqual(heard, []);
  stop();
});

test("the store remembers the reason and clears it once an answer comes", async () => {
  globalThis.fetch = answer(429, FULL);
  await useLab.getState().refresh();
  assert.equal(useLab.getState().trouble, "full");
  assert.equal(useLab.getState().error, null);
  globalThis.fetch = async () => new Response(JSON.stringify({ workspace_id: "w1", tokens: [], cache: {}, compose: {} }));
  await useLab.getState().refresh();
  assert.equal(useLab.getState().trouble, null);
});

test("every screen says what happened, that it retries by itself, and offers a button", () => {
  assert.match(screen("full"), /^Glassbox is full right now Every place is taken\. This page keeps trying, and opens by itself as soon as one is free\. Try now$/);
  for (const t of ["full", "unreachable", "failed"]) for (const page of [true, false]) {
    assert.match(screen(t, page), /keeps trying/);
    assert.match(screen(t, page), /Try now$/);
    assert.doesNotMatch(screen(t, page), /backend|workspace|quota|429/i);
  }
  assert.match(screen("unreachable", false), /You can keep reading/);
});

test("the start command shows only to somebody whose own computer runs the server", () => {
  for (const host of ["localhost", "127.0.0.1", "[::1]"]) assert.match(screen("unreachable", true, host), /\.\/run\.sh/);
  for (const host of ["glassbox.example", "192.168.1.20", "localhost.example", "127.example"]) assert.doesNotMatch(screen("unreachable", true, host), /run\.sh/);
});

test("a page that is still opening shows its name, its purpose and a quiet placeholder", () => {
  const html = renderToString(h(C.Opening, { tab: "flow" }));
  assert.match(words(h(C.Opening, { tab: "flow" })), /^Flow Follow one prediction step by step.*Getting the model ready…$/);
  assert.match(html, /aria-hidden="true"/);
});
