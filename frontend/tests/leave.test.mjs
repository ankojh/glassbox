import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { close, load } from "./load.mjs";

let api, page, storage;
const originalFetch = globalThis.fetch;
const originalWindow = globalThis.window;
const originalSessionStorage = globalThis.sessionStorage;
before(async () => {
  page = new EventTarget();
  globalThis.window = page;
  storage = {
    token: null,
    getItem(key) { return key === "glassbox.workspace" ? this.token : null; },
    setItem(key, value) { if (key === "glassbox.workspace") this.token = String(value); },
    removeItem(key) { if (key === "glassbox.workspace") this.token = null; },
  };
  globalThis.sessionStorage = storage;
  api = await load("/src/api.ts");
});
after(() => {
  globalThis.fetch = originalFetch;
  globalThis.window = originalWindow;
  globalThis.sessionStorage = originalSessionStorage;
  return close();
});

test("the page says goodbye with its own token on pagehide, and says nothing without one", async () => {
  const sent = [];
  globalThis.fetch = async (url, init) => {
    sent.push({ url: String(url), init, headers: new Headers(init?.headers) });
    return Response.json({ ok: true });
  };
  let returned = 0;
  const stop = api.watchPageLifecycle(() => { returned += 1; });
  try {
    page.dispatchEvent(new Event("pagehide"));
    assert.equal(sent.length, 0);
    storage.token = "ws-own-tab";
    page.dispatchEvent(new Event("pagehide"));
    assert.equal(sent.length, 1);
    const [{ url, init, headers }] = sent;
    assert.equal(url, "/api/workspace/leave");
    assert.equal(init.method, "POST");
    assert.equal(init.keepalive, true);
    assert.equal(headers.get("X-Lab-Workspace"), "ws-own-tab");
    page.dispatchEvent(new Event("pageshow"));
    const restored = new Event("pageshow");
    Object.defineProperty(restored, "persisted", { value: true });
    page.dispatchEvent(restored);
    assert.equal(returned, 1);
  } finally {
    stop();
  }
});
