import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { close, load } from "./load.mjs";

let client, lab, data;
const original = globalThis.fetch;
const version = { workspace_id: "first", model_revision: 1, revision: 2 };
before(async () => {
  globalThis.sessionStorage = { getItem: () => "first" };
  client = await load("/src/api.ts");
  lab = (await load("/src/store.ts")).useLab;
  data = await load("/src/flow/journey/data.ts");
});
after(() => { globalThis.fetch = original; return close(); });

test("GET and POST details carry the answer version", async () => {
  const seen = [];
  globalThis.fetch = async (_, init) => {
    seen.push(init.headers.get("X-Flow-Version"));
    return Response.json({});
  };
  await client.api.get("/flow/inside", {}, { version });
  await client.api.post("/bpe", {}, { version });
  assert.deepEqual(seen.map(JSON.parse), [version, version]);
});

test("a late refresh cannot replace an edit or write after leaving Flow", async () => {
  for (const leave of [false, true]) {
    const controller = new AbortController();
    const state = { tokens: [], revision: 2 };
    lab.getState().setState(state);
    let resolve;
    globalThis.fetch = () => new Promise(r => { resolve = r; });
    const pending = lab.getState().refresh({ signal: controller.signal });
    await new Promise(r => setImmediate(r));
    if (leave) controller.abort();
    else lab.getState().setState({ ...state, revision: 3 });
    resolve(Response.json({ ...state, revision: 1 }));
    await pending;
    assert.equal(lab.getState().state.revision, leave ? 2 : 3);
  }
});

test("empty and identical texts must also match the version", () => {
  const state = { tokens: [{ id: 1 }], revision: 2 };
  const matches = data.matchesFlow;
  const f = { tokens: state.tokens, version };
  assert.ok(matches(f, state, "first", 1));
  assert.ok(!matches(f, { ...state, revision: 3 }, "first", 1));
  assert.ok(!matches(f, state, "other", 1));
  assert.ok(!matches(f, state, "first", 2));
  assert.ok(!matches({ empty: true, version }, state, "first", 1));
});

test("a detail retried in a new workspace cannot fill the old cache", async () => {
  globalThis.fetch = async url => url.endsWith("/open") ? Response.json({ workspace_id: "second" })
    : Response.json({ error: { code: "not_found", details: { reason: "workspace_not_found" } } }, { status: 404 });
  await assert.rejects(client.api.get("/weights", {}, { version }), { status: 409 });
});
