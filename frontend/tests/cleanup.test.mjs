import assert from "node:assert/strict";
import { test } from "node:test";
import { removeWorkspace } from "../scripts/flow-cleanup.mjs";

test("interruption between save and response still removes the model and reports a workspace failure", async (t) => {
  const calls = [];
  globalThis.sessionStorage = { getItem: () => "private" };
  t.mock.method(globalThis, "fetch", async (url, { method }) => {
    calls.push([method, url]);
    if (url === "/api/builder/models") return Response.json({ models: [{ id: "a", name: "ours" }, { id: "b", name: "other" }] });
    return new Response(null, { status: url.endsWith("/delete") ? 500 : 200 });
  });
  const errors = await removeWorkspace([], ["ours"]);
  assert.deepEqual(calls.filter(([m]) => m === "DELETE"), [["DELETE", "/api/builder/models/a"]]);
  assert.match(errors.join(), /workspace.*500/);
});
