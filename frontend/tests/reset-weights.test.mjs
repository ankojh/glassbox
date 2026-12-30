import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { after, before, beforeEach, test } from "node:test";
import { close, load } from "./load.mjs";

const originalFetch = globalThis.fetch;
const EDIT = "POST /api/weights/edit";
const READ = "GET /api/state";
const CHANGED = ["model.layers.0.mlp.up_proj.weight", "model.norm.weight"];
let reset, useLab, useLessons, useUi, initial;
// `server` lists the changed weights the mocked API holds; `reply` replaces one of its answers; `sent` lists requests.
let server, reply, sent;

const labState = () => ({ tokens: [], modified_weights: [...server.modified] });
const restored = () => { server.modified = []; return Response.json({ touched: CHANGED, state: labState() }); };
const refuse = (status, message) => Response.json({ error: { message } }, { status });
const lose = () => { throw new TypeError("connection lost"); };

async function mockFetch(url, init = {}) {
  if (url === "/api/workspace/open") return Response.json({ workspace_id: "mine" });
  const request = `${init.method ?? "GET"} ${url}`;
  assert.ok([EDIT, READ].includes(request), `unexpected request ${request}`);
  sent.push(request);
  if (request === EDIT) assert.deepEqual(JSON.parse(init.body), { op: "reset_all" });
  if (reply[request]) return reply[request]();
  return request === EDIT ? restored() : Response.json(labState());
}

before(async () => {
  reset = await load("/src/weights/reset.ts");
  ({ useLab } = await load("/src/store.ts"));
  ({ useLessons } = await load("/src/lessons/store.ts"));
  ({ useUi } = await load("/src/shell/store.ts"));
  initial = [useLab, useLessons, useUi, reset.useWeightReset].map((store) => [store, store.getState()]);
  globalThis.fetch = mockFetch;
});
beforeEach(() => start());
after(() => { globalThis.fetch = originalFetch; return close(); });

function start(modified = CHANGED) {
  for (const [store, state] of initial) store.setState(state, true);
  server = { modified: [...modified] };
  reply = {};
  sent = [];
  useLab.getState().setState(labState());
}
const dialog = () => reset.useWeightReset.getState();
const changed = () => useLab.getState().state.modified_weights;
const notice = () => useUi.getState().notice;
function assertDone(count) {
  assert.deepEqual([dialog().open, dialog().pending, dialog().error], [false, false, null]);
  assert.deepEqual(changed(), []);
  assert.match(notice(), count === 1 ? /^Reset 1 weight tensor to / : new RegExp(`^Reset ${count} weight tensors to `));
}
function assertFailed(reason) {
  assert.deepEqual([dialog().open, dialog().pending], [true, false]);
  assert.match(dialog().error, reason);
  assert.deepEqual(changed(), CHANGED);
  assert.equal(notice(), null);
}

test("opening and then cancelling sends nothing and changes nothing", () => {
  const state = useLab.getState().state;
  reset.askToResetWeights();
  assert.equal(dialog().open, true);
  assert.equal(reset.cancelWeightReset(), true);
  assert.deepEqual([dialog().open, dialog().pending, dialog().error], [false, false, null]);
  assert.equal(useLab.getState().state, state);
  assert.deepEqual(changed(), CHANGED);
  assert.equal(notice(), null);
  assert.deepEqual(sent, []);
});

test("confirming twice sends one request, and the dialog cannot be closed while it runs", async () => {
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  reply[EDIT] = async () => { await gate; return restored(); };
  reset.askToResetWeights();
  const first = reset.resetAllWeights();
  const second = reset.resetAllWeights();
  while (!sent.length) await new Promise(setImmediate);

  assert.equal(dialog().pending, true);
  assert.equal(reset.cancelWeightReset(), false);
  assert.equal(dialog().open, true);
  assert.deepEqual(changed(), CHANGED);

  release();
  assert.deepEqual(await Promise.all([first, second]), [true, false]);
  assert.deepEqual(sent, [EDIT]);
  assertDone(2);
});

test("success closes the dialog and reports how many tensors were reset", async () => {
  for (const modified of [CHANGED, CHANGED.slice(0, 1)]) {
    start(modified);
    reset.askToResetWeights();
    assert.equal(await reset.resetAllWeights(), true);
    assert.deepEqual(sent, [EDIT]);
    assertDone(modified.length);
  }
});

test("a rejected reset keeps the dialog, the changes and the reason, and a retry works", async () => {
  reply[EDIT] = () => refuse(423, "a run holds the weights");
  reset.askToResetWeights();
  assert.equal(await reset.resetAllWeights(), false);
  assertFailed(/^a run holds the weights$/);
  assert.deepEqual(sent, [EDIT], "a refusal needs no second look at the server");

  delete reply[EDIT];
  assert.equal(await reset.resetAllWeights(), true);
  assert.deepEqual(sent, [EDIT, EDIT]);
  assertDone(2);
});

test("a lost reply counts as success only when the server shows no changed weights", async () => {
  reply[EDIT] = () => { server.modified = []; lose(); };
  reset.askToResetWeights();
  assert.equal(await reset.resetAllWeights(), true);
  assert.deepEqual(sent, [EDIT, READ]);
  assertDone(2);

  for (const [name, read] of [["still changed", undefined], ["unreadable", lose], ["refused", () => refuse(503, "unavailable")]]) {
    start();
    reply = { [EDIT]: lose, ...(read && { [READ]: read }) };
    reset.askToResetWeights();
    assert.equal(await reset.resetAllWeights(), false, name);
    assert.deepEqual(sent, [EDIT, READ], name);
    assertFailed(/Glassbox can’t be reached right now/);
  }
});

test("a success reply that still lists changed weights is an error", async () => {
  reply[EDIT] = () => Response.json({ touched: [], state: labState() });
  reset.askToResetWeights();
  assert.equal(await reset.resetAllWeights(), false);
  assert.deepEqual(sent, [EDIT]);
  assertFailed(/still reports changed weights/);
});

test("nothing is sent with no changed weight, or while something else is working", async () => {
  start([]);
  assert.equal(await reset.resetAllWeights(), false);
  assert.deepEqual(sent, []);

  for (const [name, store, busy] of [
    ["training", reset.useWeightReset, { training: true }],
    ["writing text", useLab, { generating: true }],
    ["opening a lesson", useLessons, { change: { kind: "start", lesson: 0, error: null } }],
    ["leaving a lesson", useLessons, { change: { kind: "leave", lesson: 0, error: null } }],
    ["lesson request", useLessons, { busy: "reset" }],
    ["lesson step", useUi, { lessonActionBusy: "one-token:0" }],
  ]) {
    start();
    store.setState(busy);
    reset.askToResetWeights();
    assert.ok(reset.weightResetWait(), name);
    assert.equal(await reset.resetAllWeights(), false, name);
    assert.equal(dialog().pending, false, name);
    assert.deepEqual(changed(), CHANGED, name);
    assert.deepEqual(sent, [], name);
  }
});

test("every reset control goes through the shared button", () => {
  const src = new URL("../src/", import.meta.url);
  const read = (file) => readFileSync(new URL(file, src), "utf8");
  const files = readdirSync(src, { recursive: true }).map((file) => file.replaceAll("\\", "/")).filter((file) => /\.tsx?$/.test(file));
  // The lesson steps reset as part of a scripted exercise, so they send it themselves.
  const own = files.filter((file) => !file.startsWith("weights/") && file !== "tour/lessons.tsx" && read(file).includes("reset_all"));
  assert.deepEqual(own, []);
  for (const file of ["tabs/Training.tsx", "tabs/Weights.tsx", "panels/ContextPanel.tsx"]) {
    assert.match(read(file), /<ResetWeightsButton\b/, file);
  }
});
