import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { close, load } from "./load.mjs";

const originalFetch = globalThis.fetch;
let actions, escapeKey, useLab, useLessons, useUi, initial;
// `server` is what the mocked API holds; `reply` replaces one of its answers; `sent` lists lesson requests.
let server, reply, sent;

const copy = () => ({ active: true, captured_at: 1, model_revision: 1, session_revision: 1, token_count: 3 });
const answer = () => Response.json({ ok: true, operations: [], challenges: [], step_support: {}, ...server });
const refuse = (status, message) => Response.json({ error: { message } }, { status });
const lose = () => { throw new TypeError("connection lost"); };
function started(id) {
  Object.assign(server, { active_lesson: id, baseline: copy() });
}
function restored() {
  Object.assign(server, { active_lesson: null, baseline: null, events: [...server.events, { kind: "lesson", code: "escape" }] });
}

async function mockFetch(url, init = {}) {
  if (url === "/api/workspace/open") return Response.json({ workspace_id: "mine" });
  if (url === "/api/state") return Response.json({ tokens: [], revision: 1 });
  const name = url.replace("/api/lessons/", "");
  assert.ok(["start", "escape", "state"].includes(name), `unexpected request ${url}`);
  if (name !== "state") sent.push(name);
  if (reply[name]) return reply[name](init);
  if (name === "start") started(JSON.parse(init.body).lesson_id);
  if (name === "escape") restored();
  return answer();
}

before(async () => {
  actions = await load("/src/tour/actions.ts");
  escapeKey = await load("/src/shell/escape.ts");
  ({ useLab } = await load("/src/store.ts"));
  ({ useLessons } = await load("/src/lessons/store.ts"));
  ({ useUi } = await load("/src/shell/store.ts"));
  initial = [useLab, useLessons, useUi].map((store) => [store, store.getState()]);
  globalThis.fetch = mockFetch;
});
beforeEach(() => {
  for (const [store, state] of initial) store.setState(state, true);
  server = { workspace_id: "mine", model_revision: 1, active_lesson: null, baseline: null, events: [] };
  reply = {};
  sent = [];
});
after(() => { globalThis.fetch = originalFetch; return close(); });

const lesson = () => useLab.getState().lesson;
const change = () => useLessons.getState().change;
async function open(index = 0) {
  assert.equal(await actions.openLesson(index), true);
  sent = [];
}
function held() {
  let release;
  const promise = new Promise((resolve) => { release = resolve; });
  return { promise, release };
}

test("the lesson waits for a saved copy, and nothing else can start meanwhile", async () => {
  const gate = held();
  reply.start = async () => { await gate.promise; started("one-token"); return answer(); };
  const first = actions.openLesson(0);
  while (!sent.length) await new Promise(setImmediate);

  assert.equal(lesson(), null);
  assert.equal(useLab.getState().tab, "flow");
  assert.deepEqual(change(), { kind: "start", lesson: 0, error: null });
  assert.equal(await actions.openLesson(0), false);
  assert.equal(await actions.openLesson(1), false);
  assert.equal(await actions.restoreLessonBaseline(), false);
  assert.deepEqual(sent, ["start"]);

  gate.release();
  assert.equal(await first, true);
  assert.equal(lesson(), 0);
  assert.equal(useLab.getState().tab, "sampling");
  assert.equal(change(), null);
});

test("a rejected start opens nothing, keeps the reason and can be retried", async () => {
  reply.start = () => refuse(503, "capture is unavailable");
  assert.equal(await actions.openLesson(0), false);
  assert.equal(lesson(), null);
  assert.equal(useLab.getState().tab, "flow");
  assert.deepEqual(change(), { kind: "start", lesson: 0, error: "capture is unavailable" });

  delete reply.start;
  assert.equal(await actions.openLesson(0), true);
  assert.equal(lesson(), 0);
  assert.equal(change(), null);
});

test("a rejected switch leaves the first lesson open with its saved copy", async () => {
  await open(0);
  reply.start = () => refuse(503, "busy");
  assert.equal(await actions.openLesson(1), false);
  assert.equal(lesson(), 0);
  assert.equal(useLessons.getState().data.active_lesson, "one-token");
  assert.ok(actions.savedWorkspace());
  assert.deepEqual(change(), { kind: "start", lesson: 1, error: "busy" });
});

test("a refused resume of the open lesson is shown as refused", async () => {
  await open(0);
  for (const status of [503, 409]) {
    reply.start = () => refuse(status, "busy");
    assert.equal(await actions.openLesson(0), false);
    assert.equal(lesson(), 0);
    assert.deepEqual(change(), { kind: "start", lesson: 0, error: "busy" });
  }
});

test("a lost start reply counts only if the server shows that lesson with a saved copy", async () => {
  for (const [held, opens] of [
    [{ active_lesson: "one-token", baseline: copy() }, true],
    [{ active_lesson: "one-token", baseline: null }, false],
    [{ active_lesson: "temperature", baseline: copy() }, false],
  ]) {
    for (const [store, state] of initial) store.setState(state, true);
    reply.start = () => { Object.assign(server, held); lose(); };
    assert.equal(await actions.openLesson(0), opens);
    assert.equal(lesson(), opens ? 0 : null);
    assert.equal(change()?.error ?? null, opens ? null : "Glassbox can’t be reached right now.");
  }
});

test("a success reply without a saved copy does not open the lesson", async () => {
  reply.start = () => { server.active_lesson = "one-token"; return answer(); };
  assert.equal(await actions.openLesson(0), false);
  assert.equal(lesson(), null);
  assert.equal(change().kind, "start");
  assert.ok(change().error);
});

test("a rejected restore keeps the lesson and its progress, and one retry closes it", async () => {
  await open(0);
  const done = { "one-token:0": true };
  useLab.setState({ tourDone: done });
  reply.escape = () => refuse(503, "restore failed");
  assert.equal(await actions.restoreLessonBaseline(), false);
  assert.equal(lesson(), 0);
  assert.deepEqual(useLab.getState().tourDone, done);
  assert.deepEqual(change(), { kind: "leave", lesson: 0, error: "restore failed" });
  actions.leaveWithoutRestoring();
  assert.equal(lesson(), 0, "a lesson with a saved copy cannot be dropped");
  assert.deepEqual(sent, ["escape"]);

  delete reply.escape;
  assert.equal(await actions.restoreLessonBaseline(), true);
  assert.deepEqual(sent, ["escape", "escape"]);
  assert.equal(lesson(), null);
  assert.deepEqual(useLab.getState().tourDone, done);
  assert.equal(change(), null);
});

test("a lost restore reply counts only if the server shows that the restore happened", async () => {
  const escaped = { kind: "lesson", code: "escape" };
  for (const [held, closes] of [
    [{ baseline: null, events: [escaped] }, true],
    [{ baseline: null, events: [escaped, { kind: "error", code: "later" }] }, true],
    [{ baseline: null, events: [escaped, { kind: "lesson", code: "model_changed" }] }, false],
    [{ baseline: copy(), events: [escaped] }, false],
  ]) {
    for (const [store, state] of initial) store.setState(state, true);
    Object.assign(server, { events: [] });
    reply = {};
    await open(0);
    reply.escape = () => { Object.assign(server, held); lose(); };
    assert.equal(await actions.restoreLessonBaseline(), closes, JSON.stringify(held));
    assert.equal(lesson(), closes ? null : 0);
  }
});

test("when the saved copy is gone, the lesson stays until left without a request", async () => {
  await open(0);
  reply.escape = () => { server.baseline = null; return refuse(409, "no baseline"); };
  assert.equal(await actions.restoreLessonBaseline(), false);
  assert.equal(lesson(), 0);
  assert.equal(actions.savedWorkspace(), null);
  assert.equal(change(), null);

  actions.leaveWithoutRestoring();
  assert.equal(lesson(), null);
  assert.deepEqual(sent, ["escape"]);
});

test("nothing starts or restores while text is being written or a step is running", async () => {
  await open(0);
  for (const [store, busy, idle, reason] of [
    [useLab, { generating: true }, { generating: false }, /text being written/],
    [useUi, { lessonActionBusy: "one-token:0" }, { lessonActionBusy: null }, /current lesson step/],
  ]) {
    store.setState(busy);
    for (const attempt of [() => actions.openLesson(1), () => actions.restoreLessonBaseline()]) {
      useUi.setState({ notice: null });
      assert.equal(await attempt(), false);
      assert.match(useUi.getState().notice, reason);
    }
    store.setState(idle);
  }
  assert.deepEqual(sent, []);
  assert.equal(lesson(), 0);
  assert.equal(change(), null);
});

test("a saved copy from another workspace is not offered", async () => {
  await open(0);
  assert.ok(actions.savedWorkspace());
  useLessons.setState({ data: { ...useLessons.getState().data, workspace_id: "old" } });
  assert.equal(actions.savedWorkspace(), null);
});

test("Escape goes to the newest open menu only, and to nothing once all are closed", () => {
  const had = Object.getOwnPropertyDescriptor(globalThis, "document");
  const listeners = new Set();
  globalThis.document = {
    addEventListener: (_, listener) => listeners.add(listener),
    removeEventListener: (_, listener) => listeners.delete(listener),
  };
  const press = (extra) => {
    const event = { key: "Escape", repeat: false, isComposing: false, prevented: false, stopped: false, ...extra };
    event.preventDefault = () => { event.prevented = true; };
    event.stopPropagation = () => { event.stopped = true; };
    listeners.forEach((listener) => listener(event));
    return [event.prevented, event.stopped];
  };
  try {
    const closed = [];
    const releaseOlder = escapeKey.ownEscape({ current: () => closed.push("older") });
    const releaseNewer = escapeKey.ownEscape({ current: () => closed.push("newer") });
    assert.equal(listeners.size, 1);

    assert.deepEqual(press(), [true, true]);
    assert.deepEqual(closed, ["newer"]);
    assert.deepEqual(press({ repeat: true }), [true, true]);
    assert.deepEqual(press({ isComposing: true }), [false, false]);
    assert.deepEqual(press({ key: "Enter" }), [false, false]);
    assert.deepEqual(closed, ["newer"]);

    releaseNewer();
    press();
    assert.deepEqual(closed, ["newer", "older"]);

    releaseOlder();
    assert.equal(listeners.size, 0);
  } finally {
    if (had) Object.defineProperty(globalThis, "document", had);
    else delete globalThis.document;
  }
});
