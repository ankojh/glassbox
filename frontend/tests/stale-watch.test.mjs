import assert from "node:assert/strict";
import { after, before, mock, test } from "node:test";
import { close, load } from "./load.mjs";

let make;
before(async () => { make = (await load("/src/flow/staleWatch.ts")).staleWatcher; mock.timers.enable({ apis: ["setTimeout"] }); });
after(() => { mock.timers.reset(); return close(); });
const pass = async (ms) => { for (let t = 0; t < ms; t += 100) { mock.timers.tick(100); await Promise.resolve(); await Promise.resolve(); } };

test("a refused detail waits out a busy moment and then fetches", async () => {
  const old = {}; let shown = old, busy = true, asked = 0;
  const w = make({ current: () => shown, busy: () => busy, refresh: async () => { asked++; shown = {}; } });
  w.stale(old); await pass(2000); assert.equal(asked, 0);
  busy = false; await pass(1000); assert.equal(asked, 1);
  await pass(20000); assert.equal(asked, 1, "a new answer ends the watch");
});

test("a failed fetch is tried again, less and less often", async () => {
  const old = {}; let shown = old, asked = 0;
  const w = make({ current: () => shown, busy: () => false, refresh: async () => { if (++asked < 4) throw new Error("no network"); shown = {}; } });
  w.stale(old); await pass(400); assert.ok(asked <= 2);
  await pass(6000); assert.equal(asked, 4);
  await pass(20000); assert.equal(asked, 4);
});

test("many refused details of one answer make one watch, and leaving ends it", async () => {
  const old = {}; let asked = 0;
  const w = make({ current: () => old, busy: () => false, refresh: async () => { asked++; } });
  w.stale(old); w.stale(old); w.stale({}); assert.equal(asked, 1);
  w.stop(); await pass(20000); assert.equal(asked, 1);
  w.stale(old); assert.equal(asked, 1);
});

test("a slow fetch for an older answer does not start a second round of fetching", async () => {
  const one = {}, two = {}; let shown = one, asked = 0, free;
  const w = make({ current: () => shown, busy: () => false, refresh: () => { asked++; return asked === 1 ? new Promise((ok) => { free = ok; }) : Promise.resolve(); }, longest: 1000 });
  w.stale(one); shown = two; w.stale(two); assert.equal(asked, 2);
  free(); await pass(10000);
  assert.ok(asked <= 13, `asked ${asked} times`);
  w.stop();
});
