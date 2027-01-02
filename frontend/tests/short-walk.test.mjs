import test, { after } from "node:test";
import assert from "node:assert/strict";
import { load, close } from "./load.mjs";

const P = await load("/src/flow/walk/plan.ts");
after(close);

const FULL = {
  attention: true, chat: true, several: true, rope: true, learnedPlaces: true,
  norm: true, causal: true, neurons: true, heads: true,
};

test("every full step belongs to exactly one short stop", () => {
  const seen = new Map();
  for (const stop of P.SHORT_STOPS) {
    assert.ok(stop.steps.length > 0, stop.id);
    assert.ok(stop.steps.includes(stop.telling), `${stop.id}: telling step must belong to stop`);
    for (const id of stop.steps) {
      assert.equal(seen.has(id), false, `duplicate step ${id}`);
      seen.set(id, stop.id);
    }
  }
  const allStepIds = P.STEPS.map((s) => s.id);
  for (const id of allStepIds) {
    assert.ok(seen.has(id), `missing step ${id}`);
  }
  assert.equal(seen.size, allStepIds.length);
  assert.equal(P.SHORT_STOPS.length, 12);
});

test("shortStopsFor omits stops without any step for the loaded model", () => {
  const noAttn = P.shortStopsFor({ ...FULL, attention: false });
  const ids = noAttn.map((s) => s.id);
  for (const omitted of ["alone", "layers", "look", "add", "think", "every"]) {
    assert.equal(ids.includes(omitted), false, `${omitted} should be omitted without attention`);
  }
  for (const kept of ["job", "tokens", "numbers", "compare", "pick", "again"]) {
    assert.equal(ids.includes(kept), true, `${kept} should remain`);
  }
  assert.equal(P.shortStopsFor(FULL).length, 12);
});

test("short walk hash routing and saved start preference work", () => {
  for (const stop of P.SHORT_STOPS) {
    assert.deepEqual(P.startFromHash(P.shortHash(stop.id)), { view: "short", stop: stop.id });
  }
  assert.deepEqual(P.startFromHash("#flow/short"), { view: "short", stop: null });
  assert.deepEqual(P.startFromHash("#flow/short/unknown"), { view: "short", stop: null });

  const prevGet = globalThis.localStorage.getItem;
  try {
    // Fresh visitor starts in short walk.
    globalThis.localStorage.getItem = () => null;
    assert.equal(P.shouldStartShort("#flow"), true);
    assert.equal(P.shouldStartShort(""), true);
    assert.equal(P.shouldStartShort("#flow/walk/ids"), false);

    // Saved full-walk step stays in full walk.
    globalThis.localStorage.getItem = (k) => (k === "glassbox.flow.step" ? "ids" : null);
    assert.equal(P.shouldStartShort("#flow"), false);

    // Explicit short mode overrides saved full step.
    globalThis.localStorage.getItem = (k) => (k === "glassbox.flow.mode" ? "short" : k === "glassbox.flow.step" ? "ids" : null);
    assert.equal(P.shouldStartShort("#flow"), true);

    // Explicit walk mode stays in full walk.
    globalThis.localStorage.getItem = (k) => (k === "glassbox.flow.mode" ? "walk" : null);
    assert.equal(P.shouldStartShort("#flow"), false);
  } finally {
    globalThis.localStorage.getItem = prevGet;
  }
});
