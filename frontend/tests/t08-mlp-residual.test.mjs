import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { close, load } from "./load.mjs";

let Mlp, Residual, useLab, sectionsOf, sectionById, LESSONS;
before(async () => {
  ({ Mlp } = await load("/src/tabs/Mlp.tsx"));
  ({ Residual } = await load("/src/tabs/Residual.tsx"));
  ({ useLab } = await load("/src/store.ts"));
  ({ sectionsOf, sectionById } = await load("/src/shell/sections.ts"));
  ({ LESSONS } = await load("/src/tour/lessons.tsx"));
});
after(() => close());

test("Mlp opens with live neuron count, bar picture, primary action, and closed lazy folds", () => {
  const first = useLab.getInitialState();
  const kept = { state: first.state, info: first.info, selPos: first.selPos, selLayer: first.selLayer };
  Object.assign(first, {
    state: { revision: 1, tokens: [{ uid: 1, i: 0, id: 100, text: "The", pos: 0 }, { uid: 2, i: 1, id: 200, text: " cat", pos: 1 }], knobs: {}, interventions: [] },
    info: { model_revision: 1, arch: { d_model: 576, n_layers: 30, d_ff: 1536, supports_gate: true } },
    selPos: 1, selLayer: 5,
  });
  try {
    const html = renderToString(h(Mlp));
    assert.ok(html.includes("After looking back, each token is worked on alone by 1,536 small detectors (neurons)."));
    assert.ok(html.includes("Switch off the strongest one"));
    assert.ok(!html.includes("mlp-workbench"));
    assert.ok(!html.includes("Most active neurons"));
    assert.ok(!html.includes("How the MLP computes"));
    for (const s of sectionsOf("mlp")) {
      assert.ok(html.includes(`data-section="${s.id}"`), `missing fold ${s.id}`);
    }
  } finally {
    Object.assign(first, kept);
  }
});

test("Residual opens with live layer count, guess ladder, primary action, and closed lazy folds", () => {
  const first = useLab.getInitialState();
  const kept = { state: first.state, info: first.info, selPos: first.selPos, selLayer: first.selLayer };
  Object.assign(first, {
    state: { revision: 1, tokens: [{ uid: 1, i: 0, id: 100, text: "The", pos: 0 }, { uid: 2, i: 1, id: 200, text: " cat", pos: 1 }], knobs: {}, vectors: [] },
    info: { model_revision: 1, arch: { d_model: 576, n_layers: 30 } },
    selPos: 1, selLayer: 5,
  });
  try {
    const html = renderToString(h(Residual));
    assert.ok(html.includes("The model&#x27;s guess changes as it goes up through 30 layers.") || html.includes("The model's guess changes as it goes up through 30 layers."));
    assert.ok(html.includes("Choose another token"));
    assert.ok(html.includes('class="res-pic"'));
    assert.ok(!html.includes("lens-grid"));
    assert.ok(!html.includes("readout-workbench"));
    assert.ok(!html.includes("norm-workbench"));
    assert.ok(!html.includes("three-wrap"));
    for (const s of sectionsOf("residual")) {
      assert.ok(html.includes(`data-section="${s.id}"`), `missing fold ${s.id}`);
    }
  } finally {
    Object.assign(first, kept);
  }
});

test("lessons 6 (lens) and 7 (steering) target valid Residual sections", () => {
  const byId = new Map(LESSONS.map((l) => [l.id, l]));
  const lensSteps = byId.get("lens").steps;
  assert.ok(lensSteps.some((s) => s.tab === "residual" && s.section === "residual-grid"));
  assert.ok(lensSteps.some((s) => s.tab === "residual" && s.section === "residual-dla"));
  assert.ok(byId.get("steering").steps.some((s) => s.tab === "residual" && s.section === "residual-steer"));
  for (const id of ["lens", "steering"]) {
    for (const step of byId.get(id).steps) {
      if (step.section) assert.equal(sectionById(step.section).tab, step.tab);
    }
  }
});
