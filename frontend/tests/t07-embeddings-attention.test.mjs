import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { close, load } from "./load.mjs";

let Embeddings, Attention, useLab, inkOn, getRamp, sectionsOf, sectionById, LESSONS;
before(async () => {
  ({ default: Embeddings } = await load("/src/tabs/Embeddings.tsx"));
  ({ Attention } = await load("/src/tabs/Attention.tsx"));
  ({ useLab } = await load("/src/store.ts"));
  ({ inkOn, getRamp } = await load("/src/lib/color.ts"));
  ({ sectionsOf, sectionById } = await load("/src/shell/sections.ts"));
  ({ LESSONS } = await load("/src/tour/lessons.tsx"));
});
after(() => close());

const hexToRgb = (hex) => {
  const n = parseInt(hex.replace("#", ""), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};
const relLum = ([r, g, b]) => {
  const ch = (v) => { const s = v / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; };
  return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b);
};
const contrast = (c1, c2) => {
  const l1 = relLum(c1), l2 = relLum(c2);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
};

test("inkOn stays >=4.5:1 across all stops of light and dark ramps", () => {
  const prevDoc = globalThis.document;
  try {
    for (const theme of ["light", "dark"]) {
      globalThis.document = { documentElement: { dataset: { theme } } };
      for (const name of ["seq", "div", "warm"]) {
        const ramp = getRamp(name);
        for (let i = 0; i <= 40; i++) {
          const bg = ramp(i / 40);
          const fg = hexToRgb(inkOn(bg));
          const r = contrast(fg, bg);
          assert.ok(r >= 4.5, `${theme} ${name} t=${i / 40}: ratio=${r.toFixed(2)}`);
        }
      }
    }
  } finally {
    if (prevDoc === undefined) delete globalThis.document;
    else globalThis.document = prevDoc;
  }
});

test("Embeddings renders sentence, picture, primary action, and closed lazy folds without heavy panels", () => {
  const first = useLab.getInitialState();
  const kept = { state: first.state, info: first.info, selPos: first.selPos };
  Object.assign(first, {
    state: { revision: 1, tokens: [{ uid: 1, i: 0, id: 100, text: "The", pos: 0 }, { uid: 2, i: 1, id: 200, text: " cat", pos: 1 }], knobs: {} },
    info: { model_revision: 1, arch: { d_model: 576 } },
    selPos: 1,
  });
  try {
    const html = renderToString(h(Embeddings));
    assert.ok(html.includes("Every token starts as a list of 576 numbers. Similar tokens get similar lists."));
    assert.ok(html.includes("Try another token"));
    assert.ok(html.includes('class="emb-pic"'));
    assert.ok(!html.includes("session rev"));
    assert.ok(!html.includes("dup source"));
    assert.ok(!html.includes("three-wrap"));
    for (const s of sectionsOf("embeddings")) {
      assert.ok(html.includes(`data-section="${s.id}"`), `missing fold ${s.id}`);
    }
  } finally {
    Object.assign(first, kept);
  }
});

test("Attention renders sentence, shaded token picture, primary action, and closed lazy folds without heavy grids", () => {
  const first = useLab.getInitialState();
  const kept = { state: first.state, info: first.info, selPos: first.selPos, selLayer: first.selLayer, selHead: first.selHead };
  Object.assign(first, {
    state: { revision: 1, tokens: [{ uid: 1, i: 0, id: 100, text: "The", pos: 0 }, { uid: 2, i: 1, id: 200, text: " cat", pos: 1 }], knobs: {} },
    info: { model_revision: 1, arch: { d_model: 576, n_layers: 30, n_heads: 9 } },
    selPos: 1, selLayer: 2, selHead: 3,
  });
  try {
    const html = renderToString(h(Attention));
    assert.ok(html.includes("To guess the next token, the model looks back at earlier ones. This shows where."));
    assert.ok(html.includes("Try another head"));
    assert.ok(html.includes('class="attn-pic"'));
    assert.ok(!html.includes("qkv-workbench"));
    assert.ok(!html.includes("position-workbench"));
    assert.ok(!html.includes("scores-workbench"));
    assert.ok(!html.includes("mix-workbench"));
    assert.ok(!html.includes("Head atlas"));
    for (const s of sectionsOf("attention")) {
      assert.ok(html.includes(`data-section="${s.id}"`), `missing fold ${s.id}`);
    }
  } finally {
    Object.assign(first, kept);
  }
});

test("lessons 3, 4, 5 and 14 resolve to valid sections on Embeddings and Attention", () => {
  const byId = new Map(LESSONS.map((l) => [l.id, l]));
  assert.ok(byId.get("tokens").steps.some((s) => s.tab === "embeddings" && s.section === "embedding-arithmetic"));
  assert.ok(byId.get("heads").steps.some((s) => s.tab === "attention" && s.section === "attn-all-heads"));
  assert.ok(byId.get("heads").steps.some((s) => s.tab === "attention" && s.section === "attn-ablate"));
  assert.ok(byId.get("induction").steps.some((s) => s.tab === "attention" && s.section === "attn-all-heads"));
  assert.ok(byId.get("change-head").steps.some((s) => s.tab === "attention" || s.op === "change_head"));
  for (const id of ["tokens", "heads", "induction", "change-head"]) {
    for (const step of byId.get(id).steps) {
      if (step.section) assert.equal(sectionById(step.section).tab, step.tab);
    }
  }
});
