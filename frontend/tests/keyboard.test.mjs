import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { after, before, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { fileURLToPath } from "node:url";
import { parseSync } from "vite";
import { close, load } from "./load.mjs";

let moveCell, findCell, CellGrid, Field, Slider, GLOSSARY;

before(async () => {
  ({ moveCell, findCell } = await load("/src/components/cellMoves.ts"));
  ({ CellGrid } = await load("/src/components/CellGrid.tsx"));
  ({ Field, Slider } = await load("/src/components/ui.tsx"));
  ({ GLOSSARY } = await load("/src/glossary.ts"));
});
after(() => close());

const attr = (tag, name) => tag.match(new RegExp(`\\s${name}="([^"]*)"`))?.[1] ?? null;
const tags = (html, name) => [...html.matchAll(new RegExp(`<(?:${name})\\b[^>]*>`, "g"))].map((m) => m[0]);
const buttons = (html) => [...html.matchAll(/<button\b([^>]*)>([\s\S]*?)<\/button>/g)].map((m) => ({ tag: `<button${m[1]}>`, text: m[2] }));
const labels = (html) => [...html.matchAll(/<label\b([^>]*)>([\s\S]*?)<\/label>/g)].map((m) => ({ tag: `<label${m[1]}>`, text: m[2] }));

// ---- cellMoves ----

const GRID = { rows: 15, cols: 6, rowHeads: true, colHeads: true };
const PLAIN = { rows: 5, cols: 4, rowHeads: false, colHeads: false };

test("moveCell handles arrows, Home, End, Ctrl+Home, Ctrl+End, PageUp, PageDown and edges", () => {
  const cases = [
    [[2, 2], "ArrowUp", false, [1, 2]], [[2, 2], "ArrowDown", false, [3, 2]],
    [[2, 2], "ArrowLeft", false, [2, 1]], [[2, 2], "ArrowRight", false, [2, 3]],
    // Into and out of selectable headings.
    [[0, 2], "ArrowUp", false, [-1, 2]], [[-1, 2], "ArrowDown", false, [0, 2]],
    [[2, 0], "ArrowLeft", false, [2, -1]], [[2, -1], "ArrowRight", false, [2, 0]],
    // All four edges stay put.
    [[-1, 2], "ArrowUp", false, [-1, 2]], [[14, 2], "ArrowDown", false, [14, 2]],
    [[2, -1], "ArrowLeft", false, [2, -1]], [[2, 5], "ArrowRight", false, [2, 5]],
    // Home, End, Ctrl+Home, Ctrl+End, PageUp, PageDown.
    [[3, 4], "Home", false, [3, -1]], [[3, 1], "End", false, [3, 5]],
    [[7, 4], "Home", true, [0, 0]], [[2, 1], "End", true, [14, 5]],
    [[12, 3], "PageUp", false, [2, 3]], [[4, 3], "PageUp", false, [0, 3]],
    [[2, 3], "PageDown", false, [12, 3]], [[10, 3], "PageDown", false, [14, 3]],
    [[-1, 2], "PageUp", false, [-1, 2]], [[-1, 2], "PageDown", false, [9, 2]],
  ];
  for (const [[r, c], key, ctrl, [er, ec]] of cases) {
    assert.deepEqual(moveCell({ r, c }, key, ctrl, GRID), { r: er, c: ec }, `${r},${c} ${ctrl ? "Ctrl+" : ""}${key}`);
  }
});

test("moveCell skips non-selectable headings and never reaches (-1, -1)", () => {
  for (const [[r, c], key, size, [er, ec]] of [
    [[0, 0], "ArrowUp", PLAIN, [0, 0]], [[0, 0], "ArrowLeft", PLAIN, [0, 0]],
    [[4, 3], "ArrowDown", PLAIN, [4, 3]], [[4, 3], "ArrowRight", PLAIN, [4, 3]],
    [[2, 3], "Home", PLAIN, [2, 0]],
    [[0, -1], "ArrowUp", GRID, [0, -1]], [[-1, 0], "ArrowLeft", GRID, [-1, 0]],
    [[-1, 4], "Home", GRID, [-1, 0]],
  ]) {
    assert.deepEqual(moveCell({ r, c }, key, false, size), { r: er, c: ec }, `${r},${c} ${key}`);
  }
  assert.deepEqual(moveCell({ r: 0, c: 0 }, "Home", true, GRID), { r: 0, c: 0 });
});

test("moveCell returns null for unused keys", () => {
  for (const key of ["Tab", "Enter", " ", "a", "j", "k", "Escape"]) assert.equal(moveCell({ r: 1, c: 1 }, key, false, GRID), null, key);
  for (const key of ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "PageUp", "a"]) assert.equal(moveCell({ r: 1, c: 1 }, key, true, GRID), null, `Ctrl+${key}`);
});

test("findCell follows moved keys, falls back when vanished, and stays in range", () => {
  const size = { rows: 4, cols: 4, rowHeads: true, colHeads: true };
  assert.deepEqual(findCell({ r: 1, c: 0 }, { row: "b", col: "x" }, ["a", "c", "b", "d"], ["w", "y", "x", "z"], size), { r: 2, c: 2 });
  assert.deepEqual(findCell({ r: 1, c: 2 }, { row: "gone", col: "gone" }, ["a", "b", "c", "d"], ["w", "x", "y", "z"], size), { r: 1, c: 2 });
  assert.deepEqual(findCell({ r: 3, c: 3 }, { row: "gone", col: "gone" }, ["a", "b"], ["x", "y"], { rows: 2, cols: 2, rowHeads: true, colHeads: true }), { r: 1, c: 1 });
  assert.deepEqual(findCell({ r: -1, c: 1 }, { col: "y" }, ["a", "b"], ["x", "z", "y"], { rows: 2, cols: 3, rowHeads: false, colHeads: true }), { r: -1, c: 2 });
  assert.deepEqual(findCell({ r: -1, c: 1 }, { col: "y" }, ["a", "b"], ["x", "z", "y"], { rows: 2, cols: 3, rowHeads: false, colHeads: false }), { r: 0, c: 2 });
});

// ---- CellGrid ----

function renderGrid(selected, { rows = 2, cols = 3 } = {}) {
  const sel = selected ?? { r: -9, c: -9 };
  return renderToString(h(CellGrid, {
    label: "Test matrix", testId: "test-grid", cellWidth: 16, cellHeight: 14, headWidth: 40, maxHeight: 200, selected,
    rowHeads: Array.from({ length: rows }, (_, r) => ({ key: `r${r}`, text: `R${r}`, label: `row ${r}`, selected: r === sel.r, onPick: () => {} })),
    colHeads: Array.from({ length: cols }, (_, c) => ({ key: `c${c}`, text: `C${c}`, label: `col ${c}`, selected: c === sel.c, onPick: () => {} })),
    cell: (r, c) => ({ label: `cell ${r},${c}`, title: `t ${r},${c}`, text: r === 0 && c === 2 ? "∞" : "", background: "#eee", selected: r === sel.r && c === sel.c }),
    onPick: () => {},
  }));
}

test("CellGrid keeps one tabindex=0 stop, sets counts, labels, aria-selected and masked text", () => {
  const html = renderGrid({ r: 1, c: 2 });
  const grid = tags(html, "div").find((t) => attr(t, "role") === "grid");
  assert.deepEqual([attr(grid, "aria-rowcount"), attr(grid, "aria-colcount")], ["3", "4"]);
  const all = buttons(html);
  const stops = all.filter((b) => attr(b.tag, "tabindex") === "0");
  assert.equal(stops.length, 1);
  assert.deepEqual([attr(stops[0].tag, "data-cell"), attr(stops[0].tag, "aria-selected")], ["1,2", "true"]);
  assert.ok(tags(html, "span").some((t) => attr(t, "role") === "rowheader" && attr(t, "aria-selected") === "true"));
  assert.ok(tags(html, "span").some((t) => attr(t, "role") === "columnheader" && attr(t, "aria-selected") === "true"));
  assert.ok(all.some((b) => attr(b.tag, "aria-label") === "row 1"));
  assert.ok(all.some((b) => attr(b.tag, "aria-label") === "col 2"));
  assert.ok(all.some((b) => attr(b.tag, "aria-label") === "cell 0,2" && b.text === "∞"));
  for (const outside of [null, { r: -1, c: 1 }, { r: 0, c: -1 }]) {
    const outStops = buttons(renderGrid(outside)).filter((b) => attr(b.tag, "tabindex") === "0");
    assert.equal(outStops.length, 1, JSON.stringify(outside));
    assert.equal(attr(outStops[0].tag, "data-cell"), "0,0");
  }
});

test("CellGrid renders an empty grid without throwing", () => {
  for (const dims of [{ rows: 0, cols: 3 }, { rows: 2, cols: 0 }]) {
    let html;
    assert.doesNotThrow(() => { html = renderGrid(null, dims); });
    assert.ok(html.includes("no cells"), html);
  }
});

// ---- Field & Slider ----

test("Field ties labels to controls, keeps existing attributes, wires hint and info, and groups multiple controls", () => {
  assert.ok("temperature" in GLOSSARY, "expected real glossary key");
  for (const child of [h("input", { type: "text" }), h("select", null, h("option", { value: "a" }, "A")), h("textarea"), h("div", null, h("input", { type: "text" }))]) {
    const html = renderToString(h(Field, { label: "Caption", info: "temperature" }, child));
    const [lbl] = labels(html);
    const forId = attr(lbl.tag, "for");
    assert.ok(forId && tags(html, "input|select|textarea").some((t) => attr(t, "id") === forId), html);
    assert.ok(buttons(html).some((b) => attr(b.tag, "class")?.includes("info-btn")));
    assert.ok(!lbl.text.includes("<button"), "info button must not sit inside label");
  }
  const hinted = renderToString(h(Field, { label: "Seed", hint: "Pick a number" }, h("input", { id: "my-seed", "aria-label": "Custom seed", "aria-describedby": "ext-note" })));
  const [seedLbl] = labels(hinted);
  const seedInput = tags(hinted, "input")[0];
  assert.deepEqual([attr(seedLbl.tag, "for"), attr(seedInput, "id"), attr(seedInput, "aria-label")], ["my-seed", "my-seed", "Custom seed"]);
  const described = (attr(seedInput, "aria-describedby") ?? "").split(/\s+/).filter(Boolean);
  assert.ok(described.includes("ext-note"));
  const hintId = described.find((id) => id !== "ext-note");
  assert.ok(hintId && hinted.includes(`id="${hintId}"`) && hinted.includes("Pick a number"));

  const pair = renderToString(h("div", null, h(Field, { label: "One" }, h("input")), h(Field, { label: "Two" }, h("input"))));
  const [id1, id2] = labels(pair).map((l) => attr(l.tag, "for"));
  assert.ok(id1 && id2 && id1 !== id2);

  const grouped = renderToString(h(Field, { label: "Bounds" }, h("div", null, h("input"), h("input"))));
  const grp = tags(grouped, "div").find((t) => attr(t, "role") === "group");
  const grpLabel = grp && attr(grp, "aria-labelledby");
  assert.ok(grpLabel && grouped.includes(`id="${grpLabel}"`) && grouped.includes("Bounds"));
});

test("Slider points its label at the range input and names the number box", () => {
  const html = renderToString(h(Slider, { label: "Temperature", info: "temperature", value: 1, min: 0, max: 2 }));
  const [lbl] = labels(html);
  const inputs = tags(html, "input");
  assert.equal(attr(lbl.tag, "for"), attr(inputs.find((t) => attr(t, "type") === "range"), "id"));
  const num = inputs.find((t) => attr(t, "type") === "number");
  assert.ok(attr(num, "aria-label") || attr(num, "aria-labelledby"));
  assert.ok(!lbl.text.includes("<button"));
  const rich = renderToString(h(Slider, { label: h("span", null, "Temp"), value: 1, min: 0, max: 2 }));
  assert.equal(attr(tags(rich, "input").find((t) => attr(t, "type") === "number"), "aria-labelledby"), attr(labels(rich)[0].tag, "id"));
});

// ---- Source checks with parseSync ----

const srcRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../src");
const jsxAttr = (op, name) => op.attributes.find((a) => a.type === "JSXAttribute" && a.name?.name === name);
const attrLit = (op, name) => {
  const v = jsxAttr(op, name)?.value;
  if (v?.type === "Literal" && typeof v.value === "string") return v.value;
  if (v?.type === "JSXExpressionContainer" && v.expression?.type === "Literal" && typeof v.expression.value === "string") return v.expression.value;
  return null;
};
const idKey = (val, code) => (!val ? null : val.type === "Literal" && typeof val.value === "string" ? JSON.stringify(val.value) : val.type === "JSXExpressionContainer" ? code.slice(val.expression.start, val.expression.end) : null);
const walkAst = (node, fn) => {
  if (!node || typeof node !== "object") return;
  fn(node);
  for (const v of Object.values(node)) Array.isArray(v) ? v.forEach((c) => walkAst(c, fn)) : walkAst(v, fn);
};
const resolveLocal = (fromFile, spec) => {
  if (!spec.startsWith(".")) return null;
  const base = path.resolve(path.dirname(fromFile), spec);
  return ["", ".tsx", ".ts", "/index.tsx", "/index.ts"].map((ext) => base + ext).find((p) => existsSync(p) && /\.(tsx|ts)$/.test(p)) ?? null;
};

test("Position, Scores and Mix workbenches use CellGrid for their heatmaps", () => {
  for (const file of readdirSync(srcRoot, { recursive: true }).map((f) => f.replaceAll("\\", "/")).filter((f) => f.endsWith(".tsx"))) {
    assert.deepEqual(parseSync(file, readFileSync(path.join(srcRoot, file), "utf8")).errors, [], file);
  }
  for (const [file, testId] of Object.entries({ "position/PositionWorkbench.tsx": "position-heatmap", "scores/ScoresWorkbench.tsx": "scores-heatmap", "mix/MixWorkbench.tsx": "mix-pattern-v-matrix" })) {
    let usesCellGrid = false;
    const wrong = [];
    walkAst(parseSync(file, readFileSync(path.join(srcRoot, file), "utf8")).program, (n) => {
      if (n.type !== "JSXOpeningElement") return;
      if (n.name?.name === "CellGrid" && attrLit(n, "testId") === testId) usesCellGrid = true;
      if (n.name?.name !== "CellGrid" && attrLit(n, "data-testid") === testId) wrong.push(n.name?.name);
    });
    assert.ok(usesCellGrid, `${file} must render <CellGrid testId="${testId}" />`);
    assert.deepEqual(wrong, [], `${file} still puts data-testid="${testId}" on non-CellGrid element`);
  }
});

test("every native control reachable from Training, Experiments and Sampling has a name", () => {
  const seen = new Set();
  const queue = ["tabs/Training.tsx", "tabs/Experiments.tsx", "tabs/Sampling.tsx"].map((f) => path.join(srcRoot, f));
  while (queue.length) {
    const file = queue.shift();
    if (seen.has(file)) continue;
    seen.add(file);
    const { program, errors } = parseSync(path.relative(srcRoot, file), readFileSync(file, "utf8"));
    assert.deepEqual(errors, [], file);
    for (const stmt of program.body) {
      if (!["ImportDeclaration", "ExportNamedDeclaration", "ExportAllDeclaration"].includes(stmt.type)) continue;
      if (!stmt.source?.value || stmt.importKind === "type" || stmt.exportKind === "type") continue;
      const target = resolveLocal(file, stmt.source.value);
      if (target && !seen.has(target)) queue.push(target);
    }
  }
  const scan = (node, around, rel, code, fors, offenders) => {
    if (!node || typeof node !== "object") return 0;
    let count = 0;
    if (node.type === "JSXElement") {
      const op = node.openingElement, name = op.name?.name;
      if (NATIVE.has(name) && attrLit(op, "type") !== "hidden") {
        count += 1;
        const hasAria = ["aria-label", "aria-labelledby"].some((n) => { const a = jsxAttr(op, n); return a?.value && !(a.value.type === "Literal" && !a.value.value); });
        const key = idKey(jsxAttr(op, "id")?.value, code);
        // A Field gives its caption to the first control in it only.
        const field = around.findLast((t) => t.field), captioned = field && !field.used;
        if (field) field.used = true;
        if (!hasAria && !(key !== null && fors.has(key)) && !around.some((t) => t.name === "label") && !captioned) {
          offenders.push(`${rel}:${code.slice(0, node.start).split("\n").length}`);
        }
      }
      around = [...around, { name, field: name === "Field" }];
    }
    for (const v of Object.values(node)) count += Array.isArray(v) ? v.reduce((s, c) => s + scan(c, around, rel, code, fors, offenders), 0) : scan(v, around, rel, code, fors, offenders);
    return count;
  };
  const NATIVE = new Set(["input", "select", "textarea"]);
  const offenders = [];
  let checked = 0;
  const tsx = [...seen].filter((f) => f.endsWith(".tsx")).sort();
  for (const file of tsx) {
    const rel = path.relative(srcRoot, file).replaceAll("\\", "/"), code = readFileSync(file, "utf8"), { program } = parseSync(rel, code);
    const fors = new Set();
    walkAst(program, (n) => { const k = n.type === "JSXOpeningElement" && idKey(jsxAttr(n, "htmlFor")?.value, code); if (k) fors.add(k); });
    checked += scan(program, [], rel, code, fors, offenders);
  }
  assert.ok(tsx.length >= 40 && checked >= 400, `unexpected scan size: ${tsx.length} files, ${checked} controls`);
  assert.deepEqual(offenders, []);
});
