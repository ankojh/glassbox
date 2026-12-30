import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { after, before, test } from "node:test";
import { createElement } from "react";
import { renderToString } from "react-dom/server";
import { parseSync } from "vite";
import { close, load } from "./load.mjs";

// A window of a chosen width and a storage that keeps what it is given, both in place before the store is imported.
let width = 1280;
const saved = new Map([["lab-rail", JSON.stringify({ builder: true })]]);
const originals = { matchMedia: globalThis.matchMedia, localStorage: globalThis.localStorage, location: globalThis.location, history: globalThis.history };
// Some pages read the address as they render.
globalThis.location = { hash: "", pathname: "/", search: "" };
globalThis.history = { state: null, pushState() {}, replaceState() {} };
globalThis.matchMedia = (query) => {
  const max = /max-width:\s*(\d+)px/.exec(query);
  return { matches: !!max && width <= Number(max[1]), addEventListener() {}, removeEventListener() {} };
};
globalThis.localStorage = {
  getItem: (key) => saved.get(key) ?? null,
  setItem: (key, value) => saved.set(key, String(value)),
  removeItem: (key) => saved.delete(key),
};

let placeMenu, panelFolded, useLab, App, Skeleton;

before(async () => {
  ({ placeMenu } = await load("/src/shell/placeMenu.ts"));
  ({ panelFolded } = await load("/src/layout/narrow.ts"));
  ({ useLab } = await load("/src/store.ts"));
  ({ default: App } = await load("/src/App.tsx"));
  ({ Skeleton } = await load("/src/components/ui.tsx"));
});
after(() => { Object.assign(globalThis, originals); return close(); });

// ---- header menus ----

/** Places a menu and checks that what shows of it is on screen. */
function place(trigger, menu, screen) {
  const at = placeMenu(trigger, menu, screen);
  const shown = Math.min(menu.height, at.maxHeight);
  const box = { ...at, right: at.left + menu.width, bottom: at.top + shown, shown };
  const where = JSON.stringify({ trigger, menu, screen, at });
  assert.ok(box.left >= 0, `left edge ${where}`);
  assert.ok(box.top >= 0, `top edge ${where}`);
  assert.ok(box.right <= screen.width, `right edge ${where}`);
  assert.ok(box.bottom <= screen.height, `bottom edge ${where}`);
  // Enough of the menu shows to be usable, however low the trigger is.
  assert.ok(shown >= Math.min(menu.height, 160, screen.height - 16), `usable height ${where}`);
  return box;
}
const trigger = (left, top) => ({ left, top, bottom: top + 32 });

test("a menu with room opens directly under its trigger", () => {
  const at = place(trigger(300, 10), { width: 320, height: 400 }, { width: 1440, height: 900 });
  assert.deepEqual([at.left, at.top, at.maxHeight], [300, 48, 844]);
});

test("a menu near the right edge of a phone moves left to fit", () => {
  for (const [screen, left] of [[390, 180], [320, 150]]) {
    const at = place(trigger(left, 50), { width: 300, height: 420 }, { width: screen, height: 800 });
    assert.equal(at.right, screen - 8);
    assert.equal(at.top, 88);
  }
});

test("a menu taller than a short screen scrolls in the space below", () => {
  const at = place(trigger(200, 10), { width: 320, height: 600 }, { width: 740, height: 360 });
  assert.equal(at.top, 48);
  assert.equal(at.shown, 304);
});

test("with almost no room below, the menu moves up over its trigger", () => {
  const screen = { width: 740, height: 360 };
  const tall = place(trigger(100, 300), { width: 300, height: 500 }, screen);
  assert.deepEqual([tall.top, tall.shown], [192, 160]);
  // A menu shorter than that only moves up as far as it needs.
  const short = place(trigger(100, 300), { width: 300, height: 90 }, screen);
  assert.deepEqual([short.top, short.shown], [262, 90]);
});

test("menus stay on screen at many sizes", () => {
  for (const width of [320, 390, 740, 1440])
    for (const height of [140, 360, 800])
      for (const height2 of [60, 200, 900])
        for (const x of [0, 0.5, 1])
          for (const y of [0, 0.5, 1])
            place(trigger(x * (width - 60), y * (height - 32)), { width: Math.min(340, width - 16), height: height2 }, { width, height });
});

// ---- the context panel ----

test("without a choice the panel is folded on Flow and on narrow screens", () => {
  for (const [choices, tab, narrow, folded] of [
    [{}, "tokens", false, false],
    [{}, "flow", false, true],
    [{}, "tokens", true, true],
    [{}, "flow", true, true],
    [{ tokens: false }, "tokens", true, false],
    [{ flow: false }, "flow", false, false],
    [{ tokens: true }, "tokens", false, true],
    [{ flow: true }, "tokens", false, false],
  ]) assert.equal(panelFolded(choices, tab, narrow), folded, JSON.stringify({ choices, tab, narrow }));
});

test("toggling flips what the screen shows, saves it and leaves other tabs alone", () => {
  const start = useLab.getState().railCollapsed;
  assert.equal(start.builder, true, "saved choices are read");
  const original = width;
  try {
    // [window width, tab, stored after the first toggle]
    for (const [size, tab, first] of [[1280, "tokens", true], [1280, "flow", false], [390, "tokens", false], [390, "flow", false]]) {
      width = size;
      // Another tab already has a choice; the toggled one has none.
      useLab.setState({ railCollapsed: { builder: true } });
      for (const folded of [first, !first]) {
        useLab.getState().toggleRail(tab);
        const want = { builder: true, [tab]: folded };
        assert.deepEqual(useLab.getState().railCollapsed, want, `${size} ${tab}`);
        assert.deepEqual(JSON.parse(saved.get("lab-rail")), want, `${size} ${tab}`);
      }
    }
  } finally {
    width = original;
    useLab.setState({ railCollapsed: start });
  }
});

// ---- opening a tab before the session arrives ----

const TABS = {
  flow: null, debug: null, overview: "Explore", tokens: "Explore", embeddings: "Explore", attention: "Explore",
  mlp: "Explore", residual: "Explore", cache: "Explore", sampling: "Explore", weights: "Tinker", surgery: "Tinker",
  builder: "Tinker", training: "Tinker", experiments: "Tinker", learn: null, tour: null,
};
const WAITING = ["tokens", "cache", "sampling", "surgery", "experiments"];

/** Server rendering reads a store's first state, not its current one, so the tab has to be put in both. */
function renderTab(tab) {
  const first = useLab.getInitialState();
  const kept = [{ tab: first.tab, state: first.state }, { tab: useLab.getState().tab, state: useLab.getState().state }];
  try {
    useLab.setState({ tab, state: null });
    Object.assign(first, { tab, state: null });
    return renderToString(createElement(App));
  } finally {
    Object.assign(first, kept[0]);
    useLab.setState(kept[1]);
  }
}

test("every tab renders before the session arrives, and those that read it wait", () => {
  const stage = `<div class="tab-stage">${renderToString(createElement(Skeleton, { kind: "three" }))}</div>`;
  const ids = Object.keys(TABS);
  assert.equal(ids.length, 17);
  const pages = new Set();
  for (const [tab, group] of Object.entries(TABS)) {
    let html;
    assert.doesNotThrow(() => { html = renderTab(tab); }, tab);
    // Embeddings loads its own code first, so server rendering always shows a placeholder there.
    if (tab !== "embeddings") assert.equal(html.includes(stage), WAITING.includes(tab), `${tab} skeleton`);
    pages.add(html.replaceAll("<!-- -->", ""));
    // A menu holding the open page names its group and the page, with the group apart so phones can hide it.
    const named = [...html.replaceAll("<!-- -->", "").matchAll(/<span class="nav-group">([^<]*)<\/span>([^<]+)</g)];
    assert.deepEqual(named.map((m) => m[1]), group ? [`${group} · `] : [], `${tab} menu trigger`);
    if (tab === "tokens") assert.equal(named[0][2], "Tokens");
  }
  // Guards against the tab never being applied, which would render the same page seventeen times.
  assert.ok(pages.size >= 12, `only ${pages.size} different pages`);
});

// ---- wide tables ----

const src = new URL("../src/", import.meta.url);
const files = (ending) => readdirSync(src, { recursive: true }).map((f) => f.replaceAll("\\", "/")).filter((f) => ending.test(f));
const read = (file) => readFileSync(new URL(file, src), "utf8");

/** Class combinations that the style sheets let scroll sideways. */
function scrollingClasses() {
  const found = [];
  for (const file of files(/\.css$/)) {
    for (const [, selectors, body] of read(file).replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
      if (!/(^|;)\s*overflow(-x)?\s*:\s*(auto|scroll)/.test(body)) continue;
      for (const selector of selectors.split(",")) {
        const last = selector.trim().split(/[\s>+~]+/).at(-1);
        const classes = [...last.matchAll(/\.([\w-]+)/g)].map((m) => m[1]);
        if (classes.length) found.push(classes);
      }
    }
  }
  return found;
}

/** Every string written anywhere inside a syntax node, so conditional and template class names count. */
function strings(node, out = []) {
  if (!node || typeof node !== "object") return out;
  if (node.type === "Literal" && typeof node.value === "string") out.push(node.value);
  if (node.type === "TemplateElement") out.push(node.value.cooked);
  Object.values(node).forEach((child) => strings(child, out));
  return out;
}

function scrolls(opening, scrolling) {
  return opening.attributes.some((attribute) => {
    const name = attribute.name?.name;
    if (name === "className") {
      const names = new Set(strings(attribute.value).join(" ").split(/\s+/));
      return names.has("scroll-x") || scrolling.some((classes) => classes.every((c) => names.has(c)));
    }
    if (name !== "style") return false;
    return (attribute.value?.expression?.properties ?? []).some(
      (p) => ["overflow", "overflowX"].includes(p.key?.name) && ["auto", "scroll"].includes(p.value?.value),
    );
  });
}

/** The tables written in one file, each with whether something around it scrolls or is the named exception. */
function tables(file, code, scrolling) {
  const { program, errors } = parseSync(file, code);
  assert.deepEqual(errors, [], file);
  const found = [];
  const walk = (node, around) => {
    if (!node || typeof node !== "object") return;
    if (node.type === "JSXElement") {
      const opening = node.openingElement;
      if (opening.name.name === "table") {
        const math = file === "flow/walk/choose.tsx" && around.some((o) => o.attributes.some((a) => strings(a.value).includes("wc-math")));
        found.push({ at: `${file}:${code.slice(0, node.start).split("\n").length}`, ok: math || around.some((o) => scrolls(o, scrolling)) });
      }
      around = [...around, opening];
    }
    Object.values(node).forEach((child) => walk(child, around));
  };
  walk(program, []);
  return found;
}

test("every table sits inside something that scrolls sideways", () => {
  const scrolling = scrollingClasses();
  const check = (code) => tables("example.tsx", code, [["wide"]]).map((t) => t.ok);
  assert.deepEqual(check(`const a = <div><table /></div>;`), [false]);
  assert.deepEqual(check(`const a = <><div className="scroll-x" /><table /></>;`), [false]);
  assert.deepEqual(check(`const a = <div style={{ overflowY: "auto" }}><table /></div>;`), [false]);
  assert.deepEqual(check(`const a = <div className="wc-math"><table /></div>;`), [false]);
  assert.deepEqual(check(`const a = <div className="scroll-x"><p><table /></p></div>;`), [true]);
  assert.deepEqual(check(`const a = <div style={{ overflowX: "auto" }}><table /></div>;`), [true]);
  assert.deepEqual(check(`const a = <div className={\`card \${b} wide\`}><table /></div>;`), [true]);

  const all = files(/\.tsx$/).flatMap((file) => tables(file, read(file), scrolling));
  assert.ok(all.length >= 250, `only ${all.length} tables found`);
  assert.deepEqual(all.filter((t) => !t.ok).map((t) => t.at), []);
});
