import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { after, before, beforeEach, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { fileURLToPath } from "node:url";
import { parseSync } from "vite";
import { close, load } from "./load.mjs";

const srcRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../src");
let DESTINATIONS, SECTIONS, sectionsOf, sectionById, sectionBlocked, openSection, followSection, SectionList, LESSONS, useLab, useUi, initialLab, initialUi;

before(async () => {
  ({ DESTINATIONS, SECTIONS, sectionsOf, sectionById, sectionBlocked, openSection } = await load("/src/shell/sections.ts"));
  ({ followSection } = await load("/src/shell/followSection.ts"));
  ({ SectionList } = await load("/src/shell/SectionNavigation.tsx"));
  ({ LESSONS } = await load("/src/tour/lessons.tsx"));
  ({ useLab } = await load("/src/store.ts"));
  ({ useUi } = await load("/src/shell/store.ts"));
  initialLab = useLab.getState();
  initialUi = useUi.getState();
});
beforeEach(() => { useLab.setState(initialLab, true); useUi.setState(initialUi, true); });
after(() => { useLab.setState(initialLab, true); useUi.setState(initialUi, true); close(); });

const attr = (tag, name) => tag.match(new RegExp(`\\s${name}="([^"]*)"`))?.[1] ?? null;
const tags = (html, name) => [...html.matchAll(new RegExp(`<${name}\\b[^>]*>`, "g"))].map((m) => m[0]);
const buttons = (html) => [...html.matchAll(/<button\b([^>]*)>([\s\S]*?)<\/button>/g)].map((m) => ({ tag: `<button${m[1]}>`, text: m[2] }));
const walkAst = (node, fn) => {
  if (!node || typeof node !== "object") return;
  fn(node);
  for (const v of Object.values(node)) Array.isArray(v) ? v.forEach((c) => walkAst(c, fn)) : walkAst(v, fn);
};
const attrLit = (op, name) => {
  const v = op.attributes.find((a) => a.type === "JSXAttribute" && a.name?.name === name)?.value;
  if (v?.type === "Literal" && typeof v.value === "string") return v.value;
  if (v?.type === "JSXExpressionContainer" && v.expression?.type === "Literal" && typeof v.expression.value === "string") return v.expression.value;
  return null;
};
const parseSource = (rel) => {
  const parsed = parseSync(rel, readFileSync(path.join(srcRoot, rel), "utf8"));
  assert.deepEqual(parsed.errors, [], rel);
  return parsed.program;
};
const specialArch = (kind) => (kind === "state" ? { state: { enabled: true } } : kind ? { cross: { enabled: true, arch_mode: kind } } : {});
const setModel = (tab, kind = null, extraInfo = {}) =>
  useLab.setState({ tab, state: { model_revision: 1 }, info: { model_revision: 1, arch: specialArch(kind), ...extraInfo } });
const noFetch = () => { throw new Error("unexpected fetch"); };

function renderList(tab, title, kind = null) {
  const first = useLab.getInitialState();
  const kept = { tab: first.tab, state: first.state, info: first.info };
  const patch = { tab, state: { model_revision: 1 }, info: { model_revision: 1, arch: specialArch(kind) } };
  useLab.setState(patch);
  Object.assign(first, patch); // Zustand SSR reads the initial state object.
  try { return renderToString(h(SectionList, { tab, title })); }
  finally { Object.assign(first, kept); }
}

function withGlobals(overrides, fn) {
  const saved = Object.keys(overrides).map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]);
  for (const [k, v] of Object.entries(overrides)) Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true });
  try { return fn(); }
  finally { for (const [k, desc] of saved) desc ? Object.defineProperty(globalThis, k, desc) : delete globalThis[k]; }
}

function makeEl(tag, doc) {
  const attrs = new Map(); let tabIndex = 0;
  return {
    tag, scrollTop: 0, scrollHeight: 1000, clientHeight: 500, focusCalls: [], scrollCalls: [],
    get tabIndex() { return tabIndex; }, set tabIndex(v) { tabIndex = v; attrs.set("tabindex", String(v)); },
    hasAttribute: (name) => attrs.has(name), focus(o) { this.focusCalls.push(o); doc.activeElement = this; },
    scrollIntoView(o) { this.scrollCalls.push(o); }, getBoundingClientRect: () => ({ top: 0 }),
    closest: () => null, querySelector: () => null, addEventListener() {}, removeEventListener() {},
  };
}

function withFakeDom(fn) {
  const body = makeEl("body"); body.focus = () => {};
  const doc = { body, activeElement: body, querySelector: () => null };
  const main = makeEl("main", doc);
  const mainListeners = new Map(), winListeners = new Set(), timers = new Map(), frames = new Map(), boxes = new Map();
  const observers = { resize: [], mutation: [] };
  let nextId = 1;
  main.firstElementChild = makeEl("div", doc);
  main.addEventListener = (type, cb) => mainListeners.set(type, cb);
  main.removeEventListener = (type, cb) => { if (mainListeners.get(type) === cb) mainListeners.delete(type); };
  doc.querySelector = (sel) => (sel === ".main" ? main : null);
  const makeObserver = (list) => class {
    constructor(cb) { this.cb = cb; this.disconnected = false; list.push(this); }
    observe() {} disconnect() { this.disconnected = true; }
  };
  const env = {
    doc, main, body, mainListeners, winListeners, timers, observers, boxes, listPresent: false, h1: makeEl("h1", doc),
    fireWindow: (t) => { for (const l of [...winListeners]) if (l.type === t) l.cb(); },
    fireScroll: () => mainListeners.get("scroll")?.(),
    flushRaf: () => { for (const [id, cb] of [...frames]) { frames.delete(id); cb(0); } },
    fireTimer: (d) => { for (const [id, t] of [...timers]) if (t.delay === d) { timers.delete(id); t.cb(); } },
    mountSection(id, heading = makeEl("h2", doc)) {
      const box = makeEl("div", doc);
      box.querySelector = (s) => (s === "h2, h3" ? heading : null);
      heading.closest = (s) => (s === "[data-section]" ? box : null);
      boxes.set(id, box); return { box, heading };
    },
    start(id) { let done = 0; const stop = followSection(id, () => { done += 1; }); return { get done() { return done; }, stop }; },
  };
  main.querySelector = (sel) => {
    const sec = sel.match(/^\[data-section="([^"]+)"\]$/)?.[1];
    if (sec) return boxes.get(sec) ?? null;
    return sel.startsWith("[data-sections-of=") ? (env.listPresent ? makeEl("nav", doc) : null) : sel === "h1" ? env.h1 : null;
  };
  return withGlobals({
    document: doc, window: globalThis, fetch: noFetch,
    addEventListener: (type, cb, capture) => { winListeners.add({ type, cb, capture: !!capture }); },
    removeEventListener: (type, cb, capture) => { for (const l of winListeners) if (l.type === type && l.cb === cb && l.capture === !!capture) winListeners.delete(l); },
    setTimeout: (cb, delay) => { const id = nextId++; timers.set(id, { cb, delay }); return id; },
    clearTimeout: (id) => { timers.delete(id); },
    requestAnimationFrame: (cb) => { const id = nextId++; frames.set(id, cb); return id; },
    cancelAnimationFrame: (id) => { frames.delete(id); },
    ResizeObserver: makeObserver(observers.resize),
    MutationObserver: makeObserver(observers.mutation),
  }, () => fn(env));
}

const TAB_FILES = {
  training: "tabs/Training.tsx", experiments: "tabs/Experiments.tsx",
  overview: "tabs/Overview.tsx", sampling: "tabs/Sampling.tsx",
  surgery: "tabs/Surgery.tsx", builder: "tabs/Builder.tsx",
  tokens: "tabs/Tokens.tsx", embeddings: "tabs/Embeddings.tsx",
  attention: "tabs/Attention.tsx", mlp: "tabs/Mlp.tsx",
  residual: "tabs/Residual.tsx", cache: "tabs/Cache.tsx",
  weights: "tabs/Weights.tsx",
};

test("catalog has unique ids and labels, valid tabs, contiguous groups, and required sections", () => {
  const ids = SECTIONS.map((s) => s.id), labels = SECTIONS.map((s) => s.label);
  const validTabs = new Set(DESTINATIONS.map((d) => d.id));
  assert.equal(new Set(ids).size, ids.length);
  assert.equal(new Set(labels).size, labels.length);
  for (const s of SECTIONS) {
    assert.ok(validTabs.has(s.tab), `${s.id} has unknown tab ${s.tab}`);
    assert.ok(typeof s.label === "string" && s.label.trim().length > 0, s.id);
  }
  for (const tab of Object.keys(TAB_FILES)) {
    const seen = new Set(); let prev = null;
    for (const s of sectionsOf(tab)) {
      if (s.group !== prev) { assert.ok(!seen.has(s.group), `group "${s.group}" splits in ${tab}`); seen.add(s.group); prev = s.group; }
    }
  }
  for (const id of ["quick-training", "evaluation", "compare", "patching", "attribution", "corpus", "distillation", "retrieval", "saved-runs", "attention-graph", "compare-models", "sampler", "speculative", "constrained", "futures", "context-length", "cross-attention", "state-space", "experts"]) {
    assert.ok(ids.includes(id), `missing section ${id}`);
  }
});

test("every tab with sections renders each catalog Section id exactly once", () => {
  assert.deepEqual([...new Set(SECTIONS.map((s) => s.tab))].sort(), Object.keys(TAB_FILES).sort());
  for (const [tab, file] of Object.entries(TAB_FILES)) {
    const found = [];
    walkAst(parseSource(file), (n) => {
      if (n.type !== "JSXOpeningElement" || !["Section", "Fold"].includes(n.name?.name)) return;
      const id = attrLit(n, "id");
      assert.ok(id, `${file}: <Section> or <Fold> must have a literal string id`);
      found.push(id);
    });
    assert.deepEqual([...found].sort(), sectionsOf(tab).map((s) => s.id).sort(), file);
    assert.equal(new Set(found).size, found.length, `${file} has duplicate Section ids`);
  }
});

test("lessons reference valid catalog sections on matching tabs", () => {
  const byId = new Map(LESSONS.map((l) => [l.id, l]));
  for (const lesson of LESSONS) {
    for (const step of lesson.steps) {
      if (!step.section) continue;
      const entry = sectionById(step.section);
      assert.ok(entry, `${lesson.id}: unknown section ${step.section}`);
      assert.equal(entry.tab, step.tab, `${lesson.id}: ${step.section} belongs to ${entry.tab}, not ${step.tab}`);
    }
  }
  const patching = byId.get("patching").steps.filter((s) => s.tab === "experiments");
  assert.ok(patching.length > 0 && patching.every((s) => s.section === "patching"));
  for (const id of ["heads", "steering"]) assert.ok(byId.get(id).steps.some((s) => s.section === "compare"), id);
  for (const id of ["break-teach", "weight-update"]) assert.ok(byId.get(id).steps.some((s) => s.section === "quick-training"), id);
  const features = byId.get("sparse-features").steps;
  assert.ok(features.length > 0 && features.every((s) => s.section === "features"));
});

test("sectionBlocked matches textOnly for special models and Training guards optimizer with it", () => {
  for (const s of SECTIONS) assert.equal(sectionBlocked(s.id, null), null, s.id);
  for (const kind of ["encoder", "encoder_decoder", "state"]) {
    for (const s of SECTIONS) {
      const why = sectionBlocked(s.id, kind);
      if (s.textOnly) {
        assert.ok(typeof why === "string" && why.includes(s.label) && why.includes(s.textOnly), `${kind}:${s.id}`);
      } else {
        assert.equal(why, null, `${kind}:${s.id}`);
      }
    }
  }
  let guarded = false;
  walkAst(parseSource("tabs/Training.tsx"), (n) => {
    if (n.type !== "LogicalExpression" || n.operator !== "&&" || n.right?.type !== "JSXElement") return;
    if (!["Section", "Fold"].includes(n.right.openingElement.name?.name) || attrLit(n.right.openingElement, "id") !== "optimizer") return;
    const call = n.left?.type === "UnaryExpression" && n.left.operator === "!" ? n.left.argument : null;
    if (call?.type === "CallExpression" && call.callee?.name === "sectionBlocked" && call.arguments[0]?.value === "optimizer") guarded = true;
  });
  assert.ok(guarded, "Training.tsx must guard optimizer section with !sectionBlocked(\"optimizer\", ...)");
});

test("SectionList renders a labeled nav of grouped buttons and marks only blocked items", () => {
  for (const [tab, title] of [["training", "Training"], ["experiments", "Experiments"]]) {
    const html = renderList(tab, title, null);
    assert.ok(attr(tags(html, "nav")[0] ?? "", "aria-label"), `${tab} nav needs aria-label`);
    assert.deepEqual(tags(html, "div").filter((t) => attr(t, "role") === "group").map((t) => attr(t, "aria-label")), [...new Set(sectionsOf(tab).map((s) => s.group))]);
    const btns = buttons(html);
    assert.deepEqual(btns.map((b) => attr(b.tag, "data-go")), sectionsOf(tab).map((s) => s.id));
    for (const b of btns) assert.equal(attr(b.tag, "type"), "button");
    assert.ok(!html.includes("not for this model"), `${tab} normal model must have no blocked mark`);
  }
  for (const kind of ["encoder", "encoder_decoder", "state"]) {
    const marked = buttons(renderList("training", "Training", kind)).filter((b) => b.text.includes("not for this model")).map((b) => attr(b.tag, "data-go"));
    assert.deepEqual(marked, ["optimizer"], kind);
    assert.ok(!renderList("experiments", "Experiments", kind).includes("not for this model"), kind);
  }
});

test("openSection sets a fresh target, skips redundant setTab, and never fetches", () => {
  withGlobals({ fetch: noFetch }, () => {
    const calls = [];
    useLab.setState({ tab: "sampling", setTab: (t) => { calls.push(t); useLab.setState({ tab: t }); } });
    useUi.setState({ sectionNote: "optimizer" }); openSection("compare");
    const first = useUi.getState().sectionTarget;
    assert.deepEqual([calls, first, useUi.getState().sectionNote], [["experiments"], { id: "compare" }, null]);
    useUi.setState({ sectionNote: "optimizer" }); openSection("compare");
    const second = useUi.getState().sectionTarget;
    assert.deepEqual([calls, second, useUi.getState().sectionNote], [["experiments"], { id: "compare" }, null]);
    assert.notEqual(second, first);
  });
});

test("followSection focuses the heading and scrolls immediately when mounted", () => {
  withFakeDom((env) => {
    setModel("experiments");
    const { box, heading } = env.mountSection("compare"), run = env.start("compare");
    assert.deepEqual([run.done, heading.tabIndex, useUi.getState().notice, useUi.getState().sectionNote], [0, -1, null, null]);
    assert.deepEqual([heading.focusCalls, box.scrollCalls], [[{ preventScroll: true }], [{ block: "start", behavior: "instant" }]]);
    run.stop();
  });
});

test("followSection waits until mounted, then realigns when content grows", () => {
  withFakeDom((env) => {
    setModel("experiments");
    const run = env.start("patching");
    assert.deepEqual([run.done, useUi.getState().notice], [0, null]);
    const { box, heading } = env.mountSection("patching"); env.listPresent = true;
    env.observers.mutation[0].cb(); env.flushRaf();
    assert.deepEqual([heading.focusCalls.length, box.scrollCalls.length], [1, 1]);
    env.observers.resize[0].cb(); env.flushRaf();
    assert.deepEqual([heading.focusCalls.length, box.scrollCalls.length, run.done], [1, 2, 0]);
    run.stop();
  });
});

test("followSection reclaims focus only when heading is replaced and focus fell to body", () => {
  withFakeDom((env) => {
    setModel("experiments");
    const { heading: first } = env.mountSection("compare"), run = env.start("compare");
    assert.equal(first.focusCalls.length, 1);
    const second = makeEl("h2", env.doc);
    env.mountSection("compare", second); env.doc.activeElement = env.body;
    env.observers.mutation[0].cb(); env.flushRaf();
    assert.deepEqual([second.focusCalls.length, run.done], [1, 0]);
    const third = makeEl("h2", env.doc), elsewhere = makeEl("button", env.doc);
    env.mountSection("compare", third); env.doc.activeElement = elsewhere;
    env.observers.mutation[0].cb(); env.flushRaf();
    assert.deepEqual([third.focusCalls.length, env.doc.activeElement, run.done], [0, elsewhere, 1]);
    run.stop();
  });
});

test("followSection stops and cleans up after wheel, pointerdown, touchstart, or keydown", () => {
  for (const event of ["wheel", "pointerdown", "touchstart", "keydown"]) {
    withFakeDom((env) => {
      setModel("experiments"); env.mountSection("compare");
      const run = env.start("compare"); env.fireWindow(event);
      assert.deepEqual([run.done, env.winListeners.size, env.mainListeners.size, env.timers.size], [1, 0, 0, 0], event);
      assert.ok(env.observers.resize[0].disconnected && env.observers.mutation[0].disconnected, event);
    });
  }
});

test("followSection reports blocked section, unloaded model, and loading timeout", () => {
  withFakeDom((env) => {
    setModel("training", "state"); env.listPresent = true;
    const run = env.start("optimizer");
    assert.deepEqual([run.done, useUi.getState().sectionNote, useUi.getState().notice, env.timers.size], [1, "optimizer", null, 0]);
  });
  for (const extra of [{ model_state: "unloaded" }, { model: { loaded: false } }]) {
    withFakeDom((env) => {
      useUi.setState({ notice: null }); setModel("experiments", null, extra);
      const run = env.start("compare");
      assert.equal(run.done, 1);
      assert.ok(useUi.getState().notice?.includes(sectionById("compare").label));
      assert.deepEqual([env.h1.focusCalls.length, env.timers.size], [1, 0]);
    });
  }
  withFakeDom((env) => {
    useUi.setState({ notice: null }); setModel("experiments");
    const run = env.start("compare");
    assert.equal(run.done, 0); env.fireTimer(15000);
    assert.equal(run.done, 1);
    assert.ok(useUi.getState().notice?.includes(sectionById("compare").label));
    assert.ok(env.winListeners.size === 0 && env.observers.mutation[0].disconnected);
  });
});

test("followSection handles blocked page without a list, unloaded builder, and scroll height checks", () => {
  withFakeDom((env) => {
    useUi.setState({ notice: null, sectionNote: null }); setModel("sampling", "state");
    const run = env.start("sampler");
    assert.deepEqual([run.done, useUi.getState().notice, useUi.getState().sectionNote, env.h1.focusCalls.length], [1, sectionBlocked("sampler", "state"), null, 1]);
  });
  withFakeDom((env) => {
    useUi.setState({ notice: null }); setModel("builder", null, { model_state: "unloaded" });
    const run = env.start("experts");
    assert.deepEqual([run.done, useUi.getState().notice, env.h1.focusCalls.length], [0, null, 0]);
    const { box, heading } = env.mountSection("experts");
    env.observers.mutation[0].cb(); env.flushRaf();
    assert.deepEqual([heading.focusCalls.length, box.scrollCalls.length, run.done], [1, 1, 0]);
    run.stop();
  });
  withFakeDom((env) => {
    setModel("experiments"); env.mountSection("compare");
    const run = env.start("compare");
    env.main.scrollHeight = 1200; env.main.scrollTop = 200; env.fireScroll();
    assert.equal(run.done, 0);
    assert.ok(env.winListeners.size > 0 && !env.observers.mutation[0].disconnected);
    env.main.scrollHeight = 1000; env.main.scrollTop = 200; env.fireScroll();
    assert.deepEqual([run.done, env.winListeners.size, env.mainListeners.size, env.timers.size], [1, 0, 0, 0]);
    assert.ok(env.observers.resize[0].disconnected && env.observers.mutation[0].disconnected);
  });
});
