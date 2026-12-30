import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { after, afterEach, before, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { fileURLToPath } from "node:url";
import { parseSync } from "vite";
import { close, load } from "./load.mjs";

const srcRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../src");
let P, numbers, Learn, FlowModes, DebugBanner, DESTINATIONS, NoPrompt, refusal, OpMath, useLessons, sourceOf, CONCEPTS, GLOSSARY;
before(async () => {
  P = await load("/src/flow/walk/plan.ts");
  numbers = (await load("/src/flow/walk/numbers.tsx")).views;
  ({ Learn } = await load("/src/tabs/Learn.tsx"));
  ({ FlowModes } = await load("/src/flow/walk/Walk.tsx"));
  ({ DebugBanner } = await load("/src/shell/DebugBanner.tsx"));
  ({ DESTINATIONS } = await load("/src/shell/sections.ts"));
  ({ OpMath } = await load("/src/lessons/LessonUi.tsx"));
  ({ sourceOf } = await load("/src/lessons/source.ts"));
  ({ useLessons } = await load("/src/lessons/store.ts"));
  ({ CONCEPTS } = await load("/src/concepts.ts"));
  ({ GLOSSARY } = await load("/src/glossary.ts"));
  ({ refusal } = await load("/src/api.ts"));
  ({ NoPrompt } = await load("/src/components/ui.tsx"));
});
const kept = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
afterEach(() => { kept ? Object.defineProperty(globalThis, "localStorage", kept) : delete globalThis.localStorage; });
after(close);

/** A browser store holding this bookmark. "blocked" throws, as private windows can. */
const bookmark = (value) => {
  const kept = new Map(value === null ? [] : [["glassbox.flow.step", value]]);
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true, writable: true,
    value: value === "blocked"
      ? { getItem() { throw new Error("blocked"); }, setItem() { throw new Error("blocked"); } }
      : { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, String(v)), removeItem: (k) => kept.delete(k) },
  });
};
const text = (html) => html.replace(/<!--.*?-->/g, "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");
const full = {
  attention: true, chat: true, several: true, rope: true, learnedPlaces: true,
  norm: true, causal: true, neurons: true, below: true, above: true, heads: true,
};
const at = (steps, id) => P.progressOf(steps, steps.find((s) => s.id === id));

// ---------------------------------------------------------------- progress
test("the walk tells its own length apart from the length of a chapter", () => {
  const steps = P.stepsFor(full);
  assert.equal(at(steps, "job"), `Step 1 of ${steps.length} · Chapter 1 of 8: The job`);
  assert.equal(at(steps, "ids"), `Step 4 of ${steps.length} · Chapter 2 of 8: Text to numbers (3 of 8)`);
  assert.equal(at(steps, "recap"), `Step ${steps.length} of ${steps.length} · Chapter 8 of 8: Go round (4 of 4)`);
});

test("a model with fewer steps is counted by its own steps", () => {
  const steps = P.stepsFor({ ...full, chat: false, learnedPlaces: false, rope: false });
  assert.equal(steps.length, P.stepsFor(full).length - 3);
  assert.equal(at(steps, "ids"), `Step 3 of ${steps.length} · Chapter 2 of 8: Text to numbers (2 of 6)`);
});

test("chapters a model does not have leave no gap in the numbers", () => {
  const steps = P.stepsFor({ ...full, attention: false });
  assert.deepEqual(P.chaptersOf(steps).map((c) => [c.n, c.id]), [[1, "job"], [2, "numbers"], [3, "choose"], [4, "again"]]);
  assert.match(at(steps, "one-list"), / · Chapter 3 of 4: Choose a token \(1 of 5\)$/);
});

test("every step of every kind of model has its place, and each chapter counts to its end", () => {
  for (const key of [null, ...Object.keys(full)]) {
    const steps = P.stepsFor(key ? { ...full, [key]: false } : full);
    const chapters = P.chaptersOf(steps);
    assert.deepEqual(chapters.flatMap((c) => c.steps), steps, key);
    steps.forEach((s, i) => assert.ok(P.progressOf(steps, s).startsWith(`Step ${i + 1} of ${steps.length} · Chapter `), `${key} ${s.id}`));
    for (const c of chapters) assert.match(P.progressOf(steps, c.steps.at(-1)), c.steps.length > 1 ? new RegExp(`\\(${c.steps.length} of ${c.steps.length}\\)$`) : /[a-z]$/);
  }
});

// ---------------------------------------------------------------- where a reader starts
test("the bookmark gives back a real step and survives a store that refuses", () => {
  for (const [value, step] of [["query", "query"], ["job", "job"], ["gone-step", null], ["", null], [null, null], ["blocked", null]]) {
    bookmark(value);
    assert.equal(P.savedStep(), step, String(value));
  }
  P.saveStep("mask"); // The store still refuses: nothing may throw.
  bookmark(null);
  P.saveStep("mask");
  assert.equal(P.savedStep(), "mask");
});

test("Learn starts the walk from the beginning, and offers to resume only once it was begun", () => {
  for (const [value, resume] of [[null, false], ["job", false], ["gone-step", false], ["blocked", false], ["query", true]]) {
    bookmark(value);
    const html = renderToString(h(Learn));
    assert.match(html, /data-testid="learn-walk" href="#flow\/walk\/job">Start from the beginning</);
    assert.equal(html.includes('data-testid="learn-resume" href="#flow/walk"'), resume, String(value));
    for (const id of ["learn-start", "learn-tour", "learn-search"]) assert.ok(html.includes(id), id);
  }
  assert.deepEqual(P.startFromHash(P.walkHash("job")), { view: "walk", step: "job" });
  assert.deepEqual(P.startFromHash(P.WALK_HASH), { view: "walk", step: null });
});

const jobWalk = (over = {}) => ({
  prompt: "The cat sat on the",
  acts: { busy: false },
  has: { chat: true },
  j: {
    written: 0,
    flow: {
      tokens: [{ text: "The cat sat on the" }],
      top: [
        { id: 1, text: " mat", p: 0.72 },
        { id: 2, text: " floor", p: 0.15 },
        { id: 3, text: " rug", p: 0.0042 },
      ],
    },
  },
  ...over,
});

test("a first-time reader learns what a token is before using the word", () => {
  bookmark(null);
  const learn = text(renderToString(h(Learn)));
  assert.match(learn, /next token, a small piece of text such as a word, part of a word or punctuation/);
  assert.match(numbers.job.head().join(" "), /next token/);
  assert.equal(numbers.job.fold, "Why one token at a time?");
  const why = text(renderToString(h("div", null, numbers.job.why({}))));
  assert.match(why, /token is a small piece of text: a word, part of a word, punctuation or a space/);
});

test("Step by step, Glass and Map are explained where they are chosen", () => {
  const show = (props) => renderToString(h(FlowModes, { openMap() {}, ...props }));
  for (const props of [{}, { glass: true }]) {
    const html = show(props);
    const match = html.match(/<details\b([^>]*)>\s*<summary>([^<]+)<\/summary>([\s\S]*?)<\/details>/);
    assert.ok(match, "expected a details control");
    const [, attrs, summary, body] = match;
    assert.equal(summary.trim(), "What are these views?");
    assert.doesNotMatch(attrs, /\bopen\b/i);
    const inside = text(body);
    for (const [name, about] of [
      ["Step by step", "explains one prediction"],
      ["Glass", "is one long scene"],
      ["Map", "shows every part"],
    ]) {
      assert.ok(body.includes(`<b>${name}</b>`), name);
      assert.match(inside, new RegExp(`${name} ${about}`), name);
    }
  }
});

test("the first diagram links the prompt, the empty slot, and ranked chances", () => {
  const html = renderToString(h(numbers.job.picture, { W: jobWalk() }));
  const promptAt = html.indexOf("The cat sat on the");
  const slotAt = html.indexOf('aria-label="next token goes here"');
  const listMatch = html.match(/<ol>([\s\S]*?)<\/ol>/);
  assert.ok(listMatch, "expected a candidate list");
  assert.ok(promptAt >= 0 && slotAt > promptAt && listMatch.index > slotAt);
  const rows = [...listMatch[1].matchAll(/<li>([\s\S]*?)<\/li>/g)].map(([, li]) => [
    li.match(/<b>([^<]+)<\/b>/)?.[1],
    li.match(/<strong>([^<]+)<\/strong>/)?.[1],
  ]);
  assert.deepEqual(rows, [["mat", "72%"], ["floor", "15%"], ["rug", "0.42%"]]);
  const visible = text(html);
  assert.match(visible, /Only chances\. The slot is still empty\./);
  assert.match(visible, /Token\s*: a word, part of a word or punctuation\./);
});

const rawJobText = (html) =>
  (html.match(/<p class="w-job-text"[^>]*>([\s\S]*?)<\/p>/)?.[1] ?? "")
    .replace(/<!--.*?-->/g, "")
    .replace(/<[^>]+>/g, "");

test("once a reply has begun, it stands between the prompt and the slot", () => {
  const base = jobWalk();
  const html = renderToString(h(numbers.job.picture, {
    W: {
      ...base,
      prompt: "Hello world",
      j: {
        written: 2,
        flow: {
          tokens: [{ text: "Hello world" }, { text: "UNSHOWN" }, { text: "Hi " }, { text: "there" }],
          top: base.j.flow.top,
        },
      },
    },
  }));
  const promptAt = html.indexOf("Hello world");
  const replyAt = html.indexOf("Hi there");
  const slotAt = html.indexOf('aria-label="next token goes here"');
  assert.ok(promptAt >= 0 && replyAt > promptAt && slotAt > replyAt);
  assert.ok(!html.includes("UNSHOWN"));
  assert.equal(rawJobText(html), "Hello world\nHi there next token");
});

test("in raw mode, generated tokens follow the prompt inline with exact spaces and no repeats", () => {
  const base = jobWalk();
  const tokens = [{ text: "The cat sat" }, { text: " on the" }, { text: "  mat" }];
  const withPrompt = renderToString(h(numbers.job.picture, {
    W: { ...base, has: { chat: false }, prompt: "The cat sat", j: { written: 2, flow: { tokens, top: base.j.flow.top } } },
  }));
  assert.equal(rawJobText(withPrompt), "The cat sat on the  mat next token");
  assert.ok(!rawJobText(withPrompt).includes("\n"));
  const promptAt = withPrompt.indexOf("The cat sat");
  const contAt = withPrompt.indexOf(" on the  mat");
  const slotAt = withPrompt.indexOf('aria-label="next token goes here"');
  assert.ok(promptAt >= 0 && contAt > promptAt && slotAt > contAt);

  const noPrompt = renderToString(h(numbers.job.picture, {
    W: { ...base, has: { chat: false }, prompt: "", j: { written: 2, flow: { tokens, top: base.j.flow.top } } },
  }));
  assert.equal(rawJobText(noPrompt), "The cat sat on the  mat next token");
});

test("a prompt over 100 characters is shortened to its end without splitting an emoji", () => {
  const end = "😀" + "x".repeat(99);
  const html = renderToString(h(numbers.job.picture, {
    W: jobWalk({ prompt: "lead " + end }),
  }));
  const shown = text(html.match(/<p class="w-job-text"[^>]*>([\s\S]*?)<span class="w-job-gap"/)?.[1] ?? "").trim();
  assert.equal(shown, "…" + end);
  assert.ok(!html.includes("lead"));
  assert.doesNotMatch(shown, /(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]|[\uD800-\uDBFF](?![\uDC00-\uDFFF])/);
});

// ---------------------------------------------------------------- what is paused, and plain words
test("a Debug run says what is paused, why, and how to carry on", () => {
  for (const state of ["ready", "running", "pause_requested", "paused"]) {
    const said = text(renderToString(h(DebugBanner, { snapshot: { state, lease: { seconds: 45 } }, open() {} })));
    assert.match(said, /Editing and generating are paused here because a run in Debug is using the model/);
    assert.match(said, /open Debug and press Stop/);
    assert.match(said, /ends by itself after 45 seconds/);
    assert.match(said, /Open Debug/);
    assert.doesNotMatch(said, /\bv1\b|lease|cursor|revision|_/);
  }
});

test("a change refused during a Debug run is explained the same way, and other refusals keep their own words", () => {
  const said = refusal(423, "debug control owns the live session; mutation rejected");
  assert.match(said, /Nothing was changed: a run in Debug is using the model\. Open Debug and press Stop/);
  assert.equal(refusal(423, "generation is running"), "generation is running");
  assert.equal(refusal(409, "debug control owns the live session"), "debug control owns the live session");
});

test("a worked example says whether its numbers were measured, previewed or made up", () => {
  const show = (id) => {
    const first = useLessons.getInitialState(), kept = first.data;
    first.data = { model_revision: 7, challenges: [], operations: [{
      id, title: "Example", tab: "sampling", model_revision: 7, revision: 3, support: { supported: true },
      formula: { expression: "a", substituted: "b", result: "c", steps: [] }, provenance: "model revision 7 · how it was made", labels: { kind: "kind of math" },
    }] }; // Zustand SSR reads the initial state object.
    try { return text(renderToString(h(OpMath, { opId: id }))); }
    finally { first.data = kept; }
  };
  for (const id of ["prompt_to_next_token", "change_head", "find_cache_error"]) {
    assert.equal(sourceOf({ id }).kind, "measured", id);
    assert.match(show(id), /from the loaded model.*come from the loaded model and your current text.*bound to model revision 7/, id);
  }
  for (const [id, kind, said] of [
    ["build_tiny_model", "preview", /preview.*Tiny Llama\. It is not the loaded model, and nothing has been built/],
    ["trace_weight_update", "example", /fixed example.*made-up numbers.*nothing comes from the loaded model/],
  ]) {
    assert.equal(sourceOf({ id }).kind, kind);
    assert.match(show(id), said);
    assert.match(show(id), /how it was made/);
    assert.doesNotMatch(show(id), /revision 7|rev 7/, id);
  }
  assert.equal(sourceOf({ id: "added_later" }), null);
  assert.doesNotMatch(show("added_later"), /from the loaded model|bound to/);
});

test("Learn does not say that every example uses the loaded model or that every entry has a tool", () => {
  bookmark(null);
  const learn = text(renderToString(h(Learn)));
  assert.match(learn, /whether its numbers come from the loaded model, a preview or a fixed example/);
  assert.doesNotMatch(learn, /real numbers from the loaded model|operations use the loaded model|Every term and control|Each one links|each linked/);
});

test("tokens are explained without promising how a word is split", () => {
  const about = CONCEPTS.find((c) => c.id === "token").body, term = GLOSSARY.token;
  for (const said of [about, `${term.what} ${term.why}`]) {
    assert.match(said, /receives (a list of )?token IDs, not the text itself/);
    assert.match(said, /common word may be one token or several/);
    assert.match(said, /spaces? .*split/);
  }
  for (const f of ["concepts.ts", "glossary.ts", "tabs/Tokens.tsx", "tour/lessons.tsx", "flow/journey/steps.tsx", "flow/glass/TokenizerPage.tsx", "flow/glass/Glass.tsx", "flow/walk/numbers.tsx"])
    assert.doesNotMatch(readFileSync(path.join(srcRoot, f), "utf8"), /never sees? (the |individual )?letters|common words (are|merge into|stay)|can’t read letters/i, f);
});

test("the menus and command search describe a page in the same words", () => {
  const app = readFileSync(path.join(srcRoot, "App.tsx"), "utf8");
  for (const { id, desc } of DESTINATIONS) {
    assert.ok(desc.length > 20 && desc.length <= 90, `${id}: ${desc.length}`);
    assert.ok(!app.includes(desc), id);
  }
  assert.match(app, /DESTINATIONS\.filter/);
  assert.match(text(renderToString(h(NoPrompt))), /Context panel and press Apply prompt/);
});

test("no page explains itself with internal names or promises what sampling and training cannot do", () => {
  const found = [];
  const visit = (rel) => {
    const parsed = parseSync(rel, readFileSync(path.join(srcRoot, rel), "utf8"));
    assert.deepEqual(parsed.errors, [], rel);
    const walk = (n, attr) => {
      if (!n || typeof n !== "object") return;
      if (Array.isArray(n)) return n.forEach((x) => walk(x, attr));
      if (n.type === "ImportDeclaration") return;
      if (n.type === "JSXAttribute") attr = n.name.name;
      const said = n.type === "JSXText" ? n.value : n.type === "TemplateElement" ? n.value.cooked : n.type === "Literal" && typeof n.value === "string" ? n.value : "";
      // Code values have no space in them. A sentence or a label with a unit does.
      if (/\S\s+\S/.test(said) && attr !== "className") {
        if (/\bv1\b(?!,)|legacy|\/api\/|resettable|substituted equations/i.test(said) && !/descriptor \+ slices/.test(said)) found.push(`${rel}: ${said.trim().slice(0, 90)}`);
        if (/\bsafer\b|\bsafest\b|very safe|watch the loss drop/i.test(said)) found.push(`${rel}: ${said.trim().slice(0, 90)}`);
      }
      for (const v of Object.values(n)) walk(v, attr);
    };
    walk(parsed.program, "");
  };
  for (const dir of ["tabs", "shell", "panels", "tour", "lessons", "components"])
    for (const f of readdirSync(path.join(srcRoot, dir))) if (/\.tsx?$/.test(f)) visit(`${dir}/${f}`);
  for (const f of ["App.tsx", "glossary.ts", "concepts.ts", ...["qkv/Qkv", "mlp/Mlp", "sampling/Sampling", "embed/Embedding", "position/Position", "surgery/Surgery",
    "cache/Cache", "mix/Mix", "norm/Norm", "scores/Scores", "weights/Weights", "runtime/Runtime", "readout/Readout"].map((w) => `${w}Workbench.tsx`)]) visit(f);
  assert.deepEqual(found, []);
});
