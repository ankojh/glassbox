import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import fs from "node:fs";
import { close, load } from "./load.mjs";

let scoreEntry, rankBy, searchLearn, commandItems, searchItems, CONCEPTS, LEARN_GROUPS, LEARN_STORIES, LEARN_SOURCES, composeForTryIt, GLOSSARY, LESSONS, SUGGESTED_FIRST_THREE, EVERYDAY, DESTINATIONS, SECTIONS, sectionById, Learn, useLab, useUi, initialLab, initialUi;
let items;

const FAKE_OPS = [
  { id: "op_softmax", title: "Scaled softmax", summary: "Turns raw logits into normalized probabilities", keywords: ["softmax"], formula: { expression: "exp(z_i / T) / sum_j exp(z_j / T)", substituted: "exp(2 / 1) / 10", result: "0.73" } },
  { id: "op_decay", title: "Decoupled decay", summary: "Shrinks parameters by a fixed fraction each step", keywords: ["adamw"], formula: { expression: "w - lr * wd * w", substituted: "1 - 0.001 * 0.01 * 1", result: "0.99999" } },
  { id: "op_kl", title: "KL penalty", summary: "Measures divergence between two distributions", keywords: ["kl"], formula: { expression: "sum(p * log(p / q))", substituted: "0.4 * log(2)", result: "0.28" } },
];

before(async () => {
  ({ scoreEntry, rankBy } = await load("/src/lib/search.ts"));
  ({ searchLearn } = await load("/src/lib/catalog.ts"));
  ({ commandItems, searchItems } = await load("/src/shell/CommandPalette.tsx"));
  ({ CONCEPTS, LEARN_GROUPS } = await load("/src/concepts.ts"));
  ({ LEARN_STORIES, LEARN_SOURCES, composeForTryIt } = await load("/src/learn/stories.tsx"));
  ({ GLOSSARY } = await load("/src/glossary.ts"));
  ({ LESSONS, SUGGESTED_FIRST_THREE } = await load("/src/tour/lessons.tsx"));
  ({ EVERYDAY } = await load("/src/lib/everyday.ts"));
  ({ DESTINATIONS, SECTIONS, sectionById } = await load("/src/shell/sections.ts"));
  ({ Learn } = await load("/src/tabs/Learn.tsx"));
  ({ useLab } = await load("/src/store.ts"));
  ({ useUi } = await load("/src/shell/store.ts"));
  initialLab = useLab.getState();
  initialUi = useUi.getState();
  items = commandItems({}, null, FAKE_OPS);
});
beforeEach(() => { useLab.setState(initialLab, true); useUi.setState(initialUi, true); });
after(() => { useLab.setState(initialLab, true); useUi.setState(initialUi, true); close(); });

function withNoFetch(fn) {
  const saved = Object.getOwnPropertyDescriptor(globalThis, "fetch");
  Object.defineProperty(globalThis, "fetch", { value: () => { throw new Error("unexpected fetch"); }, configurable: true, writable: true });
  try { return fn(); }
  finally { saved ? Object.defineProperty(globalThis, "fetch", saved) : delete globalThis.fetch; }
}

const attr = (tag, name) => tag.match(new RegExp(`\\s${name}="([^"]*)"`))?.[1] ?? null;
const conceptPlace = (c) => ({ tab: c.tab, section: c.section ?? null });
const openCmd = (item) => {
  const tabs = [];
  useLab.setState({ tab: "learn", setTab: (t) => { tabs.push(t); useLab.setState({ tab: t }); } });
  useUi.setState({ sectionTarget: null, sectionNote: null });
  item.run();
  return { tab: useLab.getState().tab, section: useUi.getState().sectionTarget?.id ?? null, tabs };
};

test("top queries put concepts first and open the right tool in both searches without fetching", () => {
  const expected = [
    ["RAG", "experiments", "retrieval"],
    ["retrieval", "experiments", "retrieval"],
    ["distillation", "training", "distillation"],
    ["MoE", "builder", "experts"],
    ["mixture of experts", "builder", "experts"],
    ["top p", "sampling", "sampler"],
    ["top-p", "sampling", "sampler"],
    ["LoRA", "training", "adapters"],
    ["KV cache", "cache", null],
  ];
  withNoFetch(() => {
    for (const [q, tab, section] of expected) {
      const learn = searchLearn(q, FAKE_OPS);
      assert.equal(learn.order[0], "concepts", `${q} order[0]`);
      assert.deepEqual(conceptPlace(learn.concepts[0].item), { tab, section }, `${q} learn concept`);
      const first = searchItems(items, q)[0];
      assert.ok(first, `${q} cmd result`);
      const landed = openCmd(first);
      assert.deepEqual({ tab: landed.tab, section: landed.section }, { tab, section }, `${q} cmd -> ${first.id}`);
    }
  });
});

test("short acronyms do not match inside longer words", () => {
  for (const q of ["RAG", "MoE", "DPO"]) {
    const re = new RegExp(`\\b${q}\\b`, "i");
    const res = searchLearn(q, FAKE_OPS);
    for (const { item: [key, e] } of res.glossary) {
      const text = [key, e.title, ...(e.aliases ?? []), e.what, e.up, e.down, e.why, e.example].filter(Boolean).join(" ");
      assert.match(text, re, `${q} falsely matched glossary ${key}`);
    }
    for (const { item: c } of res.concepts) {
      const text = [c.id, c.title, ...(c.aliases ?? []), c.body, c.try, c.limit].filter(Boolean).join(" ");
      assert.match(text, re, `${q} falsely matched concept ${c.id}`);
    }
  }
  const ragGloss = searchLearn("RAG", FAKE_OPS).glossary.map((x) => x.item[0]);
  assert.ok(!ragGloss.includes("typical_p") && !ragGloss.includes("adam"));
  const body = (text) => ({ names: ["Unrelated"], body: text });
  assert.equal(scoreEntry(body("A ragged fragment, on average."), "rag"), 0, "start, middle and end of longer words");
  assert.ok(scoreEntry(body("Used by RAG."), "rag") > 0, "the word by itself");
});

test("punctuation and case fold cleanly and bracketed names match both ways", () => {
  const variants = ["top p", "top-p", "Top_P", "TOP-P"];
  const learnFirst = variants.map((q) => searchLearn(q, FAKE_OPS).concepts[0]?.item.id);
  const cmdFirst = variants.map((q) => searchItems(items, q).slice(0, 3).map((i) => i.id));
  assert.deepEqual(learnFirst, Array(variants.length).fill("topk"));
  for (const list of cmdFirst) assert.deepEqual(list, cmdFirst[0]);

  const entry = { names: ["Mixture of experts (MoE)"] };
  assert.ok(scoreEntry(entry, "mixture of experts") >= 120);
  assert.ok(scoreEntry(entry, "moe") >= 120);
  assert.ok(scoreEntry(entry, "mixture of experts moe") >= 120);
  assert.equal(searchLearn("nucleus", FAKE_OPS).glossary[0]?.item[0], "top_p");
  assert.equal(searchLearn("top-p", FAKE_OPS).glossary[0]?.item[0], "top_p");
});

test("formulas match with and without spaces and plain words still find operations", () => {
  assert.equal(searchLearn("exp(z_i / T) / sum_j exp(z_j / T)", FAKE_OPS).operations[0]?.item.id, "op_softmax");
  assert.equal(searchLearn("exp(z_i/T)/sum_jexp(z_j/T)", FAKE_OPS).operations[0]?.item.id, "op_softmax");
  assert.equal(searchLearn("w - lr * wd * w", FAKE_OPS).operations[0]?.item.id, "op_decay");
  assert.equal(searchLearn("w-lr*wd*w", FAKE_OPS).operations[0]?.item.id, "op_decay");
  assert.equal(searchLearn("divergence between two distributions", FAKE_OPS).operations[0]?.item.id, "op_kl");
  assert.ok(searchLearn("max(0, p − q)", FAKE_OPS).glossary.some((x) => x.item[0] === "residual_distribution"));
  assert.ok(searchLearn("max(0,p-q)", FAKE_OPS).glossary.some((x) => x.item[0] === "residual_distribution"));
});

test("nonsense matches nothing and empty query keeps all items in original order", () => {
  const miss = searchLearn("qzxqzxvv", FAKE_OPS);
  for (const k of ["operations", "lessons", "glossary", "concepts"]) assert.deepEqual(miss[k], [], k);
  assert.deepEqual(searchItems(items, "qzxqzxvv"), []);

  const empty = searchLearn("", FAKE_OPS);
  assert.deepEqual(empty.operations.map((x) => x.item.id), FAKE_OPS.map((o) => o.id));
  assert.deepEqual(empty.lessons.map((x) => x.item.l.id), LESSONS.map((l) => l.id));
  assert.deepEqual(empty.glossary.map((x) => x.item[0]), Object.keys(GLOSSARY));
  assert.deepEqual(empty.concepts.map((x) => x.item.id), CONCEPTS.map((c) => c.id));
  assert.deepEqual(searchItems(items, "").map((i) => i.id), items.slice(0, 60).map((i) => i.id));
});

test("ranking orders exact before prefix before body, preserves ties, groups results, and caps at 60", () => {
  const sample = [
    { id: "body", names: ["Unrelated"], body: "This discusses beacon mechanics." },
    { id: "prefix", names: ["Beacon tower"], body: "A tall structure." },
    { id: "exact", names: ["Beacon"], body: "A signal." },
  ];
  assert.deepEqual(rankBy(sample, (x) => x, "beacon").map((x) => x.item.id), ["exact", "prefix", "body"]);

  const ties = [{ id: "a", names: ["Widget"] }, { id: "b", names: ["Widget"] }, { id: "c", names: ["Widget"] }];
  assert.deepEqual(rankBy(ties, (x) => x, "widget").map((x) => x.item.id), ["a", "b", "c"]);

  const many = Array.from({ length: 80 }, (_, i) => ({
    id: `m${i}`, group: i % 2 === 0 ? "Topics" : "Glossary", title: `Alpha ${i}`, desc: "",
    find: { names: [`Alpha ${i}`] }, run() {},
  }));
  const capped = searchItems(many, "alpha");
  assert.equal(capped.length, 60);
  const seen = new Set(); let prev = null;
  for (const r of capped) {
    if (r.group !== prev) { assert.ok(!seen.has(r.group), `group ${r.group} split`); seen.add(r.group); prev = r.group; }
  }
});

test("catalog coverage, links, uniqueness, bodies, and new-topic try prompts hold", () => {
  assert.equal(DESTINATIONS.length, 17);
  for (const d of DESTINATIONS) assert.ok(CONCEPTS.some((c) => c.tab === d.id), `no concept for tab ${d.id}`);
  for (const s of SECTIONS) {
    const linked = CONCEPTS.some((c) => c.section === s.id);
    const searchable = searchItems(items, s.label).some((i) => i.id === `section:${s.id}`);
    assert.ok(linked || searchable, `section ${s.id} is neither linked nor findable by label`);
  }
  const cids = CONCEPTS.map((c) => c.id), cidSet = new Set(cids);
  assert.equal(cidSet.size, cids.length);
  for (const c of CONCEPTS) {
    assert.ok(c.body.trim().length > 0, `empty body on ${c.id}`);
    if (c.section) assert.equal(sectionById(c.section)?.tab, c.tab, `${c.id} section ${c.section} tab mismatch`);
  }
  for (const [k, e] of Object.entries(GLOSSARY)) {
    if (e.learn) assert.ok(cidSet.has(e.learn), `glossary ${k} points to missing concept ${e.learn}`);
  }
  const oldWithoutTry = new Set(["prefill", "scale", "loss", "gradient", "quant", "pruning", "lowrank"]);
  const newGroups = new Set(["How it is made", "How to use it well", "Where it fails", "How it runs"]);
  for (const c of CONCEPTS.filter((x) => newGroups.has(x.group) && !oldWithoutTry.has(x.id))) {
    assert.ok(c.try?.trim().length > 0, `missing try on new topic ${c.id}`);
  }
});

test("ticket 06: 92 unique concepts in 5 ordered groups, 11 illustrated stories, safe wording, and valid try-it links", () => {
  assert.equal(CONCEPTS.length, 92);
  assert.deepEqual([...LEARN_GROUPS], ["How it predicts", "How it is made", "How to use it well", "Where it fails", "How it runs"]);
  assert.deepEqual(LEARN_GROUPS.map((g) => CONCEPTS.filter((c) => c.group === g).length), [51, 20, 5, 6, 10]);

  const expectedStories = [
    "how-made", "makes-things-up", "what-it-knows", "scale", "examples",
    "step-by-step", "tools", "testing", "safety", "images-sound", "speed-cost",
  ];
  assert.deepEqual(Object.keys(LEARN_STORIES).sort(), [...expectedStories].sort());

  const commercialNames = /\b(GPT-4|ChatGPT|Claude|Gemini|PaLM|Llama 3|Gemma)\b/i;
  for (const id of expectedStories) {
    const s = LEARN_STORIES[id];
    const c = CONCEPTS.find((x) => x.id === id);
    assert.ok(c, `missing concept for story ${id}`);
    assert.ok(s.oneSentence.trim().length > 0, id);
    assert.ok(s.folds.length >= 3, id);
    assert.ok(s.sayPlainly.trim().length > 0, id);
    assert.ok(s.sources.length > 0, id);
    for (const sid of s.sources) assert.ok(LEARN_SOURCES[sid], `${id}: missing source ${sid}`);
    for (const t of s.tryIts) {
      if (t.place?.section) assert.equal(sectionById(t.place.section).tab, t.place.tab, `${id}: try-it section mismatch`);
      if (t.goFurther?.place.section) assert.equal(sectionById(t.goFurther.place.section).tab, t.goFurther.place.tab, `${id}: goFurther mismatch`);
      if (t.lessonId) assert.ok(LESSONS.some((l) => l.id === t.lessonId), `${id}: missing lesson ${t.lessonId}`);
    }
    const html = renderToString(h(s.picture));
    assert.ok(html.length > 40, `${id} picture empty`);
    assert.doesNotMatch(s.oneSentence + s.sayPlainly + (s.sayToo ?? ""), commercialNames, `${id} names commercial model`);
    if (id === "safety") {
      const rendered = s.folds.map((f) => renderToString(h("p", null, f.a))).join(" ");
      assert.doesNotMatch(rendered, /43%|56%|8%|5%/, "safety must not print measured bias percentages");
    }
  }

  // Verify PutTextButton routes through sendText() and builds clean chat/raw payloads.
  const storiesSrc = fs.readFileSync(new URL("../src/learn/stories.tsx", import.meta.url), "utf8");
  assert.match(storiesSrc, /await sendText\("\/compose"/);
  assert.doesNotMatch(storiesSrc, /\.act\("\/compose"/);
  const tpl = { start: "<|im_start|>", end: "<|im_end|>", after_role: "\n", add_generation_prompt: true };
  const multi = {
    mode: "chat",
    raw: "old raw",
    template: tpl,
    messages: [
      { role: "system", content: "Custom sys." },
      { role: "user", content: "First Q" },
      { role: "assistant", content: "First A", open: true },
    ],
  };
  assert.deepEqual(composeForTryIt(multi, { mode: "chat", text: "New Q" }), {
    ...multi,
    messages: [{ role: "system", content: "Custom sys." }, { role: "user", content: "New Q" }],
  });
  const emptyRaw = { mode: "raw", raw: "hi", template: tpl, messages: [] };
  assert.deepEqual(composeForTryIt(emptyRaw, { mode: "chat", text: "Ask" }), {
    ...emptyRaw,
    mode: "chat",
    messages: [{ role: "system", content: "You are a helpful assistant." }, { role: "user", content: "Ask" }],
  });
  assert.deepEqual(composeForTryIt(multi, { mode: "raw", text: "Raw Q" }), { ...multi, mode: "raw", raw: "Raw Q" });
  const safetyBias = LEARN_STORIES.safety.tryIts[1].steps.join(" ");
  assert.equal((safetyBias.match(/Preview next/g) ?? []).length, 2);
  // Every defined source should be cited by at least one story.
  const cited = new Set(Object.values(LEARN_STORIES).flatMap((s) => s.sources));
  for (const sid of Object.keys(LEARN_SOURCES)) assert.ok(cited.has(sid), `unused source ${sid}`);

  // Verify all 17 lessons, easiest-first order, suggested first 3, teaches lines, and 3 updated takeaways.
  assert.equal(LESSONS.length, 17);
  assert.deepEqual([...SUGGESTED_FIRST_THREE], ["one-token", "temperature", "tokens"]);
  assert.deepEqual(LESSONS.slice(0, 3).map((l) => l.id), ["one-token", "temperature", "tokens"]);
  for (const l of LESSONS) assert.ok(l.teaches?.trim().length > 10, `missing teaches on ${l.id}`);
  assert.equal(
    LESSONS.find((l) => l.id === "induction").takeaway,
    "A few attention heads do much of the copying from earlier text. If the loss on the repeated half went up when you switched them off, those heads help this model copy. It can still use earlier text in other ways.",
  );
  assert.equal(
    LESSONS.find((l) => l.id === "steering").takeaway,
    "Adding one list of numbers (a vector) inside the model can change the mood of its text, while its weights stay the same. This fits the idea that some concepts are stored as directions, but one test doesn't prove it.",
  );
  assert.match(
    LESSONS.find((l) => l.id === "patching").takeaway,
    /The bright cells show where copying brings the answer back\. The same information may also be in other places\.$/,
  );

  // Everyday queries for the 11 new topics hit their target topic first/top 2.
  for (const [id, q] of [
    ["makes-things-up", "why does it make things up"],
    ["how-made", "how is an AI made"],
    ["what-it-knows", "cut-off date"],
    ["scale", "scaling laws"],
    ["examples", "teach it by example"],
    ["step-by-step", "why is it bad at maths"],
    ["tools", "what is an agent"],
    ["testing", "what is a benchmark"],
    ["safety", "prompt injection"],
    ["images-sound", "can it see pictures"],
    ["speed-cost", "why does it cost money"],
  ]) {
    assert.ok(EVERYDAY[id], `missing EVERYDAY entry for ${id}`);
    assert.equal(searchLearn(q, []).concepts[0]?.item.id, id, `query "${q}" should rank ${id} first`);
  }
});

test("simulated and limited tools state their limits", () => {
  for (const id of ["moe", "encoder", "ssm", "vision", "parallel", "constrained", "backprop", "distillation"]) {
    const c = CONCEPTS.find((x) => x.id === id);
    assert.ok(c && c.limit?.trim().length > 0, `missing limit on ${id}`);
  }
});

test("Learn renders filter buttons with aria-pressed and a result count", () => {
  const html = renderToString(h(Learn));
  const filters = ["all", "operations", "glossary", "concepts", "lessons"];
  const btns = [...html.matchAll(/<button\b([^>]*)>([\s\S]*?)<\/button>/g)].filter((m) => attr(`<button${m[1]}>`, "data-testid")?.startsWith("learn-filter-"));
  assert.deepEqual(btns.map((m) => attr(`<button${m[1]}>`, "data-testid")), filters.map((f) => `learn-filter-${f}`));
  assert.deepEqual(btns.map((m) => attr(`<button${m[1]}>`, "aria-pressed")), ["true", "false", "false", "false", "false"]);
  const countHtml = html.match(/data-testid="learn-result-count"[^>]*>([\s\S]*?)<\/div>/)?.[1]?.replace(/<!-- -->/g, "") ?? "";
  const total = Object.keys(GLOSSARY).length + CONCEPTS.length + LESSONS.length;
  assert.match(countHtml, new RegExp(`<span>${total}\\s+matches</span>`));
});

// ---------------------------------------------------------------- the first view, and examples that open on demand
const plain = (html) => html.replace(/<!--.*?-->/g, "").replace(/<[^>]+>/g, " ").replace(/&[lr]dquo;/g, '"').replace(/\s+/g, " ").trim();
/** Zustand reads the initial state on the server, so the examples go there for one render. */
async function withLessons(data, fn) {
  const { useLessons } = await load("/src/lessons/store.ts");
  const first = useLessons.getInitialState(), kept = first.data;
  first.data = data;
  try { return fn(); } finally { first.data = kept; }
}
const example = (id, over = {}) => ({
  id, title: `Title of ${id}`, summary: `Summary of ${id}`, definition: "The definition", tab: "sampling", units: "some units", keywords: [],
  model_revision: 2, revision: 3, support: { supported: true }, shapes: [{ name: "logits", shape: "[V]" }],
  formula: { expression: "a + b", substituted: "1 + 2", result: "the result 3", steps: [{ label: "First step", expression: "a", substituted: "1" }] },
  assumptions: ["An assumption"], misconceptions: ["A mistake"], live_rows: [{ token: "row-token", p: 0.5 }],
  challenge: { id: `${id}_challenge`, title: `Task of ${id}`, prompt: "Do it" }, ...over,
});
const challengeFor = (id, status = "todo") => ({ id: `${id}_challenge`, title: `Task of ${id}`, prompt: "Do it", status, kind: "inputs", message: "Try it", model_revision: 2, inputs: [{ name: "n", label: "A number", type: "int", default: 4 }] });

test("Learn opens with four linked stages, a label on the made-up example, and one primary action", async () => {
  const { parseFlowHash, isPartId } = await load("/src/flow/glass/parts.ts");
  const html = renderToString(h(Learn)), figure = html.match(/<figure[\s\S]*?<\/figure>/)[0];
  const stages = [...figure.matchAll(/<a href="([^"]+)" data-testid="learn-stage-([a-z]+)">([\s\S]*?)<\/a>/g)];
  assert.deepEqual(stages.map((m) => m[2]), ["text", "tokens", "context", "prediction"]);
  assert.deepEqual(stages.map((m) => parseFlowHash(m[1])?.partId), ["text", "tokenizer", "attention", "probabilities"]);
  for (const m of stages) {
    assert.ok(isPartId(parseFlowHash(m[1]).partId), m[1]);
    // The drawing is hidden from screen readers, so the name has to stand without it.
    assert.match(m[3], /<span class="learn-mark" aria-hidden="true">/);
    assert.match(plain(m[3].replace(/<span class="learn-mark"[\s\S]*$/, "")), new RegExp(`^\\d ${m[2]} \\w+`, "i"));
  }
  const said = plain(figure);
  assert.match(said, /Made-up example: after “The cat sat on the”, “mat” is likely\. The walk uses your own text\./);
  assert.doesNotMatch(said, /%/);
  const primary = [...html.matchAll(/<(?:a|button)\b[^>]*class="btn[^"]*\bprimary\b[^>]*>/g)].map((m) => attr(m[0], "data-testid"));
  assert.deepEqual(primary, ["learn-walk"]);
  assert.ok(html.indexOf("<figure") < html.indexOf("learn-walk") && html.indexOf("learn-walk") < html.indexOf("learn-search-bar"));
});

test("worked examples start closed with their source, and keep everything behind questions", async () => {
  const ids = ["prompt_to_next_token", "build_tiny_model", "trace_weight_update", "unknown_to_the_list"];
  const operations = [...ids.map((id) => example(id)), example("change_head", { support: { supported: false, reason: "no heads" } })];
  const challenges = [challengeFor(ids[0], "passed"), ...[...ids.slice(1), "change_head"].map((id) => challengeFor(id))];
  const html = await withLessons({ model_revision: 2, operations, challenges }, () => renderToString(h(Learn)));
  const section = html.match(/<section id="learn-operations"[\s\S]*?(?=<section id="learn-lessons")/)[0];
  assert.doesNotMatch(section, /<details[^>]*\sopen/);
  const tops = [...section.matchAll(/<details id="op-([a-z_]+)"[^>]*><summary>([\s\S]*?)<\/summary>/g)].map((m) => [m[1], plain(m[2])]);
  const says = Object.fromEntries(tops);
  assert.equal(tops.length, 5);
  assert.match(says.prompt_to_next_token, /from the loaded model.*✓ exercise passed/);
  assert.match(says.build_tiny_model, /preview exercise/);
  assert.match(says.trace_weight_update, /fixed example exercise/);
  assert.match(says.unknown_to_the_list, /worked example exercise/);
  assert.match(says.change_head, /not for this model/);
  assert.doesNotMatch(says.change_head, /from the loaded model/);
  const one = section.slice(section.indexOf('id="op-prompt_to_next_token"'), section.indexOf('id="op-build_tiny_model"')), said = plain(one);
  assert.match(one, /class="op-expr mono">a \+ b</);
  for (const [question, inside] of [["How is it worked out, step by step", "First step"], ["Which units and shapes does it use", "some units"],
    ["What does it assume", "An assumption"], ["What do people often get wrong", "A mistake"], ["Which numbers are behind it", "row-token"], ["Exercise: Task of prompt_to_next_token", "A number"]]) {
    const at = said.indexOf(question);
    assert.ok(at >= 0 && said.indexOf(inside, at) > at, question);
  }
  assert.match(said, /These numbers come from the loaded model and your current text\..*the result 3/);
});

test("a lesson step still shows its example whole, without folds", async () => {
  const { OpMath } = await load("/src/lessons/LessonUi.tsx");
  const html = await withLessons({ model_revision: 2, operations: [example("change_head")], challenges: [] }, () => renderToString(h(OpMath, { opId: "change_head", compact: true })));
  assert.doesNotMatch(html, /<details/);
  assert.match(plain(html), /Title of change_head.*some units.*First step.*the result 3/);
});

test("command search names the exact item for Learn to open", () => {
  const seen = (id) => {
    useLab.setState({ setTab: () => {} });
    items.find((i) => i.id === id).run();
    return useUi.getState().learnFocus;
  };
  assert.deepEqual([seen("op:op_kl").kind, seen("op:op_kl").id], ["operation", "op-op_kl"]);
  const html = renderToString(h(Learn));
  for (const key of ["temperature", "top_p", "kv_cache"]) {
    const { kind, id, query } = seen(`gloss:${key}`);
    assert.deepEqual([kind, id], ["glossary", `gloss-${key}`]);
    assert.ok(html.includes(`<details id="${id}"`), id);
    // The page is filtered by the same words, so the item has to be among what they find.
    assert.ok(searchLearn(query, FAKE_OPS).glossary.some((x) => x.item[0] === key), key);
  }
});

test("reveal opens every closed section around an item and focuses its summary", async () => {
  const { reveal } = await load("/src/lib/reveal.ts");
  class Details { open = false; }
  const log = [], summary = { focus: () => log.push("summary") };
  const outer = Object.assign(new Details(), { parentElement: null });
  const inner = Object.assign(new Details(), { parentElement: { parentElement: outer }, querySelector: () => summary, scrollIntoView: () => log.push("scroll"), focus: () => log.push("details") });
  const text = { parentElement: outer, querySelector: () => null, scrollIntoView: () => log.push("scroll"), focus: () => log.push("text") };
  const saved = ["document", "HTMLDetailsElement"].map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]);
  const put = (k, value) => Object.defineProperty(globalThis, k, { value, configurable: true, writable: true });
  put("HTMLDetailsElement", Details);
  put("document", { getElementById: (id) => ({ inner, text })[id] ?? null });
  try {
    assert.equal(reveal("gone"), false);
    assert.equal(reveal("inner"), true);
    assert.deepEqual([inner.open, outer.open, log.splice(0)], [true, true, ["scroll", "summary"]]);
    outer.open = false;
    assert.equal(reveal("text"), true);
    assert.deepEqual([outer.open, log], [true, ["scroll", "text"]]);
  } finally { for (const [k, d] of saved) d ? Object.defineProperty(globalThis, k, d) : delete globalThis[k]; }
});
