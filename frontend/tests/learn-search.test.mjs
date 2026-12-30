import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { createElement as h } from "react";
import { renderToString } from "react-dom/server";
import { close, load } from "./load.mjs";

let scoreEntry, rankBy, searchLearn, commandItems, searchItems, CONCEPTS, GLOSSARY, LESSONS, DESTINATIONS, SECTIONS, sectionById, Learn, useLab, useUi, initialLab, initialUi;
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
  ({ CONCEPTS } = await load("/src/concepts.ts"));
  ({ GLOSSARY } = await load("/src/glossary.ts"));
  ({ LESSONS } = await load("/src/tour/lessons.tsx"));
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
  const newGroups = new Set(["Finding your way", "Kinds of model", "Training, stage by stage", "Experiments and saved work"]);
  for (const c of CONCEPTS.filter((x) => newGroups.has(x.group))) {
    assert.ok(c.try?.trim().length > 0, `missing try on new topic ${c.id}`);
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
