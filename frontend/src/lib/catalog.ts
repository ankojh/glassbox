import { CONCEPTS, type Concept } from "../concepts";
import { GLOSSARY, type GlossaryEntry } from "../glossary";
import type { LessonOperation } from "../lessons/api";
import { LESSONS, type Lesson } from "../tour/lessons";
import { EVERYDAY } from "./everyday";
import { CALLED, alike, meaningful, rankBy, scoreEntry, type SearchEntry } from "./search";

// What Learn and command search look at in each kind of item. Both use these, so both find the same things.

export const conceptEntry = (c: Concept): SearchEntry => ({
  names: [c.title], aliases: [...(c.aliases ?? []), ...(EVERYDAY[c.id] ?? [])], body: `${c.body} ${c.try ?? ""} ${c.limit ?? ""}`,
});

export const glossaryEntry = ([key, e]: [string, GlossaryEntry]): SearchEntry => ({
  names: [e.title, key], aliases: e.aliases, body: [e.what, e.up, e.down, e.why, e.example].filter(Boolean).join(" "),
});

export const lessonEntry = (l: Lesson): SearchEntry => ({
  names: [l.title, l.id], body: `${l.goal} ${l.takeaway} ${l.tab}`,
});

type OperationText = Pick<LessonOperation, "id" | "title"> & Partial<LessonOperation>;
export const operationEntry = (o: OperationText): SearchEntry => ({
  names: [o.title, o.id], aliases: o.keywords,
  body: [
    o.summary, o.definition, o.units,
    ...(o.shapes ?? []).map((s) => `${s.name} ${s.shape}`),
    o.formula?.expression, o.formula?.substituted, o.formula?.result,
    ...(o.formula?.steps ?? []).map((s) => `${s.label} ${s.expression} ${s.substituted}`),
    ...(o.assumptions ?? []), ...(o.misconceptions ?? []),
    o.challenge?.title, o.challenge?.prompt,
    JSON.stringify(o.live_rows ?? []),
  ].filter(Boolean).join(" "),
});

/** Where to look when nothing matches: topics that share a word with the question, or one spelled almost like it. */
export function closestTopics(query: string, most = 4): Concept[] {
  const words = meaningful(query);
  const near = CONCEPTS.map((c) => {
    const entry = conceptEntry(c);
    return { c, score: words.reduce((sum, w) => sum + (scoreEntry(entry, w) || 20 * alike(w, [...entry.names, ...(entry.aliases ?? [])])), 0) };
  }).filter((x) => x.score > 0).sort((a, b) => b.score - a.score).map((x) => x.c);
  const first = ["llm", "token", "attention", "topk"].map((id) => CONCEPTS.find((c) => c.id === id)!);
  return [...new Set([...near, ...first])].slice(0, most);
}

export type LearnKind = "operations" | "lessons" | "glossary" | "concepts";

/** What Learn shows for a query. Each kind is ranked, and `order` puts the kind with the best answer first. */
export function searchLearn(query: string, operations: readonly LessonOperation[]) {
  const found = {
    operations: rankBy(operations, operationEntry, query),
    lessons: rankBy(LESSONS.map((l, i) => ({ l, i })), (x) => lessonEntry(x.l), query),
    glossary: rankBy(Object.entries(GLOSSARY), glossaryEntry, query),
    concepts: rankBy(CONCEPTS, conceptEntry, query),
  };
  // A concept leads to the tool itself, so one that goes by this name comes before a definition of the word.
  const best = (k: LearnKind) => { const s = found[k][0]?.score ?? 0; return k === "concepts" && s >= CALLED ? s + 100 : s; };
  const order = (["operations", "lessons", "glossary", "concepts"] as LearnKind[]).sort((a, b) => best(b) - best(a));
  return { ...found, order };
}
