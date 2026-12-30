/** One thing that can be found by Learn, command search or Flow's part search. All three rank with `scoreEntry`. */
export type SearchEntry = {
  /** What it is called. "Mixture of experts (MoE)" can be found in full, as "mixture of experts" and as "moe". */
  names: readonly string[];
  /** Other words and phrases people use for it. */
  aliases?: readonly string[];
  /** The text that explains it, formulas included. */
  body?: string;
};

const STOP_WORDS = new Set([
  "a", "an", "and", "are", "be", "by", "can", "do", "does", "for", "from", "how", "i",
  "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "what",
  "when", "where", "which", "who", "why", "with",
]);

/** Fold punctuation, smart quotes and hyphens into spaces so "feed-forward" matches "feed forward". */
export function normalizeText(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[’'`"“”?!.,:;()[\]/\\_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

/** Lightweight stem for everyday English plurals/verb endings ("stops" -> "stop", "facts" -> "fact"). */
function stem(word: string): string {
  if (word.length > 4 && word.endsWith("ies")) return `${word.slice(0, -3)}y`;
  if (word.length > 4 && word.endsWith("ing")) return word.slice(0, -3);
  if (word.length > 4 && word.endsWith("ed")) return word.slice(0, -2);
  if (word.length > 3 && word.endsWith("es") && !word.endsWith("ses")) return word.slice(0, -2);
  if (word.length > 3 && word.endsWith("s") && !word.endsWith("ss")) return word.slice(0, -1);
  return word;
}

const NONE = 0, PARTLY = 1, EXACT = 2;

/**
 * How a word of the query is found in a text. The start of a word is enough in a name, so results appear while typing.
 * In an explanation a word of up to three letters has to stand alone: "rag" is not in "average" or "fragment".
 */
function findWord(words: readonly string[], token: string, inName: boolean): number {
  const s = stem(token);
  let best = NONE;
  for (const w of words) {
    if (w === token || (s.length >= 3 && stem(w) === s)) return EXACT;
    if (w.startsWith(token) || (s.length >= 3 && w.startsWith(s))) {
      if (inName || token.length > 3) best = PARTLY;
    } else if (inName && token.length >= 5 && w.includes(token)) best = PARTLY;
  }
  return best;
}

const wordsOf = (text: string) => text.split(" ").filter(Boolean);

/** The words of a question that say what it is about. */
export const meaningful = (query: string) => wordsOf(normalizeText(query)).filter((w) => w.length > 2 && !STOP_WORDS.has(w));

const pairs = (w: string) => Array.from({ length: w.length - 1 }, (_, i) => w.slice(i, i + 2));
/** How much a word looks like one of the words in some names, from 0 to 1, for words that are spelled wrong. Under 0.6 counts as 0. */
export function alike(word: string, names: readonly string[]): number {
  if (word.length < 4) return 0;
  const mine = pairs(word);
  const best = Math.max(0, ...names.flatMap((n) => wordsOf(normalizeText(n))).filter((w) => w.length > 3).map((w) => {
    const other = pairs(w);
    return (2 * mine.filter((x) => other.includes(x)).length) / (mine.length + other.length);
  }));
  return best >= 0.6 ? best : 0;
}
const compact = (text: string) => text.toLowerCase().replace(/−/g, "-").replace(/\s+/g, "");
const isFormula = (raw: string) => /[^\p{L}\p{N}\s\-'’`"“”?!.,:;]|\s-\s/u.test(raw.trim());

/** A name, the name without its brackets, and what the brackets hold. */
function namesOf(raw: string): string[] {
  const m = raw.match(/^(.+?)\s*\(([^)]+)\)$/);
  return (m ? [raw, m[1], m[2]] : [raw]).map(normalizeText);
}

/** From this score on, the query is a name of the entry or another name for it. */
export const CALLED = 96;

/** How well an entry answers a query. 0 means that it does not match. */
export function scoreEntry(entry: SearchEntry, rawQuery: string): number {
  const q = normalizeText(rawQuery);
  if (!q) return 0;
  const names = entry.names.flatMap(namesOf);
  const aliases = (entry.aliases ?? []).map(normalizeText);
  const body = normalizeText(entry.body ?? "");
  const queryWords = wordsOf(q);
  const meaningful = queryWords.filter((w) => !STOP_WORDS.has(w));
  const terms = meaningful.length > 0 ? meaningful : queryWords;
  const same = (text: string) => text === q || text.replace(/ /g, "") === q.replace(/ /g, "");
  // Only whole words can start a match inside a longer phrase.
  const holds = (text: string, part: string) => ` ${text}`.includes(` ${part}`);

  let score = 0;
  for (const name of names) {
    if (same(name)) score = Math.max(score, 120);
    else if (name === terms.join(" ")) score = Math.max(score, 100);
    else if (name.startsWith(q)) score = Math.max(score, 78);
    else if (holds(name, q)) score = Math.max(score, 58);
  }
  for (const alias of aliases) {
    // A whole question says more than one word of it that is also a name, as in "how does it learn".
    if (same(alias)) score = Math.max(score, wordsOf(alias).length > 2 ? 112 : CALLED);
    else if (alias.startsWith(q)) score = Math.max(score, 62);
    else if (holds(alias, q)) score = Math.max(score, 48);
    else if (q.length >= 6 && alias.includes(" ") && holds(q, alias)) score = Math.max(score, 46);
  }
  if (` ${body} `.includes(` ${q} `) || (q.length > 3 && holds(body, q))) score = Math.max(score, 32);
  // A formula is looked up as it is written, with spaces left out.
  const literal = compact(rawQuery);
  if (literal.length >= 2 && isFormula(rawQuery) && compact([...entry.names, entry.body ?? ""].join("\n")).includes(literal)) score = Math.max(score, 30);

  // Word by word, leaving out filler words when there are others.
  const nameWords = names.flatMap(wordsOf), aliasWords = aliases.flatMap(wordsOf), bodyWords = wordsOf(body);
  let total = 0;
  for (const t of terms) {
    const inName = findWord(nameWords, t, true), inAlias = findWord(aliasWords, t, true);
    // One letter, such as the p of top-p, says nothing by itself in an explanation.
    const inBody = t.length > 1 ? findWord(bodyWords, t, false) : NONE;
    if (inName) total += inName === EXACT ? 24 : 18;
    else if (inAlias) total += inAlias === EXACT ? 18 : 13;
    else if (inBody) total += inBody === EXACT ? 10 : 7;
    else { total = 0; break; }
  }
  score = Math.max(score, total);
  return score > 0 && total > 0 ? score + Math.min(10, terms.length * 2) : score;
}

/** The matching items, best first. Equal scores keep the order of the list, and an empty query keeps all of it. */
export function rankBy<T>(list: readonly T[], entryOf: (item: T) => SearchEntry, query: string, extra: (item: T, score: number) => number = () => 0): { item: T; score: number }[] {
  if (!query.trim()) return list.map((item) => ({ item, score: 0 }));
  return list
    .map((item) => ({ item, score: scoreEntry(entryOf(item), query) }))
    .filter((x) => x.score > 0)
    .map((x) => ({ ...x, score: x.score + extra(x.item, x.score) }))
    .sort((a, b) => b.score - a.score);
}
