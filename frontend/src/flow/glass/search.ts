import {
  PARTS_TREE,
  TERMS,
  isFeatureUsed,
  partById,
  trailOf,
  type ModelArchSnapshot,
  type Part,
  type PartId,
  type Term,
  type TermFeature,
} from "./parts";

const STOP_WORDS = new Set([
  "a", "an", "and", "are", "be", "by", "can", "do", "does", "for", "from", "how",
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

/** Readable place in the transformer for disambiguating duplicate names like Softmax and Add to the stream. */
export function whereLabel(id: PartId): string {
  if (id === "transformer") return "Whole map";
  if (id === "model") return "Model facts";
  if (id === "add1") return "Layer · after attention";
  if (id === "add2") return "Layer · after MLP";
  if (id === "softmax") return "Layer · Attention";
  if (id === "probabilities") return "Way out";
  const trail = trailOf(id).slice(1, -1); // between transformer and id
  if (trail.length > 0) return trail.map((t) => partById[t].name).join(" · ");
  const m = partById[id].moment;
  if (m === "words" || m === "numbers" || m === "meaning") return "Way in";
  if (m === "answer") return "Way out";
  return "Transformer";
}

function tokenMatches(hayWords: string[], hayText: string, token: string): { hit: boolean; exact: boolean } {
  const s = stem(token);
  for (const w of hayWords) {
    if (w === token || (s.length >= 3 && stem(w) === s)) return { hit: true, exact: true };
    if (w.startsWith(token) || (s.length >= 3 && w.startsWith(s))) return { hit: true, exact: false };
  }
  if (token.length >= 3 && (hayText.includes(token) || (s.length >= 3 && hayText.includes(s)))) {
    return { hit: true, exact: false };
  }
  return { hit: false, exact: false };
}

function scoreEntry(
  rawName: string,
  rawId: string,
  rawLine: string,
  rawAliases: readonly string[],
  rawQuery: string,
): number {
  const q = normalizeText(rawQuery);
  if (!q) return 0;

  const name = normalizeText(rawName);
  const id = normalizeText(rawId);
  const line = normalizeText(rawLine);
  const syns = rawAliases.map(normalizeText);
  const compactQ = q.replace(/\s+/g, "");
  const compactName = name.replace(/\s+/g, "");

  let score = 0;

  // Strong full-phrase matches first (exact name, exact synonym, or exact question).
  if (name === q || id === q || compactName === compactQ) score += 120;
  else if (name.startsWith(q)) score += 78;
  else if (name.includes(q)) score += 58;

  for (const syn of syns) {
    if (syn === q || syn.replace(/\s+/g, "") === compactQ) {
      score = Math.max(score, 96);
    } else if (syn.startsWith(q)) {
      score = Math.max(score, 62);
    } else if (syn.includes(q)) {
      score = Math.max(score, 48);
    } else if (q.length >= 6 && q.includes(syn) && syn.split(" ").length >= 2) {
      score = Math.max(score, 46);
    }
  }

  if (line.includes(q)) score = Math.max(score, 32);

  // Word-by-word matching (ignoring question filler words when content words exist).
  const rawWords = q.split(" ").filter(Boolean);
  const meaningful = rawWords.filter((w) => !STOP_WORDS.has(w));
  const terms = meaningful.length > 0 ? meaningful : rawWords;

  const nameWords = name.split(" ").filter(Boolean);
  const synWords = syns.flatMap((s) => s.split(" ").filter(Boolean));
  const synText = syns.join(" ");
  const lineWords = line.split(" ").filter(Boolean);

  let wordScore = 0;
  let allHit = true;
  for (const t of terms) {
    const inName = tokenMatches([...nameWords, id], `${name} ${id}`, t);
    const inSyn = tokenMatches(synWords, synText, t);
    const inLine = tokenMatches(lineWords, line, t);
    if (!inName.hit && !inSyn.hit && !inLine.hit) {
      allHit = false;
      break;
    }
    if (inName.hit) wordScore += inName.exact ? 24 : 18;
    else if (inSyn.hit) wordScore += inSyn.exact ? 18 : 13;
    else wordScore += inLine.exact ? 10 : 7;
  }

  if (allHit) {
    score = Math.max(score, wordScore);
    if (score > 0) score += Math.min(10, terms.length * 2);
  }

  return score;
}

/** Score a single part against a search query. Returns 0 when it does not match. */
export function scorePart(part: Part, rawQuery: string): number {
  return scoreEntry(part.name, part.id, part.line, part.synonyms ?? [], rawQuery);
}

/** Score a single glossary term against a search query. Returns 0 when it does not match. */
export function scoreTerm(term: Term, rawQuery: string): number {
  return scoreEntry(term.name, term.id.replace(/^term:/, ""), term.line, term.aliases ?? [], rawQuery);
}

const PART_FEATURE: Partial<Record<PartId, TermFeature>> = {
  gate: "gated_mlp",
};

export type PartMatch = {
  /** Unique key for list rendering (part id or `term:...`). */
  id: string;
  /** Matched name (either the part's name or the matched term's name). */
  title: string;
  /** One plain line describing the matched part or term. */
  line: string;
  /** Target part in PARTS_TREE. */
  part: Part;
  /** Optional section heading to open and scroll to on the target part page. */
  section?: string;
  /** Readable location label ("Layer · Attention", "Unembedding", etc.). */
  where: string;
  /** True when this match is a term not used by the currently loaded model. */
  notUsed: boolean;
  score: number;
};

/** Return the best matching parts and terms from PARTS_TREE + TERMS for a query. */
export function searchParts(rawQuery: string, limit = 8, arch?: ModelArchSnapshot | null): PartMatch[] {
  const q = normalizeText(rawQuery);
  if (!q) return [];

  type Candidate = PartMatch & { idx: number; isTerm: boolean };
  const scored: Candidate[] = [];

  PARTS_TREE.forEach((part, idx) => {
    const score = scorePart(part, q);
    if (score > 0) {
      const feature = PART_FEATURE[part.id];
      scored.push({
        id: part.id,
        title: part.name,
        line: part.line,
        part,
        where: whereLabel(part.id),
        notUsed: feature ? !isFeatureUsed(feature, arch) : false,
        score,
        idx,
        isTerm: false,
      });
    }
  });

  TERMS.forEach((term, idx) => {
    const score = scoreTerm(term, q);
    if (score > 0) {
      const part = partById[term.partId];
      // Slight tie-break boost when a reader types a specific term name (e.g. "logits", "temperature", "RoPE")
      const boosted = score >= 78 ? score + 2 : score;
      scored.push({
        id: term.id,
        title: term.name,
        line: term.line,
        part,
        section: "section" in term ? term.section : undefined,
        where: part.name,
        notUsed: !isFeatureUsed("feature" in term ? term.feature : undefined, arch),
        score: boosted,
        idx: PARTS_TREE.length + idx,
        isTerm: true,
      });
    }
  });

  scored.sort((a, b) => b.score - a.score || a.idx - b.idx);

  // Deduplicate when a term and its owning part both match at the same target without adding distinct info,
  // while keeping distinct terms that point to different aspects of one part (e.g. top-k & top-p in Sampling).
  const out: PartMatch[] = [];
  const seenKeys = new Set<string>();
  for (const item of scored) {
    const key = item.isTerm ? `${item.part.id}::${normalizeText(item.title)}` : `${item.part.id}::part`;
    // If a specific term already won for this exact part with a strong exact/prefix hit, skip the generic part duplicate
    // unless the part itself was an exact match.
    const dupPart = !item.isTerm && item.score < 110 && out.some((prev) => prev.part.id === item.part.id);
    if (seenKeys.has(key) || dupPart) continue;
    seenKeys.add(key);
    out.push({
      id: item.id,
      title: item.title,
      line: item.line,
      part: item.part,
      section: item.section,
      where: item.where,
      notUsed: item.notUsed,
      score: item.score,
    });
    if (out.length >= limit) break;
  }

  return out;
}

export type GlossaryEntry = {
  id: string;
  name: string;
  line: string;
  part: Part;
  partId: PartId;
  section?: string;
  letter: string;
  where: string;
  feature?: TermFeature;
  isTerm: boolean;
  /** True when two entries share the exact same name and need `where` to tell them apart. */
  sharedName: boolean;
};

export type GlossaryGroup = {
  letter: string;
  entries: GlossaryEntry[];
};

/** Every part from PARTS_TREE and every term from TERMS, sorted A to Z and grouped by starting letter. */
export const GLOSSARY_GROUPS: readonly GlossaryGroup[] = (() => {
  type RawEntry = Omit<GlossaryEntry, "letter" | "sharedName">;
  const raw: RawEntry[] = [
    ...PARTS_TREE.map((part) => ({
      id: part.id,
      name: part.name,
      line: part.line,
      part,
      partId: part.id,
      where: whereLabel(part.id),
      feature: PART_FEATURE[part.id],
      isTerm: false,
    })),
    ...TERMS.map((term) => {
      const part = partById[term.partId];
      return {
        id: term.id,
        name: term.name,
        line: term.line,
        part,
        partId: term.partId,
        section: "section" in term ? term.section : undefined,
        where: `In ${part.name}`,
        feature: "feature" in term ? term.feature : undefined,
        isTerm: true,
      };
    }),
  ];

  const nameCounts: Record<string, number> = {};
  for (const e of raw) nameCounts[e.name] = (nameCounts[e.name] ?? 0) + 1;

  raw.sort((a, b) => {
    const cmp = a.name.localeCompare(b.name, "en", { sensitivity: "base" });
    if (cmp !== 0) return cmp;
    return a.where.localeCompare(b.where, "en", { sensitivity: "base" });
  });

  const map = new Map<string, GlossaryEntry[]>();
  for (const e of raw) {
    const letter = e.name.charAt(0).toUpperCase();
    const list = map.get(letter) ?? [];
    list.push({
      ...e,
      letter,
      sharedName: (nameCounts[e.name] ?? 0) > 1,
    });
    map.set(letter, list);
  }
  return Array.from(map.entries()).map(([letter, entries]) => ({ letter, entries }));
})();

export const GLOSSARY_ENTRIES: readonly GlossaryEntry[] = GLOSSARY_GROUPS.flatMap((g) => g.entries);
