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
import { normalizeText, scoreEntry, type SearchEntry } from "../../lib/search";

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

export const partEntry = (part: Part): SearchEntry => ({ names: [part.name, part.id], aliases: part.synonyms, body: part.line });
export const termEntry = (term: Term): SearchEntry => ({ names: [term.name, term.id.replace(/^term:/, "")], aliases: term.aliases, body: term.line });

/** Score a single part against a search query. Returns 0 when it does not match. */
export function scorePart(part: Part, rawQuery: string): number {
  return scoreEntry(partEntry(part), rawQuery);
}

/** Score a single glossary term against a search query. Returns 0 when it does not match. */
export function scoreTerm(term: Term, rawQuery: string): number {
  return scoreEntry(termEntry(term), rawQuery);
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
