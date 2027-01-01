import React, { useEffect, useMemo, useRef, useState } from "react";
import { api, staleDetail, currentWorkspaceToken } from "../../api";
import { useLab } from "../../store";
import { useJourney, type BpeData, type Journey, type MergeStep } from "../journey/data";
import { tokenCaption } from "../narratorScript";
import { useDetail } from "./attnShared";
import type { WordData } from "../journey/data";
import { PART, isPart } from "./moments";
import { cleanWord, quotedWord } from "./partShared";
import { visible } from "../journey/parts";
import { bytesOfPiece, joined, madeIn, originsOf, shorten, stretches, tally, wholeText, windowAround, wordsOf } from "./way";

/* Pieces shared by the pages from your text to the embedding. */

export type StationMap = Record<string, () => React.ReactNode>;

/** The text on screen, taken apart once: who wrote what, and how much of it there is. */
export function useText() {
  const j = useJourney();
  const arch = useLab((s) => s.info?.arch) as Record<string, any> | undefined;
  return useMemo(() => {
    const origins = originsOf(j.flow, j.turns);
    const user = j.turns ? [...j.turns].reverse().find((t) => t.role !== "system" && t.role !== "assistant") : null;
    // Your last message, or the whole text when there are no turns.
    const mine = origins.map((_, i) => i).filter((i) => (user ? origins[i] === "you" && i >= user.from && i <= user.to : origins[i] === "text"));
    const words = mine.length ? wordsOf(j.flow.tokens, mine[0], mine[mine.length - 1]) : [];
    return {
      j, arch, origins, count: tally(origins), mine, words, total: j.flow.tokens.length,
      wordCount: words.filter((w) => /[\p{L}\p{N}]/u.test(w.text)).length,
      system: origins.includes("system"),
    };
  }, [j, arch]);
}
export type TextInfo = ReturnType<typeof useText>;

export const many = (n: number, one: string, more = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : more}`;

/** A token as it is shown on a chip. The dot in front stands for its space. */
export const chipText = (text: string) => (isPart(text) ? PART : visible(text));

/** The same sign inside a sentence, where the bare character is too faint to see. */
export const Ring = () => <span className="fw-ring" role="img" aria-label="a dotted ring" />;

/** The word being followed, with the same buttons as the layer picker on the pages further in. */
export function WordBar() {
  const j = useJourney();
  const n = j.flow.tokens.length, t = j.flow.tokens[j.tokIdx];
  const why = j.locked ? "Rerun your change first, so these numbers match the rest of the page" : undefined;
  return (
    <div className="fi-layer-bar fa-bar" role="group" aria-label="Choose the piece of text to follow">
      <button type="button" className="fi-step-btn" disabled={j.locked || j.tokIdx <= 0} onClick={() => j.setTokIdx(j.tokIdx - 1)} aria-label="Previous token">‹</button>
      <div className={`fi-layer-picker-pill${j.locked ? " is-disabled" : ""}`}>
        <span className="fi-layer-picker-face" aria-hidden="true"><span className="fw-face">{quotedWord(t.text)}</span><span className="fi-caret">▾</span></span>
        <select className="fi-layer-select" aria-label="Token to follow" data-testid="way-token" value={j.tokIdx} disabled={j.locked} title={why} onChange={(e) => j.setTokIdx(Number(e.target.value))}>
          {j.flow.tokens.map((x, i) => <option key={i} value={i}>{isPart(x.text) ? "part of a character" : tokenCaption(x.text).replace(/^·(?=\S)/, "")} (place {i})</option>)}
        </select>
      </div>
      <button type="button" className="fi-step-btn" disabled={j.locked || j.tokIdx >= n - 1} onClick={() => j.setTokIdx(j.tokIdx + 1)} aria-label="Next token">›</button>
    </div>
  );
}

/** Row of the followed token, or null while it is on its way. */
export function useRow(j: Journey) {
  const t = j.token;
  return t && t.i === j.tokIdx && t.id === j.flow.tokens[j.tokIdx].id ? t : null;
}
/** How the followed token was cut from its word. */
export const useWord = (j: Journey) => useDetail<WordData>("/flow/word", { i: j.tokIdx });

const bpeCache = new Map<string, BpeData>();

/** Any text, cut by the loaded tokenizer. */
export function useBpe(text: string | null) {
  const { flow, locked } = useJourney();
  // Two models can share a name, so the revision and the workspace belong to the key too.
  const revision = useLab((s) => s.modelRevision);
  const modelKey = useLab((s) => s.info?.model?.model_id ?? s.info?.arch?.name ?? "");
  const cacheKey = text ? `${currentWorkspaceToken() ?? ""}:${revision}:${modelKey}\0${text}` : "";
  const cached = cacheKey ? bpeCache.get(cacheKey) : undefined;
  const [got, setGot] = useState<{ key: string; data: BpeData } | null>(() =>
    cached ? { key: cacheKey, data: cached } : null,
  );
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!text || locked) return;
    const hit = bpeCache.get(cacheKey);
    if (hit) {
      setGot({ key: cacheKey, data: hit });
      setError(null);
      return;
    }
    let live = true;
    const h = window.setTimeout(() => {
      api.post<BpeData>("/bpe", { text }, { version: flow.version })
        .then((data) => {
          if (useLab.getState().modelRevision !== revision) return; // cut by a model that is gone
          if (bpeCache.size >= 64) {
            const oldest = bpeCache.keys().next().value;
            if (oldest !== undefined) bpeCache.delete(oldest);
          }
          bpeCache.set(cacheKey, data);
          if (live) { setGot({ key: cacheKey, data }); setError(null); }
        })
        .catch((e) => live && !staleDetail(e) && setError(String(e.message || e)));
    }, 150);
    return () => { live = false; window.clearTimeout(h); };
  }, [text, cacheKey, locked, flow]);
  return { data: cached ?? (got && got.key === cacheKey ? got.data : null), error };
}
/** Several texts cut one by one: each on a line of its own, so none touches the next. */
export function useCuts(texts: string[]) {
  const { data } = useBpe(texts.length ? texts.join("\n") : null);
  if (!data) return null;
  const by = new Map<string, { parts: string[]; ids: number[] }>();
  for (const w of data.words) {
    const text = wholeText(bytesOfPiece(w.word) ?? []);
    if (text && w.ids.every((x) => x !== null)) by.set(text, { parts: w.steps[w.steps.length - 1].parts, ids: w.ids as number[] });
  }
  return by;
}

/** One piece while a word is being put together. Bytes that are not a whole character yet are shown as numbers. */
export function PartChip({ piece, on }: { piece: string; on?: boolean }) {
  const bytes = bytesOfPiece(piece) ?? [], text = wholeText(bytes);
  return <span className={`fw-chip small${text === null ? " raw" : ""}${on ? " on" : ""}`}>{text === null ? bytes.join(" ") : visible(text)}</span>;
}

/** Tokens in a row, each a button. Long texts show a stretch around the chosen one, with the rest one press away. */
export function Chips({ places, extra, all, ids, mates }: {
  /** The reader's own words, shown first. */
  places: number[];
  /** Said on the button that shows the whole text. */
  extra: string;
  all: boolean; ids?: boolean;
  /** Other pieces of the same word. */
  mates?: [number, number];
}) {
  const { flow, tokIdx, setTokIdx, locked } = useJourney();
  const [whole, setWhole] = useState(all);
  const [room, setRoom] = useState(1000);
  const start = useRef(0);
  const n = flow.tokens.length;
  // A piece from outside your own words can be followed as well; then its surroundings are shown.
  const base = whole || !places.length || !places.includes(tokIdx) ? null : places;
  const length = base ? base.length : n, at = base ? base.indexOf(tokIdx) : tokIdx;
  const [a, b] = windowAround(length, at, whole ? room : 48, start.current);
  start.current = a;
  const shown = Array.from({ length: b - a }, (_, k) => (base ? base[a + k] : a + k));
  return (
    <>
      <div className={`fw-chips${ids ? " ids" : ""}`} role="group" aria-label="The tokens of the text, in order. Press one to follow it.">
        {a > 0 && <span className="fw-gap">{many(a, "token")} before</span>}
        {shown.map((i) => {
          const t = flow.tokens[i], mate = mates && i >= mates[0] && i <= mates[1] && i !== tokIdx;
          return (
            <button key={i} type="button" disabled={locked} aria-pressed={i === tokIdx} title={`Place ${i}`} className={`fw-chip${t.special ? " mark" : ""}${i === tokIdx ? " on" : ""}${mate ? " mate" : ""}`} onClick={() => setTokIdx(i)}>
              {chipText(t.text)}{ids && <small>{t.id.toLocaleString()}</small>}
            </button>
          );
        })}
        {b < length && <span className="fw-gap">{many(length - b, "token")} after</span>}
      </div>
      {(shown.length < n || whole) && n > 1 && (
        <div className="fi-links">
          {(!whole || n > 48 || places.length < n) && (
            <button type="button" className="fi-pill-link" aria-expanded={whole} onClick={() => setWhole(!whole)}>
              {whole ? "Show less" : `Show all ${many(n, "token")}${extra}`}
            </button>
          )}
          {whole && b - a < n && <button type="button" className="fi-pill-link" onClick={() => setRoom(room + 1000)}>Show 1,000 more</button>}
        </div>
      )}
    </>
  );
}

/** Which odd signs are on the chips, so only those are explained. */
export function Signs({ texts, byteOnly = false }: { texts: string[]; byteOnly?: boolean }) {
  const dot = texts.some((t) => /^ /.test(t)), line = texts.some((t) => t.includes("\n")), part = texts.some(isPart);
  const list = [
    dot && (byteOnly ? "· is a space (its own token)" : "· is a space, and belongs to the token after it"),
    line && "↵ is a line break",
    part && <><Ring /> is only part of a character</>,
  ].filter(Boolean);
  return list.length ? <p className="fw-signs">{list.map((x, i) => <span key={i}>{x}</span>)}</p> : null;
}

const SHORT = 260;
export function Shortened({ text }: { text: string }) {
  const [head, tail] = shorten(text);
  return <>{head}<i> … </i>{tail}</>;
}
/** The one long text, coloured by who wrote each part. */
export function LongText({ t, whole, onWhole }: { t: TextInfo; whole: boolean; onWhole?: () => void }) {
  const parts = useMemo(() => stretches(t.j.flow, t.origins), [t]);
  const cut = !whole && parts.some((p) => p.text.length > SHORT);
  // A long chat has many turns; the first and the last ones show the pattern.
  const few = whole || parts.length <= 14 ? parts : [...parts.slice(0, 6), null, ...parts.slice(-7)];
  return (
    <>
      <p className="fw-long">
        {few.map((p, k) => {
          if (!p) return <span key={k} className="gap">{" … "}</span>;
          const text = p.origin === "frame" ? p.text.replace(/\n/g, "↵\n") : p.text;
          return (
            <span key={k} className={p.origin}>
              {whole || text.length <= SHORT ? text : <Shortened text={text} />}
            </span>
          );
        })}
      </p>
      {(cut || few !== parts) && onWhole && <button type="button" className="fi-pill-link fa-more" onClick={onWhole}>Show the whole text</button>}
    </>
  );
}
export function LongKey({ t }: { t: TextInfo }) {
  const c = t.count;
  return (
    <p className="fw-key">
      {c.you > 0 && <span className="you">your words</span>}
      {c.system > 0 && <span className="system">system message</span>}
      {c.model > 0 && <span className="model">written by the model</span>}
      {c.frame > 0 && <span className="frame">markers and names</span>}
      {t.j.flow.tokens.some((x) => x.text.includes("\n")) && <span className="plain">↵ is a line break</span>}
    </p>
  );
}

/** Each step of putting a word together, one row per merge. */
export function Replay({ steps }: { steps: MergeStep[] }) {
  const [all, setAll] = useState(false);
  const last = steps.length - 1;
  const rows = steps.map((s, i) => ({ s, i })).filter(({ i }) => all || steps.length <= 14 || i < 5 || i > last - 5);
  return (
    <>
      <div className="fw-replay" role="table" aria-label="The tokens after every step">
        <div role="row" className="head"><span role="columnheader">Tokens so far</span><span role="columnheader">Rule used</span></div>
        {rows.map(({ s, i }, k) => {
          const made = madeIn(s);
          return (
            <React.Fragment key={i}>
              {k > 0 && rows[k - 1].i !== i - 1 && (
                <button type="button" className="fi-pill-link fa-more" onClick={() => setAll(true)}>Show the {i - rows[k - 1].i - 1} steps between</button>
              )}
              <div role="row">
                <span role="cell">{s.parts.map((p, n) => <PartChip key={n} piece={p} on={p === made} />)}</span>
                <em role="cell">{s.rank === null ? "start" : s.rank.toLocaleString()}</em>
              </div>
            </React.Fragment>
          );
        })}
      </div>
      <PieceSentence parts={steps[last].parts} n={steps.length - 1} />
    </>
  );
}
const nameOf = (piece: string) => {
  const text = wholeText(bytesOfPiece(piece) ?? []);
  return text === null ? "part of a character" : quotedWord(text);
};
function PieceSentence({ parts, n }: { parts: string[]; n: number }) {
  if (parts.length === 1) return <p>{n === 0 ? "It is a single byte, so there was nothing to join." : `After ${many(n, "step")} everything is joined, so it is one token.`}</p>;
  if (parts.length === 2) return <p>No rule joins {nameOf(parts[0])} and {nameOf(parts[1])}, so it stops here with two tokens.</p>;
  return <p>No rule joins any of these neighbours, so it stops here with {parts.length} tokens.</p>;
}

/** Open one of the sections further down the page and go there. */
export function openSection(from: HTMLElement, title: string) {
  const d = [...(from.closest(".fi-sheet")?.querySelectorAll("details") ?? [])].find((x) => x.querySelector("summary")?.textContent === title);
  if (!d) return;
  d.open = true;
  d.querySelector("summary")?.focus({ preventScroll: true });
  d.scrollIntoView({ block: "start", behavior: "instant" as ScrollBehavior });
}
export const ChangeButton = ({ children }: { children: React.ReactNode }) => (
  <button type="button" className="fi-pill-link fa-more" onClick={(e) => openSection(e.currentTarget, "Change it")}>{children}</button>
);

export { cleanWord, joined };
