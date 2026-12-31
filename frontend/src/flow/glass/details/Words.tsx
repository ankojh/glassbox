import React, { useMemo, useState } from "react";
import { useJourney } from "../../journey/data";
import { visible } from "../../journey/parts";
import { isPart } from "../moments";
import { chipText, many } from "../wayShared";
import { windowAround, wordsOf } from "../way";
import { partToHash, type PartId } from "../parts";
import { FIRST_ROWS, TOKEN_KINDS, TOKEN_KIND_LABEL, splitCounts, tokenKinds } from "./tokens";

/** Whether a token is a whole word, part of one, or something else a token can hold. */
function tokenRole(tokens: { text: string; piece?: string; special: boolean }[], i: number): string {
  const t = tokens[i];
  if (!t) return "";
  if (t.special) return "a chat marker";
  if (isPart(t.text)) return "part of a character";
  if (/^[\s·]*$/.test(t.text)) return /[\r\n]/.test(t.text) ? "a line break" : t.text.length > 1 ? "spaces" : "a space";
  if (!/[\p{L}\p{N}]/u.test(t.text)) return "punctuation";
  const w = wordsOf(tokens, 0, tokens.length - 1).find((x) => i >= x.from && i <= x.to && /[\p{L}\p{N}]/u.test(x.text));
  if (!w) return "part of a word";
  if (w.from === w.to && w.from === i) return "a whole word";
  const text = visible(w.text.trim());
  return `part of the word “${text.length > 32 ? `${text.slice(0, 32)}…` : text}”`;
}

export function Words({ onOpenPart }: { onOpenPart: (id: PartId) => void }) {
  const j = useJourney();
  const [all, setAll] = useState(false);
  const tokens = j.flow.tokens;
  const kinds = useMemo(() => tokenKinds(j.flow, j.turns), [j.flow, j.turns]);
  const counts = useMemo(() => splitCounts(kinds), [kinds]);
  const tok = tokens[j.tokIdx];
  const role = useMemo(() => tokenRole(tokens, j.tokIdx), [tokens, j.tokIdx]);
  const row = j.token && tok && j.token.i === j.tokIdx && j.token.id === tok.id ? j.token : null;
  const [from, to] = all ? [0, tokens.length] : windowAround(tokens.length, j.tokIdx, FIRST_ROWS);
  const shown = tokens.slice(from, to);
  const hasSpace = tokens.some((t) => /[ \t]/.test(t.text));
  const hasLine = tokens.some((t) => /[\r\n]/.test(t.text));

  return (
    <div className="gd-content gd-words">
      <div className="gd-chips" role="group" aria-label="Every token the model receives, in order">
        {shown.map((t) => {
          const i = t.i, kind = kinds[i];
          const label = `${TOKEN_KIND_LABEL[kind]}, place ${i}: ${chipText(t.text)}`;
          return (
            <button
              key={t.uid ?? t.i}
              type="button"
              className={`gd-chip gd-kind-${kind}${i === j.tokIdx ? " gd-picked" : ""}${t.special ? " gd-mark" : ""}${t.hidden ? " gd-hidden" : ""}`}
              aria-pressed={i === j.tokIdx}
              aria-label={label}
              title={`${TOKEN_KIND_LABEL[kind]} · place ${i}`}
              disabled={j.locked}
              onClick={() => j.setTokIdx(i)}
            >
              {chipText(t.text)}
            </button>
          );
        })}
      </div>
      {tokens.length > FIRST_ROWS && (
        <button type="button" className="gd-more" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? "Show fewer tokens" : `Show all ${many(tokens.length, "token")}`}
        </button>
      )}
      {(hasSpace || hasLine) && (
        <p className="gd-hint">
          {[hasSpace && "· is a space", hasLine && "↵ is a line break"].filter(Boolean).join(", ")}.
        </p>
      )}
      {tok && (
        <p className="gd-picked-line" aria-live="polite">
          Place {tok.i}: “{chipText(tok.text)}” is {role}
          {row ? ` and takes ${many(row.bytes.length, "byte")}` : ""}.
        </p>
      )}
      <div className="gd-split" role="group" aria-label="How the token total splits">
        {TOKEN_KINDS.map((k) => (
          <span key={k} className={`gd-split-item gd-kind-${k}`}>
            <i className="gd-dot" aria-hidden="true" />
            <span>{TOKEN_KIND_LABEL[k]}</span>
            <b>{counts[k].toLocaleString()}</b>
          </span>
        ))}
        <span className="gd-split-total">= {many(tokens.length, "token")}</span>
      </div>
      <p className="gd-link-row">
        <a
          href={partToHash("tokenizer")}
          className="gd-link"
          onClick={(e) => { e.preventDefault(); onOpenPart("tokenizer"); }}
        >
          Open Tokenizer ›
        </a>
      </p>
    </div>
  );
}
