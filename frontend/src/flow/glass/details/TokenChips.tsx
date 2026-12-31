import React, { useMemo, useState } from "react";
import { useJourney } from "../../journey/data";
import { isPart } from "../moments";
import { chipText, many } from "../wayShared";
import { windowAround } from "../way";
import { FIRST_ROWS, TOKEN_KIND_LABEL, tokenKinds } from "./tokens";

/** Every token as a chip, with the picked one marked; a long text keeps a window around it at first. */
export function TokenChips() {
  const j = useJourney();
  const [all, setAll] = useState(false);
  const tokens = j.flow.tokens;
  const kinds = useMemo(() => tokenKinds(j.flow, j.turns), [j.flow, j.turns]);
  const [from, to] = all ? [0, tokens.length] : windowAround(tokens.length, j.tokIdx, FIRST_ROWS);
  const shown = tokens.slice(from, to);
  const hasSpace = tokens.some((t) => /[ \t]/.test(t.text));
  const hasLine = tokens.some((t) => /[\r\n]/.test(t.text));
  const hasPart = tokens.some((t) => isPart(t.text));
  const signs = [hasSpace && "· is a space", hasLine && "↵ is a line break", hasPart && "◌ is part of a character"].filter(Boolean);

  return (
    <>
      <div className="gd-chips" role="group" aria-label="Every token the model receives, in order">
        {shown.map((t) => {
          const i = t.i, kind = kinds[i];
          return (
            <button
              key={t.uid ?? t.i}
              type="button"
              className={`gd-chip gd-kind-${kind}${i === j.tokIdx ? " gd-picked" : ""}${t.special ? " gd-mark" : ""}${t.hidden ? " gd-hidden" : ""}`}
              aria-pressed={i === j.tokIdx}
              aria-label={`${TOKEN_KIND_LABEL[kind]}, place ${i}: ${chipText(t.text)}`}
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
      {signs.length > 0 && <p className="gd-hint">{signs.join(", ")}.</p>}
    </>
  );
}
