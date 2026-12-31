import React, { useLayoutEffect, useMemo, useRef, useState } from "react";
import { useJourney } from "../../journey/data";
import { visible } from "../../journey/parts";
import { piecesOf } from "../moments";
import { chipText, many } from "../wayShared";
import { repeats } from "../way";
import { partToHash, type PartId } from "../parts";
import { columnGroups, FIRST_ROWS } from "./tokens";

const placeList = (places: number[]) => {
  if (places.length <= 12) return places.join(", ");
  return `${places.slice(0, 12).join(", ")} and ${places.length - 12} more`;
};

export function Numbers({ onOpenPart }: { onOpenPart: (id: PartId) => void }) {
  const j = useJourney();
  const [all, setAll] = useState(false);
  const [allRepeats, setAllRepeats] = useState(false);
  const [columns, setColumns] = useState(1);
  const box = useRef<HTMLDivElement>(null);
  const tokens = j.flow.tokens;
  const tok = tokens[j.tokIdx];
  const reps = useMemo(() => repeats(tokens), [tokens]);
  const glass = useMemo(() => {
    const { pieces } = piecesOf(j.flow, j.turns, false, visible);
    return pieces.map((p) => tokens[p.i]).filter(Boolean);
  }, [j.flow, j.turns, tokens]);
  const shown = all ? tokens : glass;
  const columnsOfRows = useMemo(() => columnGroups(shown, columns), [shown, columns]);
  const repsShown = allRepeats ? reps : reps.slice(0, FIRST_ROWS);
  const max = Math.max(0, j.vocab - 1);
  const pct = max > 0 && tok ? Math.min(100, Math.max(0, (tok.id / max) * 100)) : 0;

  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const pick = () => {
      const w = el.clientWidth;
      setColumns(w >= 860 ? 3 : w >= 560 ? 2 : 1);
    };
    pick();
    const seen = new ResizeObserver(pick);
    seen.observe(el);
    return () => seen.disconnect();
  }, []);

  return (
    <div className="gd-content gd-numbers" ref={box}>
      {tok && (
        <div className="gd-vocab">
          <div className="gd-scale-labels" aria-hidden="true"><span>0</span><span>{max.toLocaleString()}</span></div>
          <div className="gd-scale" role="img" aria-label={`Token number ${tok.id.toLocaleString()} on a line from 0 to ${max.toLocaleString()}`}>
            <i className="gd-scale-mark" style={{ left: `${pct}%` }} />
          </div>
          <p>
            Token number {tok.id.toLocaleString()} sits on this line from 0 to {max.toLocaleString()}. A number’s position carries no meaning:
            numbers close together in the dictionary need not mean anything alike.
          </p>
        </div>
      )}

      <div
        className="gd-list-cols"
        role="group"
        aria-label="Tokens on the glass, with place, text and number"
        style={{ gridTemplateColumns: `repeat(${Math.max(1, columnsOfRows.length)}, minmax(0, 1fr))` }}
      >
        {columnsOfRows.map((rows, c) => (
          <div className="gd-list-col" key={c}>
            <div className="gd-list-head" aria-hidden="true"><span>Place</span><span>Token</span><span>Number</span></div>
            {rows.map((t) => {
              const i = t.i;
              return (
                <button
                  key={t.uid ?? t.i}
                  type="button"
                  className={`gd-row${i === j.tokIdx ? " gd-picked" : ""}${t.special ? " gd-mark" : ""}${t.hidden ? " gd-hidden" : ""}`}
                  aria-pressed={i === j.tokIdx}
                  aria-label={`Place ${i}: ${chipText(t.text)}, number ${t.id.toLocaleString()}${t.hidden ? ", hidden" : ""}`}
                  disabled={j.locked}
                  onClick={() => j.setTokIdx(i)}
                >
                  <span className="gd-place">{t.i}</span>
                  <span className="gd-tok">{chipText(t.text)}</span>
                  <span className="gd-num">{t.id.toLocaleString()}</span>
                </button>
              );
            })}
          </div>
        ))}
      </div>
      {tokens.length > glass.length && (
        <button type="button" className="gd-more" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? "Show fewer tokens" : `Show all ${many(tokens.length, "token")}`}
        </button>
      )}

      {reps.length > 0 && (
        <div className="gd-repeats">
          <p>
            The same token always has the same number. {reps.length === 1 ? "One token occurs" : `${reps.length.toLocaleString()} tokens occur`} more than once in the text:
          </p>
          <ul className="gd-repeat-list">
            {repsShown.map((r) => (
              <li key={r.id} className={r.id === tok?.id ? "gd-current" : undefined}>
                <span className={`gd-chip gd-repeat-chip${r.special ? " gd-mark" : ""}`}>{chipText(r.text)}</span>
                <span className="gd-repeat-id">number {r.id.toLocaleString()}</span>
                <span className="gd-repeat-places">places {placeList(r.places)}</span>
              </li>
            ))}
          </ul>
          {reps.length > FIRST_ROWS && (
            <button type="button" className="gd-more" aria-expanded={allRepeats} onClick={() => setAllRepeats(!allRepeats)}>
              {allRepeats ? "Show fewer repeated tokens" : `Show the remaining ${many(reps.length - FIRST_ROWS, "repeated token")}`}
            </button>
          )}
        </div>
      )}

      <p className="gd-link-row">
        <a
          href={partToHash("ids")}
          className="gd-link"
          onClick={(e) => { e.preventDefault(); onOpenPart("ids"); }}
        >
          Open Token IDs ›
        </a>
      </p>
    </div>
  );
}
