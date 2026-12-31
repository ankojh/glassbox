import React, { useLayoutEffect, useMemo, useRef, useState } from "react";
import { useJourney } from "../../journey/data";
import { chipText } from "../wayShared";
import { BidiStrip, namedWord } from "../partShared";
import { val } from "../pictures";
import { isPart } from "../moments";
import { partToHash, type PartId } from "../parts";
import { TokenChips } from "./TokenChips";

/** A neighbour's name that still reads when it is a marker, a space, a line break or part of a character. */
function neighbourName(text: string): string {
  if (isPart(text)) return "part of a character";
  if (/^ +$/.test(text)) return text.length === 1 ? "a space" : `${text.length} spaces`;
  if (/^[ \t]*[\r\n]+[ \t]*$/.test(text)) return "a line break";
  if (/^\s+$/.test(text)) return "whitespace";
  if (/^<\|.*\|>$/.test(text)) return `marker ${text}`;
  return `“${chipText(text)}”`;
}

const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

export function Meaning({ onOpenPart }: { onOpenPart: (id: PartId) => void }) {
  const j = useJourney();
  const row = j.token && j.token.i === j.tokIdx ? j.token : null;
  const body = useRef<HTMLDivElement>(null);
  const [kept, setKept] = useState<number | undefined>();

  useLayoutEffect(() => {
    if (row && body.current) {
      const h = Math.ceil(body.current.getBoundingClientRect().height);
      if (h > 0) setKept(h);
    }
  }, [row?.i, row?.id]);

  const strip = useMemo(() => (Array.isArray(row?.strip) ? row.strip.filter(finite) : []), [row]);
  const sample = useMemo(() => (Array.isArray(row?.sample) ? row.sample.filter(finite).slice(0, 8) : []), [row]);
  const neighbors = useMemo(() => (Array.isArray(row?.neighbors) ? row.neighbors.filter((n) => n && finite(n.sim)) : []), [row]);
  const dim = j.dim;
  const perBar = strip.length ? Math.max(1, Math.round(dim / strip.length)) : null;
  const waiting = j.detailError ? "This token’s numbers could not be loaded." : j.locked ? "Run your change again to see this token." : "Loading this token’s numbers…";

  return (
    <div className={`gd-content gd-meaning${row ? "" : " gd-loading"}`} aria-busy={row ? undefined : !j.locked && !j.detailError ? true : undefined}>
      {row ? (
        <div className="gd-meaning-body" ref={body}>
          <section className="gd-mean-area gd-mean-numbers">
            <h3>Its list of numbers</h3>
            <div className="gd-mean-main">
              <div className="gd-mean-strip">
                {strip.length > 0 ? (
                  <div className="gd-mean-bars">
                    <span className="gd-mean-zero" aria-hidden="true">0</span>
                    <BidiStrip
                      values={strip}
                      className="gd-mean-svg"
                      color="var(--g-blue)"
                      label={`${neighbourName(row.text)}: ${dim.toLocaleString()} numbers shown as ${strip.length} bars, zero in the middle, up positive and down negative`}
                    />
                  </div>
                ) : <p className="gd-note">No pattern is available for this token.</p>}
                <p className="gd-mean-caption">
                  {namedWord(row.text)} · {dim.toLocaleString()} numbers · {strip.length.toLocaleString()} bars{perBar !== null ? ` · about ${perBar.toLocaleString()} numbers each` : ""}
                </p>
                {strip.length > 0 && <p className="gd-note">Up is positive, down is negative.</p>}
              </div>
              {sample.length > 0 && (
                <div className="gd-mean-sample">
                  <h4>First numbers</h4>
                  <ul>{sample.map((v, i) => <li key={i}>{val(v)}</li>)}</ul>
                </div>
              )}
            </div>
          </section>

          <section className="gd-mean-area gd-mean-near">
            <h3>Closest in meaning</h3>
            {neighbors.length > 0 ? (
              <ul className="gd-near-list">
                {neighbors.map((n) => {
                  const name = neighbourName(n.text);
                  const sim = n.sim;
                  return (
                    <li key={n.id}>
                      <span className="gd-near-name">{name}</span>
                      <span className="gd-near-bar" role="img" aria-label={`${name}: similarity ${sim.toFixed(2)}`}>
                        <i style={{ width: `${Math.max(0, Math.min(1, sim)) * 100}%` }} />
                      </span>
                      <span className="gd-near-val">{sim.toFixed(2)}</span>
                    </li>
                  );
                })}
              </ul>
            ) : <p className="gd-note">No neighbours are available for this token.</p>}
            <p className="gd-note">1 means the two lists point the same way; 0 means unrelated. Closest in the whole dictionary, not only your text.</p>
          </section>

          <section className="gd-mean-area gd-mean-same">
            <h3>Same token, same list</h3>
            <p>The list comes from a table the model learned, so it is the same in every text. The layers change it from here on.</p>
            {j.model.learnedPlaces
              ? <p>This model adds a learned list for the place at the start.</p>
              : j.model.rope ? <p>Word order comes in later, inside attention.</p> : null}
          </section>
        </div>
      ) : (
        <div className="gd-meaning-wait" role="status" style={kept ? { minHeight: `${kept}px` } : undefined}>
          <p>{waiting}</p>
          <div className="gd-wait-bars" aria-hidden="true">{Array.from({ length: 12 }, (_, i) => <i key={i} />)}</div>
        </div>
      )}

      <TokenChips />
      <p className="gd-link-row">
        <a
          href={partToHash("embedding")}
          className="gd-link"
          onClick={(e) => { e.preventDefault(); onOpenPart("embedding"); }}
        >
          Open Embedding ›
        </a>
      </p>
    </div>
  );
}
