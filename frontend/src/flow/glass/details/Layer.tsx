import React, { useLayoutEffect, useMemo, useRef, useState } from "react";
import { decode } from "../../../api";
import { useJourney } from "../../journey/data";
import { visible } from "../../journey/parts";
import { hiddenAs, percent, piecesOf } from "../moments";
import { namedWord } from "../partShared";
import { partToHash, type PartId } from "../parts";
import { readableToken } from "./tokens";

const TOP_LOOKS = 6;
const TOP_KEYS = 6;
const clamp01 = (v: number) => Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0));

export function Layer({ onOpenPart }: { onOpenPart: (id: PartId) => void }) {
  const j = useJourney();
  const inside = j.inside && j.inside.slot === j.slot ? j.inside : null;
  const looks = j.flow.looks;
  const looksData = useMemo(() => decode(looks?.w)?.data ?? null, [looks]);
  const noAttention = !looks || !looksData;
  const layerNum = j.flow.layers[j.slot + 1]?.layer ?? j.slot;
  const body = useRef<HTMLDivElement>(null);
  const [kept, setKept] = useState<number | undefined>();

  const pieces = useMemo(() => piecesOf(j.flow, j.turns, false, visible).pieces, [j.flow, j.turns]);
  const onGlass = useMemo(() => new Set(pieces.map((p) => p.i)), [pieces]);
  const labelOf = (i: number, fallback: string) => {
    const text = j.flow.tokens[i]?.text ?? fallback;
    return { name: readableToken(text), hidden: !onGlass.has(i) ? hiddenAs(j.flow, j.turns, i) : null };
  };

  const topLooks = useMemo(() => {
    if (!looks || !looksData) return [];
    const T = j.flow.tokens.length;
    return Array.from({ length: T }, (_, i) => ({
      i,
      w: looksData[j.slot * T + i] ?? 0,
      head: looks.head?.[j.slot]?.[i] ?? null,
    }))
      .filter((x) => Number.isFinite(x.w))
      .sort((a, b) => b.w - a.w)
      .slice(0, TOP_LOOKS);
  }, [looks, looksData, j.flow.tokens.length, j.slot]);

  const keys = useMemo(() => {
    const list = inside?.query?.keys;
    return Array.isArray(list) ? list.filter((k) => k && Number.isFinite(k.w)).slice().sort((a, b) => b.w - a.w) : [];
  }, [inside]);
  const topKeys = keys.slice(0, TOP_KEYS);
  const restKeys = keys.slice(TOP_KEYS);
  const restW = restKeys.reduce((s, k) => s + k.w, 0);
  const firstLeads = keys[0]?.i === 0;

  useLayoutEffect(() => {
    if (inside && body.current) {
      const h = Math.ceil(body.current.getBoundingClientRect().height);
      if (h > 0) setKept(h);
    }
  }, [inside]);

  const lastText = j.last?.text;
  const who = lastText !== undefined
    ? `This stop follows the last token, ${namedWord(lastText)}. It looks back at the text to work out what comes next.`
    : "This stop follows the last token. It looks back at the text to work out what comes next.";

  const waitText = j.locked
    ? "Run your change again to see this layer."
    : j.detailError
      ? `Could not load layer ${layerNum}.`
      : `Loading layer ${layerNum}…`;

  return (
    <div className="gd-content gd-layer">
      <section className="gd-layer-attention">
        <p className="gd-layer-who">{who}</p>

        {noAttention ? (
          <p className="gd-note">There is no attention data for this layer.</p>
        ) : !inside ? (
          <div className="gd-layer-wait" role="status" aria-busy={!j.locked && !j.detailError ? true : undefined} style={kept ? { minHeight: `${kept}px` } : undefined}>
            <p>{waitText}</p>
            <div className="gd-layer-skeleton" aria-hidden="true">
              {Array.from({ length: 6 }, (_, i) => <i key={i} />)}
            </div>
          </div>
        ) : (
          <div className="gd-layer-body" ref={body}>
            <section className="gd-layer-section">
              <h3>Where this layer looks</h3>
              {topLooks.length > 0 ? (
                <>
                  <ul className="gd-share-list" aria-label="Where this layer looks">
                    {topLooks.map((x) => {
                      const label = labelOf(x.i, "");
                      const share = clamp01(x.w);
                      const shareText = percent(x.w);
                      const headText = x.head === null ? "no head" : `head ${x.head}`;
                      return (
                        <li key={x.i}>
                          <span className="gd-share-name">
                            <b>{label.name} · place {x.i}</b>
                            {label.hidden && <small>{label.hidden}</small>}
                          </span>
                          <span className="gd-share-bar" role="img" aria-label={`${label.name} at place ${x.i}: ${shareText}, ${headText}`}>
                            <i style={{ width: `${share * 100}%` }} />
                          </span>
                          <span className="gd-share-val">{shareText}<small>{headText}</small></span>
                        </li>
                      );
                    })}
                  </ul>
                  <p className="gd-note">Each bar is the strongest single head for that token, so the bars do not add up to 100%.</p>
                </>
              ) : <p className="gd-note">There is no attention data for this layer.</p>}
            </section>

            <section className="gd-layer-section">
              <h3>Every head at a glance</h3>
              {inside.heads?.length ? (
                <div className="gd-heads" role="group" aria-label="Every head at a glance">
                  {inside.heads.map((h) => {
                    const top = h.top;
                    const name = top ? readableToken(j.flow.tokens[top.i]?.text ?? top.text) : "no token";
                    const share = top && Number.isFinite(top.w) ? percent(top.w) : "–";
                    return (
                      <button
                        key={h.head}
                        type="button"
                        className="gd-head"
                        aria-pressed={h.head === inside.head}
                        disabled={j.locked}
                        onClick={() => j.setHead(h.head)}
                      >
                        <b>Head {h.head}</b>
                        <span className="gd-head-tok" title={name}>{name}</span>
                        <span className="gd-head-val">{share}</span>
                      </button>
                    );
                  })}
                </div>
              ) : <p className="gd-note">There is no attention data for this layer.</p>}
            </section>

            <section className="gd-layer-section">
              <div className="gd-layer-heading">
                <h3>The followed head</h3>
                <span className="gd-pill">Head {inside.head}</span>
              </div>
              {keys.length > 0 ? (
                <>
                  <ul className="gd-share-list" aria-label={`Where head ${inside.head} looks for the last token`}>
                    {topKeys.map((k) => {
                      const label = labelOf(k.i, k.text);
                      const share = clamp01(k.w);
                      const shareText = percent(k.w);
                      return (
                        <li key={`${k.i}-${k.position}`}>
                          <span className="gd-share-name">
                            <b>{label.name} · place {k.i}</b>
                            {label.hidden && <small>{label.hidden}</small>}
                          </span>
                          <span className="gd-share-bar" role="img" aria-label={`${label.name} at place ${k.i}: ${shareText}`}>
                            <i style={{ width: `${share * 100}%` }} />
                          </span>
                          <span className="gd-share-val">{shareText}</span>
                        </li>
                      );
                    })}
                    {restKeys.length > 0 && (
                      <li>
                        <span className="gd-share-name"><b>{restKeys.length === 1 ? "1 other token" : `${restKeys.length} other tokens`}</b></span>
                        <span className="gd-share-bar" role="img" aria-label={`${restKeys.length} other tokens together: ${percent(restW)}`}>
                          <i style={{ width: `${clamp01(restW) * 100}%` }} />
                        </span>
                        <span className="gd-share-val">{percent(restW)}</span>
                      </li>
                    )}
                  </ul>
                  <p className="gd-note">All of its shares together add up to 100%.</p>
                  {firstLeads && <p className="gd-note">The first token leads here, though it often gets a large share while adding little.</p>}
                </>
              ) : <p className="gd-note">There is no attention data for this layer.</p>}
            </section>
          </div>
        )}
      </section>

      {/* Ticket 04 adds the MLP half and the notes below this attention half. */}

      <p className="gd-link-row gd-links">
        <a
          href={partToHash("attention", layerNum)}
          className="gd-link"
          onClick={(e) => { e.preventDefault(); onOpenPart("attention"); }}
        >
          Open Attention ›
        </a>
        <a
          href={partToHash("heads", layerNum)}
          className="gd-link"
          onClick={(e) => { e.preventDefault(); onOpenPart("heads"); }}
        >
          Open Heads ›
        </a>
      </p>
    </div>
  );
}
