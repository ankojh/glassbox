import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { decode } from "../../../api";
import { fmt } from "../../../lib/color";
import { useJourney } from "../../journey/data";
import { visible } from "../../journey/parts";
import { hiddenAs, percent, piecesOf } from "../moments";
import { namedWord } from "../partShared";
import { val } from "../pictures";
import { partToHash, type PartId } from "../parts";
import { readableToken, tokenNames } from "./tokens";
import { GuessGrowth } from "./GuessGrowth";

const TOP_LOOKS = 6;
const TOP_KEYS = 6;
const SHOWN_ROWS = 3;
const clamp01 = (v: number) => Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0));
const widthPct = (share: number) => `${Math.round(clamp01(share) * 10000) / 100}%`;
const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const shareText = (share: number) => (share > 0 && share < 0.01 ? `${(share * 100).toFixed(1)}%` : percent(share));

export function Layer({ onOpenPart, onPickLayer }: { onOpenPart: (id: PartId) => void; onPickLayer?: (slot: number | null) => void }) {
  const j = useJourney();
  const inside = j.inside && j.inside.slot === j.slot ? j.inside : null;
  const looks = j.flow.looks;
  const looksData = useMemo(() => decode(looks?.w)?.data ?? null, [looks]);
  const noAttention = !looks || !looksData;
  const layerNum = j.flow.layers[j.slot + 1]?.layer ?? j.slot;
  const body = useRef<HTMLDivElement>(null);
  const [kept, setKept] = useState<number | undefined>();
  const [showLooks, setShowLooks] = useState(false);
  const [showHead, setShowHead] = useState(false);
  const [showNeurons, setShowNeurons] = useState(false);
  useEffect(() => { setShowLooks(false); setShowHead(false); setShowNeurons(false); }, [j.slot]);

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
  const headRows = [
    ...keys.slice(0, TOP_KEYS).map((k) => ({ kind: "key" as const, k })),
    ...(keys.length > TOP_KEYS ? [{ kind: "rest" as const, keys: keys.slice(TOP_KEYS), w: keys.slice(TOP_KEYS).reduce((s, k) => s + k.w, 0) }] : []),
  ];
  const firstLeads = keys[0]?.i === 0;

  const mlp = inside?.mlp;
  const mlpKind = mlp?.kind;
  const width = finite(mlp?.width) ? mlp.width : null;
  const busy = finite(mlp?.busy) ? mlp.busy : null;
  const busyShare = width && width > 0 && busy !== null ? clamp01(busy / width) : null;
  const neurons = useMemo(() => (Array.isArray(mlp?.neurons) ? mlp.neurons.filter((n) => n && finite(n.n)).slice(0, 5) : []), [mlp]);
  const shownNeurons = showNeurons ? neurons : neurons.slice(0, SHOWN_ROWS);

  const stream = inside?.stream;
  const moments = [
    { key: "pre", label: "Before the layer", top: stream?.pre?.top },
    { key: "mid", label: "After attention", top: stream?.mid?.top },
    { key: "post", label: "After the MLP", top: stream?.post?.top },
  ].map((m) => ({ ...m, top: Array.isArray(m.top) ? m.top.slice(0, 3) : [] }));
  const maxGuess = Math.max(1e-12, ...moments.flatMap((m) => m.top.map((g) => (finite(g?.p) ? Math.max(0, g.p) : 0))));
  const preTop = moments[0].top[0], midTop = moments[1].top[0], postTop = moments[2].top[0];
  const sameTop = Boolean(preTop && midTop && postTop && preTop.id === midTop.id && midTop.id === postTop.id);
  const glassGuess = j.flow.layers[j.slot + 1]?.guess;
  const glassDiffers = Boolean(glassGuess && postTop && glassGuess.id !== postTop.id);
  const norms = stream
    ? { pre: stream.pre?.norm, attn: stream.attn?.norm, mid: stream.mid?.norm, mlp: stream.mlp?.norm, post: stream.post?.norm }
    : null;
  const haveNorms = Boolean(norms && [norms.pre, norms.attn, norms.mid, norms.mlp, norms.post].every(finite));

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
      <p className="gd-layer-who">{who}</p>

      <div className="gd-layer-body">
        {!noAttention && !inside ? (
          <div className="gd-layer-wait" role="status" aria-busy={!j.locked && !j.detailError ? true : undefined} style={kept ? { minHeight: `${kept}px` } : undefined}>
            <p>{waitText}</p>
            <div className="gd-layer-skeleton" aria-hidden="true">
              {Array.from({ length: 6 }, (_, i) => <i key={i} />)}
            </div>
          </div>
        ) : (
          <div className="gd-layer-content" ref={body}>
            {noAttention ? <p className="gd-note">There is no attention data for this layer.</p> : inside && (
              <>
                <section className="gd-layer-section">
                  <h3>Where this layer looks</h3>
                  {topLooks.length > 0 ? (
                    <>
                      <ul className={`gd-share-list${showLooks ? " gd-open" : ""}`} aria-label="Where this layer looks">
                        {topLooks.map((x) => {
                          const label = labelOf(x.i, "");
                          const share = clamp01(x.w);
                          const shareShow = percent(x.w);
                          const headShow = x.head === null ? "no head" : `head ${x.head}`;
                          return (
                            <li key={x.i}>
                              <span className="gd-share-name">
                                <b>{label.name} · place {x.i}</b>
                                {label.hidden && <small>{label.hidden}</small>}
                              </span>
                              <span className="gd-share-bar" role="img" aria-label={`${label.name} at place ${x.i}: ${shareShow}, ${headShow}`}>
                                <i style={{ width: widthPct(share) }} />
                              </span>
                              <span className="gd-share-val">{shareShow}<small>{headShow}</small></span>
                            </li>
                          );
                        })}
                      </ul>
                      {topLooks.length > SHOWN_ROWS && (
                        <button type="button" className="gd-more gd-looks-more" aria-expanded={showLooks} onClick={() => setShowLooks(!showLooks)}>
                          {showLooks ? "Show less" : "Show more"}
                        </button>
                      )}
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
                        const showShare = top && finite(top.w) ? percent(top.w) : "–";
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
                            <span className="gd-head-val">{showShare}</span>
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
                        {(showHead ? headRows : headRows.slice(0, SHOWN_ROWS)).map((row) => {
                          if (row.kind === "rest") {
                            const n = row.keys.length;
                            return (
                              <li key="rest">
                                <span className="gd-share-name"><b>{n === 1 ? "1 other token" : `${n} other tokens`}</b></span>
                                <span className="gd-share-bar" role="img" aria-label={`${n} other tokens together: ${percent(row.w)}`}>
                                  <i style={{ width: widthPct(row.w) }} />
                                </span>
                                <span className="gd-share-val">{percent(row.w)}</span>
                              </li>
                            );
                          }
                          const k = row.k, label = labelOf(k.i, k.text), share = clamp01(k.w), showShare = percent(k.w);
                          return (
                            <li key={`${k.i}-${k.position}`}>
                              <span className="gd-share-name">
                                <b>{label.name} · place {k.i}</b>
                                {label.hidden && <small>{label.hidden}</small>}
                              </span>
                              <span className="gd-share-bar" role="img" aria-label={`${label.name} at place ${k.i}: ${showShare}`}>
                                <i style={{ width: widthPct(share) }} />
                              </span>
                              <span className="gd-share-val">{showShare}</span>
                            </li>
                          );
                        })}
                      </ul>
                      {headRows.length > SHOWN_ROWS && (
                        <button type="button" className="gd-more" aria-expanded={showHead} onClick={() => setShowHead(!showHead)}>
                          {showHead ? "Show less" : "Show more"}
                        </button>
                      )}
                      <p className="gd-note">All of its shares together add up to 100%.</p>
                      {firstLeads && <p className="gd-note">The first token leads here, though it often gets a large share while adding little.</p>}
                    </>
                  ) : <p className="gd-note">There is no attention data for this layer.</p>}
                </section>
              </>
            )}

            {inside && (
              <>
                <section className="gd-layer-section gd-layer-mlp">
                  <h3>Each token alone</h3>
                  <p className="gd-layer-sentence">After attention, each token is worked on alone.</p>
                  {mlpKind === "other" ? (
                    <p className="gd-note">
                      {finite(mlp?.experts) && finite(mlp?.top_k)
                        ? `A mixture of experts: ${mlp.top_k.toLocaleString()} of ${mlp.experts.toLocaleString()} experts are chosen for each token.`
                        : finite(mlp?.experts)
                          ? `A mixture of experts with ${mlp.experts.toLocaleString()} experts.`
                          : finite(mlp?.top_k)
                            ? `A mixture of experts: ${mlp.top_k.toLocaleString()} experts are chosen for each token.`
                            : "This layer does not open up into a single list of neurons."}
                    </p>
                  ) : (
                    <>
                      {width !== null && busy !== null && busyShare !== null ? (
                        <div className="gd-mlp-busy">
                          <div className="gd-busy-line">
                            <span><b>{busy.toLocaleString()}</b> of {width.toLocaleString()} neurons clearly respond</span>
                            <span className="gd-busy-pct">{shareText(busyShare)}</span>
                          </div>
                          <div className="gd-busy-bar" role="img" aria-label={`${busy} of ${width} neurons clearly respond`}>
                            <i style={{ width: widthPct(busyShare) }} />
                          </div>
                          <p className="gd-note">A neuron clearly responds when its result is at least 5% as strong as this layer’s strongest for this token.</p>
                        </div>
                      ) : <p className="gd-note">No neuron response count is available for this layer.</p>}
                      {neurons.length > 0 ? (
                        <>
                          <ul className="gd-neuron-list" aria-label="Strongest neurons">
                            {shownNeurons.map((nr) => {
                              const promotes = Array.isArray(nr.promotes) ? nr.promotes : [];
                              const promoteText = promotes.length ? promotes.map((w) => readableToken(w)).join(", ") : "no tokens listed";
                              return (
                                <li key={nr.n}>
                                  <span className="gd-neuron-head"><b>Neuron {nr.n}</b><span className="gd-neuron-act">{finite(nr.act) ? val(nr.act) : "–"}</span></span>
                                  <span className="gd-neuron-promotes">pushes for {promoteText}</span>
                                </li>
                              );
                            })}
                          </ul>
                          {neurons.length > SHOWN_ROWS && (
                            <button type="button" className="gd-more" aria-expanded={showNeurons} onClick={() => setShowNeurons(!showNeurons)}>
                              {showNeurons ? "Show less" : "Show more"}
                            </button>
                          )}
                          <p className="gd-note">These are tokens each neuron makes more likely, not what the neuron means.</p>
                        </>
                      ) : <p className="gd-note">No neuron list is available for this layer.</p>}
                    </>
                  )}
                </section>

                <section className="gd-layer-section gd-layer-notes">
                  <h3>What the layer changed</h3>
                  <p className="gd-note">These guesses read the notes early, as if this were the last layer.</p>
                  <div className="gd-guess-grid">
                    {moments.map((m) => {
                      const names = tokenNames(m.top.map((g) => ({ text: String(g?.text ?? ""), id: finite(g?.id) ? g.id : null })));
                      return (
                        <div key={m.key} className="gd-guess-col">
                          <h4>{m.label}</h4>
                          {m.top.length > 0 ? (
                            <ul className="gd-guess-list">
                              {m.top.map((g, n) => {
                                const name = names[n];
                                const p = finite(g?.p) ? Math.max(0, g.p) : 0;
                                const showP = finite(g?.p) ? percent(g.p) : "–";
                                return (
                                  <li key={`${g?.id ?? n}-${n}`} className="gd-guess">
                                    <span className="gd-guess-name">{name}</span>
                                    <span className="gd-guess-p">{showP}</span>
                                    <span className="gd-guess-bar" role="img" aria-label={`${name}: ${showP}`}>
                                      <i style={{ width: widthPct(p / maxGuess) }} />
                                    </span>
                                  </li>
                                );
                              })}
                            </ul>
                          ) : <p className="gd-note">No guess</p>}
                        </div>
                      );
                    })}
                  </div>
                  {sameTop && <p className="gd-note">The top guess did not change through this layer.</p>}
                  {glassDiffers && <p className="gd-note">The glass and this list are worked out separately, so when two tokens are nearly tied they can name different ones.</p>}
                  {haveNorms && norms && (
                    <ul className="gd-norm-list">
                      <li><b>Attention</b> adds {fmt(norms.attn as number, 1)} to notes of {fmt(norms.pre as number, 1)}, making {fmt(norms.mid as number, 1)}.</li>
                      <li><b>MLP</b> adds {fmt(norms.mlp as number, 1)} to notes of {fmt(norms.mid as number, 1)}, making {fmt(norms.post as number, 1)}.</li>
                    </ul>
                  )}
                </section>
              </>
            )}
          </div>
        )}
        <GuessGrowth currentSlot={j.slot} onPickLayer={onPickLayer} />
      </div>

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
        <a
          href={partToHash("mlp", layerNum)}
          className="gd-link"
          onClick={(e) => { e.preventDefault(); onOpenPart("mlp"); }}
        >
          Open MLP ›
        </a>
        <a
          href={partToHash("stream", layerNum)}
          className="gd-link"
          onClick={(e) => { e.preventDefault(); onOpenPart("stream"); }}
        >
          Open Residual stream ›
        </a>
      </p>
    </div>
  );
}
