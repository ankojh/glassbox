import React, { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { api, staleDetail } from "../../api";
import { visible } from "../journey/parts";
import { isPart } from "../glass/moments";
import { isBreak } from "../glass/partShared";
import { chipText } from "../glass/wayShared";
import type { Guess, InsideData } from "../journey/data";
import { layerName } from "../layerOrder";
import type { Walk, Views } from "./data";
import { Extra, Line } from "./StepFrame";
import { found, walkHash } from "./plan";
import { stopLabel } from "./residual3d";
import { World } from "./world/World";
import { buildWorldData, createWorldCache } from "./world/worldData";
import "./every.css";

type Props = { W: Walk };
const count = (n: number) => n.toLocaleString();
const num = (n: number, digits = 5) => (Number.isFinite(n) ? String(+n.toPrecision(digits)).replace(/^-/, "−") : "–");
const clamp01 = (v: number) => Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0));
export const share = (p: unknown) => {
  if (typeof p !== "number" || !Number.isFinite(p)) return "–";
  if (p >= 0.995) return "99%+";
  if (p > 0 && p < 0.01) return "under 1%";
  return `${Math.round(Math.max(0, p) * 100)}%`;
};
/** Token names keep a leading space as ·, so "The" and "·The" stay different. */
export const wordName = (text: string) => {
  if (isPart(text)) return "part of a character";
  if (/^ +$/.test(text)) return text.length === 1 ? "a space" : `${text.length} spaces`;
  if (isBreak(text)) return "a line break";
  return `“${visible(text)}”`;
};

const insideCache = new WeakMap<object, Map<number, InsideData>>();
const cachedInside = (flow: object, slot: number) => insideCache.get(flow)?.get(slot) ?? null;
const keepInside = (flow: object, slot: number, data: InsideData) => {
  let map = insideCache.get(flow);
  if (!map) {
    map = new Map();
    insideCache.set(flow, map);
  }
  map.set(slot, data);
};

/** The opened layer comes with the walk; another layer is asked for once the reader has stopped moving. */
function useLayerInside(W: Walk, at: number, paused: boolean) {
  const { j } = W;
  const flow = j.flow;
  const seed = W.ins && W.ins.slot === at ? W.ins : null;
  const [got, setGot] = useState<{ flow: object; slot: number; data: InsideData } | null>(() => {
    const hit = seed ?? cachedInside(flow, at);
    if (hit) keepInside(flow, at, hit);
    return hit ? { flow, slot: at, data: hit } : null;
  });
  const [failed, setFailed] = useState<{ flow: object; slot: number } | null>(null);
  const [target, setTarget] = useState<{ flow: object; slot: number } | null>(() => (seed ? { flow, slot: at } : null));

  // Keep the inside payload already loaded for the opened layer.
  useEffect(() => {
    const loaded = W.ins;
    if (!loaded) return;
    keepInside(flow, loaded.slot, loaded);
    if (loaded.slot === at) {
      setGot((prev) => (prev && prev.flow === flow && prev.slot === at && prev.data === loaded ? prev : { flow, slot: at, data: loaded }));
      setFailed(null);
      setTarget({ flow, slot: at });
    }
  }, [W.ins, flow, at]);

  // Wait for the reader to settle on a layer, so dragging does not ask for every layer it passes.
  useEffect(() => {
    const hit = cachedInside(flow, at);
    if (hit) {
      setGot({ flow, slot: at, data: hit });
      setFailed(null);
      setTarget({ flow, slot: at });
      return;
    }
    if (at === W.opened.slot) {
      // The walk already loads the opened layer. Wait for it (or its error) instead of asking twice.
      setTarget(null);
      return;
    }
    if (paused || j.locked) return;
    const timer = window.setTimeout(() => {
      setTarget({ flow, slot: at });
      setFailed(null);
    }, 120);
    return () => window.clearTimeout(timer);
  }, [flow, at, paused, j.locked, W.opened.slot]);

  useEffect(() => {
    if (!target || target.flow !== flow) return;
    const slot = target.slot;
    const hit = cachedInside(flow, slot);
    if (hit) {
      setGot({ flow, slot, data: hit });
      setFailed(null);
      return;
    }
    if (j.locked) return;
    let live = true;
    api.get<InsideData>("/flow/inside", { slot }, { version: flow.version })
      .then((d) => {
        if (!live) return;
        if (!d || (d as { empty?: boolean }).empty || (d.slot !== undefined && d.slot !== slot)) {
          setFailed({ flow, slot });
          return;
        }
        keepInside(flow, slot, d);
        setGot({ flow, slot, data: d });
        setFailed(null);
      })
      .catch((e) => {
        if (!live || staleDetail(e)) return;
        setFailed({ flow, slot });
      });
    return () => { live = false; };
  }, [flow, target, j.locked]);

  const data = got && got.flow === flow && got.slot === at ? got.data : null;
  const error = Boolean(
    (failed && failed.flow === flow && failed.slot === at) ||
    (at === W.opened.slot && j.detailError),
  );
  return { data, error };
}

function GuessMove({ a, b, missingA = false, missingB = false }: { a: Guess | null | undefined; b: Guess | null | undefined; missingA?: boolean; missingB?: boolean }) {
  const left = a ? <>{wordName(a.text)} {share(a.p)}</> : <span className="we-pending" aria-label={missingA ? "Not available" : "Loading"}>{missingA ? "–" : "…"}</span>;
  if (!b) {
    return <>{left} <span aria-hidden="true">→</span> <b className="we-pending" aria-label={missingB ? "Not available" : "Loading"}>{missingB ? "–" : "…"}</b></>;
  }
  const same = Boolean(a && a.id === b.id);
  return <>{left} <span aria-hidden="true">→</span> <b>{same ? "" : `${wordName(b.text)} `}{share(b.p)}</b></>;
}

export function EveryLayer({ W }: Props) {
  const flow = W.j.flow;
  const layers = Math.max(0, W.layers);
  const maxSlot = Math.max(0, layers - 1);
  const [raw, setCur] = useState(() => Math.max(0, Math.min(maxSlot, W.opened.slot)));
  const at = Math.max(0, Math.min(maxSlot, raw));
  const [playing, setPlaying] = useState(false);
  const [dragging, setDragging] = useState(false);
  const drag = useRef(false);
  const [showAll, setShowAll] = useState(false);
  useEffect(() => { setShowAll(false); }, [flow]);
  useEffect(() => { if (raw > maxSlot) setCur(maxSlot); }, [raw, maxSlot]);

  const stop = useCallback(() => setPlaying(false), []);
  const worldCacheRef = useRef(createWorldCache());
  const worldData = useMemo(() => buildWorldData(W, worldCacheRef.current), [W]);
  const stepMs = Math.max(220, Math.round(10000 / Math.max(1, layers)));
  useEffect(() => {
    if (!playing) return;
    if (typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setCur(maxSlot);
      setPlaying(false);
      return;
    }
    const id = window.setInterval(() => setCur((c) => Math.min(maxSlot, c + 1)), stepMs);
    return () => window.clearInterval(id);
  }, [playing, maxSlot, stepMs]);
  useEffect(() => {
    if (playing && (maxSlot <= 0 || at >= maxSlot)) setPlaying(false);
  }, [playing, at, maxSlot]);
  // Any action by the reader stops the run; the play button's own press toggles it instead.
  useEffect(() => {
    if (!playing) return;
    const onPlay = (e: Event) => Boolean((e.target as HTMLElement | null)?.closest?.("[data-el-play]"));
    const pointer = (e: Event) => { if (!onPlay(e)) setPlaying(false); };
    const key = (e: Event) => {
      const k = (e as KeyboardEvent).key;
      if (onPlay(e) && (k === " " || k === "Enter")) return;
      setPlaying(false);
    };
    const wheel = () => setPlaying(false);
    window.addEventListener("pointerdown", pointer, true);
    window.addEventListener("keydown", key, true);
    window.addEventListener("wheel", wheel, true);
    return () => {
      window.removeEventListener("pointerdown", pointer, true);
      window.removeEventListener("keydown", key, true);
      window.removeEventListener("wheel", wheel, true);
    };
  }, [playing]);

  const inside = useLayerInside(W, at, dragging);
  const pre = flow.layers[at]?.guess ?? null;
  const post = flow.layers[at + 1]?.guess ?? null;
  const mid = inside.data?.stream?.mid?.top?.[0] ?? null;
  const layerToken = layerName(flow.layers, at);
  const layerText = `Layer ${layerToken}`;
  const fav = flow.final?.winner ?? flow.top?.[0] ?? null;
  const favId = fav?.id;
  const go = (n: number) => {
    setPlaying(false);
    setCur(Math.max(0, Math.min(maxSlot, n)));
  };
  const togglePlay = () => {
    if (playing) { setPlaying(false); return; }
    if (layers <= 1) return;
    if (at >= maxSlot) setCur(0);
    setPlaying(true);
  };
  const pick = (clientX: number, el: HTMLElement) => {
    const r = el.getBoundingClientRect();
    if (r.width <= 0) return;
    const n = Math.floor(clamp01((clientX - r.left) / r.width) * layers);
    setCur(Math.max(0, Math.min(maxSlot, n)));
  };
  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    stop();
    e.currentTarget.focus();
    if (layers <= 1) return;
    drag.current = true;
    setDragging(true);
    try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* Older browsers still tap. */ }
    pick(e.clientX, e.currentTarget);
  };
  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (drag.current) pick(e.clientX, e.currentTarget);
  };
  const endDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!drag.current) return;
    drag.current = false;
    setDragging(false);
    try { e.currentTarget.releasePointerCapture(e.pointerId); } catch { /* Already released. */ }
  };
  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const move = (step: number) => setCur((c) => Math.max(0, Math.min(maxSlot, c + step)));
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") move(-1);
    else if (e.key === "ArrowRight" || e.key === "ArrowUp") move(1);
    else if (e.key === "Home") setCur(0);
    else if (e.key === "End") setCur(maxSlot);
    else return;
    e.preventDefault();
    e.stopPropagation();
    setPlaying(false);
  };

  const T = flow.tokens.length;
  let topI = 0, topW = -1;
  for (let i = 0; i < T; i++) {
    const w = W.looks.at(at, i);
    if (Number.isFinite(w) && w > topW) { topW = w; topI = i; }
  }
  if (topW < 0) topW = 0;
  const topToken = flow.tokens[topI] ?? null;
  const topHead = topToken ? W.looks.head(at, topI) : null;
  const topName = topToken ? wordName(topToken.text) : "";
  const tokenList = useMemo(() => {
    if (T <= 120 || showAll) return flow.tokens.map((_, i) => i);
    const ranked = Array.from({ length: T }, (_, i) => ({
      i,
      w: Number.isFinite(W.looks.at(at, i)) ? W.looks.at(at, i) : 0,
    })).sort((a, b) => b.w - a.w || a.i - b.i);
    const keep = new Set(ranked.slice(0, 40).map((x) => x.i));
    if (T > 0) keep.add(topI);
    return [...keep].sort((a, b) => a - b);
  }, [flow.tokens, T, showAll, W.looks, at, topI]);
  const folded = T > 120 && !showAll;
  const canFold = T > 120;
  const anyPart = tokenList.some((i) => isPart(flow.tokens[i]?.text ?? ""));
  const busy = flow.looks?.busy?.[at];
  const width = flow.looks?.width;
  const isMoe = inside.data?.mlp?.kind === "other";
  const hasCount = !isMoe && typeof busy === "number" && Number.isFinite(busy) && typeof width === "number" && Number.isFinite(width) && width > 0;
  const headCount = flow.looks?.heads ?? W.j.model.heads;
  const headsTitle = headCount === 1 ? "What the head looked at" : `What each of the ${count(headCount)} heads looked at`;
  const lookSteps = W.steps.filter((s) => s.ch === "look");
  const targetStep = W.steps.some((s) => s.id === "level") ? "level" : lookSteps[0]?.id;
  const openLayerStep = () => {
    setPlaying(false);
    W.openLayer(at, topHead ?? 0);
    if (targetStep) location.hash = walkHash(targetStep);
  };
  const summary: ReactNode = !pre || !post
    ? "No guess is available for this layer."
    : pre.id === post.id
      ? <>Its best guess stays <b>{wordName(post.text)}</b>, now {share(post.p)} sure.</>
      : <>Its best guess changes from <b>{wordName(pre.text)}</b> to <b>{wordName(post.text)}</b>, {share(post.p)} sure.</>;

  if (layers < 1) return <p className="w-note">This run has no layers to show.</p>;

  return (
    <div className="we-screen">
      <section className="we-top">
        <div>
          <p className="we-cap">You are at</p>
          <h2 className="we-name">{layerText}</h2>
        </div>
        <div className="we-nav">
          <button type="button" aria-label="Previous layer" disabled={at <= 0} onClick={() => go(at - 1)}>‹</button>
          <button type="button" data-el-play disabled={layers <= 1} onClick={togglePlay}>{playing ? "Pause" : "Play all layers"}</button>
          <button type="button" aria-label="Next layer" disabled={at >= maxSlot} onClick={() => go(at + 1)}>›</button>
        </div>
      </section>

      {layers > 0 && (
        <World data={worldData} pose={8} layer={at} mode="ride" className="ww-ride" fallback={null} />
      )}

      <section className="we-chart-section">
        <p className="we-cap">Best guess after each layer. Slide or tap to pick one.</p>
        <div
          className="we-chart"
          role="slider"
          tabIndex={0}
          aria-label="Layer"
          aria-orientation="horizontal"
          aria-valuemin={0}
          aria-valuemax={maxSlot}
          aria-valuenow={at}
          aria-valuetext={`${layerText}, best guess ${post ? `${wordName(post.text)} ${share(post.p)}` : "–"}`}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          onLostPointerCapture={endDrag}
          onKeyDown={onKeyDown}
        >
          {flow.layers.slice(1, layers + 1).map((row, s) => {
            const g = row?.guess;
            const p = clamp01(g?.p ?? 0);
            const cls = [favId !== undefined && g?.id === favId ? "fin" : "", s === at ? "on" : ""].filter(Boolean).join(" ");
            return <span key={s} className={cls}><i style={{ height: `${Math.max(4, p * 100)}%` }} /></span>;
          })}
        </div>
        <div className="we-axis">
          <span>Layer {layerName(flow.layers, 0)}</span>
          <span className="we-key"><i aria-hidden="true" />{fav ? `${wordName(fav.text)}, the final favourite` : "The final favourite"}</span>
          {layers > 1 ? <span>Layer {layerName(flow.layers, maxSlot)}</span> : <span aria-hidden="true" />}
        </div>
      </section>

      <Line>{summary}</Line>

      <section className="we-move">
        <div className="we-h">
          <h3>It looks back</h3>
          <span className="we-g"><GuessMove a={pre} b={mid} missingB={inside.error || W.j.locked} /></span>
        </div>
        <p className="we-look">
          {topToken ? (
            <>
              Hardest at <b>{topName}</b>: {topHead !== null ? <>head {topHead} gives it </> : "it gets "}{share(topW)} of its attention.
              {topI === 0 && " The first token leads here. It often gets a large share while adding little."}
            </>
          ) : "There are no tokens to show."}
        </p>
        {folded && <p className="we-cap we-fold-note">Showing the 40 tokens with the strongest looks in this layer, in text order.</p>}
        <div className="we-tokens">
          {tokenList.map((i) => {
            const t = flow.tokens[i];
            const w = clamp01(W.looks.at(at, i));
            return (
              <span
                key={t.uid ?? i}
                className={`we-tok${t.special || t.hidden ? " mk" : ""}${i === topI ? " top" : ""}`}
                style={{ "--we-heat": w.toFixed(3) } as CSSProperties}
              >
                {chipText(t.text)}
              </span>
            );
          })}
        </div>
        <p className="we-cap">
          Darker orange means a stronger look. ↵ is a line break, and · is a space{anyPart ? ", and ◌ is part of a character" : ""}.
        </p>
        {canFold && (
          <button type="button" className="w-quiet we-more" aria-expanded={showAll} onClick={() => { setPlaying(false); setShowAll((v) => !v); }}>
            {showAll ? "Show fewer tokens" : `Show all ${count(T)} tokens`}
          </button>
        )}
      </section>

      <section className="we-move">
        <div className="we-h">
          <h3>Then it thinks</h3>
          <span className="we-g"><GuessMove a={mid} b={post} missingA={inside.error || W.j.locked} missingB={inside.error || W.j.locked} /></span>
        </div>
        <p className="we-think">
          Each token now works alone on what it found.{hasCount && <> <b>{count(busy)}</b> of {count(width)} neurons respond clearly.</>}
        </p>
      </section>

      <Extra title={headsTitle}>
        {inside.data?.heads?.length ? (
          <div className="we-heads">
            {[...inside.data.heads].sort((a, b) => a.head - b.head).map((h) => {
              const text = flow.tokens[h.top?.i]?.text ?? h.top?.text ?? "";
              return (
                <span key={h.head}>
                  <b>Head {h.head}</b>
                  <span className="we-head-tok">{h.top ? wordName(text) : "–"}</span>
                  <span className="we-head-pct">{h.top ? share(h.top.w) : "–"}</span>
                </span>
              );
            })}
          </div>
        ) : inside.error ? <p className="w-note">The heads could not be loaded.</p>
          : W.j.locked ? <p className="w-note">Run your change again to see the heads.</p>
            : <p className="w-note">Loading the heads…</p>}
      </Extra>

      <button type="button" className="w-quiet we-open" onClick={openLayerStep}>
        See how layer {layerToken} works that out, step by step ›
      </button>
    </div>
  );
}

export const views: Views = {
  "every-layer": {
    term: () => "Every layer",
    lead: true,
    fold: "Why go through more than one layer?",
    head: (W) => ["Every layer.", W.layers === 1 ? "The same two moves, once." : `The same two moves, ${W.layers} times.`],
    why: (W) => <>A layer can only ask about what’s already in the notes. To use the clues {W.last} just gathered in a new search takes another layer.</>,
    what: () => <>Each layer looks back, then thinks, using its own tables. The bars show what the model would answer if it stopped there.</>,
    next: () => "How does a list become a token?",
    picture: EveryLayer,
    exact: (W) => {
      const hits = found(W.layers, W.pos, W.pieces, W.looks);
      const endRow = W.j.flow.layers[W.layers];
      const winner = W.j.flow.final?.winner;
      const winnerName = winner ? wordName(winner.text) : "–";
      const endP = endRow?.final_p;
      return (
        <>
          <p>
            After Embedding, the notes pass through {W.layers} {W.layers === 1 ? "layer" : "layers"} ({2 * W.layers} residual additions: attention + MLP per layer).
            Final stop: <b>{stopLabel(W.j.flow.layers, W.layers)}</b>, {winnerName} = {typeof endP === "number" && Number.isFinite(endP) ? `${num(100 * endP)}%` : "–"}.
          </p>
          {hits.length ? (
            <>
              <p>The highlights pick out tokens from your text that got at least 35% of one head’s attention.</p>
              {hits.map((h) => (
                <p key={h.slot}>
                  {stopLabel(W.j.flow.layers, h.slot + 1)}, head {h.head} gave <b>{num(h.w * 100)}%</b> to {W.name(h.i)}.
                </p>
              ))}
            </>
          ) : <p>No earlier token received at least 35% of a single head’s attention across the stack.</p>}
        </>
      );
    },
  },
};
