import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { decode, type Enc } from "../../api";
import { percent } from "./moments";
import { whyBlocked, type Blocked } from "./MaskPage";
import { cleanWord, quotedWord, namedWord } from "./partShared";
import {
  AttnBar, EditedNote, LitWords, Say, Sec, StepTail, ToolLink, Waiting,
  shareTotal, shortShare, squareOf, useAttention, useDetail, useWidth, wordPlaces, type AttnPageProps, type Square,
} from "./attnShared";

/** Small shares would vanish on a straight scale, so the tint follows the square root. */
const tint = (w: number) => (w === 0 ? 0 : 0.08 + 0.92 * Math.sqrt(Math.min(1, Math.abs(w))));

/** Repaint when the reader switches between light and dark. */
export function useTheme() {
  const [t, setT] = useState(() => document.documentElement.dataset.theme ?? "");
  useEffect(() => {
    const mo = new MutationObserver(() => setT(document.documentElement.dataset.theme ?? ""));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => mo.disconnect();
  }, []);
  return t;
}

export function prepare(cv: HTMLCanvasElement, w: number, h: number) {
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  cv.style.width = `${w}px`; cv.style.height = `${h}px`;
  const g = cv.getContext("2d")!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  // The colours come from the page's own style, already resolved for light or dark.
  const css = getComputedStyle(cv);
  return { g, spark: css.color, ink: css.outlineColor, dim: css.borderTopColor, edge: css.columnRuleColor };
}

const font = (px: number) => `500 ${px}px "Inter", system-ui, sans-serif`;

/** The big grid. Drawn once on a canvas, so long texts stay quick. */
function BigGrid({ sq, shut, names, across, sel, onSel, label, width, rest, totals }: {
  /** One more column for everything that has no column of its own, so no row looks empty. */
  rest?: string;
  totals: number[];
  sq: Square;
  /** Whether the model kept this row from looking at this column. */
  shut: (r: number, c: number) => boolean;
  /** Names of the rows, and of the columns. */
  names: string[]; across: string[]; sel: [number, number]; onSel: (r: number, c: number) => void; label: string; width: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const rows = names.length, n = across.length;
  const geo = useMemo(() => {
    const g = document.createElement("canvas").getContext("2d")!;
    const px = width > 600 && n <= 14 ? 14 : 12;
    g.font = font(px);
    const label = Math.ceil(Math.min(width * 0.34, Math.max(...names.map((s) => g.measureText(s).width)))) + 10;
    const side = rest ? 50 : 0;
    const cell = Math.max(11, Math.min(58, Math.floor((width - label - side) / n)));
    // Names go across the top when they fit over their column, and stand upright when they do not.
    const flat = across.every((s) => g.measureText(s).width <= cell - 6);
    const upright = Math.ceil(Math.min(width * 0.34, Math.max(...across.map((s) => g.measureText(s).width)))) + 10;
    const tall = rest ? Math.ceil(g.measureText(rest).width) + 10 : 0;
    return { label, cell, top: Math.max(flat ? 24 : upright, tall), flat, px, side };
  }, [names, across, n, width, rest]);
  const { label: L, cell, top, flat, px, side } = geo;

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const { g, spark, ink, dim, edge } = prepare(cv, L + n * cell + side, top + rows * cell);
    const gap = cell > 26 ? 3 : cell > 16 ? 2 : 1;
    const round = Math.min(8, cell / 5);
    g.font = font(px); g.textBaseline = "middle";
    const clip = (s: string, room = L - 9) => { let t = s; while (g.measureText(t).width > room && t.length > 2) t = t.slice(0, -2) + "…"; return t; };
    names.forEach((s, i) => {
      g.fillStyle = i === sel[0] ? ink : dim; g.textAlign = "right";
      g.fillText(clip(s), L - 8, top + i * cell + cell / 2);
    });
    across.forEach((s, i) => {
      g.fillStyle = i === sel[1] ? ink : dim;
      if (flat || s.length === 1) { g.textAlign = "center"; g.fillText(s, L + i * cell + cell / 2, top - 13); }
      else {
        g.save(); g.translate(L + i * cell + cell / 2, top - 7); g.rotate(-Math.PI / 2); g.textAlign = "left"; g.fillText(clip(s, top - 9), 0, 0); g.restore();
      }
    });
    for (let r = 0; r < rows; r++) for (let c = 0; c < n; c++) {
      const x = L + c * cell, y = top + r * cell, w = sq.at(r, c);
      const box = () => { g.beginPath(); g.roundRect(x + gap / 2, y + gap / 2, cell - gap, cell - gap, round); };
      if (shut(r, c) && !w) { // out of reach: only an outline
        if (cell > 16) { g.strokeStyle = edge; g.lineWidth = 1; g.globalAlpha = 0.45; box(); g.stroke(); g.globalAlpha = 1; }
        continue;
      }
      g.globalAlpha = 0.5; g.fillStyle = edge; box(); g.fill();
      g.globalAlpha = tint(w); g.fillStyle = spark; box(); g.fill(); g.globalAlpha = 1;
      if (cell >= 38 && w >= 0.05) { g.fillStyle = w > 0.25 ? "#1d1d1f" : ink; g.textAlign = "center"; g.fillText(shortShare(w), x + cell / 2, y + cell / 2 + 0.5); }
    }
    if (rest) {
      const x = L + n * cell + 8, wide = side - 8;
      g.fillStyle = dim; g.textAlign = "left";
      g.save(); g.translate(x + wide / 2, top - 7); g.rotate(-Math.PI / 2); g.fillText(rest, 0, 0); g.restore();
      for (let r = 0; r < rows; r++) {
        let w = totals[r];
        for (let c = 0; c < n; c++) w -= sq.at(r, c);
        w = Math.max(0, w);
        const box = () => { g.beginPath(); g.roundRect(x, top + r * cell + gap / 2, wide, cell - gap, round); };
        g.globalAlpha = 0.5; g.fillStyle = edge; box(); g.fill();
        g.globalAlpha = tint(w); g.fillStyle = spark; box(); g.fill(); g.globalAlpha = 1;
        g.fillStyle = w > 0.25 ? "#1d1d1f" : ink; g.textAlign = "center"; g.fillText(shortShare(w), x + wide / 2, top + r * cell + cell / 2 + 0.5);
      }
    }
    g.strokeStyle = ink; g.lineWidth = 2; g.beginPath();
    g.roundRect(L + sel[1] * cell + gap / 2, top + sel[0] * cell + gap / 2, cell - gap, cell - gap, round); g.stroke();
  }, [sq, shut, names, across, sel, theme, L, cell, top, flat, px, rows, n, rest, side, totals]);

  const pick = (e: React.PointerEvent) => {
    const b = ref.current!.getBoundingClientRect();
    const c = Math.floor((e.clientX - b.left - L) / cell), r = Math.floor((e.clientY - b.top - top) / cell);
    if (r < 0 || r >= rows || c >= n) return;
    onSel(r, c < 0 ? sel[1] : c);
  };
  const onKey = (e: React.KeyboardEvent) => {
    const by = ({ ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] } as Record<string, [number, number]>)[e.key];
    if (!by) return;
    e.preventDefault();
    onSel(Math.max(0, Math.min(rows - 1, sel[0] + by[0])), Math.max(0, Math.min(n - 1, sel[1] + by[1])));
  };
  return (
    <canvas
      ref={ref} className="fa-canvas" tabIndex={0} role="application" aria-roledescription="attention grid" aria-label={`${label} Use the arrow keys to move.`} aria-describedby="fa-map-read"
      onPointerDown={pick} onPointerMove={(e) => { if (e.pointerType === "mouse") pick(e); }} onKeyDown={onKey}
    />
  );
}

/** One head's grid in small. */
function Thumb({ sq, shut }: { sq: Square; shut: (r: number, c: number) => boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  useEffect(() => {
    const n = sq.places.length, m = sq.cols.length, size = 72, cell = size / Math.max(n, m);
    if (!ref.current) return;
    const { g, spark, edge } = prepare(ref.current, size, size);
    for (let r = 0; r < n; r++) for (let c = 0; c < m; c++) {
      if (shut(r, c) && !sq.at(r, c)) continue;
      g.globalAlpha = 0.4; g.fillStyle = edge; g.fillRect(c * cell, r * cell, cell * 0.92, cell * 0.92);
      g.globalAlpha = tint(sq.at(r, c)); g.fillStyle = spark; g.fillRect(c * cell, r * cell, cell * 0.92, cell * 0.92);
    }
  }, [sq, shut, theme]);
  return <canvas ref={ref} className="fa-canvas" aria-hidden="true" />;
}

const REASON: Record<Exclude<Blocked, null>, string> = {
  later: "it comes later", hidden: "you hid it", window: "it is too far back", ahead: "its place number is ahead",
};

/** One stretch of a long text, for the rows or for the columns. */
function Stretch({ name, label, starts, len, at, onPick }: { name: string; label: string; starts: number[]; len: number; at: number; onPick: (n: number) => void }) {
  const say = (s: number) => `${s} to ${s + len - 1}`;
  return (
    <div className="fa-stretch" role="group" aria-label={label}>
      <span>{name}</span>
      <button type="button" className="fi-step-btn" disabled={at <= 0} onClick={() => onPick(at - 1)} aria-label={`${label}: earlier`}>‹</button>
      <div className="fi-layer-picker-pill">
        <span className="fi-layer-picker-face num" aria-hidden="true">{say(starts[at])}<span className="fi-caret">▾</span></span>
        <select className="fi-layer-select" aria-label={label} value={at} onChange={(e) => onPick(Number(e.target.value))}>
          {starts.map((s, i) => <option key={s} value={i}>places {say(s)}</option>)}
        </select>
      </div>
      <button type="button" className="fi-step-btn" disabled={at >= starts.length - 1} onClick={() => onPick(at + 1)} aria-label={`${label}: later`}>›</button>
    </div>
  );
}

export function MapPage({ onOpen, weights }: AttnPageProps) {
  const { j, d, layerNum } = useAttention();
  const [box, width] = useWidth<HTMLDivElement>();
  const T = j.flow.tokens.length;
  const [every, setEvery] = useState(false);
  // Which stretch of a long text the rows show, and which one the columns. They move on their own.
  const [stretch, setStretch] = useState<{ row: number | null; col: number | null }>({ row: null, col: null });
  const [sel, setSel] = useState<[number, number] | null>(null);
  useEffect(() => { setSel(null); setStretch({ row: null, col: null }); }, [j.flow, every]);

  // As many tokens as can still be read: each name needs about 14 px.
  const room = Math.max(8, Math.min(48, Math.floor((width * 0.76) / 14)));
  const words = wordPlaces(j);
  const mine = useMemo(() => {
    const list = words.slice(-Math.min(room, 14));
    return list.includes(T - 1) ? list : [...list, T - 1]; // the token that is asking right now always has a row
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [words.join(), room, T]);
  const len = Math.min(room, T), starts = useMemo(() => {
    const list = Array.from({ length: Math.ceil(T / len) }, (_, i) => Math.min(i * len, T - len));
    return [...new Set(list)];
  }, [T, len]);
  const pick = (n: number | null) => Math.max(0, Math.min(n ?? starts.length - 1, starts.length - 1));
  const rowAt = pick(stretch.row), colAt = pick(stretch.col);
  const r0 = every ? starts[rowAt] : mine[0], c0 = every ? starts[colAt] : mine[0];
  const run = (from: number) => Array.from({ length: len }, (_, i) => from + i);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const places = useMemo(() => (every ? run(r0) : mine), [every, len, r0, mine]);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const cols = useMemo(() => (every ? run(c0) : mine), [every, len, c0, mine]);
  const nRows = places[places.length - 1] - r0 + 1, size = cols[cols.length - 1] - c0 + 1;
  const ask = { slot: d?.slot ?? 0, row: r0, rows: nRows, col: c0, cols: size };
  const ready = Boolean(d) && width > 0;
  const { data: one, error } = useDetail<{ pattern: Enc; row_sums: number[]; edited_rows: number[] }>("/attention", { ...ask, head: d?.head ?? 0 }, ready);
  const { data: many } = useDetail<{ heads: Enc[] }>("/attention", ask, ready);
  const sq = useMemo(() => { const a = decode(one?.pattern); return a ? squareOf(a.data, r0, size, places, 0, cols, c0) : null; }, [one, r0, c0, size, places, cols]);
  const all = useMemo(() => many?.heads.map((e) => squareOf(decode(e)!.data, r0, size, places, 0, cols, c0)) ?? [], [many, r0, c0, size, places, cols]);
  const names = useMemo(() => places.map((i) => cleanWord(j.flow.tokens[i].text)), [places, j.flow]);
  const across = useMemo(() => cols.map((i) => cleanWord(j.flow.tokens[i].text)), [cols, j.flow]);
  const why = useCallback((r: number, c: number) => (d ? whyBlocked(d.mask, places[r], cols[c], (i) => d.query.keys[i]?.position ?? i) : null), [d, places, cols]);
  const shut = useCallback((r: number, c: number) => why(r, c) !== null, [why]);
  /** Words may look ahead in this layer. */
  const open = d ? !d.mask.causal && !d.mask.window : false;

  // Until a square is picked, read out the strongest look between two different tokens.
  const strongest = useMemo<[number, number]>(() => {
    let best: [number, number] = [places.length - 1, 0], w = -1;
    if (sq) for (let r = 0; r < places.length; r++) for (let c = 0; c < cols.length; c++) if (places[r] !== cols[c] && sq.at(r, c) > w) { w = sq.at(r, c); best = [r, c]; }
    return best;
  }, [sq, places, cols]);
  const cur: [number, number] = sel && sel[0] < places.length && sel[1] < cols.length ? sel : strongest;
  const move = useCallback((r: number, c: number) => setSel((s) => (s && s[0] === r && s[1] === c ? s : [r, c])), []);
  const [r, c] = cur;
  const w = sq ? sq.at(r, c) : 0;
  const totals = useMemo(() => places.map((i) => one?.row_sums[i - r0] ?? 0), [places, one, r0]);
  const edited = one?.edited_rows.includes(places[r]);
  const shown = sq ? cols.reduce((s, _, k) => s + sq.at(r, k), 0) : 0;
  const who = namedWord(j.flow.tokens[places[r]].text), what = quotedWord(j.flow.tokens[cols[c]].text), blocked = w ? null : why(r, c), self = places[r] === cols[c];
  // What the columns leave out: the chat markers, and in long texts or with a system message other tokens as well.
  const inWords = new Set(words);
  const cut = !every && places.length < T;
  const frameOnly = cut && j.turns !== null && inWords.size > 0 && words.every((i) => places.includes(i));
  const system = j.turns?.some((t) => t.role === "system" && t.content.trim());
  const restName = cut ? (!frameOnly ? "all others" : system ? "not your words" : "chat markers") : undefined;

  return (
    <>
      <div className="fi-picture">
        <AttnBar />
        {d && <EditedNote d={d} />}
        <div className="fi-seg-switch" role="group" aria-label="Which tokens">
          <button type="button" className={every ? "" : "on"} aria-pressed={!every} onClick={() => setEvery(false)}>Your words</button>
          <button type="button" className={every ? "on" : ""} aria-pressed={every} onClick={() => setEvery(true)}>Every token</button>
        </div>
        {every && starts.length > 1 && (
          <div className="fa-pager">
            <Stretch name="Rows" label="Tokens that look" starts={starts} len={len} at={rowAt} onPick={(n) => { setSel(null); setStretch({ row: n, col: colAt }); }} />
            <Stretch name="Columns" label="Tokens looked at" starts={starts} len={len} at={colAt} onPick={(n) => { setSel(null); setStretch({ row: rowAt, col: n }); }} />
          </div>
        )}
        <div ref={box} className={`fa-map${every ? "" : " beside"}`}>
          {d && sq ? <BigGrid totals={totals} sq={sq} shut={shut} names={names} across={across} sel={cur} onSel={move} width={width} rest={restName} label={`Attention map of head ${d.head} in layer ${layerNum}. Rows look, columns are looked at.`} />
            : error ? <p className="fa-say" role="alert">{error}</p> : <Waiting what="the attention map" />}
        {d && sq && (
          <div className="fa-aside">
            <p id="fa-map-read" className="fa-read" role="status">
              {blocked ? <>{who} cannot look at {what}: {REASON[blocked]}.</>
                : <>{who} gives <b>{shortShare(w)}</b> to {self ? "itself" : what}{shown < totals[r] - 0.015 && <small> {shortShare(Math.max(0, totals[r] - shown))} of its attention goes to {!frameOnly ? "tokens not shown here" : system ? "the system message and chat markers around your words" : "the chat markers around your words"}.</small>}</>}
            </p>
            <Say>{edited ? <>Your edit changed the shares after the mask. This row adds up to {shareTotal(totals[r])}.</> : <>Each row shows where one token looks. Press a square to read its share.{frameOnly && ` The last column is everything around your words: ${system ? "the system message and " : ""}the chat markers.`}</>}</Say>
          </div>
        )}
        </div>
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>
            Each row of the <strong>attention map</strong> shows one token’s shares. A stronger colour means a larger share.
            {one?.edited_rows.length ? " Your edit sets shares after the mask, even in blocked squares." : open ? " Tokens can look ahead." : ""}
          </p>
        </Sec>
        {d && sq && (
          <Sec t="One row, on your words">
            <LitWords places={cols} share={(i) => sq.at(r, cols.indexOf(i))} asking={places[r]} onPick={r0 === c0 ? (i) => move(places.indexOf(i), open ? c : Math.min(c, places.indexOf(i))) : undefined} label={r0 === c0 ? "Pick a token to see where it looks" : `Where ${who} looks`} />
            {r0 === c0 ? <p>The underlined token, {who}, is looking. Press another one to see its row.</p> : <p>{who}, at place {places[r]}, is looking at these.</p>}
          </Sec>
        )}
        {d && all.length > 0 && (
          <Sec t={`Compare all ${d.dims.heads} heads`}>
            <div className="fa-thumbs">
              {all.map((q, h) => (
                <button key={h} type="button" disabled={j.locked} aria-pressed={h === d.head} onClick={() => j.setHead(h)}>
                  <Thumb sq={q} shut={shut} />
                  <b>Head {h}</b>
                </button>
              ))}
            </div>
            <p>The same tokens for each head of layer {layerNum}. A bright first column means parking on one token; a bright line beside the diagonal means looking at the token before.</p>
          </Sec>
        )}
        <Sec t="The exact maths">
          <p>
            Row <code>i</code>, column <code>j</code> holds the share <code>w<sub>i,j</sub></code>.
            {one && <> For {who}, <code>∑<sub>j</sub> w<sub>i,j</sub> = {shareTotal(totals[r])}</code>{edited && " after your edit"}.</>}
          </p>
        </Sec>
        <StepTail
          partId="map" onOpen={onOpen} weights={weights}
          mixup={<p>A bright square does not prove that a token mattered. Heads often park spare attention on the very first token, a habit called an <strong>attention sink</strong>, and what is copied from there can be close to nothing.</p>}
          quiz={open ? { q: "The mask is off, and tokens look ahead. Why is that a problem for this model?", options: [
            { t: "It learned to work without seeing later tokens", ok: true, why: "Right. In training those tokens were always blocked, so it never learned what to do with them." },
            { t: "It takes much longer", why: "It takes about as long. The trouble is that the model meets something it never met in training." },
          ] } : { q: "Why is the upper right corner empty?", options: [
            { t: "Those tokens come later, and nobody may look ahead", ok: true, why: "Right. That is the causal mask at work." },
            { t: "The model found nothing of interest there", why: "It was never allowed to look: later tokens are blocked." },
          ] }}
          change={<><p>Explore has the same grid beside the head atlas for the whole model.</p><div className="fi-links"><ToolLink tab="attention">Explore: Attention</ToolLink></div></>}
        />
      </div>
    </>
  );
}
