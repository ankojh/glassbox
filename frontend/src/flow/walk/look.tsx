import { useState, type CSSProperties, type ReactNode } from "react";
import { useDetail } from "../glass/attnShared";
import { quotedWord } from "../glass/partShared";
import type { InsideData } from "../journey/data";
import type { Walk, Views, AttnWalk } from "./data";
import { Addition, BidiStrip, Machine, Slider, Strip, Switch, Waiting, WordPicker } from "./kit";
import "./look.css";

import { groupVector } from "./math";
import {
  buildHeadsMatrix,
  maskCellState,
  maskRowSummary,
  scoreScaleStats,
  shareExamples,
  softmaxByScore,
  subsetShareSummary,
  type MaskCellKind,
} from "./attentionMath";
import { Heads3D, ReachPicture, Scores3D, Shares3D, TakePicture, TurnPicture } from "./look3d";
import { checkSampleEquality, formatAngleBetween, HeadJoin3D, ResidualAddition } from "./residual3d";
import {
  flowScopeKey,
  Level3D,
  matchFor,
  moreFor,
  QkvContext,
  QkvVectors3D,
  ScoreProducts3D,
  TableFlow3D,
  unrotate,
} from "./qkv3d";
const waiting = <Waiting forWhat="the numbers" />;
const blue = "var(--fi-blue)", orange = "var(--fi-spark)";
type Props = { W: Walk };

const fmt = (n: number, places = 2) => {
  const x = +n.toFixed(places);
  return (x === 0 && n !== 0 ? n.toPrecision(2) : String(x)).replace(/^-/, "−");
};
const fine = (n: number) => fmt(n, 5);
const paren = (n: number) => n < 0 ? `(${fine(n)})` : fine(n);
const pct = (w: number) => w === 1 ? "100%" : w >= .995 && w < 1 ? ">99%" :
  w > 0 && w < .005 ? "<1%" : Math.round(w * 100) + "%";
const equal = (T: number) => fmt(100 / T, T > 100 ? 2 : 1) + "%";
const sum = (a: number[]) => a.reduce((s, v) => s + v, 0);
const peak = (a: number[]) => Math.max(1e-12, ...a.map(Math.abs));
const signed = (x: number) => (x < 0 ? " − " : " + ") + fmt(Math.abs(x));
const sample = (a: number[]) => a.slice(0, 3).map((v) => fmt(v, 3)).join(", ") + (a.length > 3 ? ", …" : "");
const divisor = (d: InsideData) => Math.sqrt(d.dims.head_dim);
const scaleFactor = (d: InsideData) => d.query.scale * divisor(d);
const standard = (d: InsideData) => Math.abs(scaleFactor(d) - 1) < 1e-6;
const place = (W: Walk, i: number) => W.name(i) + (W.j.flow.tokens.some(t => t.i !== i && t.text === W.j.flow.tokens[i].text) ? ` (#${i + 1})` : "");

function Equation({ children }: { children: ReactNode }) {
  return <div className="wl-equation">{children}</div>;
}
function Term({ value, label, tone }: { value: ReactNode; label: string; tone?: string }) {
  return <span className={tone}>{value}<small>{label}</small></span>;
}

// The same rows and the same zero line carry the reader from one idea to the next.
function Bars({ W, title, values, format = fmt, highlight, highlightTone = "hot", twin, scores, scoreLabels, marked = [], scale, scaleNote }: Props & {
  title: string; values: number[]; format?: (n: number) => string; highlight?: number; highlightTone?: "hot" | "ink"; twin?: number;
  scores?: number[]; scoreLabels?: string[]; marked?: number[]; scale?: number; scaleNote?: ReactNode;
}) {
  const shown = W.rows.map(r => values[r.i]);
  const negative = shown.some(x => x < 0), max = scale ?? peak(shown);
  return <div className="wl-bars">
    <div className="wl-row w-note"><span>Token</span>{(scores || scoreLabels) && <span>Score</span>}<span>{title}</span></div>
    {W.rows.map(({ i, label }) => {
      const v = values[i], extent = Math.min(Math.abs(v) / max, 1) * (negative ? 50 : 100);
      const cls = i === highlight ? (highlightTone === "ink" ? " wl-twin" : " wl-hot") : i === twin ? " wl-twin" : "";
      return <div key={i} className={"wl-row" + cls}>
        <span className={marked.includes(i) ? "wl-picked" : ""}><small>{i + 1}</small> <bdi>{label}</bdi></span>
        {(scores || scoreLabels) && <span>{scoreLabels ? scoreLabels[i] : fmt(scores![i])}</span>}
        <span className="wl-track"><span className={negative ? "wl-signed" : ""}>
          <i style={{ marginLeft: (negative ? 50 - (v < 0 ? extent : 0) : 0) + "%", width: extent + "%" }} />
        </span><b>{format(v)}</b></span>
      </div>;
    })}
    {(W.rows.length < W.T || scaleNote) && <p className="w-note wl-scale">
      {W.rows.length < W.T && <span>Showing {W.rows.length} of {W.T} tokens.</span>}
      {scaleNote && <span>{scaleNote}</span>}
    </p>}
  </div>;
}

const size = (v: number) => v >= 1000 ? Math.round(v).toLocaleString() : fmt(v, 1);

/** How many times the smallest size fits into the largest. Null when there is nothing to compare. */
const spread = (v: number[]) => {
  const low = Math.min(...v), ratio = Math.max(...v) / low;
  if (v.length < 2 || !(low > 0)) return null;
  const n = ratio < 10 ? fmt(ratio, 1) : Math.round(ratio).toLocaleString();
  return `${n} ${n === "1" ? "time" : "times"}`;
};

function SizePair({ W, i, before, after, scale, mode, note }: Props & {
  i: number; before: number; after: number; scale: number; mode: "both" | "before" | "after"; note: string;
}) {
  const bar = (when: "Before" | "After", v: number, dim: boolean) =>
    <span className={`wl-pair-bar is-${when.toLowerCase()}${dim ? " is-dim" : ""}`}>
      <span>{when}</span>
      <span className="wl-pair-track"><i style={{ width: `${v > 0 ? Math.min(100, v / scale * 100) : 0}%`, minWidth: v > 0 ? 2 : 0 }} /></span>
      <b>{size(v)}</b>
    </span>;
  return <li>
    <span className="wl-pair-name"><bdi>{W.name(i)}</bdi><small>#{i + 1} · {note}</small></span>
    {bar("Before", before, mode === "after")}
    {bar("After", after, mode === "before")}
  </li>;
}

function Level({ W }: Props) {
  const [mode, set] = useState<"both" | "before" | "after">("both");
  const d = moreFor(W);
  if (!d) return waiting;
  const { before, after } = d.levels;
  const loudest = (from: number[]) => from.reduce<number | null>((a, i) => a === null || before[i] > before[a] ? i : a, null);
  const all = before.map((_, i) => i);
  // The asking token always has company: the reader's token, or the largest one drawn when both are the same.
  const other = W.sel !== W.pos ? W.sel : loudest(W.rows.map(r => r.i).filter(i => i !== W.pos)) ?? loudest(all.filter(i => i !== W.pos));
  const drawn = other === null ? [W.pos] : [W.pos, other];
  const scale = peak(drawn.flatMap(i => [before[i], after[i]]));
  return <>
    <section className="wl-pairs" aria-label="Size of each list before and after levelling">
      <div className="wl-pairs-head"><b>Size of the token’s list</b><span>Same scale: 0 to {size(scale)}</span></div>
      <ul>{drawn.map(i => <SizePair key={i} W={W} i={i} before={before[i]} after={after[i]} scale={scale} mode={mode}
        note={i === W.pos ? "asking" : "compared"} />)}</ul>
      {spread(before) && spread(after) && <p className="wl-caption">The largest list was <b>{spread(before)}</b> the size of the smallest. After levelling, it is <b>{spread(after)}</b>.</p>}
      {other !== null && <WordPicker W={W} label="Compare with" selected={other} skip={W.pos} />}
    </section>
    <Switch label="Level the notes" value={mode} onChange={set} options={[
      { value: "both", label: "Compare both" },
      { value: "before", label: "Before" },
      { value: "after", label: "After levelling" },
    ]} />
    <Level3D W={W} before={before} after={after} mode={mode} other={other} />
  </>;
}

function NormMath({ W }: Props) {
  if (!W.ins) return waiting;
  const n = W.ins.norm1, center = n.kind === "layernorm", eps = n.eps ?? 0;
  const base = center ? (n.var ?? 0) : n.rms ** 2;
  const div = Math.sqrt(base + eps);
  return <>
    <p>List size = square root of the sum of all {W.dim} squares. For {W.me}, {fine(n.before)} becomes {fine(n.after)}.</p>
    <p>{center ? "Subtract the mean first. Divide by √(variance + ε)" : "Divide by √(mean of the squares + ε)"} = √({fine(base)} + {eps}) ≈ {fine(div)}, bringing the list size close to √{W.dim} ≈ {fine(Math.sqrt(W.dim))}. The small ε keeps the divisor above zero.</p>
    <p>Then apply each learned multiplier{n.sample_bias && " and offset"}, which shifts the size to {fine(n.after)}. The first entry gives {center ? `(${fine(n.sample_before[0])} − ${paren(n.mean ?? 0)})` : fine(n.sample_before[0])} ÷ {fine(div)}{n.sample_gain && ` × ${paren(n.sample_gain[0])}`}{n.sample_bias && ` + ${paren(n.sample_bias[0])}`} ≈ {fine(n.sample_after[0])}.</p>
  </>;
}

// Match gives the lists after the positional turn. Undo it until the reader gets to RoPE.
const original = unrotate;

function posRole(W: Walk, phase: "pre" | "post") {
  if (!W.has.rope) return W.has.learnedPlaces ? "Learned positions (no rotation)" : "Unrotated positions";
  return phase === "pre" ? "Pre-position (before RoPE)" : "Post-position (after RoPE)";
}

function Query({ W }: Props) {
  const scope = flowScopeKey(W, false);
  const [picked, setPicked] = useState<{ key: string; col: number } | null>(null);
  const d = moreFor(W);
  if (!d) return waiting;
  const { notes, query } = d;
  const col = picked?.key === scope ? picked.col : 0;
  return <>
    <QkvContext W={W} role={`Query (ask) · ${posRole(W, "pre")}`} tone="pre" />
    <p className="wl-lead">{W.me} asks <span>“What do I need?”</span></p>
    <Machine input={{ label: `${W.dim} notes`, values: notes }} table="Learned Q table"
      output={{ label: "Question (Q)", values: query, caption: `${query.length} numbers` }} />
    <QkvVectors3D
      W={W}
      stage="query"
      queryVec={query}
      selectedComp={col}
      onSelectComp={(c) => setPicked({ key: scope, col: c })}
      roleNote={<>Row 1 of 3: the <b>Query</b> vector before Key or Value are revealed.</>}
    />
  </>;
}

function Key({ W }: Props) {
  const scope = flowScopeKey(W, true);
  const [picked, setPicked] = useState<{ key: string; col: number } | null>(null);
  const ins = W.ins, more = moreFor(W), match = matchFor(W);
  const col = picked?.key === scope ? picked.col : 0;
  return <>
    <QkvContext W={W} role={`Query + Key · ${posRole(W, "pre")}`} showSel tone="key" />
    <WordPicker W={W} label="See the label for" />
    {ins && more && match ? <>
      <QkvVectors3D
        W={W}
        stage="key"
        queryVec={more.query}
        keyVec={original(match.key, ins, W.sel)}
        selectedComp={col}
        onSelectComp={(c) => setPicked({ key: scope, col: c })}
        roleNote={<>Row 2 of 3: <b className="wl-key">Key</b> on {W.name(W.sel)} lines up straight under the Query on the same {more.query.length} component slots. Value is still separate.</>}
      />
    </> : waiting}
  </>;
}

function Value({ W }: Props) {
  const [view, setView] = useState<"compare" | "own">("compare");
  const scope = `${flowScopeKey(W, true)}:${view}`;
  const [picked, setPicked] = useState<{ key: string; col: number } | null>(null);
  const ins = W.ins, more = moreFor(W), match = matchFor(W);
  const col = picked?.key === scope ? picked.col : 0;
  const own = W.sel === W.pos;
  const qVec = ins && more && match
    ? (view === "compare" || own ? more.query : original(match.own_query, ins, W.sel))
    : [];
  const kVec = ins && match
    ? original(view === "own" && own ? ins.query.own_key : match.key, ins, W.sel)
    : [];
  const vVec = ins && match
    ? (view === "own" && own ? ins.query.own_value : match.value)
    : [];
  return <>
    <QkvContext W={W} role={`Query · Key · separate Value · ${posRole(W, "pre")}`} showSel tone="value" />
    <div className="wl-controls-row">
      <WordPicker W={W} label="Compare with" />
      <Switch label="Which vectors to show" value={view} onChange={setView} options={[
        { value: "compare", label: `${W.me} → ${W.name(W.sel)}` },
        { value: "own", label: `${W.name(W.sel)}’s own Q/K/V` },
      ]} />
    </div>
    <div className="wl-three wl-role-cards">
      <div className="wl-role-card is-q"><b>Query</b><small>Ask · in dot product</small></div>
      <div className="wl-role-card is-k"><b className="wl-key">Key</b><small>Be found · in dot product</small></div>
      <div className="wl-role-card is-v"><b className="wl-value">Value</b><small>Give · never in dot product</small></div>
    </div>
    {ins && more && match ? <>
      <QkvVectors3D
        W={W}
        stage="value"
        queryVec={qVec}
        keyVec={kVec}
        valueVec={vVec}
        selectedComp={col}
        onSelectComp={(c) => setPicked({ key: scope, col: c })}
        roleNote={<>Row 3 of 3: <b className="wl-value">Value</b> (size {fmt(Math.hypot(...vVec))}) is drawn separately on the same axis. It is <b>never</b> rotated and <b>never</b> enters the Query · Key dot product.</>}
      />
      <p className="wl-caption">The question meets the <b className="wl-key">label</b>. Only the <b className="wl-value">offer</b> is carried forward once shares are set.</p>
    </> : waiting}
  </>;
}

function Table({ W }: Props) {
  const scope = flowScopeKey(W, false);
  const [choiceState, setChoiceState] = useState<{ key: string; n: number } | null>(null);
  const more = moreFor(W);
  const start = more?.made, count = more?.query.length ?? 0;
  const choice = choiceState?.key === scope ? choiceState.n : null;
  const n = choice !== null && choice < count ? choice : start?.n;
  const changed = n !== undefined && n !== start?.n;
  const { data, error } = useDetail<AttnWalk>("/flow/walk", { slot: W.opened.slot, head: W.opened.head, n }, !!start && changed);
  const made = changed ? (data && data.slot === W.opened.slot && data.head === W.opened.head && data.pos === W.pos && data.made?.n === n ? data.made : null) : start;
  const rowScope = `${scope}:${n ?? "start"}`;
  const [activeState, setActiveState] = useState<{ key: string; idx: number } | null>(null);
  const activeRow = activeState?.key === rowScope ? activeState.idx : 0;
  if (!more) return waiting;
  if (!start) return <Strip label="Question · the table is unavailable" values={more.query} />;
  return <>
    <QkvContext W={W} role={`Learned Q table · entry ${n ?? start.n}`} tone="pre" />
    <label className="w-word-picker">Question entry (from 0)
      <select value={n} disabled={W.j.locked} onChange={e => setChoiceState({ key: scope, n: +e.target.value })}>
        {more.query.map((v, i) => <option key={i} value={i}>{i} · {fmt(v)}</option>)}
      </select>
    </label>
    {made ? <>
      <TableFlow3D W={W} made={made} activeRow={activeRow} onSelectRow={(idx) => setActiveState({ key: rowScope, idx })} />
      <div className="wl-products">
        <div className="w-note"><span>Note</span><span>× Weight</span><span>Product</span></div>
        {made.parts.map((p, k) => <button key={p.i} type="button" className={k === activeRow ? "wl-prod-btn is-on" : "wl-prod-btn"} aria-pressed={k === activeRow} title={`Note ${p.i + 1}`} onClick={() => setActiveState({ key: rowScope, idx: k })}>
          <span>#{p.i + 1} · {fmt(p.x, 3)}</span><span className="wl-weight">× {fmt(p.w, 3)}</span>
          <i className={p.product < 0 ? "wl-neg" : ""} style={{ width: Math.abs(p.product) / peak(made.parts.map(x => x.product)) * 100 + "%" }} />
          <b>{fmt(p.product)}</b>
        </button>)}
        {made.rest_n > 0 && <div><span>Other {made.rest_n} products together</span><b>{fmt(made.rest)}</b></div>}
        {(made.bias !== 0 || W.ins?.biases?.includes("q")) && <div><span>Learned offset (bias)</span><b>{fmt(made.bias)}</b></div>}
      </div>
      <Equation><Term value={fmt(made.total)} label={`Sum for entry q[${made.n}]`} /></Equation>
      <p className="wl-sum-line">{made.parts.slice(0, 3).map((p, i) => i ? signed(p.product) : fmt(p.product)).join("")}{made.parts.length > 3 || made.rest_n > 0 ? " + …" : ""}{made.bias ? signed(made.bias) : ""} = <b>{fmt(made.total)}</b></p>
      <p className="w-note">{made.matches ? "Top contributors by size; remaining terms and bias are kept so the total matches the recorded pre-position query entry." : "This table sum differs from the recorded question."}</p>
    </> : error ? <p role="alert">{error}</p> : waiting}
  </>;
}

function Position({ W }: Props) {
  const scope = flowScopeKey(W, false);
  const [handState, setHandState] = useState<{ key: string; v: number } | null>(null);
  const [shiftState, setShiftState] = useState<{ key: string; v: number } | null>(null);
  const rope = W.ins?.rope;
  if (!W.ins || !rope) return waiting;
  if (!rope.enabled || !rope.speeds?.length) {
    return <>
      <QkvContext W={W} role="Learned positions · rotation skipped" showSel tone="neutral" />
      <div className="wl-skip-rope" role="status">
        <b>No rotation is applied in this model.</b>
        <p className="w-note">Position information was added to each token’s embedding before layer 0, so Query, Key and Value stay unrotated here.</p>
      </div>
    </>;
  }
  const speeds = rope.speeds;
  const hand = handState?.key === scope ? handState.v : 0;
  const shift = shiftState?.key === scope ? shiftState.v : 0;
  const pair = Math.min(hand, speeds.length - 1), keys = W.ins.query.keys;
  if (!keys[W.pos] || !keys[W.sel]) return waiting;
  const diff = Math.abs(keys[W.pos].position - keys[W.sel].position);
  const angle = Math.acos(Math.max(-1, Math.min(1, Math.cos(diff * speeds[pair])))) * 180 / Math.PI;
  return <>
    <QkvContext W={W} role={`RoPE turn · pair ${pair + 1}/${speeds.length}`} showSel tone="post" />
    <WordPicker W={W} label="Compare turns with" />
    <TurnPicture W={W} pair={pair} shift={shift} />
    <p className="wl-caption">{fmt(diff)} places apart · <b>{fmt(angle)}° between the turns</b> · <span className="wl-value">Value unrotated</span></p>
    <Slider label="Hand · fast to slow" value={pair} max={speeds.length - 1} onChange={(v) => setHandState({ key: scope, v })} format={i => `${i + 1} of ${speeds.length}`} />
    <Slider label="Move the whole text along" value={shift} max={20} onChange={(v) => setShiftState({ key: scope, v })} format={n => "+" + n} />
  </>;
}

function Score({ W }: Props) {
  const scope = flowScopeKey(W, true);
  const [limitState, setLimitState] = useState<{ key: string; n: number } | null>(null);
  const [compState, setCompState] = useState<{ key: string; idx: number } | null>(null);
  const m = matchFor(W);
  const maxCols = 24;
  if (!m) return <>
    <QkvContext W={W} role={posRole(W, "post")} showSel tone="post" />
    <WordPicker W={W} label="Try the label on" />
    {waiting}
  </>;
  const order = m.products.map((v, i) => ({ i, v })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  const limit = limitState?.key === scope ? limitState.n : order.length;
  const n = Math.min(order.length, Math.max(1, limit));
  const grouped = groupVector(m.products, maxCols);
  const defaultIdx = order[0]?.i ?? 0;
  const rawCompIdx = compState?.key === scope ? compState.idx : defaultIdx;
  const compIdx = Math.min(Math.max(0, rawCompIdx), Math.max(0, m.products.length - 1));
  const selectedCol = Math.max(0, grouped.ranges.findIndex(([s, e]) => compIdx >= s && compIdx < e));
  const [rangeStart, rangeEnd] = grouped.ranges[selectedCol] ?? [compIdx, compIdx + 1];
  const pickCol = (col: number) => {
    const r = grouped.ranges[col];
    if (!r) return;
    let bestI = r[0];
    for (let i = r[0] + 1; i < r[1]; i++) {
      if (Math.abs(m.products[i]) > Math.abs(m.products[bestI])) bestI = i;
    }
    setCompState({ key: scope, idx: bestI });
  };
  const topShown = order.slice(0, Math.min(3, n));
  const barMax = peak(topShown.map(x => x.v));
  const running = n === order.length ? m.dot : sum(order.slice(0, n).map(x => x.v));
  const qv = m.query[compIdx] ?? 0;
  const kv = m.key[compIdx] ?? 0;
  const pv = m.products[compIdx] ?? 0;
  return <>
    <QkvContext W={W} role={`Dot product · ${posRole(W, "post")}`} showSel tone="post" />
    <WordPicker W={W} label="Try the label on" />
    <ScoreProducts3D W={W} match={m} selectedCol={selectedCol} onSelectCol={pickCol} />
    <div className="wl-mult-card" role="group" aria-label="Selected component multiplication">
      <div className="wl-mult-head">
        <span>Component <b>c{compIdx}</b>{grouped.grouped ? ` (in slot c${rangeStart}–${rangeEnd - 1})` : ""}</span>
        <div className="wl-mult-nav">
          <button type="button" className="w-quiet" disabled={compIdx <= 0} aria-label="Previous component" onClick={() => setCompState({ key: scope, idx: compIdx - 1 })}>‹</button>
          <button type="button" className="w-quiet" disabled={compIdx >= m.products.length - 1} aria-label="Next component" onClick={() => setCompState({ key: scope, idx: compIdx + 1 })}>›</button>
        </div>
      </div>
      <div className="wl-mult-eq" aria-live="polite">
        <span>{fmt(qv, 3)}<small>Query {W.me}</small></span>
        <b>×</b>
        <span className="wl-key">{fmt(kv, 3)}<small>Key {W.name(W.sel)}</small></span>
        <b>=</b>
        <span className={pv >= 0 ? "wl-ink" : "wl-weight"}>{fmt(pv, 3)}<small>Product</small></span>
      </div>
      <p className="w-note">Contributes <b>{fmt(pv, 3)}</b> toward the full dot product of <b>{fmt(m.dot, 2)}</b>. Value never enters this sum.</p>
    </div>
    <div className="wl-products">
      <div className="w-note"><span>Query</span><span>× Key</span><span>Product</span></div>
      {topShown.map(({ i, v }) => <button key={i} type="button" className={i === compIdx ? "wl-prod-btn is-on" : "wl-prod-btn"} aria-pressed={i === compIdx} title={`Component c${i}`} onClick={() => setCompState({ key: scope, idx: i })}>
        <span>c{i} · {fmt(m.query[i])}</span><span className="wl-key">× {fmt(m.key[i])}</span>
        <i className={v < 0 ? "wl-neg" : ""} style={{ width: Math.abs(v) / barMax * 100 + "%" }} />
        <b>{fmt(v)}</b>
      </button>)}
      {n > 3 && <div><span>Next {n - 3} together</span><b>{fmt(sum(order.slice(3, n).map(x => x.v)))}</b></div>}
    </div>
    <Equation><Term value={fmt(running, 1)} label={`Sum of ${n} of ${order.length} products`} /></Equation>
    <p className="wl-sum-line">{topShown.map((x, i) => i ? signed(x.v) : fmt(x.v)).join("")}{n > 3 ? signed(sum(order.slice(3, n).map(x => x.v))) : ""} ≈ <b>{fmt(running, 1)}</b></p>
    <Slider label="Add one pair at a time" value={n} min={1} max={order.length} onChange={(v) => setLimitState({ key: scope, n: v })} />
  </>;
}

function Reach({ W }: Props) {
  const more = moreFor(W), match = matchFor(W);
  const qSize = more?.reach.size ?? 0;
  const reachVal = more?.reach.keys[W.sel]?.[0] ?? 0;
  return <>
    <QkvContext W={W} role={`Projection · ${posRole(W, "post")}`} showSel tone="post" />
    <WordPicker W={W} label="Measure the label on" />
    {more && match ? <>
      <ReachPicture W={W} />
      <Equation>
        <Term value={fmt(reachVal)} label="Reach (along Q)" tone="wl-key" /> ×
        <Term value={fmt(qSize, 1)} label="Question size (‖Q‖)" /> ≈
        <Term value={fmt(match.dot, 1)} label="Dot product" />
      </Equation>
      <p className="w-note">What the 3D view omits: only height along the question axis is exact. The remaining {Math.max(0, (W.ins?.dims.head_dim ?? 1) - 1)} perpendicular dimensions are compressed into two sideways axes, and Value is excluded.</p>
    </> : waiting}
  </>;
}

function softmax(d: InsideData, raw = false) {
  return softmaxByScore(d.query.keys, raw);
}

const MASK_SYMBOL: Record<MaskCellKind, string> = {
  open: "",
  "open-zero": "0",
  later: "×",
  hidden: "⊘",
  window: "↔",
  ahead: "›",
};

const MASK_TEXT: Record<MaskCellKind, string> = {
  open: "allowed",
  "open-zero": "allowed (measured 0% share)",
  later: "blocked — comes later in the text",
  hidden: "blocked — hidden by an edit",
  window: "blocked — outside sliding window",
  ahead: "blocked — place number is ahead",
};

function Scores({ W }: Props) {
  const [mode, set] = useState<"both" | "scaled" | "raw">("both");
  const d = W.ins, best = W.best;
  if (!d || !best) return waiting;
  const keys = d.query.keys;
  const scaled = standard(d);
  const softRaw = softmaxByScore(keys, true);
  const softScaled = softmaxByScore(keys, false);
  const activeSoft = mode === "raw" ? softRaw : softScaled;
  const edited = !d.checks.attention;
  const scaleLabel = scaled ? `√${d.dims.head_dim}` : "Scale";
  const stats = scoreScaleStats(keys, W.rows.map(r => r.i), mode === "raw");
  const hasPartial = W.rows.length < W.T;

  return <>
    <div className="wl-ctx">
      <span className="wl-chip">Axis: <b>signed score</b> (separate from %)</span>
      {edited && <span className="wl-chip wl-chip-warn">Edited · recorded shares differ from softmax</span>}
      {hasPartial && <span className="wl-chip">Showing <b>{W.rows.length} of {W.T}</b> tokens</span>}
    </div>
    <Switch label="Scale the sums" value={mode} onChange={set} options={[
      { value: "both", label: "Compare both" },
      { value: "scaled", label: scaled ? "Divide" : "Model scale" },
      { value: "raw", label: "Without scaling" },
    ]} />
    <Equation>
      <Term value={fmt(best.dot, 1)} label={`Raw dot (${place(W, best.i)})`} />
      {mode !== "raw" && <>
        {scaled ? "÷" : "×"}
        <Term value={fmt(scaled ? divisor(d) : d.query.scale, 4)} label={scaleLabel} /> ≈
        <Term value={fmt(best.score)} label="Scaled score" />
      </>}
      <Term
        value={activeSoft.allBlocked ? "—" : pct(activeSoft.shares[best.i])}
        label={mode === "raw" ? "Softmax (raw dot)" : "Softmax by score"}
        tone="wl-key"
      />
      {edited && <Term value={pct(best.w)} label="Used after edit" tone="wl-value" />}
    </Equation>
    <Scores3D W={W} mode={mode} />
    <section className="wl-sep-shares" aria-label="Resulting softmax shares (separate 0% to 100% axis)">
      <div className="wl-sep-head">
        <span><b>Separate axis · Softmax share (0% to 100%)</b> {mode === "raw" ? "from unscaled dots" : "from scaled scores"}</span>
        <span className="w-note">{mode === "both" ? `Unscaled top share: ${softRaw.allBlocked ? "—" : pct(softRaw.shares[best.i])}` : "Not mixed with signed score axis"}</span>
      </div>
      {activeSoft.allBlocked ? (
        <p className="w-note" role="status">Every token is blocked, so no softmax share can be assigned.</p>
      ) : (
        <div className="wl-bars">
          {W.rows.map(({ i, label }) => {
            const k = keys[i];
            const share = activeSoft.shares[i] ?? 0;
            const isBest = i === best.i;
            const dup = W.j.flow.tokens.some(t => t.i !== i && t.text === W.j.flow.tokens[i].text);
            return <div key={i} className={"wl-row" + (isBest ? " wl-hot" : "")}>
              <span><small>{i + 1}</small> <bdi>{label}{dup ? ` #${i + 1}` : ""}</bdi></span>
              <span className="wl-track">
                {!k.allowed ? (
                  <>
                    <span className="wl-blocked-track" title="Blocked — excluded before softmax" aria-label="Blocked" />
                    <b className="wl-muted-val">blocked</b>
                  </>
                ) : (
                  <>
                    <span><i style={{ width: `${Math.min(100, share * 100)}%` }} /></span>
                    <b>{pct(share)}</b>
                  </>
                )}
              </span>
            </div>;
          })}
        </div>
      )}
      <p className="w-note wl-scale">
        <span>0% to 100% proportion scale{hasPartial ? ` · Showing ${W.rows.length} of ${W.T} tokens (not re-normalized)` : ""}.</span>
        {stats.blockedShown > 0 && <span>Blocked tokens are marked instead of 0%.</span>}
        {edited && <span>Recorded shares after edits are shown on the Shares step.</span>}
      </p>
    </section>
  </>;
}

function Mask({ W }: Props) {
  const scope = flowScopeKey(W, false);
  const [choiceState, setChoiceState] = useState<{ key: string; i: number } | null>(null);
  if (!W.ins) return waiting;
  const { mask, query } = W.ins, rows = W.rows;
  const choice = choiceState?.key === scope ? choiceState.i : null;
  const chosen = rows.find(r => r.i === choice) ?? rows.find(r => r.i === W.pos) ?? rows[0];
  if (!chosen) return waiting;
  const at = (n: number) => query.keys[n]?.position ?? n;
  const summary = maskRowSummary(mask, chosen.i, W.T, at, W.pos, query.keys);
  const hasHidden = mask.hidden.length > 0;
  const hasWindow = Boolean(mask.window);
  const hasAhead = summary.byReason.ahead > 0 || rows.some(r => rows.some(c => maskCellState(mask, r.i, c.i, at) === "ahead"));
  const reasonParts: string[] = [];
  if (summary.byReason.later > 0) reasonParts.push(`${summary.byReason.later} later`);
  if (summary.byReason.hidden > 0) reasonParts.push(`${summary.byReason.hidden} hidden`);
  if (summary.byReason.window > 0) reasonParts.push(`${summary.byReason.window} outside window`);
  if (summary.byReason.ahead > 0) reasonParts.push(`${summary.byReason.ahead} place ahead`);
  const isMeasuredRow = chosen.i === W.pos;

  return <>
    <div className="wl-ctx">
      <span className="wl-chip">{mask.causal ? "Causal mask on" : "Causal mask off"}</span>
      {hasWindow && <span className="wl-chip">Window: <b>{mask.window}</b></span>}
      {hasHidden && <span className="wl-chip wl-chip-warn">Hidden: <b>{mask.hidden.length}</b></span>}
      {rows.length < W.T && <span className="wl-chip">Showing <b>{rows.length} of {W.T}</b> tokens</span>}
    </div>
    <p className="wl-caption">Pick a row. Filled squares are allowed; patterned symbols are blocked (never treated as measured zeros).</p>
    <ul className="wl-mask-legend" aria-label="Mask cell key">
      <li><i className="wl-cell wl-open" aria-hidden="true" />Allowed</li>
      <li><i className="wl-cell wl-open-zero" aria-hidden="true">0</i>Allowed, measured 0%</li>
      <li><i className="wl-cell wl-blocked-later" aria-hidden="true">×</i>Blocked: later</li>
      {hasHidden && <li><i className="wl-cell wl-blocked-hidden" aria-hidden="true">⊘</i>Blocked: hidden</li>}
      {hasWindow && <li><i className="wl-cell wl-blocked-window" aria-hidden="true">↔</i>Blocked: window</li>}
      {hasAhead && <li><i className="wl-cell wl-blocked-ahead" aria-hidden="true">›</i>Blocked: ahead</li>}
    </ul>
    <div className="wl-grid-scroll">
      <div className="wl-grid wl-mask-grid" role="group" aria-label="Attention eligibility matrix">
        <div className="w-note"><span>Token</span>{rows.map(r => <small key={r.i} title={place(W, r.i)}>{r.i + 1}</small>)}</div>
        {rows.map(({ i, label }) => <button key={i} type="button" aria-pressed={i === chosen.i} onClick={() => setChoiceState({ key: scope, i })}>
          <span title={place(W, i)}><small>{i + 1}</small> <bdi>{label}</bdi></span>
          {rows.map(r => {
            const state = maskCellState(mask, i, r.i, at, W.pos, query.keys);
            const cls = state === "open" ? "wl-open" : state === "open-zero" ? "wl-open-zero" : `wl-blocked wl-blocked-${state}`;
            return <i key={r.i} className={`wl-cell ${cls}`} title={`${place(W, i)} → ${place(W, r.i)}: ${MASK_TEXT[state]}`} aria-hidden="true">{MASK_SYMBOL[state]}</i>;
          })}
        </button>)}
      </div>
    </div>
    <p className="wl-mask-summary" aria-live="polite">
      {place(W, chosen.i)} can see <b>{summary.allowed} of {summary.total}</b> tokens
      {summary.blocked > 0 ? <> ({summary.blocked} blocked: {reasonParts.join(", ")})</> : " (none blocked)"}.
      {isMeasuredRow && summary.measuredZeroCount !== null && (
        summary.measuredZeroCount > 0
          ? <> Among the allowed tokens, <b>{summary.measuredZeroCount}</b> measured 0% attention share.</>
          : <> None of the allowed tokens measured an exact 0% share.</>
      )}
    </p>
    {!isMeasuredRow && <p className="w-note">Measured attention shares (and exact 0% entries) are only recorded for the asking token, {place(W, W.pos)}. Other rows show eligibility only.</p>}
    {rows.length < W.T && <p className="w-note">Grid displays {rows.length} of {W.T} tokens; counts above cover all {W.T} tokens.</p>}
  </>;
}

/** The gap between the two highest scores, and what softmax makes of it. */
function ShareGap({ W }: Props) {
  if (!W.ins) return null;
  const [top, next] = shareExamples(W.ins.query.keys, [], 2).rows;
  if (!next?.allowed || !next.lower) return null;
  return <>Here {place(W, next.i)} scores {fmt(next.lower)} below {place(W, top.i)}. Softmax gives {place(W, top.i)} <b>{next.less! < 1000 ? fmt(next.less!, next.less! < 10 ? 2 : 0) : "over 1,000"} times</b> the share of {place(W, next.i)}{!W.ins.checks.attention && ", before the edit"}.</>;
}
const SHARE_TONES = ["is-top", "is-second", "is-third"];

/** Every token's share laid end to end, so a share is always seen as a part of the whole. */
function WholeBar({ title, parts, rest, restLabel }: { title: string; parts: { i: number; w: number }[]; rest: number; restLabel: string }) {
  return <div className="wl-whole">
    <div className="wl-whole-head"><span>{title}</span>{restLabel && <span><i aria-hidden="true" /> {restLabel}: {pct(rest)}</span>}</div>
    <div className="wl-whole-bar" aria-hidden="true">
      {parts.map(({ i, w }, n) => <i key={i} className={SHARE_TONES[n]} style={{ width: `${w * 100}%` }} />)}
    </div>
  </div>;
}

function Shares({ W }: Props) {
  if (!W.ins || !W.best) return waiting;
  const d = W.ins, keys = d.query.keys;
  const edited = !d.checks.attention;
  const editNotes = d.query.edits.filter(e => e.where === "scores" || e.where === "shares");
  const pick = [...W.picks].filter(i => keys[i]?.allowed).sort((a, b) => keys[b].score - keys[a].score)[0];
  const { rows, others, span, allBlocked, allowedCount } = shareExamples(keys, [W.best.i, W.sel, pick]);
  const used = subsetShareSummary(keys.map(k => k.w), rows.map(r => r.i));
  // Edited shares can be negative or miss 100%. They fill a bar only when they are parts of one whole.
  const usedFits = used.sumsToOne && keys.every(k => k.w >= 0);
  const restLabel = others.count ? `${others.count} other${others.count === 1 ? "" : "s"}${others.blocked ? `, ${others.blocked} blocked` : ""}` : "";
  const role = (i: number) => W.picks.includes(i) ? " · your pick" : i === W.sel && i !== W.best!.i ? " · compared" : "";

  const whole = `${keys.length === 1 ? "1 token" : `all ${keys.length} tokens`} = 100% of attention`;

  return <>
    <section className={"wl-compare" + (edited ? " is-edited" : "")} aria-label="Scores and the attention shares they give">
      {edited && <div className="wl-ctx"><span className="wl-chip wl-chip-warn">Edited · {editNotes.length ? editNotes.map(e => e.type).join(", ") : "differs from softmax"}</span></div>}
      <div className="wl-compare-head" aria-hidden="true"><span>Token</span><span>Score <small>1 tick = 1 point</small></span>{!edited && <span>Attention share</span>}</div>
      <ul>
        {rows.map((r, n) => {
          const share = (label: string, w: number, blocked: boolean) => <span className="wl-share-bar">
            <span className={edited ? undefined : "w-sr"}>{label} </span>
            <span className={blocked ? "wl-blocked-track" : "wl-pair-track"} aria-hidden="true">
              {!blocked && <i className={SHARE_TONES[n]} style={{ width: `${Math.min(100, Math.max(0, w * 100))}%`, minWidth: w > 0 ? 2 : 0 }} />}
            </span>
            <b>{blocked ? "blocked" : pct(w)}</b>
          </span>;
          return <li key={r.i}>
            <span className="wl-pair-name"><bdi>{W.name(r.i)}</bdi><small>#{r.i + 1}{role(r.i)}</small></span>
            <span className="wl-score">
              <span className={r.allowed ? "wl-score-track" : "wl-blocked-track"} aria-hidden="true" style={{ "--step": `${100 / span}%` } as CSSProperties}>
                {r.allowed && <em className={SHARE_TONES[n]} style={{ right: `${r.lower! / span * 100}%` }} />}
              </span>
              <b><span className="w-sr">Score </span>{r.allowed ? fmt(r.score) : "blocked"}</b>
            </span>
            <span className="wl-share">
              {edited ? <>{share("Share by score", r.byScore, !r.allowed)}{share("Share used", r.used, !r.allowed && r.used === 0)}</>
                : share("Attention share", r.used, !r.allowed && r.used === 0)}
            </span>
          </li>;
        })}
      </ul>
      {allBlocked ? <p className="w-note" role="status">Every token is blocked, so the scores give no shares.</p> : <>
        <p className="wl-caption">{allowedCount > 1 ? edited ? "By score, a higher score takes a larger part of 100%." : "A higher score takes a larger part of 100%."
          : "Only one token is available, so it gets all 100%."}</p>
        <WholeBar title={(edited ? "By score, " : "") + whole} restLabel={restLabel} rest={others.byScore}
          parts={rows.map(r => ({ i: r.i, w: r.byScore }))} />
      </>}
      {edited && (usedFits
        ? <WholeBar title={"Used after the edit, " + whole} restLabel={restLabel} rest={others.used} parts={rows.map(r => ({ i: r.i, w: r.used }))} />
        : used.sumsToOne ? <p className="w-note">The edit left a used share below 0%, so the used shares are not parts of one whole.</p>
        : <p className="w-note">Used shares add up to <b>{pct(used.totalSum)}</b> after the edit, so they are not parts of one whole.</p>)}
      {keys.length > 1 && <WordPicker W={W} />}
    </section>
    <Shares3D W={W} />
  </>;
}

function Take({ W }: Props) {
  const scope = flowScopeKey(W, false);
  const [entryState, setEntryState] = useState<{ key: string; n: number } | null>(null);
  if (!W.ins || !W.more) return waiting;
  const { query: q } = W.ins, m = W.match;
  const strongest = q.mixed.length ? q.mixed.reduce((bestI, v, i) => Math.abs(v) > Math.abs(q.mixed[bestI]) ? i : bestI, 0) : 0;
  const entry = entryState?.key === scope ? entryState.n : null;
  const n = entry !== null && entry < q.mixed.length ? entry : strongest;
  const inTopArrows = W.more.arrows.tokens.includes(W.sel);
  const resultEdits = q.edits.filter(e => e.where === "result");
  return <>
    <div className="wl-ctx">
      <span className="wl-chip">Total ‖mixed‖: <b>{fmt(q.mixed_norm)}</b></span>
      {!W.ins.checks.mix && <span className="wl-chip wl-chip-warn">Edited output: <b>{fmt(q.used_norm)}</b></span>}
      {W.T === 1 && <span className="wl-chip">Single token (100% self)</span>}
    </div>
    <TakePicture W={W} />
    <WordPicker W={W} label="Take from" />
    {!inTopArrows && q.blend.rest_n > 0 && (
      <p className="w-note">{place(W, W.sel)} is grouped inside “other {q.blend.rest_n}” in the 3D arrows (combined share {pct(q.blend.rest_w)}).</p>
    )}
    {m && q.mixed.length ? <>
      <Equation>
        <Term value={pct(m.w)} label={`Share (${place(W, W.sel)})`} tone="wl-key" /> ×
        <Term value={fmt(m.value[n])} label={`Offer v[${n}]`} tone="wl-value" /> ≈
        <Term value={fmt(m.w * m.value[n])} label="Its part" tone="wl-value" />
      </Equation>
      <p className="wl-caption">Adding the rest gives <b>{fmt(m.w * m.value[n], 3)}{signed(q.mixed[n] - m.w * m.value[n])} ≈ {fmt(q.mixed[n], 3)}</b> (entry {n + 1} of {q.mixed.length}).</p>
      <Slider label="Entry in the answer" min={1} max={q.mixed.length} value={n + 1} onChange={v => setEntryState({ key: scope, n: v - 1 })} />
    </> : waiting}
    {!W.ins.checks.mix && (
      <p className="w-note">
        An edit ({resultEdits.length ? resultEdits.map(e => e.type).join(", ") : "result intervention"}) changes this mixture from size <b>{fmt(q.mixed_norm)}</b> to <b>{fmt(q.used_norm)}</b> before it goes on.
      </p>
    )}
  </>;
}

function Heads({ W }: Props) {
  const scope = `${W.ins?.slot ?? W.opened.slot}:${W.ins?.head ?? W.opened.head}:${W.pos}:${W.T}`;
  const [choiceState, setChoiceState] = useState<{ key: string; head: number } | null>(null);
  if (!W.ins) return waiting;
  const d = W.ins;
  const choice = choiceState?.key === scope ? choiceState.head : null;
  const rowIndices = W.rows.map(r => r.i);
  const matrix = buildHeadsMatrix(d.heads, d.heads_rows, W.T, rowIndices);
  const h = d.heads.find(x => x.head === choice) ?? d.heads.find(x => x.head === d.head) ?? d.heads[0];
  if (!h) return <p className="w-note" role="status">Head summary data is unavailable for this layer.</p>;
  const hm = matrix.rows.find(x => x.head === h.head);
  const isFollowing = h.head === d.head;
  const kvGroup = d.heads.filter(x => x.kv_head === h.kv_head).length;
  const setPreview = (head: number) => setChoiceState({ key: scope, head });

  return <>
    <div className="wl-ctx">
      <span className="wl-chip">Following: <b>head {d.head}</b></span>
      {matrix.quantized && <span className="wl-chip">Grid: <b>approx. 8-bit</b></span>}
      {matrix.isPartial && <span className="wl-chip">Showing <b>{W.rows.length} of {W.T}</b> tokens · not re-normalized</span>}
      {!matrix.hasDecoded && <span className="wl-chip wl-chip-warn">Decoded grid missing</span>}
    </div>
    {!matrix.singleHead && (
      <div className="wl-head-pick" role="group" aria-label="Preview a head (does not change walkthrough until Follow)">
        <span className="w-note">Head</span>
        {d.heads.map(({ head }) => (
          <button
            key={head}
            type="button"
            className={head === d.head ? "is-following" : ""}
            aria-pressed={h.head === head}
            aria-label={`Preview head ${head}${head === d.head ? " (currently followed)" : ""}`}
            onClick={() => setPreview(head)}
          >
            {head}
          </button>
        ))}
      </div>
    )}
    <p className="wl-head-result" aria-live="polite">
      Head <b>{h.head}</b> looks most at <b>{place(W, h.top.i)}</b> — <b>{pct(h.top.w)}</b>
      <span className="w-note"> (exact summary across all {W.T} tokens{hm?.winnerOutsideRows ? "; outside the displayed subset" : ""}{kvGroup > 1 ? `; shares K/V group ${h.kv_head}` : ""}).</span>
    </p>
    <Heads3D W={W} matrix={matrix} previewHead={h.head} followedHead={d.head} onPreviewHead={setPreview} />
    <div className="wl-head-actions">
      {matrix.singleHead ? (
        <span className="w-note">This layer has a single head (head {h.head}).</span>
      ) : isFollowing ? (
        <span className="w-note">Following head {h.head} · Preview any other head without changing the walkthrough.</span>
      ) : (
        <>
          <button type="button" className="w-button" disabled={W.j.locked} onClick={() => W.openLayer(d.slot, h.head)}>
            Follow head {h.head} instead
          </button>
          <span className="w-note">Previewing only — walkthrough is still on head {d.head}.</span>
        </>
      )}
    </div>
    <details className="wl-heat-fold" open>
      <summary>Accessible heatmap ({W.rows.length} of {W.T} tokens · {matrix.quantized ? "approx. shares" : "shares"})</summary>
      {!matrix.hasDecoded && <p className="w-note" role="status">Per-token decoded attention shares (ins.heads_rows) are unavailable. Missing cells are marked — rather than 0%. Exact winners remain from ins.heads.</p>}
      <div className="wl-grid-scroll">
        <div className="wl-grid wl-heads" role="group" aria-label="Attention share heatmap by head and token">
          <div className="w-note"><span>Head</span>{W.rows.map(r => <small key={r.i} title={place(W, r.i)}>{r.i + 1}</small>)}<span>Top token (exact)</span></div>
          {matrix.rows.map((hr) => (
            <button
              key={hr.head}
              type="button"
              className={hr.head === d.head ? "is-following" : ""}
              aria-pressed={h.head === hr.head}
              onClick={() => setPreview(hr.head)}
            >
              <span>{hr.head}{hr.head === d.head ? "·" : ""}</span>
              {hr.values.map((w, ci) => {
                const r = W.rows[ci];
                if (w === null) {
                  return <i key={r.i} className="wl-heat-missing" title={`${place(W, r.i)} · missing data`} aria-hidden="true">—</i>;
                }
                return (
                  <i
                    key={r.i}
                    className={w === 0 ? "wl-heat-zero" : ""}
                    title={`${place(W, r.i)} · ${matrix.quantized ? "approx. " : ""}${pct(w)}`}
                    style={w > 0 ? { background: `color-mix(in srgb, var(--fi-blue) ${Math.round(100 * Math.sqrt(Math.max(0, Math.min(1, w))))}%, var(--fi-fill))` } : undefined}
                    aria-hidden="true"
                  />
                );
              })}
              <span title={`Exact winner across all ${W.T} tokens: ${place(W, hr.top.i)} (${pct(hr.top.w)})`}>
                {hr.winnerOutsideRows ? "↗ " : ""}{place(W, hr.top.i)} {pct(hr.top.w)}
              </span>
            </button>
          ))}
        </div>
      </div>
      <p className="w-note">
        Brighter squares show larger {matrix.quantized ? "approximate (8-bit quantized) " : ""}shares.
        {matrix.rows.some(hr => hr.winnerOutsideRows) && " ↗ marks heads whose exact winner lies outside the displayed subset."}
        {matrix.isPartial && ` Showing ${W.rows.length} of ${W.T} tokens (not re-normalized).`}
      </p>
    </details>
  </>;
}

function Join({ W }: Props) {
  const scope = `${W.ins?.slot ?? W.opened.slot}:${W.ins?.head ?? W.opened.head}:${W.pos}:${W.T}`;
  const [focusState, setFocusState] = useState<{ key: string; head: number } | null>(null);
  if (!W.ins) return waiting;
  const { output: o, dims, head, checks } = W.ins;
  const focus = focusState?.key === scope ? focusState.head : null;
  const selected = focus !== null && focus < dims.heads ? focus : head;
  const setHead = (h: number) => setFocusState({ key: scope, head: h });
  const parts = o.parts && o.parts.length === dims.heads ? o.parts : null;
  const part = parts?.find(p => p.head === selected) ?? parts?.[selected] ?? null;
  const subLen = o.joined[0]?.length ?? 0;
  const isJoinedPooled = subLen > 0 && subLen < dims.head_dim;
  const isStripPooled = o.strip.length > 0 && o.strip.length < W.dim;
  const towardSum = parts ? sum(parts.map(p => p.toward)) : null;
  const hasBias = o.bias_norm !== null && o.bias_norm > 0;
  const maxToward = parts ? peak(parts.map(p => p.toward)) : 1;
  const maxJoined = peak(o.joined_norms);

  return <>
    <div className="wl-ctx">
      <span className="wl-chip">{dims.heads} × {dims.head_dim} = <b>{dims.heads * dims.head_dim}</b> → <b>{W.dim}</b></span>
      <span className="wl-chip">{isJoinedPooled ? `Joined: ${subLen}-bin avg/head` : `Joined: exact`}</span>
      <span className="wl-chip">{isStripPooled ? `Update: ${o.strip.length}-bin avg` : `Update: exact`}</span>
      {hasBias && <span className="wl-chip">Bias ‖b‖: <b>{fmt(o.bias_norm!, 3)}</b></span>}
      {checks.heads_sum === false && <span className="wl-chip wl-chip-warn" role="status">Edited · table sum ≠ update</span>}
      {checks.heads_sum === null && <span className="wl-chip wl-chip-warn" role="status">Per-head table breakdown unavailable</span>}
    </div>

    <HeadJoin3D
      joined={o.joined}
      joinedNorms={o.joined_norms}
      parts={parts}
      outputStrip={o.strip}
      outputNorm={o.norm}
      biasNorm={o.bias_norm}
      headsSumOk={checks.heads_sum}
      headDim={dims.head_dim}
      dim={W.dim}
      selectedHead={selected}
      onSelectHead={setHead}
      tokenName={W.me}
    />

    <div className="w-join-heads" role="group" aria-label="Inspect each head contribution">
      <div className="w-join-heads-head">
        <span><b>{parts && checks.heads_sum ? "Push along finished update" : parts ? "Post-table part size" : "Pre-table head output size"}</b> ({dims.heads} {dims.heads === 1 ? "head" : "heads"})</span>
        <span className="w-note">
          {parts && checks.heads_sum && towardSum !== null
            ? `Sum ${fmt(towardSum, 3)}${hasBias ? " + bias" : ""} vs ‖update‖ ${fmt(o.norm, 3)}`
            : `‖Full update‖ ${fmt(o.norm, 3)}`}
        </span>
      </div>
      {o.joined.map((_, h) => {
        const p = parts?.find(x => x.head === h);
        const signedMode = Boolean(p && checks.heads_sum);
        const raw = signedMode ? p!.toward : p ? p.norm : o.joined_norms[h] ?? 0;
        const maxVal = signedMode ? maxToward : p ? peak(parts!.map(x => x.norm)) : maxJoined;
        const extent = Math.min(1, Math.abs(raw) / maxVal) * (signedMode ? 50 : 100);
        const isNeg = signedMode && raw < 0;
        return <button
          key={h}
          type="button"
          className="w-join-row"
          aria-pressed={h === selected}
          onClick={() => setHead(h)}
        >
          <span>Head {h}{h === head ? "·" : ""}</span>
          <span className={`w-join-track${signedMode ? " is-signed" : ""}`} aria-hidden="true">
            <i
              className={isNeg ? "is-neg" : ""}
              style={{
                width: `${extent}%`,
                marginLeft: `${signedMode ? 50 - (isNeg ? extent : 0) : 0}%`,
              }}
            />
          </span>
          <span>{signedMode ? `${raw >= 0 ? "+" : ""}${fmt(raw, 2)}` : fmt(raw, 2)}</span>
        </button>;
      })}
    </div>

    <p className="wl-caption" aria-live="polite">
      Head <b>{selected}</b> hands in a list of size <b>{fmt(o.joined_norms[selected])}</b>.
      {part ? <> After the table its part has size <b>{fmt(part.norm)}</b>{checks.heads_sum ? <>, pushing <b>{part.toward >= 0 ? "+" : ""}{fmt(part.toward)}</b> along the update</> : " (edited run: table sum does not match the recorded update)"}.</> : " Per-head post-table contributions are unavailable here."}
    </p>
  </>;
}

function Add({ W }: Props) {
  const scope = `${W.ins?.slot ?? W.opened.slot}:${W.ins?.head ?? W.opened.head}:${W.pos}:${W.T}`;
  const [idxState, setIdxState] = useState<{ key: string; n: number } | null>(null);
  if (!W.ins) return waiting;
  const { pre, attn, mid, sample } = W.ins.stream;
  const triples = sample.map(([b, u, a]) => [b, u, a] as [number, number, number]);
  const n = idxState?.key === scope && idxState.n < triples.length ? idxState.n : 0;
  return <>
    <p className="wl-lead">The notes of {W.me}</p>
    <ResidualAddition
      label={`First residual addition for ${W.me} (attention update)`}
      before={{ label: "Before", strip: pre.strip, norm: pre.norm, top: pre.top }}
      update={{ label: "Update", strip: attn.strip, norm: attn.norm, cos: attn.cos, angle_deg: attn.angle_deg }}
      after={{ label: "After", strip: mid.strip, norm: mid.norm, top: mid.top }}
      sample={triples}
      dim={W.dim}
      tokenName={W.me}
      selectedSample={n}
      onSelectSample={idx => setIdxState({ key: scope, n: idx })}
      editNote={!W.ins.checks.mix ? "An intervention edited the attention output before or during this addition." : undefined}
    >
      <div className="wl-guesses">{[pre, mid].map(({ top: [g] }, i) => g && <div key={i}><small>Best guess {i ? "after" : "before"}</small>
        <b>{quotedWord(g.text)}</b> {pct(g.p)}</div>)}</div>
    </ResidualAddition>
  </>;
}

export const views: Views = {
  level: {
    term: W => W.j.model.norm,
    lead: true,
    fold: "Why level the lists first?",
    head: () => ["First, level the volume.", "Big numbers can drown out small ones."],
    why: W => {
      const sizes = W.more?.levels.before;
      return <>A token with big notes could win a comparison just by being loud. {sizes && Math.min(...sizes) > 0 && Math.max(...sizes) / Math.min(...sizes) >= 2 &&
        <>Here the largest list is {spread(sizes)} the size of the smallest.</>}</>;
    },
    what: W => W.ins && <>{W.j.model.norm} {W.j.model.norm === "LayerNorm" && "subtracts each list’s average, then "}brings each list to a common scale. Learned settings adjust each number. For {W.me}, the size goes from <b>{fmt(W.ins.norm1.before, 1)} to {fmt(W.ins.norm1.after, 1)}</b>.{W.T > 1 && W.more && !W.more.empty && <> Across all {W.T} tokens, sizes run from {size(Math.min(...W.more.levels.before))} to {size(Math.max(...W.more.levels.before))} before, and from {size(Math.min(...W.more.levels.after))} to {size(Math.max(...W.more.levels.after))} after.</>}</>,
    next: W => W.has.several ? `How much should ${W.me} take from each token?` : `How can ${W.me} say what it needs?`,
    value: W => W.ins && fmt(W.ins.norm1.after, 1),
    picture: Level,
    exact: W => <NormMath W={W} />,
  },
  equal: {
    term: () => "Equal shares",
    head: () => ["First idea. Take a little of everything.", "The important bits get lost."],
    why: W => <>How much should {W.me} take from each token? The simplest rule is to split attention evenly, <b>{equal(W.T)} each</b>.</>,
    what: W => {
      const other = W.rows.find(r => r.i !== W.best?.i && r.name.toLowerCase() === "“the”") ??
        W.rows.find(r => r.i !== W.best?.i && r.name !== W.bestName);
      return <>{other ? <>Then {other.name} counts as much as {W.bestName}.</> : "Then every place counts the same."} Even if one token holds the clue, it gets no extra say.</>;
    },
    next: W => `What about tokens most like ${W.me}?`,
    value: W => equal(W.T),
    picture: ({ W }) => <>
      <QkvContext W={W} role="Hypothetical baseline · not used by model" tone="hyp" />
      <Equation><Term value="100%" label="Attention" /> ÷ <Term value={W.T} label="Tokens" /> ≈ <Term value={equal(W.T)} label="Each (hypothetical)" /></Equation>
      <Bars W={W} title="Hypothetical equal share" values={Array(W.T).fill(1 / W.T)} format={() => equal(W.T)}
        highlight={W.best?.i} scaleNote={`Hypothetical rule: every token gets ${equal(W.T)} even though head ${W.opened.head} focuses on ${W.bestName}.`} />
    </>,
    exact: W => <>Share = 1 ÷ number of tokens. Here 1 ÷ {W.T} ≈ {fine(1 / W.T)} per token, including {W.me} itself.</>,
  },
  alike: {
    term: () => "Likeness",
    head: W => ["Second idea. Look for a match.", W.twin !== null && W.name(W.twin) === W.me ? `It finds another ${W.me}.` : "Is similar always useful?"],
    why: W => <>Instead of treating every token alike, {W.me} could look for notes that point the same way as its own.</>,
    what: W => W.more && W.twin !== null && W.best && <>
      The closest other token is <b>{place(W, W.twin)}, {pct(W.more.alike[W.twin])} alike</b>. {W.best.i === W.twin
        ? "This time it is also the head’s choice. That won’t always work."
        : <>The head looks most at {W.best.i === W.pos ? "itself" : W.bestName} ({pct(W.more.alike[W.best.i])} alike).</>} What a token is and what it needs can be different.
    </>,
    next: () => "How can it say what it needs?",
    value: W => W.more && W.twin !== null ? pct(W.more.alike[W.twin]) : null,
    picture: ({ W }) => W.more && W.twin !== null ? <>
      <QkvContext W={W} role="Hypothetical comparison · likeness ≠ share" tone="hyp" />
      <Equation><Term value={place(W, W.twin)} tone="wl-ink" label="Closest by likeness" />
        <Term value={W.bestName} tone="wl-key" label={`Head ${W.opened.head}’s real focus`} /></Equation>
      <ul className="wl-mini-legend" aria-label="Bar highlights">
        <li><i className="is-ink" aria-hidden="true" />Closest other token (hypothetical match)</li>
        <li><i className="is-blue" aria-hidden="true" />Head {W.opened.head}’s real top focus</li>
      </ul>
      <Bars W={W} title={`Hypothetical likeness to ${W.me}`} values={W.more.alike} format={pct} highlight={W.best?.i} twin={W.twin} scale={1}
        scaleNote="Cosine similarity from −1 (opposite) to +1 (same direction). Not an attention share." />
    </> : waiting,
    exact: W => W.more && W.twin !== null && <>
      <p>Cosine similarity = sum of matching entries multiplied in pairs, divided by the two list sizes multiplied together.</p>
      <p>For {place(W, W.twin)} and {place(W, W.pos)} the result is {fine(W.more.alike[W.twin])}. The scale runs from −1 (opposite) to 1 (same direction). This is a comparison, not a share.</p>
    </>,
  },
  query: {
    term: () => "Query",
    head: () => ["Write down a question.", "That’s the query."],
    why: W => <>The notes describe {W.me}. To look for something different, it needs a way to say “here’s what would help me next.”</>,
    what: W => W.more && <>A learned table turns those notes into a question made of <b>{W.more.query.length} numbers</b>. We can’t read it as words, but we can see where it leads. Head {W.opened.head} looks most at {W.best?.i === W.pos ? "the token itself" : W.bestName}.</>,
    next: () => "A question to whom?",
    value: W => W.more && W.me,
    picture: Query,
    exact: W => W.more && <>
      <p>Query = question table × {W.has.norm ? "levelled " : ""}notes{W.ins?.biases?.includes("q") && " + offset"}. This head uses {W.more.query.length} rows of {W.dim} learned numbers.</p>
      <p>The question starts with {sample(W.more.query)} The bars for the notes show averages of groups of entries.</p>
    </>,
  },
  key: {
    term: () => "Key",
    head: () => ["Each token needs a label.", "That’s the key."],
    why: W => <>How could {W.me} find a useful token? Give each one a label saying “here’s what I can help with.” The question can then be compared with every label.</>,
    what: W => W.more && <>{W.has.several ? `All ${W.T} tokens make labels, even ${W.me}.` : `${W.me} makes a label of its own.`} A different table writes it in <b>{W.more.query.length} numbers</b>, just enough to line up with the question.</>,
    next: () => "Once found, what does a token give?",
    value: W => W.match && W.name(W.sel),
    picture: Key,
    exact: W => W.ins && W.match && W.more && <>
      <p>Key = label table × {W.has.norm ? "levelled " : ""}notes{W.ins.biases?.includes("k") && " + offset"}. Each row reads {W.dim} numbers from the token being labelled.</p>
      <p>Question from {W.me} begins with {sample(W.more.query)}</p>
      <p>Label on {W.name(W.sel)} begins with {sample(original(W.match.key, W.ins, W.sel))}</p>
    </>,
  },
  value: {
    term: () => "Value",
    head: () => ["A label helps you find it.", "The value is what you take."],
    why: () => "You find a book by its spine. What you came to read is inside. A token needs a separate list for what it has to offer.",
    what: W => <>The <b>query</b> asks. The <b className="wl-key">key</b> helps decide how much to take. Only the <b className="wl-value">value</b> goes into the answer. {W.name(W.sel)} has {W.ins?.dims.head_dim} numbers to offer.</>,
    next: () => "Where do the three lists come from?",
    value: W => W.match && `size ${fmt(Math.hypot(...W.match.value))}`,
    picture: Value,
    exact: W => W.match && <>
      <p>Value = offer table × {W.has.norm ? "levelled " : ""}notes{W.ins?.biases?.includes("v") && " + offset"}. For {W.name(W.sel)} it begins with {sample(W.match.value)}</p>
      <p>Size = square root of the sum of the squares ≈ {fine(Math.hypot(...W.match.value))}.</p>
    </>,
  },
  tables: {
    term: () => "Learned tables",
    head: () => ["Three jobs, three tables.", "Watch one number being made."],
    why: () => "How can the same notes ask, label and offer? Each table reads them with different weights, numbers adjusted during training to improve guesses.",
    what: W => <>One row makes one number. Multiply each of the <b>{W.dim} notes</b> by the weight beside it, then add the products{W.ins?.biases?.includes("q") && " and the learned offset"}. Try a different row of the question table.</>,
    next: W => W.has.rope ? "Does it matter where a token stands?" : "Does the label fit the question?",
    value: W => W.more?.made ? fmt(W.more.made.total) : null,
    picture: Table,
    exact: W => {
      const m = W.more?.made;
      if (!m) return "Each entry is a sum of products. This table’s weights are unavailable.";
      const p = m.parts[0];
      return <>
        <p>Starting example, query entry {m.n} (counting from 0). Its largest product is {fine(p.x)} × {paren(p.w)} ≈ {fine(p.product)}.</p>
        <p>{[...m.parts.map(x => x.product), ...(m.rest_n ? [m.rest] : []), ...(m.bias ? [m.bias] : [])].map((v, i) => i ? signed(v) : fmt(v))} ≈ <b>{fine(m.total)}</b>. {m.rest_n > 0 && `The other ${m.rest_n} products are grouped as ${fmt(m.rest)}.`}</p>
      </>;
    },
  },
  position: {
    term: () => "Position (RoPE)",
    head: () => ["Order matters.", "Turn the question and label by place."],
    why: () => "“Dog bites man” and “man bites dog” use the same words. A comparison needs a way to tell how far one token stands from another.",
    what: W => W.ins && <>This model uses rotary position embedding, or <b>RoPE</b>. Pair the numbers like {W.ins.rope.n_pairs} clock hands, some fast, some slow. Each place turns them a little further. Move both tokens together and the gap stays the same. The <b className="wl-value">offer</b> stays as it was.</>,
    next: () => "Does the label fit the question?",
    value: W => W.ins && (W.ins.rope.enabled ? `${W.ins.rope.n_pairs} pairs` : "none"),
    picture: Position,
    exact: W => {
      const r = W.ins?.rope, p = r?.pairs?.[0], before = W.more?.unplaced;
      return r && p && <>
        <p>Rotary position embedding (RoPE) turns a pair by place × speed. At place {r.position}, the first turn is {r.position} × {fine(p.per_token)} ≈ {fine(p.angle)} radians.</p>
        <p>(x, y) becomes (x cos θ − y sin θ, x sin θ + y cos θ). For {W.me}, ({p.before.map(fine).join(", ")}) becomes ({p.after.map(fine).join(", ")}).</p>
        {before && W.match && W.ins?.checks.attention && <p>Without these turns {W.name(W.sel)} would get {pct(before[W.sel])} of this head’s attention. With them it gets {pct(W.match.w)}.</p>}
      </>;
    },
  },
  score: {
    term: () => "One match",
    head: () => ["Does the label fit?", "Multiply in pairs, then add."],
    why: () => "We need one number for how well a label answers the question. Big numbers in the same places, pointing the same way, should count most.",
    what: W => W.match && <>Multiply each pair. Matching signs add to the fit, opposite signs take away. For {W.name(W.sel)}, all {W.match.products.length} products add up to <b>{fmt(W.match.dot, 1)}</b>.</>,
    next: W => W.has.several ? "What does such a sum mean?" : "How does the sum become a score?",
    value: W => W.match && fmt(W.match.dot, 1),
    picture: Score,
    exact: W => W.match && <>
      <p>Dot product = sum of question × label across all {W.match.products.length} places{W.has.rope && ", after turning"}.</p>
      <p>The first pair gives {fine(W.match.query[0])} × {paren(W.match.key[0])} ≈ {fine(W.match.products[0])}. Add the rest ({fine(W.match.dot - W.match.products[0])}) to get {fine(W.match.dot)}.</p>
    </>,
  },
  reach: {
    term: () => "Reach",
    head: () => ["See the fit as a height.", "Up is the question’s direction."],
    why: W => <>That sum of {W.ins?.dims.head_dim} products is hard to picture. Think of each list as an arrow. How far does the <b className="wl-key">label</b> reach along the question?</>,
    what: W => W.match && W.more && W.more.reach.keys[W.sel] && <>For {W.name(W.sel)}, the height is <b>{fmt(W.more.reach.keys[W.sel][0])}</b>. Multiply it by the question’s length, {fmt(W.more.reach.size, 1)}, and you get the same sum, <b>{fmt(W.match.dot, 1)}</b>. Higher means a better fit.</>,
    next: () => "And all the other tokens?",
    value: W => W.more && W.more.reach.keys[W.sel] ? fmt(W.more.reach.keys[W.sel][0]) : null,
    picture: Reach,
    exact: W => W.more && W.match && W.more.reach.keys[W.sel] && <>
      <p>Projection = dot product ÷ length of the question. {W.more.reach.size ? `${fine(W.match.dot)} ÷ ${fine(W.more.reach.size)} ≈ ${fine(W.more.reach.keys[W.sel][0])}.` : "A zero question has no direction. All fits are zero."}</p>
      <p>Only height is exact. The two other directions summarise differences between labels.</p>
    </>,
  },
  scores: {
    term: () => "Scaled scores",
    head: () => ["One score per token.", "Soften the differences."],
    why: () => "More pairs can make bigger sums. A big lead can leave almost nothing for the other tokens, making it hard to learn from them.",
    what: W => W.ins && W.best && <>{standard(W.ins) ? <>Divide every sum by the square root of {W.ins.dims.head_dim}, about {fmt(divisor(W.ins))}.</> : <>This run scales each sum by {fmt(W.ins.query.scale, 4)}.</>} For {W.bestName}, <b>{fmt(W.best.dot, 1)} becomes {fmt(W.best.score)}</b>.</>,
    next: W => W.has.causal ? "May it look at every token?" : "How do scores become shares?",
    value: W => W.best && fmt(W.best.score),
    picture: Scores,
    exact: W => {
      if (!W.ins || !W.best) return null;
      const rawSoft = softmaxByScore(W.ins.query.keys, true);
      const scaledSoft = softmaxByScore(W.ins.query.keys, false);
      return <>
        <p>Score = dot product ÷ √(numbers per head){!standard(W.ins) && " × scale setting"}.</p>
        <p>{fine(W.best.dot)} ÷ √{W.ins.dims.head_dim}{!standard(W.ins) && ` × ${fine(scaleFactor(W.ins))}`} ≈ {fine(W.best.score)}.</p>
        <p>{scaledSoft.allBlocked ? "All tokens are blocked." : <>Softmax by scaled score gives {place(W, W.best.i)} {fine(scaledSoft.shares[W.best.i] * 100)}%. Without scaling, softmax by raw dot gives {fine(rawSoft.shares[W.best.i] * 100)}%.</>}</p>
        {!W.ins.checks.attention && <p>An edit changed this head’s recorded shares; the head actually used {fine(W.best.w * 100)}% on {place(W, W.best.i)}.</p>}
      </>;
    },
  },
  mask: {
    term: () => "Causal mask",
    head: () => ["No looking ahead.", "Cross out later tokens."],
    why: () => "In training, every token predicts the next one at once. Seeing even one place ahead would give the answer away.",
    what: W => <>The causal mask sets later scores to minus infinity, so they get no share. Doing this before the shares lets the remaining tokens add up to 100%. {W.me} is last, so it has no later tokens to cross out. {W.has.several && "Try an earlier row."}</>,
    next: () => "How do scores become shares?",
    value: W => W.ins && `${W.ins.query.keys.filter(k => k.allowed).length} allowed`,
    picture: Mask,
    exact: W => W.ins && <>
      <p>Keep the score when the token is allowed, otherwise use −∞. Its weight becomes e<sup>−∞</sup> = 0. Do this before dividing up the shares so the rest still get 100% together.</p>
      <p>For {W.me}, {W.ins.query.keys.filter(k => !k.allowed).length} of {W.T} scores are blocked.{W.ins.mask.window && ` The window covers ${W.ins.mask.window} places.`}{!!W.ins.mask.hidden.length && " Hidden tokens are also excluded unless looking at themselves."}</p>
    </>,
  },
  shares: {
    term: () => "Softmax",
    lead: true,
    fold: "How does a score become a share?",
    head: W => ["From scores to shares.", W.best ? `${W.bestName} gets ${pct(W.best.w)}.` : ""],
    why: () => "Scores can be negative. They don’t add up to any fixed amount. We need shares that never go below zero and add up to 100%.",
    what: W => <>Softmax gives a token about 2.7 times the weight of one scoring a point less. Divide each weight by the total of all {W.T} to get its share, so every score affects every share. <ShareGap W={W} /> This is attention to tokens in the text, not the chance of the next token. {!!W.picks.length && <>You picked {W.picks.slice(0, 4).map(i => W.name(i)).join(", ")}{W.picks.length > 4 && ` and ${W.picks.length - 4} more`}. Head {W.opened.head} looks most at <b>{W.bestName}</b>.</>}</>,
    next: () => "What does it do with these shares?",
    value: W => W.best && pct(W.best.w),
    picture: Shares,
    exact: W => {
      if (!W.ins || !W.best) return null;
      const { high, weights, total, shares, allBlocked } = softmax(W.ins), k = W.best;
      const summary = subsetShareSummary(W.ins.query.keys.map(x => x.w), W.rows.map(r => r.i));
      return <>
        <p>Weight = e<sup>score − highest allowed score</sup>. Subtracting the same number keeps the ratios and avoids huge values. Blocked tokens are excluded before summing.</p>
        {allBlocked ? <p>All tokens are blocked; no softmax share can be formed.</p> : <p>For {place(W, k.i)}, {k.allowed ? <>e<sup>{fine(k.score)} − {paren(high)}</sup></> : "0 (blocked)"} ÷ {fine(total)} ≈ {fine(weights[k.i])} ÷ {fine(total)} ≈ {fine(shares[k.i] * 100)}%.</p>}
        <p>Across all {summary.totalCount} tokens, recorded shares sum to {fine(summary.totalSum * 100)}%{summary.isPartial ? ` (${fine(summary.shownSum * 100)}% shown, ${fine(summary.omittedSum * 100)}% omitted — not re-normalized).` : "."}</p>
        {!W.ins.checks.attention && <p>After edits, the recorded share used by the head for {place(W, k.i)} is {fine(k.w * 100)}%.</p>}
      </>;
    },
  },
  take: {
    term: () => "Weighted sum",
    head: W => [W.best ? `Take ${pct(W.best.w)} of the offer from ${W.bestName}.` : "Take a share of each offer.", W.has.several ? "Add up the parts." : "One token gives the whole answer."],
    why: () => <>A share tells us how much to take. Now we need the content itself, the <b className="wl-value">value</b>.</>,
    what: W => W.ins && <>Multiply each offer by its share, then add entry by entry. One list of <b>{W.ins.dims.head_dim} numbers</b> comes back to {W.me}.{W.best?.i !== W.pos && <> This is where something from {W.bestName} reaches it.</>}</>,
    next: W => W.has.heads ? "Is one question enough?" : "How does it get into the notes?",
    value: W => W.ins && `size ${fmt(W.ins.query.mixed_norm)}`,
    picture: Take,
    exact: W => W.ins && W.match && <>
      <p>Answer = sum of share × value. First entry from {W.name(W.sel)} gives {fine(W.match.w)} × {paren(W.match.value[0])} ≈ {fine(W.match.w * W.match.value[0])}.</p>
      <p>Including all {W.T} tokens gives {fine(W.ins.query.mixed[0])}. The whole list has size {fine(W.ins.query.mixed_norm)}. Only distance along the total mixture direction is exact; sideways axes compress the remaining dimensions via SVD.{!W.ins.checks.mix ? ` An edit changed the head output size from ${fine(W.ins.query.mixed_norm)} to ${fine(W.ins.query.used_norm)}.` : ""}</p>
    </>,
  },
  heads: {
    term: W => `${W.j.model.heads} heads`,
    head: W => ["One question can miss a clue.", `Ask ${W.j.model.heads} at once.`],
    why: W => <>One search brings back just one mixture. {W.me} might need several kinds of clues, like the topic and the token right before it.</>,
    what: W => {
      const d = W.ins;
      if (!d) return null;
      const active = d.heads.find(h => h.head === d.head);
      const group = active ? d.heads.filter(h => h.kv_head === active.kv_head) : [];
      return <>Each search is a head with its own question table. Heads learn what to ask during training. {group.length > 1 && <>Here {group.length} heads share each set of labels and offers, so there’s less to remember.</>}</>;
    },
    next: W => `What happens to ${W.j.model.heads} answers?`,
    value: W => `head ${W.opened.head}`,
    picture: Heads,
    exact: W => {
      if (!W.ins) return null;
      const active = W.ins.heads.find(h => h.head === W.ins!.head);
      return <>
      <p>{active ? `Head ${W.ins.head} uses label and offer set ${active.kv_head}. ` : `Head ${W.ins.head} summary is unavailable. `}There are {W.ins.dims.heads} question tables and {W.ins.dims.kv_heads} sets of labels and offers.</p>
      <p>The 3D bars and heatmap decode the 8-bit quantized array <code>ins.heads_rows</code> (approximate shares). Missing cells stay blank/marked rather than 0%. The top token and percentage for each head always come from the full exact summary <code>ins.heads</code> across all {W.T} tokens, even when the winner lies outside the displayed subset.</p>
    </>;
    },
  },
  join: {
    term: () => "Output table",
    head: W => [W.has.heads ? `${W.j.model.heads} answers become one.` : "One answer.", "Write it in the language of the notes."],
    why: W => <>Each head gives {W.ins?.dims.head_dim} numbers in a language of its own. The notes have {W.dim} entries with the same job across heads.</>,
    what: W => W.ins && <>{W.has.heads && <>Lay the answers end to end, <b>{W.ins.dims.heads} × {W.ins.dims.head_dim} = {W.ins.dims.heads * W.ins.dims.head_dim}</b>. </>}One more learned table mixes them into an update that fits the notes.</>,
    next: () => "Does it replace the notes?",
    value: W => W.ins && `size ${fmt(W.ins.output.norm)}`,
    picture: Join,
    exact: W => {
      const d = W.ins, o = d?.output;
      if (!d || !o) return null;
      const subLen = o.joined[0]?.length ?? 0;
      const towardSum = o.parts ? sum(o.parts.map(p => p.toward)) : null;
      return <>
        <p>Update = output table ({W.dim} rows × {d.dims.heads * d.dims.head_dim} columns) × joined list{o.bias_norm !== null && ` + offset (size ${fine(o.bias_norm)})`}. Pre-table joined bars average each head’s {d.dims.head_dim} entries down to {subLen} buckets; update strips average {W.dim} entries down to {o.strip.length} buckets.</p>
        {o.parts && d.checks.heads_sum === true && towardSum !== null && <p>How far each head pushes along the update (dot product with unit update vector), in head order: {o.parts.map(p => fmt(p.toward, 3)).join(", ")}. Sum = {fine(towardSum)}{o.bias_norm ? ` (plus bias contribution)` : ""} vs recorded update size {fine(o.norm)}.</p>}
        {d.checks.heads_sum === false && <p>Edited run: the output table alone does not reproduce the recorded update (size {fine(o.norm)}), so no residual difference row is computed.</p>}
        {d.checks.heads_sum === null && <p>Per-head post-table breakdown is unavailable for this layer; pre-table head output norms are shown instead.</p>}
      </>;
    },
  },
  add: {
    term: () => "Add",
    head: () => ["Keep the old notes.", "Add what came back."],
    why: W => <>If each layer replaced the notes, it would have to copy everything worth keeping. {W.me} needs a way to hold on to what it already knows.</>,
    what: W => <>Add the update one entry at a time. {W.me} keeps its earlier work and gains the result of {W.has.heads ? `all ${W.j.model.heads} searches` : "the search"}.</>,
    next: () => "What does it make of what it gathered?",
    value: W => W.ins && `size ${fmt(W.ins.stream.mid.norm)}`,
    picture: Add,
    exact: W => {
      if (!W.ins) return null;
      const { pre, attn, mid, sample } = W.ins.stream;
      const triples = sample.map(([b, u, a]) => [b, u, a] as [number, number, number]);
      const check = checkSampleEquality(triples);
      const ang = formatAngleBetween(attn.cos, attn.angle_deg);
      return <>
        <p>Sizes: ‖before‖ = {fine(pre.norm)}, ‖update‖ = {fine(attn.norm)}, ‖after‖ = {fine(mid.norm)}. {ang.summary}</p>
        <p>The averaged strips pool {W.dim} entries into {pre.strip.length} buckets. Exact unpooled entries (first {triples.length} of {W.dim}):</p>
        {!check.allMatch && <p><b>Edited run:</b> at least one entry does not satisfy before + update = after (max difference {fine(check.maxDiff)}).</p>}
        {triples.map(([a, b, c], i) => <p key={i}>#{i + 1}: {fine(a)} + {paren(b)} {check.mismatches[i] ? "≠" : "≈"} <b>{fine(c)}</b></p>)}
        <p>The guesses show what the model would predict if it read out the notes directly at these two points.</p>
      </>;
    },
  },
};
