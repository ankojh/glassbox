import { useEffect, useState, type CSSProperties, type ReactNode } from "react";
import { create } from "zustand";
import { Info } from "../../components/Info";
import { useLab } from "../../store";
import { useDetail } from "../glass/attnShared";
import { percent } from "../glass/moments";
import { quotedWord } from "../glass/partShared";
import type { InsideData } from "../journey/data";
import { saysSomething } from "./plan";
import type { Walk, Views, AttnWalk } from "./data";
import { BidiStrip, Slider, Strip, Switch, Waiting, WordPicker } from "./kit";
import { Extra, Key as Legend, Line } from "./StepFrame";
import { Card, Clocks, Heights, Labelled, ListRow, Made, OurWords, Path } from "./look2d";
import type { StepId } from "./plan";
import "./look.css";

import { groupVector } from "./math";
import {
  buildHeadsMatrix,
  maskCellState,
  maskRowSummary,
  scoreScaleStats,
  shareExamples,
  selectHeadSlice,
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
const pct = (w: number) => (w === 1 ? "100%" : percent(w));
const equal = (T: number) => fmt(100 / T, T > 100 ? 2 : 1) + "%";
const sum = (a: number[]) => a.reduce((s, v) => s + v, 0);
const peak = (a: number[]) => Math.max(1e-12, ...a.map(Math.abs));
const signed = (x: number) => (x < 0 ? " − " : " + ") + fmt(Math.abs(x));
const sample = (a: number[]) => a.slice(0, 3).map((v) => fmt(v, 3)).join(", ") + (a.length > 3 ? ", …" : "");
const divisor = (d: InsideData) => Math.sqrt(d.dims.head_dim);
const scaleFactor = (d: InsideData) => d.query.scale * divisor(d);
const standard = (d: InsideData) => Math.abs(scaleFactor(d) - 1) < 1e-6;
/** A name such as “a space” at the start of a sentence. */
const first = (name: string) => name && name[0].toUpperCase() + name.slice(1);
/** An edit’s own name, in words. */
const editName = (type: string) => type === "attn_force" ? "attention held on one token" : type.replace(/_/g, " ");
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
    </section>
    <Line>{spread(before) && spread(after) ? <>A loud token would win every comparison. The largest list was <b>{spread(before)}</b> the size of the smallest. After levelling, it is <b>{spread(after)}</b>.</>
      : <>A loud token would win every comparison. Levelling takes this list from size <b>{size(before[W.pos])}</b> to <b>{size(after[W.pos])}</b>.</>}</Line>
    {other !== null && <WordPicker W={W} label="Compare with" selected={other} skip={W.pos} />}
    <Switch label="Level the notes" value={mode} onChange={set} options={[
      { value: "both", label: "Compare both" },
      { value: "before", label: "Before" },
      { value: "after", label: "After levelling" },
    ]} />
    <Extra title="See it in 3D"><Level3D W={W} before={before} after={after} mode={mode} other={other} /></Extra>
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

/** Where the numbers of a step come from. It opens "The exact numbers" of every step that follows one head. */
function Where({ W, sel = false, turned }: Props & { sel?: boolean; turned?: boolean }) {
  const layer = /^(layer|l\d|embed)/i.test(W.layer) ? W.layer : `Layer ${W.layer}`;
  return <p>{layer}, head {W.opened.head}. {W.me} is token {W.pos + 1} of {W.T}{sel && W.sel !== W.pos && <>, {W.name(W.sel)} is token {W.sel + 1}</>}.
    {turned !== undefined && <> {W.has.rope ? turned ? "These lists have been turned by place (RoPE)." : "These lists are shown before they are turned by place (RoPE)."
      : W.has.learnedPlaces ? "This model added places to the tokens at the start, so nothing is turned here." : "Nothing is turned by place here."}</>}</p>;
}

function Query({ W }: Props) {
  const scope = flowScopeKey(W, false);
  const [picked, setPicked] = useState<{ key: string; col: number } | null>(null);
  const d = moreFor(W);
  if (!d) return waiting;
  const { notes, query } = d;
  const col = picked?.key === scope ? picked.col : 0;
  return <>
    <Made via="a learned table turns them into" from={<ListRow name={<>Notes of <bdi>{W.me}</bdi></>} note={`${W.dim} numbers`} values={notes} />}>
      <Card kind="q" owner={W.me} values={query} />
      <OurWords />
    </Made>
    <Line>{first(W.last)} looks for useful information in the text. Its question, the <b><Info term="query">query</Info></b>, is a list of {query.length} numbers.</Line>
    <Extra title="See it in 3D">
      <QkvVectors3D W={W} stage="query" queryVec={query} selectedComp={col} onSelectComp={(c) => setPicked({ key: scope, col: c })}
        roleNote="Only the question so far. The label and the offer join it in the next steps." />
    </Extra>
  </>;
}

function Key({ W }: Props) {
  const scope = flowScopeKey(W, true);
  const [picked, setPicked] = useState<{ key: string; col: number } | null>(null);
  const ins = W.ins, more = moreFor(W), match = matchFor(W);
  const col = picked?.key === scope ? picked.col : 0;
  if (!ins || !more) return waiting;
  const label = match && original(match.key, ins, W.sel);
  return <>
    {W.has.several && <Labelled W={W} />}
    <div className="wq-pair">
      <Card kind="q" owner={W.me} values={more.query} />
      {label ? <Card kind="k" owner={W.name(W.sel)} values={label} /> : waiting}
    </div>
    <Line>{W.has.several ? "Every token wears a label" : "The token wears a label of its own"}, the <b className="wl-key">key</b>. It has {more.query.length} numbers too, so the question can be compared with it.</Line>
    <OurWords />
    <WordPicker W={W} label="See the label for" />
    {label && <Extra title="See it in 3D">
      <QkvVectors3D W={W} stage="key" queryVec={more.query} keyVec={label} selectedComp={col} onSelectComp={(c) => setPicked({ key: scope, col: c })}
        roleNote={<>The label on {W.name(W.sel)} lines up under the question, number by number. The offer is still separate.</>} />
    </Extra>}
  </>;
}

function Value({ W }: Props) {
  const [view, setView] = useState<"compare" | "own">("compare");
  const scope = `${flowScopeKey(W, true)}:${view}`;
  const [picked, setPicked] = useState<{ key: string; col: number } | null>(null);
  const ins = W.ins, more = moreFor(W), match = matchFor(W);
  const col = picked?.key === scope ? picked.col : 0;
  const own = W.sel === W.pos;
  if (!ins || !more) return waiting;
  const qVec = match
    ? (view === "compare" || own ? more.query : original(match.own_query, ins, W.sel))
    : [];
  const kVec = match
    ? original(view === "own" && own ? ins.query.own_key : match.key, ins, W.sel)
    : [];
  const vVec = match
    ? (view === "own" && own ? ins.query.own_value : match.value)
    : [];
  return <>
    {match ? <div className="wq-pair">
      <Card kind="q" owner={view === "own" ? W.name(W.sel) : W.me} values={qVec} />
      <Card kind="k" owner={W.name(W.sel)} values={kVec} />
      <p className="wq-meet">These two are compared. That sets <b>how much</b> to take.</p>
      <Card kind="v" owner={W.name(W.sel)} values={vVec} />
    </div> : waiting}
    <Line>The question (the <b><Info term="query">query</Info></b>) is compared with each label (the <b className="wl-key"><Info term="key">key</Info></b>). The offer (the <b className="wl-value"><Info term="value">value</Info></b>) is what gets handed over.</Line>
    <OurWords />
    <div className="w-lead-tools">
      <WordPicker W={W} label="Compare with" />
      <Switch label="Whose question to show" value={view} onChange={setView} options={[
        { value: "compare", label: `${W.me} asks ${W.name(W.sel)}` },
        { value: "own", label: `All three of ${W.name(W.sel)}` },
      ]} />
    </div>
    {match && <Extra title="See it in 3D">
      <QkvVectors3D W={W} stage="value" queryVec={qVec} keyVec={kVec} valueVec={vVec} selectedComp={col} onSelectComp={(c) => setPicked({ key: scope, col: c })}
        roleNote={<>The offer (size {fmt(Math.hypot(...vVec))}) has a row of its own. It never takes part in the comparison{W.has.rope && " and is never turned by place"}.</>} />
    </Extra>}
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
    {made ? <>
      <div className="wl-products">
        <p className="wq-heading"><b>Number {made.n + 1}</b> of the question from <bdi>{W.me}</bdi></p>
        <div className="w-note"><span>Note</span><span>× Weight</span><span /><span>Product</span></div>
        {made.parts.map((p, k) => <button key={p.i} type="button" className={k === activeRow ? "wl-prod-btn is-on" : "wl-prod-btn"} aria-pressed={k === activeRow} title={`Note ${p.i + 1}`} aria-label={`Note ${p.i + 1}: ${fmt(p.x, 3)} times ${fmt(p.w, 3)} is ${fmt(p.product)}`} onClick={() => setActiveState({ key: rowScope, idx: k })}>
          <span>#{p.i + 1} · {fmt(p.x, 3)}</span><span className="wl-weight">× {fmt(p.w, 3)}</span>
          <i className={p.product < 0 ? "wl-neg" : ""} style={{ width: Math.abs(p.product) / peak(made.parts.map(x => x.product)) * 100 + "%" }} />
          <b>{fmt(p.product)}</b>
        </button>)}
        {made.rest_n > 0 && <div><span>The other {made.rest_n} together</span><b>{fmt(made.rest)}</b></div>}
        {(made.bias !== 0 || W.ins?.biases?.includes("q")) && <div><span>Learned offset (bias)</span><b>{fmt(made.bias)}</b></div>}
        <div className="wq-total"><span>All added up</span><b>{fmt(made.total)}</b></div>
      </div>
      <Line>The notes are {W.dim} numbers. Multiply each by its own learned <b><Info term="weights">weight</Info></b>, then add: <b>{fmt(made.total)}</b>.</Line>
      <p className="w-note">
        Training set these numbers. The model guessed the next token in lots of text, and after each guess every number moved a tiny bit towards a better one.{" "}
        <button type="button" className="w-quiet" onClick={() => useLab.getState().setTab("scratch")}>Train your own model ›</button>
      </p>
      <p className="w-note">The label and the offer have tables of their own.</p>
      <label className="w-word-picker">Make another number
        <select value={n} disabled={W.j.locked} onChange={e => setChoiceState({ key: scope, n: +e.target.value })}>
          {more.query.map((v, i) => <option key={i} value={i}>{i + 1} · {fmt(v)}</option>)}
        </select>
      </label>
      {!made.matches && <p className="w-note" role="status">This table’s sum differs from the recorded question.</p>}
      <Extra title="See it in 3D"><TableFlow3D W={W} made={made} activeRow={activeRow} onSelectRow={(idx) => setActiveState({ key: rowScope, idx })} /></Extra>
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
      <div className="wl-skip-rope" role="status">
        <b>This model turns nothing by place.</b>
        <p className="w-note">Places were added to each token’s first list, before the first layer. The question, label and offer are not turned here.</p>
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
  const each = speeds[pair] * 180 / Math.PI, turned = diff * each;
  const degrees = (x: number) => `${fmt(x, x < 10 ? 2 : 0)}°`;
  return <>
    <Clocks W={W} speed={speeds[pair]} shift={shift} />
    <Line>{W.sel === W.pos ? <>Each place turns this hand {degrees(each)} further, so its turn says where a token stands. This is <b><Info term="rope">RoPE</Info></b>.</>
      : <>Each place turns this hand {degrees(each)} further. After {fmt(diff)} {diff === 1 ? "place" : "places"} {turned > 360 ? "it has gone round more than once, and the two hands end up"
        : turned > 180 ? `that makes ${degrees(turned)}, so the shorter way round the two hands are` : "the two hands are"} <b>{degrees(angle)} apart</b>. This is <b><Info term="rope">RoPE</Info></b>.</>}</Line>
    {W.rows.length > 1 && <Slider label="Distance between the two tokens" value={Math.max(0, W.pos - W.sel)} min={0} max={Math.max(1, W.pos)} onChange={(d) => W.setSel(Math.max(0, W.pos - d))} format={(d) => `${d} ${d === 1 ? "place" : "places"}`} />}
    <Extra title="Look closer">
      <p className="w-note">What is a hand? The numbers in a question or label are taken two at a time, and each pair is drawn as one clock hand.</p>
      {!shift && keys[W.pos].position === W.pos && keys[W.sel].position === W.sel && <p className="w-note">Places are counted from 0, so token 1 stands at place 0.</p>}
      <WordPicker W={W} label="Compare turns with" />
      <Slider label="Which hand, fast to slow" value={pair} max={speeds.length - 1} onChange={(v) => setHandState({ key: scope, v })} format={i => `${i + 1} of ${speeds.length}`} />
      <Slider label="Move the whole text along" value={shift} max={20} onChange={(v) => setShiftState({ key: scope, v })} format={n => "+" + n} />
      {W.sel !== W.pos && <Legend items={[{ color: "var(--fi-ink)", label: "Turn of the question", shape: "line" }, { color: blue, label: "Turn of the label, dotted beside the question", shape: "line" }]} />}
    </Extra>
    <Extra title="See it in 3D"><TurnPicture W={W} pair={pair} shift={shift} /></Extra>
  </>;
}

function Score({ W }: Props) {
  const scope = flowScopeKey(W, true);
  const [limitState, setLimitState] = useState<{ key: string; n: number } | null>(null);
  const [compState, setCompState] = useState<{ key: string; idx: number } | null>(null);
  const m = matchFor(W);
  const maxCols = 24;
  if (!m) return <>
    {waiting}
    <WordPicker W={W} label="Try the label on" />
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
    <div className="wl-products">
      <div className="w-note"><span>Question</span><span>× Label</span><span /><span>Product</span></div>
      {topShown.map(({ i, v }) => <button key={i} type="button" className={i === compIdx ? "wl-prod-btn is-on" : "wl-prod-btn"} aria-pressed={i === compIdx} title={`Pair ${i + 1}`} aria-label={`Pair ${i + 1}: ${fmt(m.query[i])} times ${fmt(m.key[i])} is ${fmt(v)}`} onClick={() => setCompState({ key: scope, idx: i })}>
        <span>{fmt(m.query[i])}</span><span className="wl-key">× {fmt(m.key[i])}</span>
        <i className={v < 0 ? "wl-neg" : ""} style={{ width: Math.abs(v) / barMax * 100 + "%" }} />
        <b>{fmt(v)}</b>
      </button>)}
      {n > 3 && <div><span>The next {n - 3} together</span><b>{fmt(sum(order.slice(3, n).map(x => x.v)))}</b></div>}
      <div className="wq-total"><span>{n === order.length ? `All ${n} products added up` : `${n} of ${order.length} products so far`}</span><b>{fmt(running, 1)}</b></div>
    </div>
    <Line>Multiply the question from {W.last} with the label on {W.name(W.sel)}, pair by pair, and add up: <b>{fmt(m.dot, 1)}</b>. A bigger sum means a better fit.</Line>
    <WordPicker W={W} label="Try the label on" />
    <Slider label="Add one pair at a time" value={n} min={1} max={order.length} onChange={(v) => setLimitState({ key: scope, n: v })} />
    <Extra title="Look at one pair">
      <div className="wl-mult-card" role="group" aria-label="The chosen pair">
        <div className="wl-mult-head">
          <span>Pair <b>{compIdx + 1}</b> of {m.products.length}</span>
          <div className="wl-mult-nav">
            <button type="button" className="w-quiet" disabled={compIdx <= 0} aria-label="Previous pair" onClick={() => setCompState({ key: scope, idx: compIdx - 1 })}>‹</button>
            <button type="button" className="w-quiet" disabled={compIdx >= m.products.length - 1} aria-label="Next pair" onClick={() => setCompState({ key: scope, idx: compIdx + 1 })}>›</button>
          </div>
        </div>
        <div className="wl-mult-eq" aria-live="polite">
          <span>{fmt(qv, 3)}<small>Question {W.me}</small></span>
          <b>×</b>
          <span className="wl-key">{fmt(kv, 3)}<small>Label {W.name(W.sel)}</small></span>
          <b>=</b>
          <span className={pv >= 0 ? "wl-ink" : "wl-weight"}>{fmt(pv, 3)}<small>Product</small></span>
        </div>
        <p className="w-note">This adds <b>{fmt(pv, 3)}</b> to the full sum of <b>{fmt(m.dot, 2)}</b>. The offer never enters it.{grouped.grouped && <> In 3D it is part of the bar for pairs {rangeStart + 1}–{rangeEnd}.</>}</p>
      </div>
    </Extra>
    <Extra title="See it in 3D"><ScoreProducts3D W={W} match={m} selectedCol={selectedCol} onSelectCol={pickCol} /></Extra>
  </>;
}

function Reach({ W }: Props) {
  const more = moreFor(W), match = matchFor(W);
  const qSize = more?.reach.size ?? 0;
  const reachVal = more?.reach.keys[W.sel]?.[0] ?? 0;
  return <>
    {more ? <Heights W={W} size={qSize} reach={(i) => more.reach.keys[i]?.[0] ?? 0} /> : waiting}
    {more && match && <Line>Picture both lists as arrows. Seen from the question’s direction, the label on {W.name(W.sel)} is <b>{fmt(reachVal)}</b> high. Times the question’s length, {fmt(qSize, 1)}, that is the same sum: <b>{fmt(match.dot, 1)}</b>.</Line>}
    <WordPicker W={W} label="Measure the label on" />
    {more && match && <Extra title="See it in 3D"><ReachPicture W={W} /></Extra>}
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
  const stats = scoreScaleStats(keys, W.rows.map(r => r.i), mode === "raw");
  const hasPartial = W.rows.length < W.T;

  const tall = Math.max(1e-12, ...W.rows.flatMap(({ i }) => [mode !== "scaled" ? Math.abs(keys[i].dot) : 0, mode !== "raw" ? Math.abs(keys[i].score) : 0]));
  const negative = W.rows.some(({ i }) => keys[i].dot < 0);
  const bar = (v: number, cls: string) => {
    const w = Math.min(1, Math.abs(v) / tall) * (negative ? 50 : 100);
    return <span className={negative ? "is-signed" : undefined}><i className={cls} style={{ width: `${w}%`, marginLeft: `${negative ? 50 - (v < 0 ? w : 0) : 0}%` }} /></span>;
  };
  return <>
    <ul className="wq-scores" aria-label="The sum and the score of each token">
      {W.rows.map(({ i, label }) => <li key={i} className={i === best.i ? "is-best" : ""}>
        <span><bdi>{label}</bdi></span>
        <span className="wq-two" aria-hidden="true">{mode !== "scaled" && bar(keys[i].dot, "is-sum")}{mode !== "raw" && bar(keys[i].score, "is-score")}</span>
        <span className="wq-from-to">{mode !== "scaled" && <span><span className="w-sr">Sum </span>{fmt(keys[i].dot, 1)}</span>}{mode === "both" && " → "}{mode !== "raw" && <b><span className="w-sr">Score </span>{fmt(keys[i].score)}</b>}</span>
      </li>)}
    </ul>
    <Line>{scaled ? <>Every sum is divided by {fmt(divisor(d))}</> : <>Every sum is multiplied by {fmt(d.query.scale, 4)}</>}{W.has.several && Math.abs(d.query.scale) < 1 && ", so the gaps between tokens get smaller"}. {first(W.bestName)} goes from {fmt(best.dot, 1)} to a <b><Info term="score">score</Info></b> of <b>{fmt(best.score)}</b>.</Line>
    <Switch label="Scale the sums" value={mode} onChange={set} options={[
      { value: "both", label: "Compare both" },
      { value: "scaled", label: scaled ? "Divided" : "Scaled" },
      { value: "raw", label: "Not scaled" },
    ]} />
    <Legend items={[mode !== "scaled" && { color: "var(--fi-line)", label: "Sum of the products" }, mode !== "raw" && { color: blue, label: "Score" }]} />
    {hasPartial && <p className="w-note">Showing {W.rows.length} of {W.T} tokens.</p>}
    <Extra title="What does scaling change?">
      <Equation>
        <Term value={fmt(best.dot, 1)} label={`Sum (${place(W, best.i)})`} />
        {mode !== "raw" && <>
          {scaled ? "÷" : "×"}
          <Term value={fmt(scaled ? divisor(d) : d.query.scale, 4)} label={scaled ? `√${d.dims.head_dim}` : "Scale"} /> ≈
          <Term value={fmt(best.score)} label="Score" />
        </>}
        <Term value={activeSoft.allBlocked ? "—" : pct(activeSoft.shares[best.i])} label={mode === "raw" ? "Share without scaling" : "Share it leads to"} tone="wl-key" />
        {edited && <Term value={pct(best.w)} label="Share used after the edit" tone="wl-value" />}
      </Equation>
    <section className="wl-sep-shares" aria-label="The shares these numbers lead to">
      <div className="wl-sep-head">
        <span><b>Shares of attention, 0% to 100%,</b> {mode === "raw" ? "from the sums as they are" : "from the scores"}</span>
        {mode === "both" && <span className="w-note">Without scaling, the top share would be {softRaw.allBlocked ? "—" : pct(softRaw.shares[best.i])}</span>}
      </div>
      {activeSoft.allBlocked ? (
        <p className="w-note" role="status">Every token is blocked, so no share can be given.</p>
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
        {hasPartial && <span>Showing {W.rows.length} of {W.T} tokens, so these need not add up to 100%.</span>}
        {stats.blockedShown > 0 && <span>Blocked tokens are marked and get no share.</span>}
        {edited && <span>An edit changes the shares. The step “Softmax” shows what was used.</span>}
      </p>
    </section>
    </Extra>
    <Extra title="See it in 3D"><Scores3D W={W} mode={mode} /></Extra>
  </>;
}

function Mask({ W }: Props) {
  const scope = flowScopeKey(W, false);
  const [choiceState, setChoiceState] = useState<{ key: string; i: number } | null>(null);
  if (!W.ins) return waiting;
  const { mask, query } = W.ins, rows = W.rows;
  const choice = choiceState?.key === scope ? choiceState.i : null;
  const defaultMaskRow = rows.find(r => r.i < W.pos && !W.j.flow.tokens[r.i]?.special && saysSomething(r.label))
    ?? rows.find(r => r.i < W.pos)
    ?? rows[0];
  const chosen = rows.find(r => r.i === choice) ?? defaultMaskRow;
  if (!chosen) return waiting;
  const at = (n: number) => query.keys[n]?.position ?? n;
  const summary = maskRowSummary(mask, chosen.i, W.T, at, W.pos, query.keys);
  const hasHidden = mask.hidden.length > 0;
  const hasWindow = Boolean(mask.window);
  const hasAhead = summary.byReason.ahead > 0 || rows.some(r => rows.some(c => maskCellState(mask, r.i, c.i, at) === "ahead"));
  const drawn = (kind: MaskCellKind) => rows.some(r => rows.some(c => maskCellState(mask, r.i, c.i, at, W.pos, query.keys) === kind));
  const reasonParts: string[] = [];
  if (summary.byReason.later > 0) reasonParts.push(`${summary.byReason.later} that ${summary.byReason.later === 1 ? "comes" : "come"} later`);
  if (summary.byReason.hidden > 0) reasonParts.push(`${summary.byReason.hidden} hidden by an edit`);
  if (summary.byReason.window > 0) reasonParts.push(`${summary.byReason.window} too far back`);
  if (summary.byReason.ahead > 0) reasonParts.push(`${summary.byReason.ahead} with a place number ahead`);
  const isMeasuredRow = chosen.i === W.pos;

  return <>
    <div className="wl-grid-scroll">
      <div className="wl-grid wl-mask-grid" role="group" aria-label="Which tokens each token may look at">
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
    <Line>{first(place(W, chosen.i))} may look at <b>{summary.allowed} of {summary.total}</b> {summary.total === 1 ? "token" : "tokens"}
      {summary.blocked > 0 ? <>. Crossed out: {reasonParts.join(", ")}.</> : isMeasuredRow && W.T > 1 ? ". Nothing comes after it." : "."}</Line>
    <p className="w-note">{W.has.several && "Pick a row to see what that token may look at. "}{isMeasuredRow && summary.measuredZeroCount !== null ? summary.measuredZeroCount > 0
      ? <>Of the allowed tokens, <b>{summary.measuredZeroCount}</b> got a share of exactly 0%.</>
      : <>Every allowed token got some share, even if tiny.</>
      : !isMeasuredRow && <>The run records shares only for {place(W, W.pos)}, so this row shows only what is allowed.</>}</p>
    <ul className="wl-mask-legend" aria-label="What the squares mean">
      <li><i className="wl-cell wl-open" aria-hidden="true" />Allowed</li>
      {drawn("open-zero") && <li><i className="wl-cell wl-open-zero" aria-hidden="true">0</i>Allowed, but got 0%</li>}
      {drawn("later") && <li><i className="wl-cell wl-blocked-later" aria-hidden="true">×</i>Comes later</li>}
      {hasHidden && <li><i className="wl-cell wl-blocked-hidden" aria-hidden="true">⊘</i>Hidden by an edit ({mask.hidden.length})</li>}
      {hasWindow && <li><i className="wl-cell wl-blocked-window" aria-hidden="true">↔</i>Too far back (this layer sees {mask.window} places)</li>}
      {hasAhead && <li><i className="wl-cell wl-blocked-ahead" aria-hidden="true">›</i>Its place number is ahead</li>}
    </ul>
    {rows.length < W.T && <p className="w-note">The grid shows {rows.length} of {W.T} tokens. The counts cover all {W.T}.</p>}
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
      {edited && <div className="wl-ctx"><span className="wl-chip wl-chip-warn">Edited · {editNotes.length ? editNotes.map(e => editName(e.type)).join(", ") : "differs from softmax"}</span></div>}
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
        <WholeBar title={(edited ? "By score, " : "") + whole} restLabel={restLabel} rest={others.byScore}
          parts={rows.map(r => ({ i: r.i, w: r.byScore }))} />
      </>}
      {edited && (usedFits
        ? <WholeBar title={"Used after the edit, " + whole} restLabel={restLabel} rest={others.used} parts={rows.map(r => ({ i: r.i, w: r.used }))} />
        : used.sumsToOne ? <p className="w-note">The edit left a used share below 0%, so the used shares are not parts of one whole.</p>
        : <p className="w-note">Used shares add up to <b>{pct(used.totalSum)}</b> after the edit, so they are not parts of one whole.</p>)}
    </section>
    {!allBlocked && <Line>{allowedCount > 1 ? edited ? "By score, a higher score takes a larger part of 100%." : "A higher score takes a larger part of 100%. Each extra point makes a part about 2.7 times as large."
      : "Only one token is available, so it gets all 100%."} {W.best.allowed && <>This head looks most at <b>{W.best.i === W.pos ? "the token itself" : W.bestName}</b>.</>}</Line>}
    {keys.length > 1 && <WordPicker W={W} />}
    <Extra title="See it in 3D"><Shares3D W={W} /></Extra>
  </>;
}

/**
 * The parts that get a line: the largest share first, then the parts that hand over most. A token the reader picked
 * always gets one. How much a token hands over is the size of its part, not its share.
 */
export function takeRows(W: Walk, lines = 3): { i: number; part: number[] }[] {
  const q = W.ins!.query, w = (i: number) => q.keys[i].w, m = matchFor(W);
  const known = new Map(q.blend.rows.map(r => [r.i, r.part]));
  if (m) known.set(W.sel, m.value.map(v => v * w(W.sel)));
  known.set(W.pos, q.own_value.map(v => v * w(W.pos)));
  if (W.best) known.set(W.best.i, q.best_value.map(v => v * w(W.best!.i)));
  const must = [W.best?.i, m ? W.sel : undefined].filter((i, n, all): i is number => i !== undefined && all.indexOf(i) === n);
  // The server's list is already sorted by size, so what is not in it hands over less than all of these.
  const others = q.blend.rows.map(r => r.i).filter(i => !must.includes(i)).slice(0, Math.max(0, lines - must.length));
  const [largest, ...rest] = [...must, ...others].map(i => ({ i, part: known.get(i)! }));
  return largest ? [largest, ...rest.sort((a, b) => Math.hypot(...b.part) - Math.hypot(...a.part))] : [];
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
  const top = takeRows(W), given = new Set(top.map(r => r.i));
  // All tokens without a line of their own are one last part, so the lines still make the whole answer.
  const rest = q.mixed.map((v, k) => v - sum(top.map(r => r.part[k])));
  const restCount = W.T - top.length, restShare = sum(q.keys.filter(k => !given.has(k.i)).map(k => k.w));
  const scale = peak([...top.flatMap(r => r.part), ...(restCount ? rest : []), ...q.mixed]);
  return <>
    <div className="wq-sum">
      {top.map((r, k) => <ListRow key={r.i} op={k ? "+" : ""} name={`${pct(q.keys[r.i].w)} of ${W.name(r.i)}`} values={r.part} color={orange} scale={scale} />)}
      {restCount > 0 && <ListRow op={top.length ? "+" : ""} name={`${restCount} other${restCount === 1 ? "" : "s"}`} note={`${pct(restShare)} together`} values={rest} color="var(--fi-mute)" scale={scale} />}
      <ListRow op="=" name={`What ${W.last} gets`} values={q.mixed} scale={scale} />
      {!W.ins.checks.mix && <ListRow op="" name="After the edit" values={q.used} />}
    </div>
    <Line>{W.has.several ? <>Each token hands over its share of its offer. {W.best && <>{W.best.i === W.pos ? "The token itself" : first(W.bestName)} gives the largest share, <b>{pct(W.best.w)}</b>. </>}Added up, the parts are the answer.</>
      : <>There is only one token, so its whole offer is the answer.</>}</Line>
    {W.has.several && <WordPicker W={W} label="Show the part of" />}
    {top.length > 2 && <p className="w-note">The largest share comes first. The others are sorted by how much each token hands over, so their order can differ from the shares.</p>}
    <Extra title="Follow one number">
      {m && q.mixed.length ? <>
        <Equation>
          <Term value={pct(m.w)} label={`Share (${place(W, W.sel)})`} tone="wl-key" /> ×
          <Term value={fmt(m.value[n])} label={`Number ${n + 1} of its offer`} tone="wl-value" /> ≈
          <Term value={fmt(m.w * m.value[n])} label="Its part" tone="wl-value" />
        </Equation>
        <p className="wl-caption">Adding the rest gives <b>{fmt(m.w * m.value[n], 3)}{signed(q.mixed[n] - m.w * m.value[n])} ≈ {fmt(q.mixed[n], 3)}</b> (number {n + 1} of {q.mixed.length}).</p>
        <Slider label="Which number" min={1} max={q.mixed.length} value={n + 1} onChange={v => setEntryState({ key: scope, n: v - 1 })} />
      </> : waiting}
    </Extra>
    <Extra title="See it in 3D">
      <TakePicture W={W} />
      {!inTopArrows && q.blend.rest_n > 0 && (
        <p className="w-note">{place(W, W.sel)} is part of “other {q.blend.rest_n}” among the arrows (share together {pct(q.blend.rest_w)}).</p>
      )}
    </Extra>
    {!W.ins.checks.mix && (
      <p className="w-note">
        An edit ({resultEdits.length ? resultEdits.map(e => editName(e.type)).join(", ") : "change to the result"}) changes this answer before it goes on.
      </p>
    )}
  </>;
}

/** The head being looked at on `heads`. The picture sets it, and "The exact numbers" beside it reads it. */
export const useHeadLook = create<{ look: { key: string; head: number } | null }>(() => ({ look: null }));
const headScope = (W: Walk) => `${W.ins?.slot ?? W.opened.slot}:${W.ins?.head ?? W.opened.head}:${W.pos}:${W.T}`;

export function headSetText(heads: { head: number; kv_head: number }[], head: number) {
  const h = heads.find(x => x.head === head);
  if (!h) return `Head ${head} summary is unavailable.`;
  const others = heads.filter(x => x.kv_head === h.kv_head && x.head !== head).map(x => x.head);
  return `Head ${head} uses label and offer set ${h.kv_head}, ${others.length ? `shared with ${others.length === 1 ? "head" : "heads"} ${others.join(", ").replace(/, (\d+)$/, " and $1")}` : "which no other head uses"}.`;
}

export function HeadSet({ W }: Props) {
  const look = useHeadLook(s => s.look), d = W.ins;
  if (!d) return null;
  const head = look?.key === headScope(W) && d.heads.some(x => x.head === look.head) ? look.head : d.head;
  return <p>{headSetText(d.heads, head)} There are {d.dims.heads} question tables and {d.dims.kv_heads} sets of labels and offers.</p>;
}

function Heads({ W }: Props) {
  const scope = headScope(W);
  const choiceState = useHeadLook(s => s.look);
  useEffect(() => () => useHeadLook.setState({ look: null }), []);
  if (!W.ins) return waiting;
  const d = W.ins;
  const choice = choiceState?.key === scope ? choiceState.head : null;
  const rowIndices = W.rows.map(r => r.i);
  const matrix = buildHeadsMatrix(d.heads, d.heads_rows, W.T, rowIndices);
  const h = d.heads.find(x => x.head === choice) ?? d.heads.find(x => x.head === d.head) ?? d.heads[0];
  if (!h) return <p className="w-note" role="status">Head summary data is unavailable for this layer.</p>;
  const isFollowing = h.head === d.head;
  const setPreview = (head: number) => useHeadLook.setState({ look: { key: scope, head } });

  const { visible: listed, hiddenCount } = selectHeadSlice(d.heads.map(x => x.head), h.head, d.head, 9);
  return <>
    <ul className="wq-heads" aria-label="What each head looks at most">
      {listed.map(head => d.heads.find(x => x.head === head)!).map(x => <li key={x.head}>
        <button type="button" className={x.head === d.head ? "is-following" : ""} aria-pressed={x.head === h.head} onClick={() => setPreview(x.head)}>
          <span>Head {x.head}</span><b><bdi>{W.name(x.top.i)}</bdi></b>
          <span className="wl-track"><span aria-hidden="true"><i style={{ width: `${Math.max(0, Math.min(1, x.top.w)) * 100}%` }} /></span><b>{pct(x.top.w)}</b></span>
        </button>
      </li>)}
    </ul>
    <Line>{matrix.singleHead ? "This layer asks one question." : "Each head asks its own question."} Head <b>{h.head}</b>{isFollowing && !matrix.singleHead && ", the one we follow,"} looks most at <b>{place(W, h.top.i)}</b>: <b>{pct(h.top.w)}</b>.</Line>
    {!matrix.singleHead && (
      <div className="wl-head-pick" role="group" aria-label="Look at another head">
        <span className="w-note">Head</span>
        {d.heads.map(({ head }) => (
          <button
            key={head}
            type="button"
            className={head === d.head ? "is-following" : ""}
            aria-pressed={h.head === head}
            aria-label={`Look at head ${head}${head === d.head ? " (the one we follow)" : ""}`}
            onClick={() => setPreview(head)}
          >
            {head}
          </button>
        ))}
      </div>
    )}
    <div className="wl-head-actions">
      {matrix.singleHead ? (
        <span className="w-note">This layer has a single head (head {h.head}).</span>
      ) : isFollowing ? (
        <span className="w-note">{hiddenCount > 0 && `The list shows ${listed.length} of ${d.heads.length} heads. `}Looking at another head changes nothing until you follow it.</span>
      ) : (
        <>
          <button type="button" className="w-button" disabled={W.j.locked} onClick={() => W.openLayer(d.slot, h.head)}>
            Follow head {h.head} instead
          </button>
          <span className="w-note">The other steps still follow head {d.head}.</span>
        </>
      )}
    </div>
    {!matrix.singleHead && d.heads.some(hd => hd.top && (hd.top.i === 0 || W.j.flow.tokens[hd.top.i]?.special)) && (
      <p className="w-note">Heads with nothing to find often rest on the first token.</p>
    )}
    <Extra title="Where does every head look?">
      {!matrix.hasDecoded && <p className="w-note" role="status">The shares of each token are missing here and marked “—”. The top token of each head is still exact.</p>}
      <div className="wl-grid-scroll">
        <div className="wl-grid wl-heads" role="group" aria-label="Share of each token in each head">
          <div className="w-note"><span>Head</span>{W.rows.map(r => <small key={r.i} title={place(W, r.i)}>{r.i + 1}</small>)}<span>Looks most at</span></div>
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
        A stronger blue means a larger share{matrix.quantized ? ", rounded a little" : ""}.
        {matrix.rows.some(hr => hr.winnerOutsideRows) && " ↗ marks a head whose top token is not among the ones shown."}
        {matrix.isPartial && ` Showing ${W.rows.length} of ${W.T} tokens.`}
      </p>
    </Extra>
    <Extra title="See it in 3D"><Heads3D W={W} matrix={matrix} previewHead={h.head} followedHead={d.head} onPreviewHead={setPreview} /></Extra>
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
  const towardSum = parts ? sum(parts.map(p => p.toward)) : null;
  const hasBias = o.bias_norm !== null && o.bias_norm > 0;
  const maxToward = parts ? peak(parts.map(p => p.toward)) : 1;
  const maxJoined = peak(o.joined_norms);

  const oneScale = peak(o.joined.flat());
  return <>
    <Made via={dims.heads > 1 ? "one more learned table mixes them into" : "one more learned table turns it into"} from={
      <div className="wq-blocks" role="group" aria-label="The answer of each head">
        {o.joined.map((values, h) => <button key={h} type="button" aria-pressed={h === selected} aria-label={`Answer of head ${h}`} onClick={() => setHead(h)}>
          <BidiStrip label={`Head ${h}`} values={values} scale={oneScale} color={h === selected ? orange : "var(--fi-ink)"} /><small>{h}</small>
        </button>)}
      </div>}>
      <ListRow name={`Update for ${W.last}`} note={`${W.dim} numbers`} values={o.strip} color={orange} />
    </Made>
    <Line>{dims.heads > 1 ? <>{dims.heads} heads gave {dims.head_dim} numbers each. One more table makes one list of {W.dim} numbers, the same length as the notes. This is the <b>update</b>.</>
      : <>The head gave {dims.head_dim} numbers. One more table makes a list of {W.dim} numbers, the same length as the notes. This is the <b>update</b>.</>}</Line>
    {checks.heads_sum === false && <p className="w-note" role="status">After the edit, the table’s sum no longer matches the update.</p>}
    {checks.heads_sum === null && <p className="w-note" role="status">What each head adds after the table is not available here.</p>}
    <Extra title={dims.heads > 1 ? "How much does each head add?" : "How much does the head add?"}>
    <div className="w-join-heads" role="group" aria-label="Inspect each head contribution">
      <div className="w-join-heads-head">
        <span><b>{parts && checks.heads_sum ? "How far each head pushes the update" : parts ? "Size of each head’s part, after the table" : "Size of each head’s answer, before the table"}</b> ({dims.heads} {dims.heads === 1 ? "head" : "heads"})</span>
        <span className="w-note">
          {parts && checks.heads_sum && towardSum !== null
            ? `Together ${fmt(towardSum, 3)}${hasBias ? " plus the offset" : ""}, size of the update ${fmt(o.norm, 3)}`
            : `Size of the full update ${fmt(o.norm, 3)}`}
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
      {part ? <> After the table its part has size <b>{fmt(part.norm)}</b>{checks.heads_sum ? <>, pushing <b>{part.toward >= 0 ? "+" : ""}{fmt(part.toward)}</b> along the update</> : " (after an edit, so it does not match the update)"}.</> : " Its part after the table is not available here."}
    </p>
    </Extra>
    <Extra title="See it in 3D">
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
    </Extra>
  </>;
}

function Add({ W }: Props) {
  const scope = `${W.ins?.slot ?? W.opened.slot}:${W.ins?.head ?? W.opened.head}:${W.pos}:${W.T}`;
  const [idxState, setIdxState] = useState<{ key: string; n: number } | null>(null);
  if (!W.ins) return waiting;
  const { pre, attn, mid, sample } = W.ins.stream;
  const triples = sample.map(([b, u, a]) => [b, u, a] as [number, number, number]);
  const n = idxState?.key === scope && idxState.n < triples.length ? idxState.n : 0;
  const scale = peak([...pre.strip, ...attn.strip, ...mid.strip]), edited = !checkSampleEquality(triples).allMatch;
  return <>
    <div className="wq-sum">
      <ListRow op="" name="Notes before" values={pre.strip} scale={scale} />
      <ListRow op="+" name="What came back" values={attn.strip} color={orange} scale={scale} />
      <ListRow op={edited ? "" : "="} name="Notes after" values={mid.strip} scale={scale} />
    </div>
    <Line>{first(W.last)} keeps its old notes and adds what came back, number by number. {!W.ins.checks.mix ? "An edit changed what this head gave." : W.best && <>In head {W.opened.head}, the largest share came from {W.best.i === W.pos ? "the token itself" : <b>{W.bestName}</b>}.</>}{edited && W.ins.checks.mix && " An edit changed this sum."}</Line>
    <Extra title="Does the next-token guess change?">
      <div className="wl-guesses">{[pre, mid].map(({ top: [g] }, i) => g && <div key={i}><small>Best guess {i ? "after" : "before"}</small>
        <b>{quotedWord(g.text)}</b> {pct(g.p)}</div>)}</div>
    </Extra>
    <Extra title="See it in 3D">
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
      editNote={!W.ins.checks.mix ? "An edit changed what came back before or during this addition." : undefined}
    />
    </Extra>
  </>;
}

const steps: Views = {
  level: {
    plain: () => "Level the lists",
    term: W => W.j.model.norm,
    lead: true,
    fold: "Why level the lists first?",
    head: () => ["First, level the volume.", "Big numbers can drown out small ones."],
    why: W => {
      const sizes = W.more?.levels.before;
      return <>A token with big notes could win a comparison just by being loud. {sizes && Math.min(...sizes) > 0 && Math.max(...sizes) / Math.min(...sizes) >= 2 &&
        <>Here the largest list is {spread(sizes)} the size of the smallest.</>}</>;
    },
    what: W => W.ins && <>{W.j.model.norm} {W.j.model.norm === "LayerNorm" ? "subtracts each list’s average, rescales the list by its own size, then" : "rescales each list by its own size, then"} applies learned settings. For {W.last}, the size goes from <b>{fmt(W.ins.norm1.before, 1)} to {fmt(W.ins.norm1.after, 1)}</b>.{W.T > 1 && W.more && !W.more.empty && <> Across all {W.T} tokens, sizes run from {size(Math.min(...W.more.levels.before))} to {size(Math.max(...W.more.levels.before))} before, and from {size(Math.min(...W.more.levels.after))} to {size(Math.max(...W.more.levels.after))} after.</>}</>,
    next: W => W.has.several ? `How much should ${W.last} take from each token?` : `How can ${W.last} say what it needs?`,
    picture: Level,
    exact: W => <><Where W={W} /><NormMath W={W} /></>,
  },
  equal: {
    plain: () => "Split evenly",
    term: () => "Equal shares",
    lead: true,
    fold: "Why not split evenly?",
    head: () => ["First idea. Take a little of everything.", "The important bits get lost."],
    why: W => <>How much should {W.last} take from each token? The simplest rule is to split attention evenly, <b>{equal(W.T)} each</b>.</>,
    what: W => {
      const other = W.rows.find(r => r.i !== W.best?.i && r.name.toLowerCase() === "“the”") ??
        W.rows.find(r => r.i !== W.best?.i && r.name !== W.bestName);
      return <>{other ? <>Then {other.name} counts as much as {W.bestName}.</> : "Then every place counts the same."} Even if one token holds the clue, it gets no extra say.</>;
    },
    next: W => `What about tokens most like ${W.last}?`,
    picture: ({ W }) => <>
      <p className="w-note">Only an idea — the model does not do this.</p>
      <Bars W={W} title="If all got the same" values={Array(W.T).fill(1 / W.T)} format={() => equal(W.T)} highlight={W.best?.i} />
      <Line>100% split over {W.T} tokens is about <b>{equal(W.T)} each</b>. {W.best && <>{first(W.bestName)} would count no more than any other.</>}</Line>
      <Legend items={[{ color: blue, label: `Where head ${W.opened.head} really looks most` }]} />
    </>,
    exact: W => <><Where W={W} /><p>Share = 1 ÷ number of tokens. Here 1 ÷ {W.T} ≈ {fine(1 / W.T)} per token, including {W.me} itself.</p></>,
  },
  alike: {
    plain: () => "Pick the closest match",
    term: () => "Likeness",
    lead: true,
    fold: "Why not take the most alike?",
    head: W => ["Second idea. Look for a match.", W.twin !== null && W.twin !== W.pos && W.name(W.twin) === W.me ? (W.lastIsBreak ? "It finds another line break." : `It finds another ${W.name(W.twin)}.`) : "Is similar always useful?"],
    why: W => <>Instead of treating every token alike, {W.last} could look for notes that point the same way as its own.</>,
    what: W => W.more && W.twin !== null && W.best && <>
      The closest other token is <b>{place(W, W.twin)}, {pct(W.more.alike[W.twin])} alike</b>. {W.best.i === W.twin
        ? "This time it is also the head’s choice. That won’t always work."
        : <>The head looks most at {W.best.i === W.pos ? "itself" : W.bestName} ({pct(W.more.alike[W.best.i])} alike).</>} What a token is and what it needs can be different.
    </>,
    next: () => "How can it say what it needs?",
    picture: ({ W }) => W.more && W.twin !== null ? <>
      <p className="w-note">Only an idea — the model does not do this.</p>
      <Bars W={W} title={`How alike to ${W.me}`} values={W.more.alike} format={pct} highlight={W.best?.i} twin={W.twin} scale={1} />
      <Line>The most alike is {place(W, W.twin)}. {W.best && (W.best.i === W.twin ? <>This time the head picks it too, but that won’t always work.</> : <>But the head looks most at <b>{W.best.i === W.pos ? "the token itself" : W.bestName}</b>. Being alike is not the same as being useful.</>)}</Line>
      <Legend items={[{ color: "var(--fi-ink)", label: "Most alike" }, W.best?.i !== W.twin && { color: blue, label: `Where head ${W.opened.head} really looks most` }]} />
      <p className="w-note">Alike is not a share.</p>
    </> : waiting,
    exact: W => W.more && W.twin !== null && <>
      <Where W={W} />
      <p>Cosine similarity = sum of matching entries multiplied in pairs, divided by the two list sizes multiplied together.</p>
      <p>For {place(W, W.twin)} and {place(W, W.pos)} the result is {fine(W.more.alike[W.twin])}. The scale runs from −1 (opposite) to 1 (same direction). This is a comparison, not a share.</p>
    </>,
  },
  query: {
    plain: () => "Ask a question",
    term: () => "Query",
    lead: true,
    fold: "Why does a token ask?",
    head: () => ["Write down a question.", <>That’s the <Info term="query">query</Info>.</>],
    why: W => <>The notes describe {W.last}. To look for something different, it needs a way to say “here’s what would help me next.”</>,
    what: W => W.more && <>A learned table turns those notes into a question made of <b>{W.more.query.length} numbers</b>. We can’t read it as words, but we can see where it leads. Head {W.opened.head} looks most at {W.best?.i === W.pos ? "the token itself" : W.bestName}.</>,
    next: () => "A question to whom?",
    picture: Query,
    exact: W => W.more && <>
      <Where W={W} turned={false} />
      <p>Query = question table × {W.has.norm ? "levelled " : ""}notes{W.ins?.biases?.includes("q") && " + offset"}. This head uses {W.more.query.length} rows of {W.dim} learned numbers.</p>
      <p>The question starts with {sample(W.more.query)} The bars for the notes show averages of groups of entries. Each list of bars has a scale of its own.</p>
    </>,
  },
  key: {
    plain: () => "Look at the label",
    term: () => "Key",
    lead: true,
    fold: "Why does a token need a label?",
    head: () => ["Each token needs a label.", <>That’s the <Info term="key">key</Info>.</>],
    why: W => <>How could {W.last} find a useful token? Give each one a label saying “here’s what I can help with.” The question can then be compared with every label.</>,
    what: W => W.more && <>{W.has.several ? `All ${W.T} tokens make labels, even ${W.last}.` : `${W.last} makes a label of its own.`} A different table writes it in <b>{W.more.query.length} numbers</b>, just enough to line up with the question.</>,
    next: () => "Once found, what does a token give?",
    picture: Key,
    exact: W => W.ins && W.match && W.more && <>
      <Where W={W} sel turned={false} />
      <p>Key = label table × {W.has.norm ? "levelled " : ""}notes{W.ins.biases?.includes("k") && " + offset"}. Each row reads {W.dim} numbers from the token being labelled.</p>
      <p>Question from {W.me} begins with {sample(W.more.query)}</p>
      <p>Label on {W.name(W.sel)} begins with {sample(original(W.match.key, W.ins, W.sel))}</p>
    </>,
  },
  value: {
    plain: () => "What it offers",
    term: () => "Value",
    lead: true,
    fold: "Why is the offer a list of its own?",
    head: () => ["A label helps you find it.", <>The <Info term="value">value</Info> is what you take.</>],
    why: () => "You find a book by its spine. What you came to read is inside. A token needs a separate list for what it has to offer.",
    what: W => <>The <b><Info term="query">query</Info></b> asks. The <b className="wl-key"><Info term="key">key</Info></b> helps decide how much to take. Only the <b className="wl-value"><Info term="value">value</Info></b> goes into the answer. {W.name(W.sel)} has {W.ins?.dims.head_dim} numbers to offer.</>,
    next: () => "Where do the three lists come from?",
    picture: Value,
    exact: W => W.match && <>
      <Where W={W} sel turned={false} />
      <p>Value = offer table × {W.has.norm ? "levelled " : ""}notes{W.ins?.biases?.includes("v") && " + offset"}. For {W.name(W.sel)} it begins with {sample(W.match.value)}</p>
      <p>Size = square root of the sum of the squares ≈ {fine(Math.hypot(...W.match.value))}.</p>
    </>,
  },
  tables: {
    term: () => "Learned tables",
    lead: true,
    fold: "How can one list do three jobs?",
    head: () => ["Three jobs, three tables.", "Watch one number being made."],
    why: () => "How can the same notes ask, label and offer? Each table reads them with different weights, numbers adjusted during training to improve guesses.",
    what: W => <>One row makes one number. Multiply each of the <b>{W.dim} notes</b> by the weight beside it, then add the products{W.ins?.biases?.includes("q") && " and the learned offset"}. Try a different row of the question table.</>,
    next: W => W.has.rope ? "Does it matter where a token stands?" : "Does the label fit the question?",
    picture: Table,
    exact: W => {
      const m = W.more?.made;
      if (!m) return "Each entry is a sum of products. This table’s weights are unavailable.";
      const p = m.parts[0];
      return <>
        <Where W={W} turned={false} />
        <p>The picture starts with number {m.n + 1} of the question, called q[{m.n}] when counting from 0. It shows the {m.parts.length} largest products. Its largest product is {fine(p.x)} × {paren(p.w)} ≈ {fine(p.product)}.</p>
        <p>{[...m.parts.map(x => x.product), ...(m.rest_n ? [m.rest] : []), ...(m.bias ? [m.bias] : [])].map((v, i) => i ? signed(v) : fmt(v))} ≈ <b>{fine(m.total)}</b>. {m.rest_n > 0 && `The other ${m.rest_n} products are grouped as ${fmt(m.rest)}.`}</p>
      </>;
    },
  },
  position: {
    plain: () => "Add order",
    term: () => "Position (RoPE)",
    lead: true,
    fold: "Why do places matter?",
    head: () => ["Order matters.", "Turn the question and label by place."],
    why: () => "“Dog bites man” and “man bites dog” use the same words. A comparison needs a way to tell how far one token stands from another.",
    what: W => W.ins && <>This model uses rotary position embedding, or <b>RoPE</b>. Pair the numbers like {W.ins.rope.n_pairs} clock hands, some fast, some slow. Each place turns them a little further. Move both tokens together and the gap stays the same. The <b className="wl-value">offer</b> stays as it was.</>,
    next: () => "Does the label fit the question?",
    picture: Position,
    exact: W => {
      const r = W.ins?.rope, p = r?.pairs?.[0], before = W.more?.unplaced;
      return r && p && <>
        <Where W={W} sel />
        <p>Rotary position embedding (RoPE) turns a pair by place × speed. At place {r.position}, the first turn is {r.position} × {fine(p.per_token)} ≈ {fine(p.angle)} radians.</p>
        <p>(x, y) becomes (x cos θ − y sin θ, x sin θ + y cos θ). For {W.me}, ({p.before.map(fine).join(", ")}) becomes ({p.after.map(fine).join(", ")}).</p>
        {before && W.match && W.ins?.checks.attention && <p>Without these turns {W.name(W.sel)} would get {pct(before[W.sel])} of this head’s attention. With them it gets {pct(W.match.w)}.</p>}
      </>;
    },
  },
  score: {
    plain: () => "Check one fit",
    term: () => "One match",
    lead: true,
    fold: "How does a sum measure the fit?",
    head: () => ["Does the label fit?", "Multiply in pairs, then add."],
    why: () => "We need one number for how well a label answers the question. Big numbers in the same places, pointing the same way, should count most.",
    what: W => W.match && <>Multiply each pair. Matching signs add to the fit, opposite signs take away. For {W.name(W.sel)}, all {W.match.products.length} products add up to <b>{fmt(W.match.dot, 1)}</b>.</>,
    next: W => W.has.several ? "What does such a sum mean?" : "How does the sum become a score?",
    picture: Score,
    exact: W => W.match && <>
      <Where W={W} sel turned />
      <p>Dot product = sum of question × label across all {W.match.products.length} places{W.has.rope && ", after turning"}.</p>
      <p>The first pair gives {fine(W.match.query[0])} × {paren(W.match.key[0])} ≈ {fine(W.match.products[0])}. Add the rest ({fine(W.match.dot - W.match.products[0])}) to get {fine(W.match.dot)}.</p>
    </>,
  },
  reach: {
    plain: () => "See the fit as height",
    term: () => "Reach",
    lead: true,
    fold: "What does the sum mean?",
    head: () => ["See the fit as a height.", "Up is the question’s direction."],
    why: W => <>That sum of {W.ins?.dims.head_dim} products is hard to picture. Think of each list as an arrow. How far does the <b className="wl-key">label</b> reach along the question?</>,
    what: W => W.match && W.more && W.more.reach.keys[W.sel] && <>For {W.name(W.sel)}, the height is <b>{fmt(W.more.reach.keys[W.sel][0])}</b>. Multiply it by the question’s length, {fmt(W.more.reach.size, 1)}, and you get the same sum, <b>{fmt(W.match.dot, 1)}</b>. Higher means a better fit.</>,
    next: () => "And all the other tokens?",
    picture: Reach,
    exact: W => W.more && W.match && W.more.reach.keys[W.sel] && <>
      <Where W={W} sel turned />
      <p>Projection = dot product ÷ length of the question. {W.more.reach.size ? `${fine(W.match.dot)} ÷ ${fine(W.more.reach.size)} ≈ ${fine(W.more.reach.keys[W.sel][0])}.` : "A zero question has no direction. All fits are zero."}</p>
      <p>In 3D only the height is exact. The other {Math.max(0, (W.ins?.dims.head_dim ?? 1) - 1)} directions are squeezed into the two sideways ones. The offer plays no part.</p>
    </>,
  },
  scores: {
    plain: () => "Score each token",
    term: () => "Scaled scores",
    lead: true,
    fold: "Why make the scores smaller?",
    head: () => ["One score per token.", "Soften the differences."],
    why: () => "More pairs can make bigger sums. A big lead can leave almost nothing for the other tokens, making it hard to learn from them.",
    what: W => W.ins && W.best && <>{standard(W.ins) ? <>Divide every sum by the square root of {W.ins.dims.head_dim}, about {fmt(divisor(W.ins))}.</> : <>This run scales each sum by {fmt(W.ins.query.scale, 4)}.</>} Each result is a <b><Info term="score">score</Info></b>. For {W.bestName}, <b>{fmt(W.best.dot, 1)} becomes {fmt(W.best.score)}</b>.</>,
    next: W => W.has.causal ? "May it look at every token?" : "How do scores become shares?",
    picture: Scores,
    exact: W => {
      if (!W.ins || !W.best) return null;
      const rawSoft = softmaxByScore(W.ins.query.keys, true);
      const scaledSoft = softmaxByScore(W.ins.query.keys, false);
      return <>
        <Where W={W} turned />
        <p>Score = dot product ÷ √(numbers per head){!standard(W.ins) && " × scale setting"}.</p>
        <p>{fine(W.best.dot)} ÷ √{W.ins.dims.head_dim}{!standard(W.ins) && ` × ${fine(scaleFactor(W.ins))}`} ≈ {fine(W.best.score)}.</p>
        <p>{scaledSoft.allBlocked ? "All tokens are blocked." : <>Softmax by scaled score gives {place(W, W.best.i)} {fine(scaledSoft.shares[W.best.i] * 100)}%. Without scaling, softmax by raw dot gives {fine(rawSoft.shares[W.best.i] * 100)}%.</>}</p>
        {!W.ins.checks.attention && <p>An edit changed this head’s recorded shares; the head actually used {fine(W.best.w * 100)}% on {place(W, W.best.i)}.</p>}
      </>;
    },
  },
  mask: {
    plain: () => "Hide later tokens",
    term: () => "Causal mask",
    lead: true,
    fold: "Why may no token look ahead?",
    head: () => ["No looking ahead.", "Cross out later tokens."],
    why: () => "In training, every token predicts the next one at once. Seeing even one place ahead would give the answer away.",
    what: W => <>The causal mask sets later scores to minus infinity, so they get no share. Doing this before the shares lets the remaining tokens add up to 100%. {W.last} is last, so it has no later tokens to cross out. {W.has.several && "Try an earlier row."}</>,
    next: () => "How do scores become shares?",
    picture: Mask,
    exact: W => W.ins && <>
      <Where W={W} />
      <p>This layer’s mask is {W.ins.mask.causal ? "on (causal mask)" : "off"}. Keep the score when the token is allowed, otherwise use −∞. Its weight becomes e<sup>−∞</sup> = 0. Do this before dividing up the shares so the rest still get 100% together.</p>
      <p>For {W.me}, {W.ins.query.keys.filter(k => !k.allowed).length} of {W.T} scores are blocked.{W.ins.mask.window && ` The window covers ${W.ins.mask.window} places.`}{!!W.ins.mask.hidden.length && " Hidden tokens are also excluded unless looking at themselves."}</p>
    </>,
  },
  shares: {
    plain: () => "Turn scores into shares",
    term: () => "Softmax",
    lead: true,
    fold: "How does a score become a share?",
    head: W => ["From scores to shares.", W.best ? `${W.bestName} gets ${pct(W.best.w)}.` : ""],
    why: () => "Scores can be negative. They don’t add up to any fixed amount. We need shares that never go below zero and add up to 100%.",
    what: W => <><b><Info term="softmax">Softmax</Info></b> gives a token about 2.7 times the weight of one scoring a point less. Divide each weight by the total of all {W.T} to get its share, so every score affects every share. <ShareGap W={W} /> This is attention to tokens in the text, not the chance of the next token. {!!W.picks.length && <>You picked {W.picks.slice(0, 4).map(i => W.name(i)).join(", ")}{W.picks.length > 4 && ` and ${W.picks.length - 4} more`}. Head {W.opened.head} looks most at <b>{W.bestName}</b>.</>}</>,
    next: () => "What does it do with these shares?",
    value: W => W.best && pct(W.best.w),
    picture: Shares,
    exact: W => {
      if (!W.ins || !W.best) return null;
      const { high, weights, total, shares, allBlocked } = softmax(W.ins), k = W.best;
      const summary = subsetShareSummary(W.ins.query.keys.map(x => x.w), W.rows.map(r => r.i));
      return <>
        <Where W={W} />
        <p>Weight = e<sup>score − highest allowed score</sup>. Subtracting the same number keeps the ratios and avoids huge values. Blocked tokens are excluded before summing.</p>
        {allBlocked ? <p>All tokens are blocked; no softmax share can be formed.</p> : <p>For {place(W, k.i)}, {k.allowed ? <>e<sup>{fine(k.score)} − {paren(high)}</sup></> : "0 (blocked)"} ÷ {fine(total)} ≈ {fine(weights[k.i])} ÷ {fine(total)} ≈ {fine(shares[k.i] * 100)}%.</p>}
        <p>Across all {summary.totalCount} tokens, recorded shares sum to {fine(summary.totalSum * 100)}%{summary.isPartial ? ` (${fine(summary.shownSum * 100)}% shown, ${fine(summary.omittedSum * 100)}% in the tokens not shown).` : "."}</p>
        {!W.ins.checks.attention && <p>After edits, the recorded share used by the head for {place(W, k.i)} is {fine(k.w * 100)}%.</p>}
      </>;
    },
  },
  take: {
    plain: () => "Add up the offers",
    term: () => "Weighted sum",
    lead: true,
    fold: "How do shares become an answer?",
    head: W => [W.best ? `Take ${pct(W.best.w)} of the offer from ${W.bestName}.` : "Take a share of each offer.", W.has.several ? "Add up the parts." : "One token gives the whole answer."],
    why: () => <>A share tells us how much to take. Now we need the content itself, the <b className="wl-value">value</b>.</>,
    what: W => W.ins && <>Multiply each offer by its share, then add entry by entry. One list of <b>{W.ins.dims.head_dim} numbers</b> comes back to {W.last}.{W.best?.i !== W.pos && <> This is where something from {W.bestName} reaches it.</>}</>,
    next: W => W.has.heads ? "Is one question enough?" : "How does it get into the notes?",
    picture: Take,
    exact: W => W.ins && W.match && <>
      <Where W={W} sel />
      <p>Answer = sum of share × value. First entry from {W.name(W.sel)} gives {fine(W.match.w)} × {paren(W.match.value[0])} ≈ {fine(W.match.w * W.match.value[0])}.</p>
      <p>Including all {W.T} tokens gives {fine(W.ins.query.mixed[0])}. The whole list has size {fine(W.ins.query.mixed_norm)}. Sizes don’t simply add up, because the lists point different ways. In 3D only the distance along the finished answer is exact. The sideways directions are squeezed together.{!W.ins.checks.mix ? ` An edit changed the head output size from ${fine(W.ins.query.mixed_norm)} to ${fine(W.ins.query.used_norm)}.` : ""}</p>
    </>,
  },
  heads: {
    plain: () => "Ask several questions",
    term: W => `${W.j.model.heads} heads`,
    lead: true,
    fold: "Why more than one head?",
    head: W => ["One question can miss a clue.", `Ask ${W.j.model.heads} at once.`],
    why: W => <>One search brings back just one mixture. {W.last} might need several kinds of clues, like the topic and the token right before it.</>,
    what: W => {
      const d = W.ins;
      if (!d) return null;
      const active = d.heads.find(h => h.head === d.head);
      const group = active ? d.heads.filter(h => h.kv_head === active.kv_head) : [];
      return <>Each search is a <b><Info term="head">head</Info></b> with its own question table. Heads learn what to ask during training. {group.length > 1 && <>Here {group.length} heads share each set of labels and offers, so there’s less to remember.</>}</>;
    },
    next: W => `What happens to ${W.j.model.heads} answers?`,
    value: W => `head ${W.opened.head}`,
    picture: Heads,
    exact: W => {
      if (!W.ins) return null;
      return <>
      <Where W={W} />
      <HeadSet W={W} />
      <p>The squares and the 3D bars show shares sent in 8 bits each, so they are rounded a little. A missing share is marked, never shown as 0%. The top token of each head and its percentage are exact and cover all {W.T} tokens, even ones that are not shown.</p>
    </>;
    },
  },
  join: {
    plain: () => "Combine the heads",
    term: () => "Output table",
    lead: true,
    fold: "Why one more table?",
    head: W => [W.has.heads ? `${W.j.model.heads} answers become one.` : "One answer.", "Write it in the language of the notes."],
    why: W => W.has.heads ? <>Each head gives {W.ins?.dims.head_dim} numbers in a language of its own. The notes have {W.dim} entries with the same job across heads.</>
      : <>The head gives {W.ins?.dims.head_dim} numbers in a language of its own. The notes are {W.dim} numbers, and every part of the model reads them the same way.</>,
    what: W => W.ins && <>{W.has.heads && <>Lay the answers end to end, <b>{W.ins.dims.heads} × {W.ins.dims.head_dim} = {W.ins.dims.heads * W.ins.dims.head_dim}</b>. </>}One more learned table {W.has.heads ? "mixes" : "turns"} them into an update that fits the notes.</>,
    next: () => "Does it replace the notes?",
    picture: Join,
    exact: W => {
      const d = W.ins, o = d?.output;
      if (!d || !o) return null;
      const subLen = o.joined[0]?.length ?? 0, pooled = subLen < d.dims.head_dim, stripPooled = o.strip.length < W.dim;
      const towardSum = o.parts ? sum(o.parts.map(p => p.toward)) : null;
      return <>
        <Where W={W} />
        <p>{d.dims.heads} × {d.dims.head_dim} = {d.dims.heads * d.dims.head_dim} numbers go in, {W.dim} come out.</p>
        <p>Update = output table ({W.dim} rows × {d.dims.heads * d.dims.head_dim} columns) × joined list{o.bias_norm !== null && ` + offset (size ${fine(o.bias_norm)})`}. {pooled ? `${d.dims.heads > 1 ? "Each" : "The"} head’s ${d.dims.head_dim} numbers are averaged into ${subLen} bars` : `${d.dims.heads > 1 ? "Each" : "The"} head’s numbers are all shown`}, and {stripPooled ? `the update’s ${W.dim} numbers into ${o.strip.length} bars` : "so are the update’s"}.</p>
        {o.parts && d.checks.heads_sum === true && towardSum !== null && <p>{o.parts.length > 1 ? "How far each head pushes along the update, in head order" : "How far the head pushes along the update"}: {o.parts.map(p => fmt(p.toward, 3)).join(", ")}. Sum = {fine(towardSum)}{o.bias_norm ? ` (plus the offset)` : ""}, and the update has size {fine(o.norm)}.</p>}
        {d.checks.heads_sum === false && <p>Edited run: the output table alone does not give the recorded update (size {fine(o.norm)}).</p>}
        {d.checks.heads_sum === null && <p>What each head adds after the table is not available for this layer. The sizes before the table are shown instead.</p>}
      </>;
    },
  },
  add: {
    plain: () => "Add to the notes",
    term: () => "Add",
    lead: true,
    fold: "Why keep the old notes?",
    head: () => ["Keep the old notes.", "Add what came back."],
    why: W => <>If each layer replaced the notes, it would have to copy everything worth keeping. {W.last} needs a way to hold on to what it already knows.</>,
    what: W => <>Add the update one entry at a time. {W.last} keeps its earlier work and gains the result of {W.has.heads ? `all ${W.j.model.heads} searches` : "the search"}.</>,
    next: () => "What does it make of what it gathered?",
    picture: Add,
    exact: W => {
      if (!W.ins) return null;
      const { pre, attn, mid, sample } = W.ins.stream;
      const triples = sample.map(([b, u, a]) => [b, u, a] as [number, number, number]);
      const check = checkSampleEquality(triples);
      const ang = formatAngleBetween(attn.cos, attn.angle_deg);
      return <>
        <Where W={W} />
        <p>Sizes: {fine(pre.norm)} before, {fine(attn.norm)} for the update, {fine(mid.norm)} after. Sizes don’t simply add up, because the lists point different ways. {ang.summary}</p>
        <p>{pre.strip.length < W.dim ? `The bars average the ${W.dim} numbers into ${pre.strip.length} groups. ` : ""}The first {triples.length} of {W.dim} numbers, exactly:</p>
        {!check.allMatch && <p><b>Edited run:</b> in at least one place, before + update is not after (largest difference {fine(check.maxDiff)}).</p>}
        {triples.map(([a, b, c], i) => <p key={i}>#{i + 1}: {fine(a)} + {paren(b)} {check.mismatches[i] ? "≠" : "≈"} <b>{fine(c)}</b></p>)}
        <p>The guesses show what the model would predict if it read out the notes directly at these two points.</p>
      </>;
    },
  },
};

/** Every step carries the same small path above its picture, so the reader always sees where it belongs. */
export const views: Views = Object.fromEntries(Object.entries(steps).map(([id, view]) => {
  const Picture = view.picture;
  return [id, { ...view, picture: ({ W }: Props) => <><Path W={W} at={id as StepId} /><Picture W={W} /></> }];
}));
