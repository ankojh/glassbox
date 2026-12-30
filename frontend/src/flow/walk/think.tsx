import { useState } from "react";
import { decode } from "../../api";
import { curveOf, decimalsFor, placesFor } from "../glass/mlpShared";
import { percent } from "../glass/moments";
import { namedWord, quotedWord } from "../glass/partShared";
import type { Guess, OpenMlp } from "../journey/data";
import { layerName } from "../layerOrder";
import type { Walk, Views } from "./data";
import { Addition, Switch, Waiting } from "./kit";
import { Extra, Key as Legend, Line } from "./StepFrame";
import { fmtSigned, groupVector } from "./math";
import { found } from "./plan";
import {
  BeforeAfterField3D,
  decodeMlp,
  FieldPicture,
  resolveNeuron,
  useDecodedMlp,
  Writers3D,
  type FieldWhich,
  type ResolvedNeuron,
} from "./think3d";
import { TowerPicture, TowerControls, type TowerProps } from "./tower3d";
import { checkSampleEquality, LayerTrend2D, LayerTrendControls, LayerTrendExplain, ResidualAddition, stopLabel } from "./residual3d";
import "./think.css";

type Props = { W: Walk };
const count = (n: number) => n.toLocaleString();
const num = (n: number, digits = 5) => String(+n.toPrecision(digits)).replace(/^-/, "−");
const short = (n: number) => fmtSigned(n, Math.abs(n) >= 1 ? 3 : 2);
const chance = (p: number) => (p === 1 ? "100%" : percent(p));
const guess = (g: Guess) => `${quotedWord(g.text)} · ${chance(g.p)}`;
const layer = (W: Walk, slot: number) => layerName(W.j.flow.layers, slot);
const marks = (W: Walk) => found(W.layers, W.pos, W.pieces, W.looks);
const winner = (W: Walk) => namedWord(W.j.flow.final.winner.text);
const gated = (W: Walk) =>
  W.mlp ? W.mlp.kind === "gated" : W.ins ? W.ins.mlp.kind === "gated" : W.j.model.gated;
const curve = (W: Walk) =>
  curveOf(W.mlp?.activation ?? W.ins?.mlp.activation ?? W.j.model.activation);

/** Honest fallback when the MLP has no single bank of neurons (e.g. MoE) or is still loading. */
function NoMlpNotice({ W }: Props) {
  if (W.ins?.mlp.kind === "other") {
    const { experts, top_k } = W.ins.mlp;
    return (
      <div className="wt-empty" role="status">
        {experts ? (
          <p>
            Layer {W.layer} is a <b>mixture of experts</b>: {count(experts)} smaller MLPs side by side, and a router picks{" "}
            {top_k === 1 ? "one of them" : `${top_k} of them`} for each token. Each token still works on its own notes,
            but there is no single neuron grid to open here.
          </p>
        ) : (
          <p>
            The MLP in layer {W.layer} uses a layout this walkthrough cannot open neuron by neuron. It still works on
            each token alone and adds its update to the notes.
          </p>
        )}
      </div>
    );
  }
  if (W.j.locked) return <p className="w-note" role="status">Rerun your change to inspect layer {W.layer}’s neurons.</p>;
  if (W.error) return <p className="w-note" role="alert">Could not load neurons for layer {W.layer}.</p>;
  if (W.mlpStatus === "unavailable") {
    return (
      <div className="wt-empty" role="status">
        <p>
          Per-neuron details are unavailable for layer {W.layer} (its weights may be missing or use a layout this
          walkthrough cannot open). The layer’s update is still shown where available.
        </p>
      </div>
    );
  }
  return <Waiting forWhat="the neurons" />;
}

/** Accessible keyboard + pointer neuron selector shared across widen, bend, and answers. */
function NeuronPicker({
  W,
  m,
  active,
}: {
  W: Walk;
  m: OpenMlp;
  active: ResolvedNeuron;
}) {
  const [jumpRaw, setJumpRaw] = useState("");
  const [jumpErr, setJumpErr] = useState<string | null>(null);
  const topIds = m.top.map((t) => t.n);
  const options = [...new Set([m.neuron.n, ...topIds, active.n])];

  const submitJump = (e: React.FormEvent) => {
    e.preventDefault();
    const raw = jumpRaw.trim();
    if (!raw) return;
    const parsed = Number(raw);
    if (!Number.isInteger(parsed) || parsed < 0 || parsed >= m.width) {
      setJumpErr(`Enter 0 to ${m.width - 1}.`);
      return;
    }
    setJumpErr(null);
    setJumpRaw("");
    W.j.setNeuron(parsed, W.opened.slot);
  };

  return (
    <div className="wt-picker-bar">
      <label className="w-word-picker">
        Neuron
        <select
          value={active.n}
          disabled={W.j.locked}
          onChange={(e) => W.j.setNeuron(+e.target.value, W.opened.slot)}
        >
          {options.map((id) => {
            const label =
              id === m.neuron.n
                ? `${id} (full trace)`
                : topIds.includes(id)
                  ? `${id} (top)`
                  : `${id}`;
            return (
              <option key={id} value={id}>
                {label}
              </option>
            );
          })}
        </select>
      </label>
      <form className="wt-jump" onSubmit={submitJump}>
        <label className="w-sr" htmlFor={`wt-jump-${W.step.id}`}>
          Jump to neuron index (0 to {m.width - 1})
        </label>
        <input
          id={`wt-jump-${W.step.id}`}
          type="number"
          inputMode="numeric"
          min={0}
          max={Math.max(0, m.width - 1)}
          step={1}
          disabled={W.j.locked}
          placeholder={`0–${m.width - 1}`}
          value={jumpRaw}
          onChange={(e) => {
            setJumpRaw(e.target.value);
            if (jumpErr) setJumpErr(null);
          }}
        />
        <button type="submit" className="w-quiet" disabled={W.j.locked}>
          Go
        </button>
      </form>
      {jumpErr && <span className="wt-jump-err" role="alert">{jumpErr}</span>}
      {!active.isDetailed && (
        <div className="wt-trace-note" role="status">
          <span>
            Full weight breakdown is loaded for neuron <b>{m.neuron.n}</b> only.
          </span>
          <button
            type="button"
            className="w-quiet"
            disabled={W.j.locked}
            onClick={() => W.j.setNeuron(m.neuron.n, W.opened.slot)}
          >
            Back to {m.neuron.n}
          </button>
        </div>
      )}
    </div>
  );
}

function Think({ W }: Props) {
  const { ins, best, pos } = W;
  if (!ins) return <Waiting forWhat="the layer’s numbers" />;
  const selfKey = ins.query.keys.find((k) => k.i === pos);
  if (!selfKey) return <p className="w-note" role="status">Attention paths are unavailable for this token.</p>;
  // Show a few paths into the same piece, including the strongest in this head.
  const keys = ins.query.keys
    .filter((k) => k.i !== pos && k.w > 0)
    .sort((a, b) => b.w - a.w)
    .slice(0, 3);
  const shown = [...keys, selfKey].sort((a, b) => a.i - b.i);
  const x = (i: number) => (400 * (i + 0.5)) / shown.length;
  const end = x(shown.length - 1);
  const topHit = best ?? selfKey;
  const labels = (
    <div className="wt-pieces">
      {shown.map((k) => (
        <span key={k.i} className={k.i === pos ? "wt-blue" : k.i === topHit.i ? "wt-warm" : ""}>
          {W.name(k.i)}
        </span>
      ))}
    </div>
  );
  return (
    <div className="wt-compare">
      <div className="wt-heading">
        <b>Attention</b>
        <span>Head {ins.head} gathers for {W.me}</span>
      </div>
      {labels}
      <svg
        viewBox="0 0 400 72"
        aria-label={`${W.me} gives ${chance(topHit.w)} of its attention to ${topHit.i === pos ? "itself" : W.name(topHit.i)}`}
        role="img"
      >
        {shown.map(
          (k, i) =>
            k.w > 0 && (
              <path
                key={k.i}
                d={`M${x(i)} 6 C${x(i)} 42 ${end} 24 ${end} 66`}
                fill="none"
                stroke={k.i === topHit.i ? "var(--fi-spark)" : "var(--fi-line)"}
                strokeWidth={1.4 + k.w * 5}
                strokeLinecap="round"
              />
            ),
        )}
        <circle cx={end} cy="66" r="5" fill="var(--fi-blue)" />
      </svg>
      <p className="wt-result">
        {chance(topHit.w)} from {topHit.i === pos ? "itself" : W.name(topHit.i)}
      </p>
      <div className="wt-heading">
        <b>MLP</b>
        <span>Each uses its own notes</span>
      </div>
      <svg viewBox="0 0 400 58" aria-hidden="true">
        {shown.map((k, i) => (
          <g
            key={k.i}
            stroke={k.i === pos ? "var(--fi-blue)" : "var(--fi-wire)"}
            fill="none"
            strokeWidth="2.5"
            strokeLinecap="round"
          >
            <path d={`M${x(i)} 50 V7 m-5 5 5 -5 5 5`} />
            <circle cx={x(i)} cy="28" r="5" fill="var(--fi-sheet)" />
          </g>
        ))}
      </svg>
      {labels}
      <Line>
        Attention gathers clues from other tokens; the <b>MLP</b> checks each token’s own notes separately.
      </Line>
      {(ins.mlp.kind === "other" || W.mlpStatus === "unavailable") && <NoMlpNotice W={W} />}
    </div>
  );
}

/** Flat signed overview of all neuron values, highlighting the selected neuron's group. */
function WidenFlat({
  values,
  selected,
  total,
  label,
}: {
  values: Float32Array;
  selected: number;
  total: number;
  label: string;
}) {
  const bins = Math.min(48, Math.max(1, values.length));
  const series = groupVector(values, bins);
  const grouped = series.values;
  const peak = Math.max(1e-9, ...grouped.map(Math.abs));
  const activeBin = Math.max(0, series.ranges.findIndex(([s, e]) => selected >= s && selected < e));
  const w = 440, h = 112, mid = h / 2, step = w / Math.max(1, grouped.length);
  return (
    <svg className="wt-widen-flat" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={label}>
      <line x1="0" y1={mid} x2={w} y2={mid} stroke="var(--fi-line)" strokeWidth="1" />
      {grouped.map((v, i) => {
        const len = Math.max(v === 0 ? 0 : 2, (Math.abs(v) / peak) * (mid - 10));
        const y = v >= 0 ? mid - len : mid;
        const fill = i === activeBin ? "var(--fi-spark)" : v >= 0 ? "var(--fi-blue)" : "var(--fi-wire)";
        return <rect key={i} x={i * step + 0.8} y={y} width={Math.max(1.5, step - 1.6)} height={len} rx="1.5" fill={fill} />;
      })}
    </svg>
  );
}

function Widen({ W }: Props) {
  const m = W.ins?.mlp.kind === "other" ? null : W.mlp;
  const dec = useDecodedMlp(m);
  const [which, setWhich] = useState<FieldWhich>("into");
  if (!m || !dec) return <NoMlpNotice W={W} />;
  const isGated = m.kind === "gated" && dec.content !== null;
  const activeWhich: FieldWhich = which === "content" && isGated ? "content" : "into";
  const active = resolveNeuron(m, dec, W.j.neuron);
  const shownVal = activeWhich === "content" ? active.up : active.gate;
  const vec = activeWhich === "content" && dec.content ? dec.content : dec.into;

  return (
    <>
      <div className="wt-heading">
        <b>{count(m.d_model)} notes</b>→<b className="wt-blue">{count(m.width)} neurons</b>
      </div>
      <WidenFlat
        values={vec}
        selected={active.n}
        total={m.width}
        label={`${count(m.width)} neurons grouped into bars. Neuron ${active.n} ${activeWhich === "content" ? "second sum" : "first sum"} is ${shownVal === null ? "missing" : short(shownVal)}.`}
      />
      <Line>
        Each of <b>{count(m.width)} neurons</b> mixes all {count(m.d_model)} notes into one sum, with its own learned weights. Neuron <b>{active.n}</b>’s{" "}
        {activeWhich === "content" ? "second sum" : "first sum"} for {W.me} is{" "}
        <b>{shownVal === null ? "—" : short(shownVal)}</b>
        {shownVal === 0 && " (exact zero)"}.
      </Line>
      <Legend items={[
        { color: "var(--fi-blue)", label: "Positive average" },
        { color: "var(--fi-wire)", label: "Negative average" },
        { color: "var(--fi-spark)", label: `Neuron ${active.n}’s group` },
      ]} />
      <Extra title="Pick another neuron">
        {isGated && (
          <Switch
            label="Widened table"
            value={activeWhich}
            onChange={setWhich}
            options={[
              { value: "into", label: "First sum (gate input)" },
              { value: "content", label: "Second sum (content)" },
            ]}
          />
        )}
        <NeuronPicker W={W} m={m} active={active} />
      </Extra>
      <Extra title="See it in 3D">
        <FieldPicture
          m={m}
          dec={dec}
          which={activeWhich}
          selected={active.n}
          onSelect={W.j.locked ? undefined : (id) => W.j.setNeuron(id, W.opened.slot)}
        />
      </Extra>
    </>
  );
}

function WidenSum({ W, m }: { W: Walk; m: OpenMlp }) {
  const dec = useDecodedMlp(m);
  const active = resolveNeuron(m, dec, W.j.neuron);

  // Never attach the dedicated `m.neuron` weight breakdown to a different selection.
  if (!active.isDetailed) {
    return (
      <>
        <p>
          Neuron <b>{active.n}</b> gives a first sum of{" "}
          <b>{active.gate === null ? "—" : num(active.gate)}</b>
          {active.up !== null && <> and a second sum of <b>{num(active.up)}</b></>}.
        </p>
        <p>
          The full input × weight breakdown is only loaded for neuron <b>{m.neuron.n}</b>. Select neuron {m.neuron.n} to inspect its row of learned weights.
        </p>
      </>
    );
  }

  const input = decode(m.input.list)?.data;
  const row = decode(m.neuron.into_row)?.data;
  if (!input || !row || input.length === 0) return <p>Weight breakdown data is unavailable for this layer.</p>;
  const n = m.neuron;
  const first = input[0] * row[0];
  const rest = n.gate - first - n.into_bias;
  const contentRow = n.up !== null ? decode(n.content_row)?.data : null;
  const cFirst = contentRow && contentRow.length > 0 ? input[0] * contentRow[0] : null;
  const cRest = n.up !== null && cFirst !== null ? n.up - cFirst - n.content_bias : null;

  return (
    <>
      <p>
        First sum = add up (note × learned weight) for each place
        {n.into_bias !== 0 && ", then add the bias"}.
      </p>
      <p>
        Neuron {n.n} starts with {num(input[0])} × {num(row[0])} ≈ {num(first)}. The other{" "}
        {count(input.length - 1)} products add up to about {num(rest)}.
      </p>
      <p>
        {num(first)} + ({num(rest)})
        {n.into_bias !== 0 && <> + ({num(n.into_bias)} bias)</>} ≈ <b>{num(n.gate)}</b>.
      </p>
      {n.up !== null && cFirst !== null && cRest !== null && (
        <p>
          Second sum (separate table): {num(cFirst)} + ({num(cRest)})
          {n.content_bias !== 0 && <> + ({num(n.content_bias)} bias)</>} ≈ <b>{num(n.up)}</b>.
          Keep both numbers for the next step.
        </p>
      )}
    </>
  );
}

function Equation({ active }: { active: ResolvedNeuron }) {
  const { gate, opened, up, act, productOk } = active;
  if (gate === null || opened === null || act === null) return null;
  const digits = up === null ? 0 : decimalsFor(opened, up, act, placesFor(act));
  const factor = (x: number) => fmtSigned(x, digits);
  const showResult = productOk === false ? act : (active.computed ?? act);
  return (
    <div className="wt-equation" aria-live="polite">
      <span>
        <small>First sum</small>
        {short(gate)}
      </span>
      <i aria-hidden="true">→</i>
      {up !== null && (
        <>
          <span>
            <small>Gate</small>
            {factor(opened)}
          </span>
          <i aria-hidden="true">×</i>
          <span>
            <small>Second sum</small>
            {factor(up)}
          </span>
          <i aria-hidden="true">≈</i>
        </>
      )}
      <span className="wt-warm">
        <small>Response{productOk === false ? " (edited)" : ""}</small>
        {short(showResult)}
      </span>
    </div>
  );
}

function Bend({ W }: Props) {
  const m = W.ins?.mlp.kind === "other" ? null : W.mlp;
  const dec = useDecodedMlp(m);
  if (!m || !dec) return <NoMlpNotice W={W} />;
  const active = resolveNeuron(m, dec, W.j.neuron);
  const { f, name } = curve(W);
  const gateVal = active.gate ?? 0;
  const openedVal = active.opened ?? 0;
  const isGated = m.kind === "gated" && active.up !== null;

  // Keep axes stable across the strongest neurons and active selection so the bend stays visible.
  const span = Math.max(3, ...m.top.map((t) => Math.abs(t.gate)), Math.abs(gateVal)) * 1.08;
  const x = (v: number) => 225 + (205 * v) / span;
  const fn = f as ((x: number) => number) | null;
  const samples = fn ? Array.from({ length: 161 }, (_, i) => (i / 80 - 1) * span) : [];
  const low = Math.min(0, ...(fn ? samples.map((v) => fn(v)) : []), openedVal);
  const high = Math.max(1e-9, ...(fn ? samples.map((v) => fn(v)) : []), openedVal);
  const y = (v: number) => 176 - (148 * (v - low)) / (high - low);
  const clippedToZero = m.activation === "relu" && gateVal < 0 && openedVal === 0;

  return (
    <>
      <div className="wt-heading">
        <b>{name}</b>
        <span className="wt-blue">Neuron {active.n}</span>
      </div>
      <svg
        className="wt-curve"
        role="img"
        viewBox="0 0 450 200"
        aria-label={`${name} maps ${num(gateVal)} to ${num(openedVal)}${isGated ? ` (gate value before multiplying by ${num(active.up!)})` : ""}`}
      >
        <path d={`M14 ${y(0)} H436 M225 10 V184`} stroke="var(--fi-line)" strokeWidth="1.5" />
        <text x="16" y="22">{isGated ? "Gate" : "Response"} ↑</text>
        <text x="432" y="196" textAnchor="end">First sum →</text>
        <text x="218" y={Math.min(194, y(0) + 18)} textAnchor="end">0</text>
        {fn && (
          <polyline
            fill="none"
            points={samples.map((v) => `${x(v)},${y(fn(v))}`).join(" ")}
            stroke="var(--fi-blue)"
            strokeWidth="4"
            strokeLinecap="round"
          />
        )}
        <path
          d={`M${x(gateVal)} ${y(0)} V${y(openedVal)} H225`}
          fill="none"
          stroke="var(--fi-spark)"
          strokeDasharray="4 4"
          strokeWidth="2"
        />
        <circle cx={x(gateVal)} cy={y(openedVal)} r="12" fill="var(--fi-spark)" fillOpacity=".22" />
        <circle
          cx={x(gateVal)}
          cy={y(openedVal)}
          r="6"
          fill="var(--fi-spark)"
          stroke="var(--fi-sheet)"
          strokeWidth="2"
        />
      </svg>
      <Equation active={active} />
      <Line>
        {m.activation === "identity"
          ? <>No curve is applied here: neuron <b>{active.n}</b> passes {short(gateVal)} straight through.</>
          : <><b>{name}</b> turns neuron <b>{active.n}</b>’s {short(gateVal)} into <b>{short(openedVal)}</b>{isGated ? `. That is how far it opens. The neuron’s second sum, ${short(active.up!)}, is multiplied by it` : ""}.</>}
      </Line>
      {(clippedToZero || active.isZeroAct || active.productOk === false) && (
        <p className="w-note wt-bend-note" role="status">
          {active.productOk === false &&
            `This run edited the responses: the curve math gives ${short(active.computed ?? 0)}, but the model used ${short(active.act ?? 0)}. `}
          {clippedToZero && "Because the first sum is negative, ReLU clips it to 0."}
          {!clippedToZero && active.isZeroAct && "This neuron outputs exactly 0 for this token."}
        </p>
      )}
      <Extra title="Pick another neuron">
        <NeuronPicker W={W} m={m} active={active} />
      </Extra>
      <Extra title="See it in 3D">
        <BeforeAfterField3D
          m={m}
          dec={dec}
          selected={active.n}
          disabled={W.j.locked}
          onSelect={(id) => W.j.setNeuron(id, W.opened.slot)}
        />
      </Extra>
    </>
  );
}

function Answers({ W }: Props) {
  const m = W.ins?.mlp.kind === "other" ? null : W.mlp;
  const dec = useDecodedMlp(m);
  if (!m || !dec) return <NoMlpNotice W={W} />;
  const active = resolveNeuron(m, dec, W.j.neuron);
  const inTop = m.top.some((t) => t.n === active.n);
  const topSlice = m.top.slice(0, Math.max(4, m.top.findIndex((t) => t.n === active.n) + 1));
  const peakAct = Math.max(1e-9, m.peak || 0, Math.abs(active.act ?? 0), ...topSlice.map((t) => Math.abs(t.act)));
  const top0 = m.top[0];

  return (
    <>
      {m.top.length > 0 ? (
        <div className="wt-answers" role="group" aria-label="Strongest neuron responses">
          <div className="w-note">
            <span>Neuron</span>
            <span>Response</span>
            <span>Pushes towards</span>
          </div>
          {!inTop && (
            <button
              type="button"
              disabled={W.j.locked}
              aria-pressed="true"
              onClick={() => W.j.setNeuron(active.n, W.opened.slot)}
            >
              <span>N{active.n}</span>
              <span className="wt-ans-meter">
                <i style={{ width: `${(Math.abs(active.act ?? 0) / peakAct) * 100}%` }} aria-hidden="true" />
                <b>{active.act === null ? "—" : short(active.act)}</b>
              </span>
              <span className="w-note">
                {active.isZeroAct
                  ? "Exact zero (no push)"
                  : active.words?.length
                    ? active.words.slice(0, 2).map(quotedWord).join(", ")
                    : "Words unavailable outside top list"}
              </span>
            </button>
          )}
          {topSlice.map((t) => (
            <button
              key={t.n}
              type="button"
              disabled={W.j.locked}
              aria-pressed={t.n === active.n}
              onClick={() => W.j.setNeuron(t.n, W.opened.slot)}
            >
              <span>N{t.n}</span>
              <span className="wt-ans-meter">
                <i style={{ width: `${(Math.abs(t.act) / peakAct) * 100}%` }} aria-hidden="true" />
                <b>{short(t.act)}</b>
              </span>
              <span>{t.words.length ? t.words.slice(0, 2).map(quotedWord).join(", ") : "—"}</span>
            </button>
          ))}
        </div>
      ) : (
        <p className="w-note" role="status">
          Every neuron response is 0 here. You can still inspect any neuron index below or in the table view.
        </p>
      )}
      <Line>
        {top0
          ? <><b>{count(m.busy)} of {count(m.width)}</b> neurons respond clearly. Neuron <b>{top0.n}</b> leads ({short(top0.act)}){top0.words.length ? `, favouring ${quotedWord(top0.words[0])}` : ""}.</>
          : <>Every neuron response is 0 for {W.me}.</>}
      </Line>
      <Extra title="Pick another neuron">
        <NeuronPicker W={W} m={m} active={active} />
      </Extra>
      <Extra title="See it in 3D">
        <FieldPicture
          m={m}
          dec={dec}
          which="acts"
          selected={active.n}
          onSelect={W.j.locked ? undefined : (id) => W.j.setNeuron(id, W.opened.slot)}
        />
      </Extra>
    </>
  );
}

function Fold({ W }: Props) {
  const { ins } = W;
  const m = ins?.mlp.kind === "other" ? null : W.mlp;
  const dec = useDecodedMlp(m);
  const scope = `${ins?.slot ?? W.opened.slot}:${W.pos}:${W.T}`;
  const [idxState, setIdxState] = useState<{ key: string; n: number } | null>(null);
  if (!ins) return <Waiting forWhat="the layer’s numbers" />;

  const { mid, mlp, post, sample } = ins.stream;
  const triples = sample.map(([, , before, update, after]) => [before, update, after] as [number, number, number]);
  const sampleIdx = idxState?.key === scope && idxState.n < triples.length ? idxState.n : 0;
  const active = m ? resolveNeuron(m, dec, W.j.neuron) : null;
  const sampleCheck = checkSampleEquality(triples);
  const editNote =
    m && !m.checks.added
      ? "An intervention edited the MLP update before or during this addition."
      : !sampleCheck.allMatch
        ? "An intervention changed this addition, so After differs from Before + Update."
        : m && !m.checks.answer
          ? "An edit changed the MLP output, so neuron writers no longer sum to it exactly."
          : undefined;

  return (
    <>
      <Addition
        before={{ label: "Before", values: mid.strip }}
        update={{ label: "Update", values: mlp.strip }}
        after={{ label: "After", values: post.strip }}
      />
      {(mid.top[0] || post.top[0]) && (
        <div className="wt-fold-guesses">
          {mid.top[0] && (
            <div>
              <small>Best guess before</small>
              <b>{guess(mid.top[0])}</b>
            </div>
          )}
          {post.top[0] && (
            <div>
              <small>Best guess after</small>
              <b>{guess(post.top[0])}</b>
            </div>
          )}
        </div>
      )}
      <Line>
        {m ? <>All <b>{count(m.width)}</b> neuron responses combine into one update of <b>{count(W.dim)}</b> numbers, added to {W.me}’s notes.</>
          : <>The MLP update of <b>{count(W.dim)}</b> numbers is added to {W.me}’s notes.</>}
      </Line>
      {editNote && <p className="w-note wt-bend-note" role="status">{editNote}</p>}
      <Legend items={[
        { color: "var(--fi-ink)", label: "Before & after notes" },
        { color: "var(--fi-spark)", label: "MLP update" },
      ]} />
      {(!m || !active) && <NoMlpNotice W={W} />}
      <Extra title="See it in 3D">
        {m && active ? (
          <Writers3D
            m={m}
            selected={active.n}
            disabled={W.j.locked}
            onSelectNeuron={(id) => W.j.setNeuron(id, W.opened.slot)}
            dim={W.dim}
            tokenName={W.me}
          />
        ) : (
          <NoMlpNotice W={W} />
        )}
        {triples.length > 0 ? (
          <ResidualAddition
            label={`Second residual addition for ${W.me} (MLP update)`}
            before={{ label: "Before", strip: mid.strip, norm: mid.norm, top: mid.top }}
            update={{ label: "Update", strip: mlp.strip, norm: mlp.norm, cos: mlp.cos, angle_deg: mlp.angle_deg }}
            after={{ label: "After", strip: post.strip, norm: post.norm, top: post.top }}
            sample={triples}
            dim={W.dim}
            tokenName={W.me}
            selectedSample={sampleIdx}
            onSelectSample={(idx) => setIdxState({ key: scope, n: idx })}
            editNote={editNote}
          />
        ) : (
          <p className="w-note" role="status">Residual sample entries are unavailable for this run.</p>
        )}
      </Extra>
    </>
  );
}

function Chances({ W }: Props) {
  const scope = `${W.opened.slot}:${W.layers}:${W.pos}:${W.T}`;
  const [state, setState] = useState<{ key: string; idx: number } | null>(null);
  const raw = state?.key === scope ? state.idx : W.opened.slot + 1;
  const at = Math.max(0, Math.min(W.layers, raw));
  const row = W.j.flow.layers[at];
  return (
    <>
      <LayerTrend2D
        W={W}
        flowIndex={at}
        onPickFlowIndex={(idx) => setState({ key: scope, idx })}
        minFlowIndex={0}
        maxFlowIndex={W.layers}
        compact
      />
      <Line>
        At <b>{stopLabel(W.j.flow.layers, at)}</b>, the final favourite <b>{winner(W)}</b> has {chance(row.final_p)}.
      </Line>
      <Extra title="Check another layer">
        <LayerTrendControls
          W={W}
          flowIndex={at}
          onPickFlowIndex={(idx) => setState({ key: scope, idx })}
          minFlowIndex={0}
          maxFlowIndex={W.layers}
        />
        <LayerTrendExplain W={W} flowIndex={at} />
      </Extra>
    </>
  );
}

function Rest({ W }: Props) {
  const from = W.opened.slot + 1, to = W.layers - 1;
  const scope = `${from}:${to}:${W.pos}:${W.T}`;
  const [state, setState] = useState<{ key: string; slot: number } | null>(null);
  const raw = state?.key === scope ? state.slot : from;
  const safeSlot = Math.max(from, Math.min(to, raw));
  const pickSlot = (s: number) => setState({ key: scope, slot: Math.max(from, Math.min(to, s)) });
  const props: TowerProps = { W, from, to, at: safeSlot, onPick: pickSlot };
  return (
    <>
      <LayerTrend2D
        W={W}
        flowIndex={safeSlot + 1}
        onPickFlowIndex={(idx) => pickSlot(idx - 1)}
        minFlowIndex={from + 1}
        maxFlowIndex={to + 1}
        compact
      />
      <Line>
        After layer {W.layer}, {W.me} runs through {to === from ? <>layer <b>{W.lastLayer}</b></> : <>layers <b>{layer(W, from)}</b> to <b>{W.lastLayer}</b></>}.
      </Line>
      <Extra title="Check another layer">
        <TowerControls {...props} />
        <LayerTrendExplain W={W} flowIndex={safeSlot + 1} />
      </Extra>
      <Extra title="See it in 3D">
        <TowerPicture {...props} />
      </Extra>
    </>
  );
}

function WholeWay({ W }: Props) {
  const scope = `${W.opened.slot}:${W.layers}:${W.pos}:${W.T}`;
  const [state, setState] = useState<{ key: string; flowIdx: number } | null>(null);
  const raw = state?.key === scope ? state.flowIdx : W.opened.slot + 1;
  const flowIdx = Math.max(0, Math.min(W.layers, raw));
  const safeSlot = Math.max(0, Math.min(Math.max(0, W.layers - 1), flowIdx === 0 ? 0 : flowIdx - 1));
  const pickSlot = (s: number) => setState({ key: scope, flowIdx: Math.max(1, Math.min(W.layers, s + 1)) });
  const props: TowerProps = { W, from: 0, to: Math.max(0, W.layers - 1), at: safeSlot, all: true, onPick: pickSlot };
  const row = W.j.flow.layers[flowIdx];
  return (
    <>
      <LayerTrend2D
        W={W}
        flowIndex={flowIdx}
        onPickFlowIndex={(idx) => setState({ key: scope, flowIdx: Math.max(0, Math.min(W.layers, idx)) })}
        minFlowIndex={0}
        maxFlowIndex={W.layers}
        compact
      />
      <Line>
        After {W.layers === 1 ? "1 layer" : `${W.layers} layers`}, {W.me} carries {count(W.dim)} numbers. At <b>{stopLabel(W.j.flow.layers, flowIdx)}</b>, {winner(W)} is at {chance(row.final_p)}.
      </Line>
      <Extra title="Check another layer">
        <TowerControls {...props} />
        <LayerTrendExplain W={W} flowIndex={flowIdx} />
      </Extra>
      <Extra title="See it in 3D">
        <TowerPicture {...props} />
      </Extra>
    </>
  );
}

function BendExact({ W }: Props) {
  const m = W.mlp;
  const dec = useDecodedMlp(m);
  if (!m || !dec) return null;
  const active = resolveNeuron(m, dec, W.j.neuron);
  if (active.gate === null || active.opened === null || active.act === null) return null;
  const isGated = m.kind === "gated" && active.up !== null;
  return (
    <>
      <p>
        Response = {curve(W).name}(first sum){isGated && " × second sum"}.
      </p>
      <p>
        Neuron {active.n} gives {curve(W).name}({num(active.gate)}) ≈ {num(active.opened)}
        {isGated && (
          <>
            , then {num(active.opened)} × ({num(active.up!)}) ≈ {num(active.opened * active.up!)}
          </>
        )}
        .
      </p>
      {active.productOk === false && (
        <p>This run changed the responses. The model used {num(active.act)} here.</p>
      )}
    </>
  );
}

function FoldExact({ W }: Props) {
  if (!W.ins) return null;
  const { stream } = W.ins;
  const m = W.ins.mlp.kind === "other" ? null : W.mlp;
  const triples = stream.sample.map(([, , x, y, z]) => [x, y, z] as [number, number, number]);
  const adds = checkSampleEquality(triples).allMatch;
  const writerSum = m
    ? m.writers.reduce((s, w) => s + w.toward, 0) + m.others.toward + (m.bias?.toward ?? 0)
    : null;
  return (
    <>
      {m && (
        <>
          <p>
            The narrow table has {count(W.dim)} rows of {count(m.width)} weights. Each update is a sum of response × weight
            {m.bias ? ", plus a separate bias vector." : " (no bias here)."}
          </p>
          <p>
            Signed projections along the update direction: {m.writers.map((w) => `N${w.n} (${num(w.toward)})`).join(" + ")} + others ({num(m.others.toward)})
            {m.bias ? ` + bias (${num(m.bias.toward)})` : ""} ≈ <b>{num(writerSum!)}</b> vs ‖update‖ = <b>{num(m.answer.norm)}</b>.
          </p>
          {!m.checks.answer && (
            <p>An edit changed the MLP output, so these writers no longer add up to the recorded update.</p>
          )}
        </>
      )}
      <p>
        Sizes: {num(stream.mid.norm)} before, {num(stream.mlp.norm)} for the update, {num(stream.post.norm)} after.
        Sizes don’t simply add up, because the lists point different ways.
      </p>
      <p>
        {adds
          ? "New note = old note + update. Here are the first four exact entries."
          : "The run changed the addition. Here are the recorded old notes, updates, and new notes."}
      </p>
      {triples.map(([x, y, z], i) => (
        <p key={i}>
          {num(x)} {adds ? "+" : "·"} ({num(y)}) {adds ? "≈" : "·"} <b>{num(z)}</b>
        </p>
      ))}
    </>
  );
}

export const views: Views = {
  think: {
    term: () => "MLP",
    lead: true,
    fold: "Why does each token think on its own?",
    head: () => ["After looking back,", "each token thinks on its own."],
    why: (W) =>
      W.best && W.best.i !== W.pos ? (
        <>
          Attention brought clues from {W.bestName} into the notes of {W.me}. How can {W.me} use those clues together?
        </>
      ) : (
        <>Attention gathered a mix of clues for {W.me}. Now it needs a way to spot patterns in that mix.</>
      ),
    what: (W) => (
      <>
        The layer {W.ins?.mlp.norm.enabled && "levels each list again and "}checks each token’s own notes for patterns.
        This part is called the <b>MLP</b>.{" "}
        {W.has.neurons
          ? "It runs the same set of detectors on each token."
          : W.ins?.mlp.kind === "other"
            ? "Here it uses a specialized layout instead of one flat grid of neurons."
            : "Per-neuron details are unavailable for this layer, though its update is still added to the notes."}
      </>
    ),
    next: (W) => (W.has.neurons ? "Why so many detectors?" : "How does the result get into the notes?"),
    value: (W) => `Layer ${W.layer}`,
    picture: Think,
    exact: ({ ins, me, T }) =>
      ins && (
        <>
          <p>
            One list per token. Here the MLP works on {count(T)} {T === 1 ? "list" : "lists"} of{" "}
            {count(ins.dims.d_model)} numbers each.
          </p>
          <p>
            {ins.mlp.norm.enabled ? (
              <>
                For {me}, levelling changes the size of the notes from {num(ins.mlp.norm.before)} to{" "}
                {num(ins.mlp.norm.after)}. The number of entries stays the same.
              </>
            ) : (
              "Levelling is switched off here."
            )}
          </p>
        </>
      ),
  },
  widen: {
    term: (W) => (W.mlp ? `Widen to ${count(W.mlp.width)}` : "Widen"),
    lead: true,
    fold: "Why widen to so many neurons?",
    head: ({ mlp }) => [mlp ? `${count(mlp.width)} detectors.` : "Many detectors.", "Each checks for a pattern."],
    why: (W) => (
      <>
        The {count(W.dim)} numbers for {W.me} carry many clues at once. Spreading them out lets the layer test many
        combinations separately.
      </>
    ),
    what: (W) => (
      <>
        Each detector, called a <b>neuron</b>, has its own row of learned numbers. Multiply each note by its partner in
        that row and add up. {gated(W) ? "Gated models compute a second sum from another table at the same time." : "The result tells us how closely the notes fit that pattern."}
      </>
    ),
    next: () => "What should get through?",
    value: ({ mlp }) => (mlp ? `×${+(mlp.width / mlp.d_model).toFixed(1)}` : null),
    picture: Widen,
    exact: (W) => (W.mlp ? <WidenSum W={W} m={W.mlp} /> : null),
  },
  bend: {
    term: (W) => (gated(W) ? "Gate" : curve(W).name),
    lead: true,
    fold: "Why bend the line?",
    head: (W) =>
      W.mlp?.activation === "identity"
        ? ["A straight line.", "The curve is off here."]
        : gated(W)
          ? ["Give each neuron a gate.", "Let some signals through more strongly."]
          : ["Bend the line.", "Some signals pass more easily."],
    why: () =>
      "Two learned tables in a row could always be replaced by one. To make use of the extra room, the layer needs a different kind of step in between.",
    what: (W) => {
      const m = W.mlp;
      if (!m) return null;
      const active = resolveNeuron(m, decodeMlp(m), W.j.neuron);
      const isGated = m.kind === "gated" && active.up !== null;
      if (active.gate === null || active.opened === null) {
        return <>Exact curve values are unavailable for neuron {active.n} in this layer.</>;
      }
      return (
        <>
          {m.activation === "identity" ? (
            "The first sum passes straight through."
          ) : (
            <>
              A smooth curve called <b>{curve(W).name}</b> turns {short(active.gate)} into {short(active.opened)} for neuron {active.n}.
            </>
          )}{" "}
          {isGated
            ? "That number acts as a gate. Multiply it by a second sum from the same notes to get the response."
            : "That gives the neuron its response."}
          {active.isZeroAct && " Here the final response is 0."}
        </>
      );
    },
    next: () => "Which neurons answered?",
    value: (W) => {
      if (!W.mlp) return null;
      const active = resolveNeuron(W.mlp, decodeMlp(W.mlp), W.j.neuron);
      return active.act === null ? null : short(active.act);
    },
    picture: Bend,
    exact: (W) => <BendExact W={W} />,
  },
  answers: {
    term: () => "Neurons",
    lead: true,
    fold: "Why do only some neurons respond strongly?",
    head: ({ mlp }) => ["Who answered?", mlp ? `${count(mlp.busy)} of ${count(mlp.width)} respond clearly.` : ""],
    why: (W) => <>Many small changes can be hard to read. Start with the strongest responses to {W.me}.</>,
    what: (W) => {
      const m = W.mlp;
      if (!m) return "Neuron responses are unavailable for this layer.";
      if (!m.top.length) return "Every neuron response is zero here.";
      const active = resolveNeuron(m, decodeMlp(m), W.j.neuron);
      const top0 = m.top[0];
      return (
        <>
          Neuron <b>{top0.n}</b> responds most strongly ({short(top0.act)}).{" "}
          {top0.words.length ? `Its update alone would favour ${quotedWord(top0.words[0])}. ` : ""}
          {active.n !== top0.n && <>You’re currently highlighting neuron <b>{active.n}</b>. </>}
          Many neurons push together, so one alone can’t tell us the next token.
        </>
      );
    },
    next: () => "How do they get back into the notes?",
    value: ({ mlp }) => (mlp ? count(mlp.busy) + " clear" : null),
    picture: Answers,
    exact: ({ mlp }) =>
      mlp && (
        <>
          <p>
            We count a response as clear if its size reaches 5% of the strongest, ignoring the sign. This is a guide for
            reading the picture. Smaller responses still count in the model.
          </p>
          <p>
            {mlp.peak ? (
              <>
                5% × {num(mlp.peak)} ≈ {num(0.05 * mlp.peak)}. {count(mlp.busy)} reach that size.
              </>
            ) : (
              "Every response is zero."
            )}
          </p>
          <p>
            To see which tokens a neuron favours, compare its signed direction in the notes with the dictionary’s output
            rows.
          </p>
        </>
      ),
  },
  fold: {
    term: () => "Narrow and add",
    lead: true,
    fold: "How do the neurons get back into the notes?",
    head: () => ["Back to size.", "Add the result to the notes."],
    why: ({ mlp, dim }) =>
      mlp ? (
        <>
          There are {count(mlp.width)} responses and {count(dim)} places in the notes. To add them, the layer needs one
          update per place.
        </>
      ) : (
        "The token needs to keep its old notes alongside what it just worked out."
      ),
    what: (W) => (
      <>
        {W.mlp
          ? "A learned table mixes every neuron’s response into one list that fits. "
          : "The MLP makes a list that fits. "}
        The layer adds it to the notes of {W.me}, one number at a time.
        {W.ins?.stream.mid.top[0] &&
          W.ins.stream.post.top[0] &&
          W.ins.stream.mid.top[0].id === W.ins.stream.post.top[0].id &&
          " Here the same guess stays in front."}
      </>
    ),
    next: (W) => (W.layers > 1 ? "Why go through more than one layer?" : "What did the layer collect?"),
    value: ({ dim }) => count(dim) + " notes",
    picture: Fold,
    exact: (W) => <FoldExact W={W} />,
  },
  "why-more": {
    term: (W) => `Why ${W.layers} layers`,
    lead: true,
    fold: "Why go through more than one layer?",
    head: () => ["Why repeat?", "New clues let the next layer ask new questions."],
    why: (W) => <>A layer can only ask about what’s already in the notes. To use the clues {W.me} just gathered in a new search takes another layer.</>,
    what: (W) => <>Each layer looks back, then thinks, using its own tables. Blue tracks the chance of <b>{winner(W)}</b>, the final favourite. Grey shows the best chance at each point.</>,
    next: (W) => W.has.above ? "What do the remaining layers find?" : "What did the layers collect?",
    value: (W) => chance(W.j.flow.layers[W.layers].final_p),
    picture: Chances,
    exact: (W) => <>
      <p>At each stop we read the notes as if they were finished, using the same final steps. Chance in percent = probability × 100.</p>
      {[0, W.opened.slot + 1, W.layers].filter((k, i, ks) => ks.indexOf(k) === i).map((k) => {
        const p = W.j.flow.layers[k].final_p;
        const g = W.j.flow.layers[k].guess;
        return <p key={k}>At <b>{stopLabel(W.j.flow.layers, k)}</b>, top guess is {quotedWord(g.text)} ({num(100 * g.p)}%) and the chance of {winner(W)} is {p > 0 && p < 1e-6 ? `less than 0.0001% (${num(100 * p)}%)` : `${num(100 * p)}%`}.</p>;
      })}
    </>,
  },
  "the-rest": {
    term: (W) => W.opened.slot === W.layers - 2 ? `Layer ${W.lastLayer}` : `Layers ${layer(W, W.opened.slot + 1)} to ${W.lastLayer}`,
    lead: true,
    fold: "What happens in the remaining layers?",
    head: (W) => [W.opened.slot === W.layers - 2 ? "One layer left." : "Up through the rest.", `Pick up after layer ${W.layer}.`],
    why: (W) => <>Layer {W.layer} left new clues in the notes of {W.me}. The next layer can use them right away.</>,
    what: (W) => <>Follow {W.me} {W.opened.slot === W.layers - 2 ? "through the last layer" : `from layer ${layer(W, W.opened.slot + 1)} to layer ${W.lastLayer}`}. {W.has.several ? "Watch where it looks and what it would guess next." : "With just one token it can only look at itself, but its notes can still change."}</>,
    next: () => "What did it collect in all?",
    value: (W) => `${W.layers - W.opened.slot - 1} above`,
    picture: Rest,
    exact: (W) => {
      const from = W.opened.slot + 1, to = W.layers - 1;
      const rows = W.j.flow.layers.slice(from + 1, to + 2);
      return <>
        <p>Remaining layers: {from === to ? layer(W, from) : `${layer(W, from)} to ${W.lastLayer}`} ({rows.length} {rows.length === 1 ? "layer" : "layers"}).</p>
        {[0, rows.length - 1].filter((k, i, ks) => k >= 0 && ks.indexOf(k) === i).map((k) => {
          const r = rows[k], idx = from + 1 + k;
          return <p key={idx}>After <b>{stopLabel(W.j.flow.layers, idx)}</b>: top guess {quotedWord(r.guess.text)} ({num(100 * r.guess.p)}%), {winner(W)} = {num(100 * r.final_p)}%.</p>;
        })}
      </>;
    },
  },
  "whole-way": {
    term: () => "The whole way",
    lead: true,
    fold: "How do the clues gather across all layers?",
    head: (W) => ["The whole way up.", `What ${W.me} collected.`],
    why: (W) => W.has.several ? "A single search only shows one part of the story. The notes carry updates from every search and every MLP." : "With one token there is nowhere else to look. Each layer can still build on the notes it gets.",
    what: (W) => {
      const hits = marks(W);
      if (!hits.length) return <>After {W.layers === 1 ? "one layer" : `all ${W.layers} layers`}, {W.me} carries {count(W.dim)} numbers. Now those notes have to give us a token.</>;
      const parts = hits.map((h) => `${W.name(h.i)} in layer ${layer(W, h.slot)}`);
      const list = parts.length < 2 ? parts[0] : parts.slice(0, -1).join(", ") + " and " + parts[parts.length - 1];
      return <>{W.me} found {list}. The clues now travel together in {count(W.dim)} numbers.</>;
    },
    next: () => "How does a list become a token?",
    value: (W) => count(W.dim) + " numbers",
    picture: WholeWay,
    exact: (W) => {
      const hits = marks(W);
      const endRow = W.j.flow.layers[W.layers];
      return <>
        <p>After Embedding, the notes pass through {W.layers} {W.layers === 1 ? "layer" : "layers"} ({2 * W.layers} residual additions: attention + MLP per layer). Final stop: <b>{stopLabel(W.j.flow.layers, W.layers)}</b>, {winner(W)} = {num(100 * endRow.final_p)}%.</p>
        {hits.length ? <>
          <p>The highlights pick out tokens from your text that got at least 35% of one head’s attention.</p>
          {hits.map((h) => <p key={h.slot}>{stopLabel(W.j.flow.layers, h.slot + 1)}, head {h.head} gave <b>{num(h.w * 100)}%</b> to {W.name(h.i)}.</p>)}
        </> : <p>No earlier token received at least 35% of a single head’s attention across the stack.</p>}
      </>;
    },
  },
};
