import React, { useState } from "react";
import { fmt, pct, vis } from "../../lib/color";
import { chance, stageCaption, visibleSamplerStages } from "../samplerPreview";
import { useLab } from "../../store";
import { piecesOf } from "../glass/moments";
import { ownStopChance, afterSettings, lineOf, stagesOn } from "../glass/out";
import { cleanWord } from "../glass/partShared";
import { ChanceLine, LitWords, WorkedNeuronSum, WorkedScore } from "../glass/pictures";
import { ScoreRows, scoreRows } from "../glass/scoreRows";
import { InsideData, KeyRow, Turn, useJourney } from "./data";
import { Bar, LayerPicker, Note, Strip, Tok, TokenPick, quote, shownKeys } from "./parts";

const n0 = (x: number) => Math.round(x).toLocaleString();

/** Renders children once the opened-up layer has arrived. */
function Inside({ children }: { children: (d: InsideData) => React.ReactNode }) {
  const j = useJourney();
  if (j.nLayers < 1) return <Note>Every layer is switched off, so there is nothing to open up.</Note>;
  if (!j.inside) return <Note>{j.detailError ? `Could not load this layer: ${j.detailError}` : "Opening up the layer…"}</Note>;
  return <>{children(j.inside)}</>;
}

// ------------------------------------------------------------ part 1: text to tokens
export function TextVisual() {
  const j = useJourney();
  const compose = useLab((s) => s.state?.compose);
  const tail = j.written ? j.flow.tokens.slice(-j.written).map((t) => t.text).join("") : "";
  return (
    <div className="jr-stack">
      {compose?.mode === "raw"
        ? <p className="jr-quote">{compose.raw || "(empty)"}</p>
        : compose?.messages.map((m, i) => (
          <div key={i} className="jr-turn"><b className="pill">{m.role}</b><span>{m.content}</span></div>
        ))}
      {tail && <div className="jr-turn open"><b className="pill accent">written by the model</b><span>{tail}</span></div>}
    </div>
  );
}

const ROLE_WHO: Record<string, string> = {
  system: "background instructions", user: "you", assistant: "the model",
};

export function TurnsVisual({ turns: given }: { turns?: Turn[] | null }) {
  const j = useJourney();
  const turns = given === undefined ? j.turns : given;
  if (!turns) {
    return (
      <div className="jr-stack">
        <p className="jr-quote">{j.flow.compose.rendered}</p>
        <Note>{j.flow.compose.template_used
          ? "This model uses a different chat format, shown exactly as the model receives it."
          : "The chat format is off, so there are no turns. The model simply continues your text."}</Note>
      </div>
    );
  }
  return (
    <div className="jr-stack">
      {turns.map((t, i) => (
        <div key={i} className={`jr-turn${t.closed ? "" : " open"}`} data-closed={t.closed}>
          <span className="jr-mark">&lt;|im_start|&gt;</span>
          <span><b>{t.role}</b> <small>{ROLE_WHO[t.role] ?? ""}</small></span>
          <span className="jr-turn-text">{t.content}
            {!t.closed && <em>{t.content ? " … still writing" : "the reply goes here, one token at a time"}</em>}
          </span>
          {t.closed
            ? <span className="jr-mark">&lt;|im_end|&gt;</span>
            : <span className="jr-mark missing">no &lt;|im_end|&gt; yet: the model writes it when it is done</span>}
        </div>
      ))}
    </div>
  );
}

export function OpenTurnVisual() {
  const j = useJourney();
  const end = j.flow.end;
  const starts = j.flow.tokens.filter((t) => t.text === "<|im_start|>").length;
  const ends = j.flow.tokens.filter((t) => t.text === "<|im_end|>").length;
  if (!j.turns) return <TurnsVisual />;
  const open = !j.turns[j.turns.length - 1].closed;
  return (
    <div className="jr-stack">
      <ol className="jr-flowline">
        <li className={open && !j.written ? "on" : ""}><b>We open the turn</b><code>&lt;|im_start|&gt;assistant↵</code></li>
        <li className={open && j.written ? "on" : ""}><b>The model fills it</b><span>one token at a time</span></li>
        <li className={open ? "" : "on"}><b>The model closes it</b><code>&lt;|im_end|&gt;</code></li>
        <li><b>We stop</b><span>and hand the turn back to you</span></li>
      </ol>
      <div className="jr-stats">
        <div><b className="num">{starts}</b><span>turns opened</span></div>
        <div><b className="num">{ends}</b><span>turns closed</span></div>
        {end && <div><b className="num">{chance(end.p)}</b><span>is the model’s own chance that the next token is {vis(end.text)} (rank {end.rank.toLocaleString()} of {j.vocab.toLocaleString()})</span></div>}
      </div>
    </div>
  );
}

export function SplitVisual() {
  const j = useJourney();
  const tok = j.token;
  return (
    <div className="jr-stack">
      <div className="jr-toks">
        {j.flow.tokens.map((t, i) => (
          <button key={i} type="button" disabled={j.locked} aria-pressed={i === j.tokIdx} className={`jr-tokbtn${t.special ? " special" : ""}`} onClick={() => j.setTokIdx(i)}>
            <Tok text={t.text} on={i === j.tokIdx} />
          </button>
        ))}
      </div>
      {tok && <Note>
        The token at place {tok.i} is {quote(tok.text)}: {tok.bytes.length} {tok.bytes.length === 1 ? "byte" : "bytes"} of text
        ({tok.bytes.slice(0, 12).join(" ")}{tok.bytes.length > 12 ? " …" : ""}) glued into one token. Click another token to compare.
      </Note>}
    </div>
  );
}

export function IdsVisual() {
  const j = useJourney();
  return (
    <div className="jr-ids" role="table" aria-label="Every token with its position and ID">
      {j.flow.tokens.map((t, i) => (
        <div key={i} role="row" className={i === j.flow.pos ? "on" : ""}>
          <small role="cell">place {i}</small><span role="cell"><Tok text={t.text} /></span><b role="cell" className="num">{t.id}</b>
        </div>
      ))}
    </div>
  );
}

// ------------------------------------------------------------ part 2: numbers with meaning
export function LookupVisual() {
  const { token: t } = useJourney();
  return (
    <div className="jr-stack">
      <TokenPick />
      {t && (
        <div className="jr-lookup">
          <div className="jr-table" aria-hidden="true">
            <span>row 0</span><span>⋮</span><b>row {t.id} · {vis(t.text)}</b><span>⋮</span><span>row {(t.vocab - 1).toLocaleString()}</span>
          </div>
          <div className="jr-stack">
            <Strip values={t.strip} label={`The ${t.dim} numbers for ${vis(t.text)}, averaged into 48 cells`} />
            <code className="jr-nums">[{t.sample.map((x) => x.toFixed(3)).join(", ")}, …]</code>
            <Note>These are the first {t.sample.length} of {t.dim} numbers. The strip squeezes all {t.dim} into 48 cells: blue is negative, orange positive.</Note>
          </div>
        </div>
      )}
    </div>
  );
}

export function NeighboursVisual() {
  const { token: t } = useJourney();
  return (
    <div className="jr-stack">
      <TokenPick />
      {t?.neighbors.map((n) => (
        <Bar key={n.id} label={<Tok text={n.text} />} v={n.sim} value={n.sim.toFixed(2)} title={`token ${n.id}, similarity ${n.sim.toFixed(4)}`} />
      ))}
      <Note>1.00 would mean pointing in exactly the same direction; 0 means unrelated. Markers and very rare tokens have odd neighbours, because training barely touched their rows.</Note>
    </div>
  );
}

export function StreamVisual() {
  const j = useJourney();
  return (
    <Inside>{(d) => (
      <div className="jr-stack">
        <div className="jr-lanes">
          {j.flow.tokens.slice(-6).map((t, i, a) => (
            <div key={i} className={i === a.length - 1 ? "on" : ""}>
              <Tok text={t.text} on={i === a.length - 1} />
              <i aria-hidden="true" />
              <small className="num">{d.dims.d_model}</small>
            </div>
          ))}
        </div>
        <Note>Each token keeps its own column of {d.dims.d_model} numbers all the way down through {j.nLayers} layers. Only the last column, {quote(j.last.text)}, is used to pick the next token.</Note>
      </div>
    )}</Inside>
  );
}

// ------------------------------------------------------------ part 3: inside one layer
export function MapVisual({ showPicker = true }: { showPicker?: boolean } = {}) {
  return (
    <Inside>{(d) => (
      <div className="jr-stack">
        {showPicker && <LayerPicker />}
        <div className="jr-map">
          <div className="jr-map-end">In: {d.dims.d_model} numbers, strength {fmt(d.stream.pre.norm, 1)}</div>
          <div className="jr-map-block"><b>1 · Attention</b><span>look back at earlier tokens and copy over what is useful</span><em className="num">adds strength {fmt(d.stream.attn.norm, 1)}</em></div>
          <div className="jr-map-block"><b>2 · MLP</b><span>think about what is now in the column</span><em className="num">adds strength {fmt(d.stream.mlp.norm, 1)}</em></div>
          <div className="jr-map-end">Out: {d.dims.d_model} numbers, strength {fmt(d.stream.post.norm, 1)}</div>
        </div>
      </div>
    )}</Inside>
  );
}

export function NormVisual({ which = "norm1" }: { which?: "norm1" | "norm2" } = {}) {
  return (
    <Inside>{(d) => {
      const n = which === "norm2" ? d.mlp.norm : d.norm1;
      return (
      <div className="jr-stack">
        <LayerPicker />
        <div className="jr-pair"><span>Before <small className="num">strength {fmt(n.before, 2)}</small></span><Strip values={n.strip_before} label="Before normalising" /></div>
        <div className="jr-pair"><span>After <small className="num">strength {fmt(n.after, 2)}</small></span><Strip values={n.strip_after} label="After normalising" /></div>
        <div className="jr-scroll"><table className="jr-tbl">
          <thead><tr><th>First 4 numbers</th>{n.sample_before.map((_, i) => <th key={i}>{i + 1}</th>)}</tr></thead>
          <tbody>
            <tr><td>before</td>{n.sample_before.map((x, i) => <td key={i} className="num">{x.toFixed(3)}</td>)}</tr>
            <tr><td>after</td>{n.sample_after.map((x, i) => <td key={i} className="num">{x.toFixed(3)}</td>)}</tr>
          </tbody>
        </table></div>
        {!n.enabled && <Note>Normalising is switched off in Surgery, so before and after are the same.</Note>}
      </div>
      );
    }}</Inside>
  );
}

export function QkvVisual() {
  const j = useJourney();
  return (
    <Inside>{(d) => {
      const best = [...d.query.keys].sort((a, b) => b.w - a.w)[0];
      return (
        <div className="jr-stack">
          <LayerPicker withHead />
          <div className="jr-pair"><span><b>Query</b> <small>{quote(j.last.text)} asks: what am I looking for?</small></span><Strip values={d.query.q} label="Query numbers" /></div>
          <div className="jr-pair"><span><b>Key</b> <small>{quote(best.text)} says: here is what I am</small></span><Strip values={d.query.best_key} label="Key numbers" /></div>
          <div className="jr-pair"><span><b>Value</b> <small>{quote(best.text)} offers: here is what you get</small></span><Strip values={d.query.best_value} label="Value numbers" /></div>
          <Note>Each strip is {d.dims.head_dim} numbers. Every token makes all three; shown here are the asker and its best match in head {d.head}.</Note>
        </div>
      );
    }}</Inside>
  );
}

export function Dial({ before, after, angle, perToken }: { before: number[]; after: number[]; angle: number; perToken: number }) {
  const r = Math.hypot(before[0], before[1]) || 1;
  const pt = (v: number[]) => [50 + (v[0] / r) * 36, 50 - (v[1] / r) * 36];
  const [ax, ay] = pt(before), [bx, by] = pt(after);
  const deg = (angle * 180) / Math.PI;
  return (
    <figure className="jr-dial">
      <svg viewBox="0 0 100 100" role="img" aria-label={`Turned ${deg.toFixed(1)} degrees`}>
        <circle cx="50" cy="50" r="38" />
        <line className="was" x1="50" y1="50" x2={ax} y2={ay} />
        <line className="now" x1="50" y1="50" x2={bx} y2={by} /><circle className="tip" cx={bx} cy={by} r="4" />
      </svg>
      <figcaption><b className="num">{deg < 0.1 ? deg.toFixed(3) : n0(deg)}°</b><small className="num">{(perToken * 180 / Math.PI).toPrecision(2)}° per place</small></figcaption>
    </figure>
  );
}

export function PositionVisual() {
  return (
    <Inside>{(d) => (
      <div className="jr-stack">
        <LayerPicker withHead />
        {d.rope.enabled && d.rope.pairs ? (
          <>
            <div className="jr-dials">{d.rope.pairs.map((p) => <Dial key={p.pair} {...p} perToken={p.per_token} />)}</div>
            <Note>Four of the {d.rope.n_pairs} dials in this query, for place {d.rope.position}. Dashed is before turning, solid is after. The first dial spins fast, the last hardly moves.</Note>
          </>
        ) : <Note>This model does not turn its queries and keys here: rotary position is off, or it marks position another way.</Note>}
      </div>
    )}</Inside>
  );
}

function KeyRows({ d, value, bar }: { d: InsideData; value: (k: KeyRow) => React.ReactNode; bar: (k: KeyRow) => number }) {
  const { rows, hidden } = shownKeys(d.query.keys, d.pos);
  const best = Math.max(...rows.map((k) => k.w));
  return (
    <>
      {rows.map((k) => (
        <Bar key={k.i} label={<><small className="num">{k.i}</small> <Tok text={k.text} /></>} v={bar(k)} on={k.w === best} off={!k.allowed}
          value={k.allowed ? value(k) : "blocked"} title={`place ${k.i}, score ${k.score.toFixed(3)}, share ${pct(k.w, 2)}`} />
      ))}
      {hidden > 0 && <small className="faint">{hidden} weaker matches not shown</small>}
    </>
  );
}

export function ScoresVisual() {
  const j = useJourney();
  return (
    <Inside>{(d) => {
      const { rows, best, rest } = scoreRows(j, d);
      return (
        <div className="jr-stack">
          <LayerPicker withHead />
          {best && <WorkedScore k={best} d={d} />}
          <ScoreRows rows={rows} best={best} />
          <Note>Bars to the right of zero are a good fit, bars to the left a bad one.{rest > 0 && ` ${rest.toLocaleString()} other tokens are not listed here.`}</Note>
        </div>
      );
    }}</Inside>
  );
}

export function SharesVisual() {
  const j = useJourney();
  return (
    <Inside>{(d) => {
      const { restW, hidden } = shownKeys(d.query.keys, d.pos);
      const { pieces } = piecesOf(j.flow, j.turns, false, cleanWord);
      const places = pieces.length ? pieces.map((p) => p.i) : d.query.keys.map((k) => k.i);
      const byI = new Map(d.query.keys.map((k) => [k.i, k]));
      return (
        <div className="jr-stack">
          <LayerPicker withHead />
          <LitWords
            places={places.slice(-48)}
            share={(i) => byI.get(i)?.w ?? 0}
            asking={d.pos}
            blocked={(i) => byI.get(i)?.allowed === false}
            label={`Your words, lit by how much head ${d.head} looks at each one`}
          />
          <KeyRows d={d} bar={(k) => k.w} value={(k) => <><small className="faint">{k.score.toFixed(1)} →</small> {pct(k.w, 1)}</>} />
          {hidden > 0 && <Bar label="everything else" v={restW} value={pct(restW, 1)} off />}
          {!d.checks.attention && <Note>An active edit changed these shares, so they no longer follow from the scores alone.</Note>}
        </div>
      );
    }}</Inside>
  );
}

export function BlendVisual() {
  return (
    <Inside>{(d) => {
      const top = Math.max(...d.query.keys.map((k) => k.gives), 1e-9);
      return (
        <div className="jr-stack">
          <LayerPicker withHead />
          <KeyRows d={d} bar={(k) => k.gives / top} value={(k) => <><small className="faint">{pct(k.w, 0)} × {k.v_norm.toFixed(1)} =</small> {k.gives.toFixed(2)}</>} />
          <div className="jr-pair"><span><b>The blend</b> <small className="num">strength {fmt(d.query.mixed_norm, 2)}</small></span><Strip values={d.query.mixed} label="Blended value" /></div>
          <Note>Share × strength of that token’s value = how much it contributes. All contributions added together make the blend.</Note>
        </div>
      );
    }}</Inside>
  );
}

export function HeadsVisual() {
  const j = useJourney();
  return (
    <Inside>{(d) => (
      <div className="jr-stack">
        <LayerPicker />
        <div className="jr-heads">
          {d.heads.map((h) => (
            <button key={h.head} type="button" disabled={j.locked} aria-pressed={h.head === (j.head ?? d.head)} className={h.head === (j.head ?? d.head) ? "on" : ""} onClick={() => j.setHead(h.head)}>
              <b>Head {h.head}</b>
              <span>looks at <Tok text={h.top.text} /> <small className="faint">place&nbsp;{h.top.i}</small></span>
              <small className="num">{pct(h.top.w, 0)} of its attention{h.top.i === d.pos ? " (itself)" : ""}</small>
              {h.out_norm !== null && <small className="num">writes strength {fmt(h.out_norm, 1)}</small>}
            </button>
          ))}
        </div>
        <Note>Click a head to follow it through the steps above. All {d.dims.heads} results are joined and mixed back into {d.dims.d_model} numbers.</Note>
      </div>
    )}</Inside>
  );
}

/** Say so when an edit means the layer's own arithmetic no longer explains what was added. */
function EditedMlp({ d }: { d: InsideData }) {
  if (d.stream.mlp.norm === 0) return <Note><b>This layer’s MLP is switched off by one of your edits.</b> The neurons still respond, but nothing they produce is added to the column.</Note>;
  return d.mlp.matches === false ? <Note>One of your edits changed what this MLP adds, so it no longer follows from these neurons alone.</Note> : null;
}

function AddVisual({ part }: { part: "attn" | "mlp" }) {
  return (
    <Inside>{(d) => {
      const s = d.stream, from = part === "attn" ? s.pre : s.mid, add = part === "attn" ? s.attn : s.mlp, to = part === "attn" ? s.mid : s.post;
      const c = part === "attn" ? [0, 1, 2] : [2, 3, 4];
      const scale = Math.max(...[...from.strip, ...add.strip, ...to.strip].map(Math.abs), 1e-9);
      return (
        <div className="jr-stack">
          <LayerPicker />
          <div className="jr-pair"><span>Column so far <small className="num">strength {fmt(from.norm, 1)}</small></span><Strip values={from.strip} scale={scale} label="Before the addition" /></div>
          <div className="jr-pair"><span><b>+ {part === "attn" ? "attention" : "MLP"}</b> <small className="num">strength {fmt(add.norm, 1)}</small></span><Strip values={add.strip} scale={scale} label="What is added" /></div>
          <div className="jr-pair"><span><b>= new column</b> <small className="num">strength {fmt(to.norm, 1)}</small></span><Strip values={to.strip} scale={scale} label="After the addition" /></div>
          <div className="jr-scroll"><table className="jr-tbl">
            <thead><tr><th>First 4 numbers</th><th>before</th><th>added</th><th>after</th></tr></thead>
            <tbody>{s.sample.map((r, i) => <tr key={i}><td>number {i + 1}</td>{c.map((k) => <td key={k} className="num">{r[k].toFixed(3)}</td>)}</tr>)}</tbody>
          </table></div>
          {add.norm === 0 && <Note><b>This half is switched off by one of your edits,</b> so nothing is added.</Note>}
          <Note>If we stopped here and guessed: before {quote(from.top[0].text)} ({pct(from.top[0].p, 0)}), after {quote(to.top[0].text)} ({pct(to.top[0].p, 0)}).</Note>
        </div>
      );
    }}</Inside>
  );
}
export const AddAttention = () => <AddVisual part="attn" />;
export const AddMlp = () => <AddVisual part="mlp" />;

export function MlpOpenVisual() {
  return (
    <Inside>{(d) => {
      const m = d.mlp;
      if (!m.bars || !m.width) return <><LayerPicker /><Note>This layer uses a different kind of MLP that is not broken down here.</Note></>;
      const top = Math.max(...m.bars, 1e-9);
      return (
        <div className="jr-stack">
          <LayerPicker />
          <div className="jr-widths"><span style={{ width: `${Math.max(12, (d.dims.d_model / m.width) * 100)}%` }}>{d.dims.d_model} in</span><span>{m.width.toLocaleString()} neurons</span><span style={{ width: `${Math.max(12, (d.dims.d_model / m.width) * 100)}%` }}>{d.dims.d_model} out</span></div>
          <div className="jr-hist" role="img" aria-label={`Strength of ${m.width} neurons; ${m.busy} are clearly active`}>
            {m.bars.map((b, i) => <i key={i} title={`strongest here: ${b.toFixed(2)}`} style={{ height: `${Math.max(2, (b / top) * 100)}%` }} />)}
          </div>
          <Note>Each bar is the strongest of about {Math.round(m.width / m.bars.length)} neurons. Only {m.busy} of {m.width.toLocaleString()} reach even 5% of the strongest one.</Note>
          <EditedMlp d={d} />
        </div>
      );
    }}</Inside>
  );
}

export function NeuronsVisual() {
  return (
    <Inside>{(d) => {
      const m = d.mlp;
      if (!m.neurons) return <><LayerPicker /><Note>Neuron details are not available for this layer.</Note></>;
      const lead = m.neurons[0];
      return (
        <div className="jr-stack">
          <LayerPicker />
          {lead && <WorkedNeuronSum nr={lead} />}
          <div className="jr-scroll"><table className="jr-tbl">
            <thead><tr><th>Neuron</th>{m.kind === "gated" && <><th>gate</th><th>content</th></>}<th>result</th><th className="l">nudges toward</th></tr></thead>
            <tbody>{m.neurons.map((n) => (
              <tr key={n.n}>
                <td className="num">{n.n}</td>
                {m.kind === "gated" && <><td className="num">{fmt(n.opened, 2)}</td><td className="num">{fmt(n.up, 2)}</td></>}
                <td className="num"><b>{n.act.toFixed(2)}</b></td>
                <td className="l">{n.promotes.map((t, i) => <Tok key={i} text={t} />)}</td>
              </tr>
            ))}</tbody>
          </table></div>
          <Note>“Nudges toward” is what this neuron would push for if it alone fed the final vote. Most neurons don’t stand for anything we could name, so expect odd tokens.</Note>
          <EditedMlp d={d} />
        </div>
      );
    }}</Inside>
  );
}

// ------------------------------------------------------------ part 4: all layers
export function RepeatVisual() {
  const j = useJourney();
  return (
    <div className="jr-cells">
      {j.flow.layers.map((l, i) => (
        <div key={i} className={i > 0 && i - 1 === j.slot ? "on" : ""} title={`${l.layer < 0 ? "Before layer 0" : `After layer ${l.layer}`}: ${vis(l.guess.text)} ${pct(l.guess.p, 1)}`}>
          <small>{l.layer < 0 ? "start" : l.layer}</small><b>{vis(l.guess.text)}</b><small className="num">{pct(l.guess.p, 0)}</small>
        </div>
      ))}
    </div>
  );
}

export function ConfidenceVisual() {
  const { flow } = useJourney();
  return (
    <div className="jr-stack">
      <div className="jr-conf" role="img" aria-label={`Chance of ${vis(flow.final.winner.text)} after each layer, ending at ${pct(flow.layers.at(-1)!.final_p, 0)}`}>
        {flow.layers.map((l, i) => (
          <span key={i} title={`${l.layer < 0 ? "Before layer 0" : `After layer ${l.layer}`}: ${pct(l.final_p, 2)}`}><i style={{ height: `${Math.max(1, l.final_p * 100)}%` }} /></span>
        ))}
      </div>
      <div className="row faint jr-axis"><span>start</span><span className="spacer" /><span>after layer {flow.layers.at(-1)!.layer}</span></div>
      <Note>Height is the chance of {quote(flow.final.winner.text)} if the model had to answer right after that layer. The top of the chart is 100%.</Note>
    </div>
  );
}

// ------------------------------------------------------------ part 5: picking the word
export function MatchVisual() {
  const { flow, dim, vocab } = useJourney();
  const rows = flow.top.slice(0, 6);
  const lo = Math.min(...flow.logits.values), hi = rows[0]?.logit ?? 1;
  return (
    <div className="jr-stack">
      <div className="jr-widths out"><span>1 column of {dim}</span><span>compared with {vocab.toLocaleString()} rows</span><span>{vocab.toLocaleString()} scores</span></div>
      {rows.map((r, i) => <Bar key={r.id} on={i === 0} label={<Tok text={r.text} />} v={(r.logit - lo) / Math.max(hi - lo, 1e-9)} value={r.logit.toFixed(2)} />)}
      <Note>Bars start at the 200th best score ({lo.toFixed(2)}), so small gaps stay visible.</Note>
    </div>
  );
}

export function ProbsVisual() {
  const { flow, preview } = useJourney();
  const rows = flow.top.slice(0, 6);
  const rest = Math.max(0, 1 - rows.reduce((s, r) => s + r.p, 0));
  const raw = preview.stages[0];
  return (
    <div className="jr-stack">
      {raw && <ChanceLine slices={lineOf(raw)} hot={rows[0]?.id} tall label="Each candidate's share of 100% before sampling settings" />}
      {rows.map((r, i) => <Bar key={r.id} on={i === 0} label={<Tok text={r.text} />} v={r.p} value={<><small className="faint">{r.logit.toFixed(1)} →</small> {pct(r.p, 1)}</>} />)}
      <Bar label="everything else" v={rest} value={pct(rest, 1)} off />
    </div>
  );
}

export function FilterVisual() {
  const { preview: p, cfg } = useJourney();
  const stages = visibleSamplerStages(p);
  const [pick, setPick] = useState(0);
  const at = Math.min(pick, stages.length - 1);
  if (p.greedy) return <Note>Greedy mode is on: nothing is reshaped, the top token always wins.</Note>;
  const now = stages[at], prev = stages[Math.max(0, at - 1)];
  const ids = Array.from(new Set([...(prev?.top ?? []), ...(now?.top ?? [])].map((r) => r.id))).slice(0, 8);
  return (
    <div className="jr-stack">
      <div className="row" role="group" aria-label="Sampler stage">
        {stages.map((s, i) => (
          <button key={i} type="button" className={`btn sm${i === at ? " primary" : ""}`} aria-pressed={i === at} onClick={() => setPick(i)}>
            {i + 1} · {s.stage === "raw" ? "starting chances" : s.stage.replaceAll("_", " ")}
          </button>
        ))}
      </div>
      <p>{stageCaption(now, cfg)}</p>
      {ids.map((id) => {
        const r = now?.top.find((x) => x.id === id), old = prev?.top.find((x) => x.id === id);
        const gone = !r && ((now?.removedIds?.includes(id) ?? false) || !!now?.complete || (now?.alive ?? 0) <= (now?.top.length ?? 0));
        return <Bar key={id} off={gone} label={<Tok text={r?.text ?? old?.text ?? ""} />} v={r?.p ?? 0} value={gone ? "removed" : r ? pct(r.p, 1) : "further down"} />;
      })}
    </div>
  );
}

export function DiceVisual() {
  const { preview: p, cfg } = useJourney();
  if (p.greedy) return <Note>Greedy mode is on, so there is no draw: {quote(p.chosen?.text ?? "")} wins outright.</Note>;
  const stages = stagesOn(p, cfg);
  const slices = stages.length ? lineOf(stages[stages.length - 1]) : [];
  return (
    <div className="jr-stack">
      <ChanceLine
        slices={slices}
        point={p.u}
        hot={p.chosen?.id}
        tall
        label={p.u !== null ? `Final chances along a line, with the random point at ${p.u.toFixed(4)} landing on ${cleanWord(p.chosen?.text ?? "")}` : "Final chances along a line"}
      />
      <Note>{p.approximate || p.u === null
        ? <>This preview is approximate. The most likely pick is {quote(p.chosen?.text ?? "")}.</>
        : <>The draw is <b className="num">{p.u.toFixed(4)}</b>. It lands in the slice of {quote(p.chosen?.text ?? "")}, which covers {chance(p.chosen?.p ?? 0)} of the line.</>}</Note>
    </div>
  );
}

export function AppendVisual() {
  const { flow, preview } = useJourney();
  return (
    <p className="jr-quote">
      {flow.tokens.length > 14 ? "…" : ""}{flow.tokens.slice(-14).map((t) => t.text).join("")}
      <mark>{preview.chosen?.text}</mark>
    </p>
  );
}

export function MemoryVisual() {
  const j = useJourney();
  const arch = useLab((s) => s.info?.arch);
  const T = j.flow.tokens.length;
  const per = arch?.n_kv_heads && arch?.d_head ? 2 * arch.n_kv_heads * arch.d_head * j.nLayers : null;
  return (
    <div className="jr-stack">
      <div className="jr-toks">
        {j.flow.tokens.slice(-16).map((t, i) => <span key={i} className="flow-slot">{vis(t.text)}</span>)}
        {j.preview.chosen && <span className="flow-slot new">{vis(j.preview.chosen.text)}</span>}
      </div>
      <div className="jr-stats">
        <div><b className="num">{T}</b><span>tokens whose keys and values are kept</span></div>
        {j.flow.fresh || j.flow.cache_warning
          ? <div><b className="num">{T + 1}</b><span>tokens to work out next time for an exact answer</span></div>
          : <div><b className="num">1</b><span>new token to work out next time</span></div>}
        {per && <div><b className="num">{per.toLocaleString()}</b><span>numbers stored per token, across all layers</span></div>}
      </div>
    </div>
  );
}

export function LoopVisual() {
  const j = useJourney();
  const end = j.flow.end, after = afterSettings(j);
  return (
    <div className="jr-stack">
      <ol className="jr-flowline loop"><li><b>Read</b><span>the newest token</span></li><li><b>Think</b><span>{j.nLayers} layers</span></li><li><b>Pick</b><span>one token</span></li><li><b>Append</b><span>then start again</span></li></ol>
      <div className="jr-stats">
        <div><b className="num">{j.written}</b><span>tokens written so far</span></div>
        {end && <div><b className="num">{chance(ownStopChance(j.flow))}</b><span>is the model’s own chance of picking an end marker</span></div>}
        {end && after && <div><b className="num">{after}</b><span>is that chance after the settings</span></div>}
      </div>
    </div>
  );
}
