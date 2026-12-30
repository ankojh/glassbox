import { useRef, useState } from "react";
import { decode } from "../api";
import { useLab, useRun } from "../store";
import { Card, Check, ErrorBox, Explain, Field, Legend, Loading, Seg } from "../components/ui";
import { Info } from "../components/Info";
import { Heatmap } from "../components/Heatmap";
import { ProbBars, TokenHeat } from "../components/charts";
import { fmt, pct, vis } from "../lib/color";
import { FormattedNumber } from "../components/FormattedNumber";
import { ActivationVolumeWorkbench } from "../volume/ActivationVolumeWorkbench";
import { AttentionGraphWorkbench } from "../attention/AttentionGraphWorkbench";
import { GeometryWorkbench } from "../geometry/GeometryWorkbench";
import { Memory3DWorkbench } from "../memory/MemoryWorkbench";
import { CircuitsWorkbench } from "../circuits/CircuitsWorkbench";
import { SearchWorkbench } from "../search/SearchWorkbench";
import { NotebookWorkbench } from "../notebook/NotebookWorkbench";
import { RetrievalWorkbench } from "../retrieval/RetrievalWorkbench";
import { MultimodalWorkbench } from "../multimodal/MultimodalWorkbench";
import { RuntimeWorkbench } from "../runtime/RuntimeWorkbench";
import { FeaturesWorkbench } from "../features/FeaturesWorkbench";
import { Fold, Page } from "../shell/Page";
import { openSection, sectionById } from "../shell/sections";
import { PausedRunGroup } from "../debug/PausedRun";
import { MatteredPicture, useMattered } from "../experiments/MatteredPicture";
import { useModelShape } from "../model/shape";

function Compare() {
  const { state } = useLab();
  const cmp = useRun<any>();
  const [ex, setEx] = useState({ interventions: true, knobs: true, weights: true });
  const none = !state!.interventions.some((i) => i.enabled) && !state!.modified_weights.length && JSON.stringify(state!.knobs) === JSON.stringify(state!.default_knobs);
  const exclude = Object.entries(ex).filter(([, v]) => v).map(([k]) => k);
  const d = cmp.data;
  return (
    <Card title="With vs without your edits" info="kl_divergence" hint="same context, two runs">
      <div className="row">
        <span className="label">Remove for the second run:</span>
        <Check label={`interventions (${state!.interventions.filter((i) => i.enabled).length})`} checked={ex.interventions} onChange={(v) => setEx({ ...ex, interventions: v })} />
        <Check label="knob changes" checked={ex.knobs} onChange={(v) => setEx({ ...ex, knobs: v })} />
        <Check label={`weight edits (${state!.modified_weights.length})`} checked={ex.weights} onChange={(v) => setEx({ ...ex, weights: v })} />
        <button className="btn primary" onClick={() => cmp.run("/compare", { exclude, n: 32 })}>Compare</button>
        <Loading on={cmp.loading} />
      </div>
      {none && !d && <p className="small muted">You have not changed the model yet, so both runs will be the same. Change something in Attention, Surgery or Weights first.</p>}
      <ErrorBox error={cmp.error} />
      {d && (
        <>
          <p className="small">
            Difference between the two next-token distributions (KL divergence <Info term="kl_divergence" />):{" "}
            <b className="num"><FormattedNumber value={d.kl} format={(v) => fmt(v, 3)} /></b> nats. 0 means identical.
          </p>
          <div className="grid2" style={{ gap: 14 }}>
            <div className="col"><span className="label">With edits: next token</span><ProbBars rows={d.with.slice(0, 8)} max={1} /></div>
            <div className="col"><span className="label">Without: next token</span><ProbBars rows={d.without.slice(0, 8)} max={1} /></div>
          </div>
          <div className="grid2" style={{ gap: 14 }}>
            <div className="col"><span className="label">With edits: greedy continuation</span><div className="mono small" style={{ whiteSpace: "pre-wrap" }}>{d.gen_with}</div></div>
            <div className="col"><span className="label">Without: greedy continuation</span><div className="mono small" style={{ whiteSpace: "pre-wrap" }}>{d.gen_without}</div></div>
          </div>
          <span className="label">Tokens whose probability moved the most</span>
          <div className="scroll-x"><table className="t">
            <thead><tr><th>token</th><th style={{ textAlign: "right" }}>with</th><th style={{ textAlign: "right" }}>without</th></tr></thead>
            <tbody>
              {d.movers.map((m: any) => (
                <tr key={m.id}>
                  <td><span className="chip-tok">{vis(m.text)}</span></td>
                  <td className="num" style={{ textAlign: "right" }}><FormattedNumber value={m.with} format={(v) => pct(v, 2)} /></td>
                  <td className="num" style={{ textAlign: "right" }}><FormattedNumber value={m.without} format={(v) => pct(v, 2)} /></td>
                </tr>
              ))}
            </tbody>
          </table></div>
        </>
      )}
    </Card>
  );
}

function Attribution() {
  const { state, select, selPos } = useLab();
  const at = useRun<any>();
  const [method, setMethod] = useState<"grad" | "occlusion">("grad");
  const toks = state!.tokens.map((t) => t.text);
  return (
    <Card title="Which input tokens mattered?" info={method === "grad" ? "gradient_x_input" : "occlusion"} hint="for the model's next prediction at the end of the context">
      <div className="row">
        <Seg value={method} onChange={setMethod} label="Method" info={method === "grad" ? "gradient_x_input" : "occlusion"} options={[{ v: "grad", l: "gradient × input" }, { v: "occlusion", l: "occlusion (hide each token)" }]} />
        <span className="faint"><Info term="gradient_x_input" /> grad · <Info term="occlusion" /> occlusion</span>
        <button className="btn primary" onClick={() => at.run("/attribution", { method })}>Run</button>
        <Loading on={at.loading} label={method === "occlusion" ? "one forward pass per token…" : undefined} />
      </div>
      <ErrorBox error={at.error} />
      {at.data && (
        <>
          <p className="small">Explaining the prediction <span className="chip-tok">{vis(at.data.target.text)}</span> (log-probability {fmt(at.data.logprob, 2)}). {method === "grad" ? "Orange tokens pushed toward it, blue against (first-order estimate)." : "Darker = hiding this token lowered the probability more."}</p>
          <TokenHeat tokens={toks.slice(0, at.data.scores.length)} values={at.data.scores} symmetric={method === "grad"} onClick={(i) => select({ selPos: i })} sel={selPos} />
        </>
      )}
      <Explain title="Two ways to ask the same question">
        <p><b>Gradient × input</b> asks: if each token's embedding moved slightly, how fast would the log-probability change? It costs one backward pass but is only a local, linear estimate. <b>Occlusion</b> actually hides each token (masks attention to it) and re-runs the model. It's slower and blunter, but it measures a real effect.</p>
      </Explain>
    </Card>
  );
}

const PRESETS = [
  { name: "Eiffel Tower → Paris", clean: "The Eiffel Tower is located in the city of", corrupt: "The Colosseum is located in the city of", answer: "Paris", wrong: "Rome" },
  { name: "Who got the drink (IOI)", clean: "When Mary and John went to the store, John gave a drink to", corrupt: "When Mary and John went to the store, Mary gave a drink to", answer: "Mary", wrong: "John" },
  { name: "Plural agreement", clean: "The keys to the cabinet", corrupt: "The key to the cabinet", answer: "are", wrong: "is" },
];

function Patching() {
  const pt = useRun<any>();
  const [p, setP] = useState(PRESETS[0]);
  const [what, setWhat] = useState<"resid" | "heads">("resid");
  const d = pt.data;
  const g = decode(d?.grid);
  return (
    <Card title="Activation patching" info="activation_patching" hint="find where the deciding information lives">
      <div className="row" style={{ gap: 4 }}>
        {PRESETS.map((x) => <button key={x.name} className={`btn sm ${p.name === x.name ? "primary" : ""}`} onClick={() => setP(x)}>{x.name}</button>)}
      </div>
      <div className="grid2" style={{ gap: 10 }}>
        <Field label="clean prompt"><input className="input" value={p.clean} onChange={(e) => setP({ ...p, name: "custom", clean: e.target.value })} /></Field>
        <Field label="corrupted prompt (same number of tokens)"><input className="input" value={p.corrupt} onChange={(e) => setP({ ...p, name: "custom", corrupt: e.target.value })} /></Field>
        <Field label="answer for clean"><input className="input" value={p.answer} onChange={(e) => setP({ ...p, name: "custom", answer: e.target.value })} /></Field>
        <Field label="answer for corrupted"><input className="input" value={p.wrong} onChange={(e) => setP({ ...p, name: "custom", wrong: e.target.value })} /></Field>
      </div>
      <div className="row">
        <Seg value={what} onChange={setWhat} label="What to patch" options={[{ v: "resid", l: "residual stream (layer × position)" }, { v: "heads", l: "attention heads (layer × head)" }]} />
        <button className="btn primary" onClick={() => pt.run("/patching", { ...p, what })}>Run patching</button>
        <Loading on={pt.loading} label="~30 batched forward passes…" />
      </div>
      <ErrorBox error={pt.error || d?.error} />
      {d && g && (
        <>
          <p className="small">
            Logit difference <Info term="logit_difference" /> <span className="chip-tok">{vis(d.answer.text)}</span> − <span className="chip-tok">{vis(d.wrong.text)}</span>: clean <b className="num">{fmt(d.ld_clean, 2)}</b>, corrupted <b className="num">{fmt(d.ld_corrupt, 2)}</b>.
            Each cell shows how much of the clean answer is restored when only that activation is copied from the clean run (1 = fully, 0 = not at all).
          </p>
          <div className="scroll-x">
            <Heatmap data={g.data} rows={g.shape[0]} cols={g.shape[1]} ramp="div" range={[-1, 1]} cellH={13} maxCellW={what === "resid" ? 56 : 40}
              rowLabels={d.order.map((l: number) => `L${l}`)} labelW={36}
              colLabels={what === "resid" ? d.tokens.map((t: string, i: number) => (t === d.corrupt_tokens[i] ? t : `${t}*`)) : Array.from({ length: g.shape[1] }, (_, h) => `h${h}`)} labelH={what === "resid" ? 60 : 26}
              tip={(r, c, v) => `L${d.order[r]} ${what === "resid" ? `position ${c} ${vis(d.tokens[c])}` : `head ${c}`}: restores ${pct(v, 0)}`} />
          </div>
          <Legend ramp="div" lo="−1" hi="+1" label="fraction of the answer restored" />
          <p className="faint">Columns marked * are where the two prompts differ. Typically the information sits at the changed token in early layers, then moves to the last position in later layers: you can watch it travel.</p>
        </>
      )}
      <Explain title="Why patching works">
        <p>The two prompts are identical except for one detail that flips the answer. Run both, then re-run the corrupted one while pasting in a single activation from the clean run. If the model's answer flips back, that activation carried the deciding information. Sweeping over every layer and position (or head) maps where the information flows. This is how circuits like "indirect object identification" were found.</p>
      </Explain>
    </Card>
  );
}

const ABOUT = "Change one thing and measure the effect: compare the model with and without your edits, copy inner numbers (activations) from one run into another (patching), or see which input tokens mattered.";
const ANALOGY = "Like a fair test in science: change one thing, keep the rest the same.";

export function Experiments() {
  const { special } = useModelShape();
  return special ? <OtherModel /> : <TextModel />;
}

function TextModel() {
  const m = useMattered();
  const main = useRef<HTMLButtonElement>(null);
  const word = (t: string) => `“${vis(t.trim() || t)}”`;
  const label = m.hidden ? `Put ${word(m.hidden.text)} back` : m.top ? `Hide ${word(m.top.text)} and guess again` : "Hide a token and guess again";
  const why = m.empty ? "The button is grey because there is no text yet." : !m.data ? (m.error ? null : "The button is grey while the server tries your tokens.") : !m.top ? "The button is grey because there is no token to hide." : null;
  const off = !m.data || !m.top;
  return (
    <Page
      tab="experiments"
      sentence="Change one thing and measure what happens."
      picture={<MatteredPicture m={m} />}
      next={(
        <>
          <button ref={main} type="button" className="btn primary" data-testid="hide-token" aria-disabled={off || undefined} onClick={() => { if (!off) m.hide(m.hidden ? null : m.top); }}>{label}</button>
          <button type="button" className="link-btn" onClick={() => openSection("compare")}>{sectionById("compare").label} →</button>
          {why && <p className="small muted next-why" role="status">{why}</p>}
        </>
      )}
      about={ABOUT}
      analogy={ANALOGY}
    >
      {FOLDS}
    </Page>
  );
}

/** The test hides tokens of the text of an ordinary text model. Encoders and state-space models have tools of their own. */
function OtherModel() {
  return (
    <Page
      tab="experiments"
      sentence="Change one thing and measure what happens."
      picture={<p data-testid="experiments-other-model">The first test on this page hides one token and looks at the guess for the next one. It works on ordinary text models, and the loaded
          model is of another kind. Load an ordinary text model for it. The tools below that bring their own small model work with any model.</p>}
      next={<button type="button" className="btn primary" onClick={() => openSection("choose-model")}>Choose a text model</button>}
      about={ABOUT}
      analogy={ANALOGY}
    >
      {FOLDS}
    </Page>
  );
}

const FOLDS = (
  <>
    <Fold id="compare" hint="With vs without your edits"><Compare /></Fold>
    <Fold id="patching" hint="Activation patching: copy one inner number list from another run"><Patching /></Fold>
    <Fold id="attribution" hint="input attribution: gradient × input, and occlusion"><Attribution /></Fold>
    <Fold id="features" hint="Sparse features and linear probes"><FeaturesWorkbench /></Fold>
    <Fold id="retrieval" hint="retrieval-augmented generation (RAG)"><RetrievalWorkbench /></Fold>
    <Fold id="images" hint="Trace an image into language tokens"><MultimodalWorkbench /></Fold>
    <Fold id="runtime" hint="memory, precision and speed"><RuntimeWorkbench /></Fold>
    <Fold id="saved-runs" hint="notebook of saved runs and sweeps"><NotebookWorkbench /></Fold>
    <PausedRunGroup />
    <Fold id="circuits" hint="patching, ablation and attribution experiments"><CircuitsWorkbench /></Fold>
    <Fold id="search" hint="branch search: greedy, beam and sampled"><SearchWorkbench /></Fold>
    <Fold id="attention-graph" hint="attention graph in 3D"><AttentionGraphWorkbench mode="experiments" compact height={400} /></Fold>
    <Fold id="activation-volume" hint="activation volume in 3D"><ActivationVolumeWorkbench mode="experiments" compact height={360} /></Fold>
    <Fold id="geometry" hint="embedding geometry and residual paths in 3D"><GeometryWorkbench mode="experiments" compact height={400} /></Fold>
    <Fold id="memory" hint="cache and parameters in 3D"><Memory3DWorkbench mode="experiments" compact height={380} /></Fold>
  </>
);
