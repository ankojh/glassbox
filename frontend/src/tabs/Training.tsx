import { useId, useState } from "react";
import { useApi, useLab, useRun } from "../store";
import { Card, Check, ErrorBox, Explain, Field, Loading, Num, Seg, Slider, TabHead } from "../components/ui";
import { Info } from "../components/Info";
import { LineChart, TokenHeat } from "../components/charts";
import { fmt } from "../lib/color";
import { FormattedNumber } from "../components/FormattedNumber";
import { CorpusWorkbench } from "../data/CorpusWorkbench";
import { VocabWorkbench } from "../vocab/VocabWorkbench";
import { BatchWorkbench } from "../batch/BatchWorkbench";
import { LossWorkbench } from "../loss/LossWorkbench";
import { BackwardWorkbench } from "../backward/BackwardWorkbench";
import { OptimizerWorkbench } from "../optimizer/OptimizerWorkbench";
import { FitWorkbench } from "../fit/FitWorkbench";
import { AdaptWorkbench } from "../adapt/AdaptWorkbench";
import { EvaluationWorkbench } from "../eval/EvaluationWorkbench";
import { PreferenceWorkbench } from "../preference/PreferenceWorkbench";
import { DistillWorkbench } from "../distill/DistillWorkbench";
import { Section, SectionList } from "../shell/SectionNavigation";
import { sectionBlocked } from "../shell/sections";
import { ResetWeightsButton } from "../weights/ResetWeights";
import { useWeightReset, useWeightsCleared } from "../weights/reset";
import { needsLayer, scopeAvailable, scopeSize, TRAIN_SCOPES, trainBlocked, useModelShape, type TrainScope } from "../model/shape";

export function Training() {
  const id = useId();
  const tr = useRun<any>();
  const ev = useRun<any>();
  const [text, setText] = useState("Q: What is the name of the lab's mascot?\nA: The lab's mascot is a purple axolotl named Ziggy.");
  const [prompt, setPrompt] = useState("Q: What is the name of the lab's mascot?\nA:");
  const [onlyAnswer, setOnlyAnswer] = useState(true);
  const [steps, setSteps] = useState(10);
  const [lr, setLr] = useState(3e-4);
  const m = useModelShape();
  const order = useLab((s) => s.state?.knobs.layer_order ?? null) as number[] | null;
  const { data: weights } = useApi<any>("/weights");
  const tensors: any[] = m.layers === null ? [] : weights?.tensors ?? [];
  const [pickedScope, setScope] = useState<TrainScope>("mlp");
  // Stored layer numbers, not places in the running order. Until one is picked, start two thirds of the way in.
  const [picked, setLayer] = useState<{ layer: number; model: string } | null>(null);
  const layers = m.layers ?? 0;
  const layer = picked && picked.model === m.name ? picked.layer : Math.min(Math.max(0, layers - 1), Math.round((layers * 2) / 3));
  const available = (s: TrainScope) => !tensors.length || scopeAvailable(tensors, s, layers);
  const scope = available(pickedScope) ? pickedScope : "all";
  const blocked = trainBlocked(tensors, scope, layer, m, order);
  const missing = TRAIN_SCOPES.filter((s) => !available(s.v));
  const noteShown = !m.special && tensors.length > 0 && missing.length > 0;
  const [opt, setOpt] = useState<"adam" | "sgd">("adam");
  const [evalText, setEvalText] = useState("The capital of France is Paris. Water boils at 100 degrees Celsius.");
  const losses: number[] = tr.data?.losses ?? [];
  // Results from before a reset describe weights the model no longer has.
  const [trainedOff, setTrainedOff] = useState(false);
  const [measuredOff, setMeasuredOff] = useState(false);
  useWeightsCleared(() => { setTrainedOff(true); setMeasuredOff(true); });
  const train = async () => {
    if (blocked) return;
    setTrainedOff(false);
    useWeightReset.setState({ training: true });
    await tr.run("/train", { text, steps, lr, scope, ...(needsLayer(scope) ? { layer } : {}), optimizer: opt, prompt: onlyAnswer ? prompt : null });
    useWeightReset.setState({ training: false });
  };
  return (
    <>
      <TabHead
        title="Training"
        info="loss"
        sub="Show the model your own text and adjust its weights in small steps (gradient descent). Watch the loss, which measures how badly it guessed. It often falls on the text you train on, but the model can get worse elsewhere, so check what it forgot."
        analogy="Like nudging every dial a tiny bit so the text you showed becomes less surprising."
      />
      <SectionList tab="training" title="Training" />
      <Section id="corpus"><CorpusWorkbench /></Section>
      <div style={{ height: 14 }} />
      <Section id="tokenizer"><VocabWorkbench /></Section>
      <div style={{ height: 14 }} />
      <Section id="batches"><BatchWorkbench /></Section>
      <div style={{ height: 14 }} />
      <Section id="loss"><LossWorkbench /></Section>
      <div style={{ height: 14 }} />
      <Section id="backward"><BackwardWorkbench /></Section>
      {/* It continues from a backward trace, which only ordinary text models can make. */}
      {!sectionBlocked("optimizer", m.special) && <Section id="optimizer"><OptimizerWorkbench /></Section>}
      <div style={{ height: 14 }} />
      <Section id="fit"><FitWorkbench /></Section>
      <div style={{ height: 14 }} />
      <Section id="adapters"><AdaptWorkbench /></Section>
      <div style={{ height: 14 }} />
      <Section id="preference"><PreferenceWorkbench /></Section>
      <div style={{ height: 14 }} />
      <Section id="distillation"><DistillWorkbench /></Section>
      <div style={{ height: 14 }} />
      <Section id="evaluation"><EvaluationWorkbench /></Section>
      <div style={{ height: 14 }} />
      <div className="grid2">
        <Section id="quick-training"><Card title="Teach the model something" info="gradient">
          <Field label="training text"><textarea className="input" rows={4} value={text} onChange={(e) => setText(e.target.value)} /></Field>
          <Check label="only learn the answer (don't train on the prompt part)" checked={onlyAnswer} onChange={setOnlyAnswer} />
          {onlyAnswer && <Field label="prompt part (must be the start of the training text)"><input className="input mono" value={prompt} onChange={(e) => setPrompt(e.target.value)} /></Field>}
          <div className="row">
            <label className="label" htmlFor={`${id}-scope`}>Weights allowed to change</label>
            <select id={`${id}-scope`} aria-describedby={noteShown ? `${id}-note` : undefined} className="input" value={scope} onChange={(e) => setScope(e.target.value as TrainScope)} aria-label="Scope" disabled={!!m.special}>
              {TRAIN_SCOPES.map((s) => (
                <option key={s.v} value={s.v} disabled={!available(s.v)}>
                  {s.l}{!available(s.v) ? " (not on this model)" : tensors.length && !needsLayer(s.v) ? ` (${scopeSize(tensors, s.v, layer)})` : ""}
                </option>
              ))}
            </select>
            {needsLayer(scope) && layers > 0 && (
              <>
                <label className="faint" htmlFor={`${id}-layer`}>layer</label>
                <Num id={`${id}-layer`} value={layer} onChange={(v) => setLayer({ layer: v, model: m.name })} min={0} max={layers - 1} label="Layer" />
                <span className="faint">{layers === 1 ? "the only one" : `0 to ${layers - 1}`}{!blocked && ` · ${scopeSize(tensors, scope, layer)} numbers`}</span>
              </>
            )}
          </div>
          {noteShown && (
            <p id={`${id}-note`} className="faint" data-testid="train-scope-note" style={{ margin: 0 }}>
              Quick training finds parts by the names Llama-style models use, and this model names its parts differently. You can still train everything, or all MLPs. To try the other choices, load a Llama-style model in Model builder.
            </p>
          )}
          {blocked && tensors.length > 0 && <p className="stale-result" role="status" data-testid="train-blocked">{blocked}</p>}
          <div className="grid3">
            <Slider label="learning rate" info="learning_rate" value={lr} min={1e-6} max={1e-2} log onChange={setLr} format={(v) => v.toExponential(1)} />
            <Slider label="steps" info="training_steps" value={steps} min={1} max={60} step={1} onChange={setSteps} />
          </div>
          <div className="row">
            <Seg value={opt} onChange={setOpt} label="Optimizer" info="optimizer" options={[{ v: "adam", l: "Adam" }, { v: "sgd", l: "plain SGD" }]} />
            <span className="faint"><Info term="adam" /> Adam · <Info term="sgd" /> SGD</span>
            <button className="btn primary" disabled={tr.loading || blocked !== null} onClick={() => void train()}>Train</button>
            <Loading on={tr.loading} label="training…" />
            <ResetWeightsButton />
          </div>
          <ErrorBox error={tr.error || tr.data?.error} />
          <p className="faint">Afterwards, put the question in the prompt (without the answer) and generate. Training adds up until you reset the weights, and that reset also removes manual weight edits.</p>
        </Card></Section>
        <Card title="Result" info="loss" hint={tr.data && !tr.data.error ? `${tr.data.params.toLocaleString()} trainable numbers · ${fmt(tr.data.seconds, 1)} s` : ""}>
          {losses.length > 0 ? (
            <>
              {trainedOff && <p className="stale-result" role="status">The weights have been reset since this run. These numbers describe the trained weights, not the model you have now.</p>}
              <div className="row small">
                <span>
                  loss: <b className="num">{fmt(losses[0], 3)}</b> →{" "}
                  <b className="num"><FormattedNumber value={losses[losses.length - 1]} format={(v) => fmt(v, 3)} /></b> nats
                </span>
              </div>
              <LineChart height={180} markers series={[{ name: "loss (nats per token)", values: losses }]} xLabels={losses.map((_, i) => String(i + 1))} />
              <span className="label-row"><span className="label">Gradient size per step</span><Info term="gradient" /></span>
              <LineChart height={120} series={[{ name: "gradient size", values: tr.data.grad_norms }]} xLabels={losses.map((_, i) => String(i + 1))} />
              <span className="label">How surprised the model is by each token, before → after (bits)</span>
              <TokenHeat tokens={tr.data.tokens.slice(1)} values={tr.data.before.map((b: number) => b / Math.LN2)} fmtV={(v) => `${fmt(v, 2)} bits before`} />
              <TokenHeat tokens={tr.data.tokens.slice(1)} values={tr.data.after.map((b: number) => b / Math.LN2)} fmtV={(v) => `${fmt(v, 2)} bits after`} />
            </>
          ) : <p className="faint">Loss curves and per-token surprise appear here after training.</p>}
        </Card>
      </div>
      <div className="grid2">
        <Section id="forgetting"><Card title="Did it forget anything?" info="catastrophic_forgetting" hint="measure loss on any other text">
          <textarea className="input" rows={3} value={evalText} onChange={(e) => setEvalText(e.target.value)} aria-label="Evaluation text" />
          <div className="row">
            <button className="btn" onClick={() => { setMeasuredOff(false); void ev.run("/loss", { text: evalText }); }}>Measure</button>
            <Loading on={ev.loading} />
            {ev.data && !ev.data.error && (
              <span className="small">
                mean loss <Info term="loss" />{" "}
                <b className="num"><FormattedNumber value={ev.data.mean} format={(v) => fmt(v, 3)} /></b> nats · perplexity <Info term="perplexity" />{" "}
                <b className="num"><FormattedNumber value={Math.exp(ev.data.mean)} format={(v) => fmt(v, 1)} /></b>
              </span>
            )}
          </div>
          {measuredOff && ev.data && !ev.data.error && <p className="stale-result" role="status">Measured before the weights were reset. Measure again for the model you have now.</p>}
          {ev.data?.losses && <TokenHeat tokens={ev.data.tokens.slice(1)} values={ev.data.losses.map((l: number) => l / Math.LN2)} fmtV={(v) => `${fmt(v, 2)} bits`} />}
          <p className="faint">Measure before and after training. If unrelated text gets harder, the update damaged general knowledge (catastrophic forgetting <Info term="catastrophic_forgetting" />). Smaller learning rates and narrower scopes forget less.</p>
        </Card></Section>
        <Explain title="What training actually does" open>
          <p>The loss <Info term="loss" /> is the average surprise (cross-entropy) of each true next token. <b>Backpropagation</b> computes, for every allowed weight, which direction would reduce it. The optimizer then nudges each weight a tiny step that way. Adam keeps running averages of past gradients so each weight gets its own step size.</p>
          <p>Pre-training did exactly this on trillions of tokens. Here you're doing it on one sentence, so the model memorises quickly, and overwrites other things just as quickly. Too high a learning rate makes the loss jump around or explode.</p>
          <p><b>Perplexity</b> <Info term="perplexity" /> is e<sup>loss</sup>: roughly how many equally likely options the model is choosing between per token.</p>
        </Explain>
      </div>
    </>
  );
}
