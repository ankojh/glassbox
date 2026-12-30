import { useId, useRef, useState } from "react";
import { useApi, useLab, useRun } from "../store";
import { Card, Check, ErrorBox, Explain, Field, Loading, Num, Seg, Slider } from "../components/ui";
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
import { FitWorkbench, useFitRunning } from "../fit/FitWorkbench";
import { AdaptWorkbench } from "../adapt/AdaptWorkbench";
import { EvaluationWorkbench } from "../eval/EvaluationWorkbench";
import { PreferenceWorkbench } from "../preference/PreferenceWorkbench";
import { DistillWorkbench } from "../distill/DistillWorkbench";
import { Fold, Page } from "../shell/Page";
import { openSection, sectionBlocked } from "../shell/sections";
import { TeachPicture } from "../training/TeachPicture";
import { lossSteps, stillHolds, teach, useTeach } from "../training/teach";
import { ResetWeightsButton } from "../weights/ResetWeights";
import { resetAllWeights, useWeightReset, useWeightsCleared, weightResetWait } from "../weights/reset";
import { needsLayer, scopeAvailable, scopeSize, TRAIN_SCOPES, trainBlocked, useModelShape, type TrainScope } from "../model/shape";
import { useLessonWait } from "../tour/actions";

const bits = (v: number | null) => (v === null ? null : v / Math.LN2);

export function Training() {
  const id = useId();
  const main = useRef<HTMLButtonElement>(null);
  const t = useTeach();
  const m = useModelShape();
  const state = useLab((s) => s.state);
  const order = (state?.knobs.layer_order ?? null) as number[] | null;
  const { data: weights, error: weightsError, reload } = useApi<any>("/weights");
  const tensors: any[] = m.layers === null ? [] : weights?.tensors ?? [];
  // Stored layer numbers, not places in the running order. Until one is picked, start two thirds of the way in.
  const layers = m.layers ?? 0;
  const layer = t.layer && t.layer.model === m.name ? t.layer.layer : Math.min(Math.max(0, layers - 1), Math.round((layers * 2) / 3));
  const available = (s: TrainScope) => !tensors.length || scopeAvailable(tensors, s, layers);
  const scope = available(t.scope) ? t.scope : "all";
  const missing = TRAIN_SCOPES.filter((s) => !available(s.v));
  const noteShown = !m.special && tensors.length > 0 && missing.length > 0;
  // Until the session is here, nobody can say whether the weights are still as loaded, and so whether undo is exact.
  const blocked = trainBlocked(tensors, scope, layer, m, order) ?? (!state ? "The button is grey until your session has opened." : null)
    ?? (!t.text.trim() ? "Write a sentence to teach first." : t.onlyAnswer && !t.text.startsWith(t.prompt) ? "The question part has to be the start of the sentence. Change it under “Teach it something else”." : null);
  const noList = weightsError !== null && weightsError !== undefined && !tensors.length && !m.special;
  const fitRunning = useFitRunning((s) => s.running);
  useLessonWait();
  const { pending, error: resetError } = useWeightReset();
  const lessonWait = weightResetWait();
  // A result belongs to the model it was made with.
  const run = t.run && t.run.model === state?.model_revision ? t.run : null;
  const holds = stillHolds(run, state);
  const changed = (state?.modified_weights.length ?? 0) > 0;
  const losses = run ? lossSteps(run.result) : [];

  const start = () => {
    if (blocked || t.running || pending) return;
    void teach({
      text: t.text, steps: t.steps, lr: t.lr, scope, ...(needsLayer(scope) ? { layer } : {}), optimizer: t.optimizer, prompt: t.onlyAnswer ? t.prompt : null,
    }).catch(() => {}); // The store keeps the reason, and the page shows it.
  };
  // The undo button goes away with the last change; keep the reader's place beside it.
  const undo = async () => { if (await resetAllWeights()) main.current?.focus(); };
  const why = blocked && !t.running && (
    <div className="row teach-why" data-testid="train-blocked">
      {noList
        ? <><span className="error" role="alert">The button is grey because the list of this model’s weights did not arrive. {weightsError}</span><button type="button" className="btn sm" onClick={reload}>Try again</button></>
        : <span className="small" role="status">{blocked}</span>}
      {m.special && <button type="button" className="btn sm" onClick={() => openSection("choose-model")}>Choose a text model</button>}
    </div>
  );
  const trainButton = (label: string, primary: boolean, testId: string) => (
    // Not `disabled`: the keyboard has to stay on it while the model is learning.
    <button ref={primary ? main : undefined} type="button" className={primary ? "btn primary" : "btn"} data-testid={testId} aria-disabled={t.running || pending || blocked !== null || undefined} onClick={start}>
      {t.running ? "Teaching…" : label}
    </button>
  );
  const trainError = t.error && <div className="error" role="alert" data-testid="teach-error">Nothing was taught. {t.error}</div>;

  return (
    <Page
      tab="training"
      info="loss"
      sentence="Show the model a sentence and nudge its numbers until it expects that sentence."
      picture={<TeachPicture run={run} />}
      next={(
        <>
          {trainButton(run && !run.undone ? "Teach it again" : "Teach it this sentence", true, "teach-now")}
          {changed && (holds && run!.runs !== null
            ? <button type="button" className="btn" data-testid="teach-undo" aria-disabled={pending || lessonWait !== null || undefined} onClick={() => { if (!pending && lessonWait === null) void undo(); }}>
                {pending ? "Undoing…" : run!.runs === 1 ? "Undo" : `Undo all ${run!.runs} runs`}
              </button>
            : <ResetWeightsButton />)}
          {why}
          {trainError}
          {resetError && <div className="error" role="alert">Not undone. {resetError}</div>}
          <p className="teach-sentence small">
            The sentence: <q>{t.text.length > 160 ? `${t.text.slice(0, 160)}…` : t.text}</q>{" "}
            <button type="button" className="link-btn" onClick={() => openSection("quick-training")}>Teach it something else →</button>
          </p>
          {changed && !(holds && run?.runs !== null) && !t.running && <p className="small muted teach-sentence">The model’s numbers were changed in other ways too, so the training can’t be undone alone.</p>}
          {fitRunning && <p className="small teach-sentence" role="status">A longer training run is still going. <button type="button" className="link-btn" onClick={() => openSection("fit")}>Show it →</button></p>}
        </>
      )}
      about="Training shows the model your own text and adjusts its weights in small steps (gradient descent). Watch the loss, which measures how badly it guessed. It often falls on the text you train on, but the model can get worse elsewhere, so check what it forgot."
      analogy="Like nudging every dial a tiny bit so the text you showed becomes less surprising."
    >
      <Fold id="quick-training" hint="your own text, how many steps, and which numbers may change">
        <div className="grid2">
          <Card title="Teach the model something" info="gradient">
            <Field label="training text"><textarea className="input" rows={4} value={t.text} onChange={(e) => useTeach.setState({ text: e.target.value })} /></Field>
            <Check label="only learn the answer (don't train on the prompt part)" checked={t.onlyAnswer} onChange={(onlyAnswer) => useTeach.setState({ onlyAnswer })} />
            {t.onlyAnswer && <Field label="prompt part (must be the start of the training text)"><textarea className="input mono" rows={2} value={t.prompt} onChange={(e) => useTeach.setState({ prompt: e.target.value })} /></Field>}
            <div className="row">
              <label className="label" htmlFor={`${id}-scope`}>Weights allowed to change</label>
              <select id={`${id}-scope`} aria-describedby={noteShown ? `${id}-note` : undefined} className="input" value={scope} onChange={(e) => useTeach.setState({ scope: e.target.value as TrainScope })} aria-label="Scope" disabled={!!m.special}>
                {TRAIN_SCOPES.map((s) => (
                  <option key={s.v} value={s.v} disabled={!available(s.v)}>
                    {s.l}{!available(s.v) ? " (not on this model)" : tensors.length && !needsLayer(s.v) ? ` (${scopeSize(tensors, s.v, layer)})` : ""}
                  </option>
                ))}
              </select>
              {needsLayer(scope) && layers > 0 && (
                <>
                  <label className="faint" htmlFor={`${id}-layer`}>layer</label>
                  <Num id={`${id}-layer`} value={layer} onChange={(v) => useTeach.setState({ layer: { layer: v, model: m.name } })} min={0} max={layers - 1} label="Layer" />
                  <span className="faint">{layers === 1 ? "the only one" : `0 to ${layers - 1}`}{!blocked && ` · ${scopeSize(tensors, scope, layer)} numbers`}</span>
                </>
              )}
            </div>
            {noteShown && (
              <p id={`${id}-note`} className="faint" data-testid="train-scope-note" style={{ margin: 0 }}>
                This page finds parts by the names Llama-style models use, and this model names its parts differently. You can still train everything, or all MLPs. To try the other choices, load a Llama-style model in Model builder.
              </p>
            )}
            <div className="grid3">
              <Slider label="learning rate" info="learning_rate" value={t.lr} min={1e-6} max={1e-2} log onChange={(lr) => useTeach.setState({ lr })} format={(v) => v.toExponential(1)} />
              <Slider label="steps" info="training_steps" value={t.steps} min={1} max={60} step={1} onChange={(steps) => useTeach.setState({ steps })} />
            </div>
            <div className="row">
              <Seg value={t.optimizer} onChange={(optimizer) => useTeach.setState({ optimizer })} label="Optimizer" info="optimizer" options={[{ v: "adam", l: "Adam" }, { v: "sgd", l: "plain SGD" }]} />
              <span className="faint"><Info term="adam" /> Adam · <Info term="sgd" /> SGD</span>
              {trainButton("Train", false, "train-from-form")}
              <Loading on={t.running} label="training…" />
              <ResetWeightsButton />
            </div>
            {why}
            {trainError}
            <p className="faint">Afterwards, put the question in the prompt (without the answer) and generate. Training adds up until you reset the weights, and that reset also removes manual weight edits.</p>
          </Card>
          <Card title="Result" info="loss" hint={run ? `${run.result.params.toLocaleString()} trainable numbers · ${fmt(run.result.seconds, 1)} s` : ""}>
            {run ? (
              <>
                {run.undone && <p className="stale-result" role="status">The weights have been reset since this run. These numbers describe the trained weights, not the model you have now.</p>}
                <div className="row small">
                  <span>
                    loss: <b className="num">{losses[0] === null ? "not a number" : fmt(losses[0], 3)}</b> →{" "}
                    <b className="num">{losses.at(-1) === null ? "not a number" : <FormattedNumber value={losses.at(-1)!} format={(v) => fmt(v, 3)} />}</b> nats
                  </span>
                </div>
                <LineChart height={180} markers series={[{ name: "loss (nats per token)", values: losses }]} xLabels={losses.map((_, i) => String(i))} yLabel="Loss before the first step (0) and after each step" />
                <span className="label-row"><span className="label">Gradient size per step</span><Info term="gradient" /></span>
                <LineChart height={120} series={[{ name: "gradient size", values: run.result.grad_norms }]} xLabels={run.result.grad_norms.map((_, i) => String(i + 1))} yLabel="Gradient size per step" />
                <span className="label">How surprised the model is by each token, before → after (bits)</span>
                <TokenHeat tokens={run.result.tokens.slice(1)} values={run.result.before.map(bits)} fmtV={(v) => `${fmt(v, 2)} bits before`} />
                <TokenHeat tokens={run.result.tokens.slice(1)} values={run.result.after.map(bits)} fmtV={(v) => `${fmt(v, 2)} bits after`} />
              </>
            ) : <p className="faint">Loss curves and per-token surprise appear here after training.</p>}
          </Card>
        </div>
        <Explain title="What training actually does" open>
          <p>The loss <Info term="loss" /> is the average surprise (cross-entropy) of each true next token. <b>Backpropagation</b> computes, for every allowed weight, which direction would reduce it. The optimizer then nudges each weight a tiny step that way. Adam keeps running averages of past gradients so each weight gets its own step size.</p>
          <p>Pre-training did exactly this on trillions of tokens. Here you're doing it on one sentence, so the model memorises quickly, and overwrites other things just as quickly. Too high a learning rate makes the loss jump around or explode.</p>
          <p><b>Perplexity</b> <Info term="perplexity" /> is e<sup>loss</sup>: roughly how many equally likely options the model is choosing between per token.</p>
        </Explain>
      </Fold>
      <Fold id="forgetting" hint="measure the loss on any other text"><Forgetting /></Fold>
      <Fold id="corpus" hint="import, clean and split a text of your own"><CorpusWorkbench /></Fold>
      <Fold id="tokenizer" hint="train a tokenizer"><VocabWorkbench /></Fold>
      <Fold id="batches" hint="batches, targets and masks"><BatchWorkbench /></Fold>
      <Fold id="loss" hint="training loss"><LossWorkbench /></Fold>
      <Fold id="backward" hint="backward pass, gradients"><BackwardWorkbench /></Fold>
      {/* It continues from a backward trace, which only ordinary text models can make. */}
      {!sectionBlocked("optimizer", m.special) && <Fold id="optimizer" hint="optimizer step"><OptimizerWorkbench /></Fold>}
      <Fold id="fit" hint="a training job you can pause, step and save" openWhen={fitRunning}><FitWorkbench /></Fold>
      <Fold id="adapters" hint="fine-tuning and LoRA"><AdaptWorkbench /></Fold>
      <Fold id="preference" hint="preference learning (DPO)"><PreferenceWorkbench /></Fold>
      <Fold id="distillation" hint="distillation, teacher and student"><DistillWorkbench /></Fold>
      <Fold id="evaluation" hint="evaluation of saved snapshots on kept-aside text"><EvaluationWorkbench /></Fold>
    </Page>
  );
}

function Forgetting() {
  const ev = useRun<any>();
  const [evalText, setEvalText] = useState("The capital of France is Paris. Water boils at 100 degrees Celsius.");
  // What was measured before a reset describes weights the model no longer has.
  const [measuredOff, setMeasuredOff] = useState(false);
  useWeightsCleared(() => setMeasuredOff(true));
  return (
    <Card title="Loss on another text" info="catastrophic_forgetting" hint="measure before and after training">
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
      <ErrorBox error={ev.error || ev.data?.error} />
      {measuredOff && ev.data && !ev.data.error && <p className="stale-result" role="status">Measured before the weights were reset. Measure again for the model you have now.</p>}
      {ev.data?.losses && <TokenHeat tokens={ev.data.tokens.slice(1)} values={ev.data.losses.map((l: number) => l / Math.LN2)} fmtV={(v) => `${fmt(v, 2)} bits`} />}
      <p className="faint">Measure before and after training. If unrelated text gets harder, the update damaged general knowledge (catastrophic forgetting <Info term="catastrophic_forgetting" />). Smaller learning rates and narrower scopes forget less.</p>
    </Card>
  );
}
