import { fmt } from "../lib/color";
import { EXAMPLE, lossSteps, saidText, stillHolds, useTeach, type TeachRun } from "./teach";
import { useLab } from "../store";

/** A loss in plain digits, never as 2.6e-4. */
export const lossText = (v: number | null | undefined): string =>
  v === null || v === undefined ? "not a number" : v > 0 && v < 0.0001 ? "under 0.0001" : v.toFixed(v < 0.01 ? 4 : 3);
const say = lossText;

/** Bars for the loss before the first step and after each one. */
function LossBars({ losses }: { losses: (number | null)[] }) {
  const top = Math.max(...losses.filter((v): v is number => v !== null), 1e-9);
  const first = losses[0], last = losses.at(-1);
  return (
    <div className="teach-loss">
      <div className={`teach-bars${losses.length > 30 ? " tight" : ""}`} role="img"
        aria-label={`Loss after each step: ${losses.map((v, i) => `${i} ${say(v)}`).join(", ")}`}>
        {losses.map((v, i) => (
          <span key={i} title={`${i === 0 ? "before" : `after step ${i}`}: ${say(v)}`} className={v === null ? "gone" : undefined}
            style={{ height: v === null ? "100%" : `${Math.max(1.5, (v / top) * 100)}%` }} />
        ))}
      </div>
      <div className="teach-axis"><span>before: <b className="num">{say(first)}</b></span><span>after {losses.length - 1} {losses.length === 2 ? "step" : "steps"}: <b className="num">{say(last)}</b></span></div>
    </div>
  );
}

const Said = ({ when, text }: { when: string; text: string }) => <div className="teach-said"><dt>{when}</dt><dd>{text}</dd></div>;

/** The loss of the reader's last run and what the model said before and after it, or an example until there is one. */
export function TeachPicture({ run }: { run: TeachRun | null }) {
  const running = useTeach((s) => s.running);
  const state = useLab((s) => s.state);
  const losses = run ? lossSteps(run.result) : EXAMPLE.losses;
  const broken = losses.some((v) => v === null);
  const prompt = run?.request.prompt ?? null;
  const answer = run && prompt !== null ? run.request.text.slice(prompt.length) : "";
  const guess = run?.result.guess;
  const notYet = !!guess?.after && guess.after.text !== answer && (losses.at(-1) ?? 0) > 0.5;
  return (
    <figure className="teach-pic" data-testid="teach-picture" data-example={run ? undefined : ""} aria-busy={running || undefined}>
      <figcaption className="teach-head">
        {!run && <span className="ls-badge">Example</span>}
        <span>How surprised the model is by the sentence, step by step (loss). Lower is better.</span>
      </figcaption>
      <LossBars losses={losses} />
      {(!run || guess) && (
        <dl className="teach-talk">
          <Said when="Asked" text={run ? (prompt ?? "").trim() : "Q: What is the name of the lab's mascot? A:"} />
          <Said when="Before" text={run ? saidText(guess?.before, answer) || "(no answer: its scores were not numbers)" : EXAMPLE.before} />
          <Said when="After" text={run ? saidText(guess?.after, answer) || "(no answer: its scores are not numbers any more)" : EXAMPLE.after} />
        </dl>
      )}
      <p className="small muted" role="status" data-testid="teach-status">
        {running ? "Teaching. This takes a few seconds on a small model, and you can look at other pages meanwhile."
          : !run ? "Recorded earlier on SmolLM2-135M. Press the button to do the same with the model you have loaded."
            : run.undone ? "Undone. Every learned number is back at the value it was loaded with, so the model answers as it did before."
              : broken ? "The steps were too big and broke the model: its numbers grew until the computer could no longer write them. Undo it, then try a smaller learning rate."
                : !stillHolds(run, state) ? "The model has changed in other ways since this run, so it may answer differently now."
                  : (losses.at(-1) ?? 0) > (losses[0] ?? 0) ? "The loss went up, so the model learned nothing useful here. Undo it, then try a smaller learning rate."
                    : `This is your run: ${run.result.params.toLocaleString()} of the model's numbers were nudged ${run.request.steps} ${run.request.steps === 1 ? "time" : "times"} in ${run.result.seconds < 1 ? "under a second" : `${fmt(run.result.seconds, 0)} s`}.${notYet ? " It does not expect the sentence yet. Teach it again, or choose more steps." : ""}`}
      </p>
    </figure>
  );
}
