import { useState } from "react";
import { Explain } from "../../components/ui";
import { useJourney } from "./data";
import { Quiz, Step, stepFor } from "./steps";

// ---------------------------------------------------------------- one step
export function StepMaths({ step: plain, open }: { step: Step; open?: boolean }) {
  const j = useJourney(), step = stepFor(plain.id, j);
  return (
    <Explain key={String(open)} title="The exact details" open={open}>
      <p>{typeof step.maths === "function" ? step.maths(j) : step.maths}</p>
      {step.mixup && <p><b>Easy to mix up:</b> {step.mixup}</p>}
    </Explain>
  );
}

/** The plain explanation of a step, and what it looks like for the current text. */
export function StepIntro({ id }: { id: string }) {
  const j = useJourney();
  const step = stepFor(id, j);
  const now = step.now?.(j);
  return (
    <>
      <p className="jr-plain">{typeof step.plain === "function" ? step.plain(j) : step.plain}</p>
      {now && <p className="jr-now"><b>In your text:</b> {now}</p>}
    </>
  );
}

export function QuizBox({ quiz, hideLegend = false }: { quiz: Quiz; hideLegend?: boolean }) {
  const [pick, setPick] = useState<number | null>(null);
  const chosen = pick === null ? null : quiz.options[pick];
  return (
    <fieldset className="jr-quiz">
      <legend className={hideLegend ? "w-sr" : undefined}>Quick check</legend>
      <p>{quiz.q}</p>
      {quiz.options.map((o, i) => (
        <button key={i} type="button" aria-pressed={pick === i} className={`btn${pick === i ? (o.ok ? " right" : " wrong") : ""}`} onClick={() => setPick(i)}>
          {pick === i ? (o.ok ? "✓ " : "✗ ") : ""}{o.t}
        </button>
      ))}
      <p role="status" className="jr-quiz-why">{chosen && <><b>{chosen.ok ? "Correct." : "Not quite."}</b> {chosen.why}</>}</p>
    </fieldset>
  );
}
