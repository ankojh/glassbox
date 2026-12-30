import type { ReactNode } from "react";

const WORDS = ["The", "cat", "sat", "on", "the"];
/** How strongly the last word looks back at each earlier one in the drawing. Made up: it shows the idea, not a run. */
const LOOKS = [1, 5, 3, 2];
const GUESSES: [string, number][] = [["mat", 92], ["floor", 40], ["rug", 18]];

const Tokens = ({ asking = false }) => (
  <span className="learn-tokens">{WORDS.map((w, i) => <b key={i} className={asking && i === WORDS.length - 1 ? "is-asking" : undefined}>{w}</b>)}</span>
);

const STAGES: { id: string; name: string; says: string; href: string; mark: ReactNode }[] = [
  { id: "text", name: "Text", says: "what you write", href: "#flow/text", mark: <span className="learn-sentence">{WORDS.join(" ")} <i /></span> },
  { id: "tokens", name: "Tokens", says: "small pieces", href: "#flow/tokenizer", mark: <Tokens /> },
  {
    id: "context", name: "Context", says: "attention looks back", href: "#flow/attention",
    mark: <span className="learn-looks">
      {/* Five equal columns, so each curve ends over the middle of its word. */}
      <svg viewBox="0 0 100 24" preserveAspectRatio="none">
        {LOOKS.map((w, i) => <path key={i} d={`M90 24 C90 ${2 + i * 4} ${10 + i * 20} ${2 + i * 4} ${10 + i * 20} 24`} strokeWidth={w} />)}
      </svg>
      <Tokens asking />
    </span>,
  },
  {
    id: "prediction", name: "Prediction", says: "likely next tokens", href: "#flow/probabilities",
    mark: <span className="learn-guesses">{GUESSES.map(([w, size]) => <span key={w}><b>{w}</b><i><i style={{ width: `${size}%` }} /></i></span>)}</span>,
  },
];

/** From text to the next token in one line of four pictures. Each one opens the part of Flow that shows it for the reader's own text. */
export const LearnPath = () => (
  <figure className="learn-path" aria-label="How a model gets from text to a prediction">
    <ol>
      {STAGES.map(({ id, name, says, href, mark }, i) => (
        <li key={id}>
          <a href={href} data-testid={`learn-stage-${id}`}>
            <span className="learn-stage-n" aria-hidden="true">{i + 1}</span>
            <span className="learn-stage-name"><b>{name}</b> <span>{says}</span></span>
            <span className="learn-mark" aria-hidden="true">{mark}</span>
          </a>
        </li>
      ))}
    </ol>
    <figcaption><b>Made-up example:</b> after “{WORDS.join(" ")}”, “{GUESSES[0][0]}” is likely. The walk uses your own text.</figcaption>
  </figure>
);
