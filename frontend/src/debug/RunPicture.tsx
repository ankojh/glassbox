import type { ControlSnapshot } from "../control";
import { pct, vis } from "../lib/color";
import { useLab } from "../store";
import { eventOf, sizeInWords, STOP_NAMES, STOPS, whatIsNext, whatItDid, whereIs } from "./where";

const short = (v: number) => (Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v) < 0.01) ? v.toPrecision(3) : v.toFixed(2)).replace("-", "−");
const Chip = ({ t }: { t: string }) => <span className="chip-tok">{vis(t)}</span>;

const OVER: Record<string, string> = {
  complete: "The run is finished.", cancelled: "The run was stopped.", failed: "The run failed and what it was doing was dropped.",
  expired: "The run ended by itself, because nothing was heard from this page for a while.",
};

/** Where a run is on its way from the text to the next token, what the last step did, and the numbers it made. */
export function RunPicture({ snap, layers, busy }: { snap: ControlSnapshot | null; layers: number; busy?: string | null }) {
  const events = useLab((s) => s.debug.events);
  const at = whereIs(snap, layers);
  const place = at ? STOPS.indexOf(at.stop) : -1;
  const over = snap && OVER[snap.state];
  const next = snap && !over ? whatIsNext(snap) : null;
  const wrote = snap?.run?.output?.text ?? "";
  return (
    <figure className="run-pic" data-testid="run-picture" data-stop={at?.stop ?? ""} data-slot={at?.slot ?? ""}>
      <ol className="run-way" aria-label="The way of a run">
        {STOPS.map((s, i) => (
          <li key={s} className={`run-stop at-${s}${i === place ? " here" : i < place ? " past" : ""}`} aria-current={i === place ? "step" : undefined}>
            {s === "layers" ? (
              <>
                <span className="run-name">{layers === 1 ? "1 layer" : `${layers || "All"} layers`}</span>
                <span className="run-layers" aria-hidden="true">
                  {Array.from({ length: layers }, (_, l) => <span key={l} className={l === at?.slot ? "here" : l < (at?.read ?? 0) ? "past" : undefined} />)}
                </span>
              </>
            ) : <span className="run-name">{STOP_NAMES[s]}</span>}
            {i === place && <span className="run-here">{over ? "ended " : "now "}{s === "layers" ? `in layer ${at!.slot! + 1}` : "here"}</span>}
          </li>
        ))}
      </ol>
      <div className="run-now">
        <p role="status" data-testid="run-status">
          {!snap ? "Nothing has run yet. A run goes along this way once for each new token."
            : busy ? busy
              : over ? <>{over}{wrote && <> It wrote <Chip t={wrote} />.</>}</>
                : at ? <><b>{whatItDid(snap)}</b> {next && <>Next: {next}.</>}</>
                  : <>The model is ready and nothing has run yet. {next && <>Next: {next}.</>}</>}
        </p>
        {snap && at && !busy && <Numbers snap={snap} event={eventOf(snap, events)} over={!!over} />}
      </div>
    </figure>
  );
}

/** The numbers of the last step, as few as say something: chances, tokens, or the size and range of a table. */
function Numbers({ snap, event, over }: { snap: ControlSnapshot; event: ReturnType<typeof eventOf>; over: boolean }) {
  const b = snap.boundary!, d: any = b.details ?? {};
  const top: { id: number; text: string; p: number }[] = d.snapshot?.top ?? [];
  if (top.length) {
    return (
      <ul className="ba-list" aria-label="Chances for the next token at this step">
        {top.slice(0, 4).map((t) => (
          <li key={t.id}><span className="ba-tok">{vis(t.text ?? `id ${t.id}`)}</span><span className="ba-line"><span className="ba-track" aria-hidden="true"><span className="ba-fill" style={{ width: `${(t.p * 100).toFixed(2)}%` }} /></span><span className="ba-val">{pct(t.p)}</span></span></li>
        ))}
      </ul>
    );
  }
  const picked = snap.run?.draw && ["draw", "decode", "append"].includes(b.stage ?? "") ? (snap.run.draw.record as any)?.chosen : null;
  if (picked?.text !== undefined) return <p className="run-numbers">The picked token: <Chip t={picked.text} />{typeof picked.p === "number" && <> with a chance of <span className="num">{pct(picked.p)}</span></>}</p>;
  const encoded = snap.run?.prompt?.encoding?.tokens;
  if (b.stage === "encode" && encoded?.length) {
    return <p className="run-numbers">{encoded.length} tokens: {encoded.slice(0, 24).map((t, i) => <span key={i}><Chip t={t.text || t.piece} /> </span>)}{encoded.length > 24 && "…"}</p>;
  }
  if (!b.shape.length) return null;
  const m = event?.metrics;
  return (
    <p className="run-numbers">
      {over ? "The last step" : "It"} made a table of <b>{sizeInWords(b.axes, b.shape)}</b>
      {typeof m?.min === "number" && typeof m.max === "number" && <>, from <span className="num">{short(m.min)}</span> to <span className="num">{short(m.max)}</span></>}
      {typeof m?.mean === "number" && <>. The average is <span className="num">{short(m.mean)}</span></>}.{" "}
      <span className="faint">Name of this step: <span className="mono">{b.operation}</span></span>
    </p>
  );
}
