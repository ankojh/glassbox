import { ErrorBox, Loading, NoPrompt } from "../components/ui";
import { pct, vis } from "../lib/color";
import { useOwnInput } from "../lib/promptDraft";
import { useApi, useLab } from "../store";
import { fall, HARDLY, mattered, said, useHidden, type Without, type WithoutRow } from "./mattered";

const Tok = ({ t }: { t: string }) => <strong className="chip-tok">{vis(t)}</strong>;

/** The reader's own tokens with the effect of hiding each, measured on the server. */
export function useMattered() {
  const { tokens, around } = useOwnInput();
  const all = useLab((s) => s.state!.tokens);
  const uid = useHidden((s) => s.uid);
  const first = tokens[0]?.i ?? 0, last = (tokens.at(-1)?.i ?? -1) + 1;
  // Coming from Debug, the text here can be older than the one its run works on. The page reads the new one first.
  const behind = useLab((s) => (s.debug.snapshot?.session_revision ?? 0) > s.state!.revision);
  const { data, loading, error, reload } = useApi<Without>(last > first && !behind ? "/next/without" : null, { first, last });
  // After an edit the old answer stays until the new one is here. It is not about this text any more.
  const fresh = data && data.n_tokens === all.length && data.first === first && data.last === last && data.rows.every((r) => all[r.i].text === r.text) ? data : null;
  const top = mattered(fresh);
  const hidden = fresh?.rows.find((r) => all[r.i]?.uid === uid) ?? null;
  const hide = (r: WithoutRow | null) => useHidden.setState({ uid: r ? all[r.i]?.uid ?? null : null });
  return { data: fresh, loading, error, reload, top, hidden, hide, around, empty: last <= first };
}
export type Mattered = ReturnType<typeof useMattered>;

/** Which of the reader's tokens the guess leaned on. Pressing one hides it and shows the new guess. */
export function MatteredPicture({ m }: { m: Mattered }) {
  const { data, top, hidden } = m;
  if (m.empty) return <NoPrompt />;
  if (!data) {
    return m.error
      ? <div className="col"><ErrorBox error={`The tokens could not be tried. ${m.error}`} /><div><button type="button" className="btn sm" onClick={m.reload}>Try again</button></div></div>
      : <Loading on kind="bars" rows={4} label="hiding one token at a time…" />;
  }
  if (!data.guess) return <p>This model gives no chances: its numbers grew until the computer could no longer write them. Undo your weight changes first.</p>;
  const little = top && fall(data, top) < HARDLY;
  return (
    <figure className="mattered" data-testid="mattered-picture" data-top={top?.i} data-hidden={hidden?.i} aria-busy={m.loading || undefined}>
      <p className="mattered-head">The model’s guess for the next token is <Tok t={data.guess.text} /> with a chance of <span className="num">{pct(data.guess.p)}</span>. Under each of your tokens: the chance of that guess without it.</p>
      <ul className="mattered-toks" aria-label="Your tokens. Press one to hide it.">
        {data.rows.map((r) => {
          const f = Math.max(0, fall(data, r));
          return (
            <li key={r.i}>
              <button type="button" className={r === hidden ? "off" : r === top && !little ? "top" : undefined} aria-pressed={r === hidden} title={said(data, r)}
                aria-label={`${vis(r.text)}, ${r.p === null ? "no chance" : pct(r.p)} without it`} onClick={() => m.hide(r === hidden ? null : r)}>
                <span className="mattered-bar" aria-hidden="true"><span style={{ height: `${f * 100}%` }} /></span>
                <span className="mattered-tok">{vis(r.text)}</span>
                <span className="num">{r.p === null ? "none" : pct(r.p)}</span>
              </button>
            </li>
          );
        })}
      </ul>
      <p className="mattered-said" role="status" data-testid="mattered-said">
        {hidden ? <>{said(data, hidden)} {hidden.guess && hidden.guess.id !== data.guess.id ? <>Now it guesses <Tok t={hidden.guess.text} /> with a chance of <span className="num">{pct(hidden.guess.p)}</span>.</> : hidden.guess && "It is still the best guess."}</>
          : !top ? "There is only one token to work with. Write a longer text to compare tokens."
            : little ? "No single token mattered much here: without any one of them the chance stays about the same."
              : <><Tok t={top.text} /> mattered most. The taller the bar, the more the chance falls without that token.</>}
      </p>
      {hidden && hidden.chances.length > 0 && (
        <ul className="ba-list" aria-label={`Chances for the next token with and without ${vis(hidden.text)}`}>
          {[...hidden.chances].sort((a, b) => Math.max(b.before, b.now) - Math.max(a.before, a.now)).slice(0, 3).map((c) => (
            <li key={c.id}>
              <span className="ba-tok">{vis(c.text)}</span>
              <span className="ba-lines">
                {(["before", "now"] as const).map((k) => (
                  <span key={k} className="ba-line">
                    <span className="ba-when">{k === "before" ? "with" : "without"}</span>
                    <span className="ba-track" aria-hidden="true"><span className={`ba-fill ${k === "before" ? "was" : "now"}`} style={{ width: `${(c[k] * 100).toFixed(2)}%` }} /></span>
                    <span className="ba-val">{pct(c[k])}</span>
                  </span>
                ))}
              </span>
            </li>
          ))}
        </ul>
      )}
      <figcaption className="faint">
        Measured: the model ran again for each token, with that one hidden. Hiding a token here does not change your text.
        {data.skipped > 0 && ` Your text is long, so only its last ${data.rows.length} tokens were tried.`}
        {m.around > 0 && ` The ${m.around} tokens the chat format adds were left alone.`}
      </figcaption>
    </figure>
  );
}
