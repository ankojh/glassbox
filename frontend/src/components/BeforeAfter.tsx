import { useApi, type LabState } from "../store";
import { pct, vis } from "../lib/color";
import { Loading } from "./ui";

type Side = { top: { id: number; text: string; p: number }; rows: number[] } | null;
/** The next token's chances with and without one kind of change. A side is null when its scores are no longer numbers. */
export type Effect = { of: "knobs" | "weights"; changed: boolean; n_tokens: number; tokens: { id: number; text: string }[]; before: Side; now: Side };

/** The tokens to draw: both leaders, then the ones with the highest chance on either side, in the order they had before. */
export function effectRows(e: Effect, count: number): { id: number; text: string; before: number | null; now: number | null }[] {
  const rows = e.tokens.map((t, i) => ({ ...t, before: e.before?.rows[i] ?? null, now: e.now?.rows[i] ?? null }));
  const best = (r: (typeof rows)[number]) => Math.max(r.before ?? 0, r.now ?? 0);
  const lead = (r: (typeof rows)[number]) => (r.id === e.before?.top.id || r.id === e.now?.top.id ? 1 : 0);
  return [...rows].sort((a, b) => lead(b) - lead(a) || best(b) - best(a)).slice(0, count)
    .sort((a, b) => (b.before ?? 0) - (a.before ?? 0) || (b.now ?? 0) - (a.now ?? 0));
}

const Tok = ({ t }: { t: string }) => <strong className="chip-tok">{vis(t)}</strong>;

function Bar({ p, kind, label }: { p: number | null; kind: "was" | "now"; label: string }) {
  return (
    <span className="ba-line">
      {label && <span className="ba-when">{label}</span>}
      <span className="ba-track" aria-hidden="true"><span className={`ba-fill ${kind}`} style={{ width: `${((p ?? 0) * 100).toFixed(2)}%` }} /></span>
      <span className="ba-val">{p === null ? "none" : pct(p)}</span>
    </span>
  );
}

/** `same` says why there is nothing to compare yet. */
export function BeforeAfter({ of, hasText, count = 4, same }: { of: Effect["of"]; hasText: boolean; count?: number; same?: string }) {
  const { data, loading, error, reload } = useApi<Effect>(hasText ? "/next/effect" : null, { of });
  if (!hasText) return <p className="faint">Write a prompt in the Prompt panel and press Apply prompt to see the chances.</p>;
  if (error && !data) {
    return (
      <div className="row">
        <span className="error" role="alert">The chances could not be worked out. {error}</span>
        <button type="button" className="btn sm" onClick={reload}>Try again</button>
      </div>
    );
  }
  if (!data) return <Loading on={loading || !error} kind="bars" rows={count} />;
  const { before, now, changed } = data;
  return (
    <figure className="ba" data-testid={`before-after-${of}`} aria-busy={loading || undefined}>
      <p className="ba-head" role="status">
        {!changed ? now && <>Most likely next token: <Tok t={now.top.text} /> <span className="num">{pct(now.top.p)}</span></>
          : now ? <>Most likely next token: {before && <><Tok t={before.top.text} /> <span className="num">{pct(before.top.p)}</span> before, </>}<Tok t={now.top.text} /> <span className="num">{pct(now.top.p)}</span> now</>
            : <>{before && <>Most likely next token before: <Tok t={before.top.text} /> <span className="num">{pct(before.top.p)}</span>. </>}Now the model is broken: its numbers grew until the computer could no longer write them, so there are no chances at all.</>}
        {!changed && !now && <>This model gives no chances: its numbers grew until the computer could no longer write them.</>}
      </p>
      {(before || now) && (
        <ul className="ba-list" aria-label="Chances for the next token">
          {effectRows(data, count).map((r) => (
            <li key={r.id}>
              <span className="ba-tok">{vis(r.text)}</span>
              <span className="ba-lines">
                <Bar p={r.before} kind="was" label={changed ? "before" : ""} />
                {changed && <Bar p={r.now} kind="now" label="now" />}
              </span>
            </li>
          ))}
        </ul>
      )}
      <figcaption className="faint">
        {!changed && same ? `${same} ` : ""}These are the model’s own chances, before temperature and the other Sampling settings. All other tokens share the rest.
      </figcaption>
    </figure>
  );
}

/** Any switch or weight change empties the KV cache under the usual policy, and with it what the reader changed in there. */
export function cacheEditsLost(s: LabState | null | undefined): string {
  const c = s?.cache;
  return c && c.policy === "truncate" && c.ghost + c.edited + c.disabled > 0 ? " Any change here also erases your edits to the KV cache." : "";
}
