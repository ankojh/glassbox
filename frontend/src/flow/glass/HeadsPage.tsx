import React, { useRef, useState } from "react";
import { api, staleDetail, decode, type Enc } from "../../api";
import { fmt, pct } from "../../lib/color";
import { repeatTestBlocked, useModelShape } from "../../model/shape";
import { stepById } from "../journey/steps";
import { percent } from "./moments";
import { cleanWord, quotedWord, isBreak, namedWord } from "./partShared";
import { SharedKeys } from "./QkvPage";
import {
  AttnBar, EditedNote, JOB_SHARE, PartLink, REPEAT_SHARE, SPREAD_SHARE, Say, Sec, StepTail, ToolLink, Waiting,
  headJob, numberWord, topLook, useAttention, useDetail, useHeadRows, wordPlaces,
  type AttnPageProps, type HeadStats, type Job,
} from "./attnShared";

type HeadsData = { order: number[]; entropy: Enc; first: Enc; self: Enc; prev: Enc; induction: Enc; induction_pairs: number };
type RepeatTest = { order: number[]; induction: Enc; loss_first: number; loss_second: number; sequence: string };

const JOBS: Record<Exclude<Job, null>, { name: string; means: string }> = {
  prev: { name: "Previous token", means: "looks one step back" },
  first: { name: "First token", means: "parks on the very first token" },
  self: { name: "Itself", means: "looks at the asking token itself" },
  repeat: { name: "Repeats", means: "finds an earlier copy and looks at what came next" },
  spread: { name: "Spread out", means: "looks a little at everything" },
};

/** The measured habits of one layer's heads on this text. */
function statsOf(h: HeadsData, slot: number, T: number): HeadStats[] {
  const [prev, first, self, entropy, ind] = [h.prev, h.first, h.self, h.entropy, h.induction].map((e) => decode(e)!);
  const n = prev.shape[1];
  // The most even a head could be: token number i can spread over i tokens at most.
  let even = 0;
  for (let i = 1; i <= T; i++) even += Math.log2(i) / T;
  return Array.from({ length: n }, (_, k) => {
    const at = slot * n + k;
    return { prev: prev.data[at], first: first.data[at], self: self.data[at], repeat: h.induction_pairs ? ind.data[at] : null, spread: even > 0 ? entropy.data[at] / even : 0 };
  });
}

/** The existing induction test: random tokens, twice in a row. */
function RepeatCheck({ slot }: { slot: number }) {
  const { j } = useAttention();
  const noTest = repeatTestBlocked(useModelShape());
  const [busy, setBusy] = useState(false);
  // The result belongs to the answer on screen: another model or an edit makes it out of date.
  const [kept, setKept] = useState<{ flow: unknown; test: RepeatTest } | null>(null);
  const now = useRef(j.flow); now.current = j.flow;
  const got = kept?.flow === j.flow ? kept.test : null;
  const [err, setErr] = useState<string | null>(null);
  const run = () => {
    const flow = j.flow;
    setBusy(true); setErr(null);
    api.post<RepeatTest>("/induction", { n: 24, seed: 0 }, { version: flow.version }).then((test) => { if (now.current === flow) setKept({ flow, test }); }).catch((e) => !staleDetail(e) && setErr(String(e.message || e))).finally(() => setBusy(false));
  };
  const a = decode(got?.induction);
  const row = a ? Array.from({ length: a.shape[1] }, (_, h) => a.data[slot * a.shape[1] + h]) : [];
  let top = 0;
  a?.data.forEach((v, i) => { if (v > a.data[top]) top = i; });
  const here = row.length ? row.indexOf(Math.max(...row)) : -1;
  return (
    <>
      <button type="button" className="fi-pill-link" disabled={busy || j.locked || noTest !== null} onClick={run}>{busy ? "Running…" : "Test every head on random tokens, said twice"}</button>
      {noTest && <p data-testid="repeat-test-unavailable">{noTest}</p>}
      {err && <p role="alert">{err}</p>}
      {got && a && (
        <p role="status">
          Best in this layer: head {here}, which gives {pct(row[here], 0)} of its attention to the right token. Best in the whole model: layer{" "}
          {got.order[Math.floor(top / a.shape[1])]}, head {top % a.shape[1]}, with {pct(a.data[top], 0)}. The model’s error (loss, lower is better) falls from {got.loss_first.toFixed(1)} the first
          time to {got.loss_second.toFixed(1)} on the repeat, because it can copy.
        </p>
      )}
    </>
  );
}

export function headPlaces(far: number[], words: number[], count: number) {
  return [...far, ...words].filter((i) => Number.isInteger(i) && i >= 0 && i < count);
}

export function HeadsPage({ onOpen, weights }: AttnPageProps) {
  const { j, d, layerNum } = useAttention();
  const step = stepById.heads;
  const rows = useHeadRows(d);
  const words = wordPlaces(j).slice(-14);
  // Tokens outside your words that some head looks at hardest. They stand in front in every row, so the rows line up.
  const far = [...new Set(d?.heads.map((x) => x.top.i) ?? [])].filter((i) => !words.includes(i)).sort((a, b) => a - b).slice(0, 2);
  const parked = d?.heads.filter((x) => x.top.i === 0).length ?? 0;
  const { data: h } = useDetail<HeadsData>("/heads", {});
  const T = j.flow.tokens.length;
  const stats = h && d ? statsOf(h, d.slot, T) : null;
  const jobs = stats?.map(headJob) ?? [];
  const most = d ? Math.max(...d.heads.map((x) => x.out_norm ?? 0)) : 0;
  const loud = d?.heads.find((x) => x.out_norm === most);
  const now = d ? topLook(d.query.keys) : undefined;
  const mine = stats?.[d?.head ?? 0];
  const cols = h?.induction_pairs ? (["prev", "first", "self", "repeat"] as const) : (["prev", "first", "self"] as const);
  const name = { prev: "Previous token", first: "First token", self: "Itself", repeat: "Repeats" } as const;

  return (
    <>
      <div className="fi-picture">
        <AttnBar head={false} />
        {d && <EditedNote d={d} />}
        {d && rows ? (
          <>
            <div className="fa-heads">
              {d.heads.map((x) => {
                return (
                  <button key={x.head} type="button" disabled={j.locked} aria-pressed={x.head === d.head} onClick={() => j.setHead(x.head)}>
                    <b>Head {x.head}</b>
                    <span className="fa-line" aria-hidden="true">
                      {headPlaces(far, words, T).map((i) => {
                        const a = Math.min(1, rows(x.head, i) * 1.1);
                        return <i key={i} className={`${a > 0.04 ? "lit" : ""}${far.includes(i) ? " far" : ""}`} style={{ ["--a" as string]: `${Math.round(a * 85)}%` }}>{cleanWord(j.flow.tokens[i].text)}</i>;
                      })}
                    </span>
                    <small>
                      <span>{percent(x.top.w)} on {x === d.heads.find((y) => isBreak(y.top.text)) ? namedWord(x.top.text) : quotedWord(x.top.text)}{x.top.i === d.pos ? ", itself" : ""}</span>
                      {x.out_norm !== null && <span className="fa-writes">writes {fmt(x.out_norm, 1)}<span className="fa-track"><i style={{ width: `${(x.out_norm / Math.max(most, 1e-9)) * 100}%` }} /></span></span>}
                    </small>
                  </button>
                );
              })}
            </div>
            <Say>
              {new Set(d.heads.map((x) => x.top.i)).size > 1 ? "Same tokens, but not every head lights up the same one" : "Here every head looks hardest at the same token"}; press a head to follow it. “Writes” is how much a head adds to the token’s own numbers.
              {parked > 0 && far.includes(0) && <> Heads that find nothing useful often rest on {quotedWord(j.flow.tokens[0].text)}, the {j.flow.tokens[0].special ? "marker" : "token"} at the very start of the text.</>}
            </Say>
          </>
        ) : <Waiting what="the heads" />}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open><p>Each layer runs several searches side by side, and each <strong>head</strong> has learned to look for something different. Here they all start from the same token.</p></Sec>
        {d && (
          <Sec t="In your text">
            <p>{step.now?.(j)}</p>
            {loud && loud.out_norm !== null && (
              <p>
                “Writes” is the strength of the list a head adds to the token’s own numbers. Head {loud.head} writes {fmt(loud.out_norm, 1)}, the quietest one{" "}
                {fmt(Math.min(...d.heads.map((x) => x.out_norm ?? Infinity)), 1)}. A head can look hard at a token and still write little.
              </p>
            )}
          </Sec>
        )}
        <Sec t="Do these heads have a job?">
          {stats && d && h ? (
            <>
              <p>
                Some heads have a habit that people can name. This is each head’s average over all {T} tokens of your text, with every token asking once
                {now && mine && jobs[d.head] === "first" && now.i !== 0 ? <>. That is why head {d.head} can park {pct(mine.first, 0)} on the first token on average, and still give {quotedWord(now.text)} {percent(now.w)} when the last token asks</> : ""}.
              </p>
              <div className="fa-jobs" role="table" aria-label={`Habits of the heads in layer ${layerNum}`}>
                <div role="row" className="head" style={{ ["--n" as string]: cols.length }}><span role="columnheader">Head</span>{cols.map((c) => <span role="columnheader" key={c}>{name[c]}</span>)}<span role="columnheader">Clear job?</span></div>
                {stats.map((s, n) => {
                  const job = jobs[n];
                  return (
                    <div role="row" key={n} style={{ ["--n" as string]: cols.length }} className={n === d.head ? "on" : ""}>
                      <b role="rowheader">{n}</b>
                      {cols.map((c) => <span role="cell" key={c} className={`num${job === c ? " hit" : ""}`}>{pct(s[c], 0)}</span>)}
                      <span role="cell" className={job ? "job" : "none"}>{job ? JOBS[job].name : "No clear job"}</span>
                    </div>
                  );
                })}
              </div>
              <p>
                <b>Previous token</b> {JOBS.prev.means}. <b>First token</b> {JOBS.first.means}. <b>Itself</b> {JOBS.self.means}. <b>Spread out</b> {JOBS.spread.means}. A
                job is only named when a head spends at least {pct(JOB_SHARE, 0)} of its attention on it on average, or is at least {pct(SPREAD_SHARE, 0)} as even
                as it could be. These limits are ours, and another text can give another answer.
              </p>
            </>
          ) : <p>Measuring the heads…</p>}
        </Sec>
        <Sec t="Heads that spot a repeat">
          <p>
            Some heads look for an earlier copy of the current token and then at what came <strong>after</strong> it, so the model can carry on a
            pattern it has seen. They are called <strong>induction heads</strong>.
          </p>
          {h && (
            <p>
              {h.induction_pairs
                ? `Your text (chat markers included) has ${h.induction_pairs} such repeats, which is little to go on. A head is named “Repeats” from ${pct(REPEAT_SHARE, 0)}.`
                : "Your text has no token that comes back with something new after it, so this cannot be measured here."}{" "}
              A cleaner test uses random tokens said twice, where nothing but copying can help:
            </p>
          )}
          {d && <RepeatCheck slot={d.slot} />}
        </Sec>
        {d && <Sec t="Which heads share keys and values"><SharedKeys d={d} /></Sec>}
        <Sec t="The exact maths"><p>{typeof step.maths === "function" ? step.maths(j) : step.maths}</p></Sec>
        <StepTail
          partId="heads" onOpen={onOpen} weights={weights}
          mixup={<p>Nobody gave the heads their jobs. They came out of training, most have none we can name, and a name only describes what a head does on some texts.</p>}
          quiz={{ q: `Why run ${d ? numberWord(d.dims.heads).toLowerCase() : "several"} small searches instead of one big one?`, options: [
            { t: "Each can look at something different at the same moment", ok: true, why: "Right. One head may follow the previous token while another finds the subject." },
            { t: "To read the text several times over", why: "All heads read the same text once, at the same time. They differ in what they look for." },
          ] }}
          change={<><p>Switch single heads off in Surgery, or see every head of every layer at once in Explore.</p><div className="fi-links"><ToolLink tab="surgery">Tinker: Surgery</ToolLink><ToolLink tab="attention">Explore: Attention</ToolLink><PartLink to="map" onOpen={onOpen}>Attention map</PartLink></div></>}
        />
      </div>
    </>
  );
}
