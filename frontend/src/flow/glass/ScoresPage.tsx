import React, { useEffect, useState } from "react";
import { stepById } from "../journey/steps";
import type { InsideData, MatchData } from "../journey/data";
import { percent } from "./moments";
import { cleanWord, quotedWord } from "./partShared";
import { WorkedScore } from "./pictures";
import {
  AttnBar, EditedNote, RowName, Say, Sec, StepTail, ToolLink, Waiting,
  pickRows, topScore, useAttention, useDetail, wordPlaces, type AttnPageProps,
  signed,
} from "./attnShared";

/** More rows than this are slow to read and to draw, so very long texts show the strongest ones. */
const ALL = 200;

/** The products of query and key as bars, with the running total drawn over them. */
export function Products({ m }: { m: Pick<MatchData, "products" | "dot"> }) {
  const n = m.products.length, top = Math.max(...m.products.map(Math.abs), 1e-9);
  const run: number[] = [];
  m.products.reduce((s, x, i) => (run[i] = s + x), 0);
  const lo = Math.min(0, ...run), hi = Math.max(0, ...run), span = hi - lo || 1;
  const y = (v: number) => 96 - ((v - lo) / span) * 92;
  return (
    <svg className="fa-products" viewBox={`0 0 ${n * 6} 150`} preserveAspectRatio="none" role="img" aria-label={`${n} products adding up to ${signed(m.dot, 1)}`}>
      <line x1="0" x2={n * 6} y1={y(0)} y2={y(0)} stroke="var(--fi-edge)" vectorEffect="non-scaling-stroke" />
      <polyline points={run.map((v, i) => `${i * 6 + 3},${y(v)}`).join(" ")} fill="none" stroke="var(--fi-spark)" strokeWidth="2.5" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
      {m.products.map((v, i) => {
        const h = (Math.abs(v) / top) * 23;
        return <rect key={i} x={i * 6 + 1} width="4" y={v >= 0 ? 126 - h : 126} height={Math.max(0.6, h)} fill={v >= 0 ? "var(--fi-blue)" : "var(--fi-line)"} />;
      })}
    </svg>
  );
}

function HowItAddsUp({ m, d }: { m: MatchData; d: InsideData }) {
  const plus = m.products.filter((x) => x > 0).reduce((a, b) => a + b, 0), minus = m.dot - plus;
  const big = m.products.map((p, i) => ({ p, i })).sort((a, b) => Math.abs(b.p) - Math.abs(a.p)).slice(0, 3);
  return (
    <>
      <p>
        The query and the key of {quotedWord(m.text)} are both lists of {d.dims.head_dim} numbers. Multiply them pair by pair and add up the{" "}
        {d.dims.head_dim} products. This is called a <strong>dot product</strong>.
      </p>
      <div className="fa-sumup">
        <Products m={m} />
        <div className="fa-legend">
          <span><i style={{ background: "var(--fi-spark)" }} />running total, ending at {signed(m.dot, 1)}</span>
          <span><i style={{ background: "var(--fi-blue)" }} />products that push the score up: +{plus.toFixed(1)}</span>
          <span><i style={{ background: "var(--fi-line)" }} />products that pull it down: −{Math.abs(minus).toFixed(1)}</span>
        </div>
      </div>
      <div className="jr-scroll">
        <table className="jr-tbl fi-num-tbl">
          <thead><tr><th>Number</th><th>query</th><th>× key</th><th>= product</th></tr></thead>
          <tbody>
            {big.map(({ p, i }) => <tr key={i}><td>#{i + 1}</td><td className="num">{signed(m.query[i], 2)}</td><td className="num">{signed(m.key[i], 2)}</td><td className="num">{signed(p, 2)}</td></tr>)}
            <tr><td colSpan={3}>the other {m.products.length - big.length} products</td><td className="num">{signed(m.dot - big.reduce((s, b) => s + b.p, 0), 2)}</td></tr>
            <tr><td colSpan={3}><b>dot product</b></td><td className="num"><b>{signed(m.dot, 2)}</b></td></tr>
          </tbody>
        </table>
      </div>
    </>
  );
}

export const Worked = WorkedScore;

export function ScoresPage({ onOpen, weights }: AttnPageProps) {
  const { j, d } = useAttention();
  const step = stepById.scores;
  const [picked, setPicked] = useState<number | null>(null);
  const [all, setAll] = useState(false);
  // Another text, layer or head has another best match, so start from that again.
  useEffect(() => setPicked(null), [j.flow, d?.slot, d?.head]);

  const keys = d?.query.keys ?? [];
  const best = topScore(keys);
  const { rows, rest } = pickRows(keys, all ? keys.map((k) => k.i) : wordPlaces(j), all ? ALL : 10);
  if (best && !rows.includes(best)) { rows.push(best); rows.sort((a, b) => a.i - b.i); }
  const k = (picked !== null ? keys[picked] : undefined) ?? best;
  const { data: m } = useDetail<MatchData>("/flow/match", { slot: d?.slot ?? 0, head: d?.head ?? 0, i: k?.i ?? 0 }, Boolean(d && k));

  const vals = rows.filter((r) => r.allowed).map((r) => r.score);
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals, 1e-9), span = hi - lo;
  const zero = (-lo / span) * 100;
  // What the best match would get if the scores were not divided first.
  const open = keys.filter((x) => x.allowed);
  const maxDot = Math.max(...open.map((x) => x.dot));
  const undivided = best ? Math.exp(best.dot - maxDot) / open.reduce((s, x) => s + Math.exp(x.dot - maxDot), 0) : 0;

  return (
    <>
      <div className="fi-picture">
        <AttnBar />
        {d && <EditedNote d={d} />}
        {d && k ? (
          <>
            <WorkedScore k={k} d={d} />
            <div className="fa-rows" role="group" aria-label="Every token’s score. Pick one to see its sum.">
              {rows.map((r) => (
                <button key={r.i} type="button" disabled={!r.allowed || j.locked} aria-pressed={r.i === k.i} className={`${r === best ? "hot" : ""}${r.allowed ? "" : " off"}`} onClick={() => setPicked(r.i)}>
                  <b><RowName k={r} rows={rows} /></b>
                  <span className="fa-track">
                    {r.allowed && <i style={r.score >= 0 ? { left: `${zero}%`, width: `${(r.score / span) * 100}%` } : { left: `${zero + (r.score / span) * 100}%`, width: `${(-r.score / span) * 100}%` }} />}
                  </span>
                  <em>{r.allowed ? r.score.toFixed(2) : "blocked"}</em>
                </button>
              ))}
            </div>
            {(rest > 0 || all) && (
              <button type="button" className="fi-pill-link fa-more" aria-expanded={all} onClick={() => setAll(!all)}>
                {all ? "Show only your words" : keys.length > ALL ? `Show the strongest ${ALL} of ${keys.length.toLocaleString()} tokens` : `Show all ${keys.length} tokens`}
              </button>
            )}
            <Say>A longer bar is a better fit; press a token to see its sum. Each list has {d.dims.head_dim} numbers, and dividing by the square root of that, {Number(Math.sqrt(d.dims.head_dim).toFixed(2))}, keeps the scores from growing too big.</Say>
          </>
        ) : <Waiting what="scores" />}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open><p>{step.plain as React.ReactNode}</p></Sec>
        {d && best && (
          <Sec t="In your text">
            <p>
              For head {d.head} in layer {d.layer}, {quotedWord(best.text)} (place {best.i}) fits best, with a score of {signed(best.score, 2)}.
              {lo < 0 && <> A score below zero is a bad fit: the two lists point away from each other.</>}
            </p>
            <p>A score has no unit and no limit. Only the gaps between scores count, as the next steps show.</p>
          </Sec>
        )}
        {d && k && (
          <Sec t={`How ${quotedWord(k.text)} gets ${signed(k.score, 2)}`}>
            {m ? <HowItAddsUp m={m} d={d} /> : <p>Loading the two lists…</p>}
          </Sec>
        )}
        <Sec t="The exact maths">
          <p>{typeof step.maths === "function" ? step.maths(j) : step.maths}</p>
          {d && best && (
            <p>
              Why divide by √{d.dims.head_dim}? Adding up {d.dims.head_dim} products gives large numbers, and softmax would then hand nearly
              everything to one token. Undivided, {quotedWord(best.text)} would take {percent(undivided)} here instead of {percent(best.w)}.
            </p>
          )}
        </Sec>
        <StepTail
          partId="scores" onOpen={onOpen} weights={weights} quiz={step.quiz}
          mixup={<p>A score is not a percentage, and {best ? signed(best.score, 1) : "a high score"} is not “good” on its own. It only means something next to the other scores of the same head.</p>}
          change={<><p>Multiply every score by a number (attention scale) or switch heads off, then run again.</p><div className="fi-links"><ToolLink tab="surgery">Tinker: Surgery</ToolLink></div></>}
        />
      </div>
    </>
  );
}
