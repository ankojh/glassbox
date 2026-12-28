import React, { useMemo } from "react";
import { decode } from "../../api";
import type { OutData } from "../journey/data";
import { stepById } from "../journey/steps";
import { PartLink, Say, Sec, StepTail, ToolLink, signed, useAttention } from "./attnShared";
import type { Candidate } from "./out";
import { Finished, CandidateBar, nameOf, spoken, useFollowed, useOut, type OutPageProps } from "./outShared";
import { cleanWord, quotedWord } from "./partShared";
import { Products } from "./ScoresPage";

/** The biggest products of the list and the word's row, and everything else, down to the score. */
function AddsUp({ s, dim }: { s: OutData["score"]; dim: number }) {
  const { list, row, products } = useMemo(() => {
    const read = (e: OutData["score"]["list"]) => Array.from(decode(e)!.data as ArrayLike<number>);
    return { list: read(s.list), row: read(s.row), products: read(s.products) };
  }, [s]);
  const big = products.map((p, i) => ({ p, i })).sort((a, b) => Math.abs(b.p) - Math.abs(a.p)).slice(0, 5);
  // What is left is taken from the score itself, so the column adds up to exactly the number shown.
  const shown = big.map((b) => Number(b.p.toFixed(2))), bias = s.bias === null ? 0 : Number(s.bias.toFixed(2));
  const rest = Number(s.logit.toFixed(2)) - shown.reduce((a, b) => a + b, 0) - bias;
  return (
    <>
      <p>
        The finished list and the row of {spoken(s.text)} both have {dim.toLocaleString()} numbers. Multiply them pair by pair and add up the products. This is a <strong>dot product</strong>, the same sum as in attention.
      </p>
      <div className="fa-sumup">
        <Products m={{ products, dot: s.sum }} />
        <div className="fa-legend">
          <span><i style={{ background: "var(--fi-spark)" }} />running total, ending at {signed(s.logit, 2)}</span>
          <span><i style={{ background: "var(--fi-blue)" }} />products that push the score up</span>
          <span><i style={{ background: "var(--fi-line)" }} />products that pull it down</span>
        </div>
      </div>
      <div className="jr-scroll">
        <table className="jr-tbl fi-num-tbl" data-testid="score-table">
          <thead><tr><th>Number</th><th>list</th><th>× row</th><th>= product</th></tr></thead>
          <tbody>
            {big.map(({ p, i }) => <tr key={i}><td>#{i + 1}</td><td className="num">{signed(list[i], 2)}</td><td className="num">{signed(row[i], 2)}</td><td className="num">{signed(p, 2)}</td></tr>)}
            <tr><td colSpan={3}>the other {(products.length - big.length).toLocaleString()} products</td><td className="num">{signed(rest, 2)}</td></tr>
            {s.bias !== null && <tr><td colSpan={3}>this word’s own bias, a learned extra</td><td className="num">{signed(s.bias, 2)}</td></tr>}
            <tr><td colSpan={3}><b>score</b></td><td className="num"><b>{signed(s.logit, 2)}</b></td></tr>
          </tbody>
        </table>
      </div>
      <p>The list and the row are shown with two decimals but multiplied in full{s.scale !== 1 && <>, and every product also carries your scale of {Number(s.scale.toFixed(3))}</>}. No single number decides: hundreds of small ones add up.</p>
    </>
  );
}

/** How many words get which score, with the followed one marked. */
function Spread({ d, c }: { d: OutData["spread"]; c: Candidate }) {
  const top = Math.max(...d.bins), n = d.bins.length, at = ((c.logit - d.lo) / Math.max(d.hi - d.lo, 1e-9)) * 100;
  const mean = ((d.mean - d.lo) / Math.max(d.hi - d.lo, 1e-9)) * 100;
  return (
    <div className="fo-spread">
      <div className="fo-spread-tag" aria-hidden="true"><b style={at > 50 ? { right: `${100 - at}%` } : { left: `${at}%` }}>{nameOf(c.text)} {signed(c.logit, 1)}</b></div>
      <div className="fo-spread-plot">
        <svg viewBox={`0 0 ${n} 100`} preserveAspectRatio="none" role="img" aria-label={`Scores of ${d.count.toLocaleString()} words, from ${signed(d.lo, 1)} to ${signed(d.hi, 1)}, most of them near ${signed(d.mean, 1)}`}>
          <path d={`M0 100 ${d.bins.map((b, i) => { const y = 100 - (b ? Math.max(1.2, (b / top) * 98) : 0); return `L${i} ${y} L${i + 1} ${y}`; }).join(" ")} L${n} 100 Z`} fill="var(--fi-line)" />
        </svg>
        <i style={{ left: `${at}%` }} />
      </div>
      <div className="fo-axis" aria-hidden="true"><span>{signed(d.lo, 1)}<small>lowest</small></span><span style={{ left: `${mean}%` }}>{signed(d.mean, 1)}<small>average</small></span><span>{signed(d.hi, 1)}<small>highest</small></span></div>
    </div>
  );
}

export function UnembeddingPage({ onOpen, weights }: OutPageProps) {
  const { j, arch } = useAttention();
  const { data, error } = useOut();
  const { c, best } = useFollowed(data);
  const step = stepById.match, s = data && data.score.id === c.id ? data.score : null;
  const rows: Candidate[] = j.flow.top.slice(0, 8).map((t, i) => ({ ...t, rank: i + 1 }));
  if (!rows.some((r) => r.id === c.id)) rows.push(c);
  const lo = Math.min(0, ...rows.map((r) => r.logit)), hi = Math.max(...rows.map((r) => r.logit), 1e-9), span = hi - lo, zero = (-lo / span) * 100;
  const parts = useMemo(() => {
    if (!s) return null;
    const v = decode(s.products)!.data as ArrayLike<number>;
    let plus = Math.max(0, s.bias ?? 0);
    for (let i = 0; i < v.length; i++) if (v[i] > 0) plus += v[i];
    return Number(plus.toFixed(2));
  }, [s]);
  const total = Number(c.logit.toFixed(2));
  // The gap that matters is to the favourite, or from the favourite to the runner-up.
  const other = c.id === best.id ? rows[1] : best, [a, b] = c.logit >= other.logit ? [c, other] : [other, c], gap = a.logit - b.logit;
  const tied = data?.tied ?? Boolean(arch?.tied_embeddings);

  return (
    <>
      <div className="fi-picture">
        <Finished j={j} />
        {data?.fresh && !j.flow.fresh && <div className="fi-layer-notice" role="status"><p>The last step was missing, so these numbers come from a fresh run.</p></div>}
        <CandidateBar c={c} />
        {s && !s.matches && <div className="fi-layer-notice" role="status"><p>One of your edits changed the scores directly, so the products below no longer add up to them.</p></div>}
        <div className="fi-eq" data-testid="logit-sum" aria-label={`Score of ${cleanWord(c.text)}: ${signed(total, 2)}`}>
          {parts !== null && <><span>{parts.toFixed(2)}<small>speaks for it</small></span><u>−</u><span>{(parts - total).toFixed(2)}<small>speaks against it</small></span></>}
          <span className="fi-eq-res">{parts !== null && <u>=</u>}<span>{signed(total, 2)}<small>score for {quotedWord(c.text)}</small></span></span>
        </div>
        <div className="fa-rows" role="group" aria-label="The words with the highest scores. Pick one to follow it.">
          {rows.map((r) => (
            <button key={r.id} type="button" disabled={j.locked} aria-pressed={r.id === c.id} className={r.id === c.id ? "hot" : ""} onClick={() => j.setWord(r.id)}>
              <b>{nameOf(r.text)}</b>
              <span className="fa-track"><i style={r.logit >= 0 ? { left: `${zero}%`, width: `${(r.logit / span) * 100}%` } : { left: `${zero + (r.logit / span) * 100}%`, width: `${(-r.logit / span) * 100}%` }} /></span>
              <em>{signed(r.logit, 2)}</em>
            </button>
          ))}
        </div>
        <Say>The last token’s list is compared with all {j.vocab.toLocaleString()} words the model knows, and each gets a score. Press a word to follow it from here on; now it is {spoken(c.text, j.flow.end?.text)}.</Say>
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>{step.plain as React.ReactNode}</p>
          <p>These raw scores are called <strong>logits</strong>. “Unembedding” is the way back: the embedding turned a word into a list, and this step finds the words that go with a list. (By “word” we mean a token here, which can also be a piece of a word or a sign.)</p>
        </Sec>
        <Sec t="In your text">
          <p>{step.now?.(j)}</p>
          {c.id !== best.id && <p>{spoken(c.text)} has {signed(c.logit, 2)}, which puts it at number {c.rank.toLocaleString()} of {j.vocab.toLocaleString()}.</p>}
        </Sec>
        <Sec t={`How ${quotedWord(c.text)} gets ${signed(c.logit, 2)}`}>
          {s ? <AddsUp s={s} dim={j.dim} /> : <p>{error ? `Could not load the sum: ${error}` : "Loading the two lists…"}</p>}
        </Sec>
        {data && (
          <Sec t={`All ${data.spread.count.toLocaleString()} scores at once`}>
            <Spread d={data.spread} c={c} />
            <p>The hill shows how many words get which score. Most are near the average of {signed(data.spread.mean, 1)}. The few words that would make sense here are so far to the right, and so few, that the hill does not show them.</p>
          </Sec>
        )}
        <Sec t="Only the gaps count">
          <p>
            A score of {signed(c.logit, 2)} means nothing by itself. Add 5 to every score and the model would say exactly the same. What counts is how far one word is ahead of another.
          </p>
          <p>{quotedWord(a.text)} is {gap.toFixed(2)} points ahead of {quotedWord(b.text)}. Each point multiplies the chance by about 2.7, so it is e<sup>{gap.toFixed(2)}</sup> = {Math.exp(gap) < 1e5 ? Math.exp(gap).toFixed(Math.exp(gap) < 100 ? 1 : 0) : Math.exp(gap).toExponential(1)} times as likely. The next step does this for all words.</p>
        </Sec>
        <Sec t={tied ? "The same table as at the start" : "A table of its own"}>
          {tied ? (
            <>
              <p>The rows compared here are the rows of the <strong>embedding table</strong>, the one that turned your words into lists at the very start. It is used on the way in and on the way out. This is called <strong>tied embeddings</strong>.</p>
              {weights && <p>A second table of {j.vocab.toLocaleString()} rows with {j.dim.toLocaleString()} numbers each would add {weights.embedding.toLocaleString()} learned numbers. The model has {weights.total.toLocaleString()} now, so sharing keeps it {Math.round((weights.embedding / (weights.total + weights.embedding)) * 100)}% smaller than it would be.</p>}
            </>
          ) : (
            <p>This model has a separate <strong>output table</strong>{weights ? ` with ${weights.output.toLocaleString()} learned numbers` : ""}, next to the embedding table it used at the start. Other models use one table for both, which is called tied embeddings and saves memory.</p>
          )}
          <div className="fi-links"><PartLink to="embedding" onOpen={onOpen}>Embedding</PartLink></div>
        </Sec>
        <Sec t="The exact maths">
          <p><code>score = norm(x) · row{s?.bias != null ? " + bias" : ""}</code>, worked out for all {j.vocab.toLocaleString()} rows. <code>x</code> is the last token’s list after the last layer, and <code>·</code> is the dot product: multiply pair by pair, then add up.</p>
          <p>For {quotedWord(c.text)}, row {c.id.toLocaleString()} of the table, the result is <code>{signed(c.logit, 2)}</code>.</p>
        </Sec>
        <StepTail
          partId="unembedding" onOpen={onOpen} weights={weights} quiz={step.quiz}
          mixup={<p>The model does not look a word up or search a text for it. It scores every single word it knows, each time, even the ones that make no sense here. {quotedWord(j.flow.top[0].text)} just comes out on top.</p>}
          change={<>
            <p>You can ban a word or lift its score. That is done after this step, on the finished scores.</p>
            <div className="fi-links"><PartLink to="probabilities" onOpen={onOpen}>Ban, boost or pick a word</PartLink><ToolLink tab="weights">Tinker: Weights</ToolLink></div>
          </>}
        />
      </div>
    </>
  );
}
