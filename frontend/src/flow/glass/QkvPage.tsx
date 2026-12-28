import React from "react";
import { useLab } from "../../store";
import { stepById } from "../journey/steps";
import { quotedWord, BidiStrip, isBreak } from "./partShared";
import type { WeightsSummary } from "./weights";
import type { InsideData, MatchData } from "../journey/data";
import {
  Asker, AttnBar, EditedNote, Say, Sec, StepTail, ToolLink, Waiting,
  topLook, useAttention, useDetail, type AttnPageProps,
} from "./attnShared";

/** The real table behind one list, as [numbers in, numbers out], or null when this model stores it another way. */
export function tableOf(weights: WeightsSummary | null, layer: number, which: "q" | "k" | "v" | "o") {
  const t = weights?.tensors.find((x) =>
    new RegExp(`(?:^|\\D)${layer}\\D.*\\b${which}_proj\\.weight$`).test(x.name) && x.shape.length === 2 && /attn|attention/.test(x.name));
  return t ? { from: t.shape[1], to: t.shape[0], count: t.numel } : null;
}

const LISTS = [
  { id: "q", name: "Query", what: "the question", color: "var(--fi-ink)" },
  { id: "k", name: "Key", what: "the label", color: "var(--fi-blue)" },
  { id: "v", name: "Value", what: "the offer", color: "var(--fi-spark)" },
] as const;

/** The three learned tables, drawn to scale: width is what comes out. */
function Tables({ weights, layer }: { weights: WeightsSummary | null; layer: number }) {
  const rows = LISTS.map((l) => ({ ...l, t: tableOf(weights, layer, l.id) }));
  if (!weights) return <p>Loading the tables…</p>;
  if (rows.some((r) => !r.t)) return <p>This model keeps these tables in one combined block, so they are not drawn separately here.</p>;
  const widest = Math.max(...rows.map((r) => r.t!.to));
  return (
    <div className="fa-tables" role="list" aria-label="The three learned tables of this layer">
      {rows.map((r) => (
        <div key={r.id} role="listitem">
          <b>{r.name} table W<sub>{r.id}</sub></b>
          <span className="fa-table" style={{ width: `${(r.t!.to / widest) * 100}%`, ["--c" as string]: r.color }} />
          <small className="num">{r.t!.from.toLocaleString()} in × {r.t!.to.toLocaleString()} out</small>
          <small className="num">{r.t!.count.toLocaleString()} learned numbers</small>
        </div>
      ))}
    </div>
  );
}

/** Which query heads read the same keys and values. */
export function SharedKeys({ d }: { d: InsideData }) {
  const { heads, kv_heads: kv, head_dim: dh } = d.dims;
  const { j } = useAttention();
  if (kv === heads) {
    return <p>This model does not share: each of its {heads} heads has its own keys and values.</p>;
  }
  const mine = d.heads.find((h) => h.head === d.head)?.kv_head;
  return (
    <>
      <div className="fa-groups" role="list" aria-label="Heads grouped by the keys and values they share">
        {Array.from({ length: kv }, (_, g) => {
          const hs = d.heads.filter((h) => h.kv_head === g);
          return (
            <div key={g} role="listitem" className={g === mine ? "on" : ""}>
              <span className="fa-chips">
                {hs.map((h) => (
                  <button key={h.head} type="button" disabled={j.locked} aria-pressed={h.head === d.head} aria-label={`Head ${h.head}`} onClick={() => j.setHead(h.head)}>{h.head}</button>
                ))}
              </span>
              <i aria-hidden="true" />
              <small>one set of keys and values</small>
            </div>
          );
        })}
      </div>
      <p>
        The numbers are heads. Each head asks its own question, but {kv === 1 ? "all of them" : `every ${heads / kv}`} share one set of
        labels and offers. This is <strong>grouped-query attention</strong>. The model must remember keys and values for every
        token it has read, and sharing cuts that from {(2 * heads * dh).toLocaleString()} to {(2 * kv * dh).toLocaleString()} numbers
        per token in each layer.
      </p>
    </>
  );
}

export function QkvPage({ onOpen, weights }: AttnPageProps) {
  const { j, d, layerNum } = useAttention();
  const arch = useLab((s) => s.info?.arch) as Record<string, any> | undefined;
  const step = stepById.qkv;
  const best = d ? topLook(d.query.keys) : undefined;
  const { data: m } = useDetail<MatchData>("/flow/match", { slot: d?.slot ?? 0, head: d?.head ?? 0, i: best?.i ?? 0 }, Boolean(d && best));
  const { data: own } = useDetail<MatchData>("/flow/match", { slot: d?.slot ?? 0, head: d?.head ?? 0, i: d?.pos ?? 0 }, Boolean(d));
  const bias = arch?.projection_biases?.q_proj;
  const itself = best && d && best.i === d.pos;

  return (
    <>
      <div className="fi-picture">
        <AttnBar />
        {d && <EditedNote d={d} />}
        {d && best ? (
          <>
            <div className="fa-qkv">
              <div className="fa-side">
                <span className="fa-who">{quotedWord(j.last.text)} <small>{isBreak(j.last.text) && "(a line break) "}asks</small></span>
                <div className="fa-list">
                  <span><b>Query</b> What am I looking for?</span>
                  <BidiStrip values={d.query.q} label={`Query of the last token: ${d.dims.head_dim} numbers`} />
                </div>
              </div>
              <div className="fa-fits" aria-hidden="true"><i /><span>fits best</span><i /></div>
              <div className="fa-side">
                <span className="fa-who">{quotedWord(best.text)} <small>{itself ? "answers itself" : "answers"}</small></span>
                <div className="fa-list">
                  <span><b className="k">Key</b> This is what I am.</span>
                  <BidiStrip values={d.query.best_key} color="var(--fi-blue)" label={`Key of ${quotedWord(best.text)}`} />
                </div>
                <div className="fa-list">
                  <span><b className="v">Value</b> This is what you get.</span>
                  <BidiStrip values={d.query.best_value} color="var(--fi-spark)" label={`Value of ${quotedWord(best.text)}`} />
                </div>
              </div>
            </div>
            <Say>
              Asking is <Asker j={j} />. Each strip is a list of {d.dims.head_dim} numbers, one bar per number.
            </Say>
          </>
        ) : <Waiting what="the three lists" />}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>{step.plain as React.ReactNode}</p>
        </Sec>
        {d && best && (
          <Sec t="In your text">
            <p>{step.now?.(j)}</p>
            <p>Every token makes all three lists. Here they are for the token that asks and for the one it matches best, in head {d.head}:</p>
            <div className="fa-both">
              {[{ who: j.last.text, m: own }, { who: best.text, m }].slice(0, itself ? 1 : 2).map(({ who, m: x }, n) => (
                <div key={n}>
                  <b>{quotedWord(who)}</b>
                  {LISTS.map((l) => (
                    <div key={l.id} className="fa-list">
                      <span>{l.name}, {l.what}</span>
                      <BidiStrip values={(l.id === "q" ? x?.own_query : l.id === "k" ? x?.key : x?.value) ?? []} color={l.color} label={`${l.name} of ${quotedWord(who)}`} />
                    </div>
                  ))}
                </div>
              ))}
            </div>
          </Sec>
        )}
        <Sec t="The exact maths">
          <p>
            Each list is the token’s levelled column <code>x</code> ({j.dim.toLocaleString()} numbers) multiplied by a learned table:{" "}
            <code>q = x · W<sub>q</sub></code>, <code>k = x · W<sub>k</sub></code>, <code>v = x · W<sub>v</sub></code>
            {bias ? ", plus a small learned list called a bias" : ""}. The tables of layer {layerNum}, drawn to scale:
          </p>
          <Tables weights={weights} layer={layerNum} />
          {d && <p>The result is cut into heads: {d.dims.heads} queries of {d.dims.head_dim} numbers, and {d.dims.kv_heads} keys and values of {d.dims.head_dim}.</p>}
        </Sec>
        {d && <Sec t={d.dims.kv_heads < d.dims.heads ? "Shared keys and values" : "Does this model share keys and values?"}><SharedKeys d={d} /></Sec>}
        <StepTail
          partId="qkv" onOpen={onOpen} weights={weights} quiz={step.quiz}
          mixup={<p>The key is not copied. Query and key only decide <strong>how much</strong> is taken; what is taken is the value.</p>}
          change={<><p>These tables are learned numbers. Edit one and watch the scores move.</p><div className="fi-links"><WeightsLink /></div></>}
        />
      </div>
    </>
  );
}

function WeightsLink() {
  const setTab = useLab((s) => s.setTab);
  return <><button type="button" className="fi-pill-link tool" onClick={() => setTab("weights")}>Tinker: Weights ›</button><ToolLink tab="attention">Explore: Attention</ToolLink></>;
}
