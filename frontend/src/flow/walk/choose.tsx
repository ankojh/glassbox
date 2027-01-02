import { useEffect, useMemo, useRef, useState } from "react";
import { Info } from "../../components/Info";
import { decode } from "../../api";
import { useLab } from "../../store";
import { useDetail } from "../glass/attnShared";
import { formatChance, percent } from "../glass/moments";
import {
  afterSettings,
  candidateOf,
  endState,
  lineOf,
  OWN_CHANCES,
  PLAY_LIMIT,
  size,
  stagesOn,
  stopOdds,
  stopTokens,
  talkOf,
  whereChance,
  zoomOn,
  type Candidate,
} from "../glass/out";
import { ChanceLine, DrawButtons, nameOf, spoken, WriteButtons } from "../glass/outShared";
import { namedWord, quotedWord } from "../glass/partShared";
import { many } from "../glass/wayShared";
import type { OutData } from "../journey/data";
import { cacheWarning } from "../journey/steps";
import { chance, computeSamplerPreview, pickSlices } from "../samplerPreview";
import type { Views, Walk } from "./data";
import { BidiStrip, Slider, Waiting } from "./kit";
import { World } from "./world/World";
import { buildWorldData, createWorldCache } from "./world/worldData";
import { Extra, Key as Legend, Line } from "./StepFrame";
import { chaptersOf, walkHash, type StepId } from "./plan";
import "./choose.css";
import {
  AppendBoundary3D,
  CacheSlice3D,
  classifyCacheSlot,
  decodeCacheNorms,
  findMissingTokens,
  kvSetInfos,
  layerSlotInfos,
  resolveActiveKvSet,
  StopPath3D,
  type CacheMetric,
  type CacheResponse,
  type SlotStatus,
  type StopReason,
} from "./cache3d";
import { CompareScore3D, DrawInterval3D, SamplingStages3D, ScoreVsChance3D } from "./choose3d";
import { NotesPicture } from "./numbers3d";

type Props = { W: Walk };

const num = (x: number, digits = 4) => {
  const s = Number(x.toPrecision(digits));
  return (Object.is(s, -0) ? "0" : String(s)).replace(/^-/, "−");
};
const scoreFmt = (x: number) => (Object.is(Number(x.toFixed(3)), -0) ? "0" : String(Number(x.toFixed(3)))).replace(/^-/, "−");
const odds = (p: number) => (p > 0 && p < 0.00001 ? "<0.001%" : p < 1 && p > 0.99949 ? ">99.9%" : chance(p));
const topRow = (W: Walk) => W.j.flow.top[0] ?? null;
const ready = (W: Walk) => (W.j.preview.approximate ? null : W.j.preview.chosen);
const fullLimitOf = (W: Walk): number | null => {
  if (W.j.full !== null) return W.j.full;
  return W.contextLimit != null && W.contextLimit > 0 && W.T >= W.contextLimit ? W.contextLimit : null;
};
const done = (W: Walk) => endState(W.j) === "closed" || fullLimitOf(W) !== null;
const pickLabel = (W: Walk) =>
  W.answer?.ends ? "the end marker" : ready(W) ? namedWord(ready(W)!.text) : "the next token";
const tail = (text: string, n: number) => (Array.from(text).length > n ? "…" + Array.from(text).slice(-n).join("") : text);

const displayPct = (p: number, small = false) => formatChance(p, small ? 1 : 0);

/** Read a decoded score payload into the three aligned vectors, safely. */
function readScoreVectors(s: OutData["score"]) {
  const list = decode(s.list)?.data;
  const row = decode(s.row)?.data;
  const products = decode(s.products)?.data;
  if (!list || !row || !products) return null;
  return { list: Array.from(list), row: Array.from(row), products: Array.from(products) };
}

/** Pick the three products with the largest magnitude. */
function topPairs(s: OutData["score"]) {
  const v = readScoreVectors(s);
  if (!v) return [];
  return v.products
    .map((product, i) => ({ i, x: v.list[i], y: v.row[i], product }))
    .sort((a, b) => Math.abs(b.product) - Math.abs(a.product))
    .slice(0, 3);
}

/** Candidate list for Compare: top 5 plus the followed word if it sits further down. */
function compareRows(W: Walk): Candidate[] {
  const rows: Candidate[] = W.j.flow.top.slice(0, 5).map((t, i) => ({ ...t, rank: i + 1 }));
  if (W.j.word !== null && !rows.some((r) => r.id === W.j.word)) {
    const extra = candidateOf(W.j.flow, W.j.word);
    if (extra) rows.push(extra);
    else if (W.out?.score.id === W.j.word) {
      const s = W.out.score;
      rows.push({ id: s.id, text: s.text, p: s.p, logit: s.logit, rank: s.rank });
    }
  }
  return rows;
}

/** Shared hook for loading the followed candidate's unembedding row (cached by useDetail). */
function useCandidateScore(W: Walk) {
  const rows = compareRows(W);
  const word = rows.find((r) => r.id === W.j.word) ?? rows[0] ?? null;
  const own = Boolean(word && W.out?.score.id === word.id);
  const { data, error } = useDetail<OutData>(
    "/flow/out",
    word ? { id: word.id } : {},
    !W.j.locked && Boolean(W.out) && Boolean(word) && !own,
  );
  const score = own ? W.out?.score ?? null : word && data?.score.id === word.id ? data.score : null;
  return { rows, word, score, error };
}

/* ------------------------------------------------------------------ one-list */

function LastList({ W }: Props) {
  const { before, after } = W.j.flow.final;
  const cols = W.out?.columns.values;
  const count = cols?.length;
  const lastCol = count ? cols[count - 1] : null;
  const norm = W.out?.norm;
  return (
    <div className="wc-notes">
      {W.out?.fresh && !W.j.flow.fresh && (
        <p className="w-note wc-notice" role="status">
          The last step was missing, so these numbers come from a fresh run.
        </p>
      )}
      {lastCol ? (
        <div className="wc-last-strip">
          <div className="wc-label w-note">
            <span>Final list for <b>{W.last}</b></span>
            <span>{W.dim.toLocaleString()} numbers{count && count < W.T ? ` · last of ${many(W.T, "token")}` : ""}</span>
          </div>
          <BidiStrip
            label={`Final list of ${W.dim.toLocaleString()} numbers for ${W.me}`}
            values={lastCol}
            color="var(--fi-blue)"
          />
        </div>
      ) : (
        !W.error && <Waiting forWhat="the final notes" />
      )}
      <div className="wc-pair">
        <div>
          <small>List size of {W.last}</small>
          {num(before)}
        </div>
        <span aria-hidden="true">→</span>
        <div>
          <small>{norm?.enabled === false ? "Levelling off" : "After levelling"}</small>
          {num(after)}
        </div>
      </div>
      <Line>
        Only <b>{W.last}</b>’s finished list of {W.dim.toLocaleString()} numbers goes on{norm?.enabled === false ? " unchanged." : ", levelled one last time."}
      </Line>
      <p className="w-note">
        Each bar is a few of its {W.dim.toLocaleString()} numbers, averaged. Up is above zero, down is below.
      </p>
      {W.out && (
        <Extra title="See it in 3D">
          <NotesPicture W={W} end />
        </Extra>
      )}
    </div>
  );
}

function normSum(W: Walk) {
  const n = W.out?.norm;
  if (!n) return <p>List size = √(sum of all {W.dim.toLocaleString()} squares).</p>;
  const center = n.kind === "layernorm", eps = n.eps ?? 0;
  const spread = center ? n.var ?? 0 : n.rms ** 2;
  const divisor = Math.sqrt(spread + eps);
  return (
    <>
      <p>
        List size = √(sum of all {W.dim.toLocaleString()} squares). For {W.me}, it goes from {num(n.before, 6)} to{" "}
        {num(n.after, 6)}.
      </p>
      {n.enabled ? (
        <>
          <p>
            {center
              ? "LayerNorm subtracts the average first, then divides by the spread."
              : "RMSNorm divides by the root of the average square."}{" "}
            Adding {eps} under the root keeps the divisor above zero.
          </p>
          <p>
            Divisor ≈ √({center ? num(n.var ?? 0) : `${num(n.rms)}²`} + {eps}) ≈ {num(divisor)}, bringing the list size close to √{W.dim.toLocaleString()} ≈ {num(Math.sqrt(W.dim))}.{(n.sample_gain || n.sample_bias) ? ` The learned settings then adjust it to ${num(n.after)}.` : ""}
          </p>
          {n.sample_before.length > 0 && n.sample_after.length > 0 && (
            <p>
              First number
              {n.sample_gain && ", with its learned gain"}
              {n.sample_bias && " and bias"}: ({num(n.sample_before[0])}
              {center && n.mean !== undefined && <> − ({num(n.mean)})</>}) ÷ {num(divisor)}
              {n.sample_gain && <> × {num(n.sample_gain[0])}</>}
              {n.sample_bias && <> + ({num(n.sample_bias[0])})</>} ≈ <b>{num(n.sample_after[0])}</b>.
            </p>
          )}
        </>
      ) : (
        <p>The final norm is switched off here. Every number passes through unchanged.</p>
      )}
    </>
  );
}

/* ------------------------------------------------------------------ compare */

function Compare({ W }: Props) {
  const { j } = W;
  const { rows, word, score: s, error } = useCandidateScore(W);
  if (!word) return <p className="w-note">No candidate scores are available for this run.</p>;
  const vectors = s ? readScoreVectors(s) : null;
  const pairs = s ? topPairs(s) : [];
  const leader = rows[0]?.logit ?? 0;
  const maxGap = Math.max(...rows.map((r) => Math.abs(leader - r.logit)), 0.1);
  const top = topRow(W);
  const runner = rows.find((r) => top && r.id !== top.id) ?? null;
  const gapToRunner = top && runner ? top.logit - runner.logit : null;
  const timesLess = gapToRunner !== null && gapToRunner > 0 ? Math.exp(gapToRunner) : null;
  return (
    <div className="wc-compare">
      <div className="wc-ranks" role="group" aria-label="Highest-scoring next tokens">
        <div className="wc-label w-note">
          <span>Choose a token</span>
          <span>Gap to leader</span>
        </div>
        {rows.map((r) => {
          const gap = leader - r.logit;
          const barW = Math.max(0, Math.min(100, (Math.abs(gap) / maxGap) * 100));
          return (
            <button
              className={word.id === r.id ? "w-row selected" : "w-row"}
              key={r.id}
              disabled={j.locked}
              aria-pressed={word.id === r.id}
              onClick={() => j.setWord(r.id)}
            >
              <b>{nameOf(r.text)}</b>
              <span className="w-meter">
                <span>
                  <i style={{ width: (gap === 0 ? 100 : Math.max(2, 100 - barW)) + "%" }} />
                </span>
                <b>{gap === 0 ? "leader" : `−${gap.toFixed(1)}`}</b>
              </span>
            </button>
          );
        })}
      </div>
      <Line>
        Each token gets a raw score (<b><Info term="logits">logit</Info></b>) by multiplying pairs and adding.{" "}
        {top ? (
          <>
            <b>{spoken(top.text)}</b> leads.
            {runner && gapToRunner !== null && timesLess !== null && gapToRunner > 0.05 ? (
              <>
                {" "}<b>{spoken(runner.text)}</b> is {gapToRunner.toFixed(1)} {gapToRunner === 1 ? "point" : "points"} behind, so it is about{" "}
                <b>{timesLess < 10 ? timesLess.toFixed(1) : Math.round(timesLess).toLocaleString()} times</b> less likely.
              </>
            ) : (
              <> Its score is <b>{top.logit.toFixed(1)}</b>.</>
            )}
          </>
        ) : "Pick a token to inspect its match."}
      </Line>
      <Extra title="Inspect the pair-by-pair match">
        {s && vectors ? (
          <div className="wc-dot-echo" aria-live="polite">
            <div className="wc-status-row">
              <span className="wc-pill on">Candidate: {nameOf(word.text)} (#{word.id.toLocaleString()})</span>
              <span className="wc-pill">Score (logit): {scoreFmt(s.logit)}</span>
              {!s.matches && <span className="wc-pill warn">Mismatch with sum</span>}
            </div>
            <p className="w-note">
              Same move as query × key in attention: line up {W.dim.toLocaleString()} numbers from {W.me}’s final column and the dictionary row, multiply in pairs, and add. Raw scores are not probabilities yet.
            </p>
            {pairs.length > 0 && (
              <div className="wc-math">
                <table>
                  <thead>
                    <tr>
                      <th>Place</th>
                      {pairs.map(({ i }) => <th key={i}>#{i + 1}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <th>Notes</th>
                      {pairs.map(({ x, i }) => <td key={i}>{num(x, 3)}</td>)}
                    </tr>
                    <tr>
                      <th>× Row</th>
                      {pairs.map(({ y, i }) => <td key={i}>{num(y, 3)}</td>)}
                    </tr>
                    <tr>
                      <th>{s.scale !== 1 ? "Scaled" : "Product"}</th>
                      {pairs.map(({ product, i }) => <td key={i}>{num(product, 3)}</td>)}
                    </tr>
                  </tbody>
                </table>
                {s.matches ? (
                  <p className="wc-sum-line">
                    All {W.dim.toLocaleString()} products{s.bias !== null && " plus bias"} ≈{" "}
                    <b className="wc-warm">{scoreFmt(s.logit)}</b>
                  </p>
                ) : (
                  <p className="wc-warn" role="alert">
                    An edit changed the score after this sum: products{s.bias !== null && " plus bias"} add up to{" "}
                    <b>{scoreFmt(s.sum)}</b>, while the live score is <b>{scoreFmt(s.logit)}</b>.
                  </p>
                )}
              </div>
            )}
          </div>
        ) : error ? (
          <p role="alert" className="w-note">Couldn’t load that row. Choose another token.</p>
        ) : (
          <div className="wc-dot-wait">
            <Waiting forWhat={`the row for ${quotedWord(word.text)}`} />
          </div>
        )}
      </Extra>
      <Extra title="See it in 3D">
        {s && vectors ? (
          <CompareScore3D
            wordText={word.text}
            wordId={word.id}
            dim={W.dim}
            scale={s.scale}
            bias={s.bias}
            sum={s.sum}
            logit={s.logit}
            matches={s.matches}
            vectors={vectors}
          />
        ) : error ? (
          <p role="alert" className="w-note">Couldn’t load that row. Choose another token.</p>
        ) : (
          <Waiting forWhat={`the row for ${quotedWord(word.text)}`} />
        )}
      </Extra>
    </div>
  );
}

function CompareSum({ W }: Props) {
  const { score: s } = useCandidateScore(W);
  if (!s) return <p>Multiply each pair of numbers and add all {W.dim.toLocaleString()} products.</p>;
  const parts = topPairs(s);
  const rest = s.sum - (s.bias ?? 0) - parts.reduce((a, b) => a + b.product, 0);
  return (
    <>
      <p>
        For {quotedWord(s.text)} (dictionary row {s.id.toLocaleString()}), each product = note × row number
        {s.scale !== 1 && <> × scale ({num(s.scale)})</>}. Here are the largest by size.
      </p>
      {parts.map(({ i, x, y, product }) => (
        <p key={i}>
          #{i + 1}　{num(x)} × ({num(y)})
          {s.scale !== 1 && <> × {num(s.scale)}</>} ≈ <b>{num(product)}</b>
        </p>
      ))}
      <p>
        The other {(W.dim - parts.length).toLocaleString()} products add up to {num(rest, 6)}
        {s.bias !== null && <>, plus a bias of {num(s.bias)}</>}. Together that makes <b>{num(s.sum, 6)}</b>.
        {!s.matches && <> An edit changed the final score to {num(s.logit, 6)}.</>}
      </p>
      {W.out && (
        <p>
          {W.out.tied
            ? "This model uses the same table as the embedding at the start (tied embeddings)."
            : "This model keeps a separate output table for scoring."}
        </p>
      )}
    </>
  );
}

/* ------------------------------------------------------------------ chances */

function Chances({ W, temperature }: Props & { temperature?: number }) {
  const { flow } = W.j;
  const trial = temperature !== undefined;
  const rows = useMemo(() => {
    if (!trial || temperature === 1) return flow.top;
    return computeSamplerPreview(flow, { ...OWN_CHANCES, temperature }, [], undefined, W.vocab).rows;
  }, [flow, temperature, trial, W.vocab]);
  const first = rows[0];
  if (!first) return <p className="w-note">This run did not send enough scores to try that temperature.</p>;
  const shown = rows.slice(0, trial ? 5 : 4);
  const shownSum = shown.reduce((sum, r) => sum + r.p, 0);
  const rest = Math.max(0, 1 - shownSum);
  const others = Math.max(0, W.vocab - shown.length);
  const top = topRow(W);
  const small = Boolean(top && top.p < 0.1);
  return (
    <div className="wc-chances">
      {!trial && top && (
        <div className="wc-pair wc-payoff">
          <div>
            <small>Score (logit) · {quotedWord(top.text)}</small>
            {scoreFmt(top.logit)}
          </div>
          <span aria-hidden="true">→</span>
          <div>
            <small>Model’s chance</small>
            <em className="wc-warm">{displayPct(top.p, small)}</em>
          </div>
        </div>
      )}
      {!trial ? (
        <>
          <div className="wc-odds">
            <div className="w-note">
              <span>Token</span>
              <span>Chance</span>
            </div>
            {shown.map((r, i) => (
              <div key={r.id} className={i === 0 ? "wc-lead-row" : ""}>
                <b>{nameOf(r.text)}</b>
                <span className="w-meter">
                  <span><i style={{ width: r.p * 100 + "%" }} /></span>
                  <b>{displayPct(r.p, small)}</b>
                </span>
              </div>
            ))}
            {others > 0 && (
              <div className="w-other">
                <span>Other {others.toLocaleString()}</span>
                <span className="w-meter">
                  <span><i style={{ width: rest * 100 + "%" }} /></span>
                  <b>{displayPct(rest, small)}</b>
                </span>
              </div>
            )}
          </div>
          <div className="wc-total-bar" aria-label="True probability total">
            <span>Top {shown.length}: <b>{displayPct(shownSum, small)}</b></span>
            {others > 0 && <span>Other {others.toLocaleString()}: <b>{displayPct(rest, small)}</b></span>}
            <span>Together: <b>100%</b></span>
          </div>
          <Line>
            <b><Info term="softmax">Softmax</Info></b> turns scores into chances that add up to 100%.{top && <> <b>{spoken(top.text)}</b> gets <b>{displayPct(top.p, small)}</b>.</>}
          </Line>
          <Extra title="See it in 3D">
            <ScoreVsChance3D W={W} />
          </Extra>
        </>
      ) : (
        <div className="wc-odds">
          <div className="w-note">
            <span>Token</span>
            <span>Estimated chance</span>
          </div>
          {shown.map((r, i) => (
            <div key={r.id} className={i === 0 ? "wc-lead-row" : ""}>
              <b>{nameOf(r.text)}</b>
              <span className="w-meter">
                <span><i style={{ width: r.p * 100 + "%" }} /></span>
                <b>{displayPct(r.p, small)}</b>
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function chanceSum(W: Walk) {
  const a = topRow(W), b = W.j.flow.top[1];
  if (!a || a.p <= 0) return <p>Each chance = e<sup>score − highest score</sup> ÷ total of all those weights.</p>;
  const total = 1 / a.p;
  const gap = b ? a.logit - b.logit : null;
  return (
    <>
      <p>
        Subtract the highest score from every score, then raise <i>e</i> (about 2.718) to that power. Every weight is
        positive, and subtracting the same number keeps the ratios unchanged.
      </p>
      <p>
        {quotedWord(a.text)} gets <i>e</i>
        <sup>0</sup> = 1.
        {b && (
          <>
            {" "}
            For {quotedWord(b.text)}, <i>e</i>
            <sup>
              {num(b.logit, 6)} − ({num(a.logit, 6)})
            </sup>{" "}
            ≈ {num(Math.exp(b.logit - a.logit), 6)}.
          </>
        )}
      </p>
      <p>
        Across all {W.vocab.toLocaleString()} tokens, the weights add up to about {num(total, 7)}. So{" "}
        {quotedWord(a.text)} gets 1 ÷ {num(total, 7)} ≈ <b>{num(a.p * 100, 6)}%</b>.
      </p>
      {b && gap !== null && b.p > 0 && (
        <p>
          That {num(gap, 4)}-point lead makes {quotedWord(a.text)} about {num(a.p / b.p, 3)} times as likely as{" "}
          {quotedWord(b.text)}.
        </p>
      )}
    </>
  );
}

/* ------------------------------------------------------------------ settings */

function stages(W: Walk) {
  const { preview, cfg } = W.j;
  const names: Record<string, string> = {
    raw: "Model",
    temperature: `Temp. ${cfg.temperature}`,
    top_k: `Top-k ${cfg.top_k}`,
    top_p: `Top-p ${chance(cfg.top_p)}`,
    min_p: `Min-p ${chance(cfg.min_p)}`,
  };
  return stagesOn(preview, cfg).map((s) => ({ ...s, label: names[s.stage] ?? s.stage.replaceAll("_", " ") }));
}

/** The common settings in a few words, for a reader who has not met them. */
function meaningOf(stage: string, cfg: Walk["j"]["cfg"]): string | null {
  switch (stage) {
    case "temperature": return cfg.temperature < 1 ? "A temperature below 1 favours the leader." : cfg.temperature > 1 ? "A temperature above 1 gives the others more chance." : null;
    case "top_k": return `Top-k keeps only the ${cfg.top_k} likeliest.`;
    case "top_p": return `Top-p keeps the likeliest until they reach ${chance(cfg.top_p)} together.`;
    default: return null;
  }
}

function Settings({ W }: Props) {
  const [temperature, setTemperature] = useState(1);
  const { j, acts } = W, { preview } = j;
  const top = topRow(W);
  const stageList = stages(W);
  const active = stageList.slice(1);
  const hasUncertain = stageList.some((s) => s.uncertain);
  const meanings = preview.approximate || preview.greedy ? [] : active.flatMap((s) => meaningOf(s.stage, W.j.cfg) ?? []);
  const before = useMemo(() => lineOf(j.flow), [j.flow]);
  const after = useMemo(() => lineOf({ top: preview.rows }), [preview.rows]);
  return (
    <div className="wc-settings-wrap">
      <div className="wc-before-after">
        <div className="wc-ba-row">
          <div className="wc-label w-note">
            <span>Before your settings</span>
            <span>{top ? `${quotedWord(top.text)} ${percent(top.p)}` : "Model’s own chances"}</span>
          </div>
          <ChanceLine
            tall
            slices={before}
            hot={top?.id}
            label={`Before your settings: ${before.slice(0, 4).map((r) => `${nameOf(r.text)} ${percent(r.p)}`).join(", ")}`}
          />
        </div>
        <div className="wc-ba-row">
          <div className="wc-label w-note">
            <span>{preview.approximate ? "After your settings (estimate)" : "After your settings"}</span>
            <span>
              {preview.greedy
                ? "Highest score wins"
                : preview.rows[0]
                  ? `${many(preview.alive, "token")} left · ${quotedWord(preview.rows[0].text)} ${percent(preview.rows[0].p)}`
                  : `${many(preview.alive, "token")} left`}
            </span>
          </div>
          <ChanceLine
            tall
            slices={after}
            hot={preview.rows[0]?.id}
            label={`After your settings: ${after.slice(0, 4).map((r) => `${nameOf(r.text)} ${percent(r.p)}`).join(", ")}`}
          />
        </div>
      </div>
      <Line>
        {preview.approximate
          ? "Estimating your saved settings before the server confirms them."
          : preview.greedy
            ? <>Greedy mode is on, so <b>{top ? quotedWord(top.text) : "the favourite"}</b> always wins without a random draw.</>
            : active.length
              ? <>Your settings ({active.map((s) => s.label).join(" · ")}) leave <b>{many(preview.alive, "token")}</b> in play.</>
              : <>Your settings keep the model’s own chances across <b>{many(preview.alive, "token")}</b>.</>}
      </Line>
      {meanings.length > 0 && <p className="w-note">{meanings.join(" ")}</p>}
      <Legend items={[
        { color: "var(--fi-spark)", label: "Leading token" },
        { color: "light-dark(#b9c3d6, #55617a)", label: "Other tokens" },
      ]} />
      <div className="w-lead-tools">
        <DrawButtons j={j} acts={acts} />
        <button className="w-quiet" onClick={() => W.openPart("sampling")}>Change settings ›</button>
      </div>
      <Extra title="See each setting stage by stage">
        <div className="wc-status-row" aria-label="Preview status">
          <span className={preview.usingServer ? "wc-pill on" : "wc-pill warn"}>
            {preview.usingServer ? "Server snapshot" : "Approximate preview"}
          </span>
          {preview.greedy && <span className="wc-pill on">Greedy · no random draw</span>}
          {!preview.greedy && preview.alive === 1 && !preview.approximate && (
            <span className="wc-pill on">Only 1 survivor left</span>
          )}
          {hasUncertain && <span className="wc-pill warn">Uncertain · tail bins missing</span>}
        </div>
        {preview.serverWarning && (
          <p className="wc-warn" role="status">{preview.serverWarning}</p>
        )}
        <ol className="wc-stage-list">
          {stageList.map((s) => (
            <li key={s.stage}>
              <b>{s.label}</b> · {many(s.alive, "token")}
              {s.top[0] && <> · led by {quotedWord(s.top[0].text)} at {percent(s.top[0].p)}</>}
              {s.uncertain && " (estimate)"}
            </li>
          ))}
        </ol>
      </Extra>
      <Extra title="Try a temperature">
        <div className="wc-trial">
          <div className="wc-label">
            <b>Try a temperature</b>
            <span className="wc-pill">Separate preview</span>
          </div>
          <Slider
            label="Preview temperature"
            min={0.1}
            max={2}
            step={0.1}
            value={temperature}
            format={(n) => n.toFixed(1)}
            onChange={setTemperature}
          />
          <p className="w-note">Preview only · 1 keeps the model’s own chances. Nothing in your saved settings or run changes.</p>
          <Chances W={W} temperature={temperature} />
        </div>
      </Extra>
      <Extra title="See it in 3D">
        <SamplingStages3D W={W} stageList={stageList} />
      </Extra>
    </div>
  );
}

function settingsSum(W: Walk) {
  const { preview, cfg } = W.j;
  if (preview.approximate) return <Waiting forWhat="your saved settings" />;
  const steps = stages(W), top = topRow(W);
  return (
    <>
      <p>
        Temperature divides every score before softmax. Top-k keeps the highest scores. Top-p keeps the leading tokens
        until their chances add up to its cutoff. Min-p drops tokens far behind the leader.
      </p>
      {steps.map((s) => (
        <p key={s.stage}>
          <b>{s.label}</b> · {many(s.alive, "token")}
          {s.top[0] && <>, led by {quotedWord(s.top[0].text)} at {chance(s.top[0].p)}</>}.
          {s.stage === "temperature" && steps[1] === s && top && cfg.temperature > 0 && (
            <>
              {" "}
              The highest score becomes {num(top.logit, 6)} ÷ {cfg.temperature} ≈ {num(top.logit / cfg.temperature, 6)}.
            </>
          )}
        </p>
      ))}
      {preview.greedy && <p>Greedy mode skips the random draw and always picks the highest score.</p>}
    </>
  );
}

/* ------------------------------------------------------------------ draw */

function Draw({ W }: Props) {
  const { j, acts } = W, p = j.preview, chosen = ready(W);
  const before = useMemo(() => lineOf(j.flow), [j.flow]);
  if (!chosen) {
    return (
      <div className="wc-draw">
        <div className="wc-draw-head" aria-live="polite">
          <p className="w-note">
            {p.approximate ? "Pending preview" : p.greedy ? "Greedy choice pending" : "Draw missing"}
          </p>
          <p className="wc-warn" role="status">
            {p.approximate
              ? p.serverWarning ?? "Waiting for the server to confirm the draw. This preview is approximate and not final."
              : p.greedy
                ? "Greedy mode is selected, waiting for the candidate list."
                : "No draw is recorded for this step yet."}
          </p>
        </div>
        <DrawButtons j={j} acts={acts} again />
      </div>
    );
  }
  const u = p.greedy ? null : p.u;
  const missingU = !p.greedy && p.u === null;
  const slices = p.greedy ? lineOf({ top: p.rows }) : pickSlices(j.flow, p);
  const hit = slices.find((s) => s.chosen);
  const zoom = u === null ? null : zoomOn(hit);
  const one = p.alive === 1 && !p.greedy;
  const cut = one && before.length > 1 && before[0].p < 0.9995;
  const would = u !== null ? before.find((s) => u >= s.start && u <= s.start + s.p) ?? before[before.length - 1] : undefined;
  const top = topRow(W);
  return (
    <div className="wc-draw">
      <div className="wc-draw-head" aria-live="polite">
        <p className="w-note">{done(W) ? "If the text continued" : p.greedy ? "Highest score" : one ? "Only choice left" : "The pick"}</p>
        <strong>{nameOf(chosen.text)}</strong>
        <p>
          {percent(chosen.p)} of the line
          {cut && top && (
            <>
              {" "}
              <span className="w-note">· was {percent(top.p)} before your settings</span>
            </>
          )}
        </p>
      </div>
      <div className="wc-draw-block">
        <ChanceLine
          tall
          slices={slices}
          hot={chosen.id}
          point={u}
          label={`The line of chances. ${p.greedy ? "Taken" : "Picked"}: ${nameOf(chosen.text)}, ${percent(chosen.p)} of the line${u !== null ? `, random point ${num(u)}` : ""}.`}
        />
        <div className="wc-label w-note">
          <span>0</span>
          <b>
            {p.greedy
              ? "No random draw (greedy)"
              : missingU
                ? "Random point missing (pending or unrecorded)"
                : `Random point ${num(u!)}`}
          </b>
          <span>1</span>
        </div>
      </div>
      <Line>
        {p.greedy
          ? <>Greedy mode skips the random draw and takes <b>{nameOf(chosen.text)}</b>.</>
          : one
            ? <>Your settings left only <b>{nameOf(chosen.text)}</b>, so chance has nothing to decide. Try looser settings below to see a real draw.</>
            : <>Every remaining token gets a stretch as wide as its chance. The random point lands on <b>{nameOf(chosen.text)}</b>.</>}
      </Line>
      {one && !p.greedy ? (
        <>
          <TrialDraw W={W} defaultOpen />
          <div className="w-lead-tools">
            <button type="button" className="w-quiet" disabled={acts.busy} onClick={acts.loosen}>
              Loosen the settings (changes your settings)
            </button>
            {acts.restore && (
              <button type="button" className="w-quiet" disabled={acts.busy} onClick={acts.restore}>
                Put my settings back
              </button>
            )}
          </div>
        </>
      ) : (
        <>
          <DrawButtons j={j} acts={acts} again />
          <TrialDraw W={W} defaultOpen={p.greedy} />
        </>
      )}
      <Extra title="Draw details and close-up">
        <div className="wc-status-row wc-center" aria-label="Draw status">
          <span className={p.usingServer ? "wc-pill on" : "wc-pill warn"}>
            {p.usingServer ? "Server snapshot" : "Local estimate"}
          </span>
          {p.greedy && <span className="wc-pill on">Greedy · no random draw</span>}
          {one && <span className="wc-pill on">Only 1 survivor left</span>}
          {missingU && <span className="wc-pill warn">Random point missing</span>}
        </div>
        {cut && u !== null && would && (
          <p className="w-note">
            Without your settings, point <b>{num(u)}</b> would land on{" "}
            {would.id === undefined ? "one of the other tokens not listed by name" : <><b>{quotedWord(would.text)}</b> ({chance(would.p)})</>}.
          </p>
        )}
        {zoom && (
          <>
            <ChanceLine tall slices={slices} hot={chosen.id} from={zoom[0]} to={zoom[1]} point={u} label="Enlarged around the chosen token" />
            <p className="w-note">Close up around the point</p>
          </>
        )}
      </Extra>
      <Extra title="See it in 3D">
        <DrawInterval3D
          preview={p}
          before={before}
          slices={slices}
          u={u}
          cut={cut}
          chosenId={chosen.id}
          chosenText={chosen.text}
          would={would}
        />
      </Extra>
    </div>
  );
}

function DrawSum({ W }: Props) {
  const { preview, flow } = W.j, c = ready(W);
  const seed = useLab((s) => s.state?.sampler?.seed);
  if (!c) return <Waiting forWhat="the choice" />;
  if (preview.greedy) {
    return (
      <p>
        Greedy mode takes the largest remaining chance without drawing. {quotedWord(c.text)} has {chance(c.p)}, so the
        pick is certain.
      </p>
    );
  }
  const s = pickSlices(flow, preview).find((x) => x.chosen);
  return (
    <>
      <p>Lay the remaining chances end to end, largest first. Pick the first token whose running total reaches the random point <i>u</i>.</p>
      {s && preview.u !== null && (
        <p>
          {quotedWord(c.text)} runs from {num(s.start, 10)} to {num(s.start + s.p, 10)}. The random point is{" "}
          {num(preview.u, 10)}.
        </p>
      )}
      <p>
        {seed != null ? <>Seed {String(seed)} makes this random point repeatable. </> : null}
        {whereChance(W.j)}
      </p>
    </>
  );
}

/* ------------------------------------------------------------------ try-out draw */

/** Pure helper: pick one token from the trial preview at point u in [0, 1). Returns "another token" beyond top 200. */
export function drawFromTrial(
  flow: Walk["j"]["flow"],
  temperature: number,
  u: number,
  vocab: number,
): { label: string; p: number; isOther: boolean; rows: { id: number; text: string; p: number }[] } {
  const preview = computeSamplerPreview(flow, { ...OWN_CHANCES, temperature }, [], undefined, vocab);
  const rows = preview.rows;
  let acc = 0;
  for (const r of rows) {
    acc += r.p;
    if (u < acc) {
      return { label: nameOf(r.text), p: r.p, isOther: false, rows };
    }
  }
  return { label: "another token", p: Math.max(0, 1 - acc), isOther: true, rows };
}

function TrialDraw({ W, defaultOpen = false }: { W: Walk; defaultOpen?: boolean }) {
  const [temp, setTemp] = useState(1.0);
  const [lastPick, setLastPick] = useState<{ label: string; u: number } | null>(null);
  const [counts, setCounts] = useState<Record<string, number>>({});
  const preview = useMemo(
    () => computeSamplerPreview(W.j.flow, { ...OWN_CHANCES, temperature: temp }, [], undefined, W.vocab),
    [W.j.flow, temp, W.vocab],
  );
  const drawOnce = () => {
    const u = Math.random();
    const res = drawFromTrial(W.j.flow, temp, u, W.vocab);
    setLastPick({ label: res.label, u });
    setCounts((prev) => ({ ...prev, [res.label]: (prev[res.label] ?? 0) + 1 }));
  };
  const changeTemp = (next: number) => {
    setTemp(next);
    setLastPick(null);
    setCounts({});
  };
  const tally = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const content = (
    <div className="wc-trial">
      <div className="wc-label">
        <b>Try-out draw</b>
      </div>
      <Slider
        label="Try-out temperature (Top-k and Top-p off)"
        min={0.2}
        max={2.0}
        step={0.1}
        value={temp}
        format={(n) => n.toFixed(1)}
        onChange={changeTemp}
      />
      <p className="w-note">
        Does not change your settings or text. Top {Math.min(3, preview.rows.length)}:{" "}
        {preview.rows.slice(0, 3).map((r) => `${nameOf(r.text)} ${percent(r.p)}`).join(", ")}
      </p>
      <div className="w-lead-tools">
        <button type="button" className="w-button" onClick={drawOnce}>
          Draw again
        </button>
        {tally.length > 0 && (
          <button type="button" className="w-quiet" onClick={() => { setCounts({}); setLastPick(null); }}>
            Clear count
          </button>
        )}
      </div>
      {lastPick && (
        <p className="w-note" aria-live="polite">
          Point {num(lastPick.u, 3)} landed on <b>{lastPick.label}</b>.
        </p>
      )}
      {tally.length > 0 && (
        <p className="w-note" aria-live="polite">
          Count: {tally.map(([label, n]) => `${label} ${n}`).join(", ")}
        </p>
      )}
    </div>
  );
  if (defaultOpen) return content;
  return <Extra title="Try a draw with looser settings">{content}</Extra>;
}

/* ------------------------------------------------------------------ append */

function AppendWorld({ W }: Props) {
  const cacheRef = useRef(createWorldCache());
  const data = useMemo(() => buildWorldData(W, cacheRef.current), [W]);
  const prevWritten = useRef(W.j.written);
  const [climbing, setClimbing] = useState(false);
  useEffect(() => {
    if (W.j.written > prevWritten.current) {
      prevWritten.current = W.j.written;
      setClimbing(true);
      const t = window.setTimeout(() => setClimbing(false), 1800);
      return () => window.clearTimeout(t);
    }
    prevWritten.current = W.j.written;
  }, [W.j.written]);
  return <World data={data} pose={11} mode="append" appendClimb={climbing} className="ww-compact" fallback={null} />;
}

function Append({ W }: Props) {
  const { j, acts } = W, c = ready(W);
  const { asked, said } = talkOf(j);
  const fullAt = fullLimitOf(W);
  const closed = endState(j) === "closed";
  const about = endState(j) === "about";
  const full = fullAt !== null;
  return (
    <div className="wc-append">
      <AppendWorld W={W} />
      <div className="wc-append-head">
        <div className="wc-label w-note">
          <span>{asked === null ? "Text so far" : "Reply"}</span>
          <span>{many(W.T, "token")} so far</span>
        </div>
        <p className="wc-text" dir="auto">
          {tail(said, 110)}
          {closed ? (
            <>
              {" "}
              <span className="wc-marker" title={`End marker token ID ${j.last.id}`}>{j.last.text}</span>
            </>
          ) : (
            !done(W) &&
            c && (
              <>
                {/^ \S/.test(c.text) && " "}
                {about ? (
                  <span className="wc-marker pending" title={`Pending end marker token ID ${c.id}`}>
                    {c.text}
                  </span>
                ) : (
                  <strong title="Nothing is added until you press the button">{nameOf(c.text)}</strong>
                )}
              </>
            )
          )}
        </p>
      </div>
      {!done(W) && (
        <div className="wc-loop-pill" aria-hidden="true">
          <span>{many(W.T, "token")}</span>
          <span>→</span>
          <b>+ {c ? (about ? `end marker ${c.text}` : nameOf(c.text)) : "1 token"}</b>
          <span>→</span>
          <span>{many(W.T + 1, "token")}</span>
          <span>↺</span>
        </div>
      )}
      <Line>
        {closed
          ? <>Finished with end marker <code className="wc-marker-inline">{j.last.text}</code> (ID {j.last.id.toLocaleString()}) — kept separate from reply text.</>
          : full
            ? <>All {fullAt!.toLocaleString()} places are full, so nothing more can be added.</>
            : c
              ? <>Add <b>{pickLabel(W)}</b> at position #{(W.T + 1).toLocaleString()} and run again. Nothing is added until you press the button.</>
              : "Waiting for the next token…"}
      </Line>
      {done(W) && !acts.playing ? (
        <a className="wc-restart" href={walkHash("job")}>Try another text ›</a>
      ) : (
        <WriteButtons acts={acts} j={j} />
      )}
      <Extra title="Status and message details">
        {asked !== null && (
          <div>
            <p className="w-note">Your message</p>
            <p className="wc-asked" dir="auto">{tail(asked, 90)}</p>
          </div>
        )}
        <div className="wc-status-row" aria-label="Append status">
          <span className="wc-pill">Committed: <b>{W.T.toLocaleString()}</b></span>
          <span className="wc-pill on">Asking: <b>#{W.T.toLocaleString()}</b></span>
          {j.written > 0 && <span className="wc-pill">Written: <b>{j.written.toLocaleString()}</b></span>}
          {closed ? (
            <span className="wc-pill warn">Closed · end marker</span>
          ) : full ? (
            <span className="wc-pill warn">Context full</span>
          ) : about && c ? (
            <span className="wc-pill warn">Pending end marker</span>
          ) : c ? (
            <span className="wc-pill warn">Pending · #{(W.T + 1).toLocaleString()}</span>
          ) : (
            <span className="wc-pill">Pending: waiting</span>
          )}
        </div>
      </Extra>
      <Extra title="See it in 3D">
        <AppendBoundary3D W={W} pending={c} closed={closed} full={fullAt} />
      </Extra>
    </div>
  );
}

/* ------------------------------------------------------------------ memory */

const STATUS_CLASS: Record<SlotStatus, string> = {
  reusable: "wc-pill on",
  stale: "wc-pill warn",
  edited: "wc-pill warn",
  ghost: "wc-pill ghost",
  disabled: "wc-pill muted",
  hidden: "wc-pill muted",
};

function Memory({ W }: Props) {
  const { data, error } = useDetail<CacheResponse>("/cache", {}, !W.j.locked);
  const theme = useLab((s) => s.theme);
  const isDark = theme === "dark";
  const [metric, setMetric] = useState<CacheMetric>("both");
  const [layerOverride, setLayerOverride] = useState<number | null>(null);
  const [setOverride, setSetOverride] = useState<number | null>(null);
  const [pickedSlot, setPickedSlot] = useState<number | null>(null);
  const [showAllRows, setShowAllRows] = useState(false);

  const decoded = useMemo(() => {
    if (!data) return null;
    const kDec = decode(data.k_norm);
    const vDec = decode(data.v_norm);
    return decodeCacheNorms(kDec, vDec);
  }, [data]);

  const layerInfos = useMemo(
    () => (decoded && data ? layerSlotInfos(decoded.layers, data) : []),
    [decoded, data],
  );
  const kvInfos = useMemo(
    () => (decoded ? kvSetInfos(decoded.kvSets, W) : []),
    [decoded, W.ins, W.j.model.heads, W.j.model.kvHeads],
  );
  const missing = useMemo(
    () => (data ? findMissingTokens(W.j.flow.tokens, data.slots) : []),
    [data, W.j.flow.tokens],
  );

  if (!data) {
    return error || W.j.locked ? (
      <p className="w-note">
        {W.j.locked
          ? "Saved lists aren’t loaded while this run is locked."
          : "Saved lists are unavailable for this run."}
      </p>
    ) : (
      <Waiting forWhat="the saved lists" />
    );
  }

  const { slots, bytes, hits, misses } = data;
  const c = ready(W);
  const pendingPiece = !done(W) && c ? { id: c.id, text: c.text } : null;
  const warning = cacheWarning(W.j);

  if (!decoded || !slots.length) {
    return (
      <div className="wc-memory">
        <div className="wc-empty-cache" role="status">
          <div className="wc-status-row">
            <span className="wc-pill">0 saved slots</span>
            <span className="wc-pill warn">{many(W.T, "token")} missing</span>
            {pendingPiece && <span className="wc-pill">Pending: {nameOf(pendingPiece.text)}</span>}
          </div>
          <p className="w-note">
            No lists are saved yet. All {many(W.T, "token")} are missing from the cache and will be worked out on the next pass.
          </p>
        </div>
        {warning && <p className="wc-warn" role="status">{warning}</p>}
      </div>
    );
  }

  const openedLayerSlot = Math.max(0, Math.min(W.opened.slot, decoded.layers - 1));
  const layerSlot =
    layerOverride !== null && layerOverride >= 0 && layerOverride < decoded.layers
      ? layerOverride
      : openedLayerSlot;
  const activeLayerInfo = layerInfos[layerSlot] ?? {
    slot: layerSlot,
    source: layerSlot,
    occurrence: 0,
    moved: false,
    label: `Layer ${W.layer}`,
    shortLabel: `L${W.layer}`,
  };

  const openedKvSet = resolveActiveKvSet(W, decoded.kvSets);
  const kvSet =
    setOverride !== null && setOverride >= 0 && setOverride < decoded.kvSets
      ? setOverride
      : openedKvSet;
  const activeKvInfo = kvInfos[kvSet] ?? { kvSet, queryHeads: [], source: "none" as const, label: `KV ${kvSet}` };

  const defaultSlot = (() => {
    for (let i = slots.length - 1; i >= 0; i--) {
      if (!slots[i].ghost) return slots[i].slot;
    }
    return slots[slots.length - 1].slot;
  })();
  const selectedSlot =
    pickedSlot !== null && slots.some((s) => s.slot === pickedSlot) ? pickedSlot : defaultSlot;
  const selectedMeta = slots.find((s) => s.slot === selectedSlot) ?? slots[0];
  const selectedCls = classifyCacheSlot(selectedMeta);
  const selK = decoded.kAt(layerSlot, kvSet, selectedMeta.slot);
  const selV = decoded.vAt(layerSlot, kvSet, selectedMeta.slot);

  const counts = slots.reduce(
    (acc, s) => {
      const cls = classifyCacheSlot(s);
      if (cls.reusable) acc.reusable++;
      if (s.ghost) acc.ghost++;
      if (s.stale) acc.stale++;
      if (s.edited) acc.edited++;
      if (s.disabled) acc.disabled++;
      if (s.hidden) acc.hidden++;
      return acc;
    },
    { reusable: 0, ghost: 0, stale: 0, edited: 0, disabled: 0, hidden: 0 },
  );
  const hasAnyFlag = counts.ghost > 0 || counts.stale > 0 || counts.edited > 0 || counts.disabled > 0 || missing.length > 0;

  // Table rows: keep flagged slots + recent tail (or all if toggled).
  const flaggedRows = slots.filter((s) => !classifyCacheSlot(s).reusable || s.hidden);
  const tailRows = slots.slice(-6);
  const seenSlots = new Set<number>();
  const compactRows = [...flaggedRows, ...tailRows].filter((s) => {
    if (seenSlots.has(s.slot)) return false;
    seenSlots.add(s.slot);
    return true;
  }).sort((a, b) => a.slot - b.slot);
  const tableSlots = showAllRows ? slots : compactRows;
  if (!tableSlots.some((s) => s.slot === selectedMeta.slot)) {
    tableSlots.push(selectedMeta);
    tableSlots.sort((a, b) => a.slot - b.slot);
  }
  const missingShown = showAllRows ? missing : missing.slice(-3);

  return (
    <div className="wc-memory">
      <div className="wc-slot-strip" aria-label={`Saved slots: ${counts.reusable} reusable${missing.length ? `, ${missing.length} missing` : ""}`}>
        {slots.slice(-18).map((s) => {
          const cls = classifyCacheSlot(s);
          return <i key={s.slot} className={cls.reusable ? "is-saved" : "is-flag"} title={`Slot ${s.slot}: ${nameOf(s.text)} (${cls.label})`} aria-hidden="true" />;
        })}
        {missing.slice(-4).map((m) => <i key={`m-${m.i}`} className="is-miss" title={`Missing: ${nameOf(m.text)}`} aria-hidden="true" />)}
        {pendingPiece && <i className="is-new" title={`Next: ${nameOf(pendingPiece.text)}`} aria-hidden="true" />}
      </div>
      {!warning && !hasAnyFlag && slots.length === W.T && !done(W) ? (
        <div className="wc-pair">
          <div>
            <small>With no memory</small>
            {many(W.T + 1, "token")}
          </div>
          <span aria-hidden="true">→</span>
          <div>
            <small>To work out now</small>
            <em className="wc-blue">1 token</em>
          </div>
        </div>
      ) : (
        <div className="wc-pair">
          <div>
            <small>Saved reusable</small>
            {many(counts.reusable, "slot")}
          </div>
          <span aria-hidden="true">·</span>
          <div>
            <small>{missing.length > 0 ? "Missing" : "Total saved"}</small>
            <em className={missing.length > 0 ? "wc-warm" : "wc-blue"}>
              {missing.length > 0 ? many(missing.length, "token") : many(slots.length, "slot")}
            </em>
          </div>
        </div>
      )}
      <Line>
        {counts.reusable} saved {counts.reusable === 1 ? "slot stays" : "slots stay"} in the <b><Info term="kv_cache">KV cache</Info></b>
        {warning || hasAnyFlag
          ? " — check the flagged entries below."
          : !done(W)
            ? ", so only the newest token goes through."
            : "."}
      </Line>
      {warning && <p className="wc-warn" role="status">{warning}</p>}
      <Legend items={[
        { color: "var(--fi-blue)", label: "Saved (reusable)" },
        (counts.stale > 0 || counts.edited > 0 || counts.ghost > 0 || counts.disabled > 0) && { color: "var(--fi-spark)", label: "Flagged" },
        missing.length > 0 && { color: "var(--fi-mute)", label: "Missing", shape: "hollow" },
        !!pendingPiece && { color: "var(--fi-spark)", label: "New next token", shape: "hollow" },
      ]} />

      <Extra title="Inspect saved slots and table">
        <div className="wc-status-row" aria-label="Cache summary">
          <span className="wc-pill on">Reusable: <b>{counts.reusable}</b></span>
          {counts.stale > 0 && <span className="wc-pill warn">Stale: <b>{counts.stale}</b></span>}
          {counts.edited > 0 && <span className="wc-pill warn">Edited: <b>{counts.edited}</b></span>}
          {counts.ghost > 0 && <span className="wc-pill ghost">Ghost: <b>{counts.ghost}</b></span>}
          {counts.disabled > 0 && <span className="wc-pill muted">Disabled: <b>{counts.disabled}</b></span>}
          {counts.hidden > 0 && <span className="wc-pill muted">Hidden: <b>{counts.hidden}</b></span>}
          {missing.length > 0 && <span className="wc-pill warn">Missing: <b>{missing.length}</b></span>}
          {bytes !== undefined && <span className="wc-pill">{size(bytes)}</span>}
          {(hits !== undefined || misses !== undefined) && (
            <span className="wc-pill">Hits {hits ?? 0} · Misses {misses ?? 0}</span>
          )}
        </div>

        {!warning && hasAnyFlag && (
          <p className="wc-warn" role="status">
            {[
              counts.stale > 0 ? `${counts.stale} stale` : "",
              counts.ghost > 0 ? `${counts.ghost} ghost` : "",
              counts.edited > 0 ? `${counts.edited} edited` : "",
              counts.disabled > 0 ? `${counts.disabled} disabled` : "",
              missing.length > 0 ? `${missing.length} missing` : "",
            ].filter(Boolean).join(" · ")} — flagged entries stay separate from reusable slots.
          </p>
        )}

        {/* Local read-only slice selectors — never mutate run or model state */}
        <div className="wc-cache-controls" role="group" aria-label="Inspect KV cache slice">
          <div className="wc-seg" role="group" aria-label="Metric">
            {(["both", "k", "v"] as const).map((m) => (
              <button
                key={m}
                type="button"
                className={metric === m ? "on" : ""}
                aria-pressed={metric === m}
                onClick={() => setMetric(m)}
              >
                {m === "both" ? "K & V" : m === "k" ? "Key" : "Value"}
              </button>
            ))}
          </div>

          <label className="wc-cache-select">
            <span>Layer</span>
            <select
              aria-label="Cache layer slot"
              value={layerSlot}
              onChange={(e) => setLayerOverride(Number(e.target.value))}
            >
              {layerInfos.map((info) => (
                <option key={info.slot} value={info.slot}>
                  {info.label}
                </option>
              ))}
            </select>
          </label>

          <div className="wc-seg" role="group" aria-label="KV set">
            {kvInfos.map((info) => (
              <button
                key={info.kvSet}
                type="button"
                className={kvSet === info.kvSet ? "on" : ""}
                aria-pressed={kvSet === info.kvSet}
                title={
                  info.source === "heads"
                    ? "Mapped from actual head metadata"
                    : info.source === "ratio"
                      ? "Grouped by Q/KV head ratio"
                      : "KV set index"
                }
                onClick={() => setSetOverride(info.kvSet)}
              >
                {info.label}
              </button>
            ))}
          </div>

          {(layerOverride !== null || setOverride !== null) && (
            <button
              type="button"
              className="w-quiet wc-sync-btn"
              onClick={() => {
                setLayerOverride(null);
                setSetOverride(null);
              }}
            >
              Sync to opened
            </button>
          )}
        </div>

        {/* Selected slot readout */}
        <div className="wc-trace-readout" aria-live="polite">
          <b>Slot {selectedMeta.slot}</b> · {nameOf(selectedMeta.text)}
          {selectedMeta.ctx !== null ? ` (text token #${selectedMeta.ctx + 1}` : " (not in text"}
          {selectedMeta.pos !== undefined && selectedMeta.pos !== selectedMeta.slot
            ? `, position ${selectedMeta.pos})`
            : ")"} ·{" "}
          <span className={STATUS_CLASS[selectedCls.primary]}>{selectedCls.label}</span> ·{" "}
          Key <b>{selK !== null ? num(selK) : "—"}</b> · Value <b>{selV !== null ? num(selV) : "—"}</b>
        </div>

        {/* Exact table */}
        <div className="wc-store">
          <div className="wc-label w-note">
            <span>Saved for {many(slots.length, "slot")}</span>
            <span>
              {activeLayerInfo.label} · {activeKvInfo.label}
              {activeLayerInfo.moved && " (reordered)"}
            </span>
          </div>
          <div className="wc-table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Slot</th>
                  <th>Token</th>
                  <th>Status</th>
                  <th>Key</th>
                  <th>Value</th>
                </tr>
              </thead>
              <tbody>
                {tableSlots.map((s) => {
                  const cls = classifyCacheSlot(s);
                  const k = decoded.kAt(layerSlot, kvSet, s.slot);
                  const v = decoded.vAt(layerSlot, kvSet, s.slot);
                  const isSel = s.slot === selectedMeta.slot;
                  return (
                    <tr
                      key={s.slot}
                      className={isSel ? "wc-row-sel" : cls.reusable ? "" : "wc-row-flag"}
                      onClick={() => setPickedSlot(s.slot)}
                    >
                      <td className="wc-slot-col">
                        <button
                          type="button"
                          className="wc-slot-pick"
                          aria-pressed={isSel}
                          onClick={(e) => {
                            e.stopPropagation();
                            setPickedSlot(s.slot);
                          }}
                        >
                          Slot {s.slot}
                          {s.pos !== undefined && s.pos !== s.slot && <small> pos {s.pos}</small>}
                        </button>
                      </td>
                      <th>{nameOf(s.text)}</th>
                      <td>
                        <span className={STATUS_CLASS[cls.primary]}>{cls.label}</span>
                      </td>
                      <td>{k !== null ? num(k) : "—"}</td>
                      <td>{v !== null ? num(v) : "—"}</td>
                    </tr>
                  );
                })}
                {missingShown.map((m) => (
                  <tr key={`missing-${m.i}`} className="wc-row-missing">
                    <td className="wc-slot-col">Token #{m.i + 1}</td>
                    <th>{nameOf(m.text)}</th>
                    <td>
                      <span className="wc-pill warn">Missing</span>
                    </td>
                    <td>—</td>
                    <td>—</td>
                  </tr>
                ))}
                {!showAllRows && missing.length > missingShown.length && (
                  <tr className="wc-row-missing">
                    <td colSpan={5} className="w-note">
                      + {missing.length - missingShown.length} more missing tokens not in cache
                    </td>
                  </tr>
                )}
                {pendingPiece && (
                  <tr className="wc-new">
                    <td className="wc-slot-col">Next</td>
                    <th>{nameOf(pendingPiece.text)}</th>
                    <td>
                      <span className="wc-pill warn">Pending</span>
                    </td>
                    <td>New</td>
                    <td>New</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
          <div className="wc-label w-note">
            <span>
              Each number is the length (L2 norm) of one saved list ({activeKvInfo.source === "heads" ? "from head metadata" : "grouped by head ratio"}). Queries aren’t saved.
            </span>
            {slots.length > compactRows.length && (
              <button type="button" className="w-quiet" onClick={() => setShowAllRows((v) => !v)}>
                {showAllRows ? "Show compact" : `Show all ${slots.length}`}
              </button>
            )}
          </div>
        </div>
      </Extra>

      <Extra title="See it in 3D">
        <CacheSlice3D
          W={W}
          slots={slots}
          norms={decoded}
          layerSlot={layerSlot}
          layerLabel={activeLayerInfo.label}
          kvSet={kvSet}
          kvSetLabel={activeKvInfo.label}
          metric={metric}
          selectedSlot={selectedMeta.slot}
          onSelectSlot={setPickedSlot}
          missing={missing}
          pending={pendingPiece}
          isDark={isDark}
        />
      </Extra>
    </div>
  );
}

function MemorySum({ W }: Props) {
  const width = useLab((s) => s.info?.arch?.d_head) ?? W.ins?.dims.head_dim;
  const sets = W.j.model.kvHeads;
  const heads = W.j.model.heads;
  const ten = 10, without = Array.from({ length: ten }, (_, i) => W.T + 1 + i).reduce((a, b) => a + b, 0);
  return (
    <>
      <p>
        For each token, every KV set in each layer stores two lists: one key and one value.
        {heads > sets && sets > 0 && (
          <> This model groups {many(heads, "query head")} across {many(sets, "KV set")} ({Number((heads / sets).toFixed(2))} Q per KV).</>
        )}
      </p>
      {width && (
        <p>
          2 × {many(sets, "set")} × {many(width, "number")} × {many(W.layers, "layer")} ={" "}
          <b>{(2 * sets * width * W.layers).toLocaleString()} numbers</b> per token.
        </p>
      )}
      <p>
        {cacheWarning(W.j) ??
          (fullLimitOf(W) !== null
            ? `With all ${many(W.T, "token")} saved and all ${fullLimitOf(W)!.toLocaleString()} places full, no new token can be added here.`
            : `With all ${many(W.T, "token")} saved, adding a token takes the work for ${W.T + 1} − ${W.T} = 1 new token.`)}
      </p>
      {fullLimitOf(W) === null && (
        <p>
          Over the next {ten} tokens, the cache processes {ten} instead of re-reading {without.toLocaleString()}.
        </p>
      )}
    </>
  );
}

/* ------------------------------------------------------------------ stop */

/** What ended the run, as the server saw it: it looks for stop phrases only in the words it wrote. */
export function resolveStopReason(j: Walk["j"], room: number, T: number): StopReason {
  const end = endState(j), run = j.flow.run_end;
  if (end === "closed") {
    return {
      kind: "eos",
      label: "End marker",
      detail: `Last token ${j.last.text} (ID ${j.last.id}) closed the reply.`,
      halted: true,
    };
  }
  if (run?.reason === "stop string") {
    return {
      kind: "stop_phrase",
      label: `Stop phrase “${run.phrase}”`,
      detail: `The model wrote your stop phrase “${run.phrase}”, and that ended the run.`,
      halted: true,
    };
  }
  if (j.full !== null || (room > 0 && T >= room)) {
    return {
      kind: "context_limit",
      label: "Context limit",
      detail: `Reached ${(j.full ?? room).toLocaleString()} places.`,
      halted: true,
    };
  }
  if (run?.reason === "stopped") {
    return { kind: "you", label: "You pressed Stop", detail: "You ended the last run. The reply is still open.", halted: true };
  }
  if (j.ignoreEnd) {
    return {
      kind: "ignored_eos",
      label: "Ignoring end marker",
      detail: "Settings skip end markers, so the loop continues.",
      halted: false,
    };
  }
  if (end === "about") {
    return {
      kind: "about_eos",
      label: "End marker next",
      detail: "Adding the pending pick will close the reply.",
      halted: false,
    };
  }
  return {
    kind: "continue",
    label: "Continue",
    detail: run?.reason === "length"
      ? "The last run wrote as many tokens as it was asked for. Nothing else has stopped it."
      : "Nothing has stopped the reply. It is ready for the next token.",
    halted: false,
  };
}

function Stop({ W }: Props) {
  const { j, acts } = W, end = endState(j), stops = stopTokens(j.flow), chances = stopOdds(j);
  const phrases: string[] = useLab((s) => s.state?.sampler?.stop_strings) ?? [];
  const room = W.contextLimit ?? 0;
  const lastTokenSrc = useLab((s) => s.state?.tokens?.[s.state.tokens.length - 1]?.src);
  const latestIsGenerated = lastTokenSrc ? lastTokenSrc === "gen" : j.written > 0;
  const reason = resolveStopReason(j, room, W.T);
  const stopChanceLabel =
    end === "closed"
      ? "Finished"
      : j.ignoreEnd
        ? "Ignored"
        : chances
          ? afterSettings(j) ?? chance(chances.own)
          : "None";
  const pctUsed = room > 0 ? Math.min(100, (W.T / room) * 100) : 0;

  return (
    <div className="wc-stop-wrap">
      <div className="wc-stop">
        <div className={end === "closed" || end === "about" ? "hot" : ""}>
          <p className="w-note">The model can write an <Info term="end_marker">end marker</Info></p>
          <strong>{stopChanceLabel}</strong>
          <p>
            {end === "closed"
              ? <>The last token was end marker <code className="wc-marker-inline">{j.last.text}</code> (ID {j.last.id.toLocaleString()}).</>
              : !stops.length
                ? "This model has no end marker."
                : j.ignoreEnd
                  ? "Your settings let the text continue past the marker."
                  : end === "about"
                    ? "The next pick ends the reply."
                    : "Chance of stopping on this pick, with your settings."}
          </p>
        </div>
        <div className={reason.kind === "context_limit" ? "hot" : ""}>
          <p className="w-note">A run can reach its limit</p>
          <b>
            {W.T.toLocaleString()}
            {room > 0 && <> of {room.toLocaleString()}</>} places in use
          </b>
          {room > 0 && (
            <div className="wc-limit-bar" role="progressbar" aria-valuenow={W.T} aria-valuemin={0} aria-valuemax={room} aria-label="Context places used">
              <i style={{ width: `${Math.max(1, pctUsed)}%` }} />
            </div>
          )}
          <p>“Keep going” pauses after {many(PLAY_LIMIT, "token")}.</p>
        </div>
        <div className={reason.kind === "stop_phrase" || reason.kind === "you" ? "hot" : ""}>
          <p className="w-note">You can end it</p>
          <p>
            {reason.kind === "stop_phrase" && <>The model wrote “{j.flow.run_end?.phrase}”, so the run stopped. </>}
            {reason.kind === "you" && <>You pressed Stop. </>}
            {phrases.length > 0 && <>“Keep going” stops when the model writes {phrases.map((p) => `“${p}”`).join(" or ")}. </>}
            Press Stop while it writes.
          </p>
          {acts.playing && <button className="w-button" onClick={acts.stop}>Stop</button>}
        </div>
      </div>

      <Line>
        <b>{reason.label}:</b> {reason.detail}
      </Line>

      <Extra title="See stop markers and status">
        <div className="wc-status-row" aria-label="Stop decision status">
          <span className={reason.halted || reason.kind === "about_eos" ? "wc-pill warn" : "wc-pill on"}>
            Status: <b>{reason.label}</b>
          </span>
          {end === "closed" && (
            <span className="wc-marker" title={`End marker token ID ${j.last.id}`}>{j.last.text}</span>
          )}
          <span className="wc-pill">
            Latest: <b>{latestIsGenerated ? `generated #${W.T.toLocaleString()}` : `prompt #${W.T.toLocaleString()}`}</b>
          </span>
          {room > 0 && (
            <span className="wc-pill">
              Places used: <b>{W.T.toLocaleString()} / {room.toLocaleString()}</b>
            </span>
          )}
        </div>
        {stops.length > 0 && (
          <div className="wc-marker-list" aria-label="Known end markers">
            {stops.map((e) => (
              <span key={e.id} className="wc-marker-chip" title={`Token ID ${e.id}`}>
                <code>{e.text}</code>
                <small>ID {e.id}</small>
              </span>
            ))}
          </div>
        )}
      </Extra>

      <Extra title="See it in 3D">
        <StopPath3D
          W={W}
          reason={reason}
          room={room}
          stopChanceLabel={stopChanceLabel}
          latestIsGenerated={latestIsGenerated}
        />
      </Extra>
    </div>
  );
}

function stopSum(W: Walk) {
  const { j } = W, stops = stopTokens(j.flow), oddsVal = stopOdds(j);
  const fullAt = fullLimitOf(W);
  if (endState(j) === "closed") {
    return <p>Token {W.T} is {j.last.text}, end marker number {j.last.id}. This reply has stopped.</p>;
  }
  if (fullAt !== null) {
    return <p>All {fullAt.toLocaleString()} places in this model’s context are in use. This reply has stopped.</p>;
  }
  return (
    <>
      {oddsVal && (
        <>
          <p>{stops.length === 1 ? "This model has one end marker." : `Add the chances of all ${stops.length} end markers.`}</p>
          {stops.map((e) => (
            <p key={e.id}>
              {e.text} (ID {e.id}) · {e.p === 0 ? "0%" : e.p < 1e-6 ? `less than 0.0001% (${num(100 * e.p, 4)}%)` : `${num(100 * e.p, 6)}%`}
            </p>
          ))}
          <p>
            Before settings ≈ {oddsVal.own === 0 ? "0%" : oddsVal.own < 1e-6 ? `less than 0.0001% (${num(100 * oddsVal.own, 4)}%)` : `${num(100 * oddsVal.own, 6)}%`}.
            {j.preview.usingServer && (
              <>
                {" "}
                After settings ≈ {j.flow.stop_after === 0 ? "0%" : j.flow.stop_after < 1e-6 ? `less than 0.0001% (${num(100 * j.flow.stop_after, 4)}%)` : `${num(100 * j.flow.stop_after, 6)}%`}
                {j.ignoreEnd && " because you ignore end markers"}.
              </>
            )}
          </p>
        </>
      )}
      <p>
        “Keep going” adds at most {PLAY_LIMIT} tokens per press. The text would then have {W.T} + {PLAY_LIMIT} ={" "}
        {W.T + PLAY_LIMIT} tokens if there is room.
      </p>
    </>
  );
}

/* ------------------------------------------------------------------ recap */

function story(W: Walk): Record<Exclude<StepId, "recap">, string> {
  const { j } = W, top = topRow(W);
  const topLine = top
    ? `To see how likely ${quotedWord(top.text)} is, turn scores into shares again. It gets ${percent(top.p)}.`
    : "To see how likely each token is, turn scores into shares again.";
  return {
    job: "To write a reply, guess one token at a time.",
    speakers: "To tell who’s talking, mark each turn with a name.",
    pieces: "To handle unfamiliar words, split the text into tokens.",
    ids: "To find a token again, give it a number in the dictionary.",
    "only-a-place": "Nearby numbers can mean very different things → measure likeness instead.",
    row: `To describe each token, look up its ${W.dim.toLocaleString()} numbers.`,
    space: "To see which tokens are used alike, look for neighbours on the map.",
    places: "To keep track of order, add the numbers for each place.",
    notes: "To carry what a token learns, keep adding to its notes.",
    alone: "To see what’s missing, try guessing with the starting notes alone.",
    needed: "To find clues, look back at the other tokens.",
    plan: "To use those clues, each layer looks back and then thinks.",
    "up-to-here": `To see a search up close, follow the notes to layer ${W.layer}.`,
    level: "To compare fairly, bring the notes to an even level.",
    equal: "Equal shares blur important clues → look unevenly.",
    alike: "Looking for a twin can miss what you need → ask a question instead.",
    query: "To say what you need, ask a question. That’s the query.",
    key: "To be found, wear a label. That’s the key.",
    value: "To give something useful, make an offer. That’s the value.",
    tables: "To make three lists from the same notes, use three learned tables.",
    position: "To show how far apart two tokens are, turn the question and the label.",
    score: "To measure a match, multiply in pairs and add.",
    reach: "To see the match, measure how far the label points along the question.",
    scores: "To soften big gaps, divide the scores by the square root of the head size.",
    mask: "To keep the answer hidden, block looks ahead.",
    shares: "To split attention, turn scores into shares that add up to 100%.",
    take: "To gather clues, mix the offers in those shares.",
    heads: "To search for different clues at once, use several heads.",
    join: "To combine their findings, pass them through a table.",
    add: "To keep the old notes too, add the new findings to them.",
    think: "To work out what the clues mean, each token uses the MLP.",
    widen: "To test for many patterns, spread the notes across detectors.",
    bend: j.model.gated
      ? "To control what gets through, give each detector a gate."
      : "To let detectors react differently, bend each answer with a curve.",
    answers: "To see which patterns mattered here, look for strong responses.",
    fold: "To add the responses to the notes, fold them back to the right size.",
    "every-layer": "To use every layer’s clues, compare what each one would guess.",
    "one-list": `To guess what follows ${W.last}, take only its finished notes.`,
    compare: `To find what fits, score all ${many(W.vocab, "token")} — the same move as query × key.`,
    chances: topLine,
    settings: "To control how daring the reply is, reshape or trim the chances.",
    draw: j.preview.greedy
      ? "To take the leader every time, skip the random draw."
      : j.preview.alive === 1 && !j.preview.approximate
        ? "Only one token is left after settings, so the draw is certain."
        : "To pick one token, land a random point on the line of chances.",
    append: "To guess again, add the chosen token to the text.",
    memory: "To save work, keep the earlier keys and values.",
    stop: "To end the loop, write an end marker, reach a limit, or press Stop.",
  };
}

function Recap({ W }: Props) {
  const top = topRow(W);
  const pick = ready(W);
  const lines = story(W);
  const reason = resolveStopReason(W.j, W.contextLimit ?? 0, W.T);
  const recapStatus =
    reason.kind === "eos"
      ? "Stopped · End marker"
      : reason.kind === "context_limit"
        ? "Stopped · Full"
        : reason.kind === "stop_phrase"
          ? `Stopped · ${reason.label}`
          : reason.kind === "you"
            ? "Stopped · By you"
            : `${many(W.T, "token")} · Open`;
  const [draft, setDraft] = useState<string | null>(null);
  const [allOpen, setAllOpen] = useState(false);
  const goTab = (tab: Parameters<ReturnType<typeof useLab.getState>["setTab"]>[0]) => {
    useLab.getState().setTab(tab);
  };
  const summary: string[] = [
    `Your text became ${many(W.T, "token")}, each turned into ${many(W.dim, "number")}.`,
    `Those numbers passed through ${many(W.layers, "layer")}: each one looked back at earlier tokens and then thought on its own.`,
    W.has?.attention && W.best
      ? `In layer ${W.layer}, head ${W.opened.head} looked most at ${W.best.i === W.pos ? "the last token itself" : W.bestName} (${percent(W.best.w)}).`
      : `Each layer added its update to the running notes.`,
    top
      ? `At the end, the model scored all ${many(W.vocab, "token")} and gave ${quotedWord(top.text)} ${percent(top.p)}.`
      : `At the end, the model scored all ${many(W.vocab, "token")}.`,
    pick
      ? `With your settings, it picked ${quotedWord(pick.text)} — add it and the whole loop runs again.`
      : `Once a token is picked, it joins the text and the whole loop runs again.`,
  ];
  return (
    <div className="wc-recap-wrap">
      <ol className="wc-recap-story">
        {summary.map((line, i) => <li key={i}>{line}</li>)}
      </ol>
      <nav className="wc-recap-path" aria-label="Whole journey from text to next token">
        {chaptersOf(W.steps).map(({ id, name, n, steps }, idx) => (
          <div key={id} className="wc-path-item">
            {idx > 0 && <span className="wc-path-arrow" aria-hidden="true">→</span>}
            <a className="wc-path-node" href={walkHash(steps[0].id)}>
              <span className="wc-path-num">{n}</span>
              <b>{name}</b>
              <small>{steps.length} {steps.length === 1 ? "step" : "steps"}</small>
            </a>
          </div>
        ))}
        <div className="wc-path-item">
          <span className="wc-path-arrow" aria-hidden="true">→</span>
          <span className={`wc-path-state ${reason.halted ? "done" : ""}`}>
            {recapStatus}
          </span>
        </div>
      </nav>
      <Line>
        From your text to the next token in <b>{W.steps.length} steps</b>. Select any part above to jump straight back to it.
      </Line>
      {draft === null ? (
        <div className="wc-next-places" aria-label="Where to go next">
          <div className="wc-links">
            <button className="w-button" disabled={W.acts.busy} onClick={() => setDraft(W.prompt)}>
              Write your own
            </button>
            <button className="w-quiet" onClick={() => W.openPart("transformer")}>Open the map</button>
          </div>
          <div className="wc-place-grid">
            <div>
              <small>Change something</small>
              <button type="button" className="w-quiet" onClick={() => goTab("surgery")}>Surgery ›</button>
              <button type="button" className="w-quiet" onClick={() => goTab("experiments")}>Experiments ›</button>
            </div>
            <div>
              <small>See how models are made</small>
              <button type="button" className="w-quiet" onClick={() => goTab("training")}>Training ›</button>
              <button type="button" className="w-quiet" onClick={() => goTab("builder")}>Model builder ›</button>
            </div>
            <div>
              <small>Explore by topic</small>
              <button type="button" className="w-quiet" onClick={() => goTab("learn")}>Learn ›</button>
              <button type="button" className="w-quiet" onClick={() => goTab("tour")}>Guided tour ›</button>
            </div>
          </div>
        </div>
      ) : (
        <form
          className="wc-edit"
          onSubmit={(e) => {
            e.preventDefault();
            if (!draft.trim() || W.acts.busy) return;
            W.write(draft);
            location.hash = walkHash("job");
          }}
        >
          <textarea
            autoFocus
            rows={3}
            aria-label="Your text"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.stopPropagation();
                setDraft(null);
              }
            }}
          />
          <div className="wc-links">
            <button type="button" className="w-quiet" onClick={() => setDraft(null)}>Cancel</button>
            <button className="w-button" disabled={!draft.trim() || W.acts.busy}>Try this text</button>
          </div>
        </form>
      )}
      <Extra title={`All ${W.steps.length} steps, one sentence each`}>
        <div className="wc-label">
          <span className="w-note">{W.steps.length} steps for this model and text, counting this one</span>
          <button className="w-quiet" onClick={() => setAllOpen(!allOpen)}>
            {allOpen ? "Collapse chapters" : "Expand all"}
          </button>
        </div>
        <div className="wc-recap">
          {chaptersOf(W.steps).map(({ id, name, n, steps }) => (
            <details key={`${id}-${allOpen}`} open={allOpen || id === "job"}>
              <summary>
                <span>{n}</span>
                {name}
                <small>{steps.length}</small>
              </summary>
              <div className="wc-recap-links">
                {steps.map(
                  (s) =>
                    s.id !== "recap" && (
                      <a key={s.id} href={walkHash(s.id)}>
                        {lines[s.id]}
                      </a>
                    ),
                )}
              </div>
            </details>
          ))}
        </div>
      </Extra>
    </div>
  );
}

/* ------------------------------------------------------------------ views */

export const views: Views = {
  "one-list": {
    term: (W) =>
      W.out?.norm.enabled === false
        ? "Final list"
        : W.out
          ? `Final ${W.out.norm.kind === "layernorm" ? "LayerNorm" : "RMSNorm"}`
          : `Final ${W.j.model.norm}`,
    lead: true,
    fold: "Why does only the newest token go on?",
    head: () => ["Only one list goes on.", "The newest token’s."],
    why: (W) =>
      W.has.several
        ? <>The other lists have done their work: they were there to be looked at. The next token follows {W.last}, so its notes decide.</>
        : <>There is only one token here, so its finished notes decide what comes next.</>,
    what: (W) => {
      const { before, after } = W.j.flow.final;
      const off = W.out?.norm.enabled === false;
      return off ? (
        <>The final norm is switched off here, so all <b>{W.dim.toLocaleString()} numbers</b> go on unchanged at strength {num(after)}.</>
      ) : (
        <>
          Its notes are levelled one last time: <b>{num(before)} becomes {num(after)}</b>.
          {W.out?.norm.kind === "layernorm" ? " (Average subtracted first, then scaled.)" : ""}
        </>
      );
    },
    next: () => "How does a list turn into a token?",
    picture: LastList,
    exact: normSum,
  },
  compare: {
    plain: () => "Score every token",
    term: () => "Unembedding",
    lead: true,
    fold: "How do we compare a list with every token?",
    head: () => ["Hold it against every token.", "The same move as question and label."],
    why: (W) => <>We have {W.dim.toLocaleString()} numbers and need a token. The dictionary gives every token a list of its own, so compare.</>,
    what: (W) => {
      const top = topRow(W);
      return (
        <>
          Multiply pair by pair and add up, once for each of the <b>{many(W.vocab, "token")}</b>. These raw scores are called <b><Info term="logits">logits</Info></b>. It’s the same dot
          product as query against key, using {(W.out?.tied ?? W.j.model.tied) ? "the same table as at the start" : "an output table"}.
          {top && <> <b>{spoken(top.text)}</b> scores highest with <b>{scoreFmt(top.logit)}</b>.</>}
        </>
      );
    },
    next: () => "How sure is it?",
    picture: Compare,
    exact: (W) => <CompareSum W={W} />,
  },
  chances: {
    plain: () => "Turn scores into chances",
    term: () => "Softmax, again",
    lead: true,
    fold: "How do scores become chances?",
    head: () => ["From scores to chances.", "The same move as the shares."],
    why: (W) => <>Scores can be negative and have no fixed total. We need chances above zero that add up to 100% across all {W.vocab.toLocaleString()} tokens.</>,
    what: (W) => {
      const top = topRow(W);
      if (!top) return <>This is the same <b><Info term="softmax">softmax</Info></b> used inside attention, applied once to every dictionary score.</>;
      return (
        <>
          It’s the same <b><Info term="softmax">softmax</Info></b> as in attention, applied to the whole dictionary. Every extra point multiplies a
          weight by about 2.7. <b>{spoken(top.text)}</b> gets <b>{percent(top.p)}</b>.
        </>
      );
    },
    next: () => "How daring may it be?",
    value: (W) => (topRow(W) ? percent(topRow(W)!.p) : null),
    picture: ({ W }) => <Chances W={W} />,
    exact: chanceSum,
  },
  settings: {
    term: () => "Sampling settings",
    lead: true,
    fold: "Why change the chances before picking?",
    head: () => ["How daring may it be?", "Your settings decide."],
    why: () => "Always taking the favourite can make text stiff and repetitive. Taking anything can make it nonsense. Settings choose something in between. They change how a token is picked, not what the model knows.",
    what: (W) => {
      const p = W.j.preview, top = topRow(W);
      return (
        <>
          Temperature sharpens or flattens the chances; Top-k and Top-p trim the unlikely end.
          {p.approximate
            ? " Waiting for your saved settings…"
            : p.greedy
              ? <> With greedy mode on, the favourite{top ? ` ${quotedWord(top.text)}` : ""} always wins.</>
              : p.alive === 1
                ? <> Before them, {top ? <>{quotedWord(top.text)} had <b>{percent(top.p)}</b></> : "there were many options"}. With yours, <b>only 1 token is left</b>.</>
                : <> With yours, <b>{many(p.alive, "token")}</b> remain in play.</>}
        </>
      );
    },
    next: () => "How does it pick one?",
    value: (W) =>
      W.j.preview.approximate
        ? null
        : W.j.preview.greedy
          ? "greedy"
          : `${W.j.preview.alive.toLocaleString()} left`,
    picture: Settings,
    exact: settingsSum,
  },
  draw: {
    term: () => "The draw",
    lead: true,
    fold: "How does it pick one token?",
    head: (W) =>
      W.j.preview.greedy
        ? ["Skip the draw.", "Take the highest score."]
        : W.j.preview.alive === 1 && !W.j.preview.approximate
          ? ["Only one token is left.", "Chance has nothing to decide."]
          : ["Then it picks one.", "Where the random point lands."],
    why: () => "Even after the settings run, the model needs one token to add next — not a list of chances.",
    what: (W) => {
      const p = W.j.preview, c = ready(W), top = topRow(W);
      if (p.greedy) {
        return <>Greedy mode skips the random point and picks the highest score{c ? `, ${spoken(c.text)}` : ""}.</>;
      }
      const one = p.alive === 1 && !p.approximate;
      if (one && c && top) {
        const cut = lineOf(W.j.flow).length > 1 && top.p < 0.9995;
        return cut ? (
          <>
            The model gave <b>{spoken(top.text)}</b> <b>{percent(top.p)}</b>, leaving room for other tokens. Your settings left only{" "}
            <b>{spoken(c.text)}</b>, so it fills the whole line and wins wherever the point lands.
          </>
        ) : (
          <>Every token gets a stretch as wide as its chance. Here {spoken(c.text)} already fills the line, so chance has nothing to decide.</>
        );
      }
      return (
        <>
          Every remaining token gets a stretch as wide as its chance, and a random point picks where it lands.
          {c && <> Here it lands on <b>{spoken(c.text)}</b>.</>}
        </>
      );
    },
    next: () => "What happens to that pick?",
    value: (W) => (ready(W) ? namedWord(ready(W)!.text) : null),
    picture: Draw,
    exact: (W) => <DrawSum W={W} />,
  },
  append: {
    term: () => "Append",
    lead: true,
    fold: "Why add the new token to the text?",
    head: () => ["Add it,", "and begin again."],
    why: () => "One token is rarely a full reply. To write the next one, the model needs the token it just chose at the end of the text.",
    what: (W) => {
      const end = endState(W.j), c = ready(W);
      if (end === "closed") return <>The model wrote an end marker, so this reply is finished. Choose Start again in the menu, or write a new prompt.</>;
      const fullAt = fullLimitOf(W);
      if (fullAt !== null) return <>All {fullAt.toLocaleString()} places are taken, so no more tokens can be added.</>;
      return (
        <>
          Adding {c ? <b>{pickLabel(W)}</b> : "the new token"} makes a text of <b>{many(W.T + 1, "token")}</b>. Every
          step on this path updates live for the longer text.
          {end === "about" && " Because this pick is an end marker, adding it closes the reply."}
        </>
      );
    },
    next: () => "Does it start all over again?",
    value: (W) => many(W.T, "token"),
    picture: Append,
    exact: (W) => (
      <>
        <p>
          Current length: {many(W.T, "token")}.
          {fullLimitOf(W) !== null
            ? <> All {fullLimitOf(W)!.toLocaleString()} places are full.</>
            : !done(W) && <> After adding the next pick: {W.T} + 1 = {many(W.T + 1, "token")}.</>}
        </p>
        {W.j.written > 0 && <p>The model has written {many(W.j.written, "token")} in this reply so far.</p>}
      </>
    ),
  },
  memory: {
    plain: () => "Remember past tokens",
    term: () => "KV cache",
    lead: true,
    fold: "Why keep earlier keys and values?",
    head: () => ["It does not start from nothing.", "Earlier keys and values stay."],
    why: (W) => <>Re-reading all {many(W.T, "token")} from scratch for every new token would repeat the same work again and again.</>,
    what: (W) =>
      W.has.causal ? (
        <>
          Because earlier tokens cannot look ahead, the new token changes nothing about them. So each layer keeps their
          keys (K) and values (V) in the <b><Info term="kv_cache">KV cache</Info></b>, and only the newest token goes through.
        </>
      ) : (
        <>This model is not set to block looks ahead, so earlier keys and values may change when a token is added.</>
      ),
    next: () => "When is it finished?",
    picture: Memory,
    exact: (W) => <MemorySum W={W} />,
  },
  stop: {
    term: () => "Stopping",
    lead: true,
    fold: "What can stop the reply?",
    head: () => ["When is it finished?", "End marker, limit, or you."],
    why: () => "Left alone, the loop would keep adding one token forever. Something has to decide when the reply is done.",
    what: (W) => {
      const end = endState(W.j), oddsVal = stopOdds(W.j), after = afterSettings(W.j);
      const fullAt = fullLimitOf(W);
      if (end === "closed") return <>The model picked an end marker, <code>{W.j.last.text}</code>, a normal token that tells the app to stop.</>;
      if (fullAt !== null) return <>All {fullAt.toLocaleString()} places in this model’s context are full, so the reply stopped.</>;
      const run = W.j.flow.run_end;
      if (run?.reason === "stop string") return <>The model wrote your stop phrase <b>“{run.phrase}”</b>, so this run stopped. It looks for the phrase only in new words, not in your text.</>;
      if (run?.reason === "stopped") return <>You pressed Stop, so this run ended. You can let it go on.</>;
      if (W.j.ignoreEnd) return <>Your settings ignore the end marker, so this reply runs until a length limit or you stop it.</>;
      return (
        <>
          An <b><Info term="end_marker">end marker</Info></b> is a token that means “I am done”.
          {oddsVal && (
            <>
              {" "}
              Its chance right now is <b>{oddsVal.own === 0 ? "0%" : chance(oddsVal.own)}</b>
              {after && <> (and <b>{after}</b> after your settings)</>}.
            </>
          )}{" "}
          A reply also stops at a length limit or when you press Stop.
        </>
      );
    },
    next: () => "Can I see the whole path together?",
    value: (W) =>
      endState(W.j) === "closed"
        ? "Done"
        : fullLimitOf(W) !== null
          ? "Full"
        : W.j.ignoreEnd
          ? "Ignored"
          : stopOdds(W.j)
            ? afterSettings(W.j) ?? chance(stopOdds(W.j)!.own)
            : null,
    picture: Stop,
    exact: stopSum,
  },
  recap: {
    term: () => "The whole path",
    lead: true,
    fold: "How do all these steps fit together?",
    head: () => ["Now you can say it back.", "Every step, in one sentence."],
    why: () => "Zooming into dozens of steps can hide the whole picture. Putting them side by side turns the details into a story.",
    what: (W) => <>Here are the {W.steps.length} steps for this model and text, counting this one, grouped by chapter. Tap any line to jump straight back to it.</>,
    next: () => "Start again from the first step",
    picture: Recap,
    exact: (W) => (
      <p>
        {W.steps.length} steps across {chaptersOf(W.steps).length} chapters for this run: {many(W.T, "token")},{" "}
        {many(W.layers, "layer")}, {W.dim.toLocaleString()} numbers per token, and {W.vocab.toLocaleString()} tokens in
        the dictionary.
      </p>
    ),
  },
};
