import React, { useEffect, useMemo, useState } from "react";
import { useLab } from "../../../store";
import { fmt } from "../../../lib/color";
import { useJourney } from "../../journey/data";
import { chance, pickSlices } from "../../samplerPreview";
import { afterSettings, candidateOf, lineOf, ownStopChance, sliceAt, stagesOn, stopTokens } from "../out";
import { Finished, Unsaved, odds } from "../outShared";
import { ChanceLine } from "../pictures";
import { about } from "../SamplingPage";
import { many } from "../wayShared";
import { partToHash, type PartId } from "../parts";
import { answerOf, percent } from "../moments";
import { readableToken, tokenNames } from "./tokens";
import { GuessGrowth } from "./GuessGrowth";

const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const sentence = (s: string) => s ? `${s.charAt(0).toUpperCase()}${s.slice(1)}${/[.!?]$/.test(s) ? "" : "."}` : "";
const SHOWN_ROWS = 3;

export function Answer({ onOpenPart, onPickLayer }: { onOpenPart: (id: PartId) => void; onPickLayer?: (slot: number | null) => void }) {
  const j = useJourney();
  const all = useLab((s) => s.state?.sampler) ?? {};
  const p = j.preview;
  const [showMoreTokens, setShowMoreTokens] = useState(false);
  const [showMoreStages, setShowMoreStages] = useState(false);
  useEffect(() => { setShowMoreTokens(false); setShowMoreStages(false); }, [j.flow]);

  const a = answerOf(j);
  const chosen = p.chosen;
  const pickedId = a?.id ?? chosen?.id ?? null;
  const stops = stopTokens(j.flow);
  const stages = stagesOn(p, j.cfg);
  const lastStage = stages[stages.length - 1];
  const uncertain = stages.some((s) => s.uncertain);
  const approximate = p.approximate;

  const rows = useMemo(() => {
    const list = (Array.isArray(j.flow.top) ? j.flow.top : []).slice(0, 10).map((t) => ({ id: t.id, text: t.text, p: t.p, logit: t.logit }));
    if (pickedId !== null && !list.some((r) => r.id === pickedId)) {
      const picked = candidateOf(j.flow, pickedId);
      if (picked) {
        if (list.length >= 10) list[list.length - 1] = { id: picked.id, text: picked.text, p: picked.p, logit: picked.logit };
        else list.push({ id: picked.id, text: picked.text, p: picked.p, logit: picked.logit });
      }
    }
    return list;
  }, [j.flow, pickedId]);
  const rowNames = tokenNames(rows);
  const topSum = rows.reduce((s, r) => s + (finite(r.p) ? Math.max(0, r.p) : 0), 0);
  const otherP = Math.max(0, 1 - topSum);
  const vocab = finite(j.vocab) ? j.vocab : rows.length;
  const otherCount = Math.max(0, vocab - rows.length);

  const drawU = !p.greedy && !approximate && !uncertain && finite(p.u) ? p.u : null;
  const slices = useMemo(() => {
    if (drawU === null || !lastStage) return [];
    return p.greedy || approximate ? lineOf(lastStage) : pickSlices(j.flow, p);
  }, [j.flow, p, lastStage, drawU, approximate]);
  const landed = drawU !== null ? sliceAt(slices, drawU) : undefined;
  const landedName = landed?.id === undefined ? "one of the other tokens" : readableToken(landed.text);

  const own = ownStopChance(j.flow);
  const after = afterSettings(j);
  const markEnd = (id: number) => stops.some((e) => e.id === id);
  const pickText = a
    ? approximate ? "most likely pick" : uncertain ? "Exact chances appear once saved" : a.p === null ? "a rare pick" : percent(a.p)
    : null;

  const finished = j.flow.finished;

  return (
    <div className="gd-content gd-answer">
      {finished ? <Finished j={j} /> : (
        <>
          {a && (
            <p className="gd-answer-pick">
              <span>The pick</span>
              <b>{a.ends ? "End marker" : readableToken(a.text)}</b>
              <span>{pickText}</span>
            </p>
          )}
          {approximate && <Unsaved j={j} />}

          <section className="gd-answer-section">
            <h3>The likeliest next tokens</h3>
            <p className="gd-note">The model’s own chances, before the settings.</p>
            <div className="gd-answer-table">
              <div className="gd-answer-head" aria-hidden="true"><span>Token</span><span>Chance</span><span>Score</span></div>
              <ul className={`gd-answer-list${showMoreTokens ? " gd-open" : ""}`} aria-label="The likeliest next tokens, with chance and score">
                {rows.map((r, idx) => (
                  <li key={r.id} className={`gd-answer-row${r.id === pickedId ? " gd-picked" : ""}`}>
                    <span className="gd-answer-tok">
                      {rowNames[idx]}
                      {r.id === pickedId && <small className="gd-tag">picked</small>}
                      {markEnd(r.id) && <small className="gd-tag">ends the reply</small>}
                    </span>
                    <span className="gd-answer-chance">{finite(r.p) ? odds(r.p) : "–"}</span>
                    <span className="gd-answer-score">{finite(r.logit) ? fmt(r.logit, 2) : "–"}</span>
                  </li>
                ))}
                <li className="gd-answer-row gd-other-row">
                  <span className="gd-answer-tok">All other tokens <small>({otherCount.toLocaleString()})</small></span>
                  <span className="gd-answer-chance">{odds(otherP)}</span>
                  <span className="gd-answer-score">–</span>
                </li>
              </ul>
            </div>
            {rows.length + 1 > SHOWN_ROWS && (
              <button type="button" className="gd-more gd-phone-more" aria-expanded={showMoreTokens} onClick={() => setShowMoreTokens(!showMoreTokens)}>
                {showMoreTokens ? "Show less" : "Show more"}
              </button>
            )}
          </section>

          <section className="gd-answer-section">
            <h3>What the settings do</h3>
            {p.greedy && <p className="gd-note">Greedy picking: the top token always wins.</p>}
            {stages.length > 0 ? (
              <ul className={`gd-stage-list${showMoreStages ? " gd-open" : ""}`} aria-label="The sampler settings that are on">
                {stages.map((s) => {
                  const info = about(s.stage, j.cfg, all);
                  return (
                    <li key={s.stage} className="gd-stage-row">
                      <span className="gd-stage-head">
                        <b>{info.name}</b>
                        <span className="gd-stage-alive">{many(s.alive, "token")} left</span>
                      </span>
                      <span className="gd-stage-what">{sentence(info.brief)}</span>
                      {s.uncertain && <span className="gd-pending">Exact chances appear once saved</span>}
                    </li>
                  );
                })}
              </ul>
            ) : <p className="gd-note">No settings are on.</p>}
            {stages.length > SHOWN_ROWS && (
              <button type="button" className="gd-more gd-phone-more" aria-expanded={showMoreStages} onClick={() => setShowMoreStages(!showMoreStages)}>
                {showMoreStages ? "Show less" : "Show more"}
              </button>
            )}
          </section>

          {drawU !== null && slices.length > 0 && (
            <section className="gd-answer-section">
              <h3>The draw</h3>
              <ChanceLine
                tall
                slices={slices}
                hot={chosen?.id}
                point={drawU}
                label={`The line of chances at the random point ${drawU.toFixed(3)}`}
              />
              <p className="gd-note">The point at {drawU.toFixed(3)} landed on {landedName}.</p>
            </section>
          )}

          {stops.length > 0 && (
            <section className="gd-answer-section">
              <h3>Will it stop here?</h3>
              <p className="gd-note">
                Chance of an end marker: {chance(own)} before the settings
                {approximate || uncertain
                  ? "; after the settings, exact chances appear once saved."
                  : after ? `, ${after} after them.` : ", and the same after them."}
              </p>
            </section>
          )}
        </>
      )}

      <GuessGrowth currentSlot={null} onPickLayer={onPickLayer} />

      <p className="gd-link-row gd-links">
        <a href={partToHash("probabilities")} className="gd-link" onClick={(e) => { e.preventDefault(); onOpenPart("probabilities"); }}>
          Open Probabilities ›
        </a>
        <a href={partToHash("sampling")} className="gd-link" onClick={(e) => { e.preventDefault(); onOpenPart("sampling"); }}>
          Open Sampling ›
        </a>
        <a href={partToHash("draw")} className="gd-link" onClick={(e) => { e.preventDefault(); onOpenPart("draw"); }}>
          Open The draw ›
        </a>
      </p>
    </div>
  );
}
