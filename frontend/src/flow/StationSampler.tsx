import React, { useEffect, useState } from "react";
import { useLab } from "../store";
import { Info } from "../components/Info";
import { Seg, Skeleton, Slider } from "../components/ui";
import { pct, vis } from "../lib/color";
import { FormattedNumber } from "../components/FormattedNumber";
import {
  FlowData,
  LocalSamplerCfg,
  SamplerPreview,
  summarizeShift,
} from "./samplerPreview";
import { StepIntro, StepMaths } from "./journey/Tutorials";
import { numberOf, stepById } from "./journey/steps";


type Station7Props = {
  /** Changes when something else on the page asks for the settings to be opened. */
  openSignal?: number;
  flow: FlowData;
  preview: SamplerPreview;
  beforePreview: SamplerPreview | null;
  showBeforeAfter: boolean;
  localCfg: LocalSamplerCfg;
  onDraftChange: (patch: Partial<LocalSamplerCfg>) => void;
  onCommitCfg: (patch: Partial<LocalSamplerCfg>) => void;
  isStale: boolean;
  isFirstStale: boolean;
  onRerun: () => void;
  rerunning: boolean;
  busy: boolean;
  stationRef?: React.Ref<HTMLElement>;
};

export function StationSampler({
  openSignal,
  flow,
  preview,
  beforePreview,
  showBeforeAfter,
  localCfg,
  onDraftChange,
  onCommitCfg,
  isStale,
  isFirstStale,
  onRerun,
  rerunning,
  busy,
  stationRef,
}: Station7Props) {
  const { setTab, state, flowDetailed } = useLab();
  const [openEdit, setOpenEdit] = useState(false);
  useEffect(() => { if (openSignal) setOpenEdit(true); }, [openSignal]);
  const isMirostat = state?.sampler?.mode === "mirostat";
  const topRows = preview.rows.slice(0, 6);
  const chosen = preview.chosen;
  const top0 = topRows[0];


  const beforeMap = new Map<number, number>();
  if (showBeforeAfter && beforePreview) {
    for (const r of beforePreview.rows) beforeMap.set(r.id, r.p);
  }
  const shiftSummary =
    showBeforeAfter && beforePreview ? summarizeShift(beforePreview.rows, preview.rows) : null;

  let acc = 0;
  const diceSegs = topRows.map((r, i) => {
    const w = Math.max(0, Math.min(1 - acc, r.p));
    acc += w;
    const isChosen = Boolean(chosen && r.id === chosen.id);
    const bg = isChosen
      ? "var(--accent)"
      : i % 2 === 0
        ? "var(--border-strong)"
        : "var(--border)";
    return { id: r.id, text: r.text, p: r.p, w, bg, isChosen };
  });
  const remW = Math.max(0, 1 - acc);

  const uPct = preview.u !== null ? Math.max(0, Math.min(100, preview.u * 100)) : 50;

  const stCls = [
    "flow-station",
    isStale ? "stale" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const settingsLine =
    localCfg.mode === "greedy"
      ? "greedy"
      : `temperature ${localCfg.temperature.toFixed(2).replace(/\.?0+$/, "") || "0"} · top-k ${localCfg.top_k === 0 ? "off" : localCfg.top_k} · top-p ${localCfg.top_p.toFixed(2)}`;

  return (
    <section ref={stationRef} className={stCls} data-station="7" id="flow-step-dice">
      <span className="flow-num">{numberOf("dice")}</span>
      <div className="card">
        <div className="card-head">
          <h3>{stepById.dice.title}</h3>
          <span className="flow-term">
            Sampling
            <Info term="sample_mode" />
          </span>
          <span className="spacer" />
          <div className="row">
            <span className="faint detail-only">{settingsLine}</span>
            {isStale ? (
              <span className="pill warn">Out of date</span>
            ) : showBeforeAfter ? (
              <span className="pill ok">Rerun done</span>
            ) : null}
            {isMirostat && <span className="pill accent">Mirostat</span>}
            {!isStale && (
              <button
                type="button"
                className="btn sm ghost"
                disabled={busy}
                onClick={() => {
                  setOpenEdit((v) => !v);
                }}
              >
                {openEdit ? "Close ▴" : "Change ▾"}
              </button>
            )}
          </div>
        </div>

        <StepIntro id="dice" />

        {isFirstStale && (
          <div className="flow-rerun">
            <button type="button" className="btn primary" disabled={rerunning} onClick={onRerun}>
              {rerunning ? "Rerunning…" : "Rerun from here"}
            </button>
            <span className="faint">Your change hasn&apos;t been run yet. These results are from before it.</span>
          </div>
        )}

        {preview.serverWarning && (
          <div className="row">
            <span className="pill warn">{preview.serverWarning}</span>
            <button type="button" className="link-btn" onClick={() => setTab("sampling")}>
              Open Sampling →
            </button>
          </div>
        )}

        {rerunning && isStale ? (
          <Skeleton kind="bars" rows={5} />
        ) : (
          <>
            <div className="row">
              <span className="faint">
                After the sampler:{" "}
                <b className="num">
                  {preview.approximate ? "~" : ""}
                  <FormattedNumber value={preview.alive} format={(v) => Math.round(v).toLocaleString()} />
                </b>{" "}
                {preview.alive === 1 ? "token" : "tokens"} left
                {preview.approximate ? " (live estimate)" : ""}
              </span>
              <span className="spacer" />
              <button type="button" className="link-btn" onClick={() => setTab("sampling")}>
                More samplers →
              </button>
            </div>

            <div className="col" style={{ gap: 4 }}>
              {topRows.map((r) => {
                const prevP = beforeMap.get(r.id);
                const barVal = Math.max(0, Math.min(1, r.p));
                return (
                  <div
                    key={r.id}
                    className={`flow-prob${chosen && !preview.approximate && r.id === chosen.id ? " chosen" : ""}`}
                  >
                    <span className="lbl" title={`#${r.id}`}>
                      {vis(r.text)}
                    </span>
                    <span className="track">
                      <span
                        className="fill"
                        style={
                          {
                            display: "block",
                            "--bar": barVal,
                          } as React.CSSProperties
                        }
                      />
                    </span>
                    <span className="v">
                      {showBeforeAfter && beforePreview ? (
                        <>
                          {prevP !== undefined ? `${Math.round(prevP * 100)}%` : "new"} →{" "}
                          <FormattedNumber
                            value={r.p}
                            format={(v) => `${Math.round(v * 100)}%`}
                          />
                        </>
                      ) : (
                        <FormattedNumber value={r.p} format={(v) => pct(v, 1)} />
                      )}
                    </span>
                  </div>
                );
              })}
            </div>

            {shiftSummary && <p className="flow-say">{shiftSummary}</p>}

            {chosen && !preview.greedy && preview.u !== null && !preview.approximate && (
              <>
                <div className="flow-dice" role="img" aria-label={`Dice roll at ${preview.u.toFixed(2)}`}>
                  <div className="flow-dice-bar">
                    {diceSegs.map((seg) => (
                      <span
                        key={seg.id}
                        className={seg.isChosen ? "seg-chosen" : undefined}
                        style={{ width: `${seg.w * 100}%`, background: seg.bg }}
                        title={`${vis(seg.text)} (${pct(seg.p, 1)})`}
                      />
                    ))}
                    {remW > 0.001 && (
                      <span style={{ width: `${remW * 100}%`, background: "var(--surface-2)" }} title="Other tokens" />
                    )}
                  </div>
                  <i
                    className="marker"
                    style={
                      {
                        left: `${uPct}%`,
                        "--u-pct": `${uPct}%`,
                      } as React.CSSProperties
                    }
                  />
                </div>
                <p className="flow-say">
                  {top0 && chosen.id !== top0.id
                    ? `The dice landed at ${preview.u.toFixed(2)}, inside “${chosen.text}” (${Math.round(chosen.p * 100)}%), not “${top0.text}” (${Math.round(top0.p * 100)}%). Unlikely picks happen.`
                    : `The dice landed at ${preview.u.toFixed(2)}, inside “${chosen.text}” (${Math.round(chosen.p * 100)}%), the top choice.`}
                  <Info term="seed" />
                </p>
              </>
            )}

            {chosen && !preview.greedy && (preview.approximate || preview.u === null) && (
              <p className="flow-say">
                Next token will most likely pick “{(top0 ?? chosen).text}” ({Math.round((top0 ?? chosen).p * 100)}%)
                {preview.u === null ? " — loading exact dice roll…" : " — release slider to confirm exact roll."}
                <Info term="seed" />
              </p>
            )}

            {chosen && preview.greedy && (
              <p className="flow-say">
                Greedy mode: always picks the top token “{chosen.text}” ({Math.round(chosen.p * 100)}%), no dice roll.
                <Info term="greedy" />
              </p>
            )}

            {!flow.sampler && <span className="faint">No sampler data yet.</span>}
          </>
        )}

        {openEdit && !isStale && (
          <div className="flow-inline-edit">
            {!isMirostat && (
              <div className="row">
                <span className="label">Mode</span>
                <Seg
                  value={localCfg.mode}
                  label="Sampling mode"
                  options={[
                    { v: "sample", l: "Sample" },
                    { v: "greedy", l: "Greedy" },
                  ]}
                  onChange={(mode) => {
                    if (busy) return;
                    onDraftChange({ mode });
                    onCommitCfg({ mode });
                  }}
                />
              </div>
            )}
            <div className="flow-sliders">
              <Slider
                label="Temperature"
                info="temperature"
                compact
                value={localCfg.temperature}
                min={0}
                max={2}
                step={0.05}
                format={(v) => v.toFixed(2).replace(/\.?0+$/, "") || "0"}
                onChange={(v) => {
                  onDraftChange({ temperature: v });
                }}
                onCommit={(v) => onCommitCfg({ temperature: v })}
              />
              <Slider
                label="Top-k"
                info="top_k"
                compact
                value={localCfg.top_k}
                min={0}
                max={200}
                step={1}
                format={(v) => (Math.round(v) === 0 ? "off" : String(Math.round(v)))}
                onChange={(v) => {
                  onDraftChange({ top_k: Math.round(v) });
                }}
                onCommit={(v) => onCommitCfg({ top_k: Math.round(v) })}
              />
              <Slider
                label="Top-p"
                info="top_p"
                compact
                value={localCfg.top_p}
                min={0.05}
                max={1}
                step={0.01}
                format={(v) => v.toFixed(2)}
                onChange={(v) => {
                  onDraftChange({ top_p: v });
                }}
                onCommit={(v) => onCommitCfg({ top_p: v })}
              />
              <Slider
                label="Min-p"
                info="min_p"
                compact
                value={localCfg.min_p}
                min={0}
                max={0.5}
                step={0.01}
                format={(v) => (v === 0 ? "0" : v.toFixed(2))}
                onChange={(v) => {
                  onDraftChange({ min_p: v });
                }}
                onCommit={(v) => onCommitCfg({ min_p: v })}
              />
            </div>
          </div>
        )}
        <StepMaths step={stepById.dice} open={flowDetailed} />
      </div>
    </section>
  );
}

type Station8Props = {
  flow: FlowData;
  chosen: SamplerPreview["chosen"];
  isStale: boolean;
  isFirstStale: boolean;
  onRerun: () => void;
  rerunning: boolean;
  playing: boolean;
  generating: boolean;
  controlsDisabled?: boolean;
  onNext: () => void;
  onPlay: () => void;
  onStop: () => void;
  stationRef?: React.Ref<HTMLElement>;
};

export function StationResult({
  flow,
  chosen,
  isStale,
  isFirstStale,
  onRerun,
  rerunning,
  playing,
  generating,
  onNext,
  controlsDisabled = false,
  onPlay,
  onStop,
  stationRef,
}: Station8Props) {
  const { state, setTab, flowDetailed } = useLab();

  const tail = flow.tokens.slice(-12);
  const tailText = tail.map((t) => t.text).join("");
  const prefix = flow.tokens.length > 12 ? "…" : "";

  const stateTokens = state?.tokens ?? [];
  const ghostCount = state?.cache?.ghost ?? 0;

  // Keep memory row readable on long contexts (e.g. 200 tokens): show first 3 + summary + last 14
  const MAX_SLOTS = 20;
  const hiddenMidCount = Math.max(0, stateTokens.length - MAX_SLOTS);
  const headSlots = hiddenMidCount > 0 ? stateTokens.slice(0, 3) : stateTokens;
  const tailSlots = hiddenMidCount > 0 ? stateTokens.slice(-(MAX_SLOTS - 3)) : [];

  const stCls = [
    "flow-station",
    isStale ? "stale" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const openCache = () => setTab("cache");

  return (
    <section ref={stationRef} className={stCls} data-station="8" id="flow-step-append">
      <span className="flow-num">{numberOf("append")}</span>
      <div className="card">
        <div className="card-head">
          <h3>{stepById.append.title}</h3>
          <span className="flow-term">
            Output token + memory
            <Info term="kv_cache" />
          </span>
          <span className="spacer" />
          {isStale && <span className="pill warn">Out of date</span>}
        </div>

        {isFirstStale && (
          <div className="flow-rerun">
            <button type="button" className="btn primary" disabled={rerunning} onClick={onRerun}>
              {rerunning ? "Rerunning…" : "Rerun from here"}
            </button>
            <span className="faint">Your change hasn&apos;t been run yet. These results are from before it.</span>
          </div>
        )}

        <StepIntro id="append" />

        <p className="flow-result-text">
          {prefix}
          {tailText}
          {chosen && (
            <span className="flow-result-pick newtok">
              {chosen.text}
            </span>
          )}
        </p>

        <div
          className="flow-memory-row"
          role="button"
          tabIndex={0}
          title="Open KV cache tab"
          aria-label="Remembered for next time (KV cache). Click to open the KV cache tab."
          onClick={openCache}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              openCache();
            }
          }}
        >
          <span className="faint">Remembered for next time (KV cache):</span>
          <div className="flow-slots">
            {headSlots.map((t) => (
              <span
                key={t.uid}
                className={`flow-slot${t.stale ? " stale" : !t.cached ? " pending" : ""}`}
                title={`#${t.i} ${vis(t.text)} (${t.stale ? "stale" : t.cached ? "cached" : "not cached yet"})`}
              >
                {vis(t.text)}
              </span>
            ))}
            {hiddenMidCount > 0 && (
              <span className="flow-slot more" title={`${hiddenMidCount} more cached slots`}>
                …+{hiddenMidCount}
              </span>
            )}
            {tailSlots.map((t) => (
              <span
                key={t.uid}
                className={`flow-slot${t.stale ? " stale" : !t.cached ? " pending" : ""}`}
                title={`#${t.i} ${vis(t.text)} (${t.stale ? "stale" : t.cached ? "cached" : "not cached yet"})`}
              >
                {vis(t.text)}
              </span>
            ))}
            {ghostCount > 0 && (
              <span className="flow-slot ghost" title={`${ghostCount} ghost KV cache slots`}>
                +{ghostCount} ghost
              </span>
            )}
            {chosen && (
              <span
                className="flow-slot new"
                title={`Next token slot: ${vis(chosen.text)}`}
              >
                {vis(chosen.text)}
              </span>
            )}
          </div>
        </div>

        <div className="row">
          <button type="button" className="btn primary" disabled={generating || playing || controlsDisabled} onClick={onNext}>
            Add the word
          </button>
          {playing ? (
            <button type="button" className="btn" onClick={onStop}>
              Stop
            </button>
          ) : (
            <button type="button" className="btn" disabled={generating || controlsDisabled} onClick={onPlay}>
              Keep going ▶
            </button>
          )}
          <span className="faint">
            {playing
              ? "Generating step by step…"
              : "Highlighted token is a preview — press Add the word to keep it."}
          </span>
        </div>
        <StepMaths step={stepById.append} open={flowDetailed} />
      </div>
    </section>
  );
}
