import { useLab } from "../store";
import { Info } from "../components/Info";
import { Seg, Slider } from "../components/ui";
import { pct, vis } from "../lib/color";
import {
  FlowData,
  LocalSamplerCfg,
  SamplerPreview,
  summarizeShift,
} from "./samplerPreview";

type Station7Props = {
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
};

export function StationSampler({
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
}: Station7Props) {
  const { setTab, state } = useLab();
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
    const isChosen = chosen && r.id === chosen.id;
    const bg = isChosen
      ? "var(--accent)"
      : i % 2 === 0
        ? "var(--border-strong)"
        : "var(--border)";
    return { id: r.id, text: r.text, p: r.p, w, bg };
  });
  const remW = Math.max(0, 1 - acc);

  return (
    <section className={`flow-station${isStale ? " stale" : ""}`} data-station="7">
      <span className="flow-num">7</span>
      <div className="card">
        <div className="card-head">
          <h3>Picking one</h3>
          <div className="row">
            {isStale ? (
              <span className="pill warn">Out of date</span>
            ) : showBeforeAfter ? (
              <span className="pill ok">Rerun done</span>
            ) : null}
            {isMirostat ? (
              <span className="pill accent">Mirostat</span>
            ) : (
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
            )}
          </div>
        </div>

        <p className="flow-say">
          The sampler reshapes those chances, then rolls a dice.
          <Info term="sample_mode" />
        </p>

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
            onChange={(v) => onDraftChange({ temperature: v })}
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
            onChange={(v) => onDraftChange({ top_k: Math.round(v) })}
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
            onChange={(v) => onDraftChange({ top_p: v })}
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
            onChange={(v) => onDraftChange({ min_p: v })}
            onCommit={(v) => onCommitCfg({ min_p: v })}
          />
        </div>

        <div className="row">
          <span className="faint">
            After the sampler:{" "}
            <b className="num">
              {preview.approximate ? "~" : ""}
              {preview.alive.toLocaleString()}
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
            const valueLabel =
              showBeforeAfter && beforePreview
                ? `${prevP !== undefined ? `${Math.round(prevP * 100)}%` : "new"} → ${Math.round(r.p * 100)}%`
                : pct(r.p, 1);
            return (
              <div key={r.id} className={`flow-prob${chosen && !preview.approximate && r.id === chosen.id ? " chosen" : ""}`}>
                <span className="lbl" title={`#${r.id}`}>
                  {vis(r.text)}
                </span>
                <span className="track">
                  <span className="fill" style={{ display: "block", width: `${Math.min(100, r.p * 100)}%` }} />
                </span>
                <span className="v">{valueLabel}</span>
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
                    style={{ width: `${seg.w * 100}%`, background: seg.bg }}
                    title={`${vis(seg.text)} (${pct(seg.p, 1)})`}
                  />
                ))}
                {remW > 0.001 && (
                  <span style={{ width: `${remW * 100}%`, background: "var(--surface-2)" }} title="Other tokens" />
                )}
              </div>
              <i style={{ left: `${Math.max(0, Math.min(100, preview.u * 100))}%` }} />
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
  onNext: () => void;
  onPlay: () => void;
  onStop: () => void;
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
  onPlay,
  onStop,
}: Station8Props) {
  const tail = flow.tokens.slice(-12);
  const tailText = tail.map((t) => t.text).join("");
  const prefix = flow.tokens.length > 12 ? "…" : "";

  return (
    <section className={`flow-station${isStale ? " stale" : ""}`} data-station="8">
      <span className="flow-num">8</span>
      <div className="card">
        <div className="card-head">
          <h3>The result</h3>
          {isStale && <span className="pill warn">Out of date</span>}
        </div>
        <p className="flow-say">
          The chosen token is added to the text, and everything runs again for the next one.
          <Info term="autoregressive" />
        </p>

        {isFirstStale && (
          <div className="flow-rerun">
            <button type="button" className="btn primary" disabled={rerunning} onClick={onRerun}>
              {rerunning ? "Rerunning…" : "Rerun from here"}
            </button>
            <span className="faint">Your change hasn&apos;t been run yet. These results are from before it.</span>
          </div>
        )}

        <p className="flow-result-text">
          {prefix}
          {tailText}
          {chosen && <span className="flow-result-pick">{chosen.text}</span>}
        </p>
        <div className="row">
          <button type="button" className="btn primary" disabled={generating || playing} onClick={onNext}>
            Next token
          </button>
          <button type="button" className="btn" disabled={generating || playing} onClick={onPlay}>
            Play ▶
          </button>
          <button type="button" className="btn" disabled={!playing && !generating} onClick={onStop}>
            Stop
          </button>
          <span className="faint">
            {playing
              ? "Generating step by step…"
              : "Highlighted token is a preview — press Next token to append it."}
          </span>
        </div>
      </div>
    </section>
  );
}
