import React, { useRef } from "react";
import type { FlowLayer } from "../../samplerPreview";
import { useJourney } from "../../journey/data";
import { layerName } from "../../layerOrder";
import { percent } from "../moments";
import { readableToken } from "./tokens";

const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const clamp01 = (v: number) => Math.max(0, Math.min(1, finite(v) ? v : 0));

function guessRuns(layers: readonly FlowLayer[]) {
  const runs: { guess: FlowLayer["guess"]; from: number; to: number; labels: number[]; names: string[] }[] = [];
  layers.slice(1).forEach((row, n) => {
    const i = n + 1, g = row.guess;
    if (!g) return;
    const last = runs[runs.length - 1];
    if (last && last.guess.id === g.id && last.guess.text === g.text) {
      last.to = i;
      last.labels.push(row.layer);
      last.names.push(layerName(layers, i - 1));
    } else runs.push({ guess: g, from: i, to: i, labels: [row.layer], names: [layerName(layers, i - 1)] });
  });
  return runs.map((r) => {
    const ordinary = r.labels.every((n, k) => k === 0 || n === r.labels[k - 1] + 1);
    const label = r.labels.length === 1
      ? `Layer ${r.names[0]}`
      : ordinary && r.names.join(",") === r.labels.join(",")
        ? `Layers ${r.labels[0]} to ${r.labels.at(-1)}`
        : `Layers ${r.names.join(", ")}`;
    return { ...r, label };
  });
}

/** How the final favourite's chance grows through the layers, and where the best guess changed. */
export function GuessGrowth({ currentSlot = null, onPickLayer }: { currentSlot?: number | null; onPickLayer?: (slot: number | null) => void }) {
  const j = useJourney();
  const chart = useRef<HTMLDivElement>(null);
  const layers = j.flow.layers;
  const winner = j.flow.final?.winner ?? j.flow.top?.[0] ?? layers.at(-1)?.guess;
  if (!layers.length || !winner) return null;
  const currentRow = currentSlot !== null ? Math.max(0, Math.min(layers.length - 1, currentSlot + 1)) : layers.length - 1;
  const currentLayer = layers[currentRow];
  const winnerName = readableToken(winner.text);
  const rowText = (idx: number) => idx === 0 ? "Before layer 0" : `Layer ${layerName(layers, idx - 1)}`;
  const pick = (idx: number) => {
    const row = Math.max(0, Math.min(layers.length - 1, idx));
    onPickLayer?.(row === 0 ? null : row - 1);
  };
  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    let next = currentRow;
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") next--;
    else if (e.key === "ArrowRight" || e.key === "ArrowUp") next++;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = layers.length - 1;
    else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(currentRow); return; }
    else return;
    e.preventDefault();
    next = Math.max(0, Math.min(layers.length - 1, next));
    if (next !== currentRow) pick(next);
  };
  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    chart.current?.focus();
    pick(Math.floor(clamp01((e.clientX - rect.left) / rect.width) * layers.length));
  };
  const runs = guessRuns(layers);
  const valueNow = finite(currentLayer?.final_p) ? percent(currentLayer.final_p) : "–";

  return (
    <section className="gd-layer-section gd-growth">
      <h3>How the guess grew</h3>
      <p className="gd-note gd-growth-cap">
        Chance of {winnerName} if the model had to answer at each point · <b>{rowText(currentRow)}: {valueNow}</b>
      </p>
      <div
        ref={chart}
        className="gd-growth-plot"
        role="slider"
        tabIndex={0}
        aria-label={`How the guess grew: chance of ${winnerName} across layers`}
        aria-orientation="horizontal"
        aria-valuemin={0}
        aria-valuemax={Math.max(0, layers.length - 1)}
        aria-valuenow={currentRow}
        aria-valuetext={`${rowText(currentRow)}: ${valueNow} chance of ${winnerName}`}
        onKeyDown={onKeyDown}
        onPointerDown={onPointerDown}
      >
        <div className="gd-growth-bars" aria-hidden="true">
          {layers.map((l, idx) => {
            const p = clamp01(l.final_p);
            return (
              <i
                key={`${l.name}-${idx}`}
                className={`gd-growth-bar${idx === currentRow ? " on" : ""}`}
                style={{ height: p > 0 ? `max(3px, ${(p * 100).toFixed(2)}%)` : "0px" }}
              />
            );
          })}
        </div>
      </div>
      {runs.length > 0 && (
        <div className="gd-growth-changes">
          <h4>Where the best guess changed</h4>
          <div className="gd-growth-runs" role="list" aria-label="Where the best guess changed">
            {runs.map((r) => (
              <span key={`${r.from}-${r.guess.id}`} role="listitem"><b>{r.label}:</b> {readableToken(r.guess.text)}</span>
            ))}
          </div>
        </div>
      )}
      {j.flow.fresh && (
        <p className="gd-note">The layers come from a new run from scratch; the answer used saved work, so the two can differ.</p>
      )}
    </section>
  );
}
