import { useCallback, useMemo, useState, type ReactNode } from "react";
import { Line } from "@react-three/drei";
import { DoubleSide } from "three";
import { percent } from "../glass/moments";
import { quotedWord } from "../glass/partShared";
import type { Guess } from "../journey/data";
import { layerName } from "../layerOrder";
import type { Walk } from "./data";
import { Slider, Switch } from "./kit";
import { fmtSigned, sharedAbsScale } from "./math";
import { Boxes, Scene, SignedSeries3D, Tag, useColors, type Box, type LegendItem, type ListRow, type V3 } from "./scene";
import "./residual.css";

export type ResidualVectorSide = {
  label: string;
  /** Averaged strip across the full hidden dimension. */
  strip: number[];
  /** Full-vector L2 norm before averaging. */
  norm: number;
  top?: Guess[];
};

export type ResidualUpdateSide = {
  label: string;
  /** Averaged strip across the full hidden dimension. */
  strip: number[];
  /** Full-vector L2 norm before averaging. */
  norm: number;
  cos?: number | null;
  angle_deg?: number | null;
};

export type ResidualAdditionProps = {
  /** Accessible 3D scene label. */
  label: string;
  before: ResidualVectorSide;
  update: ResidualUpdateSide;
  after: ResidualVectorSide;
  /** First exact [before, update, after] triples without averaging. */
  sample: [number, number, number][];
  /** Full hidden dimension (e.g. W.dim) for clear summary labels. */
  dim: number;
  /** Optional token name (e.g. W.me) used in readouts. */
  tokenName?: string;
  /** Optional message when an edit invalidates the residual sum. */
  editNote?: string;
  /** Optional controlled 0-based index into `sample`. */
  selectedSample?: number;
  onSelectSample?: (idx: number) => void;
  /** Default view: "sample" aligns 3D columns directly with exact slider entries; "strip" shows averaged full vectors. */
  defaultMode?: "sample" | "strip";
  /** Optional slot rendered below the slider (e.g. before/after guesses). */
  children?: ReactNode;
};

const shortNum = (n: number, digits = 3) => fmtSigned(n, digits);
const normFmt = (n: number) => (Number.isFinite(n) ? (Math.abs(n) >= 10 ? n.toFixed(1) : n.toFixed(2)) : "—");
const pctExact = (p: number) => {
  if (!Number.isFinite(p)) return "—";
  if (p === 1) return "100%";
  if (p === 0) return "0%";
  if (p > 0 && p < 1e-4) return "<0.01%";
  if (p < 0.01) return `${(p * 100).toFixed(2)}%`;
  return percent(p);
};

export function checkSampleEquality(sample: readonly [number, number, number][]) {
  const mismatches = sample.map(([b, u, a]) => {
    const tol = 1e-4 * Math.max(1, Math.abs(b), Math.abs(u), Math.abs(a));
    return !Number.isFinite(b) || !Number.isFinite(u) || !Number.isFinite(a) || Math.abs(b + u - a) > tol;
  });
  const maxDiff = sample.reduce((mx, [b, u, a]) => {
    const d = Math.abs(b + u - a);
    return Number.isFinite(d) ? Math.max(mx, d) : Infinity;
  }, 0);
  return {
    allMatch: mismatches.every((m) => !m),
    mismatches,
    maxDiff,
  };
}

export function formatAngleBetween(cos?: number | null, angleDeg?: number | null) {
  if (cos == null || angleDeg == null || !Number.isFinite(cos) || !Number.isFinite(angleDeg)) {
    return {
      hasAngle: false,
      label: "Angle unavailable",
      summary: "One vector is zero or angle data is missing.",
    };
  }
  const deg = angleDeg.toFixed(1);
  const cosStr = fmtSigned(cos, 3);
  const relation =
    angleDeg < 30
      ? "points mostly the same way as"
      : angleDeg < 60
        ? "points partway along"
        : angleDeg < 85
          ? "is mostly sideways, leaning slightly with"
          : angleDeg <= 95
            ? "is nearly straight sideways to"
            : angleDeg <= 120
              ? "is mostly sideways, leaning slightly against"
              : angleDeg <= 150
                ? "points partway against"
                : "points mostly opposite to";
  return {
    hasAngle: true,
    label: `${deg}° (cos ${cosStr})`,
    summary: `The update ${relation} the input notes (${deg}°, cos ${cosStr}).`,
  };
}

export function isCustomLayerOrder(layers: readonly { layer: number }[]) {
  return layers.slice(1).some((l, slot) => l.layer !== slot);
}

/**
 * Distinct, unambiguous label for any stop in `flow.layers`:
 * index 0 is always "Embedding"; index > 0 is execution slot `index - 1`.
 */
export function stopLabel(layers: readonly { layer: number }[], flowIndex: number): string {
  const nSlots = Math.max(0, layers.length - 1);
  if (flowIndex <= 0) return "Embedding";
  const slot = Math.min(flowIndex - 1, Math.max(0, nSlots - 1));
  const base = layerName(layers, slot);
  const isLast = slot === nSlots - 1;
  return `Layer ${base}${isLast ? " (last)" : ""}`;
}

export function shortStopLabel(layers: readonly { layer: number }[], flowIndex: number): string {
  const nSlots = Math.max(0, layers.length - 1);
  if (flowIndex <= 0) return "Embed";
  const slot = Math.min(flowIndex - 1, Math.max(0, nSlots - 1));
  const base = layerName(layers, slot);
  const isLast = slot === nSlots - 1;
  return `L${base}${isLast ? " (last)" : ""}`;
}

/**
 * Aligned 3D residual addition component shared by Look Back (`add`, ticket 06)
 * and Think (`fold`, ticket 07).
 *
 * Uses `SignedSeries3D` with one shared symmetric scale and zero plane, so negative
 * updates drop below zero proportionally.
 */
export function ResidualAddition({
  label,
  before,
  update,
  after,
  sample,
  dim,
  tokenName,
  editNote,
  selectedSample,
  onSelectSample,
  defaultMode = "sample",
  children,
}: ResidualAdditionProps) {
  const hasSample = sample.length > 0;
  const hasStrips = before.strip.length > 0 && update.strip.length > 0 && after.strip.length > 0;
  const [mode, setMode] = useState<"sample" | "strip">(hasSample ? defaultMode : "strip");
  const [localIdx, setLocalIdx] = useState(0);
  const effectiveMode = mode === "sample" && hasSample ? "sample" : hasStrips ? "strip" : "sample";

  const activeIdx = Math.min(Math.max(0, selectedSample ?? localIdx), Math.max(0, sample.length - 1));
  const pickSample = useCallback(
    (idx: number) => {
      const clamped = Math.min(Math.max(0, idx), Math.max(0, sample.length - 1));
      setLocalIdx(clamped);
      onSelectSample?.(clamped);
    },
    [sample.length, onSelectSample],
  );

  const check = useMemo(() => checkSampleEquality(sample), [sample]);
  const angle = useMemo(() => formatAngleBetween(update.cos, update.angle_deg), [update.cos, update.angle_deg]);

  const sampleRows = useMemo(
    () => [
      { label: before.label, values: sample.map((s) => s[0]) },
      { label: update.label, values: sample.map((s) => s[1]) },
      { label: after.label, values: sample.map((s) => s[2]) },
    ],
    [before.label, update.label, after.label, sample],
  );

  const stripRows = useMemo(
    () => [
      { label: before.label, values: before.strip },
      { label: update.label, values: update.strip },
      { label: after.label, values: after.strip },
    ],
    [before.label, update.label, after.label, before.strip, update.strip, after.strip],
  );

  const triple = hasSample ? sample[activeIdx] : null;
  const entryMismatch = hasSample ? check.mismatches[activeIdx] : false;
  const stripLen = Math.max(before.strip.length, update.strip.length, after.strip.length);
  const isStripPooled = stripLen > 0 && stripLen < dim;
  const pooledNote = isStripPooled
    ? `Each bar averages a slice of the ${dim.toLocaleString()} numbers (${stripLen} bars per row).`
    : `Showing all ${dim.toLocaleString()} numbers.`;

  return (
    <div className="w-res-add">
      <div className="w-res-chips">
        <span className="w-res-chip">{before.label}: size <b>{normFmt(before.norm)}</b></span>
        <span className="w-res-chip">{update.label}: size <b>{normFmt(update.norm)}</b></span>
        <span className="w-res-chip">{after.label}: size <b>{normFmt(after.norm)}</b></span>
        <span className={`w-res-chip${angle.hasAngle ? "" : " is-muted"}`}>
          Angle: <b>{angle.label.split(" (")[0]}</b>
        </span>
        {!check.allMatch && hasSample && (
          <span className="w-res-chip is-warn" role="status">
            Edited · sum differs by up to {fmtSigned(check.maxDiff, 4)}
          </span>
        )}
      </div>

      {hasSample && hasStrips && (
        <div className="w-res-mode">
          <Switch
            label="Residual view"
            value={effectiveMode}
            onChange={setMode}
            options={[
              { value: "sample", label: `First ${sample.length} numbers` },
              { value: "strip", label: isStripPooled ? `Averaged overview (${stripLen} bars)` : "All numbers" },
            ]}
          />
        </div>
      )}

      {effectiveMode === "sample" && hasSample ? (
        <SignedSeries3D
          label={`${label} — first ${sample.length} exact numbers`}
          rows={sampleRows}
          unit="value"
          maxCols={sample.length}
          selected={activeIdx}
          onSelect={pickSample}
          indexLabel={(col) => `#${col + 1}`}
          from={[5.2, 7.2, 6.4]}
          note={
            <>
              Exact numbers 1–{sample.length} of {dim.toLocaleString()}. Bars above zero are positive; bars below zero are negative.
              {!check.allMatch ? " Recorded After differs from Before + Update." : ""}
            </>
          }
        />
      ) : hasStrips ? (
        <SignedSeries3D
          label={`${label} — ${isStripPooled ? `${stripLen} averaged bars` : `${dim} numbers`}`}
          rows={stripRows}
          unit={isStripPooled ? "average" : "value"}
          maxCols={48}
          indexLabel={(col) => (isStripPooled ? `Group ${col + 1}` : `#${col + 1}`)}
          from={[4.2, 5.8, 9.6]}
          note={
            <>
              {pooledNote}
              {hasSample ? ` Slider below reads exact entry #${activeIdx + 1}.` : ""}
            </>
          }
        />
      ) : (
        <p className="w-note" role="status">Residual vector entries are unavailable for this run.</p>
      )}

      {triple && (
        <div className={`w-res-eq-card${entryMismatch ? " is-mismatch" : ""}`} aria-live="polite">
          <div className="w-res-eq-head">
            <span>
              Exact entry <b>#{activeIdx + 1}</b> of {dim.toLocaleString()}
              {tokenName ? ` for ${tokenName}` : ""}
            </span>
            <span className="w-note">
              {entryMismatch
                ? `Expected ${shortNum(triple[0] + triple[1], 4)} · Recorded ${shortNum(triple[2], 4)}`
                : "Before + update = after"}
            </span>
          </div>
          <div className="w-res-eq">
            <span>
              <b>{shortNum(triple[0], 3)}</b>
              <small>{before.label}</small>
            </span>
            <i aria-hidden="true">+</i>
            <span className="is-update">
              <b>{triple[1] < 0 ? `(${shortNum(triple[1], 3)})` : shortNum(triple[1], 3)}</b>
              <small>{update.label}{triple[1] < 0 ? " (down)" : triple[1] > 0 ? " (up)" : " (zero)"}</small>
            </span>
            <i aria-hidden="true">{entryMismatch ? "≠" : "≈"}</i>
            <span>
              <b>{shortNum(triple[2], 3)}</b>
              <small>{after.label}{entryMismatch ? " (recorded)" : ""}</small>
            </span>
          </div>
        </div>
      )}

      {hasSample && sample.length > 1 && (
        <Slider
          label={`Exact entry (first ${sample.length} of ${dim.toLocaleString()})`}
          min={1}
          max={sample.length}
          value={activeIdx + 1}
          format={(v) => `#${v}`}
          onChange={(v) => pickSample(v - 1)}
        />
      )}

      <p className="w-note w-res-angle-note">
        {angle.summary}
        {!check.allMatch && (
          <> <b>{editNote ?? "An edit invalidated exact addition on at least one sample entry."}</b></>
        )}
        {check.allMatch && editNote && <> {editNote}</>}
      </p>

      {children}
    </div>
  );
}

/**
 * 3D view of all head outputs laid end to end (`o.joined`) before the output table,
 * sharing one symmetric scale and zero plane.
 */
export function HeadJoin3D({
  joined,
  joinedNorms,
  parts,
  outputStrip,
  outputNorm,
  biasNorm,
  headsSumOk,
  headDim,
  dim,
  selectedHead,
  onSelectHead,
  tokenName,
}: {
  joined: number[][];
  joinedNorms: number[];
  parts: { head: number; strip: number[]; norm: number; toward: number }[] | null;
  outputStrip: number[];
  outputNorm: number;
  biasNorm: number | null;
  headsSumOk: boolean | null;
  headDim: number;
  dim: number;
  selectedHead: number;
  onSelectHead: (h: number) => void;
  tokenName: string;
}) {
  const c = useColors();
  const hasParts = Boolean(parts && parts.length === joined.length);
  const [view, setView] = useState<"joined" | "after">("joined");
  const activeView = view === "after" && hasParts ? "after" : "joined";

  const headCount = joined.length;
  const activeHead = Math.min(Math.max(0, selectedHead), Math.max(0, headCount - 1));
  const subLen = joined[0]?.length ?? 0;
  const totalSlots = headCount * subLen;
  const scale = useMemo(() => sharedAbsScale(joined), [joined]);
  const hasNonZero = useMemo(
    () => joined.some((row) => row.some((v) => Number.isFinite(v) && Math.abs(v) > 1e-12)),
    [joined],
  );

  const selectedPart = hasParts ? parts!.find((p) => p.head === activeHead) ?? parts![activeHead] : null;
  const isJoinedPooled = subLen > 0 && subLen < headDim;
  const isStripPooled = outputStrip.length > 0 && outputStrip.length < dim;

  // Build aligned pre-table head wall geometry bounded to fit any head count (1, 9, 16, 64+) without overlap.
  const { bars, plates, dividers, barHeads, headCenters } = useMemo(() => {
    const items: Box[] = [];
    const basePlates: Box[] = [];
    const lines: V3[][] = [];
    const headMap: number[] = [];
    const centers: number[] = [];

    if (headCount === 0 || subLen === 0) {
      return { bars: items, plates: basePlates, dividers: lines, barHeads: headMap, headCenters: centers };
    }

    const rawSpan = 8.4;
    const slotW = rawSpan / headCount;
    const headGap = headCount > 1 ? Math.min(0.18, slotW * 0.22) : 0;
    const headW = (rawSpan - headGap * Math.max(0, headCount - 1)) / headCount;
    const stepX = headW / subLen;
    const barW = stepX * 0.78;
    const maxBarH = 1.95;

    for (let h = 0; h < headCount; h++) {
      const startX = -rawSpan / 2 + h * (headW + headGap);
      const centerX = startX + headW / 2;
      centers.push(centerX);
      const on = h === activeHead;
      basePlates.push({
        at: [centerX, -0.02, 0],
        size: [headW, 0.04, on ? 1.05 : 0.72],
        color: on ? c.rowOn : c.rowOff,
      });
      if (h > 0) {
        const dx = startX - headGap / 2;
        lines.push([
          [dx, -0.15, -0.55],
          [dx, 0.15, 0.55],
        ]);
      }
      const row = joined[h] ?? [];
      for (let k = 0; k < row.length; k++) {
        const v = row[k];
        if (!hasNonZero || !Number.isFinite(v) || v === 0) continue;
        const bh = (v / scale) * maxBarH;
        if (Math.abs(bh) === 0) continue;
        items.push({
          at: [startX + (k + 0.5) * stepX, 0, 0],
          size: [barW, bh, on ? 0.62 : 0.44],
          color: on ? c.spark : v >= 0 ? c.blue : c.minus,
        });
        headMap.push(h);
      }
    }
    return { bars: items, plates: basePlates, dividers: lines, barHeads: headMap, headCenters: centers };
  }, [joined, headCount, subLen, activeHead, hasNonZero, scale, c]);

  const list: ListRow[] = useMemo(
    () =>
      joined.map((_, h) => {
        const p = hasParts ? parts!.find((x) => x.head === h) : undefined;
        const detail = isJoinedPooled ? `${subLen} averaged bars from ${headDim}` : `${headDim} numbers`;
        const valParts = [`before the table ${normFmt(joinedNorms[h] ?? 0)}`];
        if (p) {
          valParts.push(`after it ${normFmt(p.norm)}`);
          if (headsSumOk) valParts.push(`pushes ${p.toward >= 0 ? "+" : ""}${fmtSigned(p.toward, 3)}`);
        }
        return {
          name: `Head ${h}`,
          value: valParts.join(" · "),
          detail,
          on: h === activeHead,
        };
      }),
    [joined, joinedNorms, hasParts, parts, headsSumOk, activeHead, isJoinedPooled, subLen, headDim],
  );

  const legend: LegendItem[] = [
    ...(headCount > 1 ? [{ color: c.blue, label: "Other heads (+)" }, { color: c.minus, label: "Other heads (−)" }] : []),
    { color: c.spark, label: headCount > 1 ? `Head ${activeHead} (selected)` : `Head ${activeHead}` },
    { color: c.zero, label: "Zero", shape: "line" },
  ];

  // Post-table comparison rows for SignedSeries3D
  const afterRows = useMemo(() => {
    if (!selectedPart) return [];
    const rows = [
      { label: `Head ${activeHead}`, values: selectedPart.strip },
    ];
    // Only compute the residual strip if heads_sum is verified true (average pooling is linear).
    if (headsSumOk === true && selectedPart.strip.length === outputStrip.length) {
      const rest = outputStrip.map((v, i) => v - selectedPart.strip[i]);
      rows.push({
        label: biasNorm != null && biasNorm > 0 ? "Others + bias" : "Other heads",
        values: rest,
      });
    }
    rows.push({ label: "Full update", values: outputStrip });
    return rows;
  }, [selectedPart, activeHead, headsSumOk, outputStrip, biasNorm]);

  if (headCount === 0) {
    return <p className="w-note" role="status">Joined head output data is unavailable.</p>;
  }

  return (
    <div className="w-join3d">
      {hasParts && (
        <Switch
          label="Inspect heads"
          value={activeView}
          onChange={setView}
          options={[
            { value: "joined", label: "Before the table" },
            { value: "after", label: `After it (head ${activeHead} beside the update)` },
          ]}
        />
      )}

      {activeView === "joined" ? (
        <Scene
          label={`${headCount} head outputs laid end to end before the output table (${totalSlots} displayed bars from ${headCount * headDim} numbers)`}
          from={[0.6, 3.6, 11.2]}
          look={[0, 0.1, 0]}
          listHead={["Head", "Size"]}
          list={list}
          legend={legend}
          onSelectRow={onSelectHead}
          hint="Click a head or drag to turn"
          note={
            <>
              {hasNonZero
                ? `Shared scale: −${fmtSigned(scale, 3)} to +${fmtSigned(scale, 3)}.`
                : "All values are 0."}{" "}
              {isJoinedPooled
                ? `Each head is averaged into ${subLen} bars from ${headDim} numbers.`
                : `Each head shows all ${headDim} numbers.`}{" "}
              Zero values sit flat at zero.
            </>
          }
        >
          <Boxes items={plates} opacity={0.62} onClickIndex={(idx) => onSelectHead(idx)} />
          <mesh position={[0, 0, 0]} rotation={[-Math.PI / 2, 0, 0]} renderOrder={-1}>
            <planeGeometry args={[9.0, 1.55]} />
            <meshBasicMaterial color={c.zero} transparent opacity={0.12} depthWrite={false} side={DoubleSide} />
          </mesh>
          <Boxes
            items={bars}
            onClickIndex={(idx) => {
              const h = barHeads[idx];
              if (h !== undefined) onSelectHead(h);
            }}
          />
          {dividers.map((pts, i) => (
            <Line key={i} points={pts} color={c.zero} lineWidth={headCount > 24 ? 0.6 : 1.2} />
          ))}
          <Line points={[[-4.4, 0, -0.58], [4.4, 0, -0.58]]} color={c.zero} lineWidth={1.4} />
          <Line points={[[-4.4, 0, 0.58], [4.4, 0, 0.58]]} color={c.zero} lineWidth={1.4} />
          {headCenters[activeHead] !== undefined && (
            <Tag at={[headCenters[activeHead], 2.25, 0.25]} tone="hot">
              Head {activeHead}
            </Tag>
          )}
          <Tag at={[4.75, 0, 0]} tone="dim">0</Tag>
        </Scene>
      ) : (
        <SignedSeries3D
          label={`Head ${activeHead} contribution after the output table compared to the finished update for ${tokenName}`}
          rows={afterRows}
          unit={isStripPooled ? "average" : "value"}
          maxCols={48}
          indexLabel={(col) => (isStripPooled ? `Group ${col + 1}` : `#${col + 1}`)}
          from={[4.2, 5.8, 9.6]}
          note={
            <>
              {isStripPooled
                ? `Each row averages slices of the ${dim.toLocaleString()} numbers (${outputStrip.length} bars per row).`
                : `Showing all ${dim.toLocaleString()} numbers.`}{" "}
              The full update has size {normFmt(outputNorm)}.
              {headsSumOk === false && " After the edit the table does not give the recorded update, so the other heads are not shown."}
              {headsSumOk === true && selectedPart && ` Head ${activeHead} pushes ${selectedPart.toward >= 0 ? "+" : ""}${fmtSigned(selectedPart.toward, 3)} along the update.`}
            </>
          }
        />
      )}
    </div>
  );
}

/**
 * Shared 2D layer trend showing intermediate best guess probability (grey)
 * and final favourite probability (blue) across Embedding + all execution slots.
 * Syncs with `TowerPicture` / `TowerControls` in `the-rest` and `whole-way`,
 * and serves as the primary chart in `why-more`.
 */
export function LayerTrend2D({
  W,
  flowIndex,
  onPickFlowIndex,
  minFlowIndex = 0,
  maxFlowIndex,
  compact = false,
  showControls = false,
}: {
  W: Walk;
  /** Index in `flow.layers`: 0 = Embedding, 1..N = execution slots 0..N-1. */
  flowIndex: number;
  onPickFlowIndex: (idx: number) => void;
  minFlowIndex?: number;
  maxFlowIndex?: number;
  compact?: boolean;
  showControls?: boolean;
}) {
  const { flow } = W.j;
  const maxIdx = Math.max(0, flow.layers.length - 1);
  const lo = Math.max(0, Math.min(maxIdx, minFlowIndex));
  const hi = Math.max(lo, Math.min(maxIdx, maxFlowIndex ?? maxIdx));
  const at = Math.max(0, Math.min(maxIdx, flowIndex));
  const customOrder = isCustomLayerOrder(flow.layers);
  const winnerText = quotedWord(flow.final.winner.text);
  const winnerId = flow.final.winner.id;
  const row = flow.layers[at];
  const best = row.guess;
  const favP = row.final_p;
  const sameAsFinal = best.id === winnerId;
  const rawMax = Math.max(0, ...flow.layers.map((l) => Math.max(l.guess.p, l.final_p)));
  const hasScale = rawMax > 0;
  const scale = hasScale ? rawMax : 1;
  const lbl = (i: number) => stopLabel(flow.layers, i);
  const shortLbl = (i: number) => shortStopLabel(flow.layers, i);

  return (
    <div className={`w-trend${compact ? " is-compact" : ""}`}>
      <div className="w-trend-head">
        <span className="w-trend-title">
          {compact ? `Readout trend · ${lbl(at)}` : "If the model stopped here"}
        </span>
        {customOrder && (
          <span className="w-res-chip">Custom order · execution slots</span>
        )}
      </div>

      <div className="w-trend-readout" aria-live="polite">
        <div>
          <small>{at === 0 ? "At embedding" : `After ${lbl(at)}`}: first place</small>
          <b>{quotedWord(best.text)} · {pctExact(best.p)}</b>
        </div>
        <div className="is-fav">
          <small>Final favourite ({winnerText})</small>
          <b>{pctExact(favP)}</b>
        </div>
      </div>

      <div className="w-trend-chart" role="group" aria-label="Intermediate guess and final favourite chance at each stop">
        {flow.layers.map((l, i) => {
          const inRange = i >= lo && i <= hi;
          const active = i === at;
          const guessH = hasScale && l.guess.p > 0 ? (100 * l.guess.p) / scale : 0;
          const favH = hasScale && l.final_p > 0 ? (100 * l.final_p) / scale : 0;
          return (
            <button
              key={i}
              type="button"
              disabled={!inRange}
              className={`${active ? "is-active " : ""}${!inRange ? "is-out" : ""}`.trim()}
              aria-pressed={active}
              title={`${lbl(i)}: top ${quotedWord(l.guess.text)} ${pctExact(l.guess.p)} · ${winnerText} ${pctExact(l.final_p)}`}
              aria-label={`${lbl(i)}. First place ${quotedWord(l.guess.text)}, ${pctExact(l.guess.p)}. Chance of ${winnerText} is ${pctExact(l.final_p)}.${!inRange ? " Outside selectable range." : ""}`}
              onClick={() => onPickFlowIndex(i)}
            >
              <i className="bar-guess" style={{ height: `${guessH}%` }} />
              <i className="bar-fav" style={{ height: `${favH}%` }} />
            </button>
          );
        })}
      </div>

      <div className="w-trend-axis" aria-hidden="true">
        <span>{shortLbl(0)}</span>
        {flow.layers.length > 3 && <span>{shortLbl(Math.floor(maxIdx / 2))}</span>}
        {flow.layers.length > 1 && <span>{shortLbl(maxIdx)}</span>}
      </div>

      <ul className="w-trend-legend" aria-label="Trend chart key">
        <li><i className="is-guess" aria-hidden="true" />Top guess if stopped here</li>
        <li><i className="is-fav" aria-hidden="true" />Final favourite ({winnerText})</li>
        {lo > 0 && <li><i className="is-out" aria-hidden="true" />Outside current range</li>}
      </ul>

      {!compact && <LayerTrendExplain W={W} flowIndex={at} />}

      {showControls && lo < hi && (
        <LayerTrendControls W={W} flowIndex={at} onPickFlowIndex={onPickFlowIndex} minFlowIndex={lo} maxFlowIndex={hi} />
      )}
    </div>
  );
}

/** What the chosen stop means, and the scale of the bars. Compact charts put it in a fold. */
export function LayerTrendExplain({ W, flowIndex }: { W: Walk; flowIndex: number }) {
  const { flow } = W.j;
  const maxIdx = Math.max(0, flow.layers.length - 1), at = Math.max(0, Math.min(maxIdx, flowIndex));
  const { guess: best, final_p: favP } = flow.layers[at];
  const winnerText = quotedWord(flow.final.winner.text);
  const rawMax = Math.max(0, ...flow.layers.map((l) => Math.max(l.guess.p, l.final_p)));
  return (
    <p className="w-note w-trend-explain">
      {at === maxIdx ? (
        <>This is the final stop ({stopLabel(flow.layers, at)}). The readout here matches the model’s actual prediction, {winnerText} ({pctExact(favP)}).</>
      ) : best.id === flow.final.winner.id ? (
        <>{winnerText} is already in first place at {stopLabel(flow.layers, at)} ({pctExact(favP)}), though later layers still adjust the notes before the real finish.</>
      ) : (
        <>Intermediate guess ({quotedWord(best.text)}) differs from the final winner ({winnerText}): reading notes early applies the final output head before the remaining layers run.</>
      )}{" "}
      {rawMax > 0 ? `Bar height runs linearly from 0% to ${pctExact(rawMax)}.` : "All recorded chances are 0%."}
    </p>
  );
}

/** Slider and step buttons synced with `LayerTrend2D`, kept separate so steps can fold them away. */
export function LayerTrendControls({
  W,
  flowIndex,
  onPickFlowIndex,
  minFlowIndex = 0,
  maxFlowIndex,
}: {
  W: Walk;
  flowIndex: number;
  onPickFlowIndex: (idx: number) => void;
  minFlowIndex?: number;
  maxFlowIndex?: number;
}) {
  const { flow } = W.j;
  const maxIdx = Math.max(0, flow.layers.length - 1);
  const lo = Math.max(0, Math.min(maxIdx, minFlowIndex));
  const hi = Math.max(lo, Math.min(maxIdx, maxFlowIndex ?? maxIdx));
  const at = Math.max(lo, Math.min(hi, flowIndex));
  const customOrder = isCustomLayerOrder(flow.layers);
  const lbl = (i: number) => stopLabel(flow.layers, i);
  const shortLbl = (i: number) => shortStopLabel(flow.layers, i);
  if (lo >= hi) return null;
  return (
    <div className="w-trend-controls">
      <Slider
        label={customOrder ? "Execution stop" : "Read the notes at"}
        value={at}
        min={lo}
        max={hi}
        format={lbl}
        onChange={onPickFlowIndex}
      />
      <div className="w-step-btns" role="group" aria-label="Step through stops">
        <button type="button" className="w-quiet" disabled={at <= lo} onClick={() => onPickFlowIndex(lo)}>
          ⏮ {lo === 0 ? "Embedding" : shortLbl(lo)}
        </button>
        <button type="button" className="w-quiet" disabled={at <= lo} onClick={() => onPickFlowIndex(at - 1)}>
          ← Back
        </button>
        <button type="button" className="w-quiet" disabled={at >= hi} onClick={() => onPickFlowIndex(at + 1)}>
          Next →
        </button>
        <button type="button" className="w-quiet" disabled={at >= hi} onClick={() => onPickFlowIndex(hi)}>
          Last ⏭
        </button>
      </div>
    </div>
  );
}
