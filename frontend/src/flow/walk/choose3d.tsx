import { useMemo, useState } from "react";
import { Line } from "@react-three/drei";
import { DoubleSide } from "three";
import { candidateOf, lineOf, standing, type Slice } from "../glass/out";
import { nameOf } from "../glass/outShared";
import { cleanWord } from "../glass/partShared";
import { chance, type SamplerPreview, type SamplerStage } from "../samplerPreview";
import type { Walk } from "./data";
import { alignCandidatesAcrossStages, fmtSigned, sharedAbsScale } from "./math";
import { Boxes, Dot, Scene, SignedSeries3D, Tag, useColors, type Box, type LegendItem, type ListRow, type V3 } from "./scene";

const REORDER_STAGES = new Set(["bias", "repetition", "frequency", "no_repeat_ngram", "typical", "xtc"]);

const oddsFmt = (p: number) => (p > 0 && p < 0.00001 ? "<0.001%" : p < 1 && p > 0.99949 ? ">99.9%" : chance(p));

const tagWord = (text: string) => {
  const c = cleanWord(text).trim();
  if (c) return Array.from(c).length > 10 ? Array.from(c).slice(0, 9).join("") + "…" : c;
  return nameOf(text);
};

/* ------------------------------------------------------------------ compare: aligned 3D dot product */

export function CompareScore3D({
  wordText,
  wordId,
  dim,
  scale,
  bias,
  sum,
  logit,
  matches,
  vectors,
}: {
  wordText: string;
  wordId: number;
  dim: number;
  scale: number;
  bias: number | null;
  sum: number;
  logit: number;
  matches: boolean;
  vectors: { list: number[]; row: number[]; products: number[] };
}) {
  const rows = useMemo(
    () => [
      { label: "Notes", values: vectors.list },
      { label: "Row", values: vectors.row },
      { label: "Products", values: vectors.products },
    ],
    [vectors.list, vectors.row, vectors.products],
  );
  const grouped = vectors.list.length > 24;
  return (
    <div className="wc-3d-wrap">
      <SignedSeries3D
        label={`Aligned final notes, output row, and products for ${nameOf(wordText)} (ID ${wordId})`}
        rows={rows}
        unit={scale !== 1 ? "coeff / scaled" : "coeff / prod"}
        maxCols={24}
        from={[3.8, 4.7, 11.4]}
        note={
          <>
            {grouped
              ? `Across all ${dim.toLocaleString()} entries, each slot averages a contiguous range — so avg(Notes) × avg(Row) need not equal avg(Products). `
              : `All ${dim.toLocaleString()} entries shown directly. `}
            {scale !== 1 && `Each product is multiplied by scale ${fmtSigned(scale, 4)}. `}
            {bias !== null && `Bias (${fmtSigned(bias, 4)}) is added after summing products. `}
            {!matches
              ? `Mismatch: sum is ${fmtSigned(sum, 4)}, live score is ${fmtSigned(logit, 4)}.`
              : "Exact single-index pairs with the biggest effect are listed below."}
          </>
        }
      />
    </div>
  );
}

/* ------------------------------------------------------------------ chances: score vs probability */

export function ScoreVsChance3D({ W }: { W: Walk }) {
  const c = useColors();
  const { flow } = W.j;
  const shown = useMemo(() => flow.top.slice(0, 6), [flow.top]);
  const [inspectIdx, setInspectIdx] = useState(0);

  const rest = useMemo(() => Math.max(0, 1 - shown.reduce((sum, r) => sum + r.p, 0)), [shown]);
  const others = Math.max(0, W.vocab - shown.length);
  const hasOther = others > 0 && rest > 0;
  const colCount = shown.length + (hasOther ? 1 : 0);
  const safeIdx = colCount > 0 ? Math.min(Math.max(0, inspectIdx), colCount - 1) : 0;

  const scoreScale = useMemo(() => sharedAbsScale([shown.map((r) => r.logit)]), [shown]);
  const span = Math.min(8.2, Math.max(4.4, colCount * 1.15));
  const stepX = colCount > 1 ? span / colCount : 1.4;
  const xAt = (k: number) => (k - (colCount - 1) / 2) * stepX;
  const zScore = -1.25;
  const zProb = 1.15;
  const maxScoreH = 1.65;
  const maxProbH = 2.2;

  const { boxes, plates, boxCols } = useMemo(() => {
    const items: Box[] = [];
    const base: Box[] = [
      { at: [0, -0.02, zScore], size: [span + 0.5, 0.04, 1.0], color: c.rowOff },
      { at: [0, -0.02, zProb], size: [span + 0.5, 0.04, 1.0], color: c.rowOff },
      {
        at: [xAt(safeIdx), -0.03, (zScore + zProb) / 2],
        size: [Math.max(0.4, stepX * 0.9), 0.02, zProb - zScore + 1.08],
        color: c.rowOn,
      },
    ];
    const map: number[] = [];

    shown.forEach((r, k) => {
      const on = k === safeIdx;
      const sh = (r.logit / scoreScale) * maxScoreH;
      if (Number.isFinite(r.logit) && r.logit !== 0 && Number.isFinite(sh) && sh !== 0) {
        items.push({
          at: [xAt(k), 0, zScore],
          size: [Math.min(0.66, stepX * 0.66), sh, on ? 0.52 : 0.4],
          color: on ? (r.logit >= 0 ? c.spark : c.sparkDeep) : r.logit >= 0 ? c.blue : c.minus,
        });
        map.push(k);
      }

      const ph = r.p * maxProbH;
      if (Number.isFinite(r.p) && r.p > 0 && Number.isFinite(ph) && ph > 0) {
        items.push({
          at: [xAt(k), 0, zProb],
          size: [Math.min(0.66, stepX * 0.66), ph, on ? 0.52 : 0.4],
          color: on ? c.spark : c.blue,
        });
        map.push(k);
      }
    });

    if (hasOther) {
      const k = shown.length;
      const on = k === safeIdx;
      const ph = rest * maxProbH;
      if (Number.isFinite(rest) && rest > 0 && Number.isFinite(ph) && ph > 0) {
        items.push({
          at: [xAt(k), 0, zProb],
          size: [Math.min(0.66, stepX * 0.66), ph, on ? 0.52 : 0.4],
          color: on ? c.spark : c.calm,
        });
        map.push(k);
      }
    }

    return { boxes: items, plates: base, boxCols: map };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shown, hasOther, rest, safeIdx, scoreScale, span, stepX, c]);

  if (!shown.length) return null;

  const isOther = safeIdx >= shown.length;
  const activeName = isOther ? `Other ${others.toLocaleString()} pieces` : nameOf(shown[safeIdx].text);
  const activeProb = isOther ? oddsFmt(rest) : oddsFmt(shown[safeIdx].p);

  const legend: LegendItem[] = [
    { color: c.blue, label: "Positive score / chance" },
    { color: c.minus, label: "Negative score (below 0)" },
    { color: c.spark, label: `Inspected (${activeName})` },
    { color: c.zero, label: "0 baseline & 100% ceiling", shape: "line" },
  ];

  const list: ListRow[] = [
    ...shown.map((r, k) => ({
      name: `${nameOf(r.text)} (ID ${r.id.toLocaleString()})`,
      value: `score ${fmtSigned(r.logit, 3)} · chance ${oddsFmt(r.p)}`,
      on: k === safeIdx,
      detail: k === 0 ? "Highest score" : undefined,
    })),
    ...(hasOther
      ? [
          {
            name: `Other ${others.toLocaleString()} pieces`,
            value: `no single score · chance ${oddsFmt(rest)}`,
            on: safeIdx === shown.length,
            detail: "Combined remaining probability; no single score",
          },
        ]
      : []),
  ];

  const pickFromPointX = (x: number) => {
    const col = Math.round(x / stepX + (colCount - 1) / 2);
    if (col >= 0 && col < colCount) setInspectIdx(col);
  };

  return (
    <div className="wc-3d-wrap">
      <Scene
        label="Raw scores (signed logits) compared with probabilities (0 to 100%)"
        from={[3.6, 4.4, 11.4]}
        look={[-0.4, 0.35, 0]}
        listHead={["Candidate", "Score (logit) · Chance (%)"]}
        list={list}
        legend={legend}
        onSelectRow={(idx) => setInspectIdx(idx)}
        hint="Click a bar or drag to turn"
        note={`Two separate scales on purpose. Back lane: raw scores (logits) can be negative or huge, shown on −${fmtSigned(scoreScale, 2)} to +${fmtSigned(scoreScale, 2)} around 0. Front lane: probabilities live on a fixed 0%–100% scale and add up to 100% across all ${W.vocab.toLocaleString()} pieces. Zero sits flat. Small values make short bars.`}
      >
        <Boxes items={plates} opacity={0.5} />
        <mesh
          position={[0, 0, zScore]}
          rotation={[-Math.PI / 2, 0, 0]}
          renderOrder={-1}
          onClick={(e) => {
            if (e.delta >= 5) return;
            e.stopPropagation();
            pickFromPointX(e.point.x);
          }}
        >
          <planeGeometry args={[span + 0.6, 1.08]} />
          <meshBasicMaterial color={c.zero} transparent opacity={0.14} depthWrite={false} side={DoubleSide} />
        </mesh>
        <mesh
          position={[0, 0, zProb]}
          rotation={[-Math.PI / 2, 0, 0]}
          renderOrder={-1}
          onClick={(e) => {
            if (e.delta >= 5) return;
            e.stopPropagation();
            pickFromPointX(e.point.x);
          }}
        >
          <planeGeometry args={[span + 0.6, 1.08]} />
          <meshBasicMaterial color={c.zero} transparent opacity={0.05} depthWrite={false} side={DoubleSide} />
        </mesh>
        <Line
          points={[
            [-span / 2 - 0.3, 0, zScore + 0.54],
            [span / 2 + 0.3, 0, zScore + 0.54],
          ]}
          color={c.zero}
          lineWidth={1.5}
        />
        <Line
          points={[
            [-span / 2 - 0.3, 0, zProb + 0.54],
            [span / 2 + 0.3, 0, zProb + 0.54],
          ]}
          color={c.zero}
          lineWidth={1.5}
        />
        <Line
          points={[
            [-span / 2 - 0.3, maxProbH, zProb],
            [span / 2 + 0.3, maxProbH, zProb],
          ]}
          color={c.zero}
          lineWidth={1.2}
          dashed
        />
        <Boxes
          items={boxes}
          onClickIndex={(instIdx) => {
            const col = boxCols[instIdx];
            if (col !== undefined) setInspectIdx(col);
          }}
        />
        <Tag
          at={[-span / 2 - 0.85, 0.14, zScore]}
          anchor={[-span / 2 - 0.25, 0.04, zScore]}
          swatch={c.minus}
          leaderColor={c.minus}
          leader
          group="chance-lanes"
        >
          Score (logit)
        </Tag>
        <Tag
          at={[-span / 2 - 0.85, 0.14, zProb]}
          anchor={[-span / 2 - 0.25, 0.04, zProb]}
          swatch={c.blue}
          leaderColor={c.blue}
          leader
          group="chance-lanes"
        >
          Chance (%)
        </Tag>
        <Tag at={[span / 2 + 0.55, 0, zScore]} tone="dim">0</Tag>
        <Tag at={[span / 2 + 0.65, maxProbH, zProb]} tone="dim">100%</Tag>
        <Tag
          at={[
            xAt(safeIdx),
            Math.max(
              isOther ? rest * maxProbH : shown[safeIdx].p * maxProbH,
              0.35,
            ) + 0.35,
            zProb,
          ]}
          tone="hot"
        >
          {isOther ? "Other" : tagWord(shown[safeIdx].text)}
        </Tag>
        {hasOther && (
          <Tag at={[xAt(shown.length), 0.14, zScore]} tone="dim">—</Tag>
        )}
      </Scene>
      <div className="w-signed-inspect" role="group" aria-label="Inspect candidate score and chance">
        <button
          type="button"
          className="w-quiet"
          disabled={safeIdx <= 0}
          aria-label="Previous candidate"
          onClick={() => setInspectIdx(Math.max(0, safeIdx - 1))}
        >
          ‹
        </button>
        <span aria-live="polite">
          {isOther ? (
            <>
              <b>{activeName}</b>: no single score · chance <b>{activeProb}</b>
            </>
          ) : (
            <>
              <b>{activeName}</b>: score {fmtSigned(shown[safeIdx].logit, 3)} · chance <b>{activeProb}</b>
            </>
          )}
        </span>
        <button
          type="button"
          className="w-quiet"
          disabled={safeIdx >= colCount - 1}
          aria-label="Next candidate"
          onClick={() => setInspectIdx(Math.min(colCount - 1, safeIdx + 1))}
        >
          ›
        </button>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ settings: saved sampling stages in depth */

export type LabeledStage = SamplerStage & { label: string };

type CellStatus =
  | { kind: "prob"; p: number }
  | { kind: "unknown" }
  | { kind: "uncertain" }
  | { kind: "removed" };

export function SamplingStages3D({
  W,
  stageList,
}: {
  W: Walk;
  stageList: LabeledStage[];
}) {
  const c = useColors();
  const { preview, flow } = W.j;

  const pinIds = useMemo(() => {
    const ids: number[] = [];
    if (preview.chosen?.id != null) ids.push(preview.chosen.id);
    if (W.j.word != null) ids.push(W.j.word);
    if (flow.top[0]?.id != null) ids.push(flow.top[0].id);
    return ids;
  }, [preview.chosen?.id, W.j.word, flow.top]);

  const aligned = useMemo(
    () => alignCandidatesAcrossStages(stageList, 7, pinIds),
    [stageList, pinIds],
  );

  const hasReorder = useMemo(
    () => stageList.some((s) => REORDER_STAGES.has(s.stage)),
    [stageList],
  );

  const matrix = useMemo<CellStatus[][]>(() => {
    return stageList.map((st) =>
      aligned.candidates.map((cand) => {
        if (st.uncertain) return { kind: "uncertain" };
        const candMeta = candidateOf(flow, cand.id);
        const rank = hasReorder ? null : (candMeta?.rank ?? null);
        const status = standing(st, cand.id, rank);
        if (typeof status === "number") return { kind: "prob", p: status };
        if (status === "uncertain") return { kind: "uncertain" };
        if (status === "removed") return { kind: "removed" };
        return { kind: "unknown" };
      }),
    );
  }, [stageList, aligned.candidates, flow, hasReorder]);

  const defaultId = useMemo(() => {
    const preferred = [preview.chosen?.id, W.j.word, flow.top[0]?.id].find(
      (id): id is number => id != null && aligned.candidates.some((cand) => cand.id === id),
    );
    return preferred ?? aligned.candidates[0]?.id ?? null;
  }, [preview.chosen?.id, W.j.word, flow.top, aligned.candidates]);

  const [pickedId, setPickedId] = useState<number | null>(null);
  const tracedId =
    pickedId !== null && aligned.candidates.some((cand) => cand.id === pickedId)
      ? pickedId
      : defaultId;
  const tracedCol = aligned.candidates.findIndex((cand) => cand.id === tracedId);

  const maxKnownP = useMemo(
    () =>
      Math.max(
        0.1,
        ...matrix.flatMap((row) => row.map((cell) => (cell.kind === "prob" ? cell.p : 0))),
      ),
    [matrix],
  );
  const probScale = maxKnownP > 0.72 ? 1 : Math.min(1, Math.ceil(maxKnownP * 10) / 10);
  const cols = aligned.candidates.length;
  const depth = stageList.length;
  const spanX = Math.min(8.2, Math.max(4.6, cols * 1.15));
  const stepX = cols > 1 ? spanX / cols : 1.3;
  const stepZ = depth > 1 ? Math.min(1.6, 6.4 / (depth - 1)) : 1.2;
  const xAt = (k: number) => (k - (cols - 1) / 2) * stepX;
  const zAt = (r: number) => (r - (depth - 1) / 2) * stepZ;
  const maxH = 2.25;
  const heightOf = (p: number) => (p / probScale) * maxH;

  const { solidBoxes, ghostBoxes, removedMarks, boxCandCols, traceRuns } = useMemo(() => {
    const solid: Box[] = [];
    const ghost: Box[] = [];
    const removed: { key: string; a: [V3, V3]; b: [V3, V3] }[] = [];
    const solidCols: number[] = [];

    matrix.forEach((row, r) => {
      const z = zAt(r);
      const isFinal = r === depth - 1;
      row.forEach((cell, k) => {
        const isTraced = k === tracedCol;
        const w = Math.min(0.62, stepX * 0.66);
        const d = isTraced ? 0.5 : 0.36;
        if (cell.kind === "prob") {
          const h = heightOf(cell.p);
          if (Number.isFinite(cell.p) && cell.p > 0 && Number.isFinite(h) && h > 0) {
            solid.push({
              at: [xAt(k), 0, z],
              size: [w, h, d],
              color: isTraced ? c.spark : isFinal ? c.blue : c.calm,
            });
            solidCols.push(k);
          }
        } else if (cell.kind === "removed") {
          const rx = w * 0.28;
          const rz = d * 0.34;
          const cx = xAt(k);
          removed.push({
            key: `${r}-${k}`,
            a: [[cx - rx, 0.012, z - rz], [cx + rx, 0.012, z + rz]],
            b: [[cx - rx, 0.012, z + rz], [cx + rx, 0.012, z - rz]],
          });
        } else {
          ghost.push({
            at: [xAt(k), 0.04, z],
            size: [w * 0.85, cell.kind === "uncertain" ? 0.14 : 0.11, d * 0.78],
            color: isTraced ? c.spark : c.glass,
          });
        }
      });
    });

    // Break trace line across unknown/uncertain/removed stages so we never interpolate through missing data
    const runs: V3[][] = [];
    if (tracedCol >= 0) {
      let cur: V3[] = [];
      matrix.forEach((row, r) => {
        const cell = row[tracedCol];
        if (cell.kind === "prob") {
          cur.push([xAt(tracedCol), Math.max(0, heightOf(cell.p)), zAt(r)]);
        } else {
          if (cur.length >= 2) runs.push(cur);
          cur = [];
        }
      });
      if (cur.length >= 2) runs.push(cur);
    }

    return { solidBoxes: solid, ghostBoxes: ghost, removedMarks: removed, boxCandCols: solidCols, traceRuns: runs };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [matrix, depth, tracedCol, stepX, stepZ, probScale, c]);

  if (!stageList.length || !aligned.candidates.length) {
    return (
      <div className="wc-stage-empty" role="status">
        <p className="w-note">
          {preview.greedy
            ? "Greedy mode skips filtering stages and picks the highest score."
            : stageList.some((s) => s.uncertain)
              ? "Sampling stage chances are uncertain until the server saves this setting."
              : "No stage-by-stage candidate probabilities are available for this preview."}
        </p>
      </div>
    );
  }

  const stagePlates: Box[] = stageList.map((_, r) => ({
    at: [0, -0.02, zAt(r)],
    size: [spanX + 0.45, 0.035, 0.78],
    color: r === depth - 1 ? c.pale : c.rowOff,
  }));

  const tracedCand = tracedCol >= 0 ? aligned.candidates[tracedCol] : null;
  const formatCell = (cell: CellStatus) =>
    cell.kind === "prob"
      ? oddsFmt(cell.p)
      : cell.kind === "uncertain"
        ? "uncertain"
        : cell.kind === "removed"
          ? "removed"
          : "not in top list";

  const hasUnknown = matrix.some((row) => row.some((cell) => cell.kind === "unknown"));
  const hasUncertain = stageList.some((s) => s.uncertain);
  const hasRemoved = matrix.some((row) => row.some((cell) => cell.kind === "removed"));

  const legend: LegendItem[] = [
    { color: c.spark, label: tracedCand ? `Traced: ${nameOf(tracedCand.text)}` : "Traced candidate" },
    { color: c.blue, label: "Final stage chance" },
    { color: c.calm, label: "Earlier stage chance" },
    ...(hasUnknown || hasUncertain
      ? [{ color: c.glass, label: hasUncertain ? "Unknown / uncertain (not 0)" : "Not in partial top list (not 0)", shape: "hollow" as const }]
      : []),
    ...(hasRemoved ? [{ color: c.zero, label: "Confirmed removed (×)", shape: "line" as const }] : []),
  ];

  const list: ListRow[] = aligned.candidates.map((cand, k) => ({
    name: `${nameOf(cand.text)} (ID ${cand.id.toLocaleString()})`,
    value: stageList.map((st, r) => `${st.label}: ${formatCell(matrix[r][k])}`).join(" · "),
    on: k === tracedCol,
    detail: preview.chosen?.id === cand.id ? "Currently chosen" : undefined,
  }));

  const traceDots =
    tracedCol >= 0
      ? matrix.flatMap((row, r) => {
          const cell = row[tracedCol];
          return cell.kind === "prob"
            ? [{ r, at: [xAt(tracedCol), Math.max(0, heightOf(cell.p)), zAt(r)] as V3 }]
            : [];
        })
      : [];

  const pickFromPointX = (x: number) => {
    const col = Math.round(x / stepX + (cols - 1) / 2);
    const cand = aligned.candidates[col];
    if (cand) setPickedId(cand.id);
  };

  return (
    <div className="wc-3d-wrap">
      <div className="wc-stage-pills" role="list" aria-label="Remaining candidates at each sampling stage">
        {stageList.map((st, r) => (
          <span key={`${st.stage}-${r}`} role="listitem" className={st.uncertain ? "wc-pill warn" : r === depth - 1 ? "wc-pill on" : "wc-pill"}>
            <b>{st.label}</b> · {st.alive.toLocaleString()} left
            {st.uncertain ? " (uncertain)" : ""}
          </span>
        ))}
      </div>

      <Scene
        label="Candidate probabilities traced across saved sampling stages in depth"
        from={[4.0, 5.2, Math.max(11.6, depth * 2.15)]}
        look={[-0.55, 0.42, 0]}
        listHead={["Candidate", "Chance by stage"]}
        list={list}
        legend={legend}
        onSelectRow={(idx) => {
          const cand = aligned.candidates[idx];
          if (cand) setPickedId(cand.id);
        }}
        hint="Click a bar or candidate pill to trace"
        note={
          <>
            Each candidate ID stays in one column from back ({stageList[0].label}) to front ({stageList[depth - 1].label}).{" "}
            Shared probability scale: 0% to {oddsFmt(probScale)}. Zero sits flat. Small chances make short bars.{" "}
            {aligned.omittedCount > 0 && `${aligned.omittedCount.toLocaleString()} other saved-list candidates omitted. `}
            {hasUnknown && "Absence from a partial top list is shown as a low hollow pad, never 0% or removed. "}
            {hasUncertain && "Stages missing tail bins are marked uncertain. "}
            {hasRemoved && "Confirmed removals are marked with a flat × on the floor. "}
            {preview.usingServer ? "Values come from the server snapshot." : "Approximate local estimate until saved."}
          </>
        }
      >
        <Boxes items={stagePlates} opacity={0.48} />
        <mesh
          position={[0, 0.002, 0]}
          rotation={[-Math.PI / 2, 0, 0]}
          renderOrder={-1}
          onClick={(e) => {
            if (e.delta >= 5) return;
            e.stopPropagation();
            pickFromPointX(e.point.x);
          }}
        >
          <planeGeometry args={[spanX + 0.45, Math.max(1.2, (depth - 1) * stepZ + 1.0)]} />
          <meshBasicMaterial transparent opacity={0} depthWrite={false} side={DoubleSide} />
        </mesh>
        {tracedCol >= 0 && (
          <Boxes
            items={[
              {
                at: [xAt(tracedCol), -0.025, 0],
                size: [Math.max(0.45, stepX * 0.9), 0.02, Math.max(1.2, (depth - 1) * stepZ + 1.0)],
                color: c.rowOn,
              },
            ]}
            opacity={0.85}
          />
        )}
        <Boxes
          items={solidBoxes}
          onClickIndex={(instIdx) => {
            const col = boxCandCols[instIdx];
            const cand = col !== undefined ? aligned.candidates[col] : undefined;
            if (cand) setPickedId(cand.id);
          }}
        />
        {removedMarks.map((m) => (
          <group key={m.key}>
            <Line points={m.a} color={c.zero} lineWidth={1.8} />
            <Line points={m.b} color={c.zero} lineWidth={1.8} />
          </group>
        ))}
        {ghostBoxes.length > 0 && <Boxes items={ghostBoxes} opacity={0.34} />}
        {traceRuns.map((pts, i) => (
          <Line key={i} points={pts} color={c.spark} lineWidth={2.4} />
        ))}
        {traceDots.map(({ r, at }) => (
          <Dot key={r} at={at} r={0.075} color={c.sparkDeep} />
        ))}
        {stageList.map((st, r) => {
          const isFinal = r === depth - 1;
          const swatch = st.uncertain ? c.glass : isFinal ? c.blue : c.calm;
          const lineCol = st.uncertain ? c.zero : isFinal ? c.blue : c.calm;
          return (
            <Tag
              key={`${st.stage}-${r}`}
              at={[-spanX / 2 - 0.85, 0.12, zAt(r)]}
              anchor={[-spanX / 2 - 0.225, 0.02, zAt(r)]}
              swatch={swatch}
              leaderColor={lineCol}
              leader
              group="sampling-stages"
              tone={st.uncertain ? "dim" : ""}
            >
              {`${st.label} · ${st.alive.toLocaleString()}`}
            </Tag>
          );
        })}
        {aligned.candidates.map((cand, k) => (
          <Tag
            key={cand.id}
            at={[xAt(k), -0.25, zAt(depth - 1) + 0.65]}
            tone={k === tracedCol ? "hot" : ""}
          >
            {`${tagWord(cand.text)} #${cand.id}`}
          </Tag>
        ))}
        <Tag at={[spanX / 2 + 0.65, maxH, zAt(0)]} tone="dim">{oddsFmt(probScale)}</Tag>
      </Scene>

      <div className="wc-trace-bar" role="group" aria-label="Trace one candidate across sampling stages">
        <div className="wc-trace-pills">
          {aligned.candidates.map((cand) => {
            const on = cand.id === tracedId;
            return (
              <button
                key={cand.id}
                type="button"
                className={on ? "w-quiet on" : "w-quiet"}
                aria-pressed={on}
                onClick={() => setPickedId(cand.id)}
              >
                {nameOf(cand.text)} <small>#{cand.id}</small>
              </button>
            );
          })}
        </div>
        {tracedCand && tracedCol >= 0 && (
          <p className="w-note wc-trace-readout" aria-live="polite">
            <b>{nameOf(tracedCand.text)}</b> (#{tracedCand.id.toLocaleString()}):{" "}
            {stageList.map((st, r) => `${st.label} ${formatCell(matrix[r][tracedCol])}`).join(" → ")}
          </p>
        )}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ draw: flat cumulative interval */

const SLICE_PALETTE_LIGHT = ["#5b86c5", "#86a7d9", "#a3bcdb", "#b8cde5", "#c8d7ea"];
const SLICE_PALETTE_DARK = ["#3c67a8", "#4d78ba", "#5c84c2", "#6990c9", "#789bd0"];

export function DrawInterval3D({
  preview,
  before,
  slices,
  u,
  cut,
  chosenId,
  chosenText,
  would,
}: {
  preview: SamplerPreview;
  before: Slice[];
  slices: Slice[];
  u: number | null;
  cut: boolean;
  chosenId: number | undefined;
  chosenText: string;
  would: Slice | undefined;
}) {
  const c = useColors();
  const isDark = c.ink === "#f5f5f7";
  const ramp = isDark ? SLICE_PALETTE_DARK : SLICE_PALETTE_LIGHT;
  const [inspectKey, setInspectKey] = useState<string | null>(null);

  const width = 8.4;
  const xStart = -width / 2;
  const xOf = (t: number) => xStart + Math.max(0, Math.min(1, t)) * width;
  const zBefore = -1.15;
  const zAfter = cut ? 0.78 : 0;

  const afterBoxes: Box[] = [];
  const afterMeta: { slice: Slice; key: string }[] = [];
  slices.forEach((s, i) => {
    const isChosen = s.chosen || (chosenId !== undefined && s.id === chosenId);
    const w = s.p * width;
    if (!Number.isFinite(w) || w <= 0) return;
    const isOther = s.id === undefined;
    afterBoxes.push({
      at: [xOf(s.start) + w / 2, 0, zAfter],
      size: [w, isChosen ? 0.16 : 0.095, 0.74],
      color: isChosen ? c.spark : isOther ? c.pale : ramp[i % ramp.length],
    });
    afterMeta.push({ slice: s, key: `${s.id ?? "other"}-${i}` });
  });

  const beforeBoxes: Box[] = [];
  if (cut) {
    before.forEach((s, i) => {
      const isHit = would && s.id === would.id && s.start === would.start;
      const w = s.p * width;
      if (!Number.isFinite(w) || w <= 0) return;
      const isOther = s.id === undefined;
      beforeBoxes.push({
        at: [xOf(s.start) + w / 2, 0, zBefore],
        size: [w, isHit ? 0.14 : 0.09, 0.68],
        color: isHit ? c.blue : isOther ? c.pale : ramp[i % ramp.length],
      });
    });
  }

  const chosenSlice = slices.find((s) => s.chosen || (chosenId !== undefined && s.id === chosenId));
  const inspected =
    inspectKey !== null
      ? slices.find((s, i) => `${s.id ?? "other"}-${i}` === inspectKey) ?? chosenSlice
      : chosenSlice;

  const list: ListRow[] = [
    ...(cut
      ? [
          {
            name: "Before your settings",
            value: would ? `u lands on ${nameOf(would.text)} (${oddsFmt(would.p)})` : "Model's own chances",
            detail: `Leader: ${before[0] ? `${nameOf(before[0].text)} (${oddsFmt(before[0].p)})` : "—"}`,
          },
        ]
      : []),
    ...slices.map((s, i) => {
      const isChosen = s.chosen || (chosenId !== undefined && s.id === chosenId);
      const end = Math.min(1, s.start + s.p);
      return {
        name: s.id === undefined ? "Other (grouped remaining)" : `${nameOf(s.text)} (ID ${s.id.toLocaleString()})`,
        value: `${oddsFmt(s.p)} · [${fmtSigned(s.start, 4)}, ${fmtSigned(end, 4)}]`,
        on: `${s.id ?? "other"}-${i}` === inspectKey || (inspectKey === null && isChosen),
        detail: isChosen ? (preview.greedy ? "Highest score (greedy)" : "Chosen interval") : undefined,
      };
    }),
  ];

  const legend: LegendItem[] = [
    { color: c.spark, label: `Chosen: ${nameOf(chosenText)}` },
    { color: ramp[1], label: "Other surviving slices" },
    ...(cut ? [{ color: c.blue, label: "Where point would land before settings" }] : []),
    ...(u !== null && !preview.greedy ? [{ color: c.sparkDeep, label: `Random point u = ${fmtSigned(u, 4)}`, shape: "dot" as const }] : []),
  ];

  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const pinX = u !== null && !preview.greedy ? xOf(u) : null;
  const labelSlice = chosenSlice ?? slices[0];
  const labelX = labelSlice ? xOf(labelSlice.start + labelSlice.p / 2) : 0;
  const showOtherLabels = slices.filter((s) => s !== labelSlice && s.p >= 0.16).slice(0, 3);

  const pickSliceAtX = (x: number) => {
    const t = (x - xStart) / width;
    if (t < 0 || t > 1) return;
    const idx = slices.findIndex((s) => t >= s.start && t <= s.start + s.p);
    if (idx >= 0) setInspectKey(`${slices[idx].id ?? "other"}-${idx}`);
  };

  return (
    <div className="wc-3d-wrap">
      <Scene
        label={`Flat cumulative draw interval from 0 to 1 aligned with ${nameOf(chosenText)}`}
        from={cut ? [0.6, 5.5, 9.6] : [0.4, 4.7, 9.0]}
        look={cut ? [-0.35, 0.1, -0.15] : [-0.25, 0.1, 0]}
        listHead={["Slice", "Share · Interval [start, end]"]}
        list={list}
        legend={legend}
        onSelectRow={(idx) => {
          const offset = cut ? idx - 1 : idx;
          const s = slices[offset];
          if (s) setInspectKey(`${s.id ?? "other"}-${offset}`);
        }}
        hint="Click a slice or drag to turn"
        note={
          <>
            Flat cumulative interval from 0 to 1. A wider slice means a higher chance; the chosen slice is highlighted in warm orange.{" "}
            {preview.greedy
              ? "Greedy mode takes the highest score with no random point."
              : u === null
                ? "Random point u is missing from this preview — waiting on a recorded draw."
                : `Random point u = ${fmtSigned(u, 5)} falls directly inside ${nameOf(chosenText)}’s interval.`}
          </>
        }
      >
        {ticks.map((t) => (
          <Line
            key={t}
            points={[
              [xOf(t), 0.01, (cut ? zBefore : zAfter) - 0.55],
              [xOf(t), 0.01, zAfter + 0.55],
            ]}
            color={c.zero}
            lineWidth={t === 0 || t === 1 ? 1.6 : 1}
            dashed={t !== 0 && t !== 1}
          />
        ))}
        <mesh
          position={[0, 0.002, zAfter]}
          rotation={[-Math.PI / 2, 0, 0]}
          renderOrder={-1}
          onClick={(e) => {
            if (e.delta >= 5) return;
            e.stopPropagation();
            pickSliceAtX(e.point.x);
          }}
        >
          <planeGeometry args={[width, 0.8]} />
          <meshBasicMaterial transparent opacity={0} depthWrite={false} side={DoubleSide} />
        </mesh>
        {cut && <Boxes items={beforeBoxes} />}
        <Boxes
          items={afterBoxes}
          onClickIndex={(instIdx) => {
            const meta = afterMeta[instIdx];
            if (meta) setInspectKey(meta.key);
          }}
        />
        {pinX !== null && (
          <>
            <Line
              points={[
                [pinX, 0, zAfter],
                [pinX, 1.35, zAfter],
              ]}
              color={c.sparkDeep}
              lineWidth={2.8}
            />
            <Dot at={[pinX, 1.35, zAfter]} r={0.11} color={c.spark} />
            <Tag at={[pinX, 1.68, zAfter]} tone="hot">
              {`u = ${fmtSigned(u!, 4)}`}
            </Tag>
            {cut && (
              <>
                <Line
                  points={[
                    [pinX, 0.02, zBefore],
                    [pinX, 0.02, zAfter],
                  ]}
                  color={c.sparkDeep}
                  lineWidth={1.6}
                  dashed
                />
                <Dot at={[pinX, 0.14, zBefore]} r={0.075} color={c.blue} />
              </>
            )}
          </>
        )}
        <Tag at={[xOf(0), -0.1, zAfter + 0.68]} tone="dim">0</Tag>
        <Tag at={[xOf(0.5), -0.1, zAfter + 0.68]} tone="dim">0.5</Tag>
        <Tag at={[xOf(1), -0.1, zAfter + 0.68]} tone="dim">1</Tag>
        {cut ? (
          <>
            <Tag
              at={[-width / 2 - 0.65, 0.12, zBefore]}
              anchor={[-width / 2 - 0.04, 0.04, zBefore]}
              swatch={c.blue}
              leaderColor={c.blue}
              leader
              group="draw-tracks"
            >
              Before
            </Tag>
            <Tag
              at={[-width / 2 - 0.65, 0.12, zAfter]}
              anchor={[-width / 2 - 0.04, 0.04, zAfter]}
              swatch={c.spark}
              leaderColor={c.spark}
              leader
              group="draw-tracks"
            >
              After
            </Tag>
            {would && (
              <Tag at={[xOf(would.start + would.p / 2), 0.45, zBefore]} tone="own">
                {tagWord(would.text)}
              </Tag>
            )}
          </>
        ) : (
          <Tag
            at={[-width / 2 - 0.65, 0.12, zAfter]}
            anchor={[-width / 2 - 0.04, 0.04, zAfter]}
            swatch={c.spark}
            leaderColor={c.spark}
            leader
            group="draw-tracks"
          >
            {preview.greedy ? "Saved" : "After"}
          </Tag>
        )}
        <Tag at={[labelX, 0.52, zAfter]} tone="hot">
          {tagWord(chosenText)}
        </Tag>
        {showOtherLabels.map((s, i) => (
          <Tag key={`${s.id ?? "other"}-${i}`} at={[xOf(s.start + s.p / 2), 0.36, zAfter]} tone="dim">
            {s.id === undefined ? "other" : tagWord(s.text)}
          </Tag>
        ))}
      </Scene>

      {inspected && (
        <p className="w-note wc-trace-readout" aria-live="polite">
          <b>{inspected.id === undefined ? "Other" : nameOf(inspected.text)}</b>:{" "}
          {oddsFmt(inspected.p)} · interval [{fmtSigned(inspected.start, 5)},{" "}
          {fmtSigned(Math.min(1, inspected.start + inspected.p), 5)}]
          {inspected.chosen ? (preview.greedy ? " · greedy choice" : u === null ? " · random point missing" : " · contains random point u") : ""}
        </p>
      )}
    </div>
  );
}

export { lineOf };
