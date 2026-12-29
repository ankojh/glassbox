import { useCallback, useMemo, useState } from "react";
import { Line } from "@react-three/drei";
import { DoubleSide } from "three";
import { decode } from "../../api";
import { curveOf } from "../glass/mlpShared";
import type { OpenMlp } from "../journey/data";
import { fmtSigned, groupVector, sharedAbsScale } from "./math";
import {
  Boxes,
  Dot,
  Scene,
  SignedSeries3D,
  Tag,
  useColors,
  type Box,
  type LegendItem,
  type ListRow,
  type V3,
} from "./scene";

export type FieldWhich = "into" | "content" | "acts";

export type DecodedMlp = {
  into: Float32Array;
  acts: Float32Array;
  content: Float32Array | null;
  /** Shared symmetric scale across first sum, optional second sum, and response. */
  fieldScale: number;
  hasAnyNonZero: boolean;
};

export type ResolvedNeuron = {
  n: number;
  gate: number | null;
  up: number | null;
  opened: number | null;
  act: number | null;
  computed: number | null;
  productOk: boolean | null;
  size: number | null;
  toward: number | null;
  words: string[] | null;
  away: string[] | null;
  rank: number | null;
  sizeRank: number | null;
  isDetailed: boolean;
  isTop: boolean;
  isWriter: boolean;
  isZeroAct: boolean;
  isNegAct: boolean;
};

const EMPTY_F32 = new Float32Array();
const MAX_LIST_ROWS = 2048;

export function decodeMlp(m: OpenMlp | null): DecodedMlp | null {
  if (!m) return null;
  const into = decode(m.into)?.data ?? EMPTY_F32;
  const acts = decode(m.acts)?.data ?? EMPTY_F32;
  const content = m.kind === "gated" && m.content ? (decode(m.content)?.data ?? null) : null;
  const series: ArrayLike<number>[] = [into, acts];
  if (content) series.push(content);
  const hasAnyNonZero = series.some((arr) => {
    for (let i = 0; i < arr.length; i++) {
      if (Number.isFinite(arr[i]) && Math.abs(arr[i]) > 1e-12) return true;
    }
    return false;
  });
  return {
    into,
    acts,
    content,
    fieldScale: sharedAbsScale(series),
    hasAnyNonZero,
  };
}

export function useDecodedMlp(m: OpenMlp | null): DecodedMlp | null {
  return useMemo(() => decodeMlp(m), [m]);
}

/**
 * Resolve the currently selected neuron strictly from real API data without
 * ever attaching the dedicated `m.neuron` weight breakdown to another index.
 */
export function resolveNeuron(
  m: OpenMlp,
  dec: DecodedMlp | null,
  requested: number | null,
): ResolvedNeuron {
  const validReq =
    requested !== null &&
    Number.isInteger(requested) &&
    requested >= 0 &&
    requested < m.width;
  const n = validReq ? requested : (m.top[0]?.n ?? m.neuron.n);
  const isDetailed = n === m.neuron.n;
  const topRow = m.top.find((t) => t.n === n) ?? null;
  const writerRow = m.writers.find((w) => w.n === n) ?? null;

  const gate =
    dec && n < dec.into.length && Number.isFinite(dec.into[n])
      ? dec.into[n]
      : (topRow?.gate ?? writerRow?.gate ?? (isDetailed ? m.neuron.gate : null));
  const up =
    m.kind === "gated"
      ? dec?.content && n < dec.content.length && Number.isFinite(dec.content[n])
        ? dec.content[n]
        : (topRow?.up ?? writerRow?.up ?? (isDetailed ? m.neuron.up : null))
      : null;
  const act =
    dec && n < dec.acts.length && Number.isFinite(dec.acts[n])
      ? dec.acts[n]
      : (topRow?.act ?? writerRow?.act ?? (isDetailed ? m.neuron.act : null));

  const fn = curveOf(m.activation).f;
  const opened =
    topRow?.opened ??
    writerRow?.opened ??
    (isDetailed ? m.neuron.opened : gate !== null && fn ? fn(gate) : null);

  const computed = opened !== null ? opened * (up ?? 1) : null;
  const productOk =
    act !== null && computed !== null && Number.isFinite(act) && Number.isFinite(computed)
      ? Math.abs(computed - act) <= 1e-3 * Math.max(1, m.peak, Math.abs(act), Math.abs(computed))
      : null;

  return {
    n,
    gate,
    up,
    opened,
    act,
    computed,
    productOk,
    size: topRow?.size ?? writerRow?.size ?? (isDetailed ? m.neuron.size : null),
    toward: topRow?.toward ?? writerRow?.toward ?? (isDetailed ? m.neuron.toward : null),
    words: isDetailed ? m.neuron.towards : (topRow?.words ?? null),
    away: isDetailed ? m.neuron.away : null,
    rank: isDetailed ? m.neuron.rank : null,
    sizeRank: isDetailed ? m.neuron.size_rank : null,
    isDetailed,
    isTop: topRow !== null,
    isWriter: writerRow !== null,
    isZeroAct: act !== null && act === 0,
    isNegAct: act !== null && act < 0,
  };
}

/**
 * Full neuron field laid out strictly by neuron index (row by row from back
 * to front as z increases toward the camera, left to right within each row) so
 * every neuron stays in the exact same place across
 * `widen` (first sum / second sum) and `answers` (response), on one shared
 * symmetric vertical scale. Zero bars are omitted with no height floor while
 * still remaining selectable via the zero plane, list view, and neuron picker.
 */
export function FieldPicture({
  m,
  dec,
  which,
  selected,
  onSelect,
}: {
  m: OpenMlp;
  dec: DecodedMlp;
  which: FieldWhich;
  selected: number;
  onSelect?: (n: number) => void;
}) {
  const c = useColors();
  const fieldValues =
    which === "into" ? dec.into : which === "content" ? (dec.content ?? EMPTY_F32) : dec.acts;
  const colName =
    which === "into" ? "First sum" : which === "content" ? "Second sum" : "Response";
  const scale = dec.fieldScale;
  const maxBarH = 2.15;

  const {
    items,
    barNeurons,
    cols,
    rows,
    cell,
    gridW,
    gridD,
    tip,
    selValue,
    hasNonZero,
    zeroCount,
    list,
    listNeurons,
    listOmitted,
    selectedPlate,
  } = useMemo(() => {
    const len = fieldValues.length;
    const cols = Math.max(1, Math.ceil(Math.sqrt(len * 1.7)));
    const rows = Math.max(1, Math.ceil(len / cols));
    const cell = 8 / cols;
    const gridW = cols * cell;
    const gridD = rows * cell;
    const xOf = (i: number) => ((i % cols) - (cols - 1) / 2) * cell;
    const zOf = (i: number) => (Math.floor(i / cols) - (rows - 1) / 2) * cell;

    let anyNonZero = false;
    let zeros = 0;
    const items: Box[] = [];
    const barNeurons: number[] = [];

    for (let i = 0; i < len; i++) {
      const v = fieldValues[i];
      if (!Number.isFinite(v) || v === 0) {
        zeros++;
        continue;
      }
      anyNonZero = true;
      const h = (v / scale) * maxBarH;
      if (Math.abs(h) === 0) continue;
      const on = i === selected;
      const quiet = !on && m.peak > 0 && which === "acts" && Math.abs(v) < 0.05 * m.peak;
      items.push({
        at: [xOf(i), 0, zOf(i)],
        size: [cell * 0.76, h, cell * 0.76],
        color: on ? c.spark : quiet ? c.pale : v < 0 ? c.minus : c.blue,
      });
      barNeurons.push(i);
    }

    const validSel = selected >= 0 && selected < len ? selected : 0;
    const selValue = len > 0 ? fieldValues[validSel] : 0;
    const selY = len > 0 && Number.isFinite(selValue) ? (selValue / scale) * maxBarH : 0;
    const tip: V3 | null = len > 0 ? [xOf(validSel), selY, zOf(validSel)] : null;
    const selectedPlate: Box | null =
      len > 0
        ? {
            at: [xOf(validSel), -0.024, zOf(validSel)],
            size: [Math.max(cell * 1.15, 0.22), 0.024, Math.max(cell * 1.15, 0.22)],
            color: c.rowOn,
          }
        : null;

    // Sort accessible list with the active neuron first, then largest magnitude.
    const sorted = Array.from({ length: len }, (_, i) => i).sort(
      (a, b) =>
        Number(b === validSel) - Number(a === validSel) ||
        Math.abs(fieldValues[b]) - Math.abs(fieldValues[a]) ||
        a - b,
    );
    const listNeurons = sorted.length > MAX_LIST_ROWS ? sorted.slice(0, MAX_LIST_ROWS) : sorted;
    const listOmitted = Math.max(0, sorted.length - listNeurons.length);
    const list: ListRow[] = listNeurons.map((i) => {
      const v = fieldValues[i];
      const tag =
        v === 0
          ? "zero"
          : which === "acts" && m.peak > 0 && Math.abs(v) >= 0.05 * m.peak
            ? "clear"
            : undefined;
      return {
        name: `Neuron ${i}`,
        value: fmtSigned(v, 4),
        detail: tag,
        on: i === validSel,
      };
    });

    return {
      items,
      barNeurons,
      cols,
      rows,
      cell,
      gridW,
      gridD,
      tip,
      selValue,
      hasNonZero: anyNonZero,
      zeroCount: zeros,
      list,
      listNeurons,
      listOmitted,
      selectedPlate,
    };
  }, [fieldValues, scale, selected, m.peak, which, c]);

  if (fieldValues.length === 0 || !tip) {
    return <p className="w-note" role="status">Neuron values are unavailable for this layer.</p>;
  }

  const labelPos: V3 = [tip[0], tip[1] < 0 ? Math.min(tip[1] - 0.55, -2.35) : Math.max(tip[1] + 0.55, 2.35), tip[2]];
  const sharedKind =
    m.kind === "gated" ? "first sum, second sum, and response" : "first sum and response";

  const legend: LegendItem[] = [
    { color: c.blue, label: "Positive (+)" },
    { color: c.minus, label: "Negative (−)" },
    ...(which === "acts" && m.peak > 0
      ? [{ color: c.pale, label: "Below 5% of peak" }]
      : []),
    { color: c.spark, label: `Neuron ${selected}` },
    { color: c.zero, label: "Zero plane (shared scale)", shape: "line" },
  ];

  const handlePlaneClick = (x: number, z: number) => {
    if (!onSelect) return;
    const col = Math.round(x / cell + (cols - 1) / 2);
    const row = Math.round(z / cell + (rows - 1) / 2);
    if (col < 0 || col >= cols || row < 0 || row >= rows) return;
    const idx = row * cols + col;
    if (idx >= 0 && idx < fieldValues.length) onSelect(idx);
  };

  return (
    <div className="wt-field">
      <Scene
        label={`${m.width.toLocaleString()} neurons (${colName}) arranged by index. Positive bars rise above zero; negative bars drop below zero; zero values sit on the plane.`}
        from={[3.6, 5.5, 10.6]}
        look={[0, 0, 0]}
        listHead={["Neuron", colName]}
        list={list}
        legend={legend}
        onSelectRow={onSelect ? (rowIdx) => {
          const id = listNeurons[rowIdx];
          if (id !== undefined) onSelect(id);
        } : undefined}
        hint="Click a neuron or drag to turn"
        note={
          <>
            Grid placement is by neuron index (row by row, left to right within each row; higher rows sit closer to the camera) — nearby bars are not grouped by meaning.{" "}
            {hasNonZero
              ? `Shared scale: −${fmtSigned(scale, 3)} to +${fmtSigned(scale, 3)} across ${sharedKind}.`
              : "All values are 0 (shared zero plane)."}{" "}
            {zeroCount > 0 && `${zeroCount.toLocaleString()} exact zeros sit flat on the plane without bars.`}
            {listOmitted > 0 && ` Table shows top ${MAX_LIST_ROWS.toLocaleString()} by size; use the neuron input to jump to any index.`}
          </>
        }
      >
        <mesh
          position={[0, 0, 0]}
          rotation={[-Math.PI / 2, 0, 0]}
          renderOrder={-1}
          onClick={
            onSelect
              ? (e) => {
                  if (e.delta >= 5) return;
                  e.stopPropagation();
                  handlePlaneClick(e.point.x, e.point.z);
                }
              : undefined
          }
        >
          <planeGeometry args={[gridW + 0.25, gridD + 0.25]} />
          <meshBasicMaterial color={c.zero} transparent opacity={0.11} depthWrite={false} side={DoubleSide} />
        </mesh>
        <Line
          points={[
            [-gridW / 2 - 0.12, 0, -gridD / 2 - 0.12],
            [gridW / 2 + 0.12, 0, -gridD / 2 - 0.12],
          ]}
          color={c.zero}
          lineWidth={1.2}
        />
        <Line
          points={[
            [-gridW / 2 - 0.12, 0, gridD / 2 + 0.12],
            [gridW / 2 + 0.12, 0, gridD / 2 + 0.12],
          ]}
          color={c.zero}
          lineWidth={1.2}
        />
        {selectedPlate && <Boxes items={[selectedPlate]} opacity={0.85} />}
        <Boxes
          items={items}
          onClickIndex={
            onSelect
              ? (instIdx) => {
                  const id = barNeurons[instIdx];
                  if (id !== undefined) onSelect(id);
                }
              : undefined
          }
        />
        <Dot
          at={tip}
          r={selValue === 0 ? 0.13 : 0.11}
          color={c.spark}
        />
        <Tag
          at={labelPos}
          anchor={tip}
          tone="hot"
          leader
          leaderColor={c.spark}
          group="field-sel"
        >
          {`N${selected}: ${fmtSigned(selValue, 3)}`}
        </Tag>
        <Tag
          at={[gridW / 2 + 0.58, 0, 0]}
          anchor={[gridW / 2 + 0.12, 0, 0]}
          tone="dim"
          leader
          leaderColor={c.zero}
          group="field-axis"
        >
          0
        </Tag>
      </Scene>
    </div>
  );
}

/**
 * Highlighted before/after pair in the field for `bend`.
 * Uses exact un-averaged values for each shown neuron on a single shared
 * symmetric scale so the reader can watch the same neuron pass through the
 * curve (and, only for gated models, the extra gate × second sum multiplication).
 */
export function BeforeAfterField3D({
  m,
  dec,
  selected,
  onSelect,
  disabled,
}: {
  m: OpenMlp;
  dec: DecodedMlp;
  selected: number;
  onSelect: (n: number) => void;
  disabled?: boolean;
}) {
  const [scope, setScope] = useState<"near" | "top">(m.top.length > 0 ? "near" : "near");
  const effectiveScope = scope === "top" && m.top.length > 0 ? "top" : "near";
  const fn = curveOf(m.activation).f;
  const isGated = m.kind === "gated" && dec.content !== null;

  const indices = useMemo(() => {
    const maxLen = isGated
      ? Math.min(m.width, dec.into.length, dec.acts.length, dec.content?.length ?? 0)
      : Math.min(m.width, dec.into.length, dec.acts.length);
    if (maxLen <= 0) return [];
    if (effectiveScope === "top") {
      const ids = m.top.map((t) => t.n).filter((id) => id >= 0 && id < maxLen);
      if (!ids.includes(selected) && selected >= 0 && selected < maxLen) {
        return [selected, ...ids.slice(0, 7)];
      }
      return ids;
    }
    const safeSel = Math.max(0, Math.min(maxLen - 1, selected));
    const radius = 5;
    const start = Math.max(0, Math.min(Math.max(0, maxLen - (radius * 2 + 1)), safeSel - radius));
    const end = Math.min(maxLen, start + radius * 2 + 1);
    return Array.from({ length: end - start }, (_, k) => start + k);
  }, [effectiveScope, m.top, m.width, selected, dec, isGated]);

  const rows = useMemo(() => {
    const first = indices.map((i) => dec.into[i]);
    const response = indices.map((i) => dec.acts[i]);
    if (!isGated) {
      return [
        { label: "First sum", values: first },
        { label: "Response", values: response },
      ];
    }
    const gateOut = indices.map((i) => {
      const topHit = m.top.find((t) => t.n === i);
      if (topHit) return topHit.opened;
      const writerHit = m.writers.find((w) => w.n === i);
      if (writerHit) return writerHit.opened;
      if (i === m.neuron.n) return m.neuron.opened;
      const g = dec.into[i];
      return fn ? fn(g) : g;
    });
    const second = indices.map((i) => dec.content![i]);
    return [
      { label: "First sum", values: first },
      { label: "Gate", values: gateOut },
      { label: "Second sum", values: second },
      { label: "Response", values: response },
    ];
  }, [indices, dec, isGated, m.top, m.writers, m.neuron, fn]);

  if (indices.length === 0) {
    return <p className="w-note" role="status">Before/after neuron values are unavailable for this layer.</p>;
  }

  const selCol = Math.max(0, indices.indexOf(selected));

  return (
    <div className="wt-pair3d">
      <div className="wt-pair-head">
        <span className="wt-pair-title">
          {isGated ? "Same neuron through gate and product" : "Same neuron before and after the curve"}
        </span>
        {m.top.length > 0 && (
          <div className="w-switch" role="group" aria-label="Neurons shown in comparison">
            <button
              type="button"
              aria-pressed={effectiveScope === "near"}
              onClick={() => setScope("near")}
            >
              Near N{selected}
            </button>
            <button
              type="button"
              aria-pressed={effectiveScope === "top"}
              onClick={() => setScope("top")}
            >
              Strongest
            </button>
          </div>
        )}
      </div>
      <SignedSeries3D
        label={
          isGated
            ? `Neuron ${selected} and ${indices.length - 1} peers across first sum, gate, second sum, and final response`
            : `Neuron ${selected} and ${indices.length - 1} peers before and after the activation curve`
        }
        rows={rows}
        unit="value"
        maxCols={indices.length}
        selected={selCol}
        onSelect={
          disabled
            ? undefined
            : (col) => {
                const n = indices[col];
                if (n !== undefined) onSelect(n);
              }
        }
        indexLabel={(col) => `N${indices[col]}`}
        from={isGated ? [5.4, 7.6, 8.8] : [4.4, 6.2, 8.2]}
        note={
          <>
            Exact un-averaged values for {indices.length} neurons
            {effectiveScope === "near" ? " ordered by index around the selection" : " (strongest responses)"}.
            {isGated
              ? " Only gated models have a separate Gate and Second sum row before multiplying to make the Response."
              : " Plain models apply the curve directly to the First sum to make the Response."}
          </>
        }
      />
    </div>
  );
}

type WriterRowModel = {
  key: string;
  label: string;
  shortLabel: string;
  neuronId: number | null;
  kind: "writer" | "others" | "bias" | "total";
  strip: number[];
  size: number;
  toward: number;
};

/**
 * Signed writer contributions stacked in depth on `fold`.
 * Uses exact returned writer identities (`m.writers`), separates `m.others` and
 * `m.bias` (when present), aligns every row on one shared symmetric scale with
 * a visible zero plane, omits zero bars, and groups row labels with leaders.
 */
export function Writers3D({
  m,
  selected,
  onSelectNeuron,
  disabled,
  dim,
  tokenName,
}: {
  m: OpenMlp;
  selected: number;
  onSelectNeuron: (n: number) => void;
  disabled?: boolean;
  dim: number;
  tokenName: string;
}) {
  const c = useColors();
  const [colSel, setColSel] = useState(0);

  const rowModels = useMemo<WriterRowModel[]>(() => {
    const out: WriterRowModel[] = m.writers.map((w) => ({
      key: `w-${w.n}`,
      label: `Neuron ${w.n}`,
      shortLabel: `N${w.n}`,
      neuronId: w.n,
      kind: "writer",
      strip: w.strip,
      size: w.size,
      toward: w.toward,
    }));
    out.push({
      key: "others",
      label: `Other ${m.others.n.toLocaleString()} neurons`,
      shortLabel: `Others (${m.others.n.toLocaleString()})`,
      neuronId: null,
      kind: "others",
      strip: m.others.strip,
      size: m.others.size,
      toward: m.others.toward,
    });
    if (m.bias) {
      out.push({
        key: "bias",
        label: "Output bias",
        shortLabel: "Bias",
        neuronId: null,
        kind: "bias",
        strip: m.bias.strip,
        size: m.bias.size,
        toward: m.bias.toward,
      });
    }
    out.push({
      key: "total",
      label: "Full MLP update",
      shortLabel: "Full update",
      neuronId: null,
      kind: "total",
      strip: m.answer.strip,
      size: m.answer.norm,
      toward: m.answer.norm,
    });
    return out;
  }, [m.writers, m.others, m.bias, m.answer]);

  const maxCols = 24;
  const grouped = useMemo(
    () => rowModels.map((r) => groupVector(r.strip, maxCols)),
    [rowModels],
  );
  const cols = useMemo(() => Math.max(0, ...grouped.map((g) => g.values.length)), [grouped]);
  const isPooled = m.answer.strip.length < dim || grouped.some((g) => g.grouped);
  const scale = useMemo(() => sharedAbsScale(grouped.map((g) => g.values)), [grouped]);
  const hasNonZero = useMemo(
    () => grouped.some((g) => g.values.some((v) => Number.isFinite(v) && Math.abs(v) > 1e-12)),
    [grouped],
  );
  const activeCol = Math.min(Math.max(0, colSel), Math.max(0, cols - 1));

  const rowGap = 1.04;
  const colSpan = Math.min(7.8, Math.max(4.6, cols * 0.34));
  const stepX = cols > 0 ? colSpan / cols : 1;
  const xAt = (col: number) => (col - (cols - 1) / 2) * stepX;
  const zAt = (r: number) => (r - (rowModels.length - 1) / 2) * rowGap;
  const maxBarH = 1.65;
  const depthSpan = Math.max(1.2, (rowModels.length - 1) * rowGap + 0.9);
  const selectedIsWriter = m.writers.some((w) => w.n === selected);

  const { boxes, plates, boxMeta, plateRows } = useMemo(() => {
    const items: Box[] = [];
    const basePlates: Box[] = [];
    const meta: { col: number; neuronId: number | null }[] = [];
    const pRows: (number | null)[] = [];
    rowModels.forEach((row, r) => {
      const z = zAt(r);
      const isSelectedWriter = row.neuronId !== null && row.neuronId === selected;
      const isTotal = row.kind === "total";
      basePlates.push({
        at: [0, -0.02, z],
        size: [colSpan + 0.3, 0.02, isTotal || isSelectedWriter ? 0.8 : 0.64],
        color: isSelectedWriter ? c.rowOn : c.rowOff,
      });
      pRows.push(row.neuronId);

      const vals = grouped[r].values;
      vals.forEach((v, k) => {
        if (!hasNonZero || !Number.isFinite(v) || v === 0) return;
        const h = (v / scale) * maxBarH;
        if (Math.abs(h) === 0) return;
        const onCol = k === activeCol;
        const color = isSelectedWriter
          ? c.spark
          : onCol
            ? c.sparkDeep
            : isTotal
              ? v >= 0
                ? c.ink
                : c.calm
              : row.kind === "bias"
                ? c.zero
                : row.kind === "others"
                  ? c.calm
                  : v >= 0
                    ? c.blue
                    : c.minus;
        items.push({
          at: [xAt(k), 0, z],
          size: [Math.max(0.07, stepX * 0.72), h, onCol || isSelectedWriter ? 0.44 : 0.32],
          color,
        });
        meta.push({ col: k, neuronId: row.neuronId });
      });
    });
    return { boxes: items, plates: basePlates, boxMeta: meta, plateRows: pRows };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rowModels, grouped, scale, hasNonZero, activeCol, selected, c, colSpan, stepX]);

  const sumToward = useMemo(
    () =>
      m.writers.reduce((s, w) => s + w.toward, 0) +
      m.others.toward +
      (m.bias?.toward ?? 0),
    [m.writers, m.others, m.bias],
  );
  const maxToward = useMemo(
    () => Math.max(1e-12, m.answer.norm, Math.abs(sumToward), ...rowModels.map((r) => Math.abs(r.toward))),
    [m.answer.norm, sumToward, rowModels],
  );

  const list: ListRow[] = useMemo(
    () =>
      rowModels.map((r) => ({
        name: r.label,
        value: `size ${fmtSigned(r.size, 3)} · along update ${fmtSigned(r.toward, 3)}`,
        detail:
          r.neuronId !== null && r.neuronId === selected
            ? "Selected neuron"
            : r.kind === "others"
              ? "Combined remaining neurons"
              : r.kind === "bias"
                ? "Separate bias term"
                : undefined,
        on: r.neuronId !== null && r.neuronId === selected,
      })),
    [rowModels, selected],
  );

  const legend: LegendItem[] = [
    { color: c.blue, label: "Positive (+)" },
    { color: c.minus, label: "Negative (−)" },
    { color: c.spark, label: selectedIsWriter ? `Selected (N${selected})` : "Active slice" },
    { color: c.calm, label: "Others" },
    ...(m.bias ? [{ color: c.zero, label: "Bias" }] : []),
    { color: c.zero, label: "Zero plane (shared scale)", shape: "line" },
  ];

  const colLabel = (k: number) => (isPooled ? `B${k + 1}` : `#${k + 1}`);
  const rowColor = (r: WriterRowModel) =>
    r.neuronId !== null && r.neuronId === selected
      ? c.spark
      : r.kind === "total"
        ? c.ink
        : r.kind === "bias"
          ? c.zero
          : r.kind === "others"
            ? c.calm
            : c.blue;

  const pickByListRow = (rowIdx: number) => {
    const r = rowModels[rowIdx];
    if (r?.neuronId !== null && !disabled) onSelectNeuron(r.neuronId);
  };

  if (cols === 0) {
    return <p className="w-note" role="status">Writer contribution vectors are unavailable for this layer.</p>;
  }

  return (
    <div className="wt-writers3d">
      <div className="wt-writers-head">
        <span className="wt-pair-title">Who writes into {tokenName}’s update?</span>
        <span className={`wt-sum-chip${m.checks.answer ? "" : " is-warn"}`} role="status">
          {m.checks.answer
            ? `Parts sum along update: ${fmtSigned(sumToward, Math.max(Math.abs(sumToward), Math.abs(m.answer.norm)) < 1 ? 3 : 2)} ≈ ‖update‖ ${fmtSigned(m.answer.norm, Math.max(Math.abs(sumToward), Math.abs(m.answer.norm)) < 1 ? 3 : 2)}`
            : `Edited run · parts differ from recorded update`}
        </span>
      </div>

      <Scene
        label={`Signed MLP writer contributions in depth for ${tokenName}: ${m.writers.map((w) => `Neuron ${w.n}`).join(", ")}, other ${m.others.n} neurons${m.bias ? ", output bias" : ""}, and full MLP update`}
        from={[7.8, 6.2, 10.6]}
        look={[-0.25, 0.05, 0]}
        listHead={["Writer", "Full size · Along update"]}
        list={list}
        legend={legend}
        onSelectRow={disabled ? undefined : pickByListRow}
        hint="Click a bar or drag to turn"
        note={
          <>
            {hasNonZero
              ? `Shared scale: −${fmtSigned(scale, 3)} to +${fmtSigned(scale, 3)}.`
              : "All writer contributions are 0 (shared zero plane)."}{" "}
            {isPooled
              ? `Each row averages slices of the ${dim.toLocaleString()} numbers (${cols} bars per row).`
              : `Showing all ${dim.toLocaleString()} numbers.`}{" "}
            {!m.bias && "This model has no MLP output bias. "}
            {!selectedIsWriter && (
              <>Neuron {selected} is folded inside Other {m.others.n.toLocaleString()} neurons.</>
            )}
          </>
        }
      >
        <Boxes
          items={plates}
          opacity={0.55}
          onClickIndex={
            disabled
              ? undefined
              : (idx) => {
                  const nid = plateRows[idx];
                  if (nid !== null && nid !== undefined) onSelectNeuron(nid);
                }
          }
        />
        <Boxes
          items={[
            {
              at: [xAt(activeCol), -0.028, 0],
              size: [Math.max(0.12, stepX * 0.9), 0.018, depthSpan],
              color: c.rowOn,
            },
          ]}
          opacity={0.68}
        />
        <mesh
          position={[0, 0, 0]}
          rotation={[-Math.PI / 2, 0, 0]}
          renderOrder={-1}
          onClick={(e) => {
            if (e.delta >= 5) return;
            e.stopPropagation();
            const col = Math.round(e.point.x / stepX + (cols - 1) / 2);
            if (col >= 0 && col < cols) setColSel(col);
          }}
        >
          <planeGeometry args={[colSpan + 0.55, depthSpan]} />
          <meshBasicMaterial color={c.zero} transparent opacity={0.11} depthWrite={false} side={DoubleSide} />
        </mesh>
        <Boxes
          items={boxes}
          onClickIndex={(instIdx) => {
            const hit = boxMeta[instIdx];
            if (!hit) return;
            setColSel(hit.col);
            if (hit.neuronId !== null && !disabled) onSelectNeuron(hit.neuronId);
          }}
        />
        <Line
          points={[
            [-colSpan / 2 - 0.25, 0, zAt(0) - 0.45],
            [colSpan / 2 + 0.25, 0, zAt(0) - 0.45],
          ]}
          color={c.zero}
          lineWidth={1.3}
        />
        <Line
          points={[
            [-colSpan / 2 - 0.25, 0, zAt(rowModels.length - 1) + 0.45],
            [colSpan / 2 + 0.25, 0, zAt(rowModels.length - 1) + 0.45],
          ]}
          color={c.zero}
          lineWidth={1.3}
        />
        {rowModels.map((r, ri) => (
          <Tag
            key={r.key}
            at={[-colSpan / 2 - 0.78, 0.08, zAt(ri)]}
            anchor={[-colSpan / 2 - 0.16, 0.03, zAt(ri)]}
            swatch={rowColor(r)}
            leaderColor={rowColor(r)}
            leader
            group="writer-rows"
          >
            {r.shortLabel}
          </Tag>
        ))}
        <Tag at={[xAt(activeCol), maxBarH + 0.3, zAt(rowModels.length - 1)]} tone="hot">
          {colLabel(activeCol)}
        </Tag>
        <Tag
          at={[colSpan / 2 + 0.56, 0, zAt(0)]}
          anchor={[colSpan / 2 + 0.15, 0, zAt(0)]}
          tone="dim"
          leader
          leaderColor={c.zero}
          group="writer-axis"
        >
          0
        </Tag>
      </Scene>

      {cols > 1 && (
        <div className="w-signed-inspect" role="group" aria-label="Inspect slice across writer rows">
          <button
            type="button"
            className="w-quiet"
            disabled={activeCol <= 0}
            aria-label="Previous slice"
            onClick={() => setColSel(Math.max(0, activeCol - 1))}
          >
            ‹
          </button>
          <span aria-live="polite">
            <b>{colLabel(activeCol)}</b>:{" "}
            {rowModels
              .filter((r) => r.kind === "writer" && r.neuronId === selected)
              .concat(rowModels.filter((r) => r.kind === "others" || r.kind === "bias" || r.kind === "total"))
              .map((r) => {
                const ri = rowModels.indexOf(r);
                const val = grouped[ri]?.values[activeCol] ?? 0;
                return `${r.shortLabel} ${fmtSigned(val, 3)}`;
              })
              .join(" · ")}
          </span>
          <button
            type="button"
            className="w-quiet"
            disabled={activeCol >= cols - 1}
            aria-label="Next slice"
            onClick={() => setColSel(Math.min(cols - 1, activeCol + 1))}
          >
            ›
          </button>
        </div>
      )}

      <div className="wt-writer-bars" role="group" aria-label="Signed push along the finished MLP update">
        <div className="wt-writer-bars-head">
          <span>Contribution along update direction</span>
          <span>‖v‖ · signed push</span>
        </div>
        {rowModels.map((r) => {
          const pct = Math.min(1, Math.abs(r.toward) / maxToward) * 50;
          const isNeg = r.toward < 0;
          const isSel = r.neuronId !== null && r.neuronId === selected;
          const bar = (
            <>
              <span className="wt-wb-label">{r.label}</span>
              <span className="wt-wb-track" aria-hidden="true">
                {r.toward !== 0 && (
                  <i
                    className={isNeg ? "is-neg" : r.kind === "total" ? "is-total" : ""}
                    style={{
                      width: `${pct}%`,
                      marginLeft: `${50 - (isNeg ? pct : 0)}%`,
                    }}
                  />
                )}
              </span>
              <span className="wt-wb-val">
                {fmtSigned(r.size, 2)} · <b>{r.toward > 0 ? "+" : ""}{fmtSigned(r.toward, 2)}</b>
              </span>
            </>
          );
          if (r.neuronId !== null) {
            return (
              <button
                key={r.key}
                type="button"
                className="wt-wb-row"
                disabled={disabled}
                aria-pressed={isSel}
                onClick={() => onSelectNeuron(r.neuronId!)}
              >
                {bar}
              </button>
            );
          }
          return (
            <div key={r.key} className={`wt-wb-row is-static${r.kind === "total" ? " is-total" : ""}`}>
              {bar}
            </div>
          );
        })}
      </div>
    </div>
  );
}
