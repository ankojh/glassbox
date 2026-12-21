import React, { useCallback, useLayoutEffect, useMemo, useRef } from "react";
import { ThreeEvent, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import type { ViewportScope } from "../store";
import { viewportScopeKey } from "../store";
import { useViewportSelection } from "./viewport/selection";
import { additiveFromEvent, isClickGesture, pickHit } from "./viewport/picking";

type AnyRec = Record<string, any>;

export type GradientVolumeCell = {
  id: string;
  row_index: number;
  step_id: number;
  node_id: number;
  operation: string;
  source_layer: number;
  slot: number;
  occurrence: number;
  forward_index: number;
  pre_edited: boolean;
  row_label: string;
  token_axis_index: number;
  token_position: number;
  token_id: number | null;
  token_text: string;
  token_piece: string;
  channel_axis_index: number;
  channel: number;
  value: number | null;
  exact: string;
};

export type GradientVolumeRow = AnyRec & {
  row_index: number;
  step_id: number;
  node_id: number;
  operation: string;
  source_layer: number;
  slot: number;
  occurrence: number;
  forward_index: number;
  pre_edited: boolean;
  label: string;
  tokens: (AnyRec | null)[];
  cells: [number, number, number | null, string][];
};

const COLUMNS: ViewportColumn[] = [
  { key: "boundary", label: "reverse layer/slot boundary", width: "minmax(190px, 2.2fr)", title: "computed residual-stream reverse boundary (row)" },
  { key: "step", label: "step", width: "54px", align: "right" },
  { key: "op", label: "op · L / slot", width: "132px" },
  { key: "token", label: "token position", width: "minmax(110px, 1.3fr)" },
  { key: "token_id", label: "token id", width: "62px", align: "right" },
  { key: "channel", label: "channel", width: "62px", align: "right" },
  { key: "value", label: "signed adjoint (exact)", width: "160px", align: "right" },
  { key: "sign", label: "sign", width: "64px" },
  { key: "edit", label: "source", width: "96px" },
];

type Extra = {
  row: GradientVolumeRow;
  cell: GradientVolumeCell;
  width: number;
  height: number;
  depth: number;
  value: number | null;
};

function shortText(t: string, n = 16): string {
  const s = String(t ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function signedColor(v: number | null, maxAbs: number, theme: "light" | "dark", selected: boolean): THREE.Color {
  const c = new THREE.Color();
  if (v == null || !Number.isFinite(v)) {
    c.set(theme === "dark" ? "#6b7280" : "#94a3b8");
  } else {
    const t = Math.min(1, Math.sqrt(Math.abs(v) / Math.max(maxAbs, 1e-9)));
    const pos = new THREE.Color(theme === "dark" ? "#f59e0b" : "#c2410c");
    const neg = new THREE.Color(theme === "dark" ? "#60a5fa" : "#1d4ed8");
    const zero = new THREE.Color(theme === "dark" ? "#64748b" : "#cbd5e1");
    c.copy(zero).lerp(v >= 0 ? pos : neg, 0.16 + 0.84 * t);
  }
  if (selected) c.offsetHSL(0, 0.08, theme === "dark" ? 0.2 : -0.14);
  return c;
}

function inferCellId(rowIndex: number, stepId: number, tokenAxisIndex: number, channelAxisIndex: number): string {
  return `bv-${rowIndex}-${stepId}-${tokenAxisIndex}-${channelAxisIndex}`;
}

function VolumeBars({ ctx, theme, maxAbs }: { ctx: SceneContext; theme: "light" | "dark"; maxAbs: number }) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const selectedKey = useMemo(() => Array.from(ctx.selectedIds).sort().join(","), [ctx.selectedIds]);
  const entries = useMemo(() => {
    const out: { id: string; extra: Extra }[] = [];
    for (const it of ctx.items) {
      const ex = it.extra as Extra;
      if (ex && ex.cell && ex.row) out.push({ id: it.id, extra: ex });
    }
    return out;
  }, [ctx.items]);
  const count = Math.max(1, entries.length);

  useLayoutEffect(() => {
    const m = ref.current;
    if (!m) return;
    const o = new THREE.Object3D();
    const hasSel = ctx.selectedIds.size > 0;
    for (let i = 0; i < entries.length; i++) {
      const { id, extra } = entries[i];
      const item = ctx.byId.get(id);
      const w = item?.world ?? [0, 0, 0];
      const isolatedOut = ctx.isolate && hasSel && !ctx.selectedIds.has(id);
      const selected = ctx.selectedIds.has(id) || ctx.primaryId === id;
      if (isolatedOut) {
        o.position.set(w[0], w[1], w[2]);
        o.scale.set(0, 0, 0);
      } else {
        o.position.set(w[0], w[1], w[2]);
        o.scale.set(
          selected ? extra.width * 1.12 : extra.width,
          selected ? extra.height * 1.08 : extra.height,
          selected ? extra.depth * 1.12 : extra.depth,
        );
      }
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
      m.setColorAt(i, signedColor(extra.value, maxAbs, theme, selected));
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    if (m.boundingSphere) m.boundingSphere = null as any;
    try { (m as any).computeBoundingSphere?.(); } catch {}
    invalidate();
  }, [entries, ctx.items, ctx.byId, ctx.selectedIds, selectedKey, ctx.primaryId, ctx.isolate, theme, maxAbs, invalidate]);

  if (entries.length === 0) return null;

  const hitId = (e: ThreeEvent<MouseEvent> | ThreeEvent<PointerEvent>): string | null => {
    const hit = pickHit(e, ctx.clip, ref.current, "instances");
    if (!hit || hit.instanceId === undefined) return null;
    const row = entries[hit.instanceId];
    if (!row) return null;
    if (ctx.isolate && ctx.selectedIds.size > 0 && !ctx.selectedIds.has(row.id)) return null;
    return row.id;
  };
  const onClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (!isClickGesture(e)) return;
    const id = hitId(e);
    if (id) ctx.onPick(id, additiveFromEvent(e));
  };
  const onDoubleClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    const id = hitId(e);
    if (id) ctx.onFocusPick(id);
  };
  const onPointerMove = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    ctx.onHover(hitId(e));
  };

  return (
    <instancedMesh
      key={`gradient-volume-${count}`}
      ref={ref}
      args={[undefined as any, undefined as any, count]}
      frustumCulled={false}
      renderOrder={2}
      onClick={onClick}
      onDoubleClick={onDoubleClick}
      onPointerMove={onPointerMove}
      onPointerOut={() => ctx.onHover(null)}
    >
      <boxGeometry args={[1, 1, 1]} />
      <meshLambertMaterial transparent opacity={0.94} />
    </instancedMesh>
  );
}

function GradientVolumeScene({
  ctx,
  theme,
  maxAbs,
}: {
  ctx: SceneContext;
  theme: "light" | "dark";
  maxAbs: number;
}) {
  const bounds = useMemo(() => {
    let mx = 1;
    for (const it of ctx.items) {
      const w = it.world;
      mx = Math.max(mx, Math.abs(w[0]) + 1, Math.abs(w[1]) + 1, Math.abs(w[2]) + 1);
    }
    return mx;
  }, [ctx.items]);
  return (
    <>
      <ambientLight intensity={0.84} />
      <directionalLight position={[8, 16, 10]} intensity={1.15} />
      <directionalLight position={[-8, -10, -6]} intensity={0.35} />
      <gridHelper
        args={[Math.max(6, bounds * 2.1), 12, theme === "dark" ? "#3a4354" : "#c7ccd4", theme === "dark" ? "#262b36" : "#e3e6eb"]}
      />
      <VolumeBars ctx={ctx} theme={theme} maxAbs={maxAbs} />
    </>
  );
}

export function gradientVolumeCells(volume: AnyRec | null | undefined): GradientVolumeCell[] {
  const out: GradientVolumeCell[] = [];
  if (!volume || !Array.isArray(volume.rows)) return out;
  const tokenVals: AnyRec[] = volume.axes?.token?.values || [];
  const channelVals: AnyRec[] = volume.axes?.channel?.values || [];
  for (const row of volume.rows as GradientVolumeRow[]) {
    const tokens = row.tokens || [];
    const cells = row.cells || [];
    for (const cellArr of cells) {
      if (!Array.isArray(cellArr) || cellArr.length < 3) continue;
      const ti = Number(cellArr[0]);
      const ci = Number(cellArr[1]);
      const val = cellArr[2] === null || cellArr[2] === undefined ? null : Number(cellArr[2]);
      const exact = String(cellArr[3] ?? (val === null ? "nonfinite" : String(val)));
      const tokenAxis = tokenVals[ti] || { index: ti };
      const channelAxis = channelVals[ci] || { channel: ci };
      const tokenInfo = tokens[ti] || null;
      const tokenPosition = Number(tokenAxis.index ?? ti);
      const tokenId = tokenInfo && tokenInfo.token_id !== null && tokenInfo.token_id !== undefined ? Number(tokenInfo.token_id) : null;
      const tokenText = tokenInfo?.text ?? tokenInfo?.piece ?? `pos ${tokenPosition}`;
      const tokenPiece = tokenInfo?.piece ?? "";
      out.push({
        id: inferCellId(Number(row.row_index), Number(row.step_id), ti, ci),
        row_index: Number(row.row_index),
        step_id: Number(row.step_id),
        node_id: Number(row.node_id),
        operation: String(row.operation),
        source_layer: Number(row.source_layer),
        slot: Number(row.slot),
        occurrence: Number(row.occurrence),
        forward_index: Number(row.forward_index),
        pre_edited: Boolean(row.pre_edited),
        row_label: String(row.label),
        token_axis_index: ti,
        token_position: tokenPosition,
        token_id: tokenId,
        token_text: String(tokenText),
        token_piece: String(tokenPiece),
        channel_axis_index: ci,
        channel: Number(channelAxis.channel ?? ci),
        value: val !== null && Number.isFinite(val) ? val : null,
        exact,
      });
    }
  }
  return out;
}

export function BackwardGradientVolume3D({
  volume,
  theme,
  selectedCellId,
  onSelectCell,
  onClearSelection,
  scope,
  currentRevision,
  height = 350,
}: {
  volume: AnyRec | null | undefined;
  theme: "light" | "dark";
  selectedCellId: string | null;
  onSelectCell: (cell: GradientVolumeCell | null, additive?: boolean) => void;
  onClearSelection?: () => void;
  scope?: ViewportScope | null;
  currentRevision?: number;
  height?: number;
}) {
  const cells = useMemo(() => gradientVolumeCells(volume), [volume]);
  const tokenValues: AnyRec[] = volume?.axes?.token?.values || [];
  const channelValues: AnyRec[] = volume?.axes?.channel?.values || [];
  const rows: GradientVolumeRow[] = volume?.rows || [];
  const Tn = Math.max(1, tokenValues.length);
  const Cn = Math.max(1, channelValues.length);
  const Rn = Math.max(1, rows.length);
  const sx = Math.min(1.1, 6.2 / Tn);
  const sz = Math.min(0.72, 4.8 / Cn);
  const sy = Math.min(0.95, 6.6 / Rn);
  const maxAbs = useMemo(() => {
    const fromTotals = Number(volume?.totals?.max_abs);
    if (Number.isFinite(fromTotals) && fromTotals > 0) return fromTotals;
    let mx = 0;
    for (const c of cells) {
      if (c.value !== null && Number.isFinite(c.value)) mx = Math.max(mx, Math.abs(c.value));
    }
    return mx > 0 ? mx : 1e-9;
  }, [cells, volume?.totals?.max_abs]);

  const itemData = useMemo(() => {
    const items: ViewportItem[] = [];
    const byCellId = new Map<string, GradientVolumeCell>();
    const rowPos = new Map<number, number>();
    const rowByIndex = new Map<number, GradientVolumeRow>();
    rows.forEach((r, i) => {
      rowPos.set(Number(r.row_index), i);
      rowByIndex.set(Number(r.row_index), r);
    });
    for (const cell of cells) {
      const row = rowByIndex.get(cell.row_index);
      if (!row) continue;
      const ri = rowPos.get(cell.row_index) ?? 0;
      const x = (cell.token_axis_index - (Tn - 1) / 2) * sx;
      const z = (cell.channel_axis_index - (Cn - 1) / 2) * sz;
      const y0 = (ri - (Rn - 1) / 2) * sy;
      const v = cell.value;
      const sign = v === null ? 0 : v >= 0 ? 1 : -1;
      const mag = v === null ? 1 : Math.min(1, Math.abs(v) / maxAbs);
      const h = v === null ? sy * 0.18 : Math.max(sy * 0.10, sy * (0.12 + 0.62 * mag));
      const barY = v === null ? y0 : y0 + (sign === 0 ? 0 : sign * h * 0.5);
      const width = Math.max(0.03, sx * 0.56);
      const depth = Math.max(0.03, sz * 0.62);
      const tokenText = cell.token_text;
      const tokenLabel = `#${cell.token_position} ${shortText(tokenText, 14)}`;
      const signLabel = v === null ? "nonfinite" : v > 0 ? "positive ↑" : v < 0 ? "negative ↓" : "zero";
      const source = cell.pre_edited ? "pre-edit adjoint" : "executed adjoint";
      const label = `row ${cell.row_index} · ${cell.row_label} · token ${tokenLabel}${cell.token_id !== null ? ` (id ${cell.token_id})` : ""} · channel ${cell.channel} · upstream adjoint = ${cell.exact} · ${signLabel}${cell.pre_edited ? " · pre-accumulation edit applied" : ""}`;
      const extra: Extra = { row, cell, width, height: h, depth, value: v };
      byCellId.set(cell.id, cell);
      items.push({
        id: cell.id,
        world: [x, barY, z],
        label,
        value: v,
        extra,
        cells: [
          `#${cell.row_index} ${cell.row_label}`,
          cell.step_id,
          `${cell.operation} · L${cell.source_layer}/s${cell.slot}${cell.occurrence ? `#${cell.occurrence + 1}` : ""}`,
          tokenLabel,
          cell.token_id ?? "—",
          cell.channel,
          cell.exact,
          signLabel,
          source,
        ],
        searchText: `${cell.id} row ${cell.row_index} step ${cell.step_id} ${cell.operation} layer L${cell.source_layer} slot ${cell.slot} occurrence ${cell.occurrence} token pos ${cell.token_position} id ${cell.token_id ?? ""} text ${tokenText} channel ${cell.channel} value ${cell.exact} ${signLabel} ${source}`,
      });
    }
    return { items, byCellId };
  }, [cells, rows, tokenValues, Tn, Cn, Rn, sx, sy, sz, maxAbs]);

  const scopeKey = viewportScopeKey(scope, currentRevision);
  const externalPrimaryId = selectedCellId && itemData.byCellId.has(selectedCellId) ? selectedCellId : null;
  const selection = useViewportSelection({
    scopeKey,
    items: itemData.items,
    externalPrimaryId,
    onPrimaryChange: (id, meta) => {
      if (!id) {
        onClearSelection?.();
      } else {
        onSelectCell(itemData.byCellId.get(id) ?? null, !!meta.additive);
      }
    },
  });

  const defaultCamera = useMemo<{ position: [number, number, number]; target: [number, number, number]; fov: number }>(() => {
    const span = Math.max(Tn * sx, Cn * sz, Rn * sy, 3);
    return { position: [span * 0.98, span * 0.95, span * 1.35], target: [0, 0, 0], fov: 42 };
  }, [Tn, sx, Cn, sz, Rn, sy]);

  const renderScene = useCallback(
    (ctx: SceneContext) => (
      <GradientVolumeScene ctx={ctx} theme={theme === "dark" ? "dark" : "light"} maxAbs={maxAbs} />
    ),
    [theme, maxAbs],
  );

  const legend = (
    <div className="vp-legend" data-testid="backward-volume-legend">
      <span><span className="swatch" style={{ background: "#1d4ed8" }} /> negative ↓ below row plane</span>
      <span><span className="swatch" style={{ background: "#cbd5e1" }} /> near zero</span>
      <span><span className="swatch" style={{ background: "#c2410c" }} /> positive ↑ above row plane</span>
      <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected / crosshair</span>
    </div>
  );

  const derivedLabels = useMemo(() => {
    const labels: string[] = [];
    if (volume?.labels?.sampling) labels.push(`Sampling policy — ${volume.labels.sampling}`);
    if (volume?.labels?.comparable_axes) labels.push(volume.labels.comparable_axes);
    if (volume?.labels?.true_execution) labels.push(volume.labels.true_execution);
    if (volume?.labels?.no_graph_retention) labels.push(volume.labels.no_graph_retention);
    labels.push(`max |sampled cell| ${maxAbs.toPrecision(4)} · signed bars rise above / fall below each reverse-boundary row plane · exact values in picked bar and linked table`);
    return labels;
  }, [volume?.labels?.sampling, volume?.labels?.comparable_axes, volume?.labels?.true_execution, volume?.labels?.no_graph_retention, maxAbs]);

  return (
    <Viewport
      viewKey="backward-gradient-volume"
      sceneKind="backward-gradient"
      title="Signed gradient volume · residual adjoints (reverse layer/slot boundary × token × channel)"
      items={itemData.items}
      columns={COLUMNS}
      selectedIds={selection.selectedIds}
      primaryId={selection.primaryId}
      onSelect={(id, additive, source) => selection.select(id, additive, source)}
      onClearSelection={() => selection.clear("clear")}
      renderScene={renderScene}
      theme={theme === "dark" ? "dark" : "light"}
      defaultCamera={defaultCamera}
      height={height}
      axisLabels={[
        "token position (context index)",
        "reverse layer/slot boundary (computed residual adjoint · signed bar ↑/↓)",
        "hidden channel (fixed exact sample)",
      ]}
      legend={legend}
      scope={scope}
      currentRevision={currentRevision}
      scopeNotice={selection.scopeNotice}
      derivedLabels={derivedLabels}
      tableLabel={`Signed gradient volume cells · reverse boundary × token × channel (exact signed upstream adjoints from already-executed steps; table is the keyboard/pick fallback)`}
      searchPlaceholder="filter cells (row, step, op, layer, token, channel, value, sign…)"
    />
  );
}
