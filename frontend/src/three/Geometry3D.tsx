import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { ThreeEvent, useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import type { ViewportScope } from "../store";
import { additiveFromEvent, isClickGesture, pickHit } from "./viewport/picking";
import type { Geometry3DResponse } from "../geometry/api";

type Props = {
  data: Geometry3DResponse;
  scope?: ViewportScope | null;
  currentRevision?: number;
  theme: "light" | "dark";
  selectedIds: string[];
  primaryId: string | null;
  onSelect: (id: string, additive: boolean) => void;
  onClearSelection: () => void;
  lassoMode?: boolean;
  onLasso?: (ids: string[]) => void;
  height?: number;
};

const COLUMNS: ViewportColumn[] = [
  { key: "kind", label: "kind", width: "78px" },
  { key: "token", label: "token", width: "minmax(84px, 1.2fr)" },
  { key: "uid", label: "uid / tok#", width: "70px", align: "right" },
  { key: "slot", label: "slot / slot_id", width: "118px" },
  { key: "layer", label: "layer", width: "48px", align: "right" },
  { key: "state", label: "state", width: "104px" },
  { key: "x", label: "axis 0", width: "78px", align: "right" },
  { key: "y", label: "axis 1", width: "78px", align: "right" },
  { key: "z", label: "axis 2", width: "78px", align: "right" },
  { key: "err", label: "proj err", width: "78px", align: "right" },
  { key: "prov", label: "provenance", width: "128px" },
];

function fmtNum(v: any, digits = 5): string {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number") return String(v);
  if (!Number.isFinite(v)) return v > 0 ? "∞" : v < 0 ? "−∞" : "NaN";
  if (Object.is(v, -0)) return "0";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return `${v > 0 ? "" : "−"}${Math.abs(v).toExponential(Math.max(1, digits - 1))}`;
  const s = String(Number(v.toPrecision(digits)));
  return v < 0 ? `−${s.replace("-", "")}` : s;
}

function shortText(t: any, n = 16): string {
  const s = String(t ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function provenanceShort(p: any): string {
  const s = String(p ?? "");
  if (s === "recorded_pass_replay") return "recorded replay";
  if (s === "intervention_forecast") return "forecast (isolated)";
  if (s === "model_weight_embedding_row") return "embedding table row";
  return s || "—";
}

type PointExtra = {
  point: Record<string, any>;
  kind: string;
  tokenUid: number | null;
};

function PointInstances({
  ctx,
  theme,
  radius,
}: {
  ctx: SceneContext;
  theme: "light" | "dark";
  radius: number;
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const entries = useMemo(() => {
    const out: { id: string; extra: PointExtra }[] = [];
    for (const it of ctx.items) {
      const ex = it.extra as PointExtra;
      if (ex) out.push({ id: it.id, extra: ex });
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
      const selected = ctx.selectedIds.has(id);
      const primary = ctx.primaryId === id;
      const scale = isolatedOut ? 0 : radius * (primary ? 1.65 : selected ? 1.35 : 1);
      o.position.set(w[0], w[1], w[2]);
      o.scale.set(scale, scale, scale);
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
      let c: THREE.Color;
      if (primary) c = new THREE.Color("#f07a1a");
      else if (selected) c = new THREE.Color(theme === "dark" ? "#fdba74" : "#ea580c");
      else if (extra.point.provenance === "intervention_forecast") c = new THREE.Color(theme === "dark" ? "#f472b6" : "#be185d");
      else if (extra.kind === "vocab") c = new THREE.Color(theme === "dark" ? "#94a3b8" : "#64748b");
      else if (extra.kind === "embed") c = new THREE.Color(theme === "dark" ? "#38bdf8" : "#0284c7");
      else c = new THREE.Color(theme === "dark" ? "#a78bfa" : "#7c3aed");
      m.setColorAt(i, c);
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    if (m.boundingSphere) m.boundingSphere = null as any;
    try { (m as any).computeBoundingSphere?.(); } catch {}
    invalidate();
  }, [entries, ctx.items, ctx.byId, ctx.selectedIds, ctx.primaryId, ctx.isolate, theme, radius, invalidate]);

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
      key={`geom-points-${count}`}
      ref={ref}
      args={[undefined as any, undefined as any, count]}
      frustumCulled={false}
      onClick={onClick}
      onDoubleClick={onDoubleClick}
      onPointerMove={onPointerMove}
      onPointerOut={() => ctx.onHover(null)}
    >
      <sphereGeometry args={[1, 12, 10]} />
      <meshLambertMaterial transparent opacity={0.96} />
    </instancedMesh>
  );
}

function TrajectoryLines({
  data,
  ctx,
  theme,
  scale,
}: {
  data: Geometry3DResponse;
  ctx: SceneContext;
  theme: "light" | "dark";
  scale: number;
}) {
  const coordMap = useMemo(() => {
    const m = new Map<string, [number, number, number]>();
    for (const p of data.points || []) {
      const c = p.coordinates;
      if (p.id && Array.isArray(c) && c.length === 3 && c.every((x: any) => typeof x === "number" && Number.isFinite(x))) {
        m.set(String(p.id), [c[0] * scale, c[1] * scale, c[2] * scale]);
      }
    }
    return m;
  }, [data.points, scale]);
  const selectedUids = useMemo(() => {
    const s = new Set<number>();
    for (const id of ctx.selectedIds) {
      const it = ctx.byId.get(id);
      const ex = it?.extra as PointExtra | undefined;
      if (ex && ex.tokenUid != null) s.add(Number(ex.tokenUid));
    }
    return s;
  }, [ctx.selectedIds, ctx.byId]);
  const trajectoryCount = (data.trajectories || []).length;
  const geometry = useMemo(() => {
    const positions: number[] = [];
    const colors: number[] = [];
    const trajs = data.trajectories || [];
    const highlight = selectedUids.size > 0;
    trajs.forEach((tr: any, ti: number) => {
      const uid = Number(tr.token_uid);
      const isSel = selectedUids.has(uid);
      const base = new THREE.Color();
      base.setHSL((0.55 + (ti * 0.137) % 0.42) % 1, 0.62, theme === "dark" ? 0.68 : 0.42);
      const col = isSel ? new THREE.Color("#f07a1a") : base;
      for (const seg of tr.segments || []) {
        const a = coordMap.get(String(seg.from));
        const b = coordMap.get(String(seg.to));
        if (!a || !b) continue;
        positions.push(a[0], a[1], a[2], b[0], b[1], b[2]);
        const opacityScale = highlight && !isSel ? 0.45 : 1.0;
        colors.push(col.r * opacityScale, col.g * opacityScale, col.b * opacityScale, col.r * opacityScale, col.g * opacityScale, col.b * opacityScale);
      }
    });
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(positions.length ? positions : [0, 0, 0, 0, 0, 0], 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(colors.length ? colors : [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], 3));
    return geo;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data.trajectories, coordMap, selectedUids, theme, trajectoryCount]);
  useEffect(() => () => { geometry.dispose(); }, [geometry]);
  if (!trajectoryCount) return null;
  return (
    <lineSegments geometry={geometry} frustumCulled={false}>
      <lineBasicMaterial vertexColors transparent opacity={0.92} depthWrite={false} />
    </lineSegments>
  );
}

type ScreenPositions = {
  width: number;
  height: number;
  points: Record<string, [number, number, boolean]>;
};

function ScreenTracker({
  ctx,
  screenRef,
}: {
  ctx: SceneContext;
  screenRef: React.MutableRefObject<ScreenPositions | null>;
}) {
  const { camera, gl, size } = useThree();
  const compute = useCallback(() => {
    const el = gl.domElement;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const out: Record<string, [number, number, boolean]> = {};
    for (const it of ctx.items) {
      const w = it.world;
      if (!w || !Number.isFinite(w[0]) || !Number.isFinite(w[1]) || !Number.isFinite(w[2])) continue;
      const v = new THREE.Vector3(w[0], w[1], w[2]).project(camera);
      const sx = (v.x * 0.5 + 0.5) * rect.width;
      const sy = (-v.y * 0.5 + 0.5) * rect.height;
      out[it.id] = [sx, sy, v.z >= -1 && v.z <= 1];
    }
    screenRef.current = { width: rect.width, height: rect.height, points: out };
  }, [ctx.items, camera, gl, screenRef]);
  useLayoutEffect(() => { compute(); }, [compute, size.width, size.height]);
  useFrame(() => { compute(); });
  return null;
}

function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1];
    const xj = poly[j][0], yj = poly[j][1];
    const denom = yj - yi;
    const intersect = ((yi > y) !== (yj > y)) && (x < ((xj - xi) * (y - yi)) / (denom === 0 ? 1e-12 : denom) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

function LassoOverlay({
  screenRef,
  onLasso,
  theme,
}: {
  screenRef: React.MutableRefObject<ScreenPositions | null>;
  onLasso: (ids: string[]) => void;
  theme: "light" | "dark";
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const drawingRef = useRef(false);
  const ptsRef = useRef<[number, number][]>([]);
  const [pts, setPts] = useState<[number, number][]>([]);
  const [dragging, setDragging] = useState(false);
  const local = (e: React.PointerEvent): [number, number] => {
    const r = svgRef.current?.getBoundingClientRect();
    return r ? [e.clientX - r.left, e.clientY - r.top] : [0, 0];
  };
  const onDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    try { e.currentTarget.setPointerCapture(e.pointerId); } catch {}
    drawingRef.current = true;
    const p = local(e);
    ptsRef.current = [p];
    setPts([p]);
    setDragging(true);
  };
  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!drawingRef.current) return;
    e.preventDefault();
    const p = local(e);
    const prev = ptsRef.current[ptsRef.current.length - 1];
    if (prev && Math.hypot(p[0] - prev[0], p[1] - prev[1]) < 2.5) return;
    ptsRef.current = [...ptsRef.current, p];
    setPts(ptsRef.current);
  };
  const finish = (e: React.PointerEvent<SVGSVGElement>, cancel: boolean) => {
    if (!drawingRef.current) return;
    e.preventDefault();
    e.stopPropagation();
    drawingRef.current = false;
    setDragging(false);
    try { e.currentTarget.releasePointerCapture(e.pointerId); } catch {}
    const poly = cancel ? [] : [...ptsRef.current, local(e)];
    ptsRef.current = [];
    setPts([]);
    if (poly.length < 3) return;
    const sp = screenRef.current;
    if (!sp) return;
    const ids: string[] = [];
    for (const [id, xy] of Object.entries(sp.points)) {
      if (!xy[2]) continue;
      if (xy[0] < 0 || xy[1] < 0 || xy[0] > sp.width || xy[1] > sp.height) continue;
      if (pointInPolygon(xy[0], xy[1], poly)) ids.push(id);
    }
    onLasso(ids);
  };
  const stroke = theme === "dark" ? "#fdba74" : "#c2410c";
  const fill = theme === "dark" ? "rgba(253,186,116,0.16)" : "rgba(194,65,12,0.12)";
  return (
    <svg
      ref={svgRef}
      className={`vp-lasso-overlay${dragging ? " dragging" : ""}`}
      data-testid="geom-lasso-overlay"
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={(e) => finish(e, false)}
      onPointerCancel={(e) => finish(e, true)}
      onContextMenu={(e) => e.preventDefault()}
    >
      <rect x={0} y={0} width="100%" height="100%" fill="transparent" pointerEvents="all" />
      {pts.length > 1 && (
        <polygon points={pts.map((p) => `${p[0]},${p[1]}`).join(" ")} fill={fill} stroke={stroke} strokeWidth={2} strokeDasharray={dragging ? "5 3" : undefined} />
      )}
      {pts.length > 0 && <circle cx={pts[0][0]} cy={pts[0][1]} r={3.5} fill={stroke} />}
      <text x={8} y={16} className="vp-lasso-hint" data-testid="geom-lasso-hint">drag a closed polygon to lasso-select points</text>
    </svg>
  );
}

function GeometryScene({
  ctx,
  theme,
  data,
  screenRef,
  span,
  center,
  radius,
  displayScale,
}: {
  ctx: SceneContext;
  theme: "light" | "dark";
  data: Geometry3DResponse;
  screenRef: React.MutableRefObject<ScreenPositions | null>;
  span: number;
  center: [number, number, number];
  radius: number;
  displayScale: number;
}) {
  const gridSize = Math.max(4, span * 2.4);
  return (
    <>
      <ambientLight intensity={0.86} />
      <directionalLight position={[center[0] + span * 1.5, center[1] + span * 2.2, center[2] + span * 1.6]} intensity={1.05} />
      <directionalLight position={[center[0] - span * 1.2, center[1] - span * 1.4, center[2] - span]} intensity={0.32} />
      <gridHelper
        args={[gridSize, 12, theme === "dark" ? "#3a4354" : "#c7ccd4", theme === "dark" ? "#262b36" : "#e3e6eb"]}
        position={[center[0], center[1], center[2]]}
      />
      <TrajectoryLines data={data} ctx={ctx} theme={theme} scale={displayScale} />
      <PointInstances ctx={ctx} theme={theme} radius={radius} />
      <ScreenTracker ctx={ctx} screenRef={screenRef} />
    </>
  );
}

export function Geometry3D(props: Props) {
  const {
    data, scope, currentRevision, theme, selectedIds, primaryId, onSelect, onClearSelection,
    lassoMode = false, onLasso, height = 400,
  } = props;
  const screenRef = useRef<ScreenPositions | null>(null);

  const displayScale = useMemo(() => {
    let mn = [Infinity, Infinity, Infinity];
    let mx = [-Infinity, -Infinity, -Infinity];
    let any = false;
    for (const p of data.points || []) {
      const c = p.coordinates;
      if (!Array.isArray(c) || c.length !== 3 || !c.every((x: any) => typeof x === "number" && Number.isFinite(x))) continue;
      any = true;
      for (let k = 0; k < 3; k++) {
        if (c[k] < mn[k]) mn[k] = c[k];
        if (c[k] > mx[k]) mx[k] = c[k];
      }
    }
    if (!any) return 1;
    const extent = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 0.5);
    return extent > 1e-12 ? 8 / extent : 1;
  }, [data.points]);

  const items = useMemo<ViewportItem[]>(() => {
    const out: ViewportItem[] = [];
    for (const p of data.points || []) {
      const c = p.coordinates;
      if (!Array.isArray(c) || c.length !== 3 || !c.every((x: any) => typeof x === "number" && Number.isFinite(x))) continue;
      const world: [number, number, number] = [c[0] * displayScale, c[1] * displayScale, c[2] * displayScale];
      const tokenText = p.token_text ?? p.text ?? "";
      const uidText = p.kind === "vocab" ? `#${p.token_id}` : String(p.token_uid ?? p.token_id ?? "");
      const slotText = p.kind === "vocab" ? "embedding_table" : `${p.slot} · ${p.slot_id}`;
      const layerText = p.kind === "vocab" ? "—" : p.source_layer != null ? `L${p.source_layer}${p.occurrence > 0 ? `#${p.occurrence + 1}` : ""}` : "embed";
      const state = p.missing ? `missing · ${p.missing_reason ?? ""}` : p.nonfinite ? "nonfinite" : "computed";
      const errText = fmtNum(p.projection_error_norm, 5);
      const provText = provenanceShort(p.provenance);
      const label = `${p.kind} ${shortText(tokenText, 14)} · ${p.kind === "vocab" ? `tok #${p.token_id}` : `uid ${p.token_uid} idx ${p.token_index}`} · ${slotText} · ${state} · [${fmtNum(c[0], 4)}, ${fmtNum(c[1], 4)}, ${fmtNum(c[2], 4)}]`;
      const extra: PointExtra = { point: p, kind: String(p.kind ?? ""), tokenUid: p.token_uid != null ? Number(p.token_uid) : null };
      out.push({
        id: String(p.id),
        world,
        label,
        value: typeof p.projection_error_norm === "number" ? p.projection_error_norm : null,
        extra,
        cells: [
          String(p.kind ?? ""),
          `${shortText(tokenText)}\n${p.token_piece && p.token_piece !== tokenText ? shortText(p.token_piece, 12) : ""}`.trim(),
          uidText,
          slotText,
          layerText,
          state,
          fmtNum(c[0], 5),
          fmtNum(c[1], 5),
          fmtNum(c[2], 5),
          errText,
          provText,
        ],
        searchText: `${p.id} ${p.kind} ${tokenText} ${p.token_piece ?? ""} token ${p.token_id} uid ${p.token_uid ?? ""} index ${p.token_index ?? ""} slot ${p.slot} ${p.slot_id} layer ${p.source_layer} ${state} provenance ${p.provenance} basis ${data.basis_id}`,
      });
    }
    return out;
  }, [data.points, data.basis_id, displayScale]);

  const layout = useMemo(() => {
    if (!items.length) return { span: 2, center: [0, 0, 0] as [number, number, number], radius: 0.04 };
    let mn = [Infinity, Infinity, Infinity];
    let mx = [-Infinity, -Infinity, -Infinity];
    for (const it of items) {
      for (let k = 0; k < 3; k++) {
        if (it.world[k] < mn[k]) mn[k] = it.world[k];
        if (it.world[k] > mx[k]) mx[k] = it.world[k];
      }
    }
    const extent = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 0.5);
    const span = Math.max(extent, 1);
    const center: [number, number, number] = [(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2];
    return { span, center, radius: Math.max(span * 0.017, 0.012) };
  }, [items]);

  const defaultCamera = useMemo<{ position: [number, number, number]; target: [number, number, number]; fov: number }>(() => ({
    position: [layout.center[0] + layout.span * 1.15, layout.center[1] + layout.span * 0.85, layout.center[2] + layout.span * 1.35],
    target: layout.center,
    fov: 42,
  }), [layout]);

  const renderScene = useCallback(
    (ctx: SceneContext) => (
      <GeometryScene
        ctx={ctx}
        theme={theme === "dark" ? "dark" : "light"}
        data={data}
        screenRef={screenRef}
        span={layout.span}
        center={layout.center}
        radius={layout.radius}
        displayScale={displayScale}
      />
    ),
    [theme, data, layout, displayScale],
  );

  const rawDims = data.spec?.raw_dims_resolved ?? data.basis?.raw_dims;
  const axisLabels: [string, string, string] = useMemo(() => {
    if (data.basis?.kind === "raw" && Array.isArray(rawDims)) {
      return [`hidden dim ${rawDims[0]}`, `hidden dim ${rawDims[1]}`, `hidden dim ${rawDims[2]}`];
    }
    const kind = data.basis?.kind ?? "projection";
    return [`axis 0 (${kind})`, `axis 1 (${kind})`, `axis 2 (${kind})`];
  }, [data.basis?.kind, rawDims]);

  const derivedLabels = useMemo(() => {
    const out: string[] = [];
    const basis = data.basis || {};
    const pd = data.projection_diagnostics || {};
    const pe = pd.projection_error || {};
    const ev = basis.explained_variance || {};
    out.push(`basis ${basis.basis_id ?? "—"} · ${basis.kind} · ${data.basis_frozen ? "frozen (explicit)" : "ephemeral auto-fit"} · d_model ${basis.d_model ?? "?"}`);
    out.push(`viewport positions use a uniform display scale ${fmtNum(displayScale, 4)} × projected coordinates so points fit the camera (crosshair reads scaled viewport coordinates; exact projected coordinates and Python original-space distances are shown in the table, panels and lasso/neighbor diagnostics)`);
    if (Array.isArray(rawDims)) out.push(`raw named dimensions [${rawDims.join(", ")}] -> hidden dim ${rawDims[0]} / ${rawDims[1]} / ${rawDims[2]} (mechanical names only)`);
    if (ev.applicable) {
      const ratios = Array.isArray(ev.ratios) ? ev.ratios.map((x: number) => fmtNum(x, 3)).join(" / ") : "—";
      out.push(`centered PCA · explained variance ratios ${ratios} · cumulative(top 3) ${ev.cumulative_3 == null ? "—" : fmtNum(ev.cumulative_3, 3)} · rank ${ev.effective_rank ?? "?"}${ev.zero_variance ? " · zero variance (coincident)" : ""}`);
    } else {
      out.push(`${basis.kind} projection · explained variance not applicable (${ev.reason ?? "not an eigenbasis"})`);
    }
    out.push(`projection error in full d-space · mean ${fmtNum(pe.mean_norm, 4)} · max ${fmtNum(pe.max_norm, 4)} · rms ${fmtNum(pe.rms_norm, 4)} · zero-error points ${pe.zero_error_count ?? 0}/${pe.count ?? 0}`);
    out.push(`provenance: ${data.provenance ?? "—"}${data.provenance === "intervention_forecast" ? " (isolated forecast; recorded baseline kept separate)" : " (bounded recorded replay)"} · no later operations executed`);
    const cov = data.coverage || {};
    out.push(`coverage: tokens [${cov.token_start ?? 0}, ${cov.token_end ?? 0}) of ${cov.token_total ?? 0} · computed ${cov.computed_points ?? 0} · explicit missing ${cov.missing_points ?? 0} · slots ${data.architecture?.slot_count ?? "?"}`);
    if (data.lasso) out.push(`lasso: ${data.lasso.count} point(s) selected${data.lasso.unknown_ids?.length ? ` · ${data.lasso.unknown_ids.length} unknown id(s)` : ""} · original centroid norm ${fmtNum(data.lasso.centroid_original_norm, 4)} · original radius rms ${fmtNum(data.lasso.original_radius_rms, 4)}`);
    return out;
  }, [data, rawDims, displayScale]);

  const legend = (
    <div className="vp-legend geom3d-legend">
      <span><span className="swatch" style={{ background: lighten(theme, "#64748b", "#94a3b8") }} /> vocabulary embedding row</span>
      <span><span className="swatch" style={{ background: lighten(theme, "#0284c7", "#38bdf8") }} /> context embed (slot -1)</span>
      <span><span className="swatch" style={{ background: lighten(theme, "#7c3aed", "#a78bfa") }} /> context residual post slot</span>
      <span><span className="swatch" style={{ background: "#be185d" }} /> forecast (isolated)</span>
      <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected / highlighted path</span>
      <span>lines connect embed → slot 0 → slot 1 → … in graph-plan order (missing steps leave gaps)</span>
    </div>
  );

  const hud = (
    <div className="geom3d-hud">
      <span className="pill accent">basis {String(data.basis_id ?? "—").slice(0, 14)}</span>
      <span className={`pill ${data.provenance === "intervention_forecast" ? "warn" : "ok"}`}>{data.provenance === "intervention_forecast" ? "forecast · isolated" : "recorded replay · bounded"}</span>
      {lassoMode && <span className="pill warn">lasso mode</span>}
    </div>
  );

  const overlay = lassoMode && onLasso ? (
    <LassoOverlay key={`lasso-${theme}-${data.basis_id}-${data.revision}-${data.cursor}`} screenRef={screenRef} onLasso={onLasso} theme={theme === "dark" ? "dark" : "light"} />
  ) : null;

  return (
    <Viewport
      viewKey="embedding-geometry"
      sceneKind="geometry"
      title="Embedding geometry and residual paths 3D viewport"
      items={items}
      columns={COLUMNS}
      selectedIds={selectedIds}
      primaryId={primaryId}
      onSelect={(id, additive) => onSelect(id, additive)}
      onClearSelection={onClearSelection}
      renderScene={renderScene}
      theme={theme === "dark" ? "dark" : "light"}
      defaultCamera={defaultCamera}
      height={height}
      axisLabels={axisLabels}
      legend={legend}
      hud={hud}
      scope={scope}
      currentRevision={currentRevision}
      derivedLabels={derivedLabels}
      tableLabel={`Embedding geometry points · vocab rows + context embed/resid_post hidden vectors in frozen ${data.basis?.kind ?? ""} 3D basis (Python float64 derived; missing points explicit)`}
      searchPlaceholder="filter points (kind, token, uid, slot_id, provenance, state…)"
      overlay={overlay}
    />
  );
}

function lighten(theme: string, light: string, dark: string): string {
  return theme === "dark" ? dark : light;
}

export default Geometry3D;
