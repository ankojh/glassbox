import { useCallback, useLayoutEffect, useMemo, useRef } from "react";
import { ThreeEvent, useThree } from "@react-three/fiber";
import * as THREE from "three";
import type { ViewportScope } from "../store";
import { viewportScopeKey } from "../store";
import { fmt, getRamp, gradientCss } from "../lib/color";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import { useViewportSelection } from "./viewport/selection";
import { additiveFromEvent, isClickGesture, pickHit } from "./viewport/picking";

export type MultimodalPatch = {
  patch_id: number;
  label: string;
  row: number;
  col: number;
  pixel_bbox: number[];
  included: boolean;
  masked: boolean;
  decoder_position: number | null;
  pos_coords: number[];
  projection_norm: number;
  encoder_output_norm: number;
  connector_output_norm: number;
  world: [number, number, number];
  selected?: boolean;
};

type Props = {
  patches: MultimodalPatch[];
  selectedPatch: number;
  onSelectPatch: (patchId: number) => void;
  theme: "light" | "dark";
  scope?: ViewportScope | null;
  currentRevision?: number;
  height?: number;
  bindingDigest?: string | null;
};

const COLUMNS: ViewportColumn[] = [
  { key: "patch", label: "patch", width: "66px" },
  { key: "row", label: "row", width: "38px", align: "right" },
  { key: "col", label: "col", width: "38px", align: "right" },
  { key: "mask", label: "mask", width: "56px" },
  { key: "pos", label: "decoder pos", width: "72px", align: "right" },
  { key: "pn", label: "proj norm", width: "74px", align: "right", title: "derived L2 norm of patch projection" },
  { key: "en", label: "enc norm", width: "74px", align: "right", title: "derived L2 norm of vision encoder output" },
  { key: "cn", label: "conn norm", width: "78px", align: "right", title: "derived L2 norm of connector output" },
  { key: "world", label: "world (x, y, z)", width: "150px", title: "x=patch column, y=connector norm, z=patch row" },
  { key: "coords", label: "pos coords", width: "98px" },
];

function PatchScene({
  ctx, patches, theme,
}: {
  ctx: SceneContext;
  patches: MultimodalPatch[];
  theme: "light" | "dark";
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const n = Math.max(1, patches.length);
  const maxNorm = useMemo(() => Math.max(1e-6, ...patches.map((p) => Number(p.connector_output_norm) || 0)), [patches]);

  useLayoutEffect(() => {
    const m = ref.current;
    if (!m) return;
    const o = new THREE.Object3D();
    const c = new THREE.Color();
    const ramp = getRamp("seq");
    const hasSel = ctx.selectedIds.size > 0;
    for (let i = 0; i < patches.length; i++) {
      const p = patches[i];
      const id = `mm-patch|${p.patch_id}`;
      const hidden = ctx.isolate && hasSel && !ctx.selectedIds.has(id);
      const h = Math.max(0.06, Number(p.connector_output_norm) || 0);
      o.position.set(Number(p.col), h / 2, Number(p.row));
      o.scale.set(hidden ? 0 : 0.78, hidden ? 0 : h, hidden ? 0 : 0.78);
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
      if (ctx.selectedIds.has(id)) {
        c.set(id === ctx.primaryId ? "#f07a1a" : "#f0b45a");
      } else if (p.masked) {
        c.set(theme === "dark" ? "#475569" : "#cbd5e1");
      } else {
        const v = Math.min(1, Math.max(0, (Number(p.connector_output_norm) || 0) / maxNorm));
        const rgb = ramp(0.2 + 0.8 * v);
        c.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace);
      }
      m.setColorAt(i, c);
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    if (m.boundingSphere) m.boundingSphere = null as any;
    try { (m as any).computeBoundingSphere?.(); } catch {}
    invalidate();
  }, [patches, theme, ctx.selectedIds, ctx.primaryId, ctx.isolate, maxNorm, invalidate]);

  const hitId = (e: ThreeEvent<MouseEvent> | ThreeEvent<PointerEvent>): string | null => {
    const hit = pickHit(e, ctx.clip, ref.current, "instances");
    if (!hit || hit.instanceId === undefined) return null;
    const i = hit.instanceId;
    if (i < 0 || i >= patches.length) return null;
    const id = `mm-patch|${patches[i].patch_id}`;
    if (ctx.isolate && ctx.selectedIds.size > 0 && !ctx.selectedIds.has(id)) return null;
    return id;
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
    <>
      <ambientLight intensity={0.85} />
      <directionalLight position={[6, 10, 8]} intensity={1.1} />
      <gridHelper args={[5, 5, theme === "dark" ? "#334155" : "#cbd5e1", theme === "dark" ? "#1e293b" : "#e2e8f0"]} position={[1.5, 0, 1.5]} />
      <instancedMesh
        ref={ref}
        args={[undefined as any, undefined as any, n]}
        frustumCulled={false}
        onClick={onClick}
        onDoubleClick={onDoubleClick}
        onPointerMove={onPointerMove}
        onPointerOut={() => ctx.onHover(null)}
      >
        <boxGeometry args={[1, 1, 1]} />
        <meshLambertMaterial />
      </instancedMesh>
    </>
  );
}

export default function Multimodal3D(props: Props) {
  const {
    patches, selectedPatch, onSelectPatch, theme, scope, currentRevision, height = 340, bindingDigest,
  } = props;
  const items = useMemo<ViewportItem[]>(() => patches.map((p) => {
    const w = p.world || [p.col, p.connector_output_norm, p.row];
    return {
      id: `mm-patch|${p.patch_id}`,
      world: [Number(w[0]), Number(w[1]), Number(w[2])] as [number, number, number],
      label: `patch ${p.patch_id} row ${p.row} col ${p.col} ${p.masked ? "masked" : "included"} · connector norm ${fmt(p.connector_output_norm, 4)} · world (${fmt(p.col, 2)}, ${fmt(p.connector_output_norm, 4)}, ${fmt(p.row, 2)})`,
      value: p.connector_output_norm,
      cells: [
        `${p.label} (#${p.patch_id})`,
        p.row,
        p.col,
        p.masked ? "masked" : "included",
        p.decoder_position ?? "—",
        fmt(p.projection_norm, 4),
        fmt(p.encoder_output_norm, 4),
        fmt(p.connector_output_norm, 4),
        `(${fmt(w[0], 2)}, ${fmt(w[1], 4)}, ${fmt(w[2], 2)})`,
        `[${fmt(p.pos_coords?.[0], 3)}, ${fmt(p.pos_coords?.[1], 3)}]`,
      ],
      searchText: `patch ${p.patch_id} row ${p.row} col ${p.col} ${p.masked ? "masked" : "included"} decoder position ${p.decoder_position ?? ""} norm ${p.connector_output_norm}`,
      extra: { patchId: p.patch_id },
    };
  }), [patches]);

  const byId = useMemo(() => new Map(items.map((it) => [it.id, it])), [items]);
  const scopeKey = `${viewportScopeKey(scope, currentRevision)}|tg:${bindingDigest ?? "none"}|sel:${selectedPatch}`;
  const externalPrimaryId = byId.has(`mm-patch|${selectedPatch}`) ? `mm-patch|${selectedPatch}` : null;
  const selection = useViewportSelection({
    scopeKey,
    items,
    externalPrimaryId,
    onPrimaryChange: (id) => {
      if (!id) return;
      const it = byId.get(id);
      if (it) onSelectPatch(Number(it.extra.patchId));
    },
  });
  const defaultCamera = useMemo(
    () => ({ position: [6.5, 7.5, 9.0] as [number, number, number], target: [1.5, 1.4, 1.5] as [number, number, number], fov: 48 }),
    [],
  );
  const derivedLabels = useMemo(
    () => [
      "y height = connector output L2 norm (derived in Python); x = patch column, z = patch row",
      "world coordinate in every row is exact backend-derived [col, connector_output_norm, row]",
      bindingDigest ? `bound to connector digest ${String(bindingDigest).slice(0, 12)}…` : "connector binding unavailable",
    ],
    [bindingDigest],
  );
  const renderScene = useCallback(
    (ctx: SceneContext) => <PatchScene ctx={ctx} patches={patches} theme={theme} />,
    [patches, theme],
  );
  const legend = (
    <div className="vp-legend">
      <span><span className="ramp" style={{ background: gradientCss("seq") }} /> connector output norm</span>
      <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected patch</span>
      <span><span className="swatch" style={{ background: theme === "dark" ? "#475569" : "#cbd5e1" }} /> masked patch</span>
    </div>
  );
  return (
    <Viewport
      viewKey="multimodal-patches"
      sceneKind="multimodal"
      title="Image patch 3D viewport"
      items={items}
      columns={COLUMNS}
      selectedIds={selection.selectedIds}
      primaryId={selection.primaryId}
      onSelect={(id, additive, source) => selection.select(id, additive, source)}
      onClearSelection={() => selection.clear("clear")}
      renderScene={renderScene}
      theme={theme}
      defaultCamera={defaultCamera}
      height={height}
      axisLabels={["patch col", "connector norm", "patch row"]}
      legend={legend}
      hud="patch grid 4×4"
      scope={scope}
      currentRevision={currentRevision}
      scopeNotice={selection.scopeNotice}
      derivedLabels={derivedLabels}
      tableLabel="Patch grid (16 patches; exact tensor norms and 3D coordinates derived in Python, bound to connector revision)"
      searchPlaceholder="filter patches (row, col, masked, position…)"
    />
  );
}
