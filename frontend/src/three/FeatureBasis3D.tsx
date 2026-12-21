import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { ThreeEvent, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import type { ViewportScope } from "../store";
import { additiveFromEvent, isClickGesture } from "./viewport/picking";

type AnyObj = Record<string, any>;

function num(v: any, digits = 4): string {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number") return String(v);
  if (!Number.isFinite(v)) return v > 0 ? "∞" : v < 0 ? "−∞" : "NaN";
  if (Object.is(v, -0)) return "0";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return `${v > 0 ? "" : "−"}${Math.abs(v).toExponential(Math.max(1, digits - 1))}`;
  const s = String(Number(v.toPrecision(digits)));
  return v < 0 ? `−${s.replace("-", "")}` : s;
}

function short(t: any, n = 18): string {
  const s = String(t ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

export type FeatureTransform = {
  center: [number, number, number];
  spacing: number;
  span: number;
};

function featureCoord(f: AnyObj, coordinates: "decoder" | "encoder"): [number, number, number] | null {
  const raw = coordinates === "encoder" ? f.encoder_coords3d : f.decoder_coords3d;
  if (!Array.isArray(raw) || raw.length !== 3) return null;
  const c = raw.map((v: any) => Number(v));
  if (!c.every((v: number) => Number.isFinite(v))) return null;
  return [c[0], c[1], c[2]];
}

export function featureTransform(features: AnyObj[], coordinates: "decoder" | "encoder"): FeatureTransform {
  const mn = [Infinity, Infinity, Infinity];
  const mx = [-Infinity, -Infinity, -Infinity];
  let any = false;
  for (const f of features) {
    const c = featureCoord(f, coordinates);
    if (!c) continue;
    any = true;
    for (let k = 0; k < 3; k++) {
      if (c[k] < mn[k]) mn[k] = c[k];
      if (c[k] > mx[k]) mx[k] = c[k];
    }
  }
  if (!any) return { center: [0, 0, 0], spacing: 1, span: 2 };
  const center: [number, number, number] = [(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2];
  const span = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 0);
  const spacing = span > 1e-9 ? Math.max(0.16, Math.min(1.15, 6.2 / span)) : 1;
  return { center, spacing, span };
}

function worldOf(f: AnyObj, coordinates: "decoder" | "encoder", transform: FeatureTransform): [number, number, number] {
  const c = featureCoord(f, coordinates) ?? [0, 0, 0];
  return [
    (c[0] - transform.center[0]) * transform.spacing,
    (c[1] - transform.center[1]) * transform.spacing,
    (c[2] - transform.center[2]) * transform.spacing,
  ];
}

function featureColor(f: AnyObj, theme: "light" | "dark", primary: boolean, selected: boolean): THREE.Color {
  if (primary) return new THREE.Color("#f07a1a");
  if (selected) return new THREE.Color(theme === "dark" ? "#fdba74" : "#ea580c");
  if (f.dead) return new THREE.Color(theme === "dark" ? "#64748b" : "#94a3b8");
  return new THREE.Color(theme === "dark" ? "#38bdf8" : "#0284c7");
}

const COLUMNS: ViewportColumn[] = [
  { key: "feature", label: "feature", width: "68px", align: "right" },
  { key: "active", label: "active frac (train)", width: "104px", align: "right" },
  { key: "maxact", label: "max act", width: "78px", align: "right" },
  { key: "dead", label: "dead", width: "54px" },
  { key: "enc", label: "encoder norm", width: "92px", align: "right" },
  { key: "dec", label: "decoder norm", width: "92px", align: "right" },
  { key: "hyp", label: "user hypothesis (unverified)", width: "minmax(120px, 1.5fr)" },
];

type FeatureExtra = { feature: AnyObj };

function FeatureScene({
  ctx, theme, transform, coordinates,
}: {
  ctx: SceneContext;
  theme: "light" | "dark";
  transform: FeatureTransform;
  coordinates: "decoder" | "encoder";
}) {
  const invalidate = useThree((s) => s.invalidate);
  const entries = useMemo(() => {
    const out: { id: string; feature: AnyObj; featureId: number }[] = [];
    for (let i = 0; i < ctx.items.length; i++) {
      const it = ctx.items[i];
      const ex = it.extra as FeatureExtra | undefined;
      if (ex) out.push({ id: it.id, feature: ex.feature, featureId: Number(ex.feature.feature_id ?? i) });
    }
    return out;
  }, [ctx.items]);
  const lineGeo = useMemo(() => {
    const positions: number[] = [];
    for (const e of entries) {
      const it = ctx.byId.get(e.id);
      if (!it) continue;
      const w = it.world;
      positions.push(0, 0, 0, w[0], w[1], w[2]);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(positions.length ? positions : [0, 0, 0, 0, 0, 0], 3));
    return g;
  }, [entries, ctx.byId]);
  useEffect(() => () => { lineGeo.dispose(); }, [lineGeo]);
  const base = Math.max(0.11, transform.spacing * 0.17);
  return (
    <group>
      <lineSegments geometry={lineGeo}>
        <lineBasicMaterial color={theme === "dark" ? "#475569" : "#94a3b8"} transparent opacity={0.45} />
      </lineSegments>
      <mesh>
        <sphereGeometry args={[Math.max(0.045, base * 0.38), 10, 8]} />
        <meshLambertMaterial color={theme === "dark" ? "#cbd5e1" : "#64748b"} />
      </mesh>
      {entries.map(({ id, feature, featureId }) => {
        const item = ctx.byId.get(id);
        if (!item) return null;
        const selected = ctx.selectedIds.has(id);
        const primary = ctx.primaryId === id;
        const isolatedOut = ctx.isolate && ctx.selectedIds.size > 0 && !selected;
        const radius = base * (primary ? 1.75 : selected ? 1.42 : 1);
        if (isolatedOut) return null;
        const color = featureColor(feature, theme, primary, selected);
        const onPick = (e: ThreeEvent<MouseEvent>) => {
          e.stopPropagation();
          if (!isClickGesture(e)) return;
          ctx.onPick(id, additiveFromEvent(e));
        };
        return (
          <mesh
            key={id}
            position={item.world as [number, number, number]}
            onClick={onPick}
            onDoubleClick={(e: ThreeEvent<MouseEvent>) => { e.stopPropagation(); ctx.onFocusPick(id); }}
            onPointerMove={(e: ThreeEvent<PointerEvent>) => { e.stopPropagation(); ctx.onHover(id); }}
            onPointerOut={() => ctx.onHover(null)}
            userData={{ featureId }}
          >
            <sphereGeometry args={[radius, 18, 14]} />
            <meshLambertMaterial color={color} />
          </mesh>
        );
      })}
    </group>
  );
}

export function FeatureBasis3D(props: {
  features: AnyObj[];
  coordinates: "decoder" | "encoder";
  scope?: ViewportScope | null;
  currentRevision?: number;
  theme: "light" | "dark";
  selectedIds: string[];
  primaryId: string | null;
  onSelect: (id: string, additive: boolean) => void;
  onClearSelection: () => void;
  height?: number;
}) {
  const {
    features, coordinates, scope, currentRevision, theme,
    selectedIds, primaryId, onSelect, onClearSelection, height = 360,
  } = props;
  const transform = useMemo(() => featureTransform(features, coordinates), [features, coordinates]);
  const items = useMemo<ViewportItem[]>(() => features.map((f) => {
    const fid = Number(f.feature_id);
    const id = `f${fid}`;
    const hypTxt = f.hypothesis?.text ? `${String(f.hypothesis.text)} (hypothesis)` : "—";
    const activePct = `${num((Number(f.active_fraction_train ?? 0) * 100), 4)}%`;
    return {
      id,
      world: worldOf(f, coordinates, transform),
      label: `feature f${fid} · active ${activePct} (train) · dead ${f.dead ? "yes" : "no"} · encoder norm ${num(f.encoder_norm, 4)} · decoder norm ${num(f.decoder_norm, 4)}${f.hypothesis?.text ? ` · hypothesis: ${short(f.hypothesis.text, 32)}` : ""}`,
      value: Number(f.active_fraction_train ?? 0),
      extra: { feature: f } as FeatureExtra,
      cells: [
        `f${fid}`,
        activePct,
        num(f.max_activation_train, 4),
        f.dead ? "yes" : "no",
        num(f.encoder_norm, 4),
        num(f.decoder_norm, 4),
        hypTxt,
      ],
      searchText: `f${fid} feature ${fid} active ${activePct} dead ${f.dead ? "yes" : "no"} ${hypTxt} ${coordinates}`,
    };
  }), [features, coordinates, transform]);

  const defaultCamera = useMemo(() => ({
    position: [Math.max(3.8, transform.span * transform.spacing * 0.85), Math.max(3.0, transform.span * transform.spacing * 0.55), Math.max(4.6, transform.span * transform.spacing * 1.0)] as [number, number, number],
    target: [0, 0, 0] as [number, number, number],
    fov: 44,
  }), [transform]);

  const renderScene = useCallback(
    (ctx: SceneContext) => (
      <FeatureScene ctx={ctx} theme={theme} transform={transform} coordinates={coordinates} />
    ),
    [theme, transform, coordinates],
  );

  return (
    <Viewport
      viewKey={`feature-basis-${coordinates}`}
      sceneKind="feature-basis"
      title={`Sparse-autoencoder feature basis (${coordinates} weight vectors projected to 3D)`}
      items={items}
      columns={COLUMNS}
      selectedIds={selectedIds}
      primaryId={primaryId}
      onSelect={(id, additive) => onSelect(id, additive)}
      onClearSelection={onClearSelection}
      renderScene={renderScene}
      theme={theme}
      defaultCamera={defaultCamera}
      height={height}
      axisLabels={["axis 0 (derived)", "axis 1 (derived)", "axis 2 (derived)"]}
      legend={(
        <span className="small faint">
          points = SAE features ({coordinates} weight vectors projected by canonicalized SVD axes, derived); click a point or table row to select;
          <span className="pill">dead</span> features never activate on train samples
        </span>
      )}
      scope={scope}
      currentRevision={currentRevision}
      derivedLabels={[
        "projection = canonicalized top-3 left singular vectors of the decoder weight matrix (derived)",
        "encoder and decoder vectors are authoritative Python/PyTorch weights; 3D coordinates and axis names are derived for inspection",
      ]}
      tableLabel="Fitted SAE features (equivalent to the 3D feature basis: active fraction, max activation, dead flag, encoder/decoder norms and user hypotheses)"
      searchPlaceholder="filter features (id, active, dead, hypothesis…)"
    />
  );
}

export default FeatureBasis3D;
