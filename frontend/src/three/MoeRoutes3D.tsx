import React, { useCallback, useMemo, useRef } from "react";
import { Line } from "@react-three/drei";
import * as THREE from "three";
import type { ThreeEvent } from "@react-three/fiber";
import type { ViewportScope } from "../store";
import { viewportScopeKey } from "../store";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import { useViewportSelection } from "./viewport/selection";
import { additiveFromEvent, isClickGesture } from "./viewport/picking";

const EXPERT_COLORS = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#0891b2", "#ca8a04", "#dc2626", "#4f46e5", "#0d9488", "#c026d3", "#65a30d", "#b45309"];

function expertColor(e: number): string {
  return EXPERT_COLORS[Math.abs(e) % EXPERT_COLORS.length];
}

function fmt(v: any, d = 4): string {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number") return String(v);
  if (!Number.isFinite(v)) return String(v);
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a < 1e-4 || a >= 1e5) return v.toExponential(d - 1);
  return v.toFixed(d);
}

type RouteExtra = {
  id: string;
  tokenIndex: number;
  tokenUid: number;
  tokenId: number;
  tokenText: string;
  position: number;
  layer: number;
  slot: number;
  rank: number;
  expert: number;
  gateProb: number;
  rawWeight: number;
  normalizedWeight: number;
  appliedWeight: number;
  accepted: boolean;
  dropped: boolean;
  overflow: boolean;
  forced: boolean;
  status: string;
  dropReason: string | null;
  admissionRank: number | null;
  capacity: number;
  x: number;
  z: number;
  height: number;
};

const COLUMNS: ViewportColumn[] = [
  { key: "token", label: "token", width: "minmax(90px, 1.4fr)" },
  { key: "uid", label: "uid", width: "52px", align: "right" },
  { key: "pos", label: "pos", width: "48px", align: "right" },
  { key: "layer", label: "L", width: "40px", align: "right" },
  { key: "rank", label: "rank", width: "46px", align: "right" },
  { key: "expert", label: "expert", width: "58px", align: "right" },
  { key: "gate", label: "gate prob", width: "78px", align: "right" },
  { key: "raw", label: "raw weight", width: "78px", align: "right" },
  { key: "applied", label: "applied weight", width: "88px", align: "right" },
  { key: "status", label: "status", width: "118px" },
  { key: "reason", label: "drop reason", width: "92px" },
  { key: "caprank", label: "expr rank", width: "72px", align: "right" },
  { key: "forced", label: "forced", width: "54px" },
  { key: "diff", label: "differentiable", width: "124px" },
];

function RouteScene({
  ctx, extras, theme,
}: {
  ctx: SceneContext;
  extras: RouteExtra[];
  theme: "light" | "dark";
}) {
  const selected = ctx.selectedIds;
  const isolate = ctx.isolate && selected.size > 0;
  const visible = isolate ? extras.filter((e) => selected.has(e.id)) : extras;
  return (
    <group>
      {/* expert lane floor guides (z = expert index) */}
      {Array.from(new Set(extras.map((e) => e.z))).sort((a, b) => a - b).map((z) => (
        <Line
          key={`lane-${z}`}
          points={[[-7, 0.005, z], [7, 0.005, z]] as [number, number, number][]}
          color={theme === "dark" ? "#334155" : "#cbd5e1"}
          lineWidth={0.8}
          opacity={0.5}
          transparent
        />
      ))}
      {visible.map((r) => {
        const isSel = selected.has(r.id);
        const base: [number, number, number] = [r.x, 0.035, 0];
        const tip: [number, number, number] = [r.x, Math.max(0.05, r.height), r.z];
        const col = r.dropped ? (theme === "dark" ? "#ef4444" : "#dc2626") : expertColor(r.expert);
        const onSphere = (e: ThreeEvent<MouseEvent>) => {
          e.stopPropagation();
          if (!isClickGesture(e)) return;
          ctx.onPick(r.id, additiveFromEvent(e));
        };
        return (
          <group key={r.id}>
            <Line
              points={[base, tip]}
              color={isSel ? (theme === "dark" ? "#facc15" : "#b45309") : col}
              lineWidth={isSel ? 3.2 : r.dropped ? 1.0 : 1.8 + Math.min(1.4, r.appliedWeight * 1.5)}
              dashed={r.dropped || r.overflow}
              dashSize={0.09}
              gapSize={0.07}
              opacity={r.dropped ? 0.72 : 0.95}
              transparent
            />
            <mesh position={tip} onClick={onSphere} userData={{ routeId: r.id }}>
              <sphereGeometry args={[isSel ? 0.085 : 0.055, 10, 8]} />
              <meshStandardMaterial
                color={isSel ? "#facc15" : col}
                emissive={isSel ? "#f59e0b" : "#000000"}
                emissiveIntensity={isSel ? 0.7 : 0}
                roughness={0.45}
              />
            </mesh>
            {r.forced && (
              <mesh position={[r.x, Math.max(0.05, r.height) + 0.12, r.z]}>
                <boxGeometry args={[0.09, 0.09, 0.09]} />
                <meshStandardMaterial color="#e11d48" />
              </mesh>
            )}
          </group>
        );
      })}
    </group>
  );
}

export function MoeRoutes3D({
  layer,
  theme,
  selectedId,
  onSelect,
  height = 360,
  scope,
  currentRevision,
}: {
  layer: any;
  theme: "light" | "dark";
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  height?: number;
  scope?: ViewportScope | null;
  currentRevision?: number;
}) {
  const tokens = layer?.tokens || [];
  const assignments = layer?.assignments || [];
  const N = Math.max(1, tokens.length);
  const E = Math.max(1, Number(layer?.num_experts || 1));
  const sx = N > 1 ? Math.min(0.72, 14 / (N - 1)) : 0;
  const sz = Math.min(0.92, 5.6 / Math.max(1, E - 1));
  const maxWeight = useMemo(() => {
    let mx = 0;
    for (const a of assignments) mx = Math.max(mx, Math.abs(Number(a.normalized_weight) || 0));
    return mx > 0 ? mx : 1;
  }, [assignments]);

  const extras = useMemo<RouteExtra[]>(() => {
    const xOf = (i: number) => (i - (N - 1) / 2) * sx;
    const zOf = (e: number) => (e - (E - 1) / 2) * sz;
    return assignments.map((a: any) => {
      const height = a.accepted ? Math.max(0.05, (Math.abs(Number(a.applied_weight) || 0) / maxWeight) * 1.7) : 0.05;
      return {
        id: String(a.id),
        tokenIndex: Number(a.token_index),
        tokenUid: Number(a.token_uid),
        tokenId: Number(a.token_id),
        tokenText: String(a.token_text ?? ""),
        position: Number(a.position),
        layer: Number(a.layer),
        slot: Number(a.slot),
        rank: Number(a.rank),
        expert: Number(a.expert),
        gateProb: Number(a.gate_prob),
        rawWeight: Number(a.raw_weight),
        normalizedWeight: Number(a.normalized_weight),
        appliedWeight: Number(a.applied_weight),
        accepted: !!a.accepted,
        dropped: !!a.dropped,
        overflow: !!a.overflow,
        forced: !!a.forced,
        status: String(a.status),
        dropReason: a.drop_reason == null ? null : String(a.drop_reason),
        admissionRank: a.admission_rank == null ? null : Number(a.admission_rank),
        capacity: Number(a.capacity),
        x: xOf(Number(a.token_index)),
        z: zOf(Number(a.expert)),
        height,
      };
    });
  }, [assignments, E, N, maxWeight, sx, sz]);

  const items = useMemo<ViewportItem[]>(() => extras.map((r) => {
    const text = r.tokenText.replace(/\n/g, "\\n");
    const diff = r.forced ? "no (forced override)" : r.accepted ? "weight yes / mask no" : "no (dropped mask)";
    return {
      id: r.id,
      world: [r.x, Math.max(0.05, r.height), r.z],
      label: `L${r.layer} token #${r.tokenIndex} uid ${r.tokenUid} ${JSON.stringify(r.tokenText)} → expert ${r.expert} (${r.status}${r.dropReason ? `:${r.dropReason}` : ""}) weight ${fmt(r.appliedWeight, 5)}`,
      value: r.appliedWeight,
      cells: [
        `${text}\n#${r.tokenIndex}`,
        r.tokenUid,
        fmt(r.position, 2),
        r.layer,
        r.rank,
        r.expert,
        fmt(r.gateProb, 6),
        fmt(r.rawWeight, 6),
        fmt(r.appliedWeight, 6),
        r.status,
        r.dropReason ?? "—",
        r.admissionRank == null ? "—" : `${r.admissionRank}/${r.capacity}`,
        r.forced ? "yes" : "no",
        diff,
      ],
      searchText: `${r.id} token ${r.tokenIndex} uid ${r.tokenUid} id ${r.tokenId} ${r.tokenText} position ${r.position} layer ${r.layer} slot ${r.slot} rank ${r.rank} expert ${r.expert} gate ${r.gateProb} raw ${r.rawWeight} applied ${r.appliedWeight} status ${r.status} reason ${r.dropReason ?? ""} forced ${r.forced} capacity ${r.capacity}`,
      extra: r,
    };
  }), [extras]);

  const byId = useMemo(() => new Map(items.map((it) => [it.id, it])), [items]);
  const scopeKey = viewportScopeKey(scope, currentRevision);
  const externalPrimaryId = selectedId && byId.has(selectedId) ? selectedId : null;
  const selection = useViewportSelection({
    scopeKey,
    items,
    externalPrimaryId,
    onPrimaryChange: (id, meta) => {
      if (!id) onSelect(null);
      else onSelect(id);
    },
  });

  const renderScene = useCallback((ctx: SceneContext) => (
    <RouteScene ctx={ctx} extras={extras} theme={theme === "dark" ? "dark" : "light"} />
  ), [extras, theme]);

  const defaultCamera = useMemo(() => {
    const spanX = Math.max(3, (N - 1) * sx);
    const spanZ = Math.max(2, (E - 1) * sz);
    return {
      position: [spanX * 0.55 + 2.2, 4.8 + Math.min(3, spanX * 0.12), spanZ * 0.9 + 4.6] as [number, number, number],
      target: [0, 0.45, 0] as [number, number, number],
      fov: 42,
    };
  }, [E, N, sx, sz]);

  const counts = layer?.counts || {};
  const derivedLabels = useMemo(() => {
    const out = [
      `authoritative routing from Python hidden states · deterministic selection: probability desc, expert index asc · capacity rank: score desc, token index asc`,
      `applied weight drives height (max ${fmt(maxWeight, 4)}); dashed red = dropped/overflow with zero contribution; red cube = forced expert override`,
      `tokens ${N} · assignments ${counts.assignments ?? 0} · accepted ${counts.accepted_assignments ?? 0} · dropped ${counts.dropped_assignments ?? 0} · tokens fully dropped ${counts.dropped_tokens ?? 0} · capacity ${layer?.capacity ?? "—"}`,
      `non-differentiable: top-k expert indices, capacity/drop masks${layer?.forced_expert != null ? ", forced expert override" : ""}; differentiable: probabilities/weights and accepted expert MLPs`,
    ];
    out.push(`selection ties detected: ${layer?.determinism?.ties_detected ? "yes" : "no"} · capacity boundary ties: ${layer?.determinism?.capacity_ties_detected ? "yes" : "no"}`);
    return out;
  }, [counts, layer, maxWeight, N]);

  const legend = (
    <div className="vp-legend">
      {Array.from({ length: E }, (_, e) => (
        <span key={e}><span className="swatch" style={{ background: expertColor(e) }} /> expert {e}</span>
      ))}
      <span><span className="swatch" style={{ background: "#dc2626" }} /> dropped (dashed, 0 weight)</span>
      <span><span className="swatch" style={{ background: "#facc15" }} /> selected path</span>
    </div>
  );

  const hud = (
    <div className="attn3d-hud">
      <span className="pill accent">L{layer?.layer ?? "—"} MoE</span>
      <span className="pill">capacity {layer?.capacity ?? "—"} · factor {fmt(layer?.capacity_factor, 3)}</span>
      <span className="pill">k {layer?.effective_k ?? "—"}{layer?.forced_expert != null ? ` · forced e${layer.forced_expert}` : ""}</span>
      <span className="pill">{layer?.overflow_policy} · dropped {counts.dropped_assignments ?? 0}</span>
      <span className="pill">digest {String(scope?.run_id || "").slice(7, 19)}</span>
    </div>
  );

  return (
    <Viewport
      viewKey="moe-routes"
      sceneKind="moe-routes3d"
      title="MoE token → expert routes 3D viewport"
      items={items}
      columns={COLUMNS}
      selectedIds={selection.selectedIds}
      primaryId={selection.primaryId}
      onSelect={(id, additive, source) => selection.select(id, additive, source)}
      onClearSelection={() => { selection.clear("clear"); onSelect(null); }}
      renderScene={renderScene}
      theme={theme === "dark" ? "dark" : "light"}
      defaultCamera={defaultCamera}
      height={height}
      axisLabels={["token index (x)", "applied router weight (height; derived from Python)", "expert index (z)"]}
      legend={legend}
      hud={hud}
      scope={scope}
      currentRevision={currentRevision}
      scopeNotice={selection.scopeNotice}
      derivedLabels={derivedLabels}
      tableLabel={`MoE token-to-expert assignments (${items.length} paths; exact probabilities, weights, capacity admission and drop status)`}
      searchPlaceholder="filter rows (token, uid, expert, status, weight…)"
    />
  );
}

export default MoeRoutes3D;
