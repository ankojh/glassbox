import React, { useMemo } from "react";
import { Line } from "@react-three/drei";
import type { ThreeEvent } from "@react-three/fiber";
import type { ViewportScope } from "../store";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import { useViewportSelection } from "./viewport/selection";
import { additiveFromEvent, isClickGesture } from "./viewport/picking";

function fmt(v: any, d = 4): string {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "string" && typeof v !== "number") return String(v);
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a < 1e-4 || a >= 1e5) return n.toExponential(d - 1);
  return n.toFixed(d);
}

type GraphExtra =
  | {
      kind: "state"; layer: number; token: number; channel: number; stateDim: number;
      value: number; norm: number; x: number; y: number; z: number; tokenText: string;
      dt: number; decay: number; selected: boolean;
    }
  | { kind: "token"; index: number; tokenText: string; x: number; y: number; z: number }
  | { kind: "layer"; layer: number; x: number; y: number; z: number; ssmIndex: number; kindLabel: string }
  | {
      kind: "cache"; cache: "recurrent" | "kv"; bytes: number; present: boolean; x: number; z: number;
      y: number; tokens: number; perToken: number; note: string;
    };

const COLUMNS: ViewportColumn[] = [
  { key: "kind", label: "component", width: "90px" },
  { key: "item", label: "layer / token", width: "minmax(100px, 1.2fr)" },
  { key: "link", label: "channel / state", width: "minmax(90px, 1fr)" },
  { key: "value", label: "value", width: "84px", align: "right" },
  { key: "layer", label: "layer", width: "58px", align: "right" },
  { key: "state", label: "memory", width: "92px" },
  { key: "note", label: "note", width: "minmax(120px, 1.5fr)" },
];

function Scene({ ctx, theme }: { ctx: SceneContext; theme: "light" | "dark" }) {
  const selected = ctx.selectedIds;
  const items = ctx.items;
  const ex = (it: ViewportItem) => it.extra as GraphExtra;
  const states = items.filter((it) => ex(it).kind === "state");
  const tokens = items.filter((it) => ex(it).kind === "token");
  const layers = items.filter((it) => ex(it).kind === "layer");
  const caches = items.filter((it) => ex(it).kind === "cache");
  const onPick = (id: string) => (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (!isClickGesture(e)) return;
    ctx.onPick(id, additiveFromEvent(e));
  };
  const rail = theme === "dark" ? "#334155" : "#cbd5e1";
  const channelColors = ["#2563eb", "#16a34a", "#d97706", "#9333ea", "#0891b2", "#dc2626", "#0d9488", "#be185d"];
  // group state nodes by (layer, channel) for recurrence time lines
  const groups = new Map<string, ViewportItem[]>();
  for (const it of states) {
    const x = ex(it) as Extract<GraphExtra, { kind: "state" }>;
    const key = `${x.layer}:${x.channel}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(it);
  }
  return (
    <group>
      <Line points={[[-7.2, 0.03, -4], [7.2, 0.03, -4]] as any} color={rail} lineWidth={0.8} opacity={0.55} transparent />
      {tokens.map((it) => {
        const x = ex(it) as Extract<GraphExtra, { kind: "token" }>;
        return (
          <group key={it.id}>
            <mesh position={[x.x, x.y, x.z]} onClick={onPick(it.id)} userData={{ id: it.id }}>
              <sphereGeometry args={[selected.has(it.id) ? 0.17 : 0.12, 12, 10]} />
              <meshStandardMaterial color={selected.has(it.id) ? "#facc15" : (theme === "dark" ? "#38bdf8" : "#0284c7")} />
            </mesh>
            <mesh position={[x.x, 0.02, x.z]}>
              <cylinderGeometry args={[0.015, 0.015, Math.max(0.02, x.y), 6]} />
              <meshStandardMaterial color={theme === "dark" ? "#38bdf8" : "#0284c7"} opacity={0.55} transparent />
            </mesh>
          </group>
        );
      })}
      {layers.map((it) => {
        const x = ex(it) as Extract<GraphExtra, { kind: "layer" }>;
        return (
          <group key={it.id}>
            <mesh position={[x.x, x.y, x.z]} onClick={onPick(it.id)}>
              <boxGeometry args={[0.2, 0.2, 0.2]} />
              <meshStandardMaterial color={selected.has(it.id) ? "#facc15" : (theme === "dark" ? "#f97316" : "#ea580c")} />
            </mesh>
            <Line points={[[x.x, 0.04, x.z], [7.0, 0.04, x.z]] as any} color={rail} lineWidth={0.5} opacity={0.28} transparent />
          </group>
        );
      })}
      {Array.from(groups.entries()).map(([key, group]) => {
        const first = ex(group[0]) as Extract<GraphExtra, { kind: "state" }>;
        const pts = group
          .slice()
          .sort((a, b) => (ex(a) as any).token - (ex(b) as any).token)
          .map((it) => {
            const x = ex(it) as Extract<GraphExtra, { kind: "state" }>;
            return [x.x, x.y, x.z] as [number, number, number];
          });
        if (pts.length < 2) return null;
        const color = channelColors[first.channel % channelColors.length];
        return (
          <Line key={`line-${key}`} points={pts as any} color={color} lineWidth={0.8} opacity={0.4} transparent />
        );
      })}
      {states.map((it) => {
        const x = ex(it) as Extract<GraphExtra, { kind: "state" }>;
        const isSel = selected.has(it.id) || x.selected;
        const color = channelColors[x.channel % channelColors.length];
        return (
          <mesh key={it.id} position={[x.x, x.y, x.z]} onClick={onPick(it.id)} userData={{ id: it.id }}>
            <boxGeometry args={[isSel ? 0.18 : 0.11, isSel ? 0.18 : 0.11, isSel ? 0.18 : 0.11]} />
            <meshStandardMaterial color={isSel ? "#facc15" : color} emissive={isSel ? "#f59e0b" : "#000000"} emissiveIntensity={isSel ? 0.5 : 0} />
          </mesh>
        );
      })}
      {caches.map((it) => {
        const x = ex(it) as Extract<GraphExtra, { kind: "cache" }>;
        const color = x.cache === "recurrent" ? "#2563eb" : "#16a34a";
        const height = 0.18 + Math.min(1.6, Math.log10(1 + Math.max(0, x.bytes)) * 0.22);
        return (
          <mesh key={it.id} position={[x.x, height / 2, x.z]} onClick={onPick(it.id)} userData={{ id: it.id }}>
            <boxGeometry args={[0.62, height, 0.62]} />
            <meshStandardMaterial color={selected.has(it.id) ? "#facc15" : color} opacity={x.present ? 0.85 : 0.25} transparent />
          </mesh>
        );
      })}
    </group>
  );
}

export function StateGraph3D({
  result,
  statePayload,
  theme,
  selectedId,
  onSelect,
  selectedLayer,
  selectedToken,
  selectedChannel,
  selectedStateDim = 0,
  height = 380,
}: {
  result: any;
  statePayload?: any;
  theme: "light" | "dark";
  selectedId: string | null;
  onSelect: (id: string | null, parsed?: any) => void;
  selectedLayer?: number;
  selectedToken?: number;
  selectedChannel?: number;
  selectedStateDim?: number;
  height?: number;
}) {
  const layers = result?.ssm_layers || [];
  const tokens = result?.tokens || [];
  const T = tokens.length;
  const layerIds: number[] = layers.map((l: any) => Number(l.layer));
  const maxChannels = Math.max(1, ...layers.map((l: any) => (l.channels || []).length));
  const maxAbs = useMemo(() => {
    let m = 0.01;
    for (const l of layers) {
      for (const row of l.states || []) {
        for (const ch of row || []) {
          const v = Math.abs(Number(ch?.[selectedStateDim] ?? 0));
          if (Number.isFinite(v)) m = Math.max(m, v);
        }
      }
    }
    return m;
  }, [layers, selectedStateDim]);

  const { items, extras } = useMemo(() => {
    const items: ViewportItem[] = [];
    const extras: Record<string, GraphExtra> = {};
    const push = (id: string, extra: GraphExtra, cells: (string | number)[]) => {
      extras[id] = extra;
      const world: [number, number, number] = [extra.x, "y" in extra ? extra.y : 0.1, extra.z];
      const label = `${extra.kind} ${id}`;
      items.push({ id, cells, searchText: `${id} ${cells.join(" ")} ${label}`, world, label, value: "value" in extra ? extra.value : null, extra });
    };
    const xTok = (i: number) => (T <= 1 ? 0 : (i - (T - 1) / 2) * Math.min(1.0, 7.4 / Math.max(1, T - 1)));
    tokens.forEach((t: any, i: number) => {
      const x = xTok(i);
      push(`token:${i}`, { kind: "token", index: i, tokenText: t.text, x, y: 0.22, z: -4 },
        ["token", `#${i} ${JSON.stringify(t.text)}`, `pos ${fmt(t.position ?? i, 1)}`, "—", "—", "context token", "input token shared by all SSM layers"]);
    });
    layers.forEach((l: any, si: number) => {
      const z = 0.8 + si * 1.5;
      push(`layer:${l.layer}`, { kind: "layer", layer: l.layer, ssmIndex: si, x: -7.6, y: 0.35 + si * 0.35, z, kindLabel: "ssm" },
        ["ssm layer", `layer ${l.layer}`, "selective recurrent block", `${l.channels_total} ch`, `L${l.layer}`, `${l.recurrent_memory_bytes_fp32} B fixed`, "click layer to inspect its state cells"]);
      (l.channels || []).forEach((ch: number, ci: number) => {
        (l.states || []).forEach((row: any, t: number) => {
          const vec = row?.[ci] || [];
          const value = Number(vec?.[selectedStateDim] ?? 0);
          const norm = Number(l.state_norm?.[t]?.[ci] ?? 0);
          const x = xTok(t);
          const y = 0.15 + (Math.abs(value) / maxAbs) * 1.7;
          const zz = z + ci * 0.22;
          const isSel = Number(l.layer) === Number(selectedLayer) && t === Number(selectedToken) && ch === Number(selectedChannel);
          push(`state:${l.layer}:${t}:${ch}`, {
            kind: "state", layer: Number(l.layer), token: t, channel: ch, stateDim: selectedStateDim,
            value, norm, x, y, z: zz, tokenText: tokens[t]?.text ?? "",
            dt: Number(l.dt?.[t]?.[ci] ?? 0), decay: Number(l.decay_mean?.[t]?.[ci] ?? 0), selected: isSel,
          }, [
            `state L${l.layer} ch${ch}`, `t${t} ${JSON.stringify(tokens[t]?.text ?? "")}`,
            `ch ${ch} · state[${selectedStateDim}] = ${fmt(value, 5)} · norm ${fmt(norm, 5)}`,
            fmt(value, 5), `L${l.layer}`, `${l.recurrent_memory_bytes_fp32} B fixed`,
            `dt ${fmt(l.dt?.[t]?.[ci], 4)} · decay ${fmt(l.decay_mean?.[t]?.[ci], 4)} · click to inspect/edit`,
          ]);
        });
      });
    });
    const mem = result?.memory;
    if (mem) {
      const rec = mem.recurrent || {};
      const kv = mem.kv || {};
      const seq = mem.at_sequence_length || {};
      push("cache:recurrent", {
        kind: "cache", cache: "recurrent", bytes: Number(rec.bytes_total_fp32 || 0), present: true,
        x: 8.4, z: 1.2, y: 0.1, tokens: Number(seq.tokens ?? T), perToken: 0,
        note: "fixed-size recurrent state + conv buffer per SSM layer (independent of tokens)",
      }, [
        "recurrent memory", `${(rec.ssm_layers || layerIds).length} SSM layer(s)`, "state + conv buffer",
        `${Number(rec.bytes_total_fp32 || 0).toLocaleString()} B`, `${(rec.ssm_layers || layerIds).length}L`,
        `fixed · independent of T=${seq.tokens ?? T}`, "distinct from KV; editable decay/state",
      ]);
      push("cache:kv", {
        kind: "cache", cache: "kv", bytes: Number(seq.kv_bytes_fp32 || 0), present: Number(seq.kv_bytes_fp32 || 0) > 0,
        x: 8.4, z: 4.2, y: 0.1, tokens: Number(seq.tokens ?? T), perToken: Number(kv.bytes_per_token_fp32 || 0),
        note: (kv.layers || []).length ? "attention layers only: KV grows with tokens" : "no attention layers: KV unavailable (0 B/token)",
      }, [
        "KV cache", (kv.layers || []).length ? `attention layers ${JSON.stringify(kv.layers || [])}` : "not applicable",
        kv.layers?.length ? "grows with tokens" : "unavailable for pure SSM",
        `${Number(seq.kv_bytes_fp32 || 0).toLocaleString()} B`,
        `${(kv.layers || []).length}L`, `${Number(kv.bytes_per_token_fp32 || 0)} B/token`,
        (kv.layers || []).length ? "separate attention KV store" : "pure SSM has no KV; recurrent memory is fixed-size",
      ]);
    }
    return { items, extras };
  }, [layers, tokens, T, layerIds, maxAbs, selectedStateDim, selectedLayer, selectedToken, selectedChannel, result]);

  const selection = useViewportSelection({
    scopeKey: `${result?.state_revision ?? "?"}:${result?.mode ?? "?"}:${T}:${selectedLayer}:${selectedStateDim}`,
    items,
    externalPrimaryId: selectedId,
    onPrimaryChange: (id) => {
      if (!id) { onSelect(null); return; }
      const ex = extras[id];
      const parsed: any = { id, kind: ex?.kind };
      if (ex?.kind === "state") {
        parsed.layer = ex.layer; parsed.token = ex.token; parsed.channel = ex.channel;
        parsed.stateDim = ex.stateDim; parsed.value = ex.value; parsed.norm = ex.norm;
        parsed.dt = ex.dt; parsed.decay = ex.decay;
      }
      if (ex?.kind === "layer") parsed.layer = ex.layer;
      if (ex?.kind === "token") parsed.token = ex.index;
      if (ex?.kind === "cache") parsed.cache = ex.cache;
      onSelect(id, parsed);
    },
  });

  const scope: ViewportScope = useMemo(() => ({
    revision: Number(result?.state_revision ?? 0),
    compute_revision: Number(result?.compute_revision ?? 0),
    model_version: Number(result?.model_version ?? 0),
    run_id: `state-${result?.mode || "model"}`,
    sequence: `state:${T}:${selectedLayer}:${selectedStateDim}`,
    graph_active: true,
    graph_plan: layerIds.map((l: number, i: number) => ({ slot: i, slot_id: `state-${l}`, source: i, occurrence: 0 })),
    token_uids: Array.from({ length: T }, (_, i) => i),
  }), [result, T, selectedLayer, selectedStateDim, layerIds]);

  const derived = useMemo(() => ([
    "authoritative Python recurrent states per SSM layer: time (x) × selected channels (z lanes) × state dim (height = |state[dim]|)",
    `selected state dim ${selectedStateDim}; selected cell L${selectedLayer ?? "—"} · t${selectedToken ?? "—"} · ch${selectedChannel ?? "—"}; click any state cube or table row to inspect that update`,
    "recurrent memory slab (blue) is fixed-size per SSM layer and independent of token count; KV slab (green) exists only for attention layers and grows with tokens",
    "token nodes (front lane) and layer nodes (left) bind the state grid to the same Python forward pass; everything is bound to model/state revisions",
  ]), [selectedStateDim, selectedLayer, selectedToken, selectedChannel]);

  const legend = (
    <div className="vp-legend">
      <span><span className="swatch" style={{ background: "#2563eb" }} /> SSM state channels</span>
      <span><span className="swatch" style={{ background: "#0284c7" }} /> tokens</span>
      <span><span className="swatch" style={{ background: "#ea580c" }} /> SSM layers</span>
      <span><span className="swatch" style={{ background: "#16a34a" }} /> attention KV (if any)</span>
      <span><span className="swatch" style={{ background: "#facc15" }} /> selected</span>
    </div>
  );

  const hud = (
    <div className="attn3d-hud">
      <span className="pill accent">{result?.mode === "hybrid" ? "hybrid attention + SSM" : "pure selective SSM"}</span>
      <span className="pill">T {T} · SSM layers {layerIds.length}</span>
      <span className="pill">state dim {selectedStateDim} · ch {selectedChannel ?? "—"}</span>
      <span className="pill">recurrent {Number(result?.memory?.recurrent?.bytes_total_fp32 || 0).toLocaleString()} B fixed</span>
      <span className="pill">rev {result?.state_revision ?? "?"}</span>
    </div>
  );

  return (
    <Viewport
      viewKey="state-graph"
      sceneKind="state-graph3d"
      title="Selective recurrent state × time × layer 3D viewport"
      items={items}
      columns={COLUMNS}
      selectedIds={selection.selectedIds}
      primaryId={selection.primaryId}
      onSelect={(id, additive, source) => selection.select(id, additive, source)}
      onClearSelection={() => { selection.clear("clear"); onSelect(null); }}
      renderScene={(ctx) => <Scene ctx={ctx} theme={theme} />}
      theme={theme}
      defaultCamera={{ position: [9.5, 6.8, 11.0], target: [0, 0.8, 1.6], fov: 42 }}
      height={height}
      axisLabels={["token time index (x)", "|state[dim]| (height)", "SSM layer + channel lanes (z)"]}
      legend={legend}
      hud={hud}
      scope={scope}
      currentRevision={Number(result?.state_revision ?? 0)}
      scopeNotice={selection.scopeNotice}
      derivedLabels={derived}
      tableLabel={`Recurrent state graph items (${items.length}; SSM layers, token time steps, channels, recurrent memory vs KV cache)`}
      searchPlaceholder="filter state rows (layer, token, channel, state, value, cache…)"
    />
  );
}

export default StateGraph3D;
