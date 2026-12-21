import React, { useMemo, useRef } from "react";
import { Line } from "@react-three/drei";
import * as THREE from "three";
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
      kind: "source"; index: number; tokenText: string; visible: boolean; hidden: boolean; pad: boolean;
      norm: number; y: number; x: number; z: number; layerNorms: number[]; position: number;
    }
  | {
      kind: "target"; index: number; tokenText: string; labelText: string; y: number; x: number; z: number;
      norm: number; loss: number | null; position: number; selectedQuery: boolean;
    }
  | { kind: "resid_enc"; layer: number; x: number; y: number; z: number; norm: number }
  | { kind: "resid_dec"; layer: number; x: number; y: number; z: number; norm: number; branch: string }
  | {
      kind: "self"; q: number; k: number; weight: number; x1: number; z1: number; x2: number; z2: number;
      mid: [number, number, number]; masked: boolean;
    }
  | {
      kind: "cross"; q: number; k: number; weight: number; layer: number; head: number; masked: boolean;
      start: [number, number, number]; end: [number, number, number]; mid: [number, number, number];
      qText: string; kText: string;
    }
  | {
      kind: "cache"; cache: "source" | "cross" | "target"; bytes: number; present: boolean;
      hits: number; misses: number; invalidations: number; y: number; x: number; z: number;
      prefixTokens: number; key: string | null;
    };

const COLUMNS: ViewportColumn[] = [
  { key: "kind", label: "component", width: "92px" },
  { key: "item", label: "item / query", width: "minmax(90px, 1.2fr)" },
  { key: "link", label: "link / axis", width: "minmax(90px, 1.2fr)" },
  { key: "value", label: "value", width: "76px", align: "right" },
  { key: "layer", label: "layer/head", width: "68px", align: "right" },
  { key: "state", label: "state", width: "86px" },
  { key: "note", label: "note", width: "minmax(110px, 1.4fr)" },
];

function bezierPoint(
  a: [number, number, number], b: [number, number, number], ctrl: [number, number, number], t: number,
): [number, number, number] {
  const u = 1 - t;
  return [
    u * u * a[0] + 2 * u * t * ctrl[0] + t * t * b[0],
    u * u * a[1] + 2 * u * t * ctrl[1] + t * t * b[1],
    u * u * a[2] + 2 * u * t * ctrl[2] + t * t * b[2],
  ];
}

function bezierPoints(
  a: [number, number, number], b: [number, number, number], ctrl: [number, number, number], n = 16,
): [number, number, number][] {
  const out: [number, number, number][] = [];
  for (let i = 0; i <= n; i++) out.push(bezierPoint(a, b, ctrl, i / n));
  return out;
}

function Scene({ ctx, theme }: { ctx: SceneContext; theme: "light" | "dark" }) {
  const selected = ctx.selectedIds;
  const items = ctx.items;
  const ex = (it: ViewportItem) => it.extra as GraphExtra;
  const srcs = items.filter((it) => ex(it).kind === "source");
  const tgts = items.filter((it) => ex(it).kind === "target");
  const encRes = items.filter((it) => ex(it).kind === "resid_enc");
  const decRes = items.filter((it) => ex(it).kind === "resid_dec");
  const selfs = items.filter((it) => ex(it).kind === "self" && (ex(it) as any).weight > 0.002);
  const crosses = items.filter((it) => ex(it).kind === "cross");
  const caches = items.filter((it) => ex(it).kind === "cache");
  const rail = theme === "dark" ? "#334155" : "#cbd5e1";
  const onPick = (id: string) => (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (!isClickGesture(e)) return;
    ctx.onPick(id, additiveFromEvent(e));
  };
  return (
    <group>
      {/* residual rails and enc/dec lanes */}
      <Line points={[[-7.2, 0.03, -3], [7.2, 0.03, -3]] as any} color={rail} lineWidth={0.8} opacity={0.55} transparent />
      <Line points={[[-7.2, 0.03, 3], [7.2, 0.03, 3]] as any} color={rail} lineWidth={0.8} opacity={0.55} transparent />
      <Line points={[[-6.6, 0.05, -3], [-6.6, 1.9, -3]] as any} color={rail} lineWidth={0.8} opacity={0.55} transparent />
      <Line points={[[6.6, 0.05, 3], [6.6, 1.9, 3]] as any} color={rail} lineWidth={0.8} opacity={0.55} transparent />
      <Line points={[[0, 0.03, -1.2], [0, 0.03, 1.2]] as any} color={theme === "dark" ? "#475569" : "#94a3b8"} lineWidth={0.6} opacity={0.4} transparent dashed dashSize={0.1} gapSize={0.08} />
      {/* source memory nodes */}
      {srcs.map((it) => {
        const x = ex(it) as Extract<GraphExtra, { kind: "source" }>;
        const isSel = selected.has(it.id);
        const color = !x.visible ? (theme === "dark" ? "#ef4444" : "#dc2626")
          : x.pad ? (theme === "dark" ? "#64748b" : "#94a3b8")
            : (theme === "dark" ? "#60a5fa" : "#2563eb");
        return (
          <group key={it.id}>
            <mesh position={[x.x, x.y, x.z]} onClick={onPick(it.id)} userData={{ id: it.id }}>
              <sphereGeometry args={[isSel ? 0.18 : 0.13, 14, 10]} />
              <meshStandardMaterial color={isSel ? "#facc15" : color} emissive={isSel ? "#f59e0b" : "#000000"} emissiveIntensity={isSel ? 0.7 : 0} roughness={0.45} />
            </mesh>
            <mesh position={[x.x, 0.02, x.z]}>
              <cylinderGeometry args={[0.018, 0.018, Math.max(0.02, x.y), 6]} />
              <meshStandardMaterial color={color} opacity={0.65} transparent />
            </mesh>
          </group>
        );
      })}
      {/* encoder residual branch nodes */}
      {encRes.map((it) => {
        const x = ex(it) as Extract<GraphExtra, { kind: "resid_enc" }>;
        return (
          <mesh key={it.id} position={[x.x, x.y, x.z]} onClick={onPick(it.id)}>
            <boxGeometry args={[0.18, 0.18, 0.18]} />
            <meshStandardMaterial color={selected.has(it.id) ? "#facc15" : (theme === "dark" ? "#38bdf8" : "#0ea5e9")} />
          </mesh>
        );
      })}
      {/* target decoder nodes */}
      {tgts.map((it) => {
        const x = ex(it) as Extract<GraphExtra, { kind: "target" }>;
        const color = x.selectedQuery ? "#facc15" : (theme === "dark" ? "#34d399" : "#16a34a");
        return (
          <group key={it.id}>
            <mesh position={[x.x, x.y, x.z]} onClick={onPick(it.id)} userData={{ id: it.id }}>
              <sphereGeometry args={[selected.has(it.id) || x.selectedQuery ? 0.2 : 0.14, 14, 10]} />
              <meshStandardMaterial color={selected.has(it.id) ? "#facc15" : color} emissive={x.selectedQuery ? "#f59e0b" : "#000000"} emissiveIntensity={x.selectedQuery ? 0.55 : 0} roughness={0.45} />
            </mesh>
            <mesh position={[x.x, 0.02, x.z]}>
              <cylinderGeometry args={[0.018, 0.018, Math.max(0.02, x.y), 6]} />
              <meshStandardMaterial color={color} opacity={0.65} transparent />
            </mesh>
          </group>
        );
      })}
      {/* decoder residual branch nodes */}
      {decRes.map((it) => {
        const x = ex(it) as Extract<GraphExtra, { kind: "resid_dec" }>;
        const color = x.branch === "cross" ? "#f97316" : x.branch === "self" ? "#22c55e" : "#a855f7";
        return (
          <mesh key={it.id} position={[x.x, x.y, x.z]} onClick={onPick(it.id)}>
            <boxGeometry args={[0.17, 0.17, 0.17]} />
            <meshStandardMaterial color={selected.has(it.id) ? "#facc15" : color} />
          </mesh>
        );
      })}
      {/* decoder self-attention arcs */}
      {selfs.map((it) => {
        const x = ex(it) as Extract<GraphExtra, { kind: "self" }>;
        const isSel = selected.has(it.id);
        const a: [number, number, number] = [x.x1, 0.14, x.z1];
        const b: [number, number, number] = [x.x2, 0.14, x.z2];
        const ctrl: [number, number, number] = [x.mid[0], 0.35 + Math.min(2.0, x.weight * 1.5), x.mid[2]];
        const color = isSel ? "#facc15" : (theme === "dark" ? "#22c55e" : "#15803d");
        return (
          <Line key={it.id} points={bezierPoints(a, b, ctrl)} color={color} lineWidth={isSel ? 2.8 : 0.7 + x.weight * 1.6} opacity={isSel ? 1 : 0.45} transparent />
        );
      })}
      {/* rectangular cross-attention beams for the selected layer/head */}
      {crosses.map((it) => {
        const x = ex(it) as Extract<GraphExtra, { kind: "cross" }>;
        const isSel = selected.has(it.id);
        const midY = Math.max(0.3, Math.min(2.6, 0.35 + x.weight * 2.2));
        const ctrl: [number, number, number] = [0, midY, 0];
        const pts = bezierPoints(x.start, x.end, ctrl, 14);
        const color = x.masked ? "#ef4444" : isSel ? "#facc15" : (theme === "dark" ? "#fb923c" : "#ea580c");
        return (
          <Line
            key={it.id}
            points={pts}
            color={color}
            lineWidth={isSel ? 3 : Math.max(0.45, 0.45 + x.weight * 1.8)}
            dashed={x.masked || x.weight <= 0.0001}
            dashSize={0.08}
            gapSize={0.06}
            opacity={x.weight <= 0.0001 ? 0.32 : 0.8}
            transparent
          />
        );
      })}
      {/* separate cache slabs */}
      {caches.map((it) => {
        const x = ex(it) as Extract<GraphExtra, { kind: "cache" }>;
        const color = x.cache === "source" ? "#3b82f6" : x.cache === "cross" ? "#f97316" : "#22c55e";
        const height = 0.16 + Math.min(1.4, Math.log10(1 + Math.max(0, x.bytes)) * 0.18);
        return (
          <group key={it.id}>
            <mesh position={[x.x, height / 2, x.z]} onClick={onPick(it.id)} userData={{ id: it.id }}>
              <boxGeometry args={[0.62, height, 0.62]} />
              <meshStandardMaterial color={selected.has(it.id) ? "#facc15" : color} opacity={x.present ? 0.85 : 0.25} transparent />
            </mesh>
          </group>
        );
      })}
    </group>
  );
}

export function CrossGraph3D({
  result,
  theme,
  selectedId,
  onSelect,
  draftQuery,
  height = 380,
}: {
  result: any;
  theme: "light" | "dark";
  selectedId: string | null;
  onSelect: (id: string | null, parsed?: any) => void;
  draftQuery?: number;
  height?: number;
}) {
  const src = result?.source || {};
  const tgt = result?.target || null;
  const graph = result?.graph || {};
  const Ts = (src.tokens || []).length;
  const Tt = tgt?.tokens?.length || 0;
  const Le = Number(graph.encoder_layers ?? src.self_attention?.layers ?? 1);
  const Ld = Number(graph.decoder_layers ?? tgt?.self_attention?.layers ?? 0);
  const selfMat: number[][] = tgt?.self_attention?.matrix || [];
  const crossMat: number[][] = tgt?.cross_attention?.matrix || [];
  const layer = Number(tgt?.cross_attention?.layer ?? graph.selected_layer ?? 0);
  const head = Number(tgt?.cross_attention?.head ?? graph.selected_head ?? 0);
  const query = Number(tgt?.query_position ?? graph.target_query ?? 0);
  const visibleSrc: boolean[] = src.visible || [];
  const memNorms: number[] = src.memory?.norms || [];
  const layerNorms: number[][] = src.memory?.layer_resid_norms || [];
  const tgtNorms: number[][] = tgt?.residual_norms?.post || [];
  const maxMem = Math.max(0.01, ...memNorms);
  const maxTgt = Math.max(0.01, ...(tgtNorms.length ? tgtNorms[tgtNorms.length - 1] : [1]));
  const xSrc = (i: number) => (Ts <= 1 ? 0 : (i - (Ts - 1) / 2) * Math.min(1.1, 7.6 / Math.max(1, Ts - 1)));
  const xTgt = (j: number) => (Tt <= 1 ? 0 : (j - (Tt - 1) / 2) * Math.min(1.1, 7.6 / Math.max(1, Tt - 1)));

  const { items, extras } = useMemo(() => {
    const items: ViewportItem[] = [];
    const extras: Record<string, GraphExtra> = {};
    const push = (id: string, extra: GraphExtra, cells: (string | number)[]) => {
      extras[id] = extra;
      const world: [number, number, number] = extra.kind === "cross" || extra.kind === "self"
        ? extra.mid
        : [extra.x, "y" in extra ? extra.y : 0.1, extra.z];
      const label = `${extra.kind} ${id}`;
      items.push({ id, cells, searchText: `${id} ${cells.join(" ")} ${label}`, world, label, value: "weight" in extra ? extra.weight : null, extra });
    };
    (src.tokens || []).forEach((t: any, i: number) => {
      const norm = memNorms[i] ?? 0;
      const y = 0.18 + (norm / maxMem) * 1.8;
      const x = xSrc(i);
      push(`src:${i}`, {
        kind: "source", index: i, tokenText: t.text, visible: !!t.visible, hidden: !!t.hidden_span,
        pad: !!t.pad, norm, y, x, z: -3, layerNorms: layerNorms.map((row) => row[i] ?? 0),
        position: Number(t.position ?? i),
      }, [
        "source memory", `#${i} ${JSON.stringify(t.text)}`, `pos ${fmt(t.position ?? i, 1)}`,
        fmt(norm, 5), `enc ${Le}L`, `visible=${t.visible}${t.hidden_span ? " · span hidden" : ""}${t.pad ? " · pad" : ""}${t.masked_input ? " · mask input" : ""}`,
        `input id ${t.input_id} · original id ${t.id}`,
      ]);
    });
    (tgt?.tokens || []).forEach((t: any, j: number) => {
      const norms = tgtNorms.map((row) => row[j] ?? 0);
      const norm = norms.length ? norms[norms.length - 1] : 0;
      const y = 0.18 + (norm / maxTgt) * 1.8;
      const x = xTgt(j);
      push(`tgt:${j}`, {
        kind: "target", index: j, tokenText: t.text, labelText: t.label_text, y, x, z: 3,
        norm, loss: null, position: Number(t.position ?? j), selectedQuery: j === query,
      }, [
        "target decoder", `#${j} ${JSON.stringify(t.text)} → label ${JSON.stringify(t.label_text)}`,
        `pos ${fmt(t.position ?? j, 1)}`, fmt(norm, 5), `dec ${Ld}L`,
        `query=${j === query ? "selected" : "no"} · visible=${t.visible}${t.pad ? " · pad" : ""}`,
        `input id ${t.id} · label id ${t.label_id}`,
      ]);
    });
    for (let l = 0; l < Le; l++) {
      const norms = layerNorms[l] || [];
      const v = norms.length ? norms.reduce((a, b) => a + b, 0) / norms.length : 0;
      push(`enc_resid:${l}`, { kind: "resid_enc", layer: l, x: -6.6, y: 0.25 + l * 0.24, z: -3, norm: v },
        ["encoder residual", `layer ${l}`, "bidirectional residual branch", fmt(v, 5), `enc L${l}`, "adds attn + mlp", "encoder stack"]);
    }
    for (let l = 0; l < Ld; l++) {
      const branches = tgt?.residual_norms || {};
      const afterSelf = branches.after_self?.[l] || [];
      const afterCross = branches.after_cross?.[l] || [];
      const post = branches.post?.[l] || [];
      const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
      push(`dec_resid_self:${l}`, { kind: "resid_dec", layer: l, x: 6.15, y: 0.35 + l * 0.55, z: 3, norm: mean(afterSelf), branch: "self" },
        ["decoder residual", `layer ${l} self`, "after self-attention branch", fmt(mean(afterSelf), 5), `dec L${l}`, "separate residual branch", "decoder"]);
      push(`dec_resid_cross:${l}`, { kind: "resid_dec", layer: l, x: 6.65, y: 0.35 + l * 0.55, z: 3, norm: mean(afterCross), branch: "cross" },
        ["decoder residual", `layer ${l} cross`, "after cross-attention branch", fmt(mean(afterCross), 5), `dec L${l}`, "separate residual branch", "editable cross scale/heads"]);
      push(`dec_resid_mlp:${l}`, { kind: "resid_dec", layer: l, x: 7.15, y: 0.35 + l * 0.55, z: 3, norm: mean(post), branch: "mlp" },
        ["decoder residual", `layer ${l} mlp`, "after MLP branch", fmt(mean(post), 5), `dec L${l}`, "separate residual branch", "decoder"]);
    }
    if (Tt > 0 && selfMat.length) {
      for (let q = 0; q < Math.min(Tt, selfMat.length); q++) {
        for (let k = 0; k < Math.min(Tt, selfMat[q]?.length || 0); k++) {
          const w = Number(selfMat[q][k] ?? 0);
          const mid: [number, number, number] = [0.5 * (xTgt(q) + xTgt(k)), 0.25, 3];
          push(`self:${layer}:${head}:${q}:${k}`, {
            kind: "self", q, k, weight: w, x1: xTgt(q), z1: 3, x2: xTgt(k), z2: 3, mid,
            masked: w === 0 && (q > k || (tgt?.tokens?.[k] && !tgt.tokens[k].visible)),
          }, [
            `decoder self L${layer} H${head}`, `query #${q} ${JSON.stringify(tgt?.tokens?.[q]?.text ?? "")}`,
            `key #${k} ${JSON.stringify(tgt?.tokens?.[k]?.text ?? "")}`, fmt(w, 4), `L${layer}/H${head}`,
            w === 0 && q > k ? "causal masked" : "attention weight", "causal self-attention",
          ]);
        }
      }
    }
    if (Tt > 0 && Ts > 0 && crossMat.length) {
      const cells = Math.min(Tt, crossMat.length);
      const cap = 320;
      const qSet: number[] = [];
      if (cells * Ts <= cap) {
        for (let q = 0; q < cells; q++) qSet.push(q);
      } else {
        qSet.push(query);
        for (let q = 0; q < cells && qSet.length < Math.ceil(cap / Math.max(1, Ts)); q++) if (!qSet.includes(q)) qSet.push(q);
      }
      for (const q of qSet) {
        for (let k = 0; k < Math.min(Ts, crossMat[q]?.length || 0); k++) {
          const w = Number(crossMat[q][k] ?? 0);
          const masked = visibleSrc[k] === false;
          const start: [number, number, number] = [xTgt(q), 0.16, 3];
          const end: [number, number, number] = [xSrc(k), 0.16, -3];
          const midY = Math.max(0.3, Math.min(2.6, 0.35 + w * 2.2));
          const mid: [number, number, number] = [0.5 * (xTgt(q) + xSrc(k)), midY, 0];
          push(`cross:${layer}:${head}:${q}:${k}`, {
            kind: "cross", q, k, weight: w, layer, head, masked, start, end, mid,
            qText: String(tgt?.tokens?.[q]?.text ?? ""), kText: String(src.tokens?.[k]?.text ?? ""),
          }, [
            `cross L${layer} H${head}`, `Q target #${q} ${JSON.stringify(tgt?.tokens?.[q]?.text ?? "")}`,
            `K source #${k} ${JSON.stringify(src.tokens?.[k]?.text ?? "")}`, fmt(w, 4), `L${layer}/H${head}`,
            masked ? "source masked/hidden" : "rectangular weight",
            `target pos ${q} → source pos ${k}; Q from decoder, K/V from source memory`,
          ]);
        }
      }
    }
    const caches = result?.caches || {};
    const cacheNames: any[] = ["source", "cross", "target"];
    cacheNames.forEach((cn, idx) => {
      const c = caches[cn] || {};
      const z = [-3, 0, 3][idx];
      const x = 8.35;
      push(`cache:${cn}`, {
        kind: "cache", cache: cn, bytes: Number(c.bytes || 0), present: !!c.present,
        hits: Number(c.hits || 0), misses: Number(c.misses || 0), invalidations: Number(c.invalidations || 0),
        y: 0.1, x, z, prefixTokens: Number(c.prefix_tokens ?? c.tokens ?? 0),
        key: c.key || null,
      }, [
        `${cn} cache`, c.kind || cn, cn === "source" ? "encoder memory" : cn === "cross" ? "source K/V for cross" : "causal target self K/V",
        `${Number(c.bytes || 0).toLocaleString()} B`, `${Number(c.layers ?? c.decoder_layers ?? 0)}L`,
        c.present ? `hits ${c.hits} · misses ${c.misses} · inv ${c.invalidations}` : "empty",
        String(c.key || "—").slice(0, 26),
      ]);
    });
    return { items, extras };
  }, [result, src, tgt, graph, Ts, Tt, Le, Ld, layer, head, query, selfMat, crossMat, memNorms, layerNorms, tgtNorms, maxMem, maxTgt, visibleSrc]);

  const selection = useViewportSelection({
    scopeKey: `${result?.state_revision ?? "?"}:${result?.mode ?? "?"}:${Ts}:${Tt}:${layer}:${head}`,
    items,
    externalPrimaryId: selectedId,
    onPrimaryChange: (id) => {
      if (!id) { onSelect(null); return; }
      const ex = extras[id];
      const parsed: any = { id, kind: ex?.kind };
      if (ex?.kind === "cross") { parsed.q = ex.q; parsed.k = ex.k; parsed.layer = ex.layer; parsed.head = ex.head; parsed.weight = ex.weight; parsed.masked = ex.masked; }
      if (ex?.kind === "source") { parsed.index = ex.index; parsed.tokenText = ex.tokenText; }
      if (ex?.kind === "target") { parsed.index = ex.index; parsed.q = ex.index; parsed.tokenText = ex.tokenText; }
      if (ex?.kind === "cache") { parsed.cache = ex.cache; }
      if (ex?.kind === "resid_enc" || ex?.kind === "resid_dec") { parsed.layer = ex.layer; }
      onSelect(id, parsed);
    },
  });

  const scope: ViewportScope = useMemo(() => ({
    revision: Number(result?.state_revision ?? 0),
    compute_revision: Number(result?.compute_revision ?? 0),
    model_version: Number(result?.model_version ?? 0),
    run_id: `cross-${result?.mode || "model"}`,
    sequence: `cross:${Ts}:${Tt}:${layer}:${head}`,
    graph_active: true,
    graph_plan: [
      ...Array.from({ length: Le }, (_, i) => ({ slot: i, slot_id: `enc-${i}`, source: i, occurrence: 0 })),
      ...Array.from({ length: Ld }, (_, j) => ({ slot: 200 + j, slot_id: `dec-${j}`, source: j, occurrence: 0 })),
    ],
    token_uids: Array.from({ length: Ts + Tt }, (_, i) => i),
  }), [result, Ts, Tt, Le, Ld, layer, head]);

  const derived = useMemo(() => ([
    "authoritative cross-attention selected layer/head from Python forward pass: Q from decoder target queries, K/V from encoder source memory; beams show exact weights (width/height)",
    `encoder memory nodes z=-3 (height norm) · decoder target nodes z=+3 (height residual norm) · source span hidden/pad token nodes red or gray`,
    `residual rails: encoder left (blue cubes), decoder right (green=self, orange=cross, purple=MLP); separate cache slabs right: source (blue), cross-KV (orange), target self-KV (green)`,
    `select any source/target node, attention beam, residual node or cache slab; table lists exact values and row identities; cross cell click selects target query/source key and updates the draft query`,
    `layer ${layer} head ${head} · rectangular ${Tt}×${Ts} cross matrix display cap 320 cells (selected query always shown)`,
  ]), [layer, head, Tt, Ts]);

  const legend = (
    <div className="vp-legend">
      <span><span className="swatch" style={{ background: "#2563eb" }} /> source memory</span>
      <span><span className="swatch" style={{ background: "#16a34a" }} /> target decoder</span>
      <span><span className="swatch" style={{ background: "#f97316" }} /> cross beam</span>
      <span><span className="swatch" style={{ background: "#ef4444" }} /> masked/hidden source</span>
      <span><span className="swatch" style={{ background: "#facc15" }} /> selected</span>
    </div>
  );

  const hud = (
    <div className="attn3d-hud">
      <span className="pill accent">{result?.mode === "encoder" ? "encoder-only" : "encoder-decoder"}</span>
      <span className="pill">Ts {Ts} · Tt {Tt}</span>
      <span className="pill">cross L{layer} H{head} · query #{query}</span>
      <span className="pill">{"separate caches: source · cross · target"}</span>
      <span className="pill">rev {result?.state_revision ?? "?"}</span>
    </div>
  );

  return (
    <Viewport
      viewKey="cross-graph"
      sceneKind="cross-graph3d"
      title="Encoder memory / decoder self-attention / cross-attention 3D viewport"
      items={items}
      columns={COLUMNS}
      selectedIds={selection.selectedIds}
      primaryId={selection.primaryId}
      onSelect={(id, additive, source) => selection.select(id, additive, source)}
      onClearSelection={() => { selection.clear("clear"); onSelect(null); }}
      renderScene={(ctx) => <Scene ctx={ctx} theme={theme} />}
      theme={theme}
      defaultCamera={{ position: [9.8, 7.2, 11.5], target: [0, 0.9, 0], fov: 42 }}
      height={height}
      axisLabels={["source/target token index (x)", "authoritative norm / weight (height)", "encoder memory (-z) ↔ decoder queries (+z)"]}
      legend={legend}
      hud={hud}
      scope={scope}
      currentRevision={Number(result?.state_revision ?? 0)}
      scopeNotice={selection.scopeNotice}
      derivedLabels={derived}
      tableLabel={`Cross-attention graph items (${items.length}; source memory, decoder self-attention, rectangular cross Q→K/V links, residual branches and caches)`}
      searchPlaceholder="filter graph rows (token, query, cross, layer, head, weight, cache…)"
    />
  );
}

export default CrossGraph3D;
