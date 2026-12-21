import type { ViewportItem } from "../three/viewport/types";
import type { MemoryBlock, MemoryHole } from "./api";

export const MEMORY_SPACING = 1.25;

export type MemoryExtra = { kind: "cache" | "params"; block: MemoryBlock };

function shortText(t: any, n = 16): string {
  const s = String(t ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

export function memoryTransform(blocks: MemoryBlock[], holes: MemoryHole[]) {
  let mn = [Infinity, Infinity, Infinity];
  let mx = [-Infinity, -Infinity, -Infinity];
  let any = false;
  for (const b of blocks) {
    const c = b.coord;
    if (!Array.isArray(c) || c.length !== 3) continue;
    any = true;
    for (let k = 0; k < 3; k++) {
      const v = Number(c[k]);
      if (!Number.isFinite(v)) continue;
      if (v < mn[k]) mn[k] = v;
      if (v > mx[k]) mx[k] = v;
    }
  }
  for (const h of holes) {
    if (!h.visible || !Array.isArray(h.coord)) continue;
    const c = h.coord;
    const sp = Array.isArray(h.span) ? h.span : [1, 1, 1];
    any = true;
    for (let k = 0; k < 3; k++) {
      const v = Number(c[k]);
      const s = Number(sp[k] ?? 1);
      if (!Number.isFinite(v)) continue;
      if (v - s / 2 < mn[k]) mn[k] = v - s / 2;
      if (v + s / 2 > mx[k]) mx[k] = v + s / 2;
    }
  }
  if (!any) return { center: [0, 0, 0] as [number, number, number], spacing: MEMORY_SPACING, span: 4 };
  const center: [number, number, number] = [(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2];
  const span = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 1);
  return { center, spacing: MEMORY_SPACING, span };
}

export function buildMemoryItems(
  blocks: MemoryBlock[],
  holes: MemoryHole[],
  mode: "cache" | "params",
  transformOverride?: ReturnType<typeof memoryTransform>,
): { items: ViewportItem[]; transform: ReturnType<typeof memoryTransform> } {
  const transform = transformOverride ?? memoryTransform(blocks, holes);
  const out: ViewportItem[] = [];
  for (const b of blocks) {
    const c = b.coord;
    if (!Array.isArray(c) || c.length !== 3) continue;
    const world: [number, number, number] = [
      (Number(c[0]) - transform.center[0]) * transform.spacing,
      (Number(c[1]) - transform.center[1]) * transform.spacing,
      (Number(c[2]) - transform.center[2]) * transform.spacing,
    ];
    const extra: MemoryExtra = { kind: mode === "cache" ? "cache" : "params", block: b };
    if (mode === "cache") {
      const token = shortText(b.text, 14);
      const state = String(b.status ?? "clean");
      const label = `${b.which === "k" ? "K" : "V"} slot ${b.slot} uid ${b.uid} ${token} · ${b.layer_slot_id} (layer slot ${b.layer_slot}, source L${b.source_layer}) · KV head ${b.kv_head} · ${state} · ${b.bytes} B · norm ${Number(b.value ?? 0).toFixed(4)}`;
      out.push({
        id: String(b.id),
        world,
        label,
        value: typeof b.value === "number" ? b.value : null,
        extra,
        cells: [
          b.which === "k" ? "K" : "V",
          `${b.slot} · addr ${b.physical_addr}`,
          b.uid,
          token,
          b.pos ?? "–",
          `${b.layer_slot} · ${b.layer_slot_id} → L${b.source_layer}${b.occurrence > 0 ? `#${b.occurrence + 1}` : ""}`,
          b.kv_head,
          state,
          b.dtype,
          b.bytes,
          typeof b.value === "number" ? b.value.toFixed(5) : "—",
          b.highlight ? String(b.highlight) : "—",
        ],
        searchText: `${b.id} cache ${b.which} slot ${b.slot} uid ${b.uid} token ${b.text} pos ${b.pos ?? ""} layer_slot ${b.layer_slot} ${b.layer_slot_id} source layer ${b.source_layer} head ${b.kv_head} state ${state} dtype ${b.dtype} bytes ${b.bytes} highlight ${b.highlight ?? ""} addr ${b.physical_addr}`,
      });
    } else {
      const aliases = Array.isArray(b.aliases) ? b.aliases.join(", ") : b.tensor;
      const state = String(b.status ?? "clean");
      const label = `${b.tensor}${b.aliases?.length > 1 ? ` (aliases: ${aliases})` : ""} · rows [${b.row_start},${b.row_end}) cols [${b.col_start},${b.col_end}) · ${b.bytes} B · ${b.dtype} · ${state}`;
      out.push({
        id: String(b.id),
        world,
        label,
        value: typeof b.value === "number" ? b.value : null,
        extra,
        cells: [
          b.tensor,
          b.aliases?.length > 1 ? aliases : "—",
          `[${b.row_start},${b.row_end})`,
          `[${b.col_start},${b.col_end})`,
          `${b.rows}×${b.cols} = ${b.elements}`,
          b.dtype,
          b.bytes,
          typeof b.value === "number" ? b.value.toPrecision(5) : "—",
          state,
          b.highlight ? String(b.highlight) : b.recent_write ? "recent write" : "—",
        ],
        searchText: `${b.id} param tensor ${b.tensor} aliases ${aliases} rows ${b.row_start} ${b.row_end} cols ${b.col_start} ${b.col_end} elements ${b.elements} bytes ${b.bytes} dtype ${b.dtype} state ${state} highlight ${b.highlight ?? ""} recent ${b.recent_write ? "write" : ""}`,
      });
    }
  }
  return { items: out, transform };
}
