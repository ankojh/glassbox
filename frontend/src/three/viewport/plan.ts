import type { ViewportPlanSlot, ViewportScope } from "../../store";

export type PlanSlot = { slot: number; slot_id: string; source: number; occurrence: number };

/** Authoritative Python graph_plan aligned to the trace slot axis, with v1 fallbacks only when absent. */
export function normalizePlan(scope: ViewportScope | null | undefined, L: number): PlanSlot[] {
  const raw = scope?.graph_plan ?? [];
  const bySlot = new Map<number, ViewportPlanSlot>();
  raw.forEach((p, i) => {
    const slot = Number.isInteger(p?.slot) ? Number(p.slot) : i;
    bySlot.set(slot, p);
  });
  const out: PlanSlot[] = [];
  for (let i = 0; i < L; i++) {
    const p = bySlot.get(i) ?? raw[i];
    const source = Number(p?.source);
    const occurrence = Number(p?.occurrence);
    out.push({
      slot: i,
      slot_id: String(p?.slot_id ?? `v1-slot-${i}`),
      source: Number.isFinite(source) ? source : i,
      occurrence: Number.isFinite(occurrence) ? occurrence : 0,
    });
  }
  return out;
}

export function slotLayerText(p: PlanSlot): string {
  const occ = p.occurrence > 0 ? ` #${p.occurrence + 1}` : "";
  return `L${p.source}${occ}`;
}

export function slotLabel(p: PlanSlot): string {
  return `slot ${p.slot} · ${p.slot_id} → ${slotLayerText(p)}`;
}

export function scopeSummary(scope: ViewportScope | null | undefined, currentRevision?: number): string {
  if (!scope) return `unbound${currentRevision !== undefined ? ` · session rev ${currentRevision}` : ""}`;
  const seq = (scope.sequence ?? "–").slice(0, 14);
  return `bound · rev ${scope.revision} · branch ${scope.branch ?? 0} · seq ${seq} · model v${scope.model_version ?? "?"}${scope.graph_active ? " · graph active" : ""}`;
}
