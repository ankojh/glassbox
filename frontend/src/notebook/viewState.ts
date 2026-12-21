// Capture and restore ticket 23 viewport state for ticket 30 saved children.
// Only structural view state is captured here (stable cell ids, camera, cut
// plane, saved views); prompt text/token text never enters this payload.
import { useLab } from "../store";

type AnyObj = Record<string, any>;

const SAFE_ID_RE = /^[^\x00-\x1f\x7f<>]+$/;

function cleanId(raw: any): string | null {
  if (typeof raw !== "string" || !raw || raw.length > 200) return null;
  if (!SAFE_ID_RE.test(raw) || raw.includes("..") || raw.startsWith("/") || raw.startsWith("\\")) return null;
  return raw;
}

function cleanIds(raw: any, max = 256): string[] {
  if (!Array.isArray(raw)) return [];
  const out: string[] = [];
  for (const x of raw.slice(0, max)) {
    const id = cleanId(x);
    if (id) out.push(id);
  }
  return Array.from(new Set(out));
}

function finiteVec(v: any): [number, number, number] | null {
  if (!Array.isArray(v) || v.length !== 3) return null;
  const out = v.map((x) => Number(x));
  if (!out.every((x) => Number.isFinite(x))) return null;
  return out as [number, number, number];
}

function cleanCamera(raw: any): AnyObj | null {
  if (!raw || typeof raw !== "object") return null;
  const position = finiteVec(raw.position);
  const target = finiteVec(raw.target);
  if (!position || !target) return null;
  const fov = Number(raw.fov);
  const zoom = Number(raw.zoom);
  const orthoHeight = Number(raw.orthoHeight);
  return {
    projection: raw.projection === "orthographic" ? "orthographic" : "perspective",
    position,
    target,
    fov: Number.isFinite(fov) && fov > 0 ? fov : 50,
    zoom: Number.isFinite(zoom) && zoom > 0 ? zoom : 1,
    orthoHeight: Number.isFinite(orthoHeight) && orthoHeight > 0 ? orthoHeight : 1,
  };
}

function cleanClip(raw: any): AnyObj {
  if (!raw || typeof raw !== "object") return { enabled: false, axis: "x", value: 0, flip: false };
  const axis = raw.axis === "y" || raw.axis === "z" ? raw.axis : "x";
  const value = Number(raw.value);
  return { enabled: !!raw.enabled, axis, value: Number.isFinite(value) ? value : 0, flip: !!raw.flip };
}

function cleanSavedViews(raw: any): AnyObj[] {
  if (!Array.isArray(raw)) return [];
  const out: AnyObj[] = [];
  for (let i = 0; i < raw.length && out.length < 32; i++) {
    const v = raw[i];
    if (!v || typeof v !== "object") continue;
    const camera = cleanCamera(v.camera);
    if (!camera) continue;
    let name = typeof v.name === "string" ? v.name.replace(/[\x00-\x1f\x7f]/g, " ").trim().slice(0, 80) : "";
    if (!name) name = `View ${i + 1}`;
    if (name.includes("..") || name.startsWith("/") || name.startsWith("\\")) name = `View ${i + 1}`;
    const savedAt = Number(v.savedAt);
    out.push({
      name,
      camera,
      clip: cleanClip(v.clip),
      savedAt: Number.isFinite(savedAt) ? savedAt : 0,
    });
  }
  return out;
}

function readSavedFromStorage(viewKey: string): AnyObj[] {
  try {
    if (typeof window === "undefined") return [];
    const raw = window.localStorage.getItem(`lab-viewport-saved:v1:${viewKey}`);
    if (!raw) return [];
    return cleanSavedViews(JSON.parse(raw));
  } catch {
    return [];
  }
}

function cleanSelectionForCapture(sel: AnyObj): AnyObj {
  const out: AnyObj = {};
  for (const key of ["selectedCell", "appliedSelection", "selectedBin"]) {
    if (sel[key] !== undefined && sel[key] !== null) out[key] = sel[key];
  }
  if (sel.scope && typeof sel.scope === "object") {
    const sc = sel.scope;
    out.scope = {
      controlId: typeof sc.controlId === "string" ? sc.controlId : null,
      runId: typeof sc.runId === "string" ? sc.runId : null,
      branch: Number.isFinite(Number(sc.branch)) ? Number(sc.branch) : null,
      revision: Number.isFinite(Number(sc.revision)) ? Number(sc.revision) : null,
      cursor: typeof sc.cursor === "string" ? sc.cursor : null,
      eventIndex: Number.isFinite(Number(sc.eventIndex)) ? Number(sc.eventIndex) : null,
      axes: Array.isArray(sc.axes) ? sc.axes.slice(0, 16) : [],
      shape: Array.isArray(sc.shape) ? sc.shape.slice(0, 16) : [],
    };
  }
  return out;
}

/** Capture current live 3D viewport cameras/selections plus linked table selection. */
export function captureViewState(): AnyObj {
  const viewports: AnyObj = {};
  const registry: AnyObj = typeof window !== "undefined" ? ((window as any).__labViewports || {}) : {};
  for (const [viewKey, entry] of Object.entries<AnyObj>(registry)) {
    if (!entry || typeof entry !== "object") continue;
    try {
      const camera = cleanCamera(typeof entry.getCamera === "function" ? entry.getCamera() : null);
      const selectedIds = cleanIds(typeof entry.getSelectedIds === "function" ? entry.getSelectedIds() : []);
      const primaryRaw = typeof entry.getPrimaryId === "function" ? entry.getPrimaryId() : null;
      const primaryId = cleanId(primaryRaw);
      const clip = cleanClip(typeof entry.getClip === "function" ? entry.getClip() : null);
      let savedViews = readSavedFromStorage(viewKey);
      try {
        const raw = typeof window !== "undefined" ? window.localStorage.getItem(`lab-viewport-saved:v1:${viewKey}`) : null;
        if (raw) savedViews = cleanSavedViews(JSON.parse(raw));
      } catch {}
      const item: AnyObj = {
        viewKey: String(viewKey).slice(0, 120),
        sceneKind: typeof entry.sceneKind === "string" ? entry.sceneKind.slice(0, 80) : "",
        selectedIds,
        primaryId: primaryId && selectedIds.includes(primaryId) ? primaryId : selectedIds[selectedIds.length - 1] ?? null,
        clip,
        savedViews,
      };
      if (camera) item.camera = camera;
      viewports[item.viewKey] = item;
    } catch {
      // A broken viewport must not block saving the rest of the record.
    }
  }
  const st: any = useLab.getState();
  const slice = st?.debug?.slice || {};
  const selection: AnyObj = {
    selPos: Number.isFinite(Number(st?.selPos)) ? Number(st.selPos) : null,
    selLayer: Number.isFinite(Number(st?.selLayer)) ? Number(st.selLayer) : null,
    selHead: Number.isFinite(Number(st?.selHead)) ? Number(st.selHead) : null,
    debug: {
      selToken: st?.debug?.selToken ?? null,
      selWord: st?.debug?.selWord ?? null,
      selOutputToken: st?.debug?.selOutputToken ?? null,
      selSamplerStage: st?.debug?.selSamplerStage ?? null,
      selectedEventIndex: st?.debug?.selectedEventIndex ?? null,
    },
    slice: cleanSelectionForCapture(slice),
  };
  const selectedCells: AnyObj[] = [];
  for (const [viewKey, vv] of Object.entries<AnyObj>(viewports)) {
    if ((vv.selectedIds?.length ?? 0) > 0 || vv.primaryId) {
      selectedCells.push({
        kind: "viewport_selection",
        viewKey,
        selectedIds: [...(vv.selectedIds || [])],
        primaryId: vv.primaryId ?? null,
      });
    }
  }
  if (slice.selectedCell && typeof slice.selectedCell === "object") {
    selectedCells.push({ kind: "tensor_cell", ...slice.selectedCell });
  }
  if (slice.appliedSelection && typeof slice.appliedSelection === "object") {
    selectedCells.push({ kind: "tensor_selection", ...slice.appliedSelection });
  }
  return {
    captured_at: Date.now() / 1000,
    viewports,
    selection,
    selected_cells: selectedCells,
  };
}

/** Apply a verified reopened view_state to mounted viewports; returns what was restored. */
export function applySavedViewState(viewState: AnyObj | null | undefined): { applied: string[]; skipped: string[] } {
  const applied: string[] = [];
  const skipped: string[] = [];
  if (!viewState || typeof viewState !== "object") return { applied, skipped };
  const registry: AnyObj = typeof window !== "undefined" ? ((window as any).__labViewports || {}) : {};
  for (const [viewKey, vv] of Object.entries<AnyObj>(viewState.viewports || {})) {
    const entry = registry[viewKey];
    if (!entry) {
      skipped.push(viewKey);
      continue;
    }
    let did = false;
    try {
      if (vv.camera && typeof entry.applyCamera === "function") {
        const cam = cleanCamera(vv.camera);
        if (cam && entry.applyCamera(cam)) did = true;
      }
      if (vv.clip && typeof entry.applyClip === "function") {
        if (entry.applyClip(cleanClip(vv.clip))) did = true;
      }
      if (Array.isArray(vv.selectedIds) && typeof entry.applySelection === "function") {
        entry.applySelection(cleanIds(vv.selectedIds), cleanId(vv.primaryId));
        did = true;
      }
      if (Array.isArray(vv.savedViews) && typeof entry.applySavedViews === "function") {
        entry.applySavedViews(cleanSavedViews(vv.savedViews));
        did = true;
      }
    } catch {
      did = false;
    }
    if (did) applied.push(viewKey);
    else skipped.push(viewKey);
  }
  // Restore simple linked-table selections into the store when present.
  try {
    const sel = viewState.selection || {};
    const patch: AnyObj = {};
    if (Number.isFinite(Number(sel.selPos))) patch.selPos = Number(sel.selPos);
    if (Number.isFinite(Number(sel.selLayer))) patch.selLayer = Number(sel.selLayer);
    if (Number.isFinite(Number(sel.selHead))) patch.selHead = Number(sel.selHead);
    if (Object.keys(patch).length && typeof (useLab.getState() as any).select === "function") {
      (useLab.getState() as any).select(patch);
      applied.push("selection");
    }
  } catch {}
  return { applied, skipped };
}
