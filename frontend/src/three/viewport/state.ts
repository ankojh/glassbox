import type { CameraState, ClipAxis, DefaultCamera, Projection, SavedView, ViewportBounds, ViewportItem } from "./types";

declare global {
  interface Window {
    __labViewports?: Record<string, any>;
    __labViewportMetrics?: ViewportMetrics;
  }
}

export type ViewportMetrics = {
  contextsCreated: number;
  contextsDisposed: number;
  liveContexts: number;
  geometriesDisposed: number;
  materialsDisposed: number;
  viewportsMounted: number;
  viewportsUnmounted: number;
};

const EMPTY_METRICS: ViewportMetrics = {
  contextsCreated: 0,
  contextsDisposed: 0,
  liveContexts: 0,
  geometriesDisposed: 0,
  materialsDisposed: 0,
  viewportsMounted: 0,
  viewportsUnmounted: 0,
};

export function getViewportMetrics(): ViewportMetrics {
  if (typeof window === "undefined") return { ...EMPTY_METRICS };
  if (!window.__labViewportMetrics) window.__labViewportMetrics = { ...EMPTY_METRICS };
  return window.__labViewportMetrics;
}

const CAM_MEM = new Map<string, CameraState>();
const SAVED_MEM = new Map<string, SavedView[]>();
const CAM_PREFIX = "lab-viewport-camera:v1:";
const SAVED_PREFIX = "lab-viewport-saved:v1:";

function finiteVec(v: any, fallback: [number, number, number]): [number, number, number] {
  if (!Array.isArray(v) || v.length < 3) return [...fallback];
  const out = [Number(v[0]), Number(v[1]), Number(v[2])] as [number, number, number];
  return out.every((x) => Number.isFinite(x)) ? out : [...fallback];
}

export function dist3(a: [number, number, number], b: [number, number, number]): number {
  const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export function makeDefaultCamera(def: DefaultCamera, projection: Projection = "perspective"): CameraState {
  const position = finiteVec(def.position, [0, 0, 6]);
  const target = finiteVec(def.target, [0, 0, 0]);
  const fov = Number.isFinite(Number(def.fov)) && Number(def.fov) > 0 ? Number(def.fov) : 50;
  const dist = Math.max(0.25, dist3(position, target));
  const orthoHeight = Math.max(0.5, 2 * dist * Math.tan((fov * Math.PI) / 360));
  return { projection, position, target, fov, zoom: 1, orthoHeight };
}

function normalizeCamera(raw: any, fallback: CameraState): CameraState {
  if (!raw || typeof raw !== "object") return { ...fallback };
  const projection: Projection = raw.projection === "orthographic" ? "orthographic" : raw.projection === "perspective" ? "perspective" : fallback.projection;
  const position = finiteVec(raw.position, fallback.position);
  const target = finiteVec(raw.target, fallback.target);
  const fov = Number.isFinite(Number(raw.fov)) && Number(raw.fov) > 0 ? Number(raw.fov) : fallback.fov;
  const zoom = Number.isFinite(Number(raw.zoom)) && Number(raw.zoom) > 0 ? Number(raw.zoom) : 1;
  const orthoHeight = Number.isFinite(Number(raw.orthoHeight)) && Number(raw.orthoHeight) > 0 ? Number(raw.orthoHeight) : fallback.orthoHeight;
  return { projection, position, target, fov, zoom, orthoHeight };
}

export function loadCamera(viewKey: string, fallback: CameraState): CameraState {
  const mem = CAM_MEM.get(viewKey);
  if (mem) return normalizeCamera(mem, fallback);
  try {
    if (typeof window !== "undefined") {
      const raw = window.localStorage.getItem(CAM_PREFIX + viewKey);
      if (raw) {
        const parsed = JSON.parse(raw);
        const cam = normalizeCamera(parsed, fallback);
        CAM_MEM.set(viewKey, cam);
        return cam;
      }
    }
  } catch {}
  const init = { ...fallback };
  CAM_MEM.set(viewKey, init);
  return init;
}

export function saveCamera(viewKey: string, state: CameraState): void {
  const copy: CameraState = {
    projection: state.projection,
    position: [state.position[0], state.position[1], state.position[2]],
    target: [state.target[0], state.target[1], state.target[2]],
    fov: state.fov,
    zoom: state.zoom,
    orthoHeight: state.orthoHeight,
  };
  CAM_MEM.set(viewKey, copy);
  try {
    if (typeof window !== "undefined") window.localStorage.setItem(CAM_PREFIX + viewKey, JSON.stringify(copy));
  } catch {}
}

export function readSavedViews(viewKey: string): SavedView[] {
  const mem = SAVED_MEM.get(viewKey);
  if (mem) return mem;
  try {
    if (typeof window !== "undefined") {
      const raw = window.localStorage.getItem(SAVED_PREFIX + viewKey);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          const fallback = makeDefaultCamera({ position: [0, 0, 6] });
          const clean: SavedView[] = parsed
            .filter((v) => v && typeof v === "object" && typeof v.name === "string")
            .map((v) => ({
              name: String(v.name).slice(0, 48),
              camera: normalizeCamera(v.camera, fallback),
              clip: normalizeClip(v.clip),
              savedAt: Number.isFinite(Number(v.savedAt)) ? Number(v.savedAt) : Date.now(),
            }));
          SAVED_MEM.set(viewKey, clean);
          return clean;
        }
      }
    }
  } catch {}
  SAVED_MEM.set(viewKey, []);
  return [];
}

export function writeSavedViews(viewKey: string, views: SavedView[]): void {
  SAVED_MEM.set(viewKey, views);
  try {
    if (typeof window !== "undefined") window.localStorage.setItem(SAVED_PREFIX + viewKey, JSON.stringify(views));
  } catch {}
}

export function normalizeClip(raw: any, fallback?: { axis?: ClipAxis; value?: number }): { enabled: boolean; axis: ClipAxis; value: number; flip: boolean } {
  const axis: ClipAxis = raw?.axis === "y" || raw?.axis === "z" ? raw.axis : fallback?.axis ?? "x";
  const value = Number.isFinite(Number(raw?.value)) ? Number(raw.value) : fallback?.value ?? 0;
  return { enabled: !!raw?.enabled, axis, value, flip: !!raw?.flip };
}

export function cloneClip(c: { enabled: boolean; axis: ClipAxis; value: number; flip: boolean }): { enabled: boolean; axis: ClipAxis; value: number; flip: boolean } {
  return { enabled: c.enabled, axis: c.axis, value: c.value, flip: c.flip };
}

export function computeWorldBounds(items: ViewportItem[], padFraction = 0.12): ViewportBounds {
  if (!items.length) return { min: [-1, -1, -1], max: [1, 1, 1] };
  const mn: [number, number, number] = [Infinity, Infinity, Infinity];
  const mx: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (const it of items) {
    for (let k = 0; k < 3; k++) {
      const v = it.world[k];
      if (!Number.isFinite(v)) continue;
      if (v < mn[k]) mn[k] = v;
      if (v > mx[k]) mx[k] = v;
    }
  }
  for (let k = 0; k < 3; k++) {
    if (!Number.isFinite(mn[k]) || !Number.isFinite(mx[k])) { mn[k] = -1; mx[k] = 1; }
    if (mx[k] - mn[k] < 1e-6) { mn[k] -= 0.5; mx[k] += 0.5; }
  }
  const extent = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 0.5);
  const pad = extent * padFraction;
  return {
    min: [mn[0] - pad, mn[1] - pad, mn[2] - pad],
    max: [mx[0] + pad, mx[1] + pad, mx[2] + pad],
  };
}

export function clipValueForAxis(bounds: ViewportBounds, axis: ClipAxis): number {
  const idx = axis === "x" ? 0 : axis === "y" ? 1 : 2;
  return (bounds.min[idx] + bounds.max[idx]) / 2;
}

export function clampClipValue(value: number, bounds: ViewportBounds, axis: ClipAxis): number {
  const idx = axis === "x" ? 0 : axis === "y" ? 1 : 2;
  const lo = bounds.min[idx], hi = bounds.max[idx];
  const span = Math.max(1e-6, hi - lo);
  if (!Number.isFinite(value)) return (lo + hi) / 2;
  return Math.max(lo, Math.min(hi, value));
}

export function fmtCoord(n: number, digits = 3): string {
  if (!Number.isFinite(n)) return "–";
  const a = Math.abs(n);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return n.toExponential(2);
  return n.toFixed(digits);
}

export function fmtWorld(w: [number, number, number]): string {
  return `${fmtCoord(w[0])}, ${fmtCoord(w[1])}, ${fmtCoord(w[2])}`;
}

/** WebGL availability probe. Loses the probe context immediately so it never counts as a live context. */
export function detectWebGL(): boolean {
  if (typeof window === "undefined" || typeof document === "undefined") return false;
  try {
    const c = document.createElement("canvas");
    const gl = (c.getContext("webgl2") || c.getContext("webgl") || c.getContext("experimental-webgl")) as WebGLRenderingContext | null;
    if (!gl) return false;
    try { gl.getExtension("WEBGL_lose_context")?.loseContext(); } catch {}
    return true;
  } catch {
    return false;
  }
}
