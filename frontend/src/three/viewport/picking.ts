import * as THREE from "three";
import type { ClipAxis, SceneClip } from "./types";

export function makeClippingPlane(clip: { axis: ClipAxis; value: number; flip: boolean }): THREE.Plane {
  const sign = clip.flip ? -1 : 1;
  const normal = new THREE.Vector3(
    clip.axis === "x" ? sign : 0,
    clip.axis === "y" ? sign : 0,
    clip.axis === "z" ? sign : 0,
  );
  return new THREE.Plane(normal, -sign * clip.value);
}

export function isClippedPoint(
  clip: { enabled: boolean; plane: THREE.Plane },
  p: THREE.Vector3 | [number, number, number],
): boolean {
  if (!clip.enabled) return false;
  const x = Array.isArray(p) ? p[0] : p.x;
  const y = Array.isArray(p) ? p[1] : p.y;
  const z = Array.isArray(p) ? p[2] : p.z;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return false;
  return clip.plane.distanceToPoint(new THREE.Vector3(x, y, z)) < -1e-4;
}

/**
 * Find the nearest intersection that is both on our object and on the visible
 * side of the cut plane. This lets a click pass through clipped geometry to
 * the next visible object (and ignores clipped point-cloud points).
 */
export function pickHit(
  e: any,
  clip: SceneClip,
  object: any | null | undefined,
  kind: "instances" | "points",
): any | null {
  const list = Array.isArray(e?.intersections) && e.intersections.length ? e.intersections : [e];
  for (const it of list) {
    if (!it || !it.point) continue;
    if (object && it.object && it.object !== object) continue;
    const hasId = kind === "points" ? it.index !== undefined : it.instanceId !== undefined;
    if (!hasId) continue;
    if (clip.enabled && clip.isClipped(it.point)) continue;
    return it;
  }
  return null;
}

export function additiveFromEvent(e: any): boolean {
  const ne = e?.nativeEvent ?? e;
  return !!(ne?.shiftKey || ne?.ctrlKey || ne?.metaKey);
}

/** Orbit/pan drags end with a pointer-up; ignore that as a pick gesture. */
export function isClickGesture(e: any): boolean {
  return !(typeof e?.delta === "number" && e.delta > 4);
}
