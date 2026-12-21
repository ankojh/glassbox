import { useEffect, useMemo, useRef } from "react";
import type { RefObject } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { Html } from "@react-three/drei";
import * as THREE from "three";
import type { ClipState, SceneClip, ViewportBounds, ViewportItem } from "./types";

export function ClippingRuntime({ clip, plane }: { clip: ClipState; plane: THREE.Plane }) {
  const gl = useThree((s) => s.gl);
  const scene = useThree((s) => s.scene);
  const invalidate = useThree((s) => s.invalidate);
  const prevCount = useRef(0);

  useEffect(() => {
    const sign = clip.flip ? -1 : 1;
    plane.normal.set(
      clip.axis === "x" ? sign : 0,
      clip.axis === "y" ? sign : 0,
      clip.axis === "z" ? sign : 0,
    );
    plane.constant = -sign * clip.value;
    gl.clippingPlanes = clip.enabled ? [plane] : [];
    const nextCount = clip.enabled ? 1 : 0;
    if (prevCount.current !== nextCount) {
      prevCount.current = nextCount;
      scene.traverse((o: any) => {
        const mats = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
        for (const m of mats) {
          if (m && typeof m === "object") m.needsUpdate = true;
        }
      });
    }
    invalidate();
    return () => {
      gl.clippingPlanes = [];
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [clip.enabled, clip.axis, clip.value, clip.flip, plane, gl, scene, invalidate]);

  return null;
}

export function FramePulse({ onFrame }: { onFrame: () => void }) {
  const cb = useRef(onFrame);
  cb.current = onFrame;
  useFrame(() => { cb.current(); });
  return null;
}

export function DirtyOnChange({ token }: { token: string }) {
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => {
    invalidate();
  }, [token, invalidate]);
  return null;
}

export function ContextWatcher({ onLost }: { onLost: () => void }) {
  const gl = useThree((s) => s.gl);
  const onLostRef = useRef(onLost);
  onLostRef.current = onLost;
  useEffect(() => {
    const canvas = gl.domElement;
    const lost = (e: Event) => {
      if ((gl as any).__vpDisposing) return;
      e.preventDefault();
      onLostRef.current();
    };
    canvas.addEventListener("webglcontextlost", lost, false);
    return () => canvas.removeEventListener("webglcontextlost", lost, false);
  }, [gl]);
  return null;
}

export function ResourceGuard({ onDispose }: { onDispose: (info: { geometries: number; materials: number }) => void }) {
  const gl = useThree((s) => s.gl);
  const scene = useThree((s) => s.scene);
  const onDisposeRef = useRef(onDispose);
  onDisposeRef.current = onDispose;
  const collectedRef = useRef<{ geos: Set<any>; mats: Set<any> } | null>(null);
  if (!collectedRef.current) collectedRef.current = { geos: new Set(), mats: new Set() };

  // Collect scene resources after every committed render so cleanup still has them
  // even if the renderer detaches scene children before this effect is torn down.
  useEffect(() => {
    const { geos, mats } = collectedRef.current!;
    scene.traverse((o: any) => {
      if (o.geometry) geos.add(o.geometry);
      const list = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
      for (const m of list) if (m) mats.add(m);
    });
  });

  useEffect(() => {
    let disposed = false;
    return () => {
      if (disposed) return;
      disposed = true;
      const { geos, mats } = collectedRef.current!;
      scene.traverse((o: any) => {
        if (o.geometry) geos.add(o.geometry);
        const list = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
        for (const m of list) if (m) mats.add(m);
      });
      let geometries = 0;
      let materials = 0;
      geos.forEach((g) => {
        try { g.dispose?.(); } catch {}
        geometries++;
      });
      mats.forEach((m) => {
        try { m.dispose?.(); } catch {}
        materials++;
      });
      geos.clear();
      mats.clear();
      try { gl.clippingPlanes = []; } catch {}
      try { gl.renderLists?.dispose?.(); } catch {}
      try { gl.dispose(); } catch {}
      try {
        (gl as any).__vpDisposing = true;
        gl.forceContextLoss?.();
      } catch {}
      onDisposeRef.current({ geometries, materials });
    };
  }, [gl, scene]);
  return null;
}

export function SharedAxes({
  axisLabels,
  bounds,
  portal,
}: {
  axisLabels: [string, string, string];
  bounds: ViewportBounds;
  portal: RefObject<HTMLDivElement>;
}) {
  const extent = Math.max(
    bounds.max[0] - bounds.min[0],
    bounds.max[1] - bounds.min[1],
    bounds.max[2] - bounds.min[2],
    0.5,
  );
  const len = Math.max(1.0, Math.min(4.0, extent * 0.3));
  const labelStyle: React.CSSProperties = { pointerEvents: "none" };
  return (
    <>
      <axesHelper args={[len]} />
      {portal.current && (
        <>
          <Html portal={portal as RefObject<HTMLElement>} position={[len * 1.06, len * 0.08, 0]} zIndexRange={[3, 0]} style={labelStyle}>
            <span className="vp-axis-label vp-axis-x">X · {axisLabels[0]}</span>
          </Html>
          <Html portal={portal as RefObject<HTMLElement>} position={[0, len * 1.12, 0]} zIndexRange={[3, 0]} style={labelStyle}>
            <span className="vp-axis-label vp-axis-y">Y · {axisLabels[1]}</span>
          </Html>
          <Html portal={portal as RefObject<HTMLElement>} position={[0, -len * 0.08, len * 1.06]} zIndexRange={[3, 0]} style={labelStyle}>
            <span className="vp-axis-label vp-axis-z">Z · {axisLabels[2]}</span>
          </Html>
        </>
      )}
    </>
  );
}

export function SharedCrosshair({
  item,
  visible,
  bounds,
  portal,
}: {
  item: ViewportItem | null;
  visible: boolean;
  bounds: ViewportBounds;
  portal: RefObject<HTMLDivElement>;
}) {
  const extent = Math.max(
    bounds.max[0] - bounds.min[0],
    bounds.max[1] - bounds.min[1],
    bounds.max[2] - bounds.min[2],
    0.5,
  );
  const len = Math.max(0.25, Math.min(2.5, extent * 0.07));
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const pos = new Float32Array([
      -len, 0, 0, len, 0, 0,
      0, -len, 0, 0, len, 0,
      0, 0, -len, 0, 0, len,
    ]);
    const col = new Float32Array([
      0.85, 0.24, 0.2, 0.85, 0.24, 0.2,
      0.2, 0.68, 0.33, 0.2, 0.68, 0.33,
      0.24, 0.42, 0.9, 0.24, 0.42, 0.9,
    ]);
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    return g;
  }, [len]);
  useEffect(() => () => geo.dispose(), [geo]);
  if (!visible || !item) return null;
  const r = Math.max(0.025, len * 0.085);
  return (
    <group position={item.world}>
      <lineSegments geometry={geo} renderOrder={30}>
        <lineBasicMaterial vertexColors depthTest={false} transparent opacity={0.95} />
      </lineSegments>
      <mesh renderOrder={31}>
        <sphereGeometry args={[r, 10, 10]} />
        <meshBasicMaterial color="#f07a1a" depthTest={false} transparent opacity={0.95} />
      </mesh>
      {portal.current && (
        <Html portal={portal as RefObject<HTMLElement>} position={[0, 0, 0]} zIndexRange={[15, 8]} style={{ pointerEvents: "none" }}>
          <div className="vp-crosshair-3d" aria-hidden="true">⌖</div>
        </Html>
      )}
    </group>
  );
}

export function CutPlaneVisual({
  clip,
  bounds,
  portal,
}: {
  clip: ClipState;
  bounds: ViewportBounds;
  portal: RefObject<HTMLDivElement>;
}) {
  const axisIdx = clip.axis === "x" ? 0 : clip.axis === "y" ? 1 : 2;
  const ex = Math.max(0.25, bounds.max[0] - bounds.min[0]);
  const ey = Math.max(0.25, bounds.max[1] - bounds.min[1]);
  const ez = Math.max(0.25, bounds.max[2] - bounds.min[2]);
  const extent = Math.max(ex, ey, ez);
  const offset = (clip.flip ? -1 : 1) * extent * 0.002;
  const cx = (bounds.min[0] + bounds.max[0]) / 2;
  const cy = (bounds.min[1] + bounds.max[1]) / 2;
  const cz = (bounds.min[2] + bounds.max[2]) / 2;
  const pos: [number, number, number] =
    axisIdx === 0 ? [clip.value + offset, cy, cz] : axisIdx === 1 ? [cx, clip.value + offset, cz] : [cx, cy, clip.value + offset];
  const rotation: [number, number, number] =
    axisIdx === 0 ? [0, Math.PI / 2, 0] : axisIdx === 1 ? [-Math.PI / 2, 0, 0] : [0, 0, 0];
  const w = axisIdx === 0 ? ez : axisIdx === 1 ? ex : ex;
  const h = axisIdx === 0 ? ey : axisIdx === 1 ? ez : ey;
  const borderGeo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const hw = w / 2, hh = h / 2;
    const pts = new Float32Array([
      -hw, -hh, 0, hw, -hh, 0, hw, -hh, 0, hw, hh, 0,
      hw, hh, 0, -hw, hh, 0, -hw, hh, 0, -hw, -hh, 0,
    ]);
    g.setAttribute("position", new THREE.BufferAttribute(pts, 3));
    return g;
  }, [w, h]);
  useEffect(() => () => borderGeo.dispose(), [borderGeo]);
  if (!clip.enabled) return null;
  return (
    <group position={pos} rotation={rotation}>
      <mesh renderOrder={5}>
        <planeGeometry args={[w, h]} />
        <meshBasicMaterial color="#2d55c8" transparent opacity={0.07} side={THREE.DoubleSide} depthWrite={false} />
      </mesh>
      <lineSegments geometry={borderGeo} renderOrder={6}>
        <lineBasicMaterial color="#2d55c8" transparent opacity={0.55} depthWrite={false} />
      </lineSegments>
      {portal.current && (
        <Html portal={portal as RefObject<HTMLElement>} position={[w / 2, h / 2, 0]} zIndexRange={[7, 4]} style={{ pointerEvents: "none" }}>
          <span className="vp-cut-tag">
            cut {clip.axis.toUpperCase()} {clip.flip ? "≤" : "≥"} {clip.value.toFixed(2)}
          </span>
        </Html>
      )}
    </group>
  );
}

export function HoverTag({
  item,
  portal,
}: {
  item: ViewportItem | null;
  portal: RefObject<HTMLDivElement>;
}) {
  if (!portal.current || !item) return null;
  return (
    <Html portal={portal as RefObject<HTMLElement>} position={item.world} zIndexRange={[14, 9]} style={{ pointerEvents: "none" }}>
      <div className="vp-hover-tag">{item.label}</div>
    </Html>
  );
}

export function sceneClipFrom(clip: ClipState, plane: THREE.Plane): SceneClip {
  return {
    enabled: clip.enabled,
    axis: clip.axis,
    value: clip.value,
    flip: clip.flip,
    plane,
    isClipped: (p) => {
      if (!clip.enabled) return false;
      const x = Array.isArray(p) ? p[0] : p.x;
      const y = Array.isArray(p) ? p[1] : p.y;
      const z = Array.isArray(p) ? p[2] : p.z;
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return false;
      return plane.distanceToPoint(new THREE.Vector3(x, y, z)) < -1e-4;
    },
  };
}
