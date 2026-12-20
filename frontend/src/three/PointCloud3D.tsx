import { useMemo, useRef, useState } from "react";
import { Canvas, ThreeEvent } from "@react-three/fiber";
import { Html, Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { CameraEaseIn } from "../lib/motion";

export type Pt = { x: number; y: number; z: number; label: string; color: [number, number, number]; size?: number; id?: number };

/** A cheap point cloud with hover labels and optional always-on labels and polylines. */
export default function PointCloud3D({
  points, labels = [], lines = [], onPick, theme, scale = 1,
}: {
  points: Pt[]; labels?: { x: number; y: number; z: number; text: string; strong?: boolean }[];
  lines?: { pts: [number, number, number][]; color: string; width?: number }[];
  onPick?: (i: number) => void; theme: string; scale?: number;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const pos = new Float32Array(points.length * 3);
    const col = new Float32Array(points.length * 3);
    points.forEach((p, i) => {
      pos[i * 3] = p.x * scale; pos[i * 3 + 1] = p.y * scale; pos[i * 3 + 2] = p.z * scale;
      col[i * 3] = p.color[0]; col[i * 3 + 1] = p.color[1]; col[i * 3 + 2] = p.color[2];
    });
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    g.computeBoundingSphere();
    return g;
  }, [points, scale]);
  const hp = hover !== null ? points[hover] : null;
  const labelStyle = (strong?: boolean): React.CSSProperties => ({
    fontFamily: "var(--mono)", fontSize: strong ? 12 : 10.5, whiteSpace: "pre", pointerEvents: "none",
    color: theme === "dark" ? "#eee" : "#111", background: theme === "dark" ? "rgba(20,20,20,.75)" : "rgba(255,255,255,.8)",
    padding: "0 3px", borderRadius: 3, fontWeight: strong ? 600 : 400, transform: "translate(6px,-50%)",
  });
  const portal = useRef<HTMLDivElement>(null!);
  return (
    <div style={{ position: "absolute", inset: 0 }}>
    <div ref={portal} style={{ position: "absolute", inset: 0, pointerEvents: "none", overflow: "hidden" }} />
    <Canvas frameloop="demand" dpr={[1, 1.5]} camera={{ position: [0, 0, 6.5], fov: 50 }} raycaster={{ params: { Points: { threshold: 0.06 } } as any }}>
      <CameraEaseIn />
      <points geometry={geo}
        onPointerMove={(e: ThreeEvent<PointerEvent>) => { e.stopPropagation(); setHover(e.index ?? null); }}
        onPointerOut={() => setHover(null)}
        onClick={(e: ThreeEvent<MouseEvent>) => { e.stopPropagation(); if (e.index !== undefined) onPick?.(e.index); }}>
        <pointsMaterial size={0.09} vertexColors sizeAttenuation />
      </points>
      {lines.map((l, i) => (
        <Line key={i} points={l.pts.map((p) => p.map((v) => v * scale) as [number, number, number])} color={l.color} lineWidth={l.width ?? 1.5} />
      ))}
      {labels.map((l, i) => (
        <Html portal={portal} key={i} position={[l.x * scale, l.y * scale, l.z * scale]} zIndexRange={[10, 0]}>
          <div style={labelStyle(l.strong)}>{l.text}</div>
        </Html>
      ))}
      {hp && (
        <Html portal={portal} position={[hp.x * scale, hp.y * scale, hp.z * scale]} zIndexRange={[20, 10]}>
          <div style={labelStyle(true)}>{hp.label}</div>
        </Html>
      )}
      <axesHelper args={[1.2 * scale]} />
      <OrbitControls makeDefault enableDamping={false} />
    </Canvas>
    </div>
  );
}
