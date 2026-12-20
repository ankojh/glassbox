import { useMemo, useRef } from "react";
import { Canvas, ThreeEvent } from "@react-three/fiber";
import { Html, Line, OrbitControls } from "@react-three/drei";
import { getRamp, vis } from "../lib/color";
import { CameraEaseIn } from "../lib/motion";

/** Each token's residual vector, layer by layer, as a path through PCA space. */
export default function Trajectory3D({
  coords, L, T, tokens, sel, onPick, theme,
}: {
  coords: Float32Array; L: number; T: number; tokens: string[]; sel: number | null; onPick: (t: number) => void; theme: string;
}) {
  const { paths, scale } = useMemo(() => {
    let m = 1e-9;
    for (const v of coords) m = Math.max(m, Math.abs(v));
    const s = 4 / m;
    const paths: [number, number, number][][] = [];
    for (let t = 0; t < T; t++) {
      const p: [number, number, number][] = [];
      for (let l = 0; l < L; l++) {
        const i = (l * T + t) * 3;
        p.push([coords[i] * s, coords[i + 1] * s, coords[i + 2] * s]);
      }
      paths.push(p);
    }
    return { paths, scale: s };
  }, [coords, L, T]);
  const ramp = getRamp("seq");
  const dim = theme === "dark" ? "#555" : "#c4c4bd";
  const label: React.CSSProperties = {
    fontFamily: "var(--mono)", fontSize: 11, whiteSpace: "pre", pointerEvents: "none", padding: "0 3px", borderRadius: 3,
    color: theme === "dark" ? "#eee" : "#111", background: theme === "dark" ? "rgba(20,20,20,.75)" : "rgba(255,255,255,.85)",
  };
  const portal = useRef<HTMLDivElement>(null!);
  return (
    <div style={{ position: "absolute", inset: 0 }}>
    <div ref={portal} style={{ position: "absolute", inset: 0, pointerEvents: "none", overflow: "hidden" }} />
    <Canvas frameloop="demand" dpr={[1, 1.5]} camera={{ position: [0, 1.5, 7], fov: 50 }}>
      <CameraEaseIn />
      {paths.map((p, t) => {
        const on = sel === t;
        return (
          <group key={t}>
            <Line points={p} color={on ? "#f07a1a" : dim} lineWidth={on ? 3 : 1} transparent opacity={on ? 1 : 0.6} />
            {(on || T <= 60) && p.map((q, l) => {
              const c = ramp(0.2 + (0.8 * l) / Math.max(1, L - 1));
              return (
                <mesh key={l} position={q} onClick={(e: ThreeEvent<MouseEvent>) => { e.stopPropagation(); onPick(t); }}>
                  <sphereGeometry args={[on ? 0.07 : 0.045, 8, 8]} />
                  <meshBasicMaterial color={on ? "#f07a1a" : `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`} />
                </mesh>
              );
            })}
            {(on || T <= 24) && (
              <Html portal={portal} position={p[p.length - 1]}>
                <div style={{ ...label, fontWeight: on ? 600 : 400 }}>{vis(tokens[t])}</div>
              </Html>
            )}
            {on && (
              <Html portal={portal} position={p[0]}>
                <div style={label}>embedding</div>
              </Html>
            )}
          </group>
        );
      })}
      <axesHelper args={[1.5]} />
      <OrbitControls makeDefault enableDamping={false} />
    </Canvas>
    </div>
  );
}
