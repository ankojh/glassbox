import { useEffect, useRef } from "react";
import { Canvas, ThreeEvent, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { getRamp } from "../lib/color";
import { CameraEaseIn } from "../lib/motion";

/** The KV cache as a block of voxels: x = cache slot, y = layer, z = KV head. */
function Scene({
  norms, L, Hkv, S, flags, sel, onPick, theme,
}: {
  norms: Float32Array; L: number; Hkv: number; S: number;
  flags: ("ghost" | "stale" | "disabled" | "edited" | null)[];
  sel: { slot: number; layer: number; head: number } | null;
  onPick: (slot: number, layer: number, head: number) => void; theme: string;
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const n = L * Hkv * S;
  const sx = Math.min(0.5, 30 / Math.max(S, 1));
  const invalidate = useThree((st) => st.invalidate);
  useEffect(() => {
    const m = ref.current;
    if (!m) return;
    let mx = 1e-9;
    for (const v of norms) mx = Math.max(mx, v);
    const ramp = getRamp("seq");
    const o = new THREE.Object3D();
    const c = new THREE.Color();
    for (let l = 0; l < L; l++)
      for (let h = 0; h < Hkv; h++)
        for (let s = 0; s < S; s++) {
          const i = (l * Hkv + h) * S + s;
          const v = norms[i] / mx;
          o.position.set((s - S / 2) * sx, (l - L / 2) * 0.32, (h - Hkv / 2) * 0.8);
          const k = 0.35 + 0.65 * v;
          o.scale.set(sx * 0.85 * k, 0.26 * k, 0.6 * k);
          o.updateMatrix();
          m.setMatrixAt(i, o.matrix);
          const f = flags[s];
          if (sel && sel.slot === s && sel.layer === l && sel.head === h) c.set("#f07a1a");
          else if (f === "ghost") c.set(theme === "dark" ? "#b69cff" : "#7c3aed");
          else if (f === "stale") c.set(theme === "dark" ? "#f0b45a" : "#c27c0e");
          else if (f === "disabled") c.set(theme === "dark" ? "#444" : "#bbb");
          else {
            const r = ramp(0.25 + 0.75 * v);
            c.setRGB(r[0] / 255, r[1] / 255, r[2] / 255, THREE.SRGBColorSpace);
          }
          m.setColorAt(i, c);
        }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    invalidate();
  }, [norms, L, Hkv, S, flags, sel, theme, sx]);
  return (
    <>
      <CameraEaseIn />
      <ambientLight intensity={0.8} />
      <directionalLight position={[5, 10, 8]} intensity={1.1} />
      <instancedMesh ref={ref} args={[undefined as any, undefined as any, Math.max(1, n)]}
        onClick={(e: ThreeEvent<MouseEvent>) => {
          e.stopPropagation();
          const i = e.instanceId;
          if (i === undefined) return;
          const s = i % S, lh = Math.floor(i / S);
          onPick(s, Math.floor(lh / Hkv), lh % Hkv);
        }}>
        <boxGeometry args={[1, 1, 1]} />
        <meshLambertMaterial />
      </instancedMesh>
      <OrbitControls makeDefault enableDamping={false} />
    </>
  );
}

export default function Cache3D(props: Parameters<typeof Scene>[0]) {
  const { S } = props;
  const sx = Math.min(0.5, 30 / Math.max(S, 1));
  return (
    <Canvas frameloop="demand" dpr={[1, 1.5]} camera={{ position: [S * sx * 0.25 + 3, 5, S * sx * 0.5 + 9], fov: 50 }}>
      <Scene {...props} />
    </Canvas>
  );
}
