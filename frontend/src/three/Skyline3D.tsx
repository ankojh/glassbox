import { useEffect, useMemo, useRef } from "react";
import { Canvas, ThreeEvent, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { getRamp } from "../lib/color";
import { CameraEaseIn } from "../lib/motion";

/** Layers × tokens as a field of columns. Height and colour = a per-(layer, token) value. */
function Scene({
  values, L, T, selPos, selLayer, onPick, theme,
}: {
  values: Float32Array; L: number; T: number; selPos: number | null; selLayer: number; onPick: (layer: number, pos: number) => void; theme: string;
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const { max, min } = useMemo(() => {
    let max = 1e-6, min = Infinity;
    for (const v of values) if (isFinite(v) && v > 0) { if (v > max) max = v; if (v < min) min = v; }
    return { max, min: isFinite(min) ? min : 1e-6 };
  }, [values]);
  const sx = Math.min(1, 40 / Math.max(T, 1));
  const sz = 1;
  const invalidate = useThree((st) => st.invalidate);
  useEffect(() => {
    const m = ref.current;
    if (!m) return;
    const ramp = getRamp("seq");
    const o = new THREE.Object3D();
    const c = new THREE.Color();
    for (let l = 0; l < L; l++) {
      for (let t = 0; t < T; t++) {
        const i = l * T + t;
        const v = Math.max(0, Math.log(Math.max(values[i], min) / min) / Math.log(max / min || 2));
        const h = 0.05 + v * 6;
        o.position.set((t - T / 2) * sx, h / 2, (l - L / 2) * sz * 0.9);
        o.scale.set(sx * 0.82, h, sz * 0.7);
        o.updateMatrix();
        m.setMatrixAt(i, o.matrix);
        const rgb = ramp(0.12 + 0.88 * v);
        const hi = (selPos === t) || (l === selLayer);
        c.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace);
        if (hi) c.offsetHSL(0, 0, theme === "dark" ? 0.12 : -0.12);
        m.setColorAt(i, c);
      }
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    invalidate();
  }, [values, L, T, max, min, selPos, selLayer, theme, sx]);

  return (
    <>
      <CameraEaseIn />
      <ambientLight intensity={0.75} />
      <directionalLight position={[10, 25, 10]} intensity={1.2} />
      <instancedMesh
        ref={ref}
        args={[undefined as any, undefined as any, L * T]}
        onClick={(e: ThreeEvent<MouseEvent>) => {
          e.stopPropagation();
          if (e.instanceId === undefined) return;
          onPick(Math.floor(e.instanceId / T), e.instanceId % T);
        }}
      >
        <boxGeometry args={[1, 1, 1]} />
        <meshLambertMaterial />
      </instancedMesh>
      <gridHelper args={[Math.max(T * sx, L) + 6, 12, theme === "dark" ? "#333" : "#ccc", theme === "dark" ? "#262626" : "#e4e4e0"]} />
      <OrbitControls makeDefault enableDamping={false} />
    </>
  );
}

export default function Skyline3D(props: Parameters<typeof Scene>[0]) {
  const { T, L } = props;
  const sx = Math.min(1, 40 / Math.max(T, 1));
  return (
    <Canvas frameloop="demand" dpr={[1, 1.5]} camera={{ position: [T * sx * 0.55 + 14, 22, L * 0.9], fov: 45 }}>
      <Scene {...props} />
    </Canvas>
  );
}
