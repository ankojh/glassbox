import { lazy, Suspense, useMemo, useState } from "react";
import { api, decode } from "../api";
import { useApi, useLab } from "../store";
import { Card, Explain, Loading, Skeleton, Slider, TabHead } from "../components/ui";
import { Info } from "../components/Info";
import { VecStrip } from "../components/charts";
import { fmt, getRamp, vis } from "../lib/color";
import { TokenPicker, tokDisplay } from "../panels/ContextPanel";
import { EmbeddingWorkbench } from "../embed/EmbeddingWorkbench";
import { embeddingTensor, some, useModelShape } from "../model/shape";
import { NotForModel } from "../components/NotForModel";
import type { Pt } from "../three/PointCloud3D";

const PointCloud3D = lazy(() => import("../three/PointCloud3D"));

function Cloud({ extra }: { extra: { point: number[]; label: string } | null }) {
  const theme = useLab((s) => s.theme);
  const currentRevision = useLab((s) => s.state?.revision);
  const { width } = useModelShape();
  const { data, loading } = useApi<any>("/embeddings", { n: 2500 });
  const [q, setQ] = useState("");
  const built = useMemo(() => {
    if (!data) return null;
    const c = decode(data.coords)!.data;
    const norms = decode(data.norms)!.data;
    const abs = Array.from(c, (v) => Math.abs(v)).sort((a, b) => a - b);
    const m = abs[Math.floor(abs.length * 0.97)] || 1e-9; // robust scale: ignore outliers
    const s = 3.2 / m;
    const ctx = new Set<number>(data.context);
    const ramp = getRamp("seq");
    let nm = 0;
    for (const v of norms) nm = Math.max(nm, v);
    const pts: Pt[] = data.ids.map((id: number, i: number) => {
      const isCtx = ctx.has(id);
      const r = ramp(0.35 + 0.5 * (norms[i] / nm));
      return {
        x: c[i * 3] * s, y: c[i * 3 + 1] * s, z: c[i * 3 + 2] * s, label: `${vis(data.texts[i])}  #${id}`, id,
        color: isCtx ? [0.95, 0.45, 0.1] : [r[0] / 255, r[1] / 255, r[2] / 255],
      } as Pt;
    });
    return { pts, s };
  }, [data, theme]);
  const labels = useMemo(() => {
    if (!built || !data) return [];
    const out: { x: number; y: number; z: number; text: string; strong?: boolean }[] = [];
    const seen = new Set<number>();
    const ql = q.trim().toLowerCase();
    built.pts.forEach((p, i) => {
      const id = data.ids[i];
      const t = data.texts[i];
      if ((data.context.includes(id) && !seen.has(id) && out.length < 25) || (ql && t.trim().toLowerCase() === ql)) {
        seen.add(id);
        out.push({ x: p.x, y: p.y, z: p.z, text: vis(t), strong: !!ql && t.trim().toLowerCase() === ql });
      }
    });
    if (extra) out.push({ x: extra.point[0] * built.s, y: extra.point[1] * built.s, z: extra.point[2] * built.s, text: `◆ ${extra.label}`, strong: true });
    return out;
  }, [built, data, q, extra]);
  const normArr = useMemo(() => decode(data?.norms)?.data ?? null, [data]);
  return (
    <Card title="Embedding space in 3D" info="pca" hint={data ? `${data.ids.length.toLocaleString()} tokens, projected from ${some(width, "dimensions")} with PCA` : ""}
      actions={<input className="input" placeholder="find a token" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Find token" />}>
      {built ? (
        <Suspense fallback={<div style={{ padding: 20 }}><Skeleton kind="three" /></div>}>
          <PointCloud3D
            points={built.pts}
            labels={labels}
            theme={theme}
            scope={data?.scope}
            currentRevision={currentRevision}
            tokenIds={data?.ids}
            texts={data?.texts}
            contextIds={data?.context}
            norms={normArr}
            labelsInfo={data?.labels}
            height={380}
          />
        </Suspense>
      ) : <div style={{ padding: 20 }}><Loading on={loading} kind="three" /></div>}
      <Explain title="What you're looking at">
        <p>Each dot is one row of the embedding table, the vector a token starts as. The model learned these so that tokens used in similar contexts sit near each other. Only 3 {width === null ? "directions" : <>of the {width.toLocaleString()} directions</>} can be shown, so true neighbours can look far apart here.</p>
        <p>Use the neighbour search to measure real similarity (cosine similarity in all {some(width, "dimensions")}).</p>
      </Explain>
    </Card>
  );
}

function Arithmetic({ onResult }: { onResult: (r: { point: number[]; label: string } | null) => void }) {
  const [expr, setExpr] = useState("king - man + woman");
  const [res, setRes] = useState<any>(null);
  const [vname, setVname] = useState("");
  const act = useLab((s) => s.act);
  const { width } = useModelShape();
  const go = async () => {
    const d = await api.post("/neighbors", { expr, k: 16 });
    setRes(d);
    onResult({ point: d.point, label: expr });
  };
  return (
    <Card title="Vector arithmetic and neighbours" info="vector_arithmetic" hint={`cosine similarity over all ${some(width, "dimensions")}`}>
      <div className="row" style={{ flexWrap: "nowrap" }}>
        <input className="input" style={{ flex: 1 }} value={expr} onChange={(e) => setExpr(e.target.value)} onKeyDown={(e) => e.key === "Enter" && go()} aria-label="Expression" />
        <button className="btn primary" onClick={go}>Compute</button>
      </div>
      <div className="row" style={{ gap: 4 }}>
        {["Paris - France + Italy", "walking - walk + swim", "big - small + cold", "dog", " cat"].map((e) => (
          <button key={e} className="btn sm ghost" onClick={() => setExpr(e)}>{e}</button>
        ))}
      </div>
      {res && (
        <>
          <div className="row small" style={{ gap: 4 }}>
            {res.terms.map((t: any, i: number) => <span key={i} className="chip-tok">{t.sign} {vis(t.text)}</span>)}
            <span className="faint">result size {fmt(res.norm, 2)} <Info term="norm" /></span>
          </div>
          <div className="scroll-x"><table className="t">
            <thead><tr><th>nearest tokens</th><th style={{ textAlign: "right" }}>similarity <Info term="cosine_similarity" /></th></tr></thead>
            <tbody>
              {res.neighbors.map((n: any) => (
                <tr key={n.id}><td><span className="chip-tok">{vis(n.text)}</span> <span className="faint">#{n.id}</span></td><td className="num" style={{ textAlign: "right" }}>{fmt(n.sim, 3)}</td></tr>
              ))}
            </tbody>
          </table></div>
          <div className="row">
            <input className="input" placeholder="vector name" value={vname} onChange={(e) => setVname(e.target.value)} aria-label="Vector name" />
            <button className="btn sm" onClick={() => act("/vectors", { kind: "expr", expr, name: vname || expr.replace(/\s+/g, ""), unit: false })}>Save as steering vector</button>
            <Info term="steering_vector" />
          </div>
        </>
      )}
      <p className="faint">Terms are words (their first token) or #ids. Words get a leading space, so "Paris" means the token " Paris". Similarity is cosine similarity <Info term="cosine_similarity" /> across all {some(width, "dimensions")} <Info term="dimensions" />.</p>
    </Card>
  );
}

function SelectedEmbedding() {
  const state = useLab((s) => s.state)!;
  const selPos = useLab((s) => s.selPos);
  const act = useLab((s) => s.act);
  const t = selPos !== null ? state.tokens[selPos] : null;
  const { tied } = useModelShape();
  // Models name and size this table differently, so ask what it is before asking for a row of it.
  const { data: list } = useApi<any>("/weights");
  const table = embeddingTensor(list?.tensors ?? []);
  const row = t && table && t.id < table.shape[0] ? t.id : null;
  const { data } = useApi<any>(row !== null ? "/weights/view" : null, row !== null ? { name: table!.name, mode: "window", r0: row, rows: 1, c0: 0, cols: table!.shape[1] } : undefined);
  const vec = decode(data?.data);
  const [alpha, setAlpha] = useState(1);
  const [mixTok, setMixTok] = useState<number | null>(null);
  const [swapA, setSwapA] = useState<number | null>(null);
  const [std, setStd] = useState(0.5);
  if (!t) return null;
  return (
    <Card title={<>Embedding of <span className="chip-tok">{tokDisplay(t.text)}</span></>} info="vector" hint={`row ${t.id} of the table`}>
      {vec && <VecStrip values={Array.from(vec.data)} label={`${vec.data.length.toLocaleString()} numbers (blue negative, orange positive)`} />}
      <div className="divider" />
      <div className="col">
        <span className="label-row"><span className="label">Blend with another token's embedding (soft token)</span><Info term="soft_token" /></span>
        <TokenPicker onPick={setMixTok} placeholder="token to blend in" />
        {mixTok !== null && (
          <div className="row">
            <span className="faint">#{mixTok}</span>
            <div style={{ flex: 1 }}><Slider label="α (0 = original, 1 = replaced)" value={alpha} min={0} max={2} step={0.05} onChange={setAlpha} /></div>
            <button className="btn sm primary" onClick={() => act("/interventions", { type: "embed_mix", token: mixTok, alpha, positions: [t.i] })}>Add</button>
          </div>
        )}
      </div>
      <div className="col">
        <span className="label-row"><span className="label">{tied ? "Swap two tokens' rows in the tied embedding table" : "Swap two tokens' rows in the input embedding table"}</span><Info term="tied_embeddings" /></span>
        <div className="row">
          <span className="chip-tok">{tokDisplay(t.text)}</span><span className="faint">↔</span>
          <div style={{ flex: 1 }}><TokenPicker onPick={setSwapA} placeholder="swap with…" /></div>
          {swapA !== null && table && <button className="btn sm primary" onClick={() => act("/weights/edit", { op: "transpose_swap", name: table.name, a: t.id, b: swapA })}>Swap #{t.id} ↔ #{swapA}</button>}
        </div>
        <span className="faint">{tied ? "This model scores output tokens with the same table, so a swap changes both how a token is read and how it is written." : "This model scores output tokens with a separate table, so a swap changes only how a token is read."}</span>
      </div>
      <div className="row">
        <div style={{ flex: 1 }}><Slider label="noise on all input embeddings (relative σ)" info="noise" value={std} min={0} max={3} step={0.05} onChange={setStd} /></div>
        <button className="btn sm" onClick={() => act("/interventions", { type: "noise", hook: "embed", layer: "all", std, seed: 1 })}>Add noise</button>
      </div>
    </Card>
  );
}

export default function Embeddings() {
  const [extra, setExtra] = useState<{ point: number[]; label: string } | null>(null);
  const { width, special } = useModelShape();
  if (special) return <NotForModel title="Embeddings" info="embedding" special={special} />;
  return (
    <>
      <TabHead
        title="Embeddings"
        info="embedding"
        sub={`Explore the ${width === null ? "" : `${width.toLocaleString()}-number `}vector (list of numbers) each token starts as. Find its neighbours, add and subtract vectors, and blend or change them.`}
        analogy="Like giving every token a street address on a map of meaning where similar words live in the same neighbourhood."
      />
      <EmbeddingWorkbench mode="v1" />
      <Cloud extra={extra} />
      <div className="grid2">
        <Arithmetic onResult={setExtra} />
        <SelectedEmbedding />
      </div>
    </>
  );
}
