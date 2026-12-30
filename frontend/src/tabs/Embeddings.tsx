import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { api, decode } from "../api";
import { useApi, useLab, type Token } from "../store";
import { Explain, Loading, Skeleton, Slider } from "../components/ui";
import { Info } from "../components/Info";
import { VecStrip } from "../components/charts";
import { fmt, getRamp, vis } from "../lib/color";
import { TokenPicker, tokDisplay } from "../panels/ContextPanel";
import { EmbeddingWorkbench } from "../embed/EmbeddingWorkbench";
import { embeddingTensor, some, useModelShape } from "../model/shape";
import { NotForModel } from "../components/NotForModel";
import { Fold, Page } from "../shell/Page";
import type { Pt } from "../three/PointCloud3D";

const PointCloud3D = lazy(() => import("../three/PointCloud3D"));

type Picked = { id: number; text: string };
/** One shared empty list: a selector that makes a new one each time renders without end while the session is still opening. */
const NO_TOKENS: Token[] = [];

/** Nearest-neighbour picture for the chosen token, using cosine similarity over all dimensions. */
function NearestPicture({ token, dim, onPick }: { token: Picked | null; dim: number | null; onPick: (t: Picked) => void }) {
  const modelRevision = useLab((s) => s.modelRevision);
  const [res, setRes] = useState<{ forId: number; rows: { id: number; text: string; cosine: number }[]; error?: string } | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!token) { setRes(null); return; }
    let live = true;
    const ctrl = new AbortController();
    setLoading(true);
    api.post<any>("/embeddings/neighbors", { token_id: token.id, source: "stored", k: 6, limit: 6, offset: 0 }, { signal: ctrl.signal })
      .then((d) => { if (live) setRes({ forId: token.id, rows: (d.rows ?? []).slice(0, 6) }); })
      .catch((e) => { if (live && e?.name !== "AbortError") setRes({ forId: token.id, rows: [], error: String(e?.message || e) }); })
      .finally(() => { if (live) setLoading(false); });
    return () => { live = false; ctrl.abort(); };
  }, [token?.id, modelRevision]);

  if (!token) return <p className="empty">There is no token to inspect yet. Add a prompt in the Prompt panel or pick a token below.</p>;
  const rows = res?.forId === token.id ? res.rows : [];
  const err = res?.forId === token.id ? res.error : undefined;
  return (
    <figure className="emb-pic">
      <div className="emb-head">
        <span>Closest tokens to</span>
        <span className="chip-tok">{tokDisplay(token.text)}</span>
        <span className="emb-head-meta num">#{token.id}</span>
      </div>
      {err ? (
        <p className="error">{err}</p>
      ) : loading && !rows.length ? (
        <Loading on kind="bars" rows={5} />
      ) : (
        <ul className="emb-list" aria-label={`Nearest neighbours of ${vis(token.text)}`}>
          {rows.map((n) => {
            const w = Math.max(0, Math.min(1, Number.isFinite(n.cosine) ? n.cosine : 0));
            return (
              <li key={n.id}>
                <button type="button" className="emb-row" onClick={() => onPick({ id: n.id, text: n.text })}
                  title={`Inspect nearest neighbours of ${vis(n.text)} (#${n.id})`}>
                  <span className="emb-tok">{vis(n.text)}</span>
                  <span className="emb-track" aria-hidden="true">
                    <span className="emb-fill" style={{ width: `${(w * 100).toFixed(1)}%` }} />
                  </span>
                  <span className="emb-val num">{fmt(n.cosine, 2)}</span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
      <figcaption className="faint">
        1 means the two lists point the same way, 0 means they have nothing in common. Compared across all {dim === null ? "numbers" : `${dim.toLocaleString()} numbers`}. Tap any neighbour to inspect it next.
      </figcaption>
    </figure>
  );
}

/** Primary action: open a quick picker to inspect another token from the sentence or vocabulary. */
function PickAnotherToken({ current, onPick }: { current: Picked | null; onPick: (t: Picked) => void }) {
  const tokens = useLab((s) => s.state?.tokens) ?? NO_TOKENS;
  const [open, setOpen] = useState(false);
  const start = useRef<HTMLButtonElement>(null);
  const wasOpen = useRef(false);
  useEffect(() => {
    if (!open && wasOpen.current) start.current?.focus();
    wasOpen.current = open;
  }, [open]);

  if (!open) {
    return (
      <button ref={start} type="button" className="btn primary" onClick={() => setOpen(true)}>
        Try another token
      </button>
    );
  }
  const seen = new Set<number>();
  const unique = tokens.filter((t) => {
    if (seen.has(t.id)) return false;
    seen.add(t.id);
    return true;
  }).slice(-20);

  return (
    <div className="emb-pick">
      <span className="label">Pick a token from your text or search any token:</span>
      {unique.length > 0 && (
        <div className="emb-pick-toks">
          {unique.map((t) => (
            <button key={t.id} type="button" className={`btn sm${current?.id === t.id ? " on" : ""}`}
              onClick={() => { onPick({ id: t.id, text: t.text }); setOpen(false); }}>
              {vis(t.text)}
            </button>
          ))}
        </div>
      )}
      <div className="emb-pick-row">
        <div style={{ flex: 1, minWidth: 160 }}>
          <TokenPicker placeholder="search any word or #id" onPick={(id) => {
            api.get<any>("/vocab", { q: `#${id}`, limit: 1 })
              .then((d) => {
                const hit = d?.tokens?.find((x: any) => x.id === id);
                onPick({ id, text: hit?.text ?? `#${id}` });
                setOpen(false);
              })
              .catch(() => { onPick({ id, text: `#${id}` }); setOpen(false); });
          }} />
        </div>
        <button type="button" className="btn ghost sm" onClick={() => setOpen(false)}>Done</button>
      </div>
    </div>
  );
}

/** Shows the raw list of numbers for the chosen token as a colour strip and paged table. */
function TokenNumbers({ token }: { token: Picked | null }) {
  const { data: list } = useApi<any>("/weights");
  const table = embeddingTensor(list?.tensors ?? []);
  const row = token && table && token.id < table.shape[0] ? token.id : null;
  const { data } = useApi<any>(row !== null ? "/weights/view" : null, row !== null ? { name: table!.name, mode: "window", r0: row, rows: 1, c0: 0, cols: table!.shape[1] } : undefined);
  const vec = decode(data?.data);
  const [offset, setOffset] = useState(0);
  useEffect(() => setOffset(0), [token?.id]);
  if (!token) return <p className="faint">Pick a token above to inspect its numbers.</p>;
  const vals = vec ? Array.from(vec.data) : [];
  const page = vals.slice(offset, offset + 24);
  return (
    <div className="col" style={{ gap: 10 }}>
      <p className="faint">Row {token.id} for <span className="chip-tok">{tokDisplay(token.text)}</span> <Info term="vector" /> — orange is positive, blue is negative.</p>
      {vec ? (
        <>
          <VecStrip values={vals} label={`${vals.length.toLocaleString()} numbers`} />
          <div className="scroll-x">
            <table className="t small" aria-label={`Embedding values for ${vis(token.text)}`}>
              <thead><tr><th>position</th><th style={{ textAlign: "right" }}>value</th></tr></thead>
              <tbody>
                {page.map((v, i) => (
                  <tr key={offset + i}><td className="num">{offset + i}</td><td className="num" style={{ textAlign: "right" }}>{fmt(v, 5)}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="row" style={{ gap: 6 }}>
            <button type="button" className="btn sm" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 24))}>← prev</button>
            <span className="faint num">{vals.length ? `${offset + 1}–${Math.min(offset + 24, vals.length)} of ${vals.length}` : "0"}</span>
            <button type="button" className="btn sm" disabled={offset + 24 >= vals.length} onClick={() => setOffset(offset + 24)}>next →</button>
          </div>
        </>
      ) : <Loading on kind="bars" rows={3} />}
    </div>
  );
}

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
    <div className="col" style={{ gap: 10 }}>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <span className="faint">
          {data ? `${data.ids.length.toLocaleString()} tokens, projected from ${some(width, "dimensions")} with PCA` : "Projecting tokens with PCA…"} <Info term="pca" />
        </span>
        <input className="input" placeholder="find a token" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Find token" />
      </div>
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
    </div>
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
    <div className="col" style={{ gap: 10 }}>
      <p className="faint">Vector arithmetic and neighbours <Info term="vector_arithmetic" /> · cosine similarity over all {some(width, "dimensions")}</p>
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
    </div>
  );
}

function SelectedEmbeddingEdit() {
  const state = useLab((s) => s.state)!;
  const selPos = useLab((s) => s.selPos);
  const pickedToken = useLab((s) => s.pickedToken);
  const act = useLab((s) => s.act);
  const t = (pickedToken && selPos !== null ? state.tokens[selPos] : null) ?? defaultToken(state.tokens);
  const { tied } = useModelShape();
  const { data: list } = useApi<any>("/weights");
  const table = embeddingTensor(list?.tensors ?? []);
  const [alpha, setAlpha] = useState(1);
  const [mixTok, setMixTok] = useState<number | null>(null);
  const [swapA, setSwapA] = useState<number | null>(null);
  const [std, setStd] = useState(0.5);
  if (!t) return <p className="faint">Add a prompt in the Prompt panel to edit a token's embedding.</p>;
  return (
    <div className="col" style={{ gap: 12 }}>
      <p className="faint">Editing <span className="chip-tok">{tokDisplay(t.text)}</span> (row {t.id} of the table)</p>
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
    </div>
  );
}

/** Pick the last ordinary word in the prompt when the reader hasn't selected a token yet. */
export function defaultToken(tokens: any[]): any | null {
  if (!tokens.length) return null;
  for (let i = tokens.length - 1; i >= 0; i--) {
    const t = tokens[i];
    const raw = String(t.text ?? "").trim();
    if (/^<.*>$/.test(raw)) continue; // a marker such as <|im_start|>
    if (/[A-Za-z0-9]{2,}/.test(raw) && raw !== "assistant" && raw !== "user" && raw !== "system" && raw !== "istant" && raw !== "ass") {
      return t;
    }
  }
  return tokens[tokens.length - 1];
}

export default function Embeddings() {
  const tokens = useLab((s) => s.state?.tokens) ?? NO_TOKENS;
  const selPos = useLab((s) => s.selPos);
  const pickedToken = useLab((s) => s.pickedToken);
  const [picked, setPicked] = useState<Picked | null>(null);
  const [extra, setExtra] = useState<{ point: number[]; label: string } | null>(null);
  const { width, special } = useModelShape();
  useEffect(() => { setPicked(null); }, [selPos]);
  if (special) return <NotForModel title="Embeddings" info="embedding" special={special} />;
  const selTok = (pickedToken && selPos !== null ? tokens[selPos] : null) ?? defaultToken(tokens);
  const active: Picked | null = picked ?? (selTok ? { id: selTok.id, text: selTok.text } : null);
  const sentence = width === null
    ? "Every token starts as a list of numbers. Similar tokens get similar lists."
    : `Every token starts as a list of ${width.toLocaleString()} numbers. Similar tokens get similar lists.`;
  return (
    <Page
      tab="embeddings"
      info="embedding"
      sentence={sentence}
      picture={<NearestPicture token={active} dim={width} onPick={setPicked} />}
      next={<PickAnotherToken current={active} onPick={setPicked} />}
      about={`Explore the ${width === null ? "" : `${width.toLocaleString()}-number `}vector (list of numbers) each token starts as. Find its neighbours, add and subtract vectors, and blend or change them.`}
      analogy="Like giving every token a street address on a map of meaning where similar words live in the same neighbourhood."
    >
      <Fold id="embedding-list" hint="vector strip and coordinate values"><TokenNumbers token={active} /></Fold>
      <Fold id="embedding-arithmetic" hint="king − man + woman"><Arithmetic onResult={setExtra} /></Fold>
      <Fold id="embedding-edit" hint="blend, swap rows, or add noise"><SelectedEmbeddingEdit /></Fold>
      <Fold id="embedding-pipeline" hint="stored row, scale, occurrences, and isolated edits"><EmbeddingWorkbench mode="v1" /></Fold>
      <Fold id="embedding-map" hint="PCA projection in 3D"><Cloud extra={extra} /></Fold>
    </Page>
  );
}
