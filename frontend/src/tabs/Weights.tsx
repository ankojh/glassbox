import { useMemo, useState } from "react";
import { decode } from "../api";
import { useApi, useLab, useRun } from "../store";
import { Card, Check, Explain, Loading, Num, Seg, Slider, TabHead, ErrorBox } from "../components/ui";
import { Info } from "../components/Info";
import { Heatmap } from "../components/Heatmap";
import { Histogram, LineChart } from "../components/charts";
import { big, fmt, pct } from "../lib/color";
import { WeightsWorkbench } from "../weights/WeightsWorkbench";
import { ResetWeightsButton } from "../weights/ResetWeights";
import { describeTensor, sameInEveryLayer, some, useModelShape } from "../model/shape";

function EditPanel({ name, all }: { name: string; all: string[] }) {
  const { act } = useLab();
  const [op, setOp] = useState("noise");
  const [factor, setFactor] = useState(0.5);
  const [std, setStd] = useState(0.5);
  const [bits, setBits] = useState(4);
  const [rank, setRank] = useState(16);
  const [frac, setFrac] = useState(0.5);
  const [value, setValue] = useState(0.1);
  const [scope, setScope] = useState<"this" | "same" | "all">("this");
  const [region, setRegion] = useState(false);
  const [r0, setR0] = useState(0), [r1, setR1] = useState(16), [c0, setC0] = useState(0), [c1, setC1] = useState(16);
  const same = useMemo(() => sameInEveryLayer(name, all), [name, all]);
  const names = scope === "this" ? [name] : scope === "same" ? same : all;
  const params: any = { scale: { factor }, noise: { std, seed: Date.now() % 10000 }, quantize: { bits }, low_rank: { rank }, prune: { fraction: frac }, add: { value }, zero: {}, sign_flip: {}, shuffle: { seed: 1 } }[op];
  const apply = () => act("/weights/edit", { op, names, ...params, ...(region ? { r0, r1, c0, c1 } : {}) });
  const opInfo: Record<string, string> = { noise: "noise", prune: "pruning", quantize: "quantization", low_rank: "low_rank" };
  return (
    <Card title="Edit" info="weights" hint="changes are applied to the live model immediately">
      <div className="row">
        <select className="input" value={op} onChange={(e) => setOp(e.target.value)} aria-label="Operation">
          <option value="noise">add Gaussian noise</option>
          <option value="scale">scale</option>
          <option value="add">add a constant</option>
          <option value="zero">zero out</option>
          <option value="sign_flip">flip signs</option>
          <option value="shuffle">shuffle values</option>
          <option value="prune">magnitude pruning</option>
          <option value="quantize">quantize</option>
          <option value="low_rank">low-rank approximation</option>
        </select>
        {opInfo[op] && <Info term={opInfo[op]} />}
        {op === "scale" && <Num value={factor} onChange={setFactor} step={0.1} label="Factor" />}
        {op === "add" && <Num value={value} onChange={setValue} step={0.01} label="Value" />}
        {op === "quantize" && <Seg value={bits} onChange={setBits} label="Bits" info="quantization" options={[8, 6, 4, 3, 2].map((b) => ({ v: b, l: `${b}-bit` }))} />}
        {op === "low_rank" && <Num value={rank} onChange={setRank} label="Rank" />}
      </div>
      {op === "noise" && <Slider label="noise size, relative to the weights' spread" info="noise" value={std} min={0} max={3} step={0.05} onChange={setStd} />}
      {op === "prune" && <Slider label="fraction of smallest weights to zero" info="pruning" value={frac} min={0} max={0.99} step={0.01} onChange={setFrac} format={(v) => pct(v, 0)} />}
      <div className="row">
        <span className="label">Apply to</span>
        <Seg value={scope} onChange={setScope} label="Scope" options={[{ v: "this", l: "this tensor" }, { v: "same", l: `same matrix in all layers (${same.length})` }, { v: "all", l: `every tensor (${all.length})` }]} />
      </div>
      <Check label="only a region (rows × columns)" checked={region} onChange={setRegion} />
      {region && (
        <div className="row">
          <span className="faint">rows</span><Num value={r0} onChange={setR0} label="Row from" /><span className="faint">to</span><Num value={r1} onChange={setR1} label="Row to" />
          <span className="faint">cols</span><Num value={c0} onChange={setC0} label="Column from" /><span className="faint">to</span><Num value={c1} onChange={setC1} label="Column to" />
        </div>
      )}
      <div className="row">
        <button className="btn primary" onClick={apply}>Apply</button>
        <button className="btn" onClick={() => act("/weights/edit", { op: "reset", names: [name] })}>Reset this tensor</button>
        <ResetWeightsButton />
      </div>
      <p className="faint">
        Try noise <Info term="noise" />, pruning <Info term="pruning" />, quantization <Info term="quantization" />, or low-rank <Info term="low_rank" />. Original weights are always kept, so you can put back this tensor or reset every change at once.
      </p>
    </Card>
  );
}

function Window({ name, r0, c0, onSet }: { name: string; r0: number; c0: number; onSet: () => void }) {
  const { data } = useApi<any>("/weights/view", { name, mode: "window", r0, c0, rows: 24, cols: 24 });
  const [cell, setCell] = useState<[number, number] | null>(null);
  const [v, setV] = useState("0");
  const { act } = useLab();
  const a = decode(data?.data);
  if (!a) return <Loading on kind="heatmap" />;
  return (
    <div className="col">
      <span className="label">Zoom: rows {r0}–{r0 + a.shape[0] - 1}, columns {c0}–{c0 + a.shape[1] - 1}. Click a cell to edit that single number.</span>
      <Heatmap data={a.data} rows={a.shape[0]} cols={a.shape[1]} ramp="div" symmetric maxCellW={22}
        tip={(r, c, val) => `[${r0 + r}, ${c0 + c}] = ${fmt(val, 5)}`} onClick={(r, c) => { setCell([r0 + r, c0 + c]); setV(String(a.data[r * a.shape[1] + c])); }} />
      {cell && (
        <div className="row">
          <span className="num">[{cell[0]}, {cell[1]}] =</span>
          <input className="input" value={v} onChange={(e) => setV(e.target.value)} aria-label="New value" style={{ width: 120 }} />
          <button className="btn sm primary" onClick={() => act("/weights/edit", { op: "set", names: [name], cells: [[cell[0], cell[1], parseFloat(v)]] }).then(onSet)}>Set</button>
        </div>
      )}
    </div>
  );
}

export function Weights() {
  const { state } = useLab();
  const list = useApi<any>("/weights");
  const m = useModelShape();
  const [pickedGroup, setGroup] = useState<string | null>(null);
  const [picked, setName] = useState<string | null>(null);
  const [diff, setDiff] = useState(false);
  const [zoom, setZoom] = useState<[number, number] | null>(null);
  const [bump, setBump] = useState(0);
  const svd = useRun<any>();
  const tensors: any[] = list.data?.tensors ?? [];
  // Tensor names differ between models, so only ever ask about one this model has.
  const tensor = tensors.find((t) => t.name === picked) ?? tensors.find((t) => t.name === m.sampleTensor) ?? tensors[0];
  const name: string = tensor?.name ?? "";
  const group: string = tensors.some((t) => t.group === pickedGroup) ? pickedGroup! : tensor?.group ?? "";
  const stats = useApi<any>(name ? "/weights/stats" : null, { name }, [bump]);
  const view = useApi<any>(name ? "/weights/view" : null, { name, mode: "overview", diff }, [bump]);
  const groups = useMemo(() => Array.from(new Set(tensors.map((t) => t.group))), [tensors]);
  const inGroup = tensors.filter((t) => t.group === group);
  const all = tensors.map((t) => t.name);
  const ov = decode(view.data?.data);
  const st = stats.data;
  return (
    <>
      <TabHead
        title="Weights"
        info="weights"
        sub={`Look at and edit the model's ${some(m.params, "learned numbers")}, called weights. They are stored in tables (tensors), one or more for each part.`}
        analogy="Like the model’s long-term memory: tuned dials that stay where they are while it writes."
      />
      <WeightsWorkbench mode="v1" compact />
      <div className="grid2 list-and-detail" style={{ "--list-min": "260px", "--list-max": "340px" } as React.CSSProperties}>
        <Card title="Tensors" info="tensor" hint={`${tensors.length} total`}>
          <select className="input" value={group} onChange={(e) => setGroup(e.target.value)} aria-label="Group">
            {groups.map((g) => <option key={g}>{g}</option>)}
          </select>
          <div className="scroll-x"><table className="t">
            <tbody>
              {inGroup.map((t) => (
                <tr key={t.name} className={`click ${t.name === name ? "sel" : ""}`} onClick={() => { setName(t.name); setZoom(null); svd.setData(null); }}>
                  <td className="mono small">{t.name.replace(/^(model|transformer)\.((layers|h)\.\d+\.)?/, "").replace(".weight", "")}</td>
                  <td className="num faint small">{t.shape.join("×")}</td>
                  <td>{state?.modified_weights.includes(t.name) && <span className="pill warn">edited</span>}</td>
                </tr>
              ))}
            </tbody>
          </table></div>
          {state && state.modified_weights.length > 0 && (
            <div className="col">
              <span className="label">Modified ({state.modified_weights.length})</span>
              <div className="row" style={{ gap: 4 }}>
                {state.modified_weights.slice(0, 30).map((n) => <button key={n} className="btn sm ghost mono" onClick={() => setName(n)}>{n.replace(/^(model|transformer)\./, "").replace(".weight", "")}</button>)}
              </div>
            </div>
          )}
        </Card>
        <div className="col" style={{ gap: 18 }}>
          <Card title={<span className="mono">{name || "Loading…"}</span>} info="parameter" hint={st ? `${st.shape.join(" × ")} = ${big(st.shape.reduce((a: number, b: number) => a * b, 1))} numbers` : ""}
            actions={<Check label="show change from original" checked={diff} onChange={setDiff} />}>
            <p className="muted small">{describeTensor(name, tensor?.shape, m)}</p>
            {st && (
              <div className="row small" style={{ gap: 14 }}>
                <span>mean <b className="num">{fmt(st.mean, 4)}</b></span>
                <span>std <b className="num">{fmt(st.std, 4)}</b></span>
                <span>min <b className="num">{fmt(st.min, 3)}</b></span>
                <span>max <b className="num">{fmt(st.max, 3)}</b></span>
                <span>zeros <b className="num">{pct(st.frac_zero)}</b></span>
                {st.modified && <span className="pill warn">changed {pct(st.rel_diff, 2)} · {st.changed.toLocaleString()} values</span>}
              </div>
            )}
            {ov ? (
              <div className="col">
                <span className="label">{view.data.block[0] > 1 || view.data.block[1] > 1 ? `Overview: each pixel averages a ${view.data.block[0]}×${view.data.block[1]} block` : "Every value"}. Click to zoom into that spot.</span>
                <div className="scroll-x">
                  <Heatmap data={ov.data} rows={ov.shape[0]} cols={ov.shape[1]} ramp="div" symmetric maxCellW={8} cellH={ov.shape[0] === 1 ? 24 : undefined}
                    tip={(r, c, v) => `rows ${r * view.data.block[0]}–${(r + 1) * view.data.block[0] - 1}, cols ${c * view.data.block[1]}–${(c + 1) * view.data.block[1] - 1}\nmean ${fmt(v, 5)}`}
                    onClick={(r, c) => setZoom([Math.max(0, r * view.data.block[0] - 8), Math.max(0, c * view.data.block[1] - 8)])} />
                </div>
              </div>
            ) : <Loading on={view.loading} kind="heatmap" />}
            {zoom && <Window name={name} r0={zoom[0]} c0={zoom[1]} onSet={() => setBump(bump + 1)} />}
            {st && <><span className="label-row"><span className="label">Distribution of values (square-root height)</span><Info term="histogram" /></span><Histogram counts={st.hist} lo={st.hist_lo} hi={st.hist_hi} /></>}
          </Card>
          {name && <EditPanel name={name} all={all} />}
          <Card title="Singular values" info="singular_values" hint="how many independent directions this matrix really uses">
            {name && <SvdView name={name} />}
          </Card>
        </div>
      </div>
      <Explain title="What to try here">
        <p><b>Noise</b> on one layer's MLP shows how robust the model is. Usually small noise does little, then quality falls off a cliff. <b>Quantize</b> everything to 4 bits, then 3, then 2, and generate after each. <b>Low-rank</b> keeps only the top singular directions of a matrix. Many matrices survive a big cut, which is why LoRA fine-tuning works.</p>
        <p>Zeroing a single row of the embedding makes that token invisible{m.tied ? " and unwritable, because this model scores its output with the same table" : " as input. This model scores its output with a separate table, so it can still write that token"}. Scaling the final norm's gains changes the model's overall confidence, almost like a built-in temperature.</p>
      </Explain>
    </>
  );
}

function SvdView({ name }: { name: string }) {
  const { data, loading, error } = useApi<any>("/weights/svd", { name });
  if (loading && !data) return <Loading on kind="line" />;
  if (error) return <ErrorBox error={error} />;
  if (!data || data.error) return <span className="faint">{data?.error ?? "—"}</span>;
  return (
    <div className="col">
      <LineChart height={160} log series={[{ name: "singular value", values: data.sv }]} xLabels={data.sv.map((_: any, i: number) => String(i))} />
      <p className="small">Full rank {data.rank}. <b className="num">{data.rank90}</b> directions hold 90% of the energy, <b className="num">{data.rank99}</b> hold 99%. Try a low-rank approximation at those ranks in Edit.</p>
    </div>
  );
}
