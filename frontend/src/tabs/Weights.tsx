import { useMemo, useState } from "react";
import { decode } from "../api";
import { useApi, useLab, useRun } from "../store";
import { Card, Check, Explain, Loading, Num, Seg, Slider, ErrorBox } from "../components/ui";
import { BeforeAfter, cacheEditsLost } from "../components/BeforeAfter";
import { Info } from "../components/Info";
import { Heatmap } from "../components/Heatmap";
import { Histogram, LineChart } from "../components/charts";
import { big, fmt, pct } from "../lib/color";
import { WeightsWorkbench } from "../weights/WeightsWorkbench";
import { ResetWeightsButton } from "../weights/ResetWeights";
import { summarizeWeights, type WeightTensor } from "../flow/glass/weights";
import { describeTensor, sameInEveryLayer, useModelShape, type ModelShape } from "../model/shape";
import { Fold, Page } from "../shell/Page";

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
        Try noise <Info term="noise" />, pruning <Info term="pruning" />, quantization <Info term="quantization" />, or low-rank <Info term="low_rank" />. The original weights are always kept. “Reset this tensor” puts back this one table and erases every change to it, training included. “Reset all weight changes” does the same for every table, and asks first.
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

/** Where the learned numbers sit, part by part, each with the first table of that part. The parts add up to the whole. */
export function weightParts(tensors: readonly WeightTensor[], m: Pick<ModelShape, "special" | "layers">): { key: string; label: string; what: string; count: number; first: string }[] {
  const named = (re: RegExp) => tensors.find((t) => re.test(t.name))?.name ?? "";
  const s = summarizeWeights(tensors);
  const every = m.layers === 1 ? "in the 1 layer" : `in all ${m.layers ?? s.layerCount} layers`;
  const list = m.special ? [] : [
    { key: "embedding", label: "Token table", what: "the list each token starts as", count: s.embedding, first: named(/embed_tokens|wte/) },
    { key: "positions", label: "Position table", what: "one list for every place in the text", count: s.positions, first: named(/wpe/) },
    { key: "attention", label: "Attention", what: `looking back, ${every}`, count: s.allAttention, first: named(/attn/) },
    { key: "mlp", label: "MLP", what: `each token alone, ${every}`, count: s.allMlp, first: named(/\.(mlp|moe)\./) },
    { key: "norms", label: "Norms", what: "keeping numbers in a workable range", count: s.allNorms, first: named(/norm|ln_/) },
    { key: "output", label: "Output table", what: "scoring every token at the end", count: s.output, first: named(/lm_head/) },
  ].filter((p) => p.count > 0 && p.first);
  const rest = s.total - list.reduce((a, p) => a + p.count, 0);
  if (!rest) return list;
  // Another kind of model names its tables in its own way, so its own groups are the parts.
  if (!m.special) return [...list, { key: "other", label: "Other tables", what: "everything else", count: rest, first: "" }];
  const groups = new Map<string, WeightTensor[]>();
  for (const t of tensors) groups.set(t.group, [...(groups.get(t.group) ?? []), t]);
  return [...groups].map(([g, ts]) => ({ key: g, label: g[0].toUpperCase() + g.slice(1), what: ts.length === 1 ? "1 table" : `${ts.length} tables`, count: ts.reduce((a, t) => a + t.numel, 0), first: ts[0].name }));
}

const partOf = (name: string, tensors: readonly WeightTensor[], parts: ReturnType<typeof weightParts>, m: Pick<ModelShape, "special" | "layers">) => {
  const t = tensors.find((x) => x.name === name);
  if (!t) return null;
  if (m.special) return parts.find((p) => p.key === t.group)?.key ?? null;
  return weightParts([t], m)[0]?.key ?? null;
};
/** A small part still holds something, so it never reads as 0.0%. */
export const shareText = (share: number) => (share > 0 && share < 0.001 ? "under 0.1%" : pct(share));
/** A table's name without what every name has in common. */
const shortName = (n: string) => n.replace(/^(model|transformer)\./, "").replace(".weight", "");

/** First-screen picture: every part to scale, then the chosen table as a small heat map. */
function WherePicture({ tensors, error, reload, name, onPick, view, viewLoading }: {
  tensors: WeightTensor[]; error: string | null; reload: () => void; name: string; onPick: (n: string) => void; view: any; viewLoading: boolean;
}) {
  const m = useModelShape();
  const parts = useMemo(() => weightParts(tensors, m), [tensors, m.special, m.layers]);
  const total = parts.reduce((a, p) => a + p.count, 0);
  const on = partOf(name, tensors, parts, m);
  const ov = decode(view?.data);
  const shape = tensors.find((t) => t.name === name)?.shape;
  if (error && !tensors.length) {
    return <div className="row"><span className="error" role="alert">The list of tables did not load. {error}</span><button type="button" className="btn sm" onClick={reload}>Try again</button></div>;
  }
  if (!tensors.length) return <Loading on kind="bars" rows={4} />;
  return (
    <figure className="wt-pic" data-testid="weights-picture">
      <ul className="wt-parts" aria-label="Where the numbers are">
        {parts.map((p) => (
          <li key={p.key}>
            <button type="button" className="wt-part" aria-pressed={on === p.key} disabled={!p.first} onClick={() => onPick(p.first)} title={p.first ? "Show a table of this part" : undefined}>
              <span className="wt-part-top"><strong>{p.label}</strong><span className="num">{shareText(p.count / total)}</span></span>
              <span className="wt-track" aria-hidden="true"><span className="wt-fill" style={{ width: `${((p.count / total) * 100).toFixed(2)}%` }} /></span>
              <span className="wt-what">{p.count.toLocaleString()} numbers: {p.what}</span>
            </button>
          </li>
        ))}
      </ul>
      <div className="wt-map">
        <span className="wt-map-head">One table: <span className="mono">{shortName(name)}</span>{shape && <span className="num"> {shape.map((x) => x.toLocaleString()).join(" × ")}</span>}</span>
        {ov ? (
          <Heatmap data={ov.data} rows={ov.shape[0]} cols={ov.shape[1]} ramp="div" symmetric maxCellW={8} height={ov.shape[0] === 1 ? 24 : 132}
            tip={(r, c, v) => `rows ${r * view.block[0]}–${(r + 1) * view.block[0] - 1}, cols ${c * view.block[1]}–${(c + 1) * view.block[1] - 1}\nmean ${fmt(v, 5)}`} />
        ) : <Loading on={viewLoading} kind="heatmap" />}
      </div>
      <figcaption className="faint">
        Blue is below zero, orange is above{ov && (view.block[0] > 1 || view.block[1] > 1) ? `; each dot is the average of ${(view.block[0] * view.block[1]).toLocaleString()} numbers` : ""}. Press a part to see one of its tables.
      </figcaption>
    </figure>
  );
}

/** Primary action: blur the table on screen, and put it back. The change shows under the buttons. */
function BlurNext({ name }: { name: string }) {
  const { state, act } = useLab();
  const { special } = useModelShape();
  const [busy, setBusy] = useState(false);
  const changed = state?.modified_weights ?? [];
  const here = changed.includes(name), others = changed.filter((n) => n !== name).length;
  // aria-disabled, not disabled: a keyboard user keeps their place on the button while it works.
  const edit = async (body: any) => { if (busy) return; setBusy(true); try { await act("/weights/edit", body); } catch { /* the app shows it */ } finally { setBusy(false); } };
  return (
    <>
      <button type="button" className="btn primary" data-testid="weights-blur" disabled={!name} aria-disabled={busy || undefined} onClick={() => void edit({ op: "noise", names: [name], std: 0.5, seed: Date.now() % 10000 })}>
        {busy ? "Working…" : here ? "Blur this table more" : "Blur this table"}
      </button>
      <button type="button" className="btn" data-testid="weights-unblur" aria-disabled={busy || !here || undefined} onClick={() => { if (here) void edit({ op: "reset", names: [name] }); }}>Put this table back</button>
      {others > 0 && <ResetWeightsButton small />}
      {changed.length > 0 && (special
        ? <p className="faint wt-wide">Run this model in Overview to see what the change does.</p>
        : <div className="wt-wide"><BeforeAfter of="weights" hasText={!!state?.tokens.length} count={3} /></div>)}
      <span className={`wt-note faint${changed.length ? " wt-wide" : ""}`} role="status">
        {here
          ? `This table is changed. “Put this table back” erases every change to it, training included${others ? `, and leaves the ${others === 1 ? "1 other changed table" : `${others} other changed tables`} alone` : ""}.`
          : others ? `${others === 1 ? "1 other table is" : `${others} other tables are`} changed.` : "Blurring adds random noise to every number in this table, half as large as their usual spread. You can put it back."}{cacheEditsLost(state)}
      </span>
    </>
  );
}

/** Which table the tool below works on. */
function TableChoice({ tensors, name, onPick }: { tensors: WeightTensor[]; name: string; onPick: (n: string) => void }) {
  const groups = useMemo(() => [...new Set(tensors.map((t) => t.group))], [tensors]);
  return (
    <label className="row"><span className="label">Table</span>
      <select className="input mono wt-choice" value={name} onChange={(e) => onPick(e.target.value)} aria-label="Table to work on">
        {groups.map((g) => <optgroup key={g} label={g}>{tensors.filter((t) => t.group === g).map((t) => <option key={t.name} value={t.name}>{shortName(t.name)}</option>)}</optgroup>)}
      </select>
    </label>
  );
}

export function Weights() {
  const { state, info } = useLab();
  const list = useApi<any>("/weights");
  const m = useModelShape();
  const [pickedGroup, setGroup] = useState<string | null>(null);
  const [picked, setName] = useState<string | null>(null);
  const [diff, setDiff] = useState(false);
  const [zoom, setZoom] = useState<[number, number] | null>(null);
  const [bump, setBump] = useState(0);
  const tensors: WeightTensor[] = list.data?.tensors ?? [];
  // Tensor names differ between models, so only ever ask about one this model has.
  const tensor = tensors.find((t) => t.name === picked) ?? tensors[0];
  const name: string = tensor?.name ?? "";
  const group: string = tensors.some((t) => t.group === pickedGroup) ? pickedGroup! : tensor?.group ?? "";
  const stats = useApi<any>(name ? "/weights/stats" : null, { name }, [bump]);
  const view = useApi<any>(name ? "/weights/view" : null, { name, mode: "overview", diff: false }, [bump]);
  const change = useApi<any>(name && diff ? "/weights/view" : null, { name, mode: "overview", diff: true }, [bump]);
  const shown = diff ? change : view;
  const groups = useMemo(() => Array.from(new Set(tensors.map((t) => t.group))), [tensors]);
  const inGroup = tensors.filter((t) => t.group === group);
  const all = tensors.map((t) => t.name);
  const ov = decode(shown.data?.data);
  const st = stats.data;
  const pick = (n: string) => { setName(n); setGroup(tensors.find((t) => t.name === n)?.group ?? null); setZoom(null); };
  const count = m.params === null ? "a long list of numbers" : `${m.params.toLocaleString()} numbers`;
  return (
    <Page
      tab="weights"
      info="weights"
      sentence={info?.model?.untrained
        ? `This model keeps ${count}, called weights. They are still random: training is what turns them into something learned.`
        : `Everything the model learned is stored in ${count}, called weights.`}
      picture={<WherePicture tensors={tensors} error={list.error} reload={list.reload} name={name} onPick={pick} view={view.data} viewLoading={view.loading || !view.error} />}
      next={<BlurNext name={name} />}
    >
      <Fold id="weights-tables" hint={tensors.length ? `all ${tensors.length} tables (tensors), with every value` : "every table (tensor), with every value"}>
        <p className="faint">The tables hold one or more grids of numbers for each part of the model. They are like tuned dials: they stay where they are while the model writes.</p>
        <div className="grid2 list-and-detail" style={{ "--list-min": "260px", "--list-max": "340px" } as React.CSSProperties}>
          <Card title="Tensors" info="tensor" hint={`${tensors.length} total`}>
            <select className="input" value={group} onChange={(e) => setGroup(e.target.value)} aria-label="Group">
              {groups.map((g) => <option key={g}>{g}</option>)}
            </select>
            <div className="scroll-x"><table className="t">
              <tbody>
                {inGroup.map((t) => (
                  <tr key={t.name} className={`click ${t.name === name ? "sel" : ""}`} onClick={() => pick(t.name)}>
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
                  {state.modified_weights.slice(0, 30).map((n) => <button key={n} className="btn sm ghost mono" onClick={() => pick(n)}>{shortName(n)}</button>)}
                </div>
              </div>
            )}
          </Card>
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
                <span className="label">{shown.data.block[0] > 1 || shown.data.block[1] > 1 ? `Overview: each pixel averages a ${shown.data.block[0]}×${shown.data.block[1]} block` : "Every value"}. Click to zoom into that spot.</span>
                <div className="scroll-x">
                  <Heatmap data={ov.data} rows={ov.shape[0]} cols={ov.shape[1]} ramp="div" symmetric maxCellW={8} cellH={ov.shape[0] === 1 ? 24 : undefined}
                    tip={(r, c, v) => `rows ${r * shown.data.block[0]}–${(r + 1) * shown.data.block[0] - 1}, cols ${c * shown.data.block[1]}–${(c + 1) * shown.data.block[1] - 1}\nmean ${fmt(v, 5)}`}
                    onClick={(r, c) => setZoom([Math.max(0, r * shown.data.block[0] - 8), Math.max(0, c * shown.data.block[1] - 8)])} />
                </div>
              </div>
            ) : <Loading on={shown.loading} kind="heatmap" />}
            {zoom && <Window name={name} r0={zoom[0]} c0={zoom[1]} onSet={() => setBump(bump + 1)} />}
            {st && <><span className="label-row"><span className="label">Distribution of values (square-root height)</span><Info term="histogram" /></span><Histogram counts={st.hist} lo={st.hist_lo} hi={st.hist_hi} /></>}
          </Card>
        </div>
      </Fold>
      <Fold id="weights-svd" hint="singular values: the independent directions in one table">
        <TableChoice tensors={tensors} name={name} onPick={pick} />
        <Card title="Singular values" info="singular_values" hint="how many independent directions this matrix really uses">
          {name && <SvdView name={name} />}
        </Card>
      </Fold>
      <Fold id="weights-edit" hint="noise, pruning, quantization, low rank, single regions, and reset">
        <TableChoice tensors={tensors} name={name} onPick={pick} />
        {name && <EditPanel name={name} all={all} />}
        <Explain title="What to try here">
          <p><b>Noise</b> on one layer's MLP shows how robust the model is. Usually small noise does little, then quality falls off a cliff. <b>Quantize</b> everything to 4 bits, then 3, then 2, and generate after each. <b>Low-rank</b> keeps only the top singular directions of a matrix. Many matrices survive a big cut, which is why LoRA fine-tuning works.</p>
          <p>Zeroing a single row of the embedding makes that token invisible{m.tied ? " and unwritable, because this model scores its output with the same table" : " as input. This model scores its output with a separate table, so it can still write that token"}. Scaling the final norm's gains changes the model's overall confidence, almost like a built-in temperature.</p>
        </Explain>
      </Fold>
      <Fold id="weights-audit" hint="number formats, tied storage, previews, undo and redo">
        <WeightsWorkbench mode="v1" compact />
      </Fold>
    </Page>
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
