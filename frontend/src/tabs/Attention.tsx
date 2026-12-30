import { useState } from "react";
import { decode } from "../api";
import { useApi, useLab, useRun, layerName, layerOf, nLayers } from "../store";
import { Card, Empty, NoPrompt, Explain, Legend, Loading, Seg, Slider, TabHead } from "../components/ui";
import { Info } from "../components/Info";
import { Heatmap } from "../components/Heatmap";
import { LineChart, TokenHeat } from "../components/charts";
import { QkvWorkbench } from "../qkv/QkvWorkbench";
import { PositionWorkbench } from "../position/PositionWorkbench";
import { ScoresWorkbench } from "../scores/ScoresWorkbench";
import { MixWorkbench } from "../mix/MixWorkbench";
import { fmt, pct, vis } from "../lib/color";
import { repeatTestBlocked, useModelShape } from "../model/shape";
import { NotForModel } from "../components/NotForModel";

export function LayerPicker() {
  const { state, info, selLayer, select } = useLab();
  const n = nLayers(state, info);
  const reordered = !!state?.knobs.layer_order;
  return (
    <div className="row" style={{ minWidth: "min(260px, 100%)", flex: 1 }}>
      <span className="label-row"><span className="label">Layer</span><Info term="layer" /></span>
      <input type="range" min={0} max={Math.max(0, n - 1)} value={selLayer} disabled={n < 2} onChange={(e) => select({ selLayer: +e.target.value })} style={{ flex: 1, accentColor: "var(--accent)" }} aria-label="Layer" />
      <span className="num" style={{ minWidth: 36 }}>{layerName(selLayer, state)}</span>
      {reordered && <span className="faint">runs {selLayer + 1} of {n}</span>}
    </div>
  );
}

function HeadGrid() {
  const { selLayer, selHead, select } = useLab();
  const { kvHeads } = useModelShape();
  const { data, loading } = useApi<any>("/attention", { slot: selLayer });
  if (!data) return <Loading on={loading} kind="heatmap" />;
  const H = data.heads.length;
  const shared = kvHeads !== null && kvHeads < H; // several query heads read one set of keys and values
  return (
    <div className="col">
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(96px, 1fr))", gap: 10 }}>
        {data.heads.map((e: any, h: number) => {
          const a = decode(e)!;
          return (
            <button key={h} className="btn" onClick={() => select({ selHead: h })}
              style={{ display: "grid", gap: 4, padding: 6, borderColor: h === selHead ? "var(--accent)" : undefined, background: h === selHead ? "var(--accent-soft)" : undefined }}>
              <Heatmap data={a.data} rows={a.shape[0]} cols={a.shape[1]} range={[0, 1]} />
              <span className="small">head {h}{shared && <span className="faint"> · kv {Math.floor(h / (H / kvHeads))}</span>}</span>
            </button>
          );
        })}
      </div>
      <span className="faint">
        {shared
          ? <>Heads sharing a "kv" number read the same keys and values (grouped-query attention <Info term="gqa" />).</>
          : "Each head here has keys and values of its own."}{" "}
        Each row is a query <Info term="query" /> token, each column a key <Info term="key" /> it may look at; future columns stay masked (causal mask <Info term="causal_mask" />).
      </span>
    </div>
  );
}

function HeadDetail() {
  const { state, selLayer, selHead, selPos, select } = useLab((s) => s) as any;
  const { data, loading } = useApi<any>("/attention", { slot: selLayer, head: selHead });
  const toks: string[] = state.tokens.map((t: any) => t.text);
  if (!data) return <Loading on={loading} kind="heatmap" />;
  const a = decode(data.pattern)!;
  const T = a.shape[0];
  const row = selPos !== null && selPos < T ? Array.from(a.data.slice(selPos * T, selPos * T + T)) : null;
  return (
    <div className="col">
      <div className="scroll-x" style={{ maxHeight: 560, overflowY: "auto" }}>
        <Heatmap data={a.data} rows={T} cols={T} range={[0, 1]} rowLabels={toks} colLabels={toks} labelW={80} maxCellW={22} selRow={selPos}
          tip={(r, c, v) => `query #${r} ${vis(toks[r])} → key #${c} ${vis(toks[c])}\nweight ${pct(v, 2)}`}
          onClick={(r) => select({ selPos: r })} />
      </div>
      <Legend ramp="seq" lo="0" hi="1" label="attention weight" />
      {row && (
        <div className="col">
          <span className="label">Where token #{selPos} <span className="chip-tok">{vis(toks[selPos])}</span> looks in {layerName(selLayer, state)} head {selHead}</span>
          <TokenHeat tokens={toks.slice(0, selPos + 1)} values={row.slice(0, selPos + 1)} onClick={(i) => select({ selPos: i })} fmtV={(v) => pct(v, 1)} />
        </div>
      )}
      <LineChart series={[{ name: "how much this head writes at each position", values: data.out_norm }]} height={110} xLabels={toks.map((_t, i) => String(i))} onClickX={(i) => select({ selPos: i })} selX={selPos} />
    </div>
  );
}

function HeadAtlas() {
  const { select, selLayer, selHead } = useLab();
  const [metric, setMetric] = useState<"prev" | "first" | "self" | "entropy" | "induction">("prev");
  const { data } = useApi<any>("/heads");
  const ind = useRun<any>();
  const noTest = repeatTestBlocked(useModelShape());
  const src = metric === "induction" && ind.data ? ind.data : data;
  const arr = src ? decode(src[metric]) : null;
  const order: number[] = src?.order ?? [];
  const metricInfo: Record<string, string> = {
    prev: "previous_token_head",
    first: "attention_sink",
    self: "attention_pattern",
    entropy: "entropy",
    induction: "induction_head",
  };
  const desc: Record<string, string> = {
    prev: "attention to the previous token: these heads track local order",
    first: "attention to the very first token: the 'attention sink' where idle heads park",
    self: "attention to itself",
    entropy: "how spread out the attention is, in bits (high = looks everywhere)",
    induction: "induction score: attends to the token after an earlier copy of the current token",
  };
  return (
    <Card title="Head atlas" info="head" hint="every head in the model, scored on the current context"
      actions={<Seg value={metric} onChange={setMetric} label="Metric" info={metricInfo[metric]} options={[{ v: "prev", l: "previous" }, { v: "first", l: "sink" }, { v: "self", l: "self" }, { v: "entropy", l: "entropy" }, { v: "induction", l: "induction" }]} />}>
      <p className="muted small">
        {desc[metric]}. Click a cell to open that head.{" "}
        <span className="faint">
          (<Info term="previous_token_head" /> previous · <Info term="attention_sink" /> sink · <Info term="induction_head" /> induction)
        </span>
      </p>
      {metric === "induction" && (
        <div className="row">
          <button className="btn primary" disabled={noTest !== null} onClick={() => ind.run("/induction", { n: 24, seed: Math.floor(Math.random() * 1000) })}>Run induction test</button>
          <Loading on={ind.loading} />
          {ind.data ? (
            <span className="small">random tokens repeated twice: loss on the first copy <b className="num">{fmt(ind.data.loss_first, 2)}</b> nats, on the repeat <b className="num">{fmt(ind.data.loss_second, 2)}</b>. The drop is in-context learning.</span>
          ) : noTest ? (
            <span className="small" data-testid="repeat-test-unavailable">{noTest} The scores below still come from repeats in your own context.</span>
          ) : (
            <span className="faint">{data?.induction_pairs ? `${data.induction_pairs} repeated tokens in your context` : "your context has few repeats; run the test for a clean signal"}</span>
          )}
        </div>
      )}
      {arr ? (
        <Heatmap data={arr.data} rows={arr.shape[0]} cols={arr.shape[1]} cellH={12} maxCellW={44}
          rowLabels={order.map((l) => `L${l}`)} colLabels={Array.from({ length: arr.shape[1] }, (_, h) => `h${h}`)} labelW={40} labelH={28}
          selRow={selLayer} selCol={selHead} ramp={metric === "entropy" ? "warm" : "seq"}
          tip={(r, c, v) => `L${order[r]} head ${c}: ${fmt(v, 3)}`} onClick={(r, c) => select({ selLayer: r, selHead: c })} />
      ) : <Loading on kind="heatmap" />}
    </Card>
  );
}

/** RoPE has nothing to show on a model that learned a table of positions instead. */
function PositionView() {
  const { rope, positions } = useModelShape();
  if (rope) return <RopeView />;
  return (
    <Card title="How this model knows word order" hint="learned positions, no RoPE">
      <p className="muted small" data-testid="rope-unavailable" style={{ margin: 0 }}>
        This model doesn't rotate its queries and keys. It learned one vector for each position{positions !== null && <> (up to {positions.toLocaleString()})</>} and adds it to the token's vector before the first layer, so there are no rotating pairs to break a score into. The Position workbench above shows that table.
      </p>
    </Card>
  );
}

function RopeView() {
  const { state, selLayer, selHead, selPos, select } = useLab();
  const pos = selPos ?? (state?.tokens.length ?? 1) - 1;
  const { data } = useApi<any>(state?.tokens.length ? "/qk" : null, { slot: selLayer, head: selHead, pos });
  const toks = state!.tokens.map((t) => t.text);
  if (!data) return <Loading on kind="heatmap" />;
  const c = decode(data.contrib)!;
  const [T, F] = c.shape;
  return (
    <Card title="Inside one attention score: RoPE frequencies" info="rope_frequency" hint={`query #${pos} · ${layerName(selLayer, state)} head ${selHead}`}>
      <p className="muted small">
        The score between a query and a key is a sum over {F} rotating pairs of numbers (RoPE <Info term="rope" />). Each row below is one key token, each column one frequency pair (fast on the left, slow on the right).
        Orange pushes attention toward that key, blue pushes it away.
      </p>
      <div className="scroll-x" style={{ maxHeight: 420, overflowY: "auto" }}>
        <Heatmap data={c.data} rows={T} cols={F} ramp="div" symmetric cellH={14} maxCellW={20} rowLabels={toks.slice(0, T)} labelW={80}
          tip={(r, f, v) => `key #${r} ${vis(toks[r])} · pair ${f} (wavelength ${fmt(data.wavelengths[f], 1)} tokens)\ncontribution ${fmt(v, 3)}`}
          onClick={(r) => select({ selPos: r })} />
      </div>
      <LineChart series={[{ name: "wavelength in tokens", values: data.wavelengths }]} log height={120} xLabels={data.wavelengths.map((_: any, i: number) => String(i))} yFormat={(v) => fmt(v, 0)} />
      <Explain title="Why rotation encodes position">
        <p>Each pair of numbers in a query or key is rotated by <code>position × frequency</code>. When a query at position <i>m</i> meets a key at position <i>n</i>, only the angle difference <code>(m − n) × frequency</code> survives in their dot product. So the score depends on relative distance, not absolute position.</p>
        <p>Fast pairs (left) complete a turn every few tokens and resolve fine local order; slow pairs (right) take many more tokens and carry coarse, long-range position. Change the RoPE base in Surgery to stretch or squeeze all wavelengths at once.</p>
      </Explain>
    </Card>
  );
}

function Intervene() {
  const { state, selLayer, selHead, selPos, act } = useLab();
  const [mode, setMode] = useState<"zero" | "mean" | "scale">("zero");
  const [factor, setFactor] = useState(2);
  const [temp, setTemp] = useState(2);
  const [scope, setScope] = useState<"this" | "all">("this");
  const { heads } = useModelShape();
  const li = layerOf(selLayer, state);
  const layer = scope === "all" ? "all" : li;
  return (
    <Card title="Intervene on attention" info="ablation" hint={`target: ${layerName(selLayer, state)} head ${selHead}${selPos !== null ? ` · token #${selPos}` : ""}`}>
      <div className="row">
        <span className="label-row" style={{ width: 130 }}><span className="label">Head ablation</span><Info term="ablation" /></span>
        <Seg value={mode} onChange={setMode} label="Ablation mode" info={mode === "mean" ? "mean_ablation" : "zero_ablation"} options={[{ v: "zero", l: "zero" }, { v: "mean", l: "mean" }, { v: "scale", l: "scale" }]} />
        <span className="faint"><Info term="zero_ablation" /> zero · <Info term="mean_ablation" /> mean</span>
        {mode === "scale" && <input className="input num" type="number" step={0.1} value={factor} onChange={(e) => setFactor(+e.target.value)} aria-label="Scale factor" />}
        <button className="btn primary sm" onClick={() => act("/interventions", { type: "head", layer: li, heads: [selHead], mode, factor })}>Ablate head {selHead}</button>
        <button className="btn sm" disabled={!heads} onClick={() => act("/interventions", { type: "head", layer: li, heads: Array.from({ length: heads! }, (_, i) => i), mode, factor })}>{heads === null ? "all heads in layer" : heads === 1 ? "the only head in layer" : `all ${heads} heads in layer`}</button>
      </div>
      <div className="row">
        <span className="label" style={{ width: 130 }}>Scope</span>
        <Seg value={scope} onChange={setScope} label="Scope" options={[{ v: "this", l: `this layer (L${li})` }, { v: "all", l: "every layer" }]} />
      </div>
      <div className="row">
        <span className="label-row" style={{ width: 130 }}><span className="label">Temperature</span><Info term="attention_temperature" /></span>
        <div style={{ flex: 1 }}><Slider label="divide scores by" info="attention_temperature" value={temp} min={0.1} max={10} log onChange={setTemp} /></div>
        <button className="btn sm" onClick={() => act("/interventions", { type: "attn_temp", layer, temp })}>Apply</button>
      </div>
      {selPos !== null && (
        <div className="row">
          <span className="label" style={{ width: 130 }}>Token #{selPos}</span>
          <button className="btn sm" onClick={() => act("/interventions", { type: "attn_block", layer, keys: [selPos] })}>Block all heads from seeing it</button>
          <button className="btn sm" onClick={() => act("/interventions", { type: "attn_force", layer: li, heads: [selHead], key: selPos })}>Force head {selHead} to look only at it</button>
        </div>
      )}
      <Explain title="Zero vs mean ablation">
        <p><b>Zero</b> deletes the head's output entirely, which can push the residual stream somewhere the model never saw in training. <b>Mean</b> replaces it with its average output over the context, removing only the information the head carries about specific tokens. Mean ablation is usually the fairer test of "does this head matter".</p>
        <p><b>Temperature</b> above 1 blurs every pattern toward uniform; below 1 makes heads snap to their single favourite token.</p>
      </Explain>
    </Card>
  );
}

export function Attention() {
  const { state, selLayer, selHead } = useLab();
  const info = useLab((s) => s.info);
  const { special } = useModelShape();
  if (info?.arch?.state?.enabled) {
    const s = info.arch.state;
    return (
      <>
        <TabHead
          title="Attention"
          info="attention"
          sub="This page shows attention, which the loaded state-space model (SSM) does not use in every layer. Use the state-space workbench in Overview instead."
          analogy="Like keeping one page of running notes instead of looking back through everything that was said."
        />
        <Card title="Attention tools unavailable">
          <div data-testid="attention-state-unavailable" className="empty">
            <Empty data-testid="attention-state-unavailable-note">
              {s.arch_mode === "hybrid"
                ? `Hybrid stack: attention exists only in attention layers ${JSON.stringify(s.attention_layers)} and you can look at it in the state-space workbench.`
                : "Pure selective state-space stack: there are no attention layers, patterns, heads or KV cache. Inspect recurrent state × time × layer and single updates in the state-space workbench instead."}
              {" "}Unavailable attention tools: {JSON.stringify(s.unavailable_attention_tools)}.
            </Empty>
          </div>
        </Card>
      </>
    );
  }
  if (special) return <NotForModel title="Attention" info="attention" special={special} />;
  if (!state?.tokens.length) return <NoPrompt />;
  return (
    <>
      <TabHead
        title="Attention"
        info="attention"
        sub="See which tokens each token looks at. A layer runs several of these searches side by side, called heads. Switch one off (ablate it) or change it, and see what happens to the guess."
        analogy="Like a reader glancing back at earlier words to make sense of the current one."
      />
      <Card title="Heads in this layer" info="head" actions={<LayerPicker />}>
        <HeadGrid />
      </Card>
      <div className="grid2">
        <Card title={`${layerName(selLayer, state)} · head ${selHead}`} info="attention_pattern" hint="click a row to select that query token">
          <HeadDetail />
        </Card>
        <div className="col" style={{ gap: 18, alignContent: "start" }}>
          <Intervene />
          <Explain title="Queries, keys and values" open>
            <p>Every token produces a <b>query</b> <Info term="query" /> (what am I looking for?), a <b>key</b> <Info term="key" /> (what do I contain?) and a <b>value</b> <Info term="value" /> (what will I hand over?). The query of the current token is compared with the keys of all earlier tokens; softmax turns those scores into the weights you see. The head's output is the weighted mix of values.</p>
            <p>Patterns to look for: a bright diagonal just below the main one (previous-token heads), a bright first column (attention sink), and off-diagonal stripes on repeated text (induction).</p>
          </Explain>
        </div>
      </div>
      <HeadAtlas />
      <QkvWorkbench mode="v1" />
      <PositionWorkbench mode="v1" />
      <ScoresWorkbench mode="v1" />
      <MixWorkbench mode="v1" />
      <PositionView />
    </>
  );
}
