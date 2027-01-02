import { lazy, Suspense, useMemo, useState } from "react";
import { api, decode } from "../api";
import { generate } from "../gen";
import { nLayers, useApi, useLab } from "../store";
import { Card, Empty, Explain, Seg, Skeleton, Stat, TabHead, Num } from "../components/ui";
import { Info } from "../components/Info";
import { Heatmap } from "../components/Heatmap";
import { Bars } from "../components/charts";
import { bytes, fmt, vis } from "../lib/color";
import { FormattedNumber } from "../components/FormattedNumber";
import { CacheWorkbench } from "../cache/CacheWorkbench";
import { useModelShape } from "../model/shape";
import { NotForModel } from "../components/NotForModel";
import { Fold, Page } from "../shell/Page";

const Cache3D = lazy(() => import("../three/Cache3D"));

type CacheSpot = { slot: number; layer: number; head: number };

function notesWarning(c: any, tokens: any[], knobs: any): { bad: boolean; text: string } | null {
  const bits: string[] = [];
  if (c.ghost > 0) bits.push(`${c.ghost} ${c.ghost === 1 ? "note belongs" : "notes belong"} to a token no longer in your text`);
  if (c.stale > 0) bits.push(`${c.stale} out of date`);
  if (c.edited > 0) bits.push(`${c.edited} changed`);
  if (c.disabled > 0) bits.push(`${c.disabled} switched off`);
  if (c.evicted > 0) bits.push(`${c.evicted} evicted`);
  if (bits.length) return { bad: true, text: `Some saved notes no longer match your text (${bits.join(", ")}).` };
  if (tokens.some((t: any) => t.hidden)) return { bad: false, text: "Some tokens are hidden. The model can’t look back at them, saved or not." };
  if (knobs?.causal === false) return { bad: false, text: "Some layers can look ahead, so saved notes may not be enough for an exact answer." };
  return null;
}

/** First-screen picture: the reader's tokens marked saved or new, and the work with and without saving. */
function CachePicture({ tokens, savedCount, newCount, warning }: {
  tokens: any[]; savedCount: number; newCount: number; warning: { bad: boolean; text: string } | null;
}) {
  const T = tokens.length;
  const MAX = 6;
  const shown = tokens.slice(-MAX);
  const earlier = tokens.slice(0, Math.max(0, T - MAX));
  const earlierSaved = earlier.filter((t) => t.saved).length;
  const earlierNew = earlier.length - earlierSaved;
  const same = savedCount === 0;
  const withSaving = same ? T : Math.max(1, newCount);
  const withoutSaving = T;
  const word = (n: number) => (n === 1 ? "token" : "tokens");
  return (
    <figure className="cache-pic" data-testid="cache-picture">
      <div className="cache-head">
        <span>Your text: <strong>{T}</strong> {word(T)}</span>
        <span className="num">{savedCount} saved · {newCount} new</span>
      </div>
      {T === 0 ? (
        <p className="faint">No tokens yet. Write a prompt in “Your text” and press Apply prompt.</p>
      ) : (
        <ul className="cache-toks" aria-label={`${savedCount} saved tokens and ${newCount} new tokens`}>
          {earlier.length > 0 && (
            <li className="cache-tok earlier">
              <span className="cache-tok-text">+{earlier.length} earlier</span>
              <span className="cache-tok-state">{earlierSaved && earlierNew ? `${earlierSaved} saved, ${earlierNew} new` : earlierSaved ? "saved" : "new"}</span>
            </li>
          )}
          {shown.map((t) => {
            const saved = !!t.saved;
            return (
              <li key={t.uid ?? t.i} className={`cache-tok ${saved ? "saved" : "new"}`}>
                <span className="cache-tok-text">{vis(t.text)}</span>
                <span className="cache-tok-state">{saved ? "saved" : "new"}</span>
              </li>
            );
          })}
        </ul>
      )}
      <div className="cache-cmp" role="group"
        aria-label={same
          ? `With saving or without saving: ${T} ${word(T)} to work out`
          : `With saving: ${withSaving} ${word(withSaving)} to work out next; without saving: ${withoutSaving} ${word(withoutSaving)}`}>
        <div className="cache-cmp-box">
          <span className="label">With saving</span>
          <strong className="num">{withSaving} {word(withSaving)}</strong>
          <span className="faint">{same ? "worked out next (nothing saved yet)" : "worked out next; the rest are reused"}</span>
        </div>
        <div className="cache-cmp-box">
          <span className="label">Without saving</span>
          <strong className="num">{withoutSaving} {word(withoutSaving)}</strong>
          <span className="faint">the whole text again</span>
        </div>
      </div>
      {warning && <p className="cache-warn">{warning.text}</p>}
      <figcaption className="faint">
        {same
          ? "Nothing is saved yet, so both do the same work. Generate one token to fill the cache."
          : "Saved: the model keeps this token’s keys and values (its KV cache) and reuses them. New: worked out on the next draw."}
      </figcaption>
    </figure>
  );
}

function CacheInside({ sel, setSel }: { sel: CacheSpot | null; setSel: (v: CacheSpot | null) => void }) {
  const { state, theme } = useLab();
  const { rope } = useModelShape();
  const [which, setWhich] = useState<"k" | "v">("k");
  const { data, loading } = useApi<any>("/cache");
  const diff = useApi<any>(data?.slots?.length ? "/cache/diff" : null);
  const cell = useApi<any>(sel ? "/cache/cell" : null, sel ? { slot: sel.slot, layer: sel.layer, head: sel.head } : undefined);

  const kNorms = useMemo(() => decode(data?.k_norm), [data]);
  const vNorms = useMemo(() => decode(data?.v_norm), [data]);
  const norms = which === "k" ? kNorms : vNorms;
  const flags = useMemo(() => (data?.slots ?? []).map((s: any) => (s.ghost ? "ghost" : s.stale ? "stale" : s.disabled || s.hidden ? "disabled" : s.edited ? "edited" : null)), [data]);
  const slotLabels = (data?.slots ?? []).map((s: any) => s.text);
  const L = norms?.shape[0] ?? 0, Hkv = norms?.shape[1] ?? 0, S = norms?.shape[2] ?? 0;
  // average over kv heads for the 2D map: [L, S]
  const flat = useMemo(() => {
    if (!norms) return null;
    const out = new Float32Array(L * S);
    for (let l = 0; l < L; l++) for (let s = 0; s < S; s++) {
      let a = 0;
      for (let h = 0; h < Hkv; h++) a += norms.data[(l * Hkv + h) * S + s];
      out[l * S + s] = a / Hkv;
    }
    return out;
  }, [norms]);
  const dgrid = decode(diff.data?.grid);

  if (!data?.slots?.length) {
    return <Empty>{loading ? <Skeleton kind="heatmap" /> : "The cache is empty. Press Generate one token or “Process pending tokens” to fill it."}</Empty>;
  }
  return (
    <>
      <Card title="The cache in 3D" hint={`${S} slots × ${L} layers × ${Hkv} KV heads, sized and coloured by vector length`}
        actions={<Seg value={which} onChange={setWhich} label="Show" options={[{ v: "k", l: "keys" }, { v: "v", l: "values" }]} />}>
        {norms && (
          <Suspense fallback={<div style={{ padding: 20 }}><Skeleton kind="three" /></div>}>
            <Cache3D
              norms={norms.data}
              L={L}
              Hkv={Hkv}
              S={S}
              flags={flags}
              sel={sel}
              theme={theme}
              onPick={(slot, layer, head) => setSel({ slot, layer, head })}
              onClearSelection={() => setSel(null)}
              scope={data.scope}
              currentRevision={state?.revision}
              slotMeta={data.slots}
              kNorms={kNorms?.data}
              vNorms={vNorms?.data}
              which={which}
              labels={data.labels}
              height={360}
            />
          </Suspense>
        )}
      </Card>

      <div className="grid2">
        <Card title="Layer × slot map" hint="average over KV heads · click to inspect">
          <div className="scroll-x">
            {flat && <Heatmap data={flat} rows={L} cols={S} cellH={10} maxCellW={18} colLabels={slotLabels} labelH={48} rowLabels={(data.order ?? []).map((l: number) => `L${l}`)} labelW={34}
              selCol={sel?.slot ?? null} tip={(r, s, v) => `slot ${s} ${vis(slotLabels[s])} · L${data.order?.[r] ?? r}: ${which.toUpperCase()} size ${fmt(v, 2)}`} onClick={(r, s) => setSel({ slot: s, layer: r, head: sel?.head ?? 0 })} />}
          </div>
          {dgrid && (diff.data?.max ?? 0) > 1e-4 && (
            <div className="col">
              <span className="label">How far the cache differs from a fresh recomputation (relative error, max {fmt(diff.data.max, 3)})</span>
              <Heatmap data={dgrid.data} rows={dgrid.shape[0]} cols={dgrid.shape[1]} ramp="warm" range={[0, Math.max(diff.data.max, 1e-6)]} cellH={8} maxCellW={18} mask={(r, c) => dgrid.data[r * dgrid.shape[1] + c] < 0}
                tip={(r, s, v) => v < 0 ? `slot ${s}: ghost (no fresh value)` : `slot ${s} L${data.order?.[r] ?? r}: ${fmt(v, 3)}`} />
              <span className="faint">Non-zero means the model is now attending to keys/values that don't match the current context (stale, edited, or computed under different interventions).</span>
            </div>
          )}
        </Card>
        <Card title={sel ? `Slot ${sel.slot} · L${data.order?.[sel.layer] ?? sel.layer} · KV head ${sel.head}` : "Cell detail"} hint={sel ? vis(slotLabels[sel.slot] ?? "") : "pick a cell"}>
          {sel && cell.data && !cell.data.error ? (
            <>
              <div className="row">
                <span className="label">KV head</span>
                <Seg value={sel.head} onChange={(head) => setSel({ ...sel, head })} label="KV head" options={Array.from({ length: Hkv }, (_, h) => ({ v: h, l: `${h}` }))} />
              </div>
              <span className="label">Key ({cell.data.k.length} numbers){cell.data.k_err !== undefined && <> · orange = freshly recomputed · error {fmt(cell.data.k_err, 3)}</>}</span>
              <Bars values={cell.data.k} compare={cell.data.fresh_k} />
              <span className="label">Value ({cell.data.v.length} numbers){cell.data.v_err !== undefined && <> · error {fmt(cell.data.v_err, 3)}</>}</span>
              <Bars values={cell.data.v} compare={cell.data.fresh_v} />
              <p className="faint">The key decides who attends to this token; the value is what they receive. {rope ? (state?.knobs.use_rope !== false ? "Keys here already include RoPE rotation for the slot's position." : "RoPE is switched off, so these keys carry no position.") : "This model adds position to the token before the first layer, so these keys were never rotated."}</p>
            </>
          ) : <span className="faint">{cell.data?.error ?? "Click a voxel or a cell in the map."}</span>}
        </Card>
      </div>
    </>
  );
}

function CacheEdit({ sel, setSel }: { sel: CacheSpot | null; setSel: (v: CacheSpot | null) => void }) {
  const { state, act } = useLab();
  const info = useLab((s) => s.info);
  const { kvHeads, headDim } = useModelShape();
  const { data, loading, setData } = useApi<any>("/cache");
  const [checked, setChecked] = useState<Set<number>>(new Set());
  const [factor, setFactor] = useState(0);
  const [copyDst, setCopyDst] = useState(0);
  const c = state!.cache;
  const slots = nLayers(state, info);
  const edit = async (op: any) => {
    const r = await api.post("/cache/edit", op);
    setData(r.cache);
    useLab.getState().setState(r.state);
  };
  const selSlots = Array.from(checked);
  return (
    <>
      <Card title="Cache state" info="cache_slot">
        <div className="grid3">
          <Stat label="slots" info="cache_slot" value={<FormattedNumber value={c.slots} format={(v) => Math.round(v).toLocaleString()} />} sub={`${c.ghost} ghost · ${c.stale} stale · ${c.edited} edited`} />
          <Stat label="memory" value={bytes(c.bytes)} sub={slots && kvHeads && headDim ? `fp32, ${slots} ${slots === 1 ? "layer" : "layers"} × ${kvHeads} KV ${kvHeads === 1 ? "head" : "heads"} × ${headDim} × 2` : "fp32 keys and values"} />
          <Stat
            label="tokens reused / computed"
            info="decode"
            value={<><FormattedNumber value={c.hits} format={(v) => Math.round(v).toLocaleString()} /> / <FormattedNumber value={c.misses} format={(v) => Math.round(v).toLocaleString()} /></>}
            sub="since the server started"
          />
        </div>
        <div className="row">
          <span className="label-row"><span className="label">When the context changes</span><Info term="cache_policy" /></span>
          <Seg value={c.policy} onChange={(policy) => act("/policy", { policy })} label="Cache policy"
            options={[{ v: "truncate", l: "recompute what changed (correct)" }, { v: "keep", l: "keep stale entries (experiment)" }]} />
        </div>
        <p className="muted small">
          {c.policy === "truncate"
            ? "Like a real inference engine: edits drop the cache from the first changed token onward, so it always matches the context."
            : <>The cache is left alone when you edit the context. Deleted tokens stay as ghosts <Info term="ghost_slot" /> the model can still attend to, and replaced tokens keep their old stale <Info term="stale_slot" /> keys and values.</>}
        </p>
        <div className="row">
          <button className="btn sm" onClick={() => act("/cache/process")}>Process pending tokens (prefill)</button>
          <Info term="prefill" />
          <button className="btn sm" onClick={() => edit({ op: "rebuild" })}>Rebuild from context</button>
          <button className="btn sm danger" onClick={() => edit({ op: "clear" })}>Clear cache</button>
        </div>
      </Card>

      {!data?.slots?.length ? (
        <Empty>{loading ? <Skeleton kind="heatmap" /> : "The cache is empty. Press Generate one token or “Process pending tokens” to fill it."}</Empty>
      ) : (
        <Card title="Slots" info="cache_slot" hint="select rows, then act on them">
          <div className="row">
            <button className="btn sm" disabled={!selSlots.length} onClick={() => { edit({ op: "evict", slots: selSlots }); setChecked(new Set()); }}>Evict</button>
            <Info term="evict" />
            <button className="btn sm" disabled={!selSlots.length} onClick={() => edit({ op: "disable", slots: selSlots })}>Mask</button>
            <Info term="mask_slot" />
            <button className="btn sm" disabled={!selSlots.length} onClick={() => edit({ op: "enable", slots: selSlots })}>Unmask</button>
            <button className="btn sm" disabled={!selSlots.length} onClick={() => edit({ op: "noise", slots: selSlots, std: 1, seed: Date.now() % 1000 })}>Add noise</button>
            <span className="faint">scale by</span>
            <Num value={factor} onChange={setFactor} step={0.1} label="Scale factor" />
            <button className="btn sm" disabled={!selSlots.length} onClick={() => edit({ op: "scale", slots: selSlots, factor })}>Scale</button>
            <span className="faint">copy first selected into slot</span>
            <Num value={copyDst} onChange={setCopyDst} label="Destination slot" />
            <button className="btn sm" disabled={!selSlots.length} onClick={() => edit({ op: "copy", src: selSlots[0], dst: copyDst })}>Copy</button>
          </div>
          <div className="scroll-x" style={{ maxHeight: 320, overflowY: "auto" }}>
            <table className="t">
              <thead><tr><th><input type="checkbox" aria-label="Select all" checked={checked.size === data.slots.length} onChange={(e) => setChecked(e.target.checked ? new Set(data.slots.map((s: any) => s.slot)) : new Set())} /></th><th>slot (from 0)</th><th>token</th><th>position (from 0)</th><th>context index (from 0)</th><th>state</th></tr></thead>
              <tbody>
                {data.slots.map((s: any) => (
                  <tr key={s.slot} className={`click ${sel?.slot === s.slot ? "sel" : ""}`} onClick={() => setSel({ slot: s.slot, layer: sel?.layer ?? 0, head: sel?.head ?? 0 })}>
                    <td><input type="checkbox" aria-label={`Select slot ${s.slot}`} checked={checked.has(s.slot)} onClick={(e) => e.stopPropagation()} onChange={(e) => { const n = new Set(checked); e.target.checked ? n.add(s.slot) : n.delete(s.slot); setChecked(n); }} /></td>
                    <td className="num">{s.slot}</td>
                    <td><span className="chip-tok">{vis(s.text)}</span></td>
                    <td className="num">{s.pos}</td>
                    <td className="num">{s.ctx ?? "–"}</td>
                    <td>
                      {s.ghost && <span className="pill ghost">ghost</span>} {s.stale && <span className="pill warn">stale</span>} {s.edited && <span className="pill accent">edited</span>} {(s.disabled || s.hidden) && <span className="pill">masked</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  );
}

function CacheImplant() {
  const [implant, setImplant] = useState("The secret password is PURPLE ELEPHANT.");
  const edit = async (op: any) => {
    const r = await api.post("/cache/edit", op);
    useLab.getState().setState(r.state);
  };
  return (
    <Card title="Implant a memory" info="implant" hint="add another text's keys and values without adding its tokens">
      <textarea className="input" rows={2} value={implant} onChange={(e) => setImplant(e.target.value)} aria-label="Text to implant" />
      <div className="row">
        <button className="btn primary" onClick={() => edit({ op: "implant", text: implant })}>Implant as ghost slots</button>
      </div>
      <p className="faint">The model can attend to these entries even though the text isn't in the context. Then ask it about the content. Note the implanted text was encoded at positions starting at 0, so its positions overlap your prompt's.</p>
    </Card>
  );
}

function CacheWhy() {
  const { heads, kvHeads } = useModelShape();
  const shared = heads !== null && kvHeads !== null && kvHeads < heads;
  return (
    <Explain title="Why the cache exists, and why editing it is strange" open>
      <p>In a causal model, a token's keys and values depend only on the tokens before it, so once computed they never change. Storing them turns each new token into one forward pass over a single position instead of the whole context. That's the difference between <b>prefill</b> <Info term="prefill" /> (the prompt, processed in parallel) and <b>decode</b> <Info term="decode" /> (one token at a time).</p>
      <p>Because the cache is only consulted, never checked, you can make it disagree with the visible text: delete tokens but keep their memory, swap one token's memory into another slot, or scale a slot to zero so nothing attends to it. Real systems do controlled versions of this for long contexts (cache eviction, compression, sliding windows).</p>
      {shared && <p>Grouped-query attention is why there {kvHeads === 1 ? "is only 1 head" : <>are only {kvHeads} heads</>} here: the {heads} query heads share {kvHeads} {kvHeads === 1 ? "set" : "sets"} of keys and values, so the cache is {+(heads / kvHeads).toFixed(1)} times smaller.</p>}
      {!shared && heads !== null && <p>Each of the {heads} query heads here keeps its own keys and values. Some models let several heads share a set (grouped-query attention) to make this cache smaller.</p>}
    </Explain>
  );
}

function CachePage() {
  const { state, generating } = useLab();
  const s = state!;
  const tokens = s.tokens;
  const c = s.cache;
  const cacheView = useApi<any>("/cache");
  const view = cacheView.data?.slots ?? null;
  const savedSet = useMemo(() => new Set((view ?? []).filter((x: any) => !x.ghost).map((x: any) => x.uid)), [view]);
  const picTokens = useMemo(() => tokens.map((t: any) => ({ ...t, saved: view ? savedSet.has(t.uid) : !!t.cached })), [tokens, view, savedSet]);
  const slotCount = view ? view.length : c.slots;
  const counts = view ? {
    ghost: view.filter((x: any) => x.ghost).length,
    stale: view.filter((x: any) => x.stale).length,
    edited: view.filter((x: any) => x.edited).length,
    disabled: view.filter((x: any) => x.disabled).length,
    evicted: (c as any).evicted ?? 0,
  } : c;
  const savedCount = picTokens.filter((t: any) => t.saved).length;
  const newCount = tokens.length - savedCount;
  const warning = notesWarning(counts, tokens, s.knobs);
  const [sel, setSel] = useState<CacheSpot | null>(null);
  const [rebuilding, setRebuilding] = useState(false);
  const rebuild = async () => {
    if (rebuilding) return;
    setRebuilding(true);
    try {
      const r = await api.post("/cache/edit", { op: "rebuild" });
      useLab.getState().setState(r.state);
    } catch (e: any) {
      useLab.getState().setError(String(e?.message || e));
    } finally {
      setRebuilding(false);
    }
  };
  const draw = () => { void generate(1, false); };
  const busy = generating || rebuilding;
  const action = warning?.bad ? "rebuild" : slotCount === 0 || savedCount === 0 ? "first" : "more";
  return (
    <Page
      tab="cache"
      info="kv_cache"
      sentence="The model saves its work on earlier tokens so it doesn't redo it."
      about="For every token it has read, the model saves two lists per layer: a key (K) and a value (V). Together they are the KV cache. Look at them, change them, and see what the model still remembers."
      analogy="Like notes kept while reading, so earlier tokens do not have to be worked out again."
      picture={<CachePicture tokens={picTokens} savedCount={savedCount} newCount={newCount} warning={warning} />}
      next={action === "rebuild" ? (
        <button type="button" className="btn primary" data-testid="cache-primary" disabled={busy} onClick={() => void rebuild()}>
          {rebuilding ? "Rebuilding…" : "Rebuild saved notes from your text"}
        </button>
      ) : (
        <button type="button" className="btn primary" data-testid="cache-primary" disabled={busy || tokens.length === 0} onClick={draw}>
          {generating ? "Writing one token…" : action === "first" ? "Generate one token" : "Generate one more token"}
        </button>
      )}
    >
      <Fold id="cache-inside" hint="the 3D store, layer × slot map and one cell">
        <CacheInside sel={sel} setSel={setSel} />
      </Fold>
      <Fold id="cache-edit" hint="slots, policy, process, rebuild or clear">
        <CacheEdit sel={sel} setSel={setSel} />
      </Fold>
      <Fold id="cache-implant" hint="add another text's saved notes without its tokens">
        <CacheImplant />
      </Fold>
      <Fold id="cache-sizes" hint="timeline, staged vs committed, attention storage links and exact bytes">
        <CacheWorkbench mode="v1" compact />
      </Fold>
      <Fold id="cache-why" hint="why the model saves keys and values, and why editing them is strange">
        <CacheWhy />
      </Fold>
    </Page>
  );
}

export function Cache() {
  const info = useLab((s) => s.info);
  const stateSpace = !!info?.arch?.state?.enabled;
  const { special } = useModelShape();

  if (stateSpace) {
    const s = info!.arch.state;
    return (
      <>
        <TabHead
          title="KV cache"
          info="kv_cache"
          sub="A KV cache belongs to attention. The loaded state-space model (SSM) keeps a memory of fixed size instead. Look at it in the state-space workbench in Overview."
          analogy="Like one page of running notes that is rewritten, instead of a file that grows with every token."
        />
        <Card title="KV cache unavailable">
          <div data-testid="cache-state-unavailable" className="empty">
            <Empty data-testid="cache-state-unavailable-note">
              {s.arch_mode === "hybrid"
                ? `Hybrid stack: KV cache exists only for attention layers ${JSON.stringify(s.attention_layers)}; SSM layers ${JSON.stringify(s.ssm_layers)} use fixed-size recurrent state + conv buffer. KV editing is off for this model.`
                : "Pure selective state-space stack: there is no attention KV cache (0 B/token). The fixed-size recurrent state and conv buffer are shown in the state-space workbench and are distinct from KV."}
              {" "}Unavailable attention/KV tools: {JSON.stringify(s.unavailable_attention_tools)}.
            </Empty>
          </div>
        </Card>
      </>
    );
  }

  if (special) return <NotForModel title="KV cache" info="kv_cache" special={special} />;

  return <CachePage />;
}
