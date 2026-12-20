import React, { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { generate } from "../gen";
import { useLab, Token, Intervention, layerName } from "../store";
import { fmt, heatStyle, pct, vis } from "../lib/color";
import { Seg, Skeleton, Switch } from "../components/ui";
import { Info } from "../components/Info";
import { FlightController } from "../flow/flight";
import { useReducedMotion } from "../lib/motion";

export function tokDisplay(t: string) {
  return t.replace(/\n/g, "↵") || "∅";
}

function useTokenSearch(q: string) {
  const [res, setRes] = useState<{ id: number; text: string; piece: string }[]>([]);
  useEffect(() => {
    if (!q) return setRes([]);
    const h = setTimeout(() => api.get("/vocab", { q, limit: 12 }).then((d) => setRes(d.tokens)), 180);
    return () => clearTimeout(h);
  }, [q]);
  return res;
}

export function TokenPicker({ onPick, placeholder }: { onPick: (id: number) => void; placeholder?: string }) {
  const [q, setQ] = useState("");
  const res = useTokenSearch(q);
  return (
    <div className="col" style={{ gap: 4 }}>
      <input className="input" placeholder={placeholder ?? "search a token or #id"} value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search vocabulary" />
      {res.length > 0 && (
        <div className="row" style={{ gap: 4 }}>
          {res.map((r) => (
            <button key={r.id} className="btn sm" style={{ fontFamily: "var(--mono)" }} onClick={() => { onPick(r.id); setQ(""); }} title={`#${r.id} ${r.piece}`}>
              {vis(r.text)} <span className="faint">#{r.id}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function Compose({ onCollapse }: { onCollapse?: () => void }) {
  const state = useLab((s) => s.state)!;
  const act = useLab((s) => s.act);
  const [c, setC] = useState(state.compose);
  const [open, setOpen] = useState(true);
  useEffect(() => setC(state.compose), [JSON.stringify(state.compose)]);
  const dirty = JSON.stringify(c) !== JSON.stringify(state.compose);
  return (
    <div className="side-section">
      <h4>
        <span className="title-with-info">Prompt <Info term="prompt" /></span>
        <span className="row" style={{ gap: 4 }}>
          <button type="button" className="btn ghost sm" onClick={() => setOpen(!open)}>{open ? "hide" : "show"}</button>
          {onCollapse && (
            <button
              type="button"
              className="btn ghost sm"
              aria-label="Collapse context panel"
              title="Collapse context panel"
              onClick={onCollapse}
            >
              «
            </button>
          )}
        </span>
      </h4>
      {open && (
        <>
          <div className="row">
            <Seg
              value={c.mode}
              onChange={(mode) => setC({ ...c, mode })}
              options={[{ v: "chat", l: "Chat" }, { v: "raw", l: "Raw text" }]}
              label="Prompt mode"
              info={c.mode === "chat" ? "chat_template" : "raw_text"}
            />
            <span className="faint">
              {c.mode === "chat" ? <>wrapped in the chat template <Info term="chat_template" /></> : <>fed to the model as-is <Info term="raw_text" /></>}
            </span>
          </div>
          {c.mode === "chat" ? (
            <div className="col">
              {c.messages.map((m, i) => (
                <div className="msg" key={i}>
                  <div className="msg-role">
                    <select className="input" value={m.role} aria-label="Role"
                      onChange={(e) => setC({ ...c, messages: c.messages.map((x, j) => (j === i ? { ...x, role: e.target.value } : x)) })}>
                      {["system", "user", "assistant"].map((r) => <option key={r}>{r}</option>)}
                    </select>
                    {i === 0 && <Info term="role" />}
                    <span className="spacer" />
                    <button type="button" className="btn ghost sm" onClick={() => setC({ ...c, messages: c.messages.filter((_, j) => j !== i) })}>remove</button>
                  </div>
                  <textarea className="input" rows={2} value={m.content} aria-label={`${m.role} message`}
                    onChange={(e) => setC({ ...c, messages: c.messages.map((x, j) => (j === i ? { ...x, content: e.target.value } : x)) })} />
                </div>
              ))}
              <div className="row">
                <button type="button" className="btn sm" onClick={() => setC({ ...c, messages: [...c.messages, { role: c.messages.at(-1)?.role === "user" ? "assistant" : "user", content: "" }] })}>+ message</button>
                <span className="faint">An assistant message here is a fake reply the model will treat as its own.</span>
              </div>
            </div>
          ) : (
            <textarea className="input" rows={4} value={c.raw} onChange={(e) => setC({ ...c, raw: e.target.value })} aria-label="Raw prompt" />
          )}
          <div className="row">
            <button type="button" className="btn primary" disabled={!dirty} onClick={() => act("/compose", c)}>Apply prompt</button>
            {dirty && <button type="button" className="btn ghost" onClick={() => setC(state.compose)}>discard</button>}
            <span className="faint">Unchanged leading tokens keep their cache (prefix reuse).</span>
          </div>
        </>
      )}
    </div>
  );
}

function colorFor(t: Token, mode: string, attn?: number[] | null): React.CSSProperties {
  if (mode === "surprisal" && t.surprisal !== undefined && t.surprisal !== null) return heatStyle("warm", Math.min(1, t.surprisal / 14));
  if (mode === "entropy" && t.entropy !== undefined) return heatStyle("seq", Math.min(1, t.entropy / 8));
  if (mode === "cache") return t.cached ? (t.stale ? { background: "var(--warn-soft)" } : { background: "var(--ok-soft)" }) : { background: "var(--surface-2)" };
  if (mode === "attention" && attn) return heatStyle("seq", Math.min(1, Math.sqrt(attn[t.i] ?? 0)));
  return {};
}

function TokenStrip() {
  const state = useLab((s) => s.state)!;
  const selPos = useLab((s) => s.selPos);
  const colorBy = useLab((s) => s.colorBy);
  const set = useLab((s) => s.set);
  const selLayer = useLab((s) => s.selLayer);
  const selHead = useLab((s) => s.selHead);
  const rev = useLab((s) => s.rev);
  const generating = useLab((s) => s.generating);
  const reduced = useReducedMotion();
  const [attn, setAttn] = useState<number[] | null>(null);
  const [freshUid, setFreshUid] = useState<number | null>(null);
  const prevLenRef = useRef<number>(state.tokens.length);
  const prevLastUidRef = useRef<number | null>(state.tokens.at(-1)?.uid ?? null);
  const stripRef=useRef<HTMLDivElement>(null);
  const freshFlight=useRef(new FlightController());
  const freshTimer = useRef<number | null>(null);

  // Pop + glow ONLY the newest generated token when appended, then clear so nothing animates at rest.
  useEffect(() => {
    const toks = state.tokens;
    const last = toks.at(-1);
    const grew = toks.length > prevLenRef.current && last && last.src === "gen" && last.uid !== prevLastUidRef.current;
    prevLenRef.current = toks.length;
    prevLastUidRef.current = last?.uid ?? null;
    if (grew && !reduced) {
      const target=Array.from(stripRef.current?.querySelectorAll('.tk') ?? []).at(-1);
      if(stripRef.current && target){
        freshFlight.current.finishAll();
        let overlay=stripRef.current.querySelector<HTMLDivElement>('.flight-layer');
        if(!overlay){overlay=document.createElement('div');overlay.className='flight-layer';stripRef.current.append(overlay);}
        freshFlight.current.attach(overlay);
        freshFlight.current.flyChip({fromEl:document.querySelector('.flow-result-pick')??stripRef.current.querySelector('.row'),toEl:target,label:vis(last.text),duration:400});
      }
      setFreshUid(last.uid);
      if (freshTimer.current !== null) window.clearTimeout(freshTimer.current);
      freshTimer.current = window.setTimeout(() => {
        freshTimer.current = null;
        setFreshUid(null);
      }, 1450);
    }
  }, [state.tokens, reduced]);

  useEffect(() => () => {
    freshFlight.current.clearAll();
    if (freshTimer.current !== null) window.clearTimeout(freshTimer.current);
  }, []);

  useEffect(() => {
    if (colorBy !== "attention" || selPos === null || generating) return;
    api.get("/attention", { slot: selLayer, head: selHead }).then((d) => {
      const bin = atob(d.pattern.b64);
      const b = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) b[i] = bin.charCodeAt(i);
      const f = new Float32Array(b.buffer);
      const T = d.pattern.shape[1];
      setAttn(Array.from(f.slice(selPos * T, selPos * T + T)));
    }).catch(() => setAttn(null));
  }, [colorBy, selPos, selLayer, selHead, rev, generating]);

  return (
    <div ref={stripRef} className="col" style={{ gap: 8, position:"relative" }}>
      <div className="row">
        <select className="input" value={colorBy} onChange={(e) => set({ colorBy: e.target.value as any })} aria-label="Colour tokens by" style={{ fontSize: 12 }}>
          <option value="none">plain</option>
          <option value="surprisal">colour: surprisal</option>
          <option value="entropy">colour: uncertainty (entropy)</option>
          <option value="cache">colour: KV cache status</option>
          <option value="attention">colour: attention from selected</option>
        </select>
        {colorBy === "surprisal" && <Info term="surprisal" />}
        {colorBy === "entropy" && <Info term="entropy" />}
        {colorBy === "cache" && <Info term="kv_cache" />}
        {colorBy === "attention" && <Info term="attention" />}
        <span className="faint">
          {colorBy === "surprisal" && "how unexpected each token was"}
          {colorBy === "entropy" && "how unsure the model was before it"}
          {colorBy === "cache" && "green cached · amber stale · grey pending"}
          {colorBy === "attention" && `${layerName(selLayer, state)} head ${selHead}`}
        </span>
      </div>
      <div className="tokens" style={{ maxHeight: 340, overflowY: "auto", padding: 2 }}>
        {state.tokens.map((t) => {
          const special = t.piece.startsWith("<|") || t.piece.startsWith("<");
          const isNew = freshUid === t.uid;
          const cls = [
            "tk",
            selPos === t.i ? "sel" : "",
            t.src === "gen" ? "gen" : "",
            t.hidden ? "hidden" : "",
            t.stale ? "stale" : "",
            !t.cached ? "uncached" : "",
            special && t.text.startsWith("<") ? "special" : "",
            isNew ? "tok-arrive" : "",
          ].filter(Boolean).join(" ");
          return (
            <React.Fragment key={t.uid}>
              <span className={cls} style={colorFor(t, colorBy, attn)} onClick={() => set({ selPos: t.i })}
                title={`#${t.i} · id ${t.id} · pos ${t.pos}${t.surprisal != null ? ` · ${fmt(t.surprisal, 1)} bits` : ""}`}>
                {tokDisplay(t.text)}
              </span>
              {t.text.includes("\n") && <span className="nl" />}
            </React.Fragment>
          );
        })}
        {state.tokens.length === 0 && <span className="faint">Empty context. Apply a prompt.</span>}
      </div>
    </div>
  );
}

function GenerateControls() {
  const generating = useLab((s) => s.generating);
  const state = useLab((s) => s.state)!;
  const act = useLab((s) => s.act);
  const [n, setN] = useState(40);
  const [reply, setReply] = useState("");
  const [speed, setSpeed] = useState<string>("");

  const run = async (count: number) => {
    const r = await generate(count, count > 1);
    if (r.count) setSpeed(`${r.count} tokens · ${(r.count / r.seconds).toFixed(1)} tok/s`);
  };

  const endsWithAssistant = state.text.trimEnd().endsWith("<|im_end|>");
  return (
    <div className="side-section">
      <div className="row">
        <button type="button" className="btn primary" disabled={generating} onClick={() => run(n)}>Generate</button>
        <Info term="generate" />
        <input className="input num" type="number" min={1} max={512} value={n} onChange={(e) => setN(parseInt(e.target.value) || 1)} aria-label="Tokens to generate" style={{ width: 64 }} />
        <span className="faint">tokens</span>
        <button type="button" className="btn" disabled={generating} onClick={() => run(1)} title="Generate exactly one token">Step</button>
        <Info term="step" />
        <button type="button" className="btn" disabled={!generating} onClick={() => api.post("/stop")}>Stop</button>
      </div>
      <div className="row faint">
        {generating ? <><Skeleton kind="inline" /> generating…</> : speed || "Step adds one token so you can inspect every tab in between."}
      </div>
      {state.compose.mode === "chat" && (
        <div className="row" style={{ flexWrap: "nowrap" }}>
          <input className="input" style={{ flex: 1 }} placeholder="Reply as the user…" value={reply} onChange={(e) => setReply(e.target.value)} aria-label="Reply as user"
            onKeyDown={async (e) => {
              if (e.key === "Enter" && reply.trim()) {
                const pre = endsWithAssistant ? "\n" : "<|im_end|>\n";
                await act("/context", { op: "append_text", text: `${pre}<|im_start|>user\n${reply}<|im_end|>\n<|im_start|>assistant\n` });
                setReply("");
              }
            }} />
          <span className="faint">↵ appends, keeps cache</span>
        </div>
      )}
    </div>
  );
}

function SelectedToken() {
  const state = useLab((s) => s.state)!;
  const selPos = useLab((s) => s.selPos);
  const act = useLab((s) => s.act);
  const [ins, setIns] = useState("");
  const [posv, setPosv] = useState<string>("");
  const [replacing, setReplacing] = useState(false);
  if (selPos === null || !state.tokens[selPos]) return null;
  const t = state.tokens[selPos];
  return (
    <div className="side-section">
      <h4><span className="title-with-info">Selected token #{t.i} <Info term="token" /></span><span className="pill">{t.src}</span></h4>
      <div className="row" style={{ alignItems: "baseline" }}>
        <span className="chip-tok" style={{ fontSize: 15 }}>{tokDisplay(t.text)}</span>
        <span className="faint num">id {t.id} <Info term="token_id" /> · piece {JSON.stringify(t.piece)} · position {t.pos} <Info term="position" />{t.custom_pos ? " (custom)" : ""}</span>
      </div>
      <div className="row small" style={{ gap: 12 }}>
        <span>surprisal <Info term="surprisal" /> <b className="num">{t.surprisal != null ? `${fmt(t.surprisal, 2)} bits` : "–"}</b></span>
        <span>rank <Info term="rank" /> <b className="num">{t.rank ?? "–"}</b></span>
        {t.pred && <span>model expects next: <span className="chip-tok">{tokDisplay(t.pred.text)}</span> {pct(t.pred.p)}</span>}
      </div>
      <div className="row" style={{ gap: 6 }}>
        {t.cached ? <span className={`pill ${t.stale ? "warn" : "ok"}`}>{t.stale ? "cache stale" : "in KV cache"}</span> : <span className="pill">not cached yet</span>}
        {t.hidden && <span className="pill danger">hidden from attention</span>}
      </div>
      <div className="row" style={{ gap: 6 }}>
        <button type="button" className="btn sm" onClick={() => setReplacing(!replacing)}>Replace…</button>
        <button type="button" className="btn sm" onClick={() => act("/context", { op: "hide", indices: [t.i], hidden: !t.hidden })}>{t.hidden ? "Unhide" : "Hide"}</button>
        <Info term="hide_token" />
        <button type="button" className="btn sm" onClick={() => act("/context", { op: "delete", start: t.i })}>Delete</button>
        <button type="button" className="btn sm" onClick={() => act("/branch/fork", { at: t.i })} title="New branch containing everything before this token">Fork before</button>
        <Info term="fork" />
        <button type="button" className="btn sm" onClick={() => act("/context", { op: "truncate", at: t.i + 1 })}>Cut after</button>
      </div>
      {replacing && <TokenPicker onPick={(id) => { act("/context", { op: "replace", index: t.i, id }); setReplacing(false); }} placeholder="replace with… (word or #id)" />}
      <div className="row" style={{ flexWrap: "nowrap" }}>
        <input className="input" style={{ flex: 1 }} placeholder="insert text before this token" value={ins} onChange={(e) => setIns(e.target.value)} aria-label="Insert text"
          onKeyDown={(e) => { if (e.key === "Enter" && ins) { act("/context", { op: "insert", at: t.i, text: ins }); setIns(""); } }} />
        <input className="input num" placeholder="pos" value={posv} onChange={(e) => setPosv(e.target.value)} aria-label="Custom position" style={{ width: 64 }}
          onKeyDown={(e) => { if (e.key === "Enter") act("/context", { op: "set_pos", indices: [t.i], pos: posv === "" ? null : parseFloat(posv) }); }} />
        <Info term="custom_position" />
      </div>
      <span className="faint">Enter to apply. An empty position resets it to the token's index.</span>
    </div>
  );
}

export function ivLabel(iv: Intervention, state: any): string {
  const L = iv.layer === "all" || iv.layer === undefined ? "all layers" : Array.isArray(iv.layer) ? `L${iv.layer.join(",")}` : `L${iv.layer}`;
  const P = !iv.positions || iv.positions === "all" ? "" : iv.positions === "last" ? " · newest token" : ` · pos ${iv.positions.slice(0, 4).join(",")}${iv.positions.length > 4 ? "…" : ""}`;
  switch (iv.type) {
    case "steer": return `steer "${iv.vector}" ×${iv.coef} → ${iv.hook ?? "resid_pre"} ${L}${P}`;
    case "noise": return `noise σ=${iv.std} on ${iv.hook} ${L}${P}`;
    case "head": return `${iv.mode} head ${(iv.heads ?? []).join(",")} ${L}${iv.mode === "scale" ? ` ×${iv.factor}` : ""}${P}`;
    case "attn_temp": return `attention temperature ${iv.temp} ${L}${iv.heads && iv.heads !== "all" ? ` heads ${iv.heads}` : ""}`;
    case "attn_block": return `block attention to pos ${(iv.keys ?? []).join(",")} ${L}${P}`;
    case "attn_force": return `force head ${iv.heads} ${L} to attend pos ${iv.key}`;
    case "component": return `${iv.component} output ×${iv.scale} ${L}${P}`;
    case "neuron": return `neuron ${(iv.neurons ?? []).join(",")} ${iv.mode} ${iv.value} ${L}${P}`;
    case "embed_mix": return `mix embedding of #${iv.token} α=${iv.alpha}${P}`;
    case "logit_bias": return `${iv.ban ? "ban" : `bias ${iv.bias > 0 ? "+" : ""}${iv.bias}`} token "${iv.label ?? "#" + iv.token}"`;
    default: return iv.type;
  }
}

function ActiveEdits() {
  const state = useLab((s) => s.state)!;
  const act = useLab((s) => s.act);
  const setTab = useLab((s) => s.setTab);
  const reduced = useReducedMotion();
  const [leaving, setLeaving] = useState<Record<number, boolean>>({});
  const knobDiff = Object.keys(state.knobs).filter((k) => JSON.stringify(state.knobs[k]) !== JSON.stringify(state.default_knobs[k]));
  const c = state.cache;
  const total = state.interventions.length + knobDiff.length + state.modified_weights.length;

  const removeIntervention = (id: number) => {
    if (reduced) {
      api.del(`/interventions/${id}`).then((s) => useLab.getState().setState(s));
      return;
    }
    setLeaving((prev) => ({ ...prev, [id]: true }));
    window.setTimeout(() => {
      api.del(`/interventions/${id}`).then((s) => {
        setLeaving((prev) => {
          const next = { ...prev };
          delete next[id];
          return next;
        });
        useLab.getState().setState(s);
      });
    }, 180);
  };

  return (
    <div className="side-section">
      <h4>
        <span>Active edits {total ? `(${total})` : ""}</span>
        {total > 0 && <button type="button" className="btn sm" onClick={() => setTab("experiments")}>Compare with / without</button>}
      </h4>
      {total === 0 && <span className="faint">Nothing changed yet: the model is running exactly as trained. Ablations, steering, weight edits and knob changes all show up here, each with its own switch.</span>}
      {state.interventions.map((iv) => (
        <div key={iv.id} className={`edit-chip-wrap${leaving[iv.id] ? " leaving" : ""}`}>
          <div className={`edit-chip${iv.enabled ? "" : " off"}`}>
            <Switch
              checked={iv.enabled}
              label={`Toggle ${ivLabel(iv, state)}`}
              onChange={(checked) => act(`/interventions/${iv.id}`, { enabled: checked })}
            />
            <span className="edit-kind">{iv.type.replace("_", " ")}</span>
            <span className="edit-label" title={ivLabel(iv, state)}>{ivLabel(iv, state)}</span>
            <button type="button" className="btn ghost sm" aria-label="Remove" onClick={() => removeIntervention(iv.id)}>✕</button>
          </div>
        </div>
      ))}
      {knobDiff.length > 0 && (
        <div className="edit-chip-wrap">
          <div className="edit-chip">
            <span className="edit-kind">knobs</span>
            <span className="edit-label">{knobDiff.map((k) => `${k}=${JSON.stringify(state.knobs[k]).slice(0, 24)}`).join(", ")}</span>
            <button type="button" className="btn ghost sm" onClick={() => act("/knobs/reset")}>reset</button>
          </div>
        </div>
      )}
      {state.modified_weights.length > 0 && (
        <div className="edit-chip-wrap">
          <div className="edit-chip">
            <span className="edit-kind">weights</span>
            <span className="edit-label">{state.modified_weights.length} tensor(s) modified</span>
            <button type="button" className="btn ghost sm" onClick={() => act("/weights/edit", { op: "reset_all" })}>reset</button>
          </div>
        </div>
      )}
      {(c.ghost > 0 || c.stale > 0 || c.edited > 0 || c.disabled > 0) && (
        <div className="row small" style={{ gap: 6 }}>
          <span className="faint">KV cache:</span>
          {c.ghost > 0 && <span className="pill ghost">{c.ghost} ghost <Info term="ghost_slot" /></span>}
          {c.stale > 0 && <span className="pill warn">{c.stale} stale <Info term="stale_slot" /></span>}
          {c.edited > 0 && <span className="pill accent">{c.edited} edited</span>}
          {c.disabled > 0 && <span className="pill">{c.disabled} masked</span>}
        </div>
      )}
      {state.interventions.length > 1 && <button type="button" className="btn sm ghost" onClick={() => act("/interventions_clear")}>Remove all interventions</button>}
    </div>
  );
}

function Branches() {
  const state = useLab((s) => s.state)!;
  const act = useLab((s) => s.act);
  if (state.branches.length < 2) return null;
  const depth = (b: any): number => (b.parent ? 1 + depth(state.branches.find((x) => x.id === b.parent) ?? { parent: null }) : 0);
  return (
    <div className="side-section">
      <h4><span className="title-with-info">Branches <Info term="branch" /></span></h4>
      {state.branches.map((b) => (
        <div key={b.id} className="row" style={{ paddingLeft: depth(b) * 14, flexWrap: "nowrap" }}>
          <button type="button" className={`btn sm ${b.current ? "primary" : ""}`} onClick={() => act("/branch/checkout", { id: b.id })}>{b.name}</button>
          <span className="faint" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", minWidth: 0 }} title={b.tail}>
            {b.fork_at !== null ? `@${b.fork_at} ` : ""}…{b.tail.slice(-50).replace(/\n/g, "↵")}
          </span>
          {!b.current && <button type="button" className="btn ghost sm" aria-label="Delete branch" onClick={() => act("/branch/delete", { id: b.id })}>✕</button>}
        </div>
      ))}
    </div>
  );
}

export function ContextPanel({ onCollapse }: { onCollapse?: () => void }) {
  const state = useLab((s) => s.state);
  if (!state) return <div className="side-section faint">Connecting to the backend…</div>;
  return (
    <>
      <Compose onCollapse={onCollapse} />
      <div className="side-section">
        <h4>
          <span className="title-with-info">Context · {state.tokens.length} tokens <Info term="context" /></span>
          <span className="faint" style={{ textTransform: "none", letterSpacing: 0 }}>
            cache {state.cache.slots} slots <Info term="kv_cache" />
          </span>
        </h4>
        <TokenStrip />
      </div>
      <GenerateControls />
      <SelectedToken />
      <ActiveEdits />
      <Branches />
    </>
  );
}
