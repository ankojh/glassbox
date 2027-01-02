import { ResetWeightsButton } from "../weights/ResetWeights";
import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { api } from "../api";
import { generate } from "../gen";
import { useLab, type LabState, Token, Intervention, layerName } from "../store";
import { fmt, heatStyle, pct, vis } from "../lib/color";
import { Seg, Skeleton, Switch } from "../components/ui";
import { Info } from "../components/Info";
import { moveChip, tokenName } from "../components/cellMoves";
import { BY_HAND, ownText, withOwnText } from "../lib/ownText";
import { sendText, useDraft, useOwnInput, usePromptWait, type Draft } from "../lib/promptDraft";
import { Fold } from "../shell/Page";
import { openSection } from "../shell/sections";
import { TextSandboxPanel } from "../text/TextSandboxPanel";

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

function YourText({ draft: { c, setC, dirty, apply, discard }, onCollapse }: { draft: Draft; onCollapse?: () => void }) {
  const wait = usePromptWait();
  const { byHand } = useOwnInput();
  const [open, setOpen] = useState(true);
  return (
    <div className="side-section">
      <h2 className="side-title">
        <span className="title-with-info">Your text <Info term="prompt" /></span>
        <span className="row" style={{ gap: 4 }}>
          <button type="button" className="btn ghost sm" aria-expanded={open} aria-controls="your-text"
            aria-label={open ? "Hide your text" : "Show your text"} onClick={() => setOpen(!open)}>{open ? "Hide" : "Show"}</button>
          {onCollapse && (
            <button
              type="button"
              className="btn ghost sm"
              data-panel-toggle
              aria-label="Close Your text"
              title="Close Your text"
              onClick={onCollapse}
            >
              «
            </button>
          )}
        </span>
      </h2>
      <textarea id="your-text" hidden={!open} className="input" rows={3} value={ownText(c)} onChange={(e) => setC(withOwnText(c, e.target.value))}
        aria-label={c.mode === "raw" ? "Raw prompt" : "Your text"} />
      {byHand && <p className="faint">{BY_HAND}</p>}
      {(dirty || byHand) && (
        <div className="row">
          <button type="button" className="btn" disabled={!!wait} onClick={() => void apply()}>Apply prompt</button>
          {dirty && <button type="button" className="btn ghost" onClick={discard}>discard</button>}
          <span className="faint" role="status">{wait}</span>
        </div>
      )}
    </div>
  );
}

function Roles({ draft: { c, setC, dirty, apply } }: { draft: Draft }) {
  const state = useLab((s) => s.state)!;
  const wait = usePromptWait();
  const [reply, setReply] = useState("");
  return (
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
      ) : <p className="faint">Write the raw text in the box at the top of this panel.</p>}
      <div className="row">
        <button type="button" className="btn" disabled={!dirty || !!wait} onClick={() => void apply()}>Apply roles and format</button>
        <span className="faint">Unchanged leading tokens keep their cache (prefix reuse).</span>
      </div>
      {state.compose.mode === "chat" && (
        <div className="row" style={{ flexWrap: "nowrap" }}>
          <input className="input" style={{ flex: 1 }} placeholder="Reply as the user…" value={reply} onChange={(e) => setReply(e.target.value)} aria-label="Reply as user"
            onKeyDown={async (e) => {
              if (e.key === "Enter" && reply.trim()) {
                try {
                  if (await sendText("/context", { op: "reply", text: reply })) setReply((typed) => (typed === reply ? "" : typed));
                } catch { /* The reason shows at the top of the page, and the reply stays here. */ }
              }
            }} />
          <span className="faint" role="status">{wait ?? "↵ appends, keeps cache"}</span>
        </div>
      )}
    </>
  );
}

function colorFor(t: Token, mode: string, attn?: number[] | null): React.CSSProperties {
  if (mode === "surprisal" && t.surprisal !== undefined && t.surprisal !== null) return heatStyle("warm", Math.min(1, t.surprisal / 14));
  if (mode === "entropy" && t.entropy !== undefined) return heatStyle("seq", Math.min(1, t.entropy / 8));
  if (mode === "cache") return t.cached ? (t.stale ? { background: "var(--warn-soft)" } : { background: "var(--ok-soft)" }) : { background: "var(--surface-2)" };
  if (mode === "attention" && attn) return heatStyle("seq", Math.min(1, Math.sqrt(attn[t.i] ?? 0)));
  return {};
}

const COLOUR_SAYS: Record<string, string> = {
  surprisal: "how unexpected each token was",
  entropy: "how unsure the model was before it",
  cache: "green cached · amber stale · grey pending",
};
const COLOUR_TERM: Record<string, string> = { surprisal: "surprisal", entropy: "entropy", cache: "kv_cache", attention: "attention" };

function ColourChoice() {
  const state = useLab((s) => s.state)!;
  const colorBy = useLab((s) => s.colorBy);
  const set = useLab((s) => s.set);
  return (
    <>
      <div className="row">
        <select className="input" value={colorBy} onChange={(e) => set({ colorBy: e.target.value as any })} aria-label="Colour tokens by">
          <option value="none">plain</option>
          <option value="surprisal">colour: surprisal</option>
          <option value="entropy">colour: uncertainty (entropy)</option>
          <option value="cache">colour: KV cache status</option>
          <option value="attention">colour: attention from selected</option>
        </select>
        {COLOUR_TERM[colorBy] && <Info term={COLOUR_TERM[colorBy]} />}
      </div>
      <p className="faint">The model has saved {state.cache.slots} tokens so it need not redo them (KV cache: {state.cache.slots} slots) <Info term="kv_cache" /></p>
    </>
  );
}

function TokenStrip({ onPick }: { onPick: () => void }) {
  const state = useLab((s) => s.state)!;
  const selPos = useLab((s) => s.selPos);
  const colorBy = useLab((s) => s.colorBy);
  const set = useLab((s) => s.set);
  const selLayer = useLab((s) => s.selLayer);
  const selHead = useLab((s) => s.selHead);
  const rev = useLab((s) => s.rev);
  const generating = useLab((s) => s.generating);
  const [attn, setAttn] = useState<number[] | null>(null);
  // One Tab stop for all tokens, as in CellGrid: the arrow keys move, and Enter chooses.
  const strip = useRef<HTMLDivElement>(null), focused = useRef(false);
  const [place, setPlace] = useState(selPos ?? 0);
  const at = Math.max(0, Math.min(place, state.tokens.length - 1));
  const chips = () => [...strip.current!.querySelectorAll<HTMLElement>("button.tk")];
  useEffect(() => {
    if (selPos !== null && !strip.current?.contains(document.activeElement)) setPlace(selPos);
  }, [selPos]);
  // When the focused token is removed, the focus goes to the nearest one that is left.
  useLayoutEffect(() => {
    if (focused.current && document.activeElement === document.body) chips()[at]?.focus();
  }, [state.tokens]);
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
    <div className="col" style={{ gap: 8, position:"relative" }}>
      <div ref={strip} role="group" aria-label="Tokens. Arrow keys move, Enter chooses." className="tokens" style={{ maxHeight: 340, overflowY: "auto", padding: 4 }}
        onFocus={(e) => { focused.current = true; setPlace(chips().indexOf(e.target as HTMLElement)); }}
        // The browser also reports this when a token is removed. Then nothing else has the focus yet.
        onBlur={(e) => { if (e.relatedTarget || (e.target as HTMLElement).isConnected) focused.current = false; }}
        onKeyDown={(e) => {
          if (e.altKey || e.shiftKey) return;
          const all = chips(), to = moveChip(all.indexOf(e.target as HTMLElement), e.key, e.ctrlKey || e.metaKey, all.map((c) => ({ left: c.offsetLeft, top: c.offsetTop, width: c.offsetWidth })));
          if (to === null) return;
          e.preventDefault();
          all[to].focus();
        }}>
        {state.tokens.map((t) => {
          const special = t.piece.startsWith("<|") || t.piece.startsWith("<");
          const cls = [
            "tk",
            selPos === t.i ? "sel" : "",
            t.src === "gen" ? "gen" : "",
            t.hidden ? "hidden" : "",
            t.stale ? "stale" : "",
            !t.cached ? "uncached" : "",
            special && t.text.startsWith("<") ? "special" : "",
          ].filter(Boolean).join(" ");
          return (
            <React.Fragment key={t.uid}>
              <button type="button" className={cls} style={colorFor(t, colorBy, attn)} tabIndex={t.i === at ? 0 : -1}
                aria-pressed={selPos === t.i} aria-label={`${tokenName(t.text) || t.piece}, token ${t.i + 1}${t.hidden ? ", hidden" : ""}`}
                onClick={() => { set({ selPos: t.i, pickedToken: true }); onPick(); }}
                title={`#${t.i + 1} · id ${t.id} · pos ${t.pos}${t.surprisal != null ? ` · ${fmt(t.surprisal, 1)} bits` : ""}`}>
                {tokDisplay(t.text)}
              </button>
              {t.text.includes("\n") && <span className="nl" />}
            </React.Fragment>
          );
        })}
        {state.tokens.length === 0 && <span className="faint">No text yet. Write some above and press Generate.</span>}
      </div>
      {colorBy !== "none" && (
        <span className="faint">
          Colour: {COLOUR_SAYS[colorBy] ?? `attention from the selected token, ${layerName(selLayer, state)} head ${selHead}`}
        </span>
      )}
    </div>
  );
}

function GenerateControls({ draft }: { draft: Draft }) {
  const generating = useLab((s) => s.generating);
  const wait = usePromptWait();
  const info = useLab((s) => s.info);
  const cross = !!info?.arch?.cross?.enabled;
  const crossMode = info?.arch?.cross?.arch_mode;
  const stateSpace = !!info?.arch?.state?.enabled;
  const stateMode = info?.arch?.state?.arch_mode;
  const [n, setN] = useState(40);
  const [speed, setSpeed] = useState<string>("");

  const run = async (count: number) => {
    // Words typed above are what the reader means to continue.
    if (draft.dirty && !(await draft.apply())) return;
    const r = await generate(count, count > 1);
    const limit = Number(info?.arch?.effective_context_limit ?? info?.arch?.max_position_embeddings ?? 0);
    if (r.reason === "context_limit") {
      const lim = limit > 0 ? ` (${limit.toLocaleString()} tokens at most)` : "";
      setSpeed(
        r.count > 0
          ? `${r.count} tokens · ${(r.count / r.seconds).toFixed(1)} tok/s · stopped because the text is full${lim}`
          : `The text is full${lim}. Shorten it or delete a token to keep going.`,
      );
    } else if (r.count) {
      setSpeed(`${r.count} tokens · ${(r.count / r.seconds).toFixed(1)} tok/s`);
    }
  };

  if (stateSpace) {
    return (
      <div className="side-section" data-testid="context-generate-disabled">
        <div className="row">
          <button type="button" className="btn primary" disabled data-testid="context-generate-btn-disabled">Generate</button>
          <button type="button" className="btn" disabled data-testid="context-step-btn-disabled">Step</button>
          <span className="pill warn">{stateMode === "hybrid" ? "hybrid state-space: use workbench" : "pure SSM: use workbench"}</span>
        </div>
        <p className="faint small" style={{ marginTop: 6 }}>
          These buttons are made for ordinary text models. Run this one in the state-space workbench, which you find in Model builder, Overview, Surgery and Debug.
        </p>
      </div>
    );
  }
  if (cross) {
    return (
      <div className="side-section" data-testid="context-generate-disabled">
        <div className="row">
          <button type="button" className="btn primary" disabled data-testid="context-generate-btn-disabled">Generate</button>
          <button type="button" className="btn" disabled data-testid="context-step-btn-disabled">Step</button>
          <span className="pill warn">{crossMode === "encoder" ? "encoder-only: causal generation disabled" : "encoder-decoder: use workbench"}</span>
        </div>
        <p className="faint small" style={{ marginTop: 6 }}>
          {crossMode === "encoder"
            ? "This model is an encoder. It reads the whole text at once and fills in hidden (masked) tokens, so it cannot write a next token."
            : "This model needs a source text before it can write. Run it in the encoder and cross-attention workbench, which you find in Model builder, Overview, Surgery and Debug."}
        </p>
      </div>
    );
  }
  return (
    <div className="side-section">
      <div className="row">
        <button type="button" className="btn primary" disabled={!!wait} onClick={() => run(n)}>Generate</button>
        <Info term="generate" />
        <button type="button" className="btn" disabled={!!wait} onClick={() => run(1)} title="Generate exactly one token">Step</button>
        <Info term="step" />
        <button type="button" className="btn" disabled={!generating} onClick={() => api.post("/stop")}>Stop</button>
      </div>
      <div className="row faint">
        <span>Generate writes up to</span>
        <input className="input num" type="number" min={1} max={512} value={n} onChange={(e) => setN(parseInt(e.target.value) || 1)} aria-label="Tokens to generate" style={{ width: 64 }} />
        <span>tokens.</span>
      </div>
      <div className="row faint">
        {generating ? <><Skeleton kind="inline" /> generating…</> : speed || "Step adds one token, so you can look at any page in between."}
      </div>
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
  if (selPos === null || !state.tokens[selPos]) return <p className="faint">Choose a token above first.</p>;
  const t = state.tokens[selPos];
  return (
    <>
      <h3 className="side-title"><span className="title-with-info">Selected token #{t.i + 1} <Info term="token" /></span><span className="pill">{t.src}</span></h3>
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
    </>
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

/** What makes the model run differently from how it was trained. */
function editsOf(state: LabState) {
  const knobDiff = Object.keys(state.knobs).filter((k) => JSON.stringify(state.knobs[k]) !== JSON.stringify(state.default_knobs[k]));
  const { ghost, stale, edited, disabled } = state.cache;
  return { knobDiff, total: state.interventions.length + knobDiff.length + state.modified_weights.length, cache: ghost + stale + edited + disabled };
}

function ActiveEdits() {
  const state = useLab((s) => s.state)!;
  const act = useLab((s) => s.act);
  const { knobDiff, total } = editsOf(state);
  const c = state.cache;

  const removeIntervention = (id: number) => {
    api.del(`/interventions/${id}`).then((s) => useLab.getState().setState(s));
  };

  return (
    <>
      <h3 id="active-edits" tabIndex={-1} className="side-title">
        <span>Active edits {total ? `(${total})` : ""}</span>
        {total > 0 && <button type="button" className="btn sm" onClick={() => openSection("compare")}>Compare with / without</button>}
      </h3>
      {total === 0 && <span className="faint">Nothing changed yet: the model is running exactly as trained. Ablations, steering, weight edits and knob changes all show up here, each with its own switch.</span>}
      {state.interventions.map((iv) => (
        <div key={iv.id} className="edit-chip-wrap">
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
            <span className="edit-label" title={state.modified_weights.join(", ")}>{state.modified_weights.length} changed</span>
            <ResetWeightsButton small />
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
    </>
  );
}

function Branches() {
  const state = useLab((s) => s.state)!;
  const act = useLab((s) => s.act);
  if (state.branches.length < 2) return null;
  const depth = (b: any): number => (b.parent ? 1 + depth(state.branches.find((x) => x.id === b.parent) ?? { parent: null }) : 0);
  return (
    <div className="side-section">
      <h2 className="side-title"><span className="title-with-info">Branches <Info term="branch" /></span></h2>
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

/** The Prompt panel, beside every page: your text, Generate, and the tokens. Everything else is in folds. */
export function ContextPanel({ onCollapse }: { onCollapse?: () => void }) {
  const state = useLab((s) => s.state);
  if (!state) return <div className="side-section faint">Your text appears here once the model is ready.</div>;
  return <Panel state={state} onCollapse={onCollapse} />;
}

function Panel({ state, onCollapse }: { state: LabState; onCollapse?: () => void }) {
  const draft = useDraft();
  const selPos = useLab((s) => s.selPos);
  // A token that was clicked shows what can be done with it.
  const [picked, setPicked] = useState(false);
  const { total, cache } = editsOf(state);
  const chosen = selPos === null ? undefined : state.tokens[selPos];
  return (
    <>
      <YourText draft={draft} onCollapse={onCollapse} />
      <GenerateControls draft={draft} />
      <div className="side-section">
        <h2 className="side-title"><span className="title-with-info">Tokens · {state.tokens.length} <Info term="context" /></span></h2>
        <TokenStrip onPick={() => { setPicked(false); window.setTimeout(() => setPicked(true), 0); }} />
      </div>
      <div className="side-folds">
        <Fold title="Look at one token or change it" hint={chosen ? `#${chosen.i + 1} “${tokDisplay(chosen.text)}”` : undefined} openWhen={picked}><SelectedToken /></Fold>
        <Fold title="Changes to the model" hint={total ? `Active edits (${total})` : "Active edits: none"} openWhen={total + cache > 0}><ActiveEdits /></Fold>
        <Fold title="Roles, chat format and raw text" hint="chat template"><Roles draft={draft} /></Fold>
        <Fold title="Colour the tokens" hint="surprise, uncertainty, cache, attention"><ColourChoice /></Fold>
        <Fold title="Follow your text step by step" hint="text sandbox: raw → bytes → merges → IDs → decoded"><TextSandboxPanel compact /></Fold>
      </div>
      <Branches />
    </>
  );
}
