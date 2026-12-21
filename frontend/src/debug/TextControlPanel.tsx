import React, { useEffect, useMemo, useState } from "react";
import { useLab } from "../store";
import * as ctl from "./controller";

type AnyObj = Record<string, any>;

const OPS = [
  { id: "edit_span", label: "Edit span" },
  { id: "edit_template", label: "Edit template" },
  { id: "edit_role", label: "Edit role" },
  { id: "set_special_policy", label: "Special policy" },
  { id: "merge_override", label: "Merge override" },
  { id: "force_id", label: "Force token id" },
  { id: "set_position", label: "Set position" },
  { id: "remove_token_override", label: "Remove token override" },
];

function showEsc(s: any): string {
  if (s == null) return "";
  return String(s).replace(/\\/g, "\\\\").replace(/\n/g, "\\n").replace(/\t/g, "\\t").replace(/\r/g, "\\r");
}
function parseEsc(s: string): string {
  return s.replace(/\\n/g, "\n").replace(/\\t/g, "\t").replace(/\\r/g, "\r").replace(/\\\\/g, "\\");
}

export function TextControlPanel() {
  const debug = useLab((s) => s.debug);
  const setDebug = useLab((s) => s.setDebug);
  const snap = debug.snapshot;
  const text = debug.text;
  const ws = (snap?.text ?? text.workspace) as AnyObj | null;
  const prompt = snap?.run?.prompt;
  const compose = (ws?.compose ?? prompt?.compose ?? {}) as AnyObj;
  const [op, setOp] = useState("edit_span");
  const [source, setSource] = useState("raw");
  const [start, setStart] = useState("0");
  const [end, setEnd] = useState("0");
  const [replacement, setReplacement] = useState("");
  const [tmpl, setTmpl] = useState<AnyObj>({});
  const [messageIndex, setMessageIndex] = useState("0");
  const [role, setRole] = useState("user");
  const [policy, setPolicy] = useState("installed");
  const [pairLeft, setPairLeft] = useState("");
  const [pairRight, setPairRight] = useState("");
  const [overrideOp, setOverrideOp] = useState("disable");
  const [overrideRank, setOverrideRank] = useState("0");
  const [tokenIndex, setTokenIndex] = useState("0");
  const [forcedId, setForcedId] = useState("0");
  const [position, setPosition] = useState("");
  const [removeKind, setRemoveKind] = useState("force_id");
  const [chunkIdx, setChunkIdx] = useState(0);
  const [stepChoice, setStepChoice] = useState<Record<number, number>>({});

  const wsRev = ws?.revision ?? 0;
  const snapKey = snap ? `${snap.control_id}:${snap.revision}:${snap.cursor}` : "";
  const preview: AnyObj | null = text.preview;
  const insp: AnyObj | null = (preview?.candidate as AnyObj) || (text.lastResult?.inspection as AnyObj) || null;
  const baseline: AnyObj | null = (preview?.baseline as AnyObj) || null;
  const tracks: AnyObj | null = insp?.tracks || null;

  useEffect(() => {
    const t = compose.template || prompt?.rendered?.used_template || {};
    setTmpl({
      start: showEsc(t.start ?? ""),
      end: showEsc(t.end ?? ""),
      after_role: showEsc(t.after_role ?? ""),
      after_end: showEsc(t.after_end ?? ""),
      default_system: t.default_system ?? "",
      generation_prompt: !!t.generation_prompt,
      reset: false,
    });
    setPolicy(ws?.special_policy ?? "installed");
    setChunkIdx(0);
    setStepChoice({});
  }, [wsRev, snapKey]);

  useEffect(() => {
    if (compose.mode === "raw") setSource("raw");
    else {
      setSource((prev) => (prev === "raw" || !prev ? "message:0" : prev));
    }
  }, [compose.mode, snapKey]);

  const sourceOptions = useMemo<{ value: string; label: string; length: number }[]>(() => {
    if (compose.mode === "raw") return [{ value: "raw", label: "raw", length: String(compose.raw ?? "").length }];
    return (compose.messages || []).map((m: AnyObj, i: number) => ({
      value: `message:${i}`,
      label: `message:${i} · ${m.role}`,
      length: String(m.content ?? "").length,
    }));
  }, [compose.mode, compose.raw, compose.messages]);

  const mergeChunks: AnyObj[] = tracks?.merges?.chunks || baseline?.tracks?.merges?.chunks || [];
  const safeChunk = mergeChunks.length ? Math.max(0, Math.min(mergeChunks.length - 1, chunkIdx)) : 0;
  const chunk = mergeChunks[safeChunk];
  const steps: AnyObj[] = chunk?.steps || [];
  const finalStep = Math.max(0, (chunk?.n_merges_applied ?? 0));
  const stepIdx = Math.max(0, Math.min(finalStep, stepChoice[safeChunk] ?? finalStep));
  const step = steps[stepIdx];

  if (!snap) return null;

  function buildParams(): { op: string; params: AnyObj } | { error: string } {
    if (op === "edit_span") {
      const s = Number(start);
      const e = Number(end);
      if (!Number.isInteger(s) || !Number.isInteger(e) || s < 0 || e < s) return { error: "start/end must be integers with 0 <= start <= end" };
      return { op, params: { source, start: s, end: e, text: replacement } };
    }
    if (op === "edit_template") {
      if (tmpl.reset) return { op, params: { template: { reset: true } } };
      return {
        op,
        params: {
          template: {
            start: parseEsc(String(tmpl.start ?? "")),
            end: parseEsc(String(tmpl.end ?? "")),
            after_role: parseEsc(String(tmpl.after_role ?? "")),
            after_end: parseEsc(String(tmpl.after_end ?? "")),
            default_system: String(tmpl.default_system ?? ""),
            generation_prompt: !!tmpl.generation_prompt,
          },
        },
      };
    }
    if (op === "edit_role") {
      const idx = Number(messageIndex);
      if (!Number.isInteger(idx) || idx < 0) return { error: "message_index must be a non-negative integer" };
      return { op, params: { message_index: idx, role } };
    }
    if (op === "set_special_policy") return { op, params: { policy } };
    if (op === "merge_override") {
      if (!pairLeft || !pairRight) return { error: "merge override requires both pair strings" };
      const pair = [pairLeft, pairRight];
      if (overrideOp === "remove") return { op, params: { override: { pair, op: "remove" } } };
      if (overrideOp === "disable") return { op, params: { override: { pair, op: "disable" } } };
      const rank = Number(overrideRank);
      if (!Number.isInteger(rank)) return { error: "rank must be an integer" };
      return { op, params: { override: { pair, op: overrideOp, rank } } };
    }
    if (op === "force_id") {
      const idx = Number(tokenIndex);
      const id = Number(forcedId);
      if (!Number.isInteger(idx) || idx < 0) return { error: "token_index must be a non-negative integer" };
      if (!Number.isInteger(id)) return { error: "forced id must be an integer" };
      return { op, params: { token_index: idx, id } };
    }
    if (op === "set_position") {
      const idx = Number(tokenIndex);
      if (!Number.isInteger(idx) || idx < 0) return { error: "token_index must be a non-negative integer" };
      const pos = position.trim() === "" ? null : Number(position);
      if (pos !== null && !Number.isFinite(pos)) return { error: "position must be finite or blank" };
      return { op, params: { token_index: idx, position: pos } };
    }
    if (op === "remove_token_override") {
      const idx = Number(tokenIndex);
      if (!Number.isInteger(idx) || idx < 0) return { error: "token_index must be a non-negative integer" };
      return { op, params: { token_index: idx, kind: removeKind } };
    }
    return { error: "unknown op" };
  }

  async function doPreview() {
    const built = buildParams();
    if ("error" in built) {
      ctl.clearControlTextState({ previewError: built.error, preview: null });
      return;
    }
    await ctl.previewControlText(built.op, built.params);
  }

  async function doApply() {
    const built = buildParams();
    if ("error" in built) return;
    await ctl.applyControlText(built.op, built.params);
  }

  async function quick(opName: string) {
    await ctl.applyControlText(opName, {});
  }

  return (
    <section className="card dbg-card" aria-label="Text sandbox" data-control-text-panel>
      <div className="card-head">
        <h3>
          Text tracks &amp; reversible sandbox
          <span className="pill accent">isolated workspace</span>
          <span className="pill">workspace rev {ws?.revision ?? 0}</span>
          {ws?.special_policy && <span className="pill ghost">{ws.special_policy}</span>}
        </h3>
        <span className="faint">Bound to control rev {snap.revision} · cursor {snap.cursor} · branch {snap.branch}; parent run and installed tokenizer assets untouched.</span>
      </div>
      <p className="faint">
        Preview and apply span/template/role/special-policy/merge-override/forced-id/position edits against the pinned prompt structure
        (<code>run.prompt.rendered/encoding/source_units</code> remains the submitted prompt). Mutations are idempotent commands; lost responses
        can be retried from Pending commands with the same command id.
      </p>
      <div className="row">
        <label className="dbg-inline-label">
          <span className="faint">Operation</span>
          <select className="input dbg-select" aria-label="Control text operation" value={op} onChange={(e) => setOp(e.target.value)}>
            {OPS.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
          </select>
        </label>
        {op === "edit_span" && (
          <>
            <label className="dbg-inline-label">
              <span className="faint">Source identity</span>
              <select className="input dbg-select" aria-label="Control span source" value={source} onChange={(e) => { setSource(e.target.value); setEnd(String(sourceOptions.find((o: { value: string; length: number }) => o.value === e.target.value)?.length ?? 0)); setStart("0"); }}>
                {sourceOptions.map((o: { value: string; label: string; length: number }) => <option key={o.value} value={o.value}>{o.label} (len {o.length})</option>)}
              </select>
            </label>
            <label className="dbg-inline-label"><span className="faint">start</span><input className="input num" aria-label="Control span start" value={start} onChange={(e) => setStart(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">end</span><input className="input num" aria-label="Control span end" value={end} onChange={(e) => setEnd(e.target.value)} /></label>
            <label className="dbg-inline-label" style={{ flex: 1 }}><span className="faint">replacement</span><input className="input mono" aria-label="Control span replacement" value={replacement} onChange={(e) => setReplacement(e.target.value)} /></label>
          </>
        )}
        {op === "edit_template" && (
          <>
            <label className="dbg-inline-label"><span className="faint">start</span><input className="input mono" aria-label="Control template start" value={tmpl.start ?? ""} onChange={(e) => setTmpl({ ...tmpl, start: e.target.value })} /></label>
            <label className="dbg-inline-label"><span className="faint">end</span><input className="input mono" aria-label="Control template end" value={tmpl.end ?? ""} onChange={(e) => setTmpl({ ...tmpl, end: e.target.value })} /></label>
            <label className="dbg-inline-label"><span className="faint">after_role</span><input className="input mono" aria-label="Control template after role" value={tmpl.after_role ?? ""} onChange={(e) => setTmpl({ ...tmpl, after_role: e.target.value })} /></label>
            <label className="dbg-inline-label"><span className="faint">after_end</span><input className="input mono" aria-label="Control template after end" value={tmpl.after_end ?? ""} onChange={(e) => setTmpl({ ...tmpl, after_end: e.target.value })} /></label>
            <label className="dbg-inline-label" style={{ flex: 1 }}><span className="faint">default_system</span><input className="input" aria-label="Control template system" value={tmpl.default_system ?? ""} onChange={(e) => setTmpl({ ...tmpl, default_system: e.target.value })} /></label>
            <label className="check"><input type="checkbox" checked={!!tmpl.generation_prompt} onChange={(e) => setTmpl({ ...tmpl, generation_prompt: e.target.checked })} /><span>generation prompt</span></label>
            <label className="check"><input type="checkbox" checked={!!tmpl.reset} onChange={(e) => setTmpl({ ...tmpl, reset: e.target.checked })} /><span>reset template</span></label>
          </>
        )}
        {op === "edit_role" && (
          <>
            <label className="dbg-inline-label"><span className="faint">message_index</span><input className="input num" aria-label="Control role message index" value={messageIndex} onChange={(e) => setMessageIndex(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">role</span>
              <select className="input dbg-select" aria-label="Control role" value={role} onChange={(e) => setRole(e.target.value)}>
                {["system", "user", "assistant"].map((r) => <option key={r} value={r}>{r}</option>)}
              </select>
            </label>
          </>
        )}
        {op === "set_special_policy" && (
          <label className="dbg-inline-label"><span className="faint">special policy</span>
            <select className="input dbg-select" aria-label="Control special policy" value={policy} onChange={(e) => setPolicy(e.target.value)}>
              <option value="installed">installed</option>
              <option value="literal">literal (reconstructed BPE)</option>
            </select>
          </label>
        )}
        {op === "merge_override" && (
          <>
            <label className="dbg-inline-label"><span className="faint">left piece</span><input className="input mono" aria-label="Control merge left" value={pairLeft} onChange={(e) => setPairLeft(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">right piece</span><input className="input mono" aria-label="Control merge right" value={pairRight} onChange={(e) => setPairRight(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">mode</span>
              <select className="input dbg-select" aria-label="Control merge mode" value={overrideOp} onChange={(e) => setOverrideOp(e.target.value)}>
                <option value="disable">disable</option>
                <option value="set_rank">set rank</option>
                <option value="add">add (must exist in vocab)</option>
                <option value="remove">remove</option>
              </select>
            </label>
            {(overrideOp === "set_rank" || overrideOp === "add") && (
              <label className="dbg-inline-label"><span className="faint">rank</span><input className="input num" aria-label="Control merge rank" value={overrideRank} onChange={(e) => setOverrideRank(e.target.value)} /></label>
            )}
          </>
        )}
        {op === "force_id" && (
          <>
            <label className="dbg-inline-label"><span className="faint">token_index</span><input className="input num" aria-label="Control force index" value={tokenIndex} onChange={(e) => setTokenIndex(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">id</span><input className="input num" aria-label="Control force id" value={forcedId} onChange={(e) => setForcedId(e.target.value)} /></label>
          </>
        )}
        {op === "set_position" && (
          <>
            <label className="dbg-inline-label"><span className="faint">token_index</span><input className="input num" aria-label="Control position index" value={tokenIndex} onChange={(e) => setTokenIndex(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">position</span><input className="input mono" aria-label="Control position value" value={position} onChange={(e) => setPosition(e.target.value)} /></label>
          </>
        )}
        {op === "remove_token_override" && (
          <>
            <label className="dbg-inline-label"><span className="faint">token_index</span><input className="input num" aria-label="Control remove override index" value={tokenIndex} onChange={(e) => setTokenIndex(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">kind</span>
              <select className="input dbg-select" aria-label="Control remove override kind" value={removeKind} onChange={(e) => setRemoveKind(e.target.value)}>
                <option value="force_id">force_id</option>
                <option value="set_position">set_position</option>
              </select>
            </label>
          </>
        )}
      </div>
      <div className="row">
        <button type="button" className="btn sm" id="dbg-text-preview" onClick={() => void doPreview()} disabled={text.previewLoading || text.busy || debug.ownershipLost}>
          {text.previewLoading ? "Previewing…" : "Preview"}
        </button>
        <button type="button" className="btn sm primary" id="dbg-text-apply" onClick={() => void doApply()} disabled={text.busy || debug.ownershipLost}>
          {text.busy ? "Working…" : "Apply to sandbox"}
        </button>
        <button type="button" className="btn sm" id="dbg-text-undo" onClick={() => void quick("undo")} disabled={text.busy || !(ws?.undo_count > 0)}>Undo ({ws?.undo_count ?? 0})</button>
        <button type="button" className="btn sm" id="dbg-text-redo" onClick={() => void quick("redo")} disabled={text.busy || !(ws?.redo_count > 0)}>Redo ({ws?.redo_count ?? 0})</button>
        <button type="button" className="btn sm ghost" id="dbg-text-reset" onClick={() => void quick("reset")} disabled={text.busy || (!(ws?.undo_count > 0) && wsRev === 0)}>Reset</button>
        <span className="faint">Isolated from control run; pending commands retry with idempotent command ids.</span>
      </div>
      {text.error && <div className="dbg-error-box" role="alert" data-control-text-error><strong>Text sandbox rejected (atomic)</strong><span>{text.error}</span></div>}
      {text.previewError && <div className="dbg-error-box" role="alert" data-control-text-preview-error><strong>Preview rejected (read-only)</strong><span>{text.previewError}</span></div>}
      {text.notice && <div className="dbg-slice-notice" role="status" data-control-text-notice>{text.notice}</div>}
      {(ws?.merge_overrides?.length ?? 0) > 0 && (
        <div className="row">
          <span className="pill warn">{ws!.merge_overrides.length} sandbox merge override(s)</span>
          {ws!.merge_overrides.map((o: AnyObj, i: number) => <span key={i} className="pill mono">{o.op} {JSON.stringify(o.pair)}{o.rank != null ? ` @${o.rank}` : ""}</span>)}
        </div>
      )}
      {preview && (
        <div className="dbg-slice-notice" data-control-text-preview-result>
          <div className="row">
            <span className="pill accent">bound rev {preview.revision} · {preview.cursor}</span>
            <span className="pill">workspace rev {preview.workspace_revision}</span>
            <span className={`pill ${preview.retokenization?.boundary_changed ? "warn" : "ghost"}`}>boundary {preview.retokenization?.boundary_changed ? "changed" : "unchanged"}</span>
            <span className={`pill ${preview.retokenization?.neighbor_retokenized ? "warn" : "ghost"}`}>neighbor {preview.retokenization?.neighbor_retokenized ? "retokenized" : "unchanged"}</span>
            <span className="pill">Δtokens {preview.cost?.delta_tokens ?? 0} · Δchars {preview.cost?.delta_chars ?? 0} · Δbytes {preview.cost?.delta_utf8_bytes ?? 0}</span>
            {preview.cache?.affected_cache_range && <span className="pill">affected cache {JSON.stringify(preview.cache.affected_cache_range)} · invalidated slots {preview.cache.invalidated_cache_slots}</span>}
            {preview.cache?.session_revision != null && <span className="pill ghost">cache bound session rev {preview.cache.session_revision}</span>}
          </div>
          {!!preview.retokenization?.neighbor_tokens?.length && (
            <div className="faint mono">
              neighbor tokens: {preview.retokenization.neighbor_tokens.slice(0, 6).map((t: AnyObj) => `${t.side} #${t.index} ${JSON.stringify(t.text)} span ${JSON.stringify(t.rendered_span)}`).join(" · ")}
            </div>
          )}
        </div>
      )}
      {!insp && !!prompt?.encoding && (
        <div className="col" style={{ gap: 8 }} data-control-prompt-encoding>
          <div className="row">
            <span className="pill ghost">pinned run.prompt.rendered / encoding / source_units</span>
            <span className="pill">{prompt.encoding.tokens?.length ?? 0} token(s)</span>
            <span className="pill">{prompt.encoding.source_units?.length ?? 0} source unit(s)</span>
            <span className="pill">{prompt.encoding.encoder}</span>
          </div>
          <pre className="tx-text">{prompt.rendered?.rendered_text ?? prompt.encoding.rendered_text}</pre>
          <div className="row">
            {(prompt.encoding.tokens || []).slice(0, 48).map((t: AnyObj, i: number) => (
              <span key={i} className="chip-tok" title={`id ${t.id} piece ${JSON.stringify(t.piece)} char ${JSON.stringify(t.offsets)} source ${t.source_text} ${JSON.stringify(t.source_span)}`}>
                {t.text} <span className="faint">{t.id}</span>
              </span>
            ))}
          </div>
          <div className="faint mono">
            source units: {(prompt.encoding.source_units || []).slice(0, 12).map((u: AnyObj) => `${u.source}#${u.index} ${JSON.stringify(u.text)} → tokens ${u.token_indices.join(",")}`).join(" · ")}
          </div>
          <span className="faint">Use Preview above for full raw/rendered/normalized/pre-tokenized/UTF-8/merge/ID/decoded tracks and retokenization/cost/cache preview.</span>
        </div>
      )}
      {insp && (
        <div className="col" style={{ gap: 8 }}>
          <div className="row">
            <span className="pill">{insp.special_policy} policy</span>
            {insp.matches_installed_encoder === true && <span className="pill ok">matches installed encoder</span>}
            {insp.matches_installed_encoder === false && <span className="pill warn">reconstructed path ≠ installed encoder</span>}
            <span className="pill">{insp.tokens?.length ?? 0} token(s)</span>
            <span className="pill">vocab {insp.profile?.vocab_size} · merges {insp.profile?.merges}</span>
            {insp.tracks?.decoded?.roundtrip_equal != null && <span className={`pill ${insp.tracks.decoded.roundtrip_equal ? "ok" : "warn"}`}>decoded round-trip {insp.tracks.decoded.roundtrip_equal ? "equal" : "differs"}</span>}
            {!!insp.byte_fallback_tokens?.length && <span className="pill warn">byte fallback tokens {insp.byte_fallback_tokens.join(",")}</span>}
          </div>
          <div className="dbg-prompt-block">
            <div className="dbg-subhead"><span>{preview ? "Candidate rendered text (preview)" : "Workspace rendered text"}</span><span className="faint">{insp.tracks?.rendered?.char_length} chars · {insp.tracks?.rendered?.utf8_bytes} UTF-8 bytes</span></div>
            <pre className="tx-text">{insp.rendered_text}</pre>
          </div>
          <div className="row">
            {(insp.tokens || []).slice(0, 60).map((t: AnyObj, i: number) => (
              <span key={`${i}-${t.id}`} className={`chip-tok ${t.forced_id ? "pill accent" : ""}`} title={`#${t.index} id ${t.id} piece ${JSON.stringify(t.piece)} text ${JSON.stringify(t.text)} char ${JSON.stringify(t.offsets)} byte ${JSON.stringify(t.byte_span)} source ${t.source_text} ${JSON.stringify(t.source_span)} rank ${t.merge_rank ?? "—"}`}>
                {t.escaped_text ?? t.text} <span className="faint">{t.id}</span>
              </span>
            ))}
          </div>
          {!!insp.tracks?.rendered?.role_delimiters?.length && (
            <div className="faint mono">
              delimiters: {insp.tracks.rendered.role_delimiters.map((r: AnyObj) => `${r.escaped_text}[${r.role ?? "tpl"}${r.special_id != null ? ` #${r.special_id}` : ""}]`).join(" · ")}
            </div>
          )}
          {!!mergeChunks.length && (
            <div className="dbg-prompt-block">
              <div className="dbg-subhead"><span>Merge scrub (reconstructed)</span><span className="faint">click candidate pairs or scrub steps to inspect ranks / selected merge</span></div>
              <div className="row">
                <select className="input dbg-select" aria-label="Control merge chunk" value={safeChunk} onChange={(e) => setChunkIdx(Number(e.target.value))}>
                  {mergeChunks.map((c: AnyObj, i: number) => <option key={i} value={i}>#{c.chunk_index} {c.atomic_special ? `special #${c.special_id}` : `${c.n_merges_applied} merges`} {JSON.stringify(c.text).slice(0, 30)}</option>)}
                </select>
                {chunk && !chunk.atomic_special && (
                  <input type="range" min={0} max={finalStep} value={stepIdx} aria-label="Control merge scrub step" onChange={(e) => setStepChoice((p) => ({ ...p, [safeChunk]: Number(e.target.value) }))} style={{ flex: 1, accentColor: "var(--accent)" }} />
                )}
                <span className="faint">step {stepIdx}/{finalStep}</span>
              </div>
              {chunk && (
                <div className="row">
                  {(step?.parts || []).map((p: string, i: number) => <span key={i} className="chip-tok" title={`id ${step?.parts_ids?.[i] ?? "?"} rank ${step?.parts_ranks?.[i] ?? "—"}`}>{step?.parts_display?.[i] ?? p} <small className="faint">{step?.parts_ids?.[i] ?? "?"}</small></span>)}
                  {step?.selected_merge && <span className="pill accent">selected {JSON.stringify(step.selected_merge)} rank {step.rank}</span>}
                  {step?.next_selected_merge && <span className="pill ghost">next {JSON.stringify(step.next_selected_merge)} rank {step.next_rank}</span>}
                  {(step?.candidate_pairs || []).slice(0, 8).map((c: AnyObj, i: number) => (
                    <button key={i} type="button" className="btn sm ghost" title={`rank ${c.rank} · result #${c.result_id ?? "?"} · positions ${c.positions?.join(",")}`} onClick={() => { setOp("merge_override"); setPairLeft(c.left); setPairRight(c.right); setOverrideRank(String(c.rank)); }}>
                      {c.left}+{c.right} r{c.rank}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
          {!!insp.tracks?.pretokenized?.chunks?.length && (
            <div className="row">
              <span className="faint">pre-tokenized:</span>
              {insp.tracks.pretokenized.chunks.slice(0, 16).map((c: AnyObj, i: number) => (
                <span key={i} className="chip-tok" title={`mapped ${JSON.stringify(c.mapped_text)} char ${JSON.stringify(c.char_span)} byte ${JSON.stringify(c.byte_span)} tokens ${JSON.stringify(c.token_ids)}`}>
                  {c.escaped_text} <small className="faint">c{c.char_span?.[0]}-{c.char_span?.[1]} b{c.byte_span?.[0]}-{c.byte_span?.[1]}</small>
                </span>
              ))}
              {insp.tracks.pretokenized.chunks.length > 16 && <span className="faint">…</span>}
            </div>
          )}
          <details className="faint">
            <summary>Unavailable internals & reconstructed path labels</summary>
            <ul className="tx-unavailable-list">
              {(insp.unavailable_internals || []).map((u: AnyObj, i: number) => <li key={i}><b>{u.field}</b>: {u.label}</li>)}
            </ul>
          </details>
        </div>
      )}
    </section>
  );
}
