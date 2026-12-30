import React, { useEffect, useMemo, useState } from "react";
import { useTextSandbox } from "./useTextSandbox";

type AnyObj = Record<string, any>;
const tokDisplay = (t: any) => String(t ?? "").replace(/\n/g, "↵") || "∅";

const OPS: { id: string; label: string; help: string }[] = [
  { id: "edit_span", label: "Edit span", help: "Replace a source-local span in raw text or message:<i> (duplicate text in another message stays untouched)." },
  { id: "edit_template", label: "Edit template", help: "Change chat template delimiters/default system/generation prompt or reset template." },
  { id: "edit_role", label: "Edit role", help: "Change one message role in chat mode." },
  { id: "set_special_policy", label: "Special policy", help: "installed: installed added/special token recognition; literal: special-looking text is tokenized as ordinary text by reconstructed BPE." },
  { id: "merge_override", label: "Merge override", help: "Reversible sandbox override layered over tokenizer.json merges. Result must already exist in the installed vocabulary." },
  { id: "force_id", label: "Force token ID", help: "Force one encoded token id; ids outside the safe vocabulary/embedding range are rejected before embeddings." },
  { id: "set_position", label: "Set position", help: "Force a finite custom position for one encoded token; blank clears it." },
  { id: "remove_token_override", label: "Remove token override", help: "Remove a forced id/position override for one token index." },
];

function showEsc(s: any): string {
  if (s == null) return "";
  return String(s)
    .replace(/\\/g, "\\\\")
    .replace(/\n/g, "\\n")
    .replace(/\t/g, "\\t")
    .replace(/\r/g, "\\r");
}

function parseEsc(s: string): string {
  return s.replace(/\\n/g, "\n").replace(/\\t/g, "\t").replace(/\\r/g, "\r").replace(/\\\\/g, "\\");
}

function ProvenancePill({ value }: { value: string | null | undefined }) {
  if (!value) return null;
  const cls = value === "installed" ? "ok" : value.startsWith("unavailable") ? "warn" : value === "derived" ? "ghost" : "accent";
  return <span className={`pill ${cls}`} title="data provenance">{value}</span>;
}

function TrackHead({ title, label, provenance, extra }: { title: string; label?: string; provenance?: string; extra?: React.ReactNode }) {
  return (
    <div className="tx-track-head">
      <strong>{title}</strong>
      <ProvenancePill value={provenance} />
      {extra}
      {label && <span className="faint tx-track-label">{label}</span>}
    </div>
  );
}

function TokenChips({ tokens, compact, max = 120 }: { tokens: AnyObj[]; compact?: boolean; max?: number }) {
  if (!tokens?.length) return <span className="faint">(empty)</span>;
  const shown = tokens.slice(0, max);
  return (
    <div className="tx-tok-chips">
      {shown.map((t, i) => (
        <span
          key={`${t.index ?? i}-${t.id}-${i}`}
          className={[
            "tx-tok",
            t.special ? "special" : "",
            t.template ? "template" : "",
            t.forced_id ? "forced" : "",
            t.byte_fallback ? "bytefb" : "",
            t.ambiguous ? "ambig" : "",
          ].filter(Boolean).join(" ")}
          title={[
            `#${t.index ?? i} · id ${t.id}`,
            `piece ${JSON.stringify(t.piece)} · text ${JSON.stringify(t.text)}`,
            `char ${JSON.stringify(t.offsets ?? t.char_span)} · byte ${JSON.stringify(t.byte_span)}`,
            `rendered ${JSON.stringify(t.rendered_span)} · source ${t.source_text ?? t.source ?? "?"} ${JSON.stringify(t.source_span)}`,
            t.special_id ? `special id ${t.special_token_id ?? t.id}` : null,
            t.merge_rank != null ? `merge rank ${t.merge_rank}` : null,
            t.byte_fallback ? `byte fallback: ${(t.byte_fallback_reasons || []).join(", ")}` : null,
            t.forced_id ? `forced id (original ${t.original_id})` : null,
            t.position_override != null ? `forced position ${t.position_override}` : null,
            t.ambiguous ? `ambiguous: ${(t.ambiguous_reasons || []).join(", ")}` : null,
          ].filter(Boolean).join("\n")}
        >
          <span className="tx-tok-text">{t.escaped_text ?? t.display ?? tokDisplay(t.text ?? "")}</span>
          <span className="tx-tok-meta">
            #{t.index ?? i} · {t.id}
            {!compact && t.offsets ? ` · c[${t.offsets[0]},${t.offsets[1]})` : ""}
            {!compact && t.byte_span ? ` · b[${t.byte_span[0]},${t.byte_span[1]})` : ""}
            {t.merge_rank != null ? ` · r${t.merge_rank}` : ""}
            {t.special ? " · special" : ""}
            {t.forced_id ? " · forced" : ""}
            {t.byte_fallback ? " · byteFallback" : ""}
          </span>
        </span>
      ))}
      {tokens.length > shown.length && <span className="faint">… +{tokens.length - shown.length} more token(s)</span>}
    </div>
  );
}

export function TextSandboxPanel({ compact = false }: { compact?: boolean }) {
  const sb = useTextSandbox();
  const d = sb.data;
  const insp = d?.inspection;
  const tracks = insp?.tracks;
  const ws = d?.workspace;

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
  const [selectedToken, setSelectedToken] = useState<number | null>(null);

  const wsRevision = ws?.revision ?? 0;

  // Keep op inputs aligned with the acknowledged workspace revision (including after undo/branch change).
  useEffect(() => {
    if (!ws) return;
    setPolicy(ws.special_policy ?? "installed");
    const t = ws.compose?.template || insp?.rendered?.used_template || {};
    setTmpl({
      start: showEsc(t.start ?? ""),
      end: showEsc(t.end ?? ""),
      after_role: showEsc(t.after_role ?? ""),
      after_end: showEsc(t.after_end ?? ""),
      default_system: t.default_system ?? "",
      generation_prompt: !!t.generation_prompt,
      reset: false,
    });
    setChunkIdx(0);
    setStepChoice({});
    setSelectedToken(null);
  }, [wsRevision, ws?.workspace_id]);

  const sourceOptions = useMemo(() => {
    const opts: { value: string; label: string; length: number }[] = [];
    if (!insp) return opts;
    if (insp.mode === "raw") {
      opts.push({ value: "raw", label: "raw (source raw)", length: String(insp.compose?.raw ?? "").length });
    } else {
      const segs = (insp.source_segments || []).filter((s: AnyObj) => !s.template && s.source && String(s.source).startsWith("message:"));
      const seen = new Set<string>();
      for (const s of segs) {
        if (seen.has(s.source)) continue;
        seen.add(s.source);
        opts.push({ value: s.source, label: `${s.source} · role ${s.role ?? "?"} · identity ${s.source}`, length: String(s.text ?? "").length });
      }
    }
    return opts;
  }, [insp?.mode, insp?.source_segments, insp?.compose?.raw]);

  useEffect(() => {
    if (sourceOptions.length && !sourceOptions.some((o) => o.value === source)) setSource(sourceOptions[0].value);
    if (sourceOptions.length && (start === "0" && end === "0") && op === "edit_span") {
      const len = sourceOptions.find((o) => o.value === source)?.length ?? 0;
      setEnd(String(len));
    }
  }, [sourceOptions, source, op]);

  const mergeChunks: AnyObj[] = tracks?.merges?.chunks || [];
  const safeChunkIdx = mergeChunks.length ? Math.max(0, Math.min(mergeChunks.length - 1, chunkIdx)) : 0;
  const chunk = mergeChunks[safeChunkIdx];
  const steps: AnyObj[] = chunk?.steps || [];
  const finalStep = Math.max(0, (chunk?.n_merges_applied ?? 0));
  const stepIdx = Math.max(0, Math.min(finalStep, stepChoice[safeChunkIdx] ?? finalStep));
  const step = steps[stepIdx];
  const wasScrubbed = steps.length > 0 && stepIdx < finalStep;

  function buildParams(): { op: string; params: AnyObj } | { error: string } {
    if (op === "edit_span") {
      const s = Number(start);
      const e = Number(end);
      if (!Number.isInteger(s) || !Number.isInteger(e) || s < 0 || e < s) return { error: "start/end must be integers with 0 <= start <= end" };
      return { op, params: { source, start: s, end: e, text: replacement } };
    }
    if (op === "edit_template") {
      const template: AnyObj = {
        start: parseEsc(String(tmpl.start ?? "")),
        end: parseEsc(String(tmpl.end ?? "")),
        after_role: parseEsc(String(tmpl.after_role ?? "")),
        after_end: parseEsc(String(tmpl.after_end ?? "")),
        default_system: String(tmpl.default_system ?? ""),
        generation_prompt: !!tmpl.generation_prompt,
      };
      if (tmpl.reset) return { op, params: { template: { reset: true } } };
      return { op, params: { template } };
    }
    if (op === "edit_role") {
      const idx = Number(messageIndex);
      if (!Number.isInteger(idx) || idx < 0) return { error: "message_index must be a non-negative integer" };
      return { op, params: { message_index: idx, role } };
    }
    if (op === "set_special_policy") return { op, params: { policy } };
    if (op === "merge_override") {
      const pair = [pairLeft, pairRight];
      if (!pairLeft || !pairRight) return { error: "merge override pair requires both byte-level piece strings" };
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
      const posVal = position.trim() === "" ? null : Number(position);
      if (posVal !== null && !Number.isFinite(posVal)) return { error: "position must be a finite number or blank" };
      return { op, params: { token_index: idx, position: posVal } };
    }
    if (op === "remove_token_override") {
      const idx = Number(tokenIndex);
      if (!Number.isInteger(idx) || idx < 0) return { error: "token_index must be a non-negative integer" };
      return { op, params: { token_index: idx, kind: removeKind } };
    }
    return { error: "unknown operation" };
  }

  async function doPreview() {
    const built = buildParams();
    if ("error" in built) {
      sb.clearPreview();
      return;
    }
    await sb.requestPreview(built.op, built.params);
  }

  async function doApply() {
    const built = buildParams();
    if ("error" in built) return;
    const res = await sb.command(built.op, built.params);
    if (res) sb.clearPreview();
  }

  if (!d && sb.loading) {
    return <div className="tx-panel faint">Loading tokenizer tracks and sandbox…</div>;
  }
  if (!d || !insp || !tracks) {
    return (
      <div className="tx-panel">
        {sb.error && <div className="error">{sb.error}</div>}
        <button type="button" className="btn sm" onClick={() => void sb.refresh()}>Retry load</button>
      </div>
    );
  }

  const profile = insp.profile || d.profile || {};
  const vocab = profile.vocabulary || tracks.ids?.vocabulary || {};
  const raw = tracks.raw || {};
  const rendered = tracks.rendered || {};
  const normalized = tracks.normalized || {};
  const pretok = tracks.pretokenized || {};
  const utf8 = tracks.utf8 || {};
  const merges = tracks.merges || {};
  const idsTrack = tracks.ids || {};
  const decoded = tracks.decoded || {};
  const preview = sb.preview;
  const overrideReport = merges.overrides || {};
  const compatibility = insp.merge_compatibility || overrideReport.compatibility || {};
  const errorDetails = sb.errorDetails || sb.previewDetails;
  const selectedTok = selectedToken != null ? insp.tokens?.[selectedToken] : null;

  const setPairFromCandidate = (c: AnyObj) => {
    setOp("merge_override");
    setPairLeft(String(c.left ?? c.pair?.[0] ?? ""));
    setPairRight(String(c.right ?? c.pair?.[1] ?? ""));
    if (c.rank != null) setOverrideRank(String(c.rank));
  };

  return (
    <div className={`tx-panel ${compact ? "tx-compact" : ""}`} data-text-panel>
      <div className="row tx-workspace-head">
        <span className="pill accent">text sandbox</span>
        <span className="pill">workspace rev {ws?.revision ?? 0}</span>
        <span className="pill">session rev {d.session_revision} · b{d.session_branch}</span>
        <span className="pill ghost">{insp.special_policy}</span>
        {insp.matches_installed_encoder === true && <span className="pill ok">{insp.encoder === "sandbox_bpe_reconstructed" ? "reconstructed replay matches installed ids for this text" : "matches installed encoder"}</span>}
        {insp.matches_installed_encoder === false && <span className="pill warn">reconstructed path ≠ installed encoder</span>}
        {d.baseline_matches_session === false && <span className="pill warn">workspace draft ≠ live context</span>}
        <span className="spacer" />
        <button type="button" className="btn sm ghost" onClick={() => void sb.refresh()} disabled={sb.loading || sb.busy}>Refresh</button>
        <span className="faint mono">undo {ws?.undo_count ?? 0} · redo {ws?.redo_count ?? 0}</span>
      </div>

      <div className="tx-labels faint">
        <span>Authoritative model math stays in Python.</span>
        <span>Installed tokenizer assets are read-only.</span>
        <span>Final ids on the installed path are exact; merge/byte/normalized paths are labelled reconstructed.</span>
      </div>

      {/* ------------------------------------------------------------- tracks */}
      <div className="tx-tracks">
        <section className="tx-track" data-track="raw">
          <TrackHead title="Raw input" provenance={raw.provenance} label="authored prompt before rendering" />
          {raw.mode === "raw" ? (
            <pre className="tx-text">{raw.text || "(empty)"}</pre>
          ) : (
            <div className="col" style={{ gap: 4 }}>
              {(raw.messages || []).map((m: AnyObj, i: number) => (
                <div key={i} className="tx-src-row">
                  <span className="pill">{m.role}</span>
                  <span className="faint mono">identity message:{i}</span>
                  <span className="tx-mono">{showEsc(m.content)}</span>
                </div>
              ))}
              {!raw.messages?.length && <span className="faint">(no messages)</span>}
            </div>
          )}
        </section>

        <section className="tx-track" data-track="rendered">
          <TrackHead title="Rendered text" provenance={rendered.provenance} label="exact string passed to tokenizer" />
          <pre className="tx-text">{rendered.text || "(empty)"}</pre>
          <div className="row tx-pills">
            <span className="pill">{rendered.char_length ?? 0} chars</span>
            <span className="pill">{rendered.utf8_bytes ?? 0} UTF-8 bytes</span>
            {rendered.default_system_applied && <span className="pill">default system applied</span>}
            {rendered.template_mismatch && <span className="pill warn">template mismatch</span>}
            {rendered.mapping_approximate && <span className="pill warn">mapping approximate</span>}
          </div>
          <div className="tx-role-delims" aria-label="Role delimiters">
            {(rendered.role_delimiters || []).map((r: AnyObj, i: number) => (
              <span key={i} className="tx-delim" title={`${r.kind} · ${r.identity} · char ${JSON.stringify(r.char_span)} · byte ${JSON.stringify(r.byte_span)}`}>
                <span className="pill">{r.role || "template"}</span>
                <span className="tx-mono">{r.escaped_text}</span>
                {r.special_id != null && <span className="pill accent">special #{r.special_id}</span>}
                <span className="faint mono">c{r.char_span?.[0]}-{r.char_span?.[1]} b{r.byte_span?.[0]}-{r.byte_span?.[1]}</span>
              </span>
            ))}
            {!rendered.role_delimiters?.length && <span className="faint">(raw text: no role delimiters)</span>}
          </div>
          {!compact && (
            <div className="tx-segments">
              {(insp.source_segments || []).map((s: AnyObj, i: number) => (
                <span key={i} className={`tx-seg ${s.template ? "tpl" : "content"}`}
                  title={`kind ${s.kind} · source ${s.source ?? "template"} · message ${s.message_index ?? "—"} · char ${s.start}-${s.end}`}>
                  <b>{s.kind}</b> {s.template ? "template" : (s.source ?? "content")} · [{s.start},{s.end}) · {showEsc(s.text)}
                </span>
              ))}
            </div>
          )}
        </section>

        <section className="tx-track" data-track="normalized">
          <TrackHead title="Normalized" provenance={normalized.provenance} label={normalized.label} />
          <pre className="tx-text">{normalized.text || "(empty)"}</pre>
          <span className="faint">configured normalizer: {normalized.configured == null ? "none (identity fallback)" : JSON.stringify(normalized.configured)}</span>
        </section>

        <section className="tx-track" data-track="pretokenized">
          <TrackHead title="Pre-tokenized" provenance={pretok.provenance} label={pretok.label} />
          <div className="tx-chunks">
            {(pretok.chunks || []).map((c: AnyObj, i: number) => (
              <span key={i} className={`tx-chunk ${c.kind === "special_atomic" ? "special" : ""}`}
                title={`mapped ${JSON.stringify(c.mapped_text)} · char ${JSON.stringify(c.char_span)} · byte ${JSON.stringify(c.byte_span)} · bytes ${c.bytes_hex} · tokens ${JSON.stringify(c.token_ids)}`}>
                <b>#{c.chunk_index}</b> <span className="tx-mono">{c.escaped_text}</span>
                {c.kind === "special_atomic" && <em>special id {c.special_id}</em>}
                {c.mapped_text !== c.text && <small className="mono">piece {c.escaped_mapped_text}</small>}
                <small className="faint mono">c{c.char_span?.[0]}-{c.char_span?.[1]} · b{c.byte_span?.[0]}-{c.byte_span?.[1]}</small>
              </span>
            ))}
            {!pretok.chunks?.length && <span className="faint">(no chunks)</span>}
          </div>
        </section>

        <section className="tx-track" data-track="utf8">
          <TrackHead title="UTF-8 bytes" provenance={utf8.provenance} label={utf8.label} />
          <div className="row tx-pills">
            <span className="pill">{utf8.text_utf8_bytes} bytes in rendered text</span>
            <span className="pill">{utf8.tokens?.length ?? 0} token byte slices</span>
            {!!utf8.byte_fallback_tokens?.length && <span className="pill warn">byte fallback / split codepoint tokens: {utf8.byte_fallback_tokens.join(", ")}</span>}
            {!utf8.byte_fallback_tokens?.length && <span className="pill ok">no split-codepoint byte fallback tokens</span>}
            <span className="pill ghost">{utf8.byte_level_mapping?.note}</span>
          </div>
          <div className="scroll-x tx-maxh">
            <table className="t tx-mini-table">
              <thead><tr><th>#</th><th>id</th><th>char span</th><th>byte span</th><th>bytes hex</th><th>fallback</th></tr></thead>
              <tbody>
                {(utf8.tokens || []).slice(0, compact ? 24 : 80).map((u: AnyObj) => (
                  <tr key={u.index}>
                    <td className="num">{u.index}</td>
                    <td className="num">{insp.tokens?.[u.index]?.id}</td>
                    <td className="mono">[{u.char_span?.[0]}, {u.char_span?.[1]})</td>
                    <td className="mono">[{u.byte_span?.[0]}, {u.byte_span?.[1]})</td>
                    <td className="mono" title={u.bytes_hex}>{u.bytes_hex}</td>
                    <td>{u.byte_fallback ? <span className="pill warn">{u.byte_fallback_reasons?.join(", ") || "yes"}</span> : <span className="faint">no</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="tx-track" data-track="merges">
          <TrackHead
            title="Merges"
            provenance="reconstructed"
            label={merges.label}
            extra={<span className={`pill ${merges.matches_installed_encoder === false ? "warn" : merges.matches_installed_encoder === true ? "ok" : "ghost"}`}>
              {merges.matches_installed_encoder === true ? "replay matches installed encoder" : merges.matches_installed_encoder === false ? "replay mismatch vs installed" : "sandbox reconstructed path"}
            </span>}
          />
          <div className="row tx-pills">
            <span className="pill">{merges.base_merges ?? profile.merges} merge rules</span>
            <span className="pill">{merges.effective_merges ?? profile.merges} effective</span>
            {!!overrideReport.active_overrides?.length && <span className="pill warn">{overrideReport.active_overrides.length} sandbox override(s)</span>}
            {compatibility?.ok && <span className="pill ok">vocabulary compatible ({compatibility.vocab_size} ids)</span>}
            <span className="faint">candidate pairs, selected merge, ranks and occurrences are reconstructed per chunk</span>
          </div>
          {!!mergeChunks.length && (
            <>
              <div className="row tx-merge-controls">
                <label className="dbg-inline-label">
                  <span className="faint">Pre-tokenized chunk</span>
                  <select className="input" aria-label="Merge chunk" value={safeChunkIdx} onChange={(e) => setChunkIdx(Number(e.target.value))}>
                    {mergeChunks.map((c: AnyObj, i: number) => (
                      <option key={i} value={i}>
                        #{c.chunk_index} · {c.atomic_special ? `special id ${c.special_id}` : `BPE ${c.n_merges_applied} merges`} · {showEsc(c.text).slice(0, 32)}
                      </option>
                    ))}
                  </select>
                </label>
                {chunk && !chunk.atomic_special && (
                  <label className="dbg-inline-label" style={{ flex: 1 }}>
                    <span className="faint">Scrub merges · step {stepIdx}/{finalStep} {wasScrubbed ? "(scrubbed early: reconstructed intermediate parts, not installed encoder ids)" : "(final)"}</span>
                    <input
                      type="range"
                      min={0}
                      max={finalStep}
                      value={stepIdx}
                      aria-label="Scrub merge step"
                      onChange={(e) => setStepChoice((prev) => ({ ...prev, [safeChunkIdx]: Number(e.target.value) }))}
                      style={{ width: "100%", accentColor: "var(--accent)" }}
                    />
                  </label>
                )}
              </div>
              {chunk && (
                <div className="tx-merge-box">
                  <div className="row tx-pills">
                    <span className="pill">chunk #{chunk.chunk_index}</span>
                    <span className="pill mono">{showEsc(chunk.mapped_text)}</span>
                    <span className="pill">char [{chunk.char_span?.[0]},{chunk.char_span?.[1]}) · byte [{chunk.byte_span?.[0]},{chunk.byte_span?.[1]})</span>
                    {chunk.atomic_special ? <span className="pill ghost">atomic special id #{chunk.special_id} · no byte merges</span> : (
                      <span className="pill">{chunk.n_merges_applied} merge step(s) · final ids {JSON.stringify(chunk.final_ids)}</span>
                    )}
                  </div>
                  {chunk.atomic_special ? (
                    <span className="faint">{chunk.label}</span>
                  ) : (
                    <>
                      <div className="row tx-pills">
                        <span className="faint">parts at step {stepIdx}:</span>
                        {(step?.parts || []).map((p: string, i: number) => (
                          <span key={i} className="chip-tok" title={`id ${step?.parts_ids?.[i] ?? "?"} · rank ${step?.parts_ranks?.[i] ?? "—"}`}>
                            {step?.parts_display?.[i] ?? showEsc(p)} <small className="faint">{step?.parts_ids?.[i] ?? "?"}</small>
                          </span>
                        ))}
                        {step?.selected_merge && (
                          <span className="pill accent">
                            selected merge {JSON.stringify(step.selected_merge)} → rule rank {step.rank} · occurrences {JSON.stringify(step.merged_occurrences)}
                          </span>
                        )}
                        {step?.next_selected_merge && (
                          <span className="pill ghost">next selected {JSON.stringify(step.next_selected_merge)} · rank {step.next_rank}</span>
                        )}
                        {wasScrubbed && <span className="pill warn">ids if stopped here: {JSON.stringify(step?.parts_ids || [])}</span>}
                      </div>
                      <div className="tx-candidates">
                        {(step?.candidate_pairs || []).map((c: AnyObj, i: number) => {
                          const selected = step?.selected_merge && c.left === step.selected_merge[0] && c.right === step.selected_merge[1];
                          return (
                            <span key={i} className={`tx-cand ${selected ? "sel" : ""}`}
                              title={`pair (${JSON.stringify(c.left)}, ${JSON.stringify(c.right)}) · rank ${c.rank} · result ${JSON.stringify(c.result)} · result id ${c.result_id ?? "missing"} · positions ${c.positions?.join(", ")}`}>
                              <span className="mono">{showEsc(c.left)}+{showEsc(c.right)}</span>
                              <small>rank {c.rank} · result #{c.result_id ?? "?"} · pos {c.positions?.join(",")}</small>
                              <button type="button" className="btn ghost sm" title="Use this pair in the merge override editor"
                                onClick={(e) => { e.stopPropagation(); setPairFromCandidate(c); }}>pair</button>
                            </span>
                          );
                        })}
                        {!(step?.candidate_pairs || []).length && <span className="faint">no merge candidates at this step</span>}
                      </div>
                    </>
                  )}
                </div>
              )}
            </>
          )}
          {!!compatibility?.checks?.length && (
            <div className="tx-compat">
              {compatibility.checks.map((c: AnyObj, i: number) => (
                <span key={i} className={`pill ${c.compatible ? "ok" : "danger"}`}
                  title={`operands in vocab: ${c.left_in_vocab}/${c.right_in_vocab} · result in vocab: ${c.result_in_vocab} · result id ${c.result_id ?? "—"} · vocab size ${c.vocab_size} · ${c.reason ?? "compatible"}`}>
                  {c.op} {JSON.stringify(c.pair)} → {c.result_in_vocab ? `id ${c.result_id} in vocabulary` : `incompatible: ${c.reason}`}
                </span>
              ))}
            </div>
          )}
          {!compact && <span className="faint">{merges.label}</span>}
        </section>

        <section className="tx-track" data-track="ids">
          <TrackHead title="IDs & offsets" provenance={idsTrack.provenance} label={idsTrack.label} />
          <div className="row tx-pills">
            <span className="pill">{idsTrack.ids?.length ?? 0} token(s)</span>
            <span className="pill">vocab {vocab.total ?? profile.vocab_size} ids · {vocab.merges ?? profile.merges} merges · {vocab.special ?? profile.special_tokens} special · {vocab.added ?? profile.added_tokens} added</span>
            <span className="pill ghost">offsets: char = Unicode code points, byte = UTF-8 bytes</span>
            {!!idsTrack.forced_ids?.length && <span className="pill warn">forced id token(s): {idsTrack.forced_ids.map((f: AnyObj) => `#${f.token_index}→${f.id}`).join(", ")}</span>}
          </div>
          <TokenChips tokens={insp.tokens || []} compact={compact} max={compact ? 80 : 256} />
          <div className="scroll-x tx-maxh">
            <table className="t tx-mini-table">
              <thead><tr><th>#</th><th>id</th><th>piece</th><th>text</th><th>char</th><th>byte</th><th>rank</th><th>chunk/step</th><th>special</th><th>source identity</th><th>flags</th></tr></thead>
              <tbody>
                {(insp.tokens || []).slice(0, compact ? 28 : 96).map((t: AnyObj, i: number) => (
                  <tr key={`${t.index}-${t.id}-${i}`} className={selectedToken === i ? "sel click" : "click"} onClick={() => setSelectedToken(i)}>
                    <td className="num">{t.index}</td>
                    <td className="num">{t.id}{t.forced_id ? ` (orig ${t.original_id})` : ""}</td>
                    <td className="mono">{t.escaped_piece}</td>
                    <td className="mono">{t.escaped_text}</td>
                    <td className="mono">[{t.offsets?.[0]},{t.offsets?.[1]})</td>
                    <td className="mono">[{t.byte_span?.[0]},{t.byte_span?.[1]})</td>
                    <td className="num">{t.merge_rank ?? "—"}</td>
                    <td className="num">{t.chunk_index != null ? `#${t.chunk_index}/${t.merge_step ?? "—"}` : "—"}</td>
                    <td>{t.special_id ? <span className="pill accent">{t.special_kind || "special"} #{t.id}</span> : <span className="faint">no</span>}</td>
                    <td className="mono">{t.source_identity}</td>
                    <td>
                      {t.template && <span className="pill">tpl</span>}{" "}
                      {t.byte_fallback && <span className="pill warn">byte fallback</span>}{" "}
                      {t.ambiguous && <span className="pill danger">ambiguous</span>}{" "}
                      {t.position_override != null && <span className="pill accent">pos {t.position_override}</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {selectedTok && (
            <div className="tx-selected-detail">
              <b>Selected token #{selectedTok.index}</b> · id {selectedTok.id} · piece {JSON.stringify(selectedTok.piece)} · text {JSON.stringify(selectedTok.text)} · char {JSON.stringify(selectedTok.offsets)} · byte {JSON.stringify(selectedTok.byte_span)} · bytes {selectedTok.token_bytes_hex} · source {selectedTok.source_text} {JSON.stringify(selectedTok.source_span)} · rendered {JSON.stringify(selectedTok.rendered_span)} · special {selectedTok.special ? `${selectedTok.special_kind} (${selectedTok.special_source})` : "no"} · rank {selectedTok.merge_rank ?? "—"} · ambiguous {selectedTok.ambiguous ? (selectedTok.ambiguous_reasons || []).join(", ") : "no"}
              {selectedTok.byte_fallback && <> · byte fallback {(selectedTok.byte_fallback_reasons || []).join(", ")}</>}
            </div>
          )}
        </section>

        <section className="tx-track" data-track="decoded">
          <TrackHead title="Decoded" provenance={decoded.provenance} label={decoded.label} />
          <pre className="tx-text">{decoded.text || "(empty)"}</pre>
          <div className="row tx-pills">
            <span className={`pill ${decoded.roundtrip_equal ? "ok" : "warn"}`}>{decoded.roundtrip_equal ? "round-trip equals rendered text" : "round-trip differs from rendered text"}</span>
            <span className="pill">derived via tokenizer decoder (not model output)</span>
            {decoded.prefixes_truncated && <span className="pill warn">prefix decode truncated</span>}
          </div>
          <div className="tx-decoded-strip">
            {(decoded.per_token || []).slice(0, compact ? 40 : 120).map((t: AnyObj) => (
              <span key={t.index} className="chip-tok" title={`id ${t.id} · piece ${JSON.stringify(t.piece)} · decoded ${JSON.stringify(t.text)}`}>
                #{t.index} {t.escaped || "∅"}
              </span>
            ))}
            {(decoded.per_token || []).length > (compact ? 40 : 120) && <span className="faint">… +{(decoded.per_token || []).length - (compact ? 40 : 120)} more</span>}
          </div>
          {!!decoded.prefix_texts?.length && (
            <div className="faint mono tx-prefix-line">
              last cumulative decode: {JSON.stringify(decoded.prefix_texts[decoded.prefix_texts.length - 1]?.text ?? "")}
            </div>
          )}
        </section>
      </div>

      <section className="tx-meta">
        <div className="row tx-pills">
          <span className="pill">vocabulary: {profile.vocab_size} total · {vocab.merges ?? profile.merges} merges · {vocab.added ?? profile.added_tokens} added · {vocab.special ?? profile.special_tokens} special</span>
          <span className="pill">byte fallback mode: {String(vocab.byte_fallback ?? false)}</span>
          <span className="pill ghost">offsets: {profile.offsets?.character || "char = code points; byte = UTF-8"}</span>
        </div>
        <details className="tx-unavailable">
          <summary>Reconstructed paths & unavailable tokenizer internals ({insp.reconstructed_paths?.length ?? 0} reconstructed · {(insp.unavailable_internals || []).length} unavailable)</summary>
          <div className="row tx-pills">
            {(insp.reconstructed_paths || []).map((p: string, i: number) => <span key={i} className="pill accent">reconstructed: {p}</span>)}
          </div>
          <ul className="tx-unavailable-list">
            {(insp.unavailable_internals || []).map((u: AnyObj, i: number) => (
              <li key={i}><span className="pill warn">unavailable</span> <b>{u.field}</b> — {u.label}</li>
            ))}
          </ul>
        </details>
      </section>

      {/* ------------------------------------------------------------ sandbox */}
      <section className="tx-editor" aria-label="Reversible text sandbox">
        <div className="tx-subhead">
          <strong>Reversible sandbox edit</strong>
          <span className="faint">Preview is read-only. Apply is an idempotent workspace command bound to workspace revision {ws?.revision ?? 0}; installed assets never change.</span>
        </div>
        <div className="row tx-editor-row">
          <label className="dbg-inline-label">
            <span className="faint">Operation</span>
            <select className="input" aria-label="Text sandbox operation" value={op} onChange={(e) => { setOp(e.target.value); sb.clearPreview(); }}>
              {OPS.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
            </select>
          </label>
          <span className="faint tx-op-help">{OPS.find((o) => o.id === op)?.help}</span>
        </div>

        {op === "edit_span" && (
          <div className="row tx-editor-row">
            <label className="dbg-inline-label">
              <span className="faint">Source identity</span>
              <select className="input" aria-label="Edit span source" value={source} onChange={(e) => { setSource(e.target.value); const len = sourceOptions.find((o) => o.value === e.target.value)?.length ?? 0; setStart("0"); setEnd(String(len)); }}>
                {sourceOptions.map((o) => <option key={o.value} value={o.value}>{o.label} (len {o.length})</option>)}
              </select>
            </label>
            <label className="dbg-inline-label"><span className="faint">start</span><input className="input num" aria-label="Span start" value={start} onChange={(e) => setStart(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">end</span><input className="input num" aria-label="Span end" value={end} onChange={(e) => setEnd(e.target.value)} /></label>
            <label className="dbg-inline-label" style={{ flex: 1, minWidth: "min(180px, 100%)" }}>
              <span className="faint">replacement text</span>
              <input className="input mono" aria-label="Span replacement text" value={replacement} onChange={(e) => setReplacement(e.target.value)} />
            </label>
          </div>
        )}

        {op === "edit_template" && (
          <div className="tx-template-grid">
            <label className="dbg-inline-label"><span className="faint">start</span><input className="input mono" aria-label="Template start" value={tmpl.start ?? ""} onChange={(e) => setTmpl({ ...tmpl, start: e.target.value })} /></label>
            <label className="dbg-inline-label"><span className="faint">end</span><input className="input mono" aria-label="Template end" value={tmpl.end ?? ""} onChange={(e) => setTmpl({ ...tmpl, end: e.target.value })} /></label>
            <label className="dbg-inline-label"><span className="faint">after_role (use \n)</span><input className="input mono" aria-label="Template after role" value={tmpl.after_role ?? ""} onChange={(e) => setTmpl({ ...tmpl, after_role: e.target.value })} /></label>
            <label className="dbg-inline-label"><span className="faint">after_end (use \n)</span><input className="input mono" aria-label="Template after end" value={tmpl.after_end ?? ""} onChange={(e) => setTmpl({ ...tmpl, after_end: e.target.value })} /></label>
            <label className="dbg-inline-label" style={{ gridColumn: "1 / -1" }}><span className="faint">default system</span><input className="input" aria-label="Template default system" value={tmpl.default_system ?? ""} onChange={(e) => setTmpl({ ...tmpl, default_system: e.target.value })} /></label>
            <label className="check"><input type="checkbox" checked={!!tmpl.generation_prompt} onChange={(e) => setTmpl({ ...tmpl, generation_prompt: e.target.checked })} /><span>generation prompt</span></label>
            <label className="check"><input type="checkbox" checked={!!tmpl.reset} onChange={(e) => setTmpl({ ...tmpl, reset: e.target.checked })} /><span>reset template to installed default</span></label>
          </div>
        )}

        {op === "edit_role" && (
          <div className="row tx-editor-row">
            <label className="dbg-inline-label"><span className="faint">message_index</span><input className="input num" aria-label="Role message index" value={messageIndex} onChange={(e) => setMessageIndex(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">role</span>
              <select className="input" aria-label="Role value" value={role} onChange={(e) => setRole(e.target.value)}>
                {["system", "user", "assistant"].map((r) => <option key={r} value={r}>{r}</option>)}
              </select>
            </label>
          </div>
        )}

        {op === "set_special_policy" && (
          <div className="row tx-editor-row">
            <label className="dbg-inline-label"><span className="faint">special policy</span>
              <select className="input" aria-label="Special policy" value={policy} onChange={(e) => setPolicy(e.target.value)}>
                <option value="installed">installed (added/special tokens recognized)</option>
                <option value="literal">literal (special-looking text tokenized as ordinary text)</option>
              </select>
            </label>
            <span className="faint">literal uses reconstructed sandbox BPE and is labelled reconstructed.</span>
          </div>
        )}

        {op === "merge_override" && (
          <div className="row tx-editor-row">
            <label className="dbg-inline-label"><span className="faint">left piece</span><input className="input mono" aria-label="Merge override left" value={pairLeft} onChange={(e) => setPairLeft(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">right piece</span><input className="input mono" aria-label="Merge override right" value={pairRight} onChange={(e) => setPairRight(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">mode</span>
              <select className="input" aria-label="Merge override mode" value={overrideOp} onChange={(e) => setOverrideOp(e.target.value)}>
                <option value="disable">disable</option>
                <option value="set_rank">set rank</option>
                <option value="add">add (result must exist in vocabulary)</option>
                <option value="remove">remove override</option>
              </select>
            </label>
            {(overrideOp === "set_rank" || overrideOp === "add") && (
              <label className="dbg-inline-label"><span className="faint">rank</span><input className="input num" aria-label="Merge override rank" value={overrideRank} onChange={(e) => setOverrideRank(e.target.value)} /></label>
            )}
          </div>
        )}

        {op === "force_id" && (
          <div className="row tx-editor-row">
            <label className="dbg-inline-label"><span className="faint">token_index</span><input className="input num" aria-label="Force id token index" value={tokenIndex} onChange={(e) => setTokenIndex(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">{profile.vocab_size ? `forced id (0..${profile.vocab_size - 1})` : "forced id"}</span><input className="input num" aria-label="Forced token id" value={forcedId} onChange={(e) => setForcedId(e.target.value)} /></label>
            <span className="faint">Invalid or out-of-range ids are rejected atomically and never reach embeddings.</span>
          </div>
        )}

        {op === "set_position" && (
          <div className="row tx-editor-row">
            <label className="dbg-inline-label"><span className="faint">token_index</span><input className="input num" aria-label="Position token index" value={tokenIndex} onChange={(e) => setTokenIndex(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">position (blank = clear)</span><input className="input mono" aria-label="Forced token position" value={position} onChange={(e) => setPosition(e.target.value)} /></label>
            <span className="faint">Non-finite positions are rejected; position changes invalidate cache from that token onward.</span>
          </div>
        )}

        {op === "remove_token_override" && (
          <div className="row tx-editor-row">
            <label className="dbg-inline-label"><span className="faint">token_index</span><input className="input num" aria-label="Remove override token index" value={tokenIndex} onChange={(e) => setTokenIndex(e.target.value)} /></label>
            <label className="dbg-inline-label"><span className="faint">kind</span>
              <select className="input" aria-label="Remove override kind" value={removeKind} onChange={(e) => setRemoveKind(e.target.value)}>
                <option value="force_id">force_id</option>
                <option value="set_position">set_position</option>
              </select>
            </label>
          </div>
        )}

        <div className="row tx-actions">
          <button type="button" className="btn sm" data-text-preview onClick={() => void doPreview()} disabled={sb.busy || sb.previewLoading}>
            {sb.previewLoading ? "Previewing…" : "Preview"}
          </button>
          <button type="button" className="btn sm primary" data-text-apply onClick={() => void doApply()} disabled={sb.busy}>
            {sb.busy ? "Working…" : "Apply to sandbox"}
          </button>
          <button type="button" className="btn sm" data-text-undo onClick={() => void sb.command("undo")} disabled={sb.busy || !(ws?.undo_count > 0)}>Undo ({ws?.undo_count ?? 0})</button>
          <button type="button" className="btn sm" data-text-redo onClick={() => void sb.command("redo")} disabled={sb.busy || !(ws?.redo_count > 0)}>Redo ({ws?.redo_count ?? 0})</button>
          <button type="button" className="btn sm" data-text-reset onClick={() => void sb.command("reset")} disabled={sb.busy || (!(ws?.undo_count > 0) && ws?.revision === 0)}>Reset sandbox</button>
          <span className="spacer" />
          <button type="button" className="btn sm" data-text-apply-context onClick={() => void sb.command("apply_to_context")} disabled={sb.busy || sb.pending?.status === "lost"} title="Explicitly write the sandbox token ids and positions to the live v1 branch; cache reconciles via Session.commit">
            Apply to live context
          </button>
          <button type="button" className="btn sm ghost" onClick={() => void sb.resetFromSession()} disabled={sb.busy}>Reset from live prompt</button>
        </div>

        {sb.pending && (
          <div className="tx-pending" role="status" data-text-pending>
            <span className={`pill ${sb.pending.status === "lost" ? "warn" : "accent"}`}>
              {sb.pending.status === "lost" ? "response lost" : "in flight"}
            </span>
            <span className="mono">command_id {sb.pending.id}</span>
            <span className="faint">Payload and command id are kept for an idempotent retry; repeating Apply never compounds a workspace edit.</span>
            {sb.pending.error && <span className="error">{sb.pending.error}</span>}
            {sb.pending.status === "lost" && (
              <>
                <button type="button" className="btn sm" data-text-retry onClick={() => void sb.retryPending()}>Retry same command</button>
                <button type="button" className="btn sm ghost" onClick={() => sb.dismissPending()}>Dismiss</button>
              </>
            )}
          </div>
        )}
        {sb.error && (
          <div className="error tx-error" role="alert" data-text-error>
            <b>Sandbox request rejected (atomic)</b>
            <span>{sb.error}</span>
            {errorDetails?.compatibility && (
              <span className="mono">
                compatibility: result {JSON.stringify(errorDetails.compatibility.result)} in vocab={String(errorDetails.compatibility.result_in_vocab)} · id={errorDetails.compatibility.result_id ?? "—"} · vocab size {errorDetails.compatibility.vocab_size} · reason {errorDetails.compatibility.reason}
              </span>
            )}
            {errorDetails && !errorDetails.compatibility && <span className="mono faint">{JSON.stringify(errorDetails)}</span>}
          </div>
        )}
        {sb.notice && <div className="tx-notice" role="status" data-text-notice>{sb.notice}</div>}
        {sb.previewError && (
          <div className="error tx-error" role="alert" data-text-preview-error>
            <b>Preview rejected (read-only)</b>
            <span>{sb.previewError}</span>
            {sb.previewDetails?.compatibility && (
              <span className="mono">
                compatibility: result {JSON.stringify(sb.previewDetails.compatibility.result)} in vocab={String(sb.previewDetails.compatibility.result_in_vocab)} · id={sb.previewDetails.compatibility.result_id ?? "—"} · reason {sb.previewDetails.compatibility.reason}
              </span>
            )}
          </div>
        )}

        {preview && (
          <div className="tx-preview" data-text-preview-result>
            <div className="tx-subhead">
              <strong>Retokenization preview · read-only · explicit commit required</strong>
              <span className="pill accent">workspace rev {preview.workspace_revision} · control/session rev {preview.session_revision}</span>
              {preview.op && <span className="pill">op {preview.op}</span>}
            </div>
            <div className="row tx-pills">
              <span className={`pill ${preview.retokenization?.boundary_changed ? "warn" : "ghost"}`}>
                boundary {preview.retokenization?.boundary_changed ? "changed" : "unchanged"}
              </span>
              <span className={`pill ${preview.retokenization?.neighbor_retokenized ? "warn" : "ghost"}`}>
                neighbor {preview.retokenization?.neighbor_retokenized ? "retokenized" : "unchanged"}
              </span>
              <span className="pill">reused prefix {preview.retokenization?.prefix_tokens ?? 0} token(s)</span>
              <span className="pill">changed before/after {preview.retokenization?.changed_count_before ?? 0}/{preview.retokenization?.changed_count_after ?? 0}</span>
              <span className="pill">cost Δtokens {preview.cost?.delta_tokens ?? 0} · Δchars {preview.cost?.delta_chars ?? 0} · Δbytes {preview.cost?.delta_utf8_bytes ?? 0}</span>
              <span className="pill">retokenized {preview.cost?.retokenized_tokens ?? 0}</span>
            </div>
            {preview.retokenization?.edit_region && (
              <div className="tx-region-line mono small">
                edit target {preview.retokenization.edit_region.source} [{preview.retokenization.edit_region.source_span?.join(",")}] · rendered before {JSON.stringify(preview.retokenization.edit_region.rendered_before)} → after {JSON.stringify(preview.retokenization.edit_region.rendered_after)} · replaced {JSON.stringify(preview.retokenization.edit_region.replaced_text)} → {JSON.stringify(preview.retokenization.edit_region.replacement)}
              </div>
            )}
            {!!(preview.retokenization?.changed_before?.length || preview.retokenization?.changed_after?.length) && (
              <div className="tx-changed">
                {!!preview.retokenization?.changed_before?.length && (
                  <div>
                    <span className="faint">before:</span>{" "}
                    {preview.retokenization.changed_before.map((t: AnyObj, i: number) => (
                      <span key={i} className={`tx-cand ${t.outside_edit ? "outside" : ""}`} title={`source ${t.source_text} ${JSON.stringify(t.source_span)} · char ${JSON.stringify(t.char_span)} · byte ${JSON.stringify(t.byte_span)}`}>
                        <span className="mono">#{t.index} id {t.id} {JSON.stringify(t.text)}</span>
                        <small>span {JSON.stringify(t.rendered_span)}{t.outside_edit ? " · outside edit" : ""}{t.overlaps_edit ? " · overlaps" : ""}</small>
                      </span>
                    ))}
                  </div>
                )}
                {!!preview.retokenization?.changed_after?.length && (
                  <div>
                    <span className="faint">after:</span>{" "}
                    {preview.retokenization.changed_after.map((t: AnyObj, i: number) => (
                      <span key={i} className={`tx-cand ${t.outside_edit ? "outside" : ""}`} title={`source ${t.source_text} ${JSON.stringify(t.source_span)} · char ${JSON.stringify(t.char_span)} · byte ${JSON.stringify(t.byte_span)}`}>
                        <span className="mono">#{t.index} id {t.id} {JSON.stringify(t.text)}</span>
                        <small>span {JSON.stringify(t.rendered_span)}{t.outside_edit ? " · outside edit" : ""}{t.overlaps_edit ? " · overlaps" : ""}</small>
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}
            {!!preview.retokenization?.neighbor_tokens?.length && (
              <div className="tx-neighbor-line">
                <span className="pill warn">changed boundary retokenized neighbor:</span>{" "}
                {preview.retokenization.neighbor_tokens.slice(0, 8).map((t: AnyObj, i: number) => (
                  <span key={i} className="chip-tok">{t.side} #{t.index} id {t.id} {JSON.stringify(t.text)} span {JSON.stringify(t.rendered_span)}</span>
                ))}
              </div>
            )}
            {preview.cache && !preview.cache.unavailable && (
              <div className="tx-cache-line">
                <span className="pill ghost">cache preview bound to session rev {preview.cache.session_revision} · b{preview.cache.session_branch} · cache v{preview.cache.cache_version}</span>
                <span className="pill">reusable prefix {preview.cache.reusable_prefix_tokens} · reused slots {preview.cache.reused_cache_slots}</span>
                <span className={`pill ${preview.cache.invalidated_cache_slots ? "warn" : "ok"}`}>invalidated slots {preview.cache.invalidated_cache_slots}</span>
                <span className="pill">affected cache range {JSON.stringify(preview.cache.affected_cache_range)} · recompute {preview.cache.recompute_tokens} token(s)</span>
                {preview.cache.baseline_matches_session === false && <span className="pill warn">workspace baseline ≠ live context; cache preview compared against live session</span>}
              </div>
            )}
            {preview.cache?.unavailable && <span className="faint">cache preview unavailable: {preview.cache.reason}</span>}
            {preview.candidate?.tokens && (
              <div className="tx-candidate-preview">
                <span className="faint">candidate tokens:</span>{" "}
                <TokenChips tokens={preview.candidate.tokens} compact max={compact ? 40 : 120} />
              </div>
            )}
            <span className="faint">{preview.labels?.preview}</span>
          </div>
        )}
      </section>
    </div>
  );
}
