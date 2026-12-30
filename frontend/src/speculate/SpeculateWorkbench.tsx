import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { Card, Check, ErrorBox, Explain, Field, Loading, Seg } from "../components/ui";
import { Info } from "../components/Info";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error || e?.error;
  const reason = err?.details?.reason ? ` (${err.details.reason})` : "";
  return `${err?.code || "error"}${reason}: ${err?.message || e?.data?.detail || e?.message || e || "request failed"}`;
}

function num(v: any, digits = 4): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e5 || a < 1e-4) return n.toExponential(Math.max(2, digits - 2));
  return Number(n.toPrecision(digits)).toString();
}

function pct(v: any, digits = 1): string {
  const n = Number(v);
  if (v === null || v === undefined || !Number.isFinite(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

function tokenLabel(text: any, id?: any): string {
  const s = text === null || text === undefined ? "" : String(text);
  return `#${id ?? "?"} ${JSON.stringify(s)}`;
}

function shortHash(v: any, n = 14): string {
  const s = String(v || "");
  if (!s) return "—";
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function sourceTone(source: string): string {
  if (source === "accepted_draft") return "#16a34a";
  if (source === "bonus") return "var(--accent)";
  return "#d97706";
}

function Pill({ label, value, testid }: { label: string; value: any; testid?: string }) {
  return (
    <span className="pill" data-testid={testid}>
      <span className="faint">{label}</span> <b className="num">{value}</b>
    </span>
  );
}

function DistBars({
  title,
  dist,
  chosenId,
  tone = "var(--accent)",
  testid,
}: {
  title: string;
  dist: AnyRec | null | undefined;
  chosenId?: number | null;
  tone?: string;
  testid?: string;
}) {
  if (!dist) return <div className="small faint" data-testid={testid}>{title}: unavailable</div>;
  const rows: AnyRec[] = dist.top || [];
  const max = Math.max(1e-9, ...rows.map((r) => Math.abs(Number(r.prob) || 0)));
  return (
    <div data-testid={testid} style={{ minWidth: "min(220px, 100%)", flex: "1 1 240px", border: "1px solid var(--border)", borderRadius: 8, padding: "6px 8px" }}>
      <div className="row small" style={{ gap: 6, marginBottom: 4 }}>
        <b>{title}</b>
        {dist.omitted_tail !== undefined && dist.omitted_tail !== null && <span className="pill warn">tail {pct(dist.omitted_tail, 2)}</span>}
        {dist.entropy_bits !== undefined && dist.entropy_bits !== null && <span className="pill faint">{num(dist.entropy_bits, 3)} bits</span>}
        {dist.mass !== undefined && dist.mass !== null && <span className="pill faint">mass {num(dist.mass, 4)}</span>}
      </div>
      {rows.length === 0 && <span className="small faint">no positive-probability rows</span>}
      {rows.map((r, i) => {
        const p = Number(r.prob) || 0;
        const chosen = chosenId !== null && chosenId !== undefined && Number(r.token_id) === Number(chosenId);
        return (
          <div key={`${r.token_id}-${i}`} className="row small" style={{ gap: 6, flexWrap: "nowrap", margin: "2px 0" }} title={`rank ${r.rank ?? i + 1}`}>
            <span className="mono" style={{ width: 112, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", fontWeight: chosen ? 700 : 400 }}>
              {tokenLabel(r.text, r.token_id)}
            </span>
            <span style={{ flex: 1, height: 8, background: "var(--border)", borderRadius: 2, overflow: "hidden" }}>
              <span style={{ display: "block", height: "100%", width: `${Math.min(100, (p / max) * 100)}%`, background: chosen ? "var(--accent)" : tone }} />
            </span>
            <span className="num" style={{ width: 66, textAlign: "right" }}>{num(p, 5)}</span>
          </div>
        );
      })}
    </div>
  );
}

function RoundCard({ round, engine }: { round: AnyRec; engine: AnyRec }) {
  const decisionsByIndex = new Map<number, AnyRec>();
  for (const d of round.decisions || []) decisionsByIndex.set(Number(d.index), d);
  const proposals: AnyRec[] = round.proposals || [];
  const bonus = round.bonus;
  return (
    <div data-testid={`speculate-round-${round.round_index}`} style={{ border: "1px solid var(--border)", borderRadius: 10, padding: 10, marginBottom: 10 }}>
      <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
        <b>Round {round.round_index}</b>
        <span className={`pill ${round.status?.startsWith("rejected") || round.status?.startsWith("stopped") && round.status !== "stopped_length" ? "warn" : ""}`} data-testid={`speculate-round-status-${round.round_index}`}>{round.status}</span>
        <Pill label="block" value={`${round.block_len ?? 0}/${round.block_limit ?? 0}`} />
        <Pill label="prefix len" value={round.prefix_length} />
        {round.verify && <Pill label="target verify tokens" value={round.verify.target_forward_tokens} />}
        {round.verify && <Pill label="verify ms" value={num(round.verify.target_forward_ms, 4)} />}
        {round.rollback && <Pill label="rollback removed" value={`${round.rollback.removed_count} tok`} />}
        {round.parity && (
          <span className={`pill ${round.parity.ok ? "" : "warn"}`} data-testid={`speculate-round-parity-${round.round_index}`}>
            cache parity {round.parity.ok ? "ok" : "FAILED"} · max Δ {num(Math.max(Number(round.parity.target_logit_max_abs_diff ?? 0), Number(round.parity.draft_logit_max_abs_diff ?? 0), Number(round.parity.target_cache_max_abs_diff ?? 0), Number(round.parity.draft_cache_max_abs_diff ?? 0)), 4)}
          </span>
        )}
      </div>
      {round.rollback && (round.rollback.removed_count > 0 || (round.rollback.removed_tokens || []).length > 0) && (
        <div className="small faint" data-testid={`speculate-round-rollback-${round.round_index}`} style={{ marginTop: 4 }}>
          discarded rejected/staged suffix: {round.rollback.removed_count} token(s) {JSON.stringify((round.rollback.removed_tokens || []).map((t: AnyRec) => ({ id: t.token_id, text: t.text })))} · caches {JSON.stringify(round.rollback.slots_after)}
        </div>
      )}
      {proposals.map((prop) => {
        const dec = decisionsByIndex.get(Number(prop.index)) || prop.decision || null;
        const tgt = prop.target;
        const residualDist = dec?.residual?.distribution || null;
        const chosenAccepted = dec?.accepted ? Number(dec.draft_token_id) : null;
        const chosenTarget = dec && !dec.accepted ? Number(dec.correction?.token_id ?? dec.residual?.chosen_id) : null;
        return (
          <div key={prop.index} data-testid={`speculate-prefix-${round.round_index}-${prop.index}`} style={{ marginTop: 8, paddingTop: 8, borderTop: "1px dashed var(--border)" }}>
            <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
              <b>prefix {prop.index} · len {prop.prefix_length}</b>
              <span className="pill mono" title="last tokens of this prefix">…{JSON.stringify(prop.prefix_tail_text || "")}</span>
              <Pill label="draft token" value={tokenLabel(prop.draft_token_text, prop.draft_token_id)} />
              <Pill label="q(x)" value={num(prop.q_prob, 5)} />
              {tgt && <Pill label="p(x)" value={num(tgt.p_prob, 5)} />}
              {tgt && <Pill label="min(1,p/q)" value={num(tgt.acceptance_ratio, 5)} />}
              {tgt && <Pill label="target argmax" value={tokenLabel(tgt.target_argmax_text, tgt.target_argmax_id)} />}
              {dec && <span className={`pill ${dec.accepted ? "" : "warn"}`}>{dec.kind}{dec.forced_reject ? " (forced)" : ""}</span>}
              {dec && dec.uniform !== null && dec.uniform !== undefined && <Pill label="u" value={num(dec.uniform, 5)} />}
              {dec && dec.emitted && <span className="pill">emitted {tokenLabel(dec.emitted.text, dec.emitted.token_id)} ({dec.emitted.source})</span>}
            </div>
            <div className="row" style={{ alignItems: "stretch", gap: 8, marginTop: 6, flexWrap: "wrap" }}>
              <DistBars title="draft proposal q (policy)" dist={prop.q_policy} chosenId={prop.draft_token_id} tone="#64748b" testid={`speculate-q-${round.round_index}-${prop.index}`} />
              {tgt && (
                <DistBars title="target verification p (policy)" dist={tgt.p_policy} chosenId={chosenAccepted ?? (dec ? undefined : tgt.target_argmax_id)} tone="#0ea5e9" testid={`speculate-p-${round.round_index}-${prop.index}`} />
              )}
              {residualDist && (
                <DistBars title="normalized positive residual (correction source)" dist={residualDist} chosenId={chosenTarget} tone="#d97706" testid={`speculate-residual-${round.round_index}-${prop.index}`} />
              )}
            </div>
            {((prop.q_model_softmax) || (tgt && tgt.p_model_softmax)) && (
              <details style={{ marginTop: 6 }}>
                <summary className="small">raw model softmax top-k (derived; greedy uses argmax only)</summary>
                <div className="row" style={{ alignItems: "stretch", gap: 8, marginTop: 4, flexWrap: "wrap" }}>
                  {prop.q_model_softmax && <DistBars title="draft raw softmax (derived)" dist={prop.q_model_softmax} chosenId={prop.draft_token_id} tone="#94a3b8" />}
                  {tgt && tgt.p_model_softmax && <DistBars title="target raw softmax (derived)" dist={tgt.p_model_softmax} chosenId={tgt.target_argmax_id} tone="#38bdf8" />}
                </div>
              </details>
            )}
            {prop.draft_draw && (
              <div className="small faint" style={{ marginTop: 3 }}>
                draft draw: {prop.draft_draw.greedy ? "greedy argmax (no RNG)" : `u=${num(prop.draft_draw.u, 6)}, interval ${JSON.stringify(prop.draft_draw.interval)}, rank ${prop.draft_draw.rank}`}
              </div>
            )}
            {dec && (
              <div className="small" style={{ marginTop: 3 }}>
                decision: <b>{dec.accepted ? "accepted" : "rejected → correction"}</b> · rule: {dec.rule}
                {dec.correction && <> · correction {tokenLabel(dec.correction.text, dec.correction.token_id)} from {dec.correction.source} ({num(dec.correction.append_ms, 4)} ms append)</>}
                {dec.residual && <> · residual positive mass {num(dec.residual.positive_mass, 5)} ({dec.residual.source}{dec.residual.fallback ? ", fallback" : ""}){dec.residual.draw && !dec.residual.draw.greedy ? ` · residual u=${num(dec.residual.draw.u, 6)}` : dec.residual.draw?.greedy ? " · greedy target correction (no residual RNG)" : ""}</>}
                {dec.rollback && <> · rollback kept {dec.rollback.keep_slots} slots, removed {dec.rollback.removed_count}</>}
                {dec.stop_reason && <> · stop: <b>{dec.stop_reason}</b></>}
              </div>
            )}
            {dec?.cache_parity && (
              <div className="small faint">
                cache parity after decision: {dec.cache_parity.ok ? "ok" : "FAILED"} · target logit Δ {num(dec.cache_parity.target_logit_max_abs_diff, 4)} · draft logit Δ {num(dec.cache_parity.draft_logit_max_abs_diff, 4)} · target K/V Δ {num(dec.cache_parity.target_cache_max_abs_diff, 4)} · draft K/V Δ {num(dec.cache_parity.draft_cache_max_abs_diff, 4)} · slots {dec.cache_parity.target_cache_slots}/{dec.cache_parity.draft_cache_slots}
              </div>
            )}
          </div>
        );
      })}
      {bonus && (
        <div data-testid={`speculate-bonus-${round.round_index}`} style={{ marginTop: 8, paddingTop: 8, borderTop: "1px dashed var(--border)" }}>
          <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
            <b>bonus token</b>
            <span className="pill">{tokenLabel(bonus.text, bonus.token_id)}</span>
            <Pill label="p(bonus)" value={num(bonus.prob, 5)} />
            <Pill label="policy" value={bonus.policy_mode} />
            {bonus.draw?.greedy ? <span className="pill">greedy argmax</span> : <Pill label="u" value={num(bonus.draw?.u, 5)} />}
            {bonus.stop_reason && <span className="pill warn">stop: {bonus.stop_reason}</span>}
            <Pill label="append ms" value={num(bonus.append_ms, 4)} />
          </div>
          <div className="row" style={{ alignItems: "stretch", gap: 8, marginTop: 6, flexWrap: "wrap" }}>
            <DistBars title="target p_K (bonus source)" dist={bonus.distribution} chosenId={bonus.token_id} tone="var(--accent)" testid={`speculate-bonus-dist-${round.round_index}`} />
          </div>
          {bonus.cache_parity && (
            <div className="small faint" style={{ marginTop: 3 }}>
              cache parity after bonus append: {bonus.cache_parity.ok ? "ok" : "FAILED"} · max Δ {num(Math.max(Number(bonus.cache_parity.target_cache_max_abs_diff ?? 0), Number(bonus.cache_parity.draft_cache_max_abs_diff ?? 0), Number(bonus.cache_parity.target_logit_max_abs_diff ?? 0), Number(bonus.cache_parity.draft_logit_max_abs_diff ?? 0)), 4)}
            </div>
          )}
        </div>
      )}
      {!bonus && !round.decisions?.some((d: AnyRec) => d.stop_reason) && round.parity && (
        <div className="small faint" style={{ marginTop: 4 }}>last parity ok={String(round.parity.ok)} · committed {engine?.cache?.committed_tokens}</div>
      )}
    </div>
  );
}

export function SpeculateWorkbench() {
  const [data, setData] = useState<AnyRec | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [draftId, setDraftId] = useState("");
  const [prompt, setPrompt] = useState("The capital of");
  const [blockSize, setBlockSize] = useState(4);
  const [maxTokens, setMaxTokens] = useState(12);
  const [draftMode, setDraftMode] = useState<"greedy" | "sample">("greedy");
  const [draftTemp, setDraftTemp] = useState(0.8);
  const [draftSeed, setDraftSeed] = useState(42);
  const [targetMode, setTargetMode] = useState<"greedy" | "sample">("greedy");
  const [targetTemp, setTargetTemp] = useState(0.8);
  const [targetSeed, setTargetSeed] = useState(1337);
  const [forceReject, setForceReject] = useState(false);
  const [forceAt, setForceAt] = useState(0);
  const [ignoreEos, setIgnoreEos] = useState(false);
  const [parityCheck, setParityCheck] = useState(true);

  const refresh = useCallback(async () => {
    try {
      const d = await api.get<AnyRec>("/speculate/state");
      setData(d);
    } catch (e: any) {
      setError(errText(e));
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);

  const catalog: AnyRec[] = useMemo(() => (Array.isArray(data?.catalog) ? data!.catalog : []), [data]);
  const compatible = useMemo(() => catalog.filter((c) => c.compatible), [catalog]);

  useEffect(() => {
    if (!draftId && catalog.length > 0) {
      const act = catalog.find((c) => c.is_active_target && c.compatible);
      const first = compatible[0];
      setDraftId(String((act || first || catalog[0] || {}).id || ""));
    } else if (draftId && catalog.length > 0 && !catalog.some((c) => String(c.id) === draftId)) {
      const act = catalog.find((c) => c.is_active_target && c.compatible) || compatible[0] || catalog[0];
      setDraftId(String(act?.id || ""));
    }
  }, [catalog, compatible, draftId]);

  const limits = data?.limits || {};
  const engine: AnyRec | null = data?.engine || null;
  const selected = catalog.find((c) => String(c.id) === draftId) || null;
  const memory = data?.memory || null;
  const projectedSelected = useMemo(() => {
    if (!selected || !data?.target) return null;
    const total = Number(data.target.estimated_allocation_bytes || 0) + Number(selected.estimated_allocation_bytes || 0);
    return { total, limit: Number(limits.resident_bytes_limit || 0), over: total > Number(limits.resident_bytes_limit || 0) };
  }, [selected, data, limits]);

  const post = useCallback(async (label: string, path: string, body: AnyRec) => {
    setBusy(label);
    setError(null);
    setNotice(null);
    try {
      const r = await api.post<AnyRec>(path, body);
      setData(r);
      setNotice(`${label} ok`);
      return r;
    } catch (e: any) {
      setError(errText(e));
      return null;
    } finally {
      setBusy(null);
    }
  }, []);

  const start = () => post("start", "/speculate/start", {
    draft_model_id: draftId,
    prompt,
    block_size: Number(blockSize),
    max_tokens: Number(maxTokens),
    draft_policy: { mode: draftMode, temperature: Number(draftTemp), seed: Number(draftSeed) },
    target_policy: { mode: targetMode, temperature: Number(targetTemp), seed: Number(targetSeed) },
    force_reject_at: forceReject ? Number(forceAt) : null,
    ignore_eos: ignoreEos,
    parity_check: parityCheck,
  });
  const step = () => post("step", "/speculate/step", {});
  const run = () => post("run", "/speculate/run", { max_steps: 256 });
  const reset = (unloadDraft: boolean) => post(unloadDraft ? "reset + unload draft" : "reset", "/speculate/reset", { unload_draft: unloadDraft });
  const checkParity = () => post("parity", "/speculate/parity", {});
  const cancel = async () => {
    try {
      const r = await api.post<AnyRec>("/speculate/cancel", {});
      setNotice(r.cancelled ? "cancellation requested; stops at next phase/decision boundary" : (r.note || "nothing to cancel"));
    } catch (e: any) {
      setError(errText(e));
    }
  };

  const rounds = useMemo(() => {
    const list: AnyRec[] = Array.isArray(engine?.rounds) ? [...engine!.rounds] : [];
    if (engine?.current_round) list.push(engine.current_round);
    return list;
  }, [engine]);

  const metrics = engine?.metrics || {};
  const streams = engine?.streams || {};
  const cache = engine?.cache || {};
  const output = engine?.output || { tokens: [], text: "", count: 0 };

  if (data && !data.available) {
    return (
      <div data-testid="speculate-workbench">
        <Card title="Step through speculative decoding" info="speculative_decoding" hint="ticket 52">
          <div className="empty" data-testid="speculate-unavailable">Speculative decoding is unavailable: {data.reason || "model unloaded"}. Load a compatible local model first.</div>
        </Card>
      </div>
    );
  }

  return (
    <div data-testid="speculate-workbench">
      <Card
        title="Step through speculative decoding"
        info="speculative_decoding"
        hint="bounded draft block · target verification · exact residual correction · independent caches/RNG"
      >
        <p className="small">
          Propose up to {limits.max_block_size ?? 16} draft tokens from a compatible local draft model, verify them with the target model,
          accept greedy agreement or stochastic <code>min(1, p/q)</code>, resample disagreements from the normalized positive residual
          <code> max(0, p − q)</code>, and emit one bonus token after a fully accepted block. The engine is manually stepped and is paused at every
          decision; nothing runs while paused.
        </p>

        <div className="row small" style={{ gap: 6, flexWrap: "wrap" }} data-testid="speculate-memory">
          <span className="pill">target <b>{data?.target?.model_id ?? "—"}</b> ({data?.target?.params ?? 0} params, rev {data?.model_revision})</span>
          <span className="pill">tokenizer {shortHash(data?.target?.tokenizer_fingerprint, 18)} · vocab {data?.target?.vocab_size}</span>
          <span className="pill">memory limit {Math.round((limits.resident_bytes_limit ?? 0) / (1024 * 1024))} MiB ({limits.resident_limit_env || "LAB_SPEC_MAX_TOTAL_BYTES"})</span>
          <Pill label="target est" value={`${num((data?.target?.estimated_allocation_bytes ?? 0) / (1024 * 1024), 4)} MiB`} />
          {selected && <Pill label="selected draft est" value={`${num((selected.estimated_allocation_bytes ?? 0) / (1024 * 1024), 4)} MiB`} />}
          {projectedSelected && (
            <span className={`pill ${projectedSelected.over ? "warn" : ""}`} data-testid="speculate-projected-memory">
              projected total {num(projectedSelected.total / (1024 * 1024), 4)} MiB / {num(projectedSelected.limit / (1024 * 1024), 4)} MiB {projectedSelected.over ? "· exceeds limit (start will reject before loading)" : "· within limit"}
            </span>
          )}
          {data?.draft && <Pill label="loaded draft" value={`${data.draft.model_id} (${num((data.draft.estimated_allocation_bytes ?? 0) / (1024 * 1024), 4)} MiB est)`} />}
          {memory?.draft_live_tensor_bytes !== null && memory?.draft_live_tensor_bytes !== undefined && <Pill label="draft live tensors" value={`${num(memory.draft_live_tensor_bytes / (1024 * 1024), 4)} MiB`} />}
        </div>

        <div className="grid2" style={{ marginTop: 10, alignItems: "start" }}>
          <div className="col">
            <Field label="draft model (compatible with this target and common tokenizer)" info="draft_model">
              <select className="input" data-testid="speculate-draft-select" value={draftId} onChange={(e) => setDraftId(e.target.value)} aria-label="Draft model">
                {catalog.map((c) => (
                  <option key={c.id} value={c.id} disabled={!c.compatible}>
                    {c.id}{c.is_active_target ? " (active target copy)" : ""}{c.compatible ? "" : " — incompatible"}{c.would_exceed_memory_limit ? " — over memory limit" : ""}
                  </option>
                ))}
              </select>
            </Field>
            {selected?.is_active_target && <div className="small faint">Selecting the active target id clones its current live weights into a separate draft model/cache/RNG (identical-policy check).</div>}
            {selected && !selected.compatible && (
              <div className="small" style={{ color: "var(--warn, #b45309)" }} data-testid="speculate-incompatible-reasons">
                Incompatible: {(selected.reasons || []).map((r: AnyRec) => `${r.code}: ${r.message}`).join(" · ")}
              </div>
            )}
            <Field label="prompt" info="prompt">
              <textarea className="input" rows={2} data-testid="speculate-prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)} aria-label="Speculative prompt" />
            </Field>
            <div className="grid3">
              <Field label={`block size (1–${limits.max_block_size ?? 16})`} info="block_size">
                <input className="input num" data-testid="speculate-block-size" type="number" min={1} max={limits.max_block_size ?? 16} value={blockSize} onChange={(e) => setBlockSize(Number(e.target.value))} />
              </Field>
              <Field label={`max tokens (1–${limits.max_tokens ?? 64})`} info="max_tokens">
                <input className="input num" data-testid="speculate-max-tokens" type="number" min={1} max={limits.max_tokens ?? 64} value={maxTokens} onChange={(e) => setMaxTokens(Number(e.target.value))} />
              </Field>
              <Field label="force reject at draft position" info="rollback">
                <div className="row" style={{ gap: 4 }}>
                  <Check label="force" checked={forceReject} onChange={setForceReject} />
                  <input className="input num" data-testid="speculate-force-at" type="number" min={0} max={Math.max(0, blockSize - 1)} disabled={!forceReject} value={forceAt} onChange={(e) => setForceAt(Number(e.target.value))} />
                </div>
              </Field>
            </div>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <Check label="ignore EOS (keep going)" checked={ignoreEos} onChange={setIgnoreEos} />
              <Check label="fresh-recompute cache parity on rollback/bonus" checked={parityCheck} onChange={setParityCheck} />
            </div>
          </div>

          <div className="col">
            <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: 8 }}>
              <b className="small">Draft policy</b>
              <div className="row" style={{ gap: 8, flexWrap: "wrap", marginTop: 4 }}>
                <Seg value={draftMode} onChange={(v) => setDraftMode(v as "greedy" | "sample")} label="Draft mode" options={[{ v: "greedy", l: "greedy" }, { v: "sample", l: "sample" }]} />
                <Field label="temperature"><input className="input num" type="number" step={0.05} min={0.05} max={10} disabled={draftMode === "greedy"} value={draftTemp} onChange={(e) => setDraftTemp(Number(e.target.value))} /></Field>
                <Field label="seed"><input className="input num" data-testid="speculate-draft-seed" type="number" value={draftSeed} onChange={(e) => setDraftSeed(Number(e.target.value))} /></Field>
              </div>
            </div>
            <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: 8, marginTop: 8 }}>
              <b className="small">Target policy</b>
              <div className="row" style={{ gap: 8, flexWrap: "wrap", marginTop: 4 }}>
                <Seg value={targetMode} onChange={(v) => setTargetMode(v as "greedy" | "sample")} label="Target mode" options={[{ v: "greedy", l: "greedy" }, { v: "sample", l: "sample" }]} />
                <Field label="temperature"><input className="input num" type="number" step={0.05} min={0.05} max={10} disabled={targetMode === "greedy"} value={targetTemp} onChange={(e) => setTargetTemp(Number(e.target.value))} /></Field>
                <Field label="seed"><input className="input num" data-testid="speculate-target-seed" type="number" value={targetSeed} onChange={(e) => setTargetSeed(Number(e.target.value))} /></Field>
              </div>
            </div>
            <div className="row" style={{ gap: 6, marginTop: 8, flexWrap: "wrap" }}>
              <button className="btn primary" data-testid="speculate-start" disabled={busy !== null || !selected?.compatible || !!engine} onClick={() => void start()}>Start engine</button>
              <button className="btn" data-testid="speculate-step" disabled={busy !== null || !engine || !!engine?.completed} onClick={() => void step()}>Step {engine ? `(${engine.phase})` : ""}</button>
              <button className="btn" data-testid="speculate-run" disabled={busy !== null || !engine || !!engine?.completed} onClick={() => void run()}>Run to completion</button>
              <button className="btn danger" data-testid="speculate-cancel" disabled={busy !== "run"} onClick={() => void cancel()}>Cancel run</button>
              <button className="btn ghost" data-testid="speculate-parity" disabled={busy !== null || !engine || !!engine?.completed} onClick={() => void checkParity()}>Check cache parity</button>
              <button className="btn ghost" data-testid="speculate-reset" disabled={busy !== null || !engine} onClick={() => void reset(false)}>Reset engine</button>
              <button className="btn ghost" data-testid="speculate-unload-draft" disabled={busy !== null || !data?.draft || !!(engine && !engine?.completed)} onClick={() => void reset(true)}>Unload draft</button>
            </div>
            <div className="row small" style={{ marginTop: 6 }}>
              <Loading on={busy !== null} label={busy ? `${busy}…` : undefined} />
              {notice && <span className="pill" data-testid="speculate-notice">{notice}</span>}
            </div>
          </div>
        </div>
        <ErrorBox error={error} />

        <details style={{ marginTop: 8 }} data-testid="speculate-catalog">
          <summary className="small">Local catalog compatibility & memory estimates before loading ({catalog.length} model{catalog.length === 1 ? "" : "s"})</summary>
          <div style={{ overflowX: "auto", marginTop: 4 }}>
            <table className="table small">
              <thead><tr><th>id</th><th>source</th><th>compatible</th><th>vocab</th><th>params</th><th>est. alloc</th><th>projected total</th><th>reasons</th></tr></thead>
              <tbody>
                {catalog.map((c) => (
                  <tr key={c.id} data-testid={`speculate-cat-${c.id}`}>
                    <td className="mono">{c.id}{c.is_active_target ? " (active)" : ""}</td>
                    <td>{c.source}</td>
                    <td>{c.compatible ? "yes" : "no"}</td>
                    <td className="num">{c.vocab_size ?? "—"}</td>
                    <td className="num">{c.params ?? 0}</td>
                    <td className="num">{num((c.estimated_allocation_bytes ?? 0) / (1024 * 1024), 2)} MiB</td>
                    <td className="num">{num((c.projected_total_estimated_bytes ?? 0) / (1024 * 1024), 2)} MiB{c.would_exceed_memory_limit ? " · over limit" : ""}</td>
                    <td>{(c.reasons || []).map((r: AnyRec) => `${r.code}`).join(", ") || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="small faint" style={{ marginTop: 3 }}>Memory estimates are derived inspect-before-load metadata (storage + fp32 compute estimate), not physical RSS. Loading a draft is refused before allocation if target + draft would exceed the limit; the active target is untouched.</div>
        </details>

        {data?.last_discarded && (
          <div className="small" data-testid="speculate-last-discarded" style={{ marginTop: 6 }}>
            <span className="pill warn">released stale state: {data.last_discarded.reason} {data.last_discarded.previous_model_revision !== undefined ? `(rev ${data.last_discarded.previous_model_revision} → ${data.last_discarded.current_model_revision})` : ""}</span>
          </div>
        )}
      </Card>

      {engine && (
        <Card
          title={`Speculative engine ${engine.engine_id}`}
          info="acceptance_rate"
          hint={`phase: ${engine.phase} · paused at decision boundaries`}
        >
          <div className="row small" style={{ gap: 6, flexWrap: "wrap" }} data-testid="speculate-status">
            <span className="pill" data-testid="speculate-phase">phase <b>{engine.phase}</b></span>
            {engine.stop_reason && <span className="pill warn" data-testid="speculate-stop-reason">stop: <b>{engine.stop_reason}</b></span>}
            <span className="pill">next: {engine.next_step_description}</span>
            <Pill label="model revision" value={engine.binding?.model_revision} />
            <Pill label="engine model version" value={engine.binding?.model_version} />
            <Pill label="draft" value={`${engine.binding?.draft_model_id} (${engine.binding?.draft_source})`} />
            <Pill label="target weights" value={shortHash(engine.binding?.target_weights_fingerprint)} />
            <Pill label="draft weights" value={shortHash(engine.binding?.draft_weights_fingerprint)} />
          </div>
          <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }} data-testid="speculate-metrics">
            <Pill label="acceptance rate" value={metrics.acceptance_rate === null || metrics.acceptance_rate === undefined ? "—" : pct(metrics.acceptance_rate, 1)} testid="speculate-acceptance-rate" />
            <Pill label="accepted / proposed" value={`${metrics.accepted_draft_tokens ?? 0}/${metrics.proposed_draft_tokens ?? 0}`} />
            <Pill label="rejected positions" value={metrics.rejected_positions ?? 0} />
            <Pill label="emitted" value={metrics.emitted_tokens ?? 0} />
            <Pill label="corrections" value={metrics.correction_tokens ?? 0} />
            <Pill label="bonus" value={metrics.bonus_tokens ?? 0} />
            <Pill label="draws draft/target" value={`${metrics.draft_draws ?? 0}/${metrics.target_draws ?? 0}`} />
            <Pill label="rollbacks" value={`${metrics.rollback_count ?? 0} (${metrics.rollback_tokens_discarded ?? 0} tok discarded)`} testid="speculate-rollback" />
            <Pill label="steps" value={metrics.steps ?? 0} />
            <Pill label="draft fwd ms" value={num(metrics.draft_forward_ms, 5)} />
            <Pill label="target fwd ms" value={num(metrics.target_forward_ms, 5)} />
            <Pill label="decision ms" value={num(metrics.decision_ms, 5)} />
            <Pill label="rollback ms" value={num(metrics.rollback_ms, 5)} />
            <Pill label="parity ms" value={num(metrics.parity_check_ms, 5)} />
            <Pill label="total step ms" value={num(metrics.total_step_ms, 5)} testid="speculate-total-ms" />
            <Pill label="parity checks / failures" value={`${metrics.parity_checks ?? 0}/${metrics.parity_failures ?? 0}`} />
          </div>
          <div className="small faint" style={{ marginTop: 3 }}>
            Acceptance rate = {metrics.acceptance_rate_definition || "accepted draft tokens / proposed draft tokens"}. Timings are measured wall-clock milliseconds around Python/PyTorch calls; user pause time is excluded and no speedup is guaranteed.
          </div>

          <div className="grid2" style={{ marginTop: 10, alignItems: "start" }}>
            <div>
              <div className="label">Output ({output.count ?? 0} token(s), not committed to live session)</div>
              <div className="row" style={{ gap: 4, flexWrap: "wrap", marginTop: 4 }} data-testid="speculate-output">
                {output.tokens?.length ? output.tokens.map((t: AnyRec) => (
                  <span key={t.index} className="pill mono" style={{ borderColor: sourceTone(t.source), borderWidth: 1, borderStyle: "solid" }} title={`${t.source} · round ${t.round}`} data-testid={`speculate-out-${t.index}`}>
                    {tokenLabel(t.text, t.token_id)} <span className="faint">{t.source}</span>
                  </span>
                )) : <span className="faint small">no emitted tokens yet</span>}
              </div>
              <div className="small" style={{ marginTop: 4 }} data-testid="speculate-output-text">decoded: <span className="mono">{JSON.stringify(output.text || "")}</span></div>
              <div className="label" style={{ marginTop: 8 }}>Prompt ({engine.prompt?.count ?? 0} tokens)</div>
              <div className="small mono" style={{ wordBreak: "break-word" }} data-testid="speculate-prompt-info">{JSON.stringify(engine.prompt?.text || "")} · ids {JSON.stringify((engine.prompt?.ids || []).slice(0, 16))}{(engine.prompt?.ids || []).length > 16 ? "…" : ""}</div>
              <div className="label" style={{ marginTop: 8 }}>Config</div>
              <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                <Pill label="block size" value={engine.config?.block_size} />
                <Pill label="max tokens" value={engine.config?.max_tokens} />
                <Pill label="draft policy" value={`${engine.config?.draft_policy?.mode}${engine.config?.draft_policy?.mode === "sample" ? ` T=${engine.config.draft_policy.temperature}` : ""} seed ${engine.config?.draft_policy?.seed}`} />
                <Pill label="target policy" value={`${engine.config?.target_policy?.mode}${engine.config?.target_policy?.mode === "sample" ? ` T=${engine.config.target_policy.temperature}` : ""} seed ${engine.config?.target_policy?.seed}`} />
                <Pill label="force reject at" value={engine.config?.force_reject_at === null || engine.config?.force_reject_at === undefined ? "off" : engine.config.force_reject_at} />
                <Pill label="ignore EOS" value={String(engine.config?.ignore_eos)} />
                <Pill label="parity check" value={String(engine.config?.parity_check)} />
                <Pill label="stop ids" value={JSON.stringify(engine.stop_ids || [])} />
                <Pill label="max positions" value={engine.max_positions ?? "unbounded"} />
              </div>
            </div>
            <div>
              <div className="label">Independent RNG streams</div>
              <div className="grid2" style={{ gap: 6, marginTop: 4 }}>
                <div className="small" style={{ border: "1px solid var(--border)", borderRadius: 8, padding: 6 }}>
                  <b>draft stream</b><br />seed {streams.draft?.seed}<br />draws {streams.draft?.draws}<br />digest <span className="mono">{shortHash(streams.draft?.digest, 18)}</span>
                </div>
                <div className="small" style={{ border: "1px solid var(--border)", borderRadius: 8, padding: 6 }}>
                  <b>target stream</b><br />seed {streams.target?.seed}<br />draws {streams.target?.draws}<br />digest <span className="mono">{shortHash(streams.target?.digest, 18)}</span>
                </div>
              </div>
              <div className="small faint" style={{ marginTop: 3 }}>
                separate torch.Generator objects; distinct seeds: {String(streams.distinct_seeds)}. Streams are labelled independent from the live session sampler.
              </div>
              <div className="label" style={{ marginTop: 8 }}>Independent KV caches</div>
              <div className="grid2" style={{ gap: 6, marginTop: 4 }}>
                <div className="small" style={{ border: "1px solid var(--border)", borderRadius: 8, padding: 6 }} data-testid="speculate-cache-target">
                  <b>target cache</b><br />slots {cache.target?.slots} · committed {cache.target?.committed_tokens} · staged {cache.target?.staged_slots}<br />bytes {cache.target?.bytes} · version {cache.target?.version}<br />digest <span className="mono">{shortHash(cache.target?.digest, 18)}</span>
                </div>
                <div className="small" style={{ border: "1px solid var(--border)", borderRadius: 8, padding: 6 }} data-testid="speculate-cache-draft">
                  <b>draft cache</b><br />slots {cache.draft?.slots} · committed {cache.draft?.committed_tokens} · staged {cache.draft?.staged_slots}<br />bytes {cache.draft?.bytes} · version {cache.draft?.version}<br />digest <span className="mono">{shortHash(cache.draft?.digest, 18)}</span>
                </div>
              </div>
              <div className="small faint" style={{ marginTop: 3 }}>
                committed tokens {cache.committed_tokens} · staged block tokens {cache.staged_block_len}. Staged slots are proposed/verified tokens not yet committed; rejection truncates both caches and appends the correction token through real forwards.
              </div>
              {engine.last_parity && (
                <div className="small" data-testid="speculate-parity-result" style={{ marginTop: 6 }}>
                  <b>last cache parity:</b> <span className={engine.last_parity.ok ? "" : "warn"}>{engine.last_parity.ok ? "ok" : "FAILED"}</span> · target logit Δ {num(engine.last_parity.target_logit_max_abs_diff, 5)} · draft logit Δ {num(engine.last_parity.draft_logit_max_abs_diff, 5)} · target K/V Δ {num(engine.last_parity.target_cache_max_abs_diff, 5)} · draft K/V Δ {num(engine.last_parity.draft_cache_max_abs_diff, 5)} · distinct ids {String(engine.last_parity.token_ids_match)} · {num(engine.last_parity.measured_ms, 4)} ms
                </div>
              )}
              {engine.cancellation?.last_run && (
                <div className="small" style={{ marginTop: 4 }}>
                  <span className="pill">last run: {engine.cancellation.last_run.steps} step(s), cancelled={String(engine.cancellation.last_run.cancelled)}, completed={String(engine.cancellation.last_run.completed)}</span>
                </div>
              )}
            </div>
          </div>

          <div className="label" style={{ marginTop: 10 }}>Rounds and per-prefix proposal/target distributions ({rounds.length})</div>
          <div className="col" style={{ gap: 8, marginTop: 4 }} data-testid="speculate-rounds">
            {rounds.length === 0 && <span className="small faint">Click Step to prefill both caches, then propose/verify/decide one decision at a time.</span>}
            {rounds.map((rnd) => <RoundCard key={`${rnd.round_index}-${rnd.completed ? "done" : "active"}`} round={rnd} engine={engine} />)}
          </div>

          <details style={{ marginTop: 8 }} data-testid="speculate-history">
            <summary className="small">Step history ({engine.history?.length ?? 0} step(s))</summary>
            <div className="scroll-x"><table className="table small">
              <thead><tr><th>step</th><th>phase</th><th>op</th><th>round</th><th>measured ms</th></tr></thead>
              <tbody>
                {(engine.history || []).slice(-16).map((h: AnyRec) => (
                  <tr key={h.step}><td className="num">{h.step}</td><td>{h.phase}</td><td>{h.op}</td><td className="num">{h.round ?? "—"}</td><td className="num">{num(h.measured_ms, 4)}</td></tr>
                ))}
              </tbody>
            </table></div>
          </details>
        </Card>
      )}

      <Card title="Rules, prohibited sampler combinations and memory limits" info="residual_distribution" hint="ticket 52 definitions" style={{ marginTop: 14 }}>
        <div className="grid2" style={{ alignItems: "start" }}>
          <div className="col">
            <div className="label">Exact steps</div>
            <ol className="small" style={{ marginTop: 4 }}>
              <li>Draft proposes up to <b>block_size</b> tokens sequentially with its own cache and RNG stream: q = greedy argmax or temperature softmax over the full shared vocabulary. Stop proposing at a draft EOS/0 stop token.</li>
              <li>Target verifies the whole block in one forward pass; p<sub>i</sub> is the policy distribution at prefix i and p<sub>K</sub> is the bonus source after the block.</li>
              <li>Greedy: accept iff draft token equals target argmax; first disagreement emits the target argmax as correction and discards the remaining suffix.</li>
              <li>Stochastic: accept with probability min(1, p(x)/q(x)) using a target uniform draw; on rejection sample the correction from normalized positive residual max(0, p − q) / Σ max(0, p − q).</li>
              <li>Fully accepted block emits one bonus token from p<sub>K</sub>; accepted EOS/0 short-circuits with no bonus token.</li>
              <li>Both caches roll back to the accepted prefix, correction/bonus tokens are appended through real forwards, and parity is checked against a fresh full recompute.</li>
            </ol>
            <div className="small faint" style={{ marginTop: 4 }}>
              Authoritative: logits, policy probabilities, acceptance ratios, residual normalization and cache parity (Python/PyTorch). Derived: top-k bars, omitted tails, acceptance rate, rollbacks, memory estimates. Sampled: draft tokens, accept/reject uniforms, residual corrections and bonus tokens with recorded draws. Measured: wall-clock timings excluding user pause time. Prohibited combinations below.
            </div>
          </div>
          <div className="col">
            <div className="label">Prohibited sampler combinations</div>
            <ul className="small" style={{ marginTop: 4 }}>
              {(data?.prohibited_combinations || []).map((p: AnyRec) => (
                <li key={p.code}><b>{p.code}</b> ({p.fields.join(", ")}): {p.reason}</li>
              ))}
              <li><b>Mismatched models</b>: draft and target must be causal local decoders sharing tokenizer fingerprint, vocabulary size, tokenizer size and EOS id; encoder, encoder-decoder and state-space models are rejected.</li>
              <li><b>Memory</b>: target + draft estimated allocation must fit within <code>LAB_SPEC_MAX_TOTAL_BYTES</code> before loading; a failed check loads nothing and leaves the target untouched. Drafts are released on model swap, workspace expiry, binding change or explicit unload.</li>
            </ul>
            <div className="small faint" style={{ marginTop: 4 }}>
              Definitions download: <a href="/api/speculate/definitions?download=1" target="_blank" rel="noreferrer">/api/speculate/definitions?download=1</a>. Limits: block ≤ {limits.max_block_size}, tokens ≤ {limits.max_tokens}, prompt tokens ≤ {limits.max_prompt_tokens}. Only token EOS/0 stops are used; text stop strings are prohibited. No speedup is guaranteed.
            </div>
          </div>
        </div>
        <Explain title="Why exact stochastic speculative decoding works">
          <p>For one position, draw a draft token x from q. Accept it with probability min(1, p(x)/q(x)); otherwise sample from the residual r(v) ∝ max(0, p(v) − q(v)). The probability of emitting token v is min(p(v), q(v)) + (Σ<sub>u</sub> max(0, q(u) − p(u))) · r(v) = min(p, q) + max(0, p − q) = p(v). Independent uniform streams keep draft proposals and target acceptance/residual draws separate; cache rollback only discards the unaccepted suffix so the next round starts from the exact committed prefix.</p>
        </Explain>
      </Card>
    </div>
  );
}
