import React, { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { Check, ErrorBox, Field, Seg } from "../components/ui";
import { Info } from "../components/Info";
import "./parallel.css";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error || e?.error;
  if (!err) return String(e?.message || e || "request failed");
  const d = err?.details || {};
  const reason = d.reason ? ` (${d.reason})` : "";
  const field = d.field ? ` @ ${d.field}` : "";
  return `${err.code || "error"}${reason}${field}: ${err.message || e?.data?.detail || "request failed"}`;
}

function numf(v: any, digits = 4): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e6 || a < 1e-4) return n.toExponential(Math.max(2, digits - 2));
  return Number(n.toPrecision(digits)).toString();
}

function bytesf(v: any): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  if (Math.abs(n) >= 1024 * 1024) return `${numf(n / (1024 * 1024), 4)} MiB`;
  if (Math.abs(n) >= 1024) return `${numf(n / 1024, 4)} KiB`;
  return `${numf(n, 5)} B`;
}

function msf(v: any): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return `${numf(n, 4)} ms`;
}

function Pill({ children, tone, title, testid }: { children: React.ReactNode; tone?: string; title?: string; testid?: string }) {
  return <span className={`pill${tone ? ` ${tone}` : ""}`} title={title} data-testid={testid}>{children}</span>;
}

function parityLine(p: AnyRec | null | undefined): string {
  if (!p) return "—";
  return `max |Δ| ${numf(p.max_abs_diff, 6)} · max rel ${numf(p.max_rel_diff, 5)} · allclose ${String(p.allclose)} · finite ${String(p.all_finite)}`;
}

function TimelineBars({ timeline }: { timeline: AnyRec | null | undefined }) {
  if (!timeline) return null;
  const ranks: AnyRec[] = timeline.ranks || [];
  const max = Math.max(1, ...ranks.flatMap((r) => (r.events || []).map((e: AnyRec) => Number(e.end_units) || 0)), Number(timeline.makespan_units) || 0);
  return (
    <div className="pl-timeline" data-testid="parallel-timeline">
      <div className="pl-timeline-head small">
        <b>Virtual rank timeline</b> — <Pill tone="warn">simulated</Pill> cost units (not wall-clock, one CPU process) · makespan {numf(timeline.makespan_units, 4)} units
      </div>
      {ranks.map((r) => (
        <div key={r.rank} className="pl-rank-row">
          <span className="pl-rank-label mono">rank {r.rank}</span>
          <div className="pl-rank-track">
            {(r.events || []).map((e: AnyRec, i: number) => {
              const left = (Number(e.start_units) / max) * 100;
              const width = Math.max(0, ((Number(e.end_units) - Number(e.start_units)) / max) * 100);
              return (
                <div
                  key={i}
                  className={`pl-rank-bar ${e.kind === "all_reduce" ? "pl-bar-comm" : e.kind === "wait" ? "pl-bar-wait" : "pl-bar-compute"}`}
                  style={{ left: `${left}%`, width: `${Math.max(width, 1)}%` }}
                  title={`${e.label} [${numf(e.start_units, 3)}–${numf(e.end_units, 3)} simulated units]`}
                />
              );
            })}
          </div>
          <span className="small faint pl-rank-meta">
            busy {numf(r.busy_units, 3)} · wait {numf(r.wait_units, 3)} · total {numf(r.total_units, 3)}
          </span>
        </div>
      ))}
      <div className="small faint" style={{ marginTop: 3 }}>{timeline.cost_model}</div>
    </div>
  );
}

function PipelineTimeline({ schedule }: { schedule: AnyRec | null | undefined }) {
  if (!schedule) return null;
  const stages: AnyRec[] = schedule.stages || [];
  const makespan = Math.max(1, Number(schedule.makespan_units) || 1);
  return (
    <div className="pl-timeline" data-testid="parallel-pipeline-timeline">
      <div className="pl-timeline-head small">
        <b>Pipeline schedule</b> — <Pill tone="warn">simulated</Pill> cost units · makespan {numf(schedule.makespan_units, 4)} ·
        busy {numf(schedule.busy_units, 4)} · bubbles {numf(schedule.bubble_units, 4)} · utilization {numf((schedule.utilization || 0) * 100, 3)}%
        · transfer {schedule.transfer_units} unit/microbatch
      </div>
      {stages.map((st) => (
        <div key={st.rank} className="pl-rank-row">
          <span className="pl-rank-label mono">stage {st.rank}<br /><span className="faint">L{(st.layers || []).join(",")}</span></span>
          <div className="pl-rank-track">
            {(st.events || []).map((e: AnyRec, i: number) => {
              const left = (Number(e.start_units) / makespan) * 100;
              const width = Math.max(0, ((Number(e.end_units) - Number(e.start_units)) / makespan) * 100);
              const cls = e.kind === "send" ? "pl-bar-comm" : e.kind === "bubble" ? "pl-bar-bubble" : "pl-bar-compute";
              return (
                <div key={i} className={`pl-rank-bar ${cls}`} style={{ left: `${left}%`, width: `${Math.max(width, 1.5)}%` }}
                  title={`${e.kind} · ${e.label} · mb${e.microbatch ?? ""} · ${numf(e.start_units, 3)}–${numf(e.end_units, 3)} simulated units`}>
                  {e.kind === "compute" ? `mb${e.microbatch}` : e.kind === "send" ? "send" : ""}
                </div>
              );
            })}
          </div>
          <span className="small faint pl-rank-meta">
            busy {numf(st.busy_units, 3)} · bubble {numf(st.bubble_units, 3)} · util {numf((st.utilization || 0) * 100, 3)}%
          </span>
        </div>
      ))}
      <div className="small faint" style={{ marginTop: 3 }}>{schedule.cost_model} · {schedule.note}</div>
    </div>
  );
}

function CollectivesTable({ collectives }: { collectives: AnyRec[] }) {
  if (!collectives || collectives.length === 0) return <span className="faint small">no collectives</span>;
  return (
    <div style={{ overflowX: "auto" }}>
      <table className="t small" data-testid="parallel-collectives">
        <thead>
          <tr><th>collective</th><th>kind / op</th><th>participants</th><th>shape · dtype</th><th style={{ textAlign: "right" }}>payload bytes</th><th style={{ textAlign: "right" }}>ring bytes (derived)</th><th>label</th></tr>
        </thead>
        <tbody>
          {collectives.map((c, i) => (
            <tr key={`${c.name}-${i}`}>
              <td>{c.name}</td><td>{c.kind}{c.op ? ` · ${c.op}` : ""}</td>
              <td className="mono">{(c.ranks || []).map((r: number) => `r${r}`).join(" ↔ ")}</td>
              <td className="mono">{JSON.stringify(c.shape)} · {c.dtype}</td>
              <td className="num" style={{ textAlign: "right" }}>{bytesf(c.payload_bytes)}</td>
              <td className="num" style={{ textAlign: "right" }}>{bytesf(c.ring_bytes)}</td>
              <td className="small">{c.kind_label || "derived"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function StorageBlock({ storage }: { storage: AnyRec | null | undefined }) {
  if (!storage) return null;
  const entries = Object.entries(storage).filter(([k]) => k !== "kind");
  return (
    <div data-testid="parallel-storage">
      <div className="small faint">Storage ({storage.kind})</div>
      <div className="rt-kv-grid">
        {entries.map(([k, v]: any) => {
          if (v === null || typeof v !== "object") return null;
          const byteKeys = Object.entries(v).filter(([kk, vv]) => kk.includes("bytes") && typeof vv === "number");
          return (
            <div key={k} className="pl-storage-card">
              <div className="small"><b>{k.replaceAll("_", " ")}</b> <span className="faint">· {v.placement || v.kind || ""}</span></div>
              {byteKeys.slice(0, 6).map(([kk, vv]) => (
                <div key={kk} className="small mono">{kk}: {bytesf(vv)} <span className="faint">({Number(vv).toLocaleString()} B)</span></div>
              ))}
              {(v.per_rank || v.per_stage_bytes) && Array.isArray(v.per_rank || v.per_stage_bytes) && (
                <div className="small mono">per rank/stage: {(v.per_rank || v.per_stage_bytes).map((x: any) => bytesf(x)).join(" · ")}</div>
              )}
              {v.note && <div className="small faint">{v.note}</div>}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function shardTable(parallel: AnyRec): React.ReactNode {
  const mode = parallel.mode;
  const ranks: AnyRec[] = parallel.ranks_detail || [];
  if (mode === "pipeline") {
    const stages: AnyRec[] = parallel.stages || [];
    return (
      <div className="scroll-x"><table className="t small" data-testid="parallel-shards">
        <thead><tr><th>stage / rank</th><th>layers</th><th>layer count</th><th>parameter bytes</th></tr></thead>
        <tbody>
          {stages.map((s, i) => (
            <tr key={s.rank}>
              <td className="mono">stage {s.rank}</td>
              <td className="mono">L{(s.layer_indices || []).join(", ")}</td>
              <td>{s.layer_count}</td>
              <td className="num">{bytesf((parallel.storage?.parameters?.per_stage_bytes || [])[i])}</td>
            </tr>
          ))}
        </tbody>
      </table></div>
    );
  }
  return (
    <div style={{ overflowX: "auto" }}>
      <table className="t small" data-testid="parallel-shards">
        <thead>
          <tr>
            <th>rank</th>
            {mode === "data" ? <><th>rows</th><th>batch rows</th><th>valid tokens</th><th>weight frac</th></>
              : <><th>feature range</th><th>shard size</th><th>W_up shard</th><th>W_down shard</th><th>h shape</th></>}
            <th>parameter bytes</th><th>activation / logits shape</th>
          </tr>
        </thead>
        <tbody>
          {ranks.map((r) => (
            <tr key={r.rank}>
              <td className="mono">rank {r.rank}</td>
              {mode === "data" ? (
                <>
                  <td className="mono">rows {JSON.stringify(r.row_range)}</td>
                  <td>{r.batch_rows}</td>
                  <td>{r.valid_tokens}</td>
                  <td>{numf(r.valid_weight_fraction, 4)}</td>
                  <td>{bytesf(parallel.storage?.parameters?.per_rank_bytes)}</td>
                  <td className="mono">{JSON.stringify(r.logits_shape)}</td>
                </>
              ) : (
                <>
                  <td className="mono">{JSON.stringify(r.feature_range)}</td>
                  <td>{r.shard_size}</td>
                  <td className="mono">{JSON.stringify(r.weight_shapes?.W_up_shard)}</td>
                  <td className="mono">{JSON.stringify(r.weight_shapes?.W_down_shard)}</td>
                  <td className="mono">{JSON.stringify(r.activation_h_shape)}</td>
                  <td>{bytesf(r.parameter_bytes)}</td>
                  <td className="mono">{JSON.stringify(r.activation_h_shape)} / {JSON.stringify(r.partial_output_shape)}</td>
                </>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ParallelResult({ parallel }: { parallel: AnyRec | null | undefined }) {
  if (!parallel) return null;
  const mode = parallel.mode;
  const p = parallel.parity || {};
  return (
    <div className="pl-result" data-testid="parallel-result" data-mode={mode}>
      <div className="rt-banners" style={{ marginBottom: 6 }}>
        <Pill tone={p.verified ? "ok" : "warn"} testid="parallel-parity-pill">
          {mode} parity {p.verified ? "verified" : "failed"}
        </Pill>
        {mode === "data" && (
          <>
            <Pill tone={parallel.gradients?.weighted_all_reduce?.parity_vs_reference?.allclose ? "ok" : "warn"}>
              valid-token-weighted gradients allclose: {String(parallel.gradients?.weighted_all_reduce?.parity_vs_reference?.allclose)}
            </Pill>
            <Pill>weighted Σvalid = {parallel.gradients?.weighted_all_reduce?.summed_valid_tokens} / {parallel.valid_tokens_total}</Pill>
          </>
        )}
        <Pill>{parallel.ranks} virtual ranks · {mode === "pipeline" ? `${parallel.shape?.layers} layers / ${parallel.shape?.microbatches} microbatches` : `${parallel.shape?.batch}×${parallel.shape?.seq_len} · hidden ${parallel.shape?.hidden}`}</Pill>
        <Pill tone="warn">rank/full timeline: simulated</Pill>
        <Pill>parity: measured</Pill>
        <Pill>bound to model_revision {parallel.model_revision} · {parallel.workspace_id?.slice(0, 12) ?? "—"}</Pill>
      </div>

      <div className="rt-grid2">
        <div>
          <div className="small"><b>Compared with one-rank reference (measured / authoritative)</b></div>
          <div className="small mono">
            {mode === "data" && (
              <>
                gathered outputs {JSON.stringify(parallel.gathered_outputs?.shape)}: {parityLine(parallel.gathered_outputs?.parity_vs_reference)}<br />
                weighted gradients: {parityLine(parallel.gradients?.weighted_all_reduce?.parity_vs_reference)}<br />
                <span className="faint">naive equal-rank average (derived, wrong when weights differ): {parityLine(parallel.gradients?.naive_equal_rank_average?.parity_vs_reference)}</span>
              </>
            )}
            {mode === "tensor" && (
              <>
                gathered output {JSON.stringify(parallel.output?.shape)}: {parityLine(parallel.output?.parity_vs_reference)}<br />
                concatenated h {JSON.stringify(parallel.intermediate?.gathered_h_shape)}: {parityLine(parallel.intermediate?.parity_vs_reference)}<br />
                <span className="faint">ff {parallel.shape?.ff} split into two shards of {parallel.shape?.shard_ff}; unsupported uneven partitions are rejected.</span>
              </>
            )}
            {mode === "pipeline" && (
              <>
                stacked microbatches {JSON.stringify(parallel.output?.shape)}: {parityLine(parallel.output?.parity_vs_reference)}<br />
                stage layers {JSON.stringify(parallel.stage_layers)} · reference layer order L{(parallel.reference?.layer_order || []).join(" → L")}<br />
                <span className="faint">uneven stage split supported when each stage owns ≥1 layer and stage_layers sums to layers.</span>
              </>
            )}
          </div>
          <div className="small" style={{ marginTop: 4 }}>
            real CPU wall time of this run: <b>{msf(parallel.measured?.wall_ms)}</b> <span className="faint">(measured single run)</span> · thread settings {parallel.thread_settings?.torch_intra_op_threads} intra / {parallel.thread_settings?.torch_interop_threads} inter
          </div>
        </div>
        <div>
          <div className="small"><b>Shard shapes and placement</b></div>
          <div style={{ overflowX: "auto", marginTop: 3 }}>{shardTable(parallel)}</div>
        </div>
      </div>

      {mode === "data" && (
        <div className="small" style={{ marginTop: 6 }}>
          <b>Uneven row shards and valid-token weights:</b>{" "}
          {(parallel.ranks_detail || []).map((r: AnyRec) => (
            <span key={r.rank} style={{ marginRight: 8 }}>
              r{r.rank}: rows {JSON.stringify(r.row_range)} · valid {r.valid_tokens}/{parallel.valid_tokens_total} ({numf(r.valid_weight_fraction, 3)}) · local mean loss {numf(r.local_loss_mean, 5)} · params {JSON.stringify(r.parameter_shapes)}
            </span>
          ))}
        </div>
      )}

      <div style={{ marginTop: 10 }}>
        <div className="small"><b>Collectives and communication bytes</b> <span className="faint">(derived from real tensor shapes; virtual ranks share one CPU)</span></div>
        <CollectivesTable collectives={parallel.collectives || []} />
        <div className="small faint" style={{ marginTop: 3 }}>
          total payload {bytesf(parallel.communication?.payload_bytes_total)} ({Number(parallel.communication?.payload_bytes_total || 0).toLocaleString()} B) · ring-derived {bytesf(parallel.communication?.ring_bytes_total)} · {parallel.communication?.kind}
        </div>
      </div>

      <div style={{ marginTop: 10 }}>
        <div className="small"><b>Replicated vs partitioned storage</b> <span className="faint">(bytes from tensor shapes; optimizer/padded cache marked estimated)</span></div>
        <StorageBlock storage={parallel.storage} />
      </div>

      <div style={{ marginTop: 10 }}>
        {mode === "pipeline" ? <PipelineTimeline schedule={parallel.schedule} /> : <TimelineBars timeline={parallel.timeline} />}
        {mode === "pipeline" && (
          <details className="small" style={{ marginTop: 4 }}>
            <summary>microbatch schedule ({parallel.schedule?.microbatches?.length ?? 0}) and execution order</summary>
            <div style={{ overflowX: "auto" }}>
              <table className="t small">
                <thead><tr><th>mb</th><th style={{ textAlign: "right" }}>stage0 start–end</th><th style={{ textAlign: "right" }}>transfer end</th><th style={{ textAlign: "right" }}>stage1 start–end</th><th style={{ textAlign: "right" }}>stage1 wait units</th><th>activation</th></tr></thead>
                <tbody>
                  {(parallel.schedule?.microbatches || []).map((m: AnyRec) => (
                    <tr key={m.microbatch}>
                      <td>{m.microbatch}</td>
                      <td className="num" style={{ textAlign: "right" }}>{numf(m.stage0_start, 3)}–{numf(m.stage0_end, 3)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{numf(m.transfer_end, 3)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{numf(m.stage1_start, 3)}–{numf(m.stage1_end, 3)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{numf(m.wait_units_stage1, 3)}</td>
                      <td className="mono">{JSON.stringify(m.activation_shape)} · {bytesf(m.activation_bytes)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        )}
      </div>

      <details className="small" style={{ marginTop: 6 }}>
        <summary>formulas and labels</summary>
        <div className="rt-kv-list">
          {Object.entries(parallel.formulas || {}).map(([k, v]: any) => <div key={k}><b>{k}</b>: {v}</div>)}
          {Object.entries(parallel.labels || {}).map(([k, v]: any) => <div key={k}><b>{k}</b>: {v}</div>)}
        </div>
      </details>
    </div>
  );
}

function BatchPanel({ data, onData }: { data: AnyRec | null; onData: (d: AnyRec) => void }) {
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [promptLen, setPromptLen] = useState(4);
  const [promptTokens, setPromptTokens] = useState("");
  const [maxNew, setMaxNew] = useState(4);
  const [seed, setSeed] = useState(57);
  const [label, setLabel] = useState("");
  const [sampleMode, setSampleMode] = useState<"sample" | "greedy">("sample");
  const [stopToken, setStopToken] = useState("");

  const batch = data?.batch || null;
  const requests: AnyRec[] = batch?.requests || [];
  const maxActive = batch?.limits?.max_active ?? 8;
  const manual = !!batch?.manual_barriers;
  const activeCount = batch?.active_count ?? 0;

  const run = useCallback(async (name: string, path: string, body: AnyRec, done?: (d: AnyRec) => string) => {
    setBusy(name);
    setError(null);
    setNotice(null);
    try {
      const d = await api.post<AnyRec>(path, body);
      onData(d);
      if (done) setNotice(done(d));
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, [onData]);

  const reset = () => run("reset", "/runtime/batch/reset", { manual_barriers: manual, seed: 57, model_seed: 57 },
    (d) => `Batch scheduler ${d.batch?.scheduler_id || "reset"} ready (${d.batch?.manual_barriers ? "manual barriers" : "auto admission"}).`);

  const add = () => {
    const body: AnyRec = {
      prompt_length: promptLen, max_new_tokens: maxNew, seed, sample_mode: sampleMode,
      label: label.trim() || undefined, temperature: 1.0,
    };
    if (promptTokens.trim()) {
      const toks = promptTokens.split(",").map((x) => x.trim()).filter(Boolean).map(Number);
      if (toks.some((x) => !Number.isInteger(x) || x < 0 || x >= 64)) {
        setError("prompt tokens must be comma-separated integers in [0, 63] (or blank)");
        return;
      }
      body.prompt_tokens = toks;
      delete body.prompt_length;
    }
    if (stopToken.trim() !== "") {
      const sv = Number(stopToken);
      if (!Number.isInteger(sv) || sv < 0 || sv >= 64) { setError("stop token must be an integer in [0, 63]"); return; }
      body.stop_token = sv;
    }
    void run("add", "/runtime/batch/request", body, (d) => {
      const status = d.batch_result?.status;
      const rid = d.batch_result?.request_id;
      return status === "queued"
        ? `${rid} queued — click Barrier to admit it (manual barrier mode).`
        : `${rid} admitted and prefilled; cache measured ${bytesf(d.batch?.requests?.find((r: AnyRec) => r.id === rid)?.cache?.measured_bytes)}.`;
    });
  };

  const step = () => run("step", "/runtime/batch/step", { steps: 1 }, (d) => {
    const r = d.batch_result?.rounds?.[0];
    return `Decode round ${r?.round ?? "?"}: ${r?.requests_decoded ?? 0} request(s), token slots ${r?.token_slots ?? 0}, measured ${msf(r?.measured_ms)}.`;
  });
  const runAll = () => run("run", "/runtime/batch/run", { max_steps: 32 }, (d) => {
    const r = d.batch_result || {};
    return `Batch run: ${r.steps_executed ?? 0} round(s), stop: ${r.stopped_reason} · active ${r.active_count}, queued ${r.queued_count}.`;
  });
  const barrier = () => run("barrier", "/runtime/batch/barrier", {}, (d) => {
    const b = d.batch_result?.barrier || d.barrier || {};
    return `Barrier #${b.barrier_number ?? "?"}: admitted ${(b.admitted || []).length} request(s).`;
  });
  const cancel = (id: string) => run(`cancel-${id}`, "/runtime/batch/cancel", { request_id: id }, (d) => {
    const c = d.batch_result?.cancel || d.cancel || {};
    return c.already_cancelled ? `${id} already cancelled.` : `${id} cancelled in isolation; released ${bytesf(c.released_cache_bytes)} of its own cache; other requests untouched.`;
  });

  return (
    <section className="rt-panel" data-testid="runtime-batch-panel">
      <div className="label-row" style={{ justifyContent: "space-between" }}>
        <span className="label">6 · Continuous decode batch: per-request cache/RNG, manual barriers and cancellation <Info term="continuous_batching" /></span>
        <span className="small faint">
          {batch ? <>scheduler <b>{batch.scheduler_id}</b> · step {batch.current_step} · active {activeCount}/{maxActive} · queued {batch.queued_count} · barriers {batch.barrier_count}</> : "not started"}
        </span>
      </div>
      <div className="small faint" style={{ marginBottom: 6 }}>
        Tiny synthetic untrained causal LM on CPU (vocab 64, hidden 16, 2 heads, 1 layer). Every request owns its own real K/V cache tensors and its own
        torch.Generator seed; sampling draws only from that request. Timings are measured wall-clock ms; padding cost and static padded cache are <b>simulated/estimated formulas</b>.
      </div>

      <div className="rt-controls">
        <Check label="manual barriers (queue until barrier)" checked={manual} onChange={(v) => {
          if (v !== manual) void run("reset-mode", "/runtime/batch/reset", { manual_barriers: v, seed: 57, model_seed: 57 });
        }} />
        <button type="button" className="btn sm" onClick={reset} disabled={!!busy} data-testid="batch-reset">Reset batch</button>
        <button type="button" className="btn sm primary" onClick={step} disabled={!!busy || activeCount === 0 || (manual && activeCount === 0)} data-testid="batch-step">{busy === "step" ? "decoding…" : "Step 1 decode round"}</button>
        <button type="button" className="btn sm" onClick={runAll} disabled={!!busy || requests.length === 0} data-testid="batch-run">Run to done (≤32)</button>
        <button type="button" className="btn sm" onClick={barrier} disabled={!!busy} data-testid="batch-barrier">Manual barrier</button>
      </div>

      <div className="rt-controls" style={{ marginTop: 8 }}>
        <Field label="label (optional)"><input className="input" value={label} maxLength={48} onChange={(e) => setLabel(e.target.value)} data-testid="batch-label" style={{ width: 110 }} /></Field>
        <Field label="prompt length (1–16)"><input className="input num" type="number" min={1} max={16} value={promptLen} onChange={(e) => setPromptLen(Math.max(1, Math.min(16, Math.round(Number(e.target.value) || 1))))} data-testid="batch-prompt-len" style={{ width: 72 }} /></Field>
        <Field label="or explicit prompt token IDs (blank = seeded)"><input className="input" value={promptTokens} placeholder="e.g. 3,17,41" onChange={(e) => setPromptTokens(e.target.value)} data-testid="batch-prompt-tokens" style={{ width: 145 }} /></Field>
        <Field label="max new tokens (1–16)"><input className="input num" type="number" min={1} max={16} value={maxNew} onChange={(e) => setMaxNew(Math.max(1, Math.min(16, Math.round(Number(e.target.value) || 1))))} data-testid="batch-max-new" style={{ width: 76 }} /></Field>
        <Field label="RNG seed"><input className="input num" type="number" min={0} step={1} value={seed} onChange={(e) => setSeed(Math.max(0, Math.round(Number(e.target.value) || 0)))} data-testid="batch-seed" style={{ width: 88 }} /></Field>
        <Field label="sampling">
          <select className="input" value={sampleMode} onChange={(e) => setSampleMode(e.target.value as any)} data-testid="batch-sample-mode">
            <option value="sample">sample (per-request RNG)</option><option value="greedy">greedy (no RNG draw)</option>
          </select>
        </Field>
        <Field label="stop token (optional 0–63)"><input className="input num" value={stopToken} onChange={(e) => setStopToken(e.target.value)} placeholder="—" style={{ width: 74 }} data-testid="batch-stop-token" /></Field>
        <button type="button" className="btn sm primary" onClick={add} disabled={!!busy || requests.length >= (batch?.limits?.max_requests ?? 16)} data-testid="batch-add">{busy === "add" ? "adding…" : "Add request"}</button>
      </div>
      {notice && <div className="rt-banner ok small" data-testid="batch-notice" style={{ marginTop: 6 }}>{notice}</div>}
      <ErrorBox error={error} />

      {batch && (
        <div style={{ marginTop: 8 }}>
          <div className="rt-banners" style={{ marginBottom: 6 }}>
            <Pill tone={batch.manual_barriers ? "warn" : "ok"}>{batch.manual_barriers ? "manual barriers: queued requests wait for barrier" : "auto admission at boundaries"}</Pill>
            <Pill>requests {batch.request_count} · active {batch.active_count} · queued {batch.queued_count}</Pill>
            <Pill>current measured cache {bytesf(batch.costs?.measured_cache_bytes_current)} · peak {bytesf(batch.costs?.measured_cache_bytes_peak)}</Pill>
            <Pill>measured wall {msf(batch.costs?.measured_wall_ms_total)} · simulated token-slot cost {batch.costs?.simulated_cost_units_total}</Pill>
            <Pill tone="warn">static padded cost: simulated formula</Pill>
          </div>

          <div style={{ overflowX: "auto" }}>
            <table className="t small" data-testid="batch-requests">
              <thead>
                <tr>
                  <th>request</th><th>status</th><th>prompt tokens</th><th>generated tokens</th><th>len prompt/gen/total</th>
                  <th>max new · mode · stop</th><th>cache owner · shape · measured bytes</th><th>RNG seed · draws · state</th><th>timeline step</th><th />
                </tr>
              </thead>
              <tbody>
                {requests.map((r: AnyRec) => (
                  <tr key={r.id} data-testid={`batch-request-${r.id}`}>
                    <td className="mono"><b>{r.id}</b><br /><span className="faint small">{r.label}</span></td>
                    <td><Pill tone={r.status === "active" ? "ok" : r.status === "cancelled" ? "warn" : r.status === "finished" ? "" : "warn"}>{r.status}</Pill>{r.stop_reason && <div className="small faint">{r.stop_reason}</div>}</td>
                    <td className="mono">{JSON.stringify(r.prompt_tokens)}<div className="faint small">{r.prompt_len} token(s)</div></td>
                    <td className="mono">{JSON.stringify(r.generated_tokens)}{r.generated_count > 0 && <div className="faint small">{r.generated_count}/{r.max_new_tokens}</div>}</td>
                    <td className="num">{r.prompt_len} / {r.generated_count} / {r.total_len}</td>
                    <td className="small">{r.max_new_tokens} · {r.sample_mode} · {r.stop_token ?? "—"}{r.sample_mode === "sample" ? ` (T=${r.temperature})` : ""}</td>
                    <td className="small mono">
                      owner {r.cache?.owner_id} · seq {r.cache?.seq_len} · {JSON.stringify(r.cache?.shape)}<br />
                      measured {bytesf(r.cache?.measured_bytes)} (peak {bytesf(r.cache_peak_bytes)})
                      {r.cache_released_bytes > 0 && <span className="faint"> · released {bytesf(r.cache_released_bytes)}</span>}
                    </td>
                    <td className="small mono">seed {r.seed} · draws {r.rng?.draws}<br /><span title={r.rng?.state_sha256_prefix}>state {String(r.rng?.state_sha256_prefix || "").slice(0, 10)}…</span></td>
                    <td className="small">created {r.created_at_step} · admitted {r.admitted_at_step ?? "—"} · finished {r.finished_at_step ?? "—"} · cancelled {r.cancelled_at_step ?? "—"}</td>
                    <td>
                      {(r.status === "active" || r.status === "queued") && (
                        <button type="button" className="btn sm" onClick={() => cancel(r.id)} disabled={!!busy} data-testid={`batch-cancel-${r.id}`}>Cancel</button>
                      )}
                    </td>
                  </tr>
                ))}
                {requests.length === 0 && <tr><td colSpan={10} className="faint">No requests yet. Reset, add one or more with different lengths/targets, then step or run.</td></tr>}
              </tbody>
            </table>
          </div>

          <div className="rt-grid2" style={{ marginTop: 10 }}>
            <div>
              <div className="small"><b>Padding cost comparison</b> <span className="faint">(static padded batch is simulated/estimated; continuous cache and wall time measured)</span></div>
              {(() => {
                const pc = batch.costs?.padding_cost || {};
                return (
                  <div className="scroll-x"><table className="t small" data-testid="batch-costs">
                    <tbody>
                      <tr><td>admitted non-cancelled batch size</td><td className="num" style={{ textAlign: "right" }}>{pc.batch_size}</td></tr>
                      <tr><td>continuous token slots <span className="faint">(measured active lengths per step)</span></td><td className="num" style={{ textAlign: "right" }}><b>{pc.continuous_token_slots}</b> <span className="faint">≈ simulated cost units</span></td></tr>
                      <tr><td>static padded token slots <span className="faint">(N × max rounds × max total len)</span></td><td className="num" style={{ textAlign: "right" }}>{pc.static_padded_token_slots} <span className="faint">(simulated)</span></td></tr>
                      <tr><td>wasted padding slots</td><td className="num" style={{ textAlign: "right" }}>{pc.wasted_padding_slots} ({numf((pc.static_wasted_fraction || 0) * 100, 3)}%)</td></tr>
                      <tr><td>padding ratio (static / continuous)</td><td className="num" style={{ textAlign: "right" }}><b>{pc.padding_ratio ? `${numf(pc.padding_ratio, 4)}×` : "—"}</b></td></tr>
                      <tr><td>continuous peak measured KV cache</td><td className="num" style={{ textAlign: "right" }}>{bytesf(pc.continuous_peak_measured_cache_bytes)} <span className="faint">(measured)</span></td></tr>
                      <tr><td>static padded cache estimate</td><td className="num" style={{ textAlign: "right" }}>{bytesf(pc.static_padded_cache_bytes_estimate)} <span className="faint">(estimated)</span></td></tr>
                      <tr><td>estimated cache saved vs static padding</td><td className="num" style={{ textAlign: "right" }}>{bytesf(pc.cache_bytes_saved_estimate_vs_static)}</td></tr>
                    </tbody>
                  </table></div>
                );
              })()}
              <details className="small" style={{ marginTop: 4 }}>
                <summary>padding cost formula</summary>
                <div>{batch.costs?.padding_cost?.static_formula || batch.formulas?.padding_cost}</div>
              </details>
            </div>
            <div>
              <div className="small"><b>Local timeline</b> <span className="faint">(latest {Math.min(14, (batch.timeline || []).length)} of {batch.timeline_count})</span></div>
              <div style={{ overflowX: "auto", maxHeight: 240, overflowY: "auto" }}>
                <table className="t small" data-testid="batch-timeline">
                  <thead><tr><th>#</th><th>step</th><th>event</th><th>details</th></tr></thead>
                  <tbody>
                    {(batch.timeline || []).slice(-14).reverse().map((e: AnyRec) => (
                      <tr key={e.index}>
                        <td>{e.index}</td><td>{e.step}</td>
                        <td><Pill tone={e.kind === "barrier" ? "accent" : e.kind === "cancel" ? "warn" : e.kind === "step" ? "ok" : ""}>{e.kind}</Pill></td>
                        <td className="small mono">
                          {e.kind === "step" && <>active {JSON.stringify(e.active_ids)} → {JSON.stringify(e.active_after)} · token slots {e.token_slots} (simulated cost units) · measured {msf(e.measured_ms)}</>}
                          {e.kind === "barrier" && <>barrier #{e.barrier_number} · admitted {JSON.stringify(e.admitted)} · active {JSON.stringify(e.active_ids)} · queued {JSON.stringify(e.queued_ids)}</>}
                          {e.kind === "cancel" && <>cancelled {e.request_id} · released {bytesf(e.released_cache_bytes)} · remaining active {JSON.stringify(e.remaining_active_ids)}</>}
                          {e.kind === "admit" && <>admitted {e.request_id} ({e.source}) · prompt {e.prompt_tokens} tokens · cache {bytesf(e.cache_bytes)}</>}
                          {e.kind === "queued" && <>queued {e.request_id} · prompt {e.prompt_tokens} · max new {e.max_new_tokens} · seed {e.seed}</>}
                          {e.kind === "finish" && <>finished {e.request_id} ({e.stop_reason}) · token {e.token} · released cache {bytesf(e.released_cache_bytes)}</>}
                          {!["step", "barrier", "cancel", "admit", "queued", "finish"].includes(e.kind) && JSON.stringify(e)}
                        </td>
                      </tr>
                    ))}
                    {(batch.timeline || []).length === 0 && <tr><td colSpan={4} className="faint">No events yet — add a request or step.</td></tr>}
                  </tbody>
                </table>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                Each queued/active/cancelled step is recorded locally; no background loop runs between requests. {batch.manual_barriers ? "Manual barrier mode: queued requests stay queued until you press Manual barrier." : "Auto mode: queued requests join at the next boundary."}
              </div>
            </div>
          </div>

          <details className="small" style={{ marginTop: 6 }}>
            <summary>batch formulas, RNG/cache ownership note and labels</summary>
            <div className="rt-kv-list">
              {Object.entries(batch.formulas || {}).map(([k, v]: any) => <div key={k}><b>{k}</b>: {v}</div>)}
              {Object.entries(batch.labels || {}).map(([k, v]: any) => <div key={k}><b>{k}</b>: {v}</div>)}
            </div>
          </details>
        </div>
      )}
    </section>
  );
}

export function ParallelWorkbench({ data, onData }: { data: AnyRec | null; onData: (d: AnyRec) => void }) {
  const [mode, setMode] = useState<"data" | "tensor" | "pipeline">("data");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  // data-parallel inputs
  const [dBatch, setDBatch] = useState(5);
  const [dSeq, setDSeq] = useState(6);
  const [dVocab, setDVocab] = useState(24);
  const [dHidden, setDHidden] = useState(12);
  const [dSeed, setDSeed] = useState(57);
  // tensor-parallel inputs
  const [tBatch, setTBatch] = useState(2);
  const [tSeq, setTSeq] = useState(4);
  const [tHidden, setTHidden] = useState(16);
  const [tFF, setTFF] = useState(32);
  const [tSeed, setTSeed] = useState(57);
  // pipeline inputs
  const [pLayers, setPLayers] = useState(5);
  const [pMicro, setPMicro] = useState(4);
  const [pMbSize, setPMbSize] = useState(2);
  const [pSeq, setPSeq] = useState(4);
  const [pHidden, setPHidden] = useState(16);
  const [pTransfer, setPTransfer] = useState(1);
  const [pStageLayers, setPStageLayers] = useState("");
  const [pSeed, setPSeed] = useState(57);

  useEffect(() => {
    if (data) return;
    let alive = true;
    api.get<AnyRec>("/runtime/state").then((d) => { if (alive) onData(d); }).catch((e) => { if (alive) setError(errText(e)); });
    return () => { alive = false; };
  }, [data, onData]);

  const refresh = () => {
    setRefreshing(true);
    setError(null);
    api.get<AnyRec>("/runtime/state").then((d) => onData(d)).catch((e) => setError(errText(e))).finally(() => setRefreshing(false));
  };

  const run = () => {
    setBusy(mode);
    setError(null);
    setNotice(null);
    const body: AnyRec = { mode };
    if (mode === "data") Object.assign(body, { batch: dBatch, seq_len: dSeq, vocab: dVocab, hidden: dHidden, seed: dSeed });
    else if (mode === "tensor") Object.assign(body, { batch: tBatch, seq_len: tSeq, hidden: tHidden, ff: tFF, seed: tSeed });
    else {
      Object.assign(body, {
        layers: pLayers, microbatches: pMicro, microbatch_size: pMbSize, seq_len: pSeq,
        hidden: pHidden, transfer_units: pTransfer, seed: pSeed,
      });
      if (pStageLayers.trim()) {
        const parsed = pStageLayers.split(",").map((x) => x.trim()).filter(Boolean).map(Number);
        if (parsed.length !== 2 || parsed.some((x) => !Number.isInteger(x) || x < 1)) {
          setBusy(null);
          setError("stage_layers must be two comma-separated positive integers (or blank for default split)");
          return;
        }
        body.stage_layers = parsed;
      }
    }
    api.post<AnyRec>("/runtime/parallel/run", body).then((d) => {
      onData(d);
      const p = d.parallel_result || d.parallel;
      setNotice(`${mode} experiment: parity ${p?.parity?.verified ? "verified against one-rank reference" : "FAILED"} · real tensors on CPU, virtual rank timelines simulated.`);
    }).catch((e) => setError(errText(e))).finally(() => setBusy(null));
  };

  const parallel = data?.parallel || data?.parallel_result || null;

  return (
    <>
      <section className="rt-panel" data-testid="runtime-parallel-panel">
        <div className="label-row" style={{ justifyContent: "space-between" }}>
          <span className="label">5 · Two virtual ranks: data, tensor and pipeline parallel teaching mode <Info term="data_parallel" /></span>
          <span className="small faint">
            {parallel ? <>last mode <b>{parallel.mode}</b> · parity {parallel.parity?.verified ? "verified" : "failed"} · real tensors, simulated rank timelines</> : "not run"}
          </span>
        </div>
        <div className="small faint" style={{ marginBottom: 6 }}>
          Real PyTorch tensors and autograd run on this CPU; two virtual ranks live in one process, so collectives/communication bytes are derived from tensor
          shapes and virtual-rank timelines are <b>simulated cost units</b>. Output/gradient parity against the single-rank reference is measured.
        </div>
        <div className="rt-controls">
          <Seg
            label="Parallel mode"
            value={mode}
            onChange={(v) => { setMode(v as any); setNotice(null); setError(null); }}
            options={[{ v: "data", l: "data parallel" }, { v: "tensor", l: "tensor parallel" }, { v: "pipeline", l: "pipeline parallel" }]}
          />
          <button type="button" className="btn sm" onClick={refresh} disabled={refreshing} data-testid="parallel-refresh">Refresh binding</button>
        </div>
        {mode === "data" && (
          <>
            <div className="rt-controls" style={{ marginTop: 6 }}>
              <Field label="batch (2–8, uneven shards allowed)"><input className="input num" type="number" min={2} max={8} value={dBatch} onChange={(e) => setDBatch(Math.max(2, Math.min(8, Math.round(Number(e.target.value) || 2))))} data-testid="parallel-data-batch" style={{ width: 72 }} /></Field>
              <Field label="seq_len (1–16)"><input className="input num" type="number" min={1} max={16} value={dSeq} onChange={(e) => setDSeq(Math.max(1, Math.min(16, Math.round(Number(e.target.value) || 1))))} data-testid="parallel-data-seq" style={{ width: 68 }} /></Field>
              <Field label="vocab (4–64)"><input className="input num" type="number" min={4} max={64} value={dVocab} onChange={(e) => setDVocab(Math.max(4, Math.min(64, Math.round(Number(e.target.value) || 4))))} data-testid="parallel-data-vocab" style={{ width: 68 }} /></Field>
              <Field label="hidden (4–64)"><input className="input num" type="number" min={4} max={64} value={dHidden} onChange={(e) => setDHidden(Math.max(4, Math.min(64, Math.round(Number(e.target.value) || 4))))} data-testid="parallel-data-hidden" style={{ width: 68 }} /></Field>
              <Field label="seed"><input className="input num" type="number" min={0} value={dSeed} onChange={(e) => setDSeed(Math.max(0, Math.round(Number(e.target.value) || 0)))} style={{ width: 78 }} /></Field>
              <button type="button" className="btn sm primary" onClick={run} disabled={!!busy} data-testid="parallel-run">{busy === "data" ? "computing…" : "Run data parallel"}</button>
            </div>
            <div className="small faint" style={{ marginTop: 3 }}>
              Splits training rows unevenly across rank 0/1, computes real local forward/backward, then all-reduces local gradient sums and valid-token counts
              to form the global valid-token-weighted mean gradient. Outputs are gathered in row order. Compare weighted gradients vs naive rank-average.
            </div>
          </>
        )}
        {mode === "tensor" && (
          <>
            <div className="rt-controls" style={{ marginTop: 6 }}>
              <Field label="batch (1–4)"><input className="input num" type="number" min={1} max={4} value={tBatch} onChange={(e) => setTBatch(Math.max(1, Math.min(4, Math.round(Number(e.target.value) || 1))))} data-testid="parallel-tensor-batch" style={{ width: 66 }} /></Field>
              <Field label="seq_len (1–16)"><input className="input num" type="number" min={1} max={16} value={tSeq} onChange={(e) => setTSeq(Math.max(1, Math.min(16, Math.round(Number(e.target.value) || 1))))} data-testid="parallel-tensor-seq" style={{ width: 66 }} /></Field>
              <Field label="hidden (4–64)"><input className="input num" type="number" min={4} max={64} value={tHidden} onChange={(e) => setTHidden(Math.max(4, Math.min(64, Math.round(Number(e.target.value) || 4))))} data-testid="parallel-tensor-hidden" style={{ width: 68 }} /></Field>
              <Field label="ff (4–128, even required)"><input className="input num" type="number" min={4} max={128} value={tFF} onChange={(e) => setTFF(Math.max(4, Math.min(128, Math.round(Number(e.target.value) || 4))))} data-testid="parallel-tensor-ff" style={{ width: 86 }} /></Field>
              <Field label="seed"><input className="input num" type="number" min={0} value={tSeed} onChange={(e) => setTSeed(Math.max(0, Math.round(Number(e.target.value) || 0)))} style={{ width: 78 }} /></Field>
              <button type="button" className="btn sm primary" onClick={run} disabled={!!busy} data-testid="parallel-run">{busy === "tensor" ? "computing…" : "Run tensor parallel"}</button>
            </div>
            <div className="small faint" style={{ marginTop: 3 }}>
              Column-splits up projection W_up [hidden, ff] and row-splits down projection W_down [ff, hidden] across two ranks, runs GELU on each
              column shard and all-reduces partial outputs (sum). Odd ff or unsupported ranks are rejected as unsupported_partition.
            </div>
          </>
        )}
        {mode === "pipeline" && (
          <>
            <div className="rt-controls" style={{ marginTop: 6 }}>
              <Field label="layers (2–8)"><input className="input num" type="number" min={2} max={8} value={pLayers} onChange={(e) => setPLayers(Math.max(2, Math.min(8, Math.round(Number(e.target.value) || 2))))} data-testid="parallel-pipeline-layers" style={{ width: 64 }} /></Field>
              <Field label="microbatches (1–8)"><input className="input num" type="number" min={1} max={8} value={pMicro} onChange={(e) => setPMicro(Math.max(1, Math.min(8, Math.round(Number(e.target.value) || 1))))} data-testid="parallel-pipeline-micro" style={{ width: 68 }} /></Field>
              <Field label="microbatch rows (1–4)"><input className="input num" type="number" min={1} max={4} value={pMbSize} onChange={(e) => setPMbSize(Math.max(1, Math.min(4, Math.round(Number(e.target.value) || 1))))} style={{ width: 72 }} /></Field>
              <Field label="seq_len (1–16)"><input className="input num" type="number" min={1} max={16} value={pSeq} onChange={(e) => setPSeq(Math.max(1, Math.min(16, Math.round(Number(e.target.value) || 1))))} data-testid="parallel-pipeline-seq" style={{ width: 64 }} /></Field>
              <Field label="hidden (4–64)"><input className="input num" type="number" min={4} max={64} value={pHidden} onChange={(e) => setPHidden(Math.max(4, Math.min(64, Math.round(Number(e.target.value) || 4))))} data-testid="parallel-pipeline-hidden" style={{ width: 64 }} /></Field>
              <Field label="transfer units (0–4)"><input className="input num" type="number" min={0} max={4} value={pTransfer} onChange={(e) => setPTransfer(Math.max(0, Math.min(4, Math.round(Number(e.target.value) || 0))))} data-testid="parallel-pipeline-transfer" style={{ width: 70 }} /></Field>
              <Field label="stage_layers (optional e.g. 3,2)"><input className="input" value={pStageLayers} onChange={(e) => setPStageLayers(e.target.value)} placeholder="default ceil,floor" data-testid="parallel-pipeline-stage-layers" style={{ width: 120 }} /></Field>
              <Field label="seed"><input className="input num" type="number" min={0} value={pSeed} onChange={(e) => setPSeed(Math.max(0, Math.round(Number(e.target.value) || 0)))} style={{ width: 72 }} /></Field>
              <button type="button" className="btn sm primary" onClick={run} disabled={!!busy} data-testid="parallel-run">{busy === "pipeline" ? "computing…" : "Run pipeline parallel"}</button>
            </div>
            <div className="small faint" style={{ marginTop: 3 }}>
              Splits layers across two stages (default 5 layers → 3 + 2), runs real residual GELU layer stacks over microbatches in stage order and compares
              stacked outputs with a one-stage reference. The schedule shows simulated stage bubbles, order and stage-to-stage transfer bytes.
            </div>
          </>
        )}
        {notice && <div className="rt-banner ok small" data-testid="parallel-notice" style={{ marginTop: 6 }}>{notice}</div>}
        <ErrorBox error={error} />
        {parallel && <ParallelResult parallel={parallel} />}
      </section>
      <BatchPanel data={data} onData={onData} />
    </>
  );
}
