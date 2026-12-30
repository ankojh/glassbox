import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { useTrainingLists } from "../data/changed";
import { api } from "../api";
import { Card, ErrorBox, Field, Loading } from "../components/ui";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error;
  const reason = err?.details?.reason ? ` (${err.details.reason})` : "";
  return `${err?.code || "error"}${reason}: ${err?.message || e?.data?.detail || e?.message || e || "request failed"}`;
}

function numText(v: any, digits = 6): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e7 || a < 1e-4) return n.toExponential(Math.max(2, digits - 4));
  return Number(n.toPrecision(digits)).toString();
}

function summaryText(s: any): string {
  if (!s) return "—";
  if (s.finite === false) return `non-finite (${s.nonfinite_count ?? "?"} elements)`;
  return `L2 ${numText(s.l2, 5)} · max|·| ${numText(s.max_abs, 5)} · signed ${numText(s.signed_sum, 5)}`;
}

function SummaryPreview({ summary, testid, label }: { summary: any; testid?: string; label?: string }) {
  if (!summary) return <span className="faint small">—</span>;
  const vals: (number | null)[] = summary.values || [];
  const maxAbs = Math.max(1e-12, ...vals.map((v) => (typeof v === "number" ? Math.abs(v) : 0)));
  return (
    <div data-testid={testid}>
      <div className="small mono">{summaryText(summary)}</div>
      {vals.length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 3, marginTop: 3 }}>
          {vals.slice(0, 24).map((v, i) => {
            const a = typeof v === "number" ? Math.abs(v) / maxAbs : 0;
            const bg = v === null || v === undefined
              ? "var(--surface-2)"
              : v > 0
                ? `rgba(52,168,83,${(0.14 + 0.7 * a).toFixed(3)})`
                : v < 0
                  ? `rgba(214,69,69,${(0.14 + 0.7 * a).toFixed(3)})`
                  : "var(--surface-2)";
            return (
              <span key={i} title={`flat index ${summary.value_indices?.[i] ?? i}`}
                style={{ fontFamily: "monospace", fontSize: 12, padding: "2px 4px", borderRadius: 3,
                         background: bg, border: "1px solid var(--border)", minWidth: 42, textAlign: "right" }}>
                {v === null || v === undefined ? "—" : numText(v, 5)}
              </span>
            );
          })}
          <span className="faint small" style={{ marginLeft: 4 }}>
            {summary.preview_complete ? "all elements" : `sampled ${vals.length}/${summary.numel ?? "?"}`} · {label || "derived display of tensor"}
          </span>
        </div>
      )}
    </div>
  );
}

function StatLine({ label, children }: { label: ReactNode; children: ReactNode }) {
  return (
    <div className="row small" style={{ alignItems: "baseline", gap: 8, flexWrap: "wrap", marginTop: 3 }}>
      <span className="label" style={{ margin: 0, minWidth: "min(150px, 100%)" }}>{label}</span>
      <span className="mono">{children}</span>
    </div>
  );
}

function parseConfigForm(f: AnyRec): AnyRec {
  const num = (s: any, field: string) => {
    const n = Number(String(s).trim());
    if (!Number.isFinite(n)) throw new Error(`${field} must be a finite number`);
    return n;
  };
  const int = (s: any, field: string) => {
    const n = Number(String(s).trim());
    if (!Number.isInteger(n)) throw new Error(`${field} must be an integer`);
    return n;
  };
  const clip = String(f.clipNorm ?? "").trim();
  const total = String(f.totalSteps ?? "").trim();
  return {
    optimizer: String(f.optimizer),
    lr: num(f.lr, "lr"),
    momentum: num(f.momentum, "momentum"),
    betas: [num(f.beta1, "beta1"), num(f.beta2, "beta2")],
    eps: num(f.eps, "eps"),
    weight_decay: num(f.weightDecay, "weight_decay"),
    clip_norm: clip === "" ? null : num(clip, "clip_norm"),
    accumulation_steps: int(f.accumulationSteps, "accumulation_steps"),
    no_decay: String(f.noDecay ?? "").split(",").map((x) => x.trim()).filter(Boolean),
    schedule: {
      type: String(f.scheduleType),
      warmup_steps: int(f.warmupSteps, "warmup_steps"),
      total_steps: total === "" ? null : int(total, "total_steps"),
      min_lr_ratio: num(f.minLrRatio, "min_lr_ratio"),
    },
  };
}

function formFromConfig(cfg: AnyRec): AnyRec {
  const c = cfg || {};
  const sch = c.schedule || {};
  return {
    optimizer: c.optimizer || "adamw",
    lr: String(c.lr ?? 0.001),
    momentum: String(c.momentum ?? 0.9),
    beta1: String((c.betas || [0.9, 0.999])[0]),
    beta2: String((c.betas || [0.9, 0.999])[1]),
    eps: String(c.eps ?? 1e-8),
    weightDecay: String(c.weight_decay ?? 0.0),
    clipNorm: c.clip_norm === null || c.clip_norm === undefined ? "" : String(c.clip_norm),
    accumulationSteps: String(c.accumulation_steps ?? 1),
    noDecay: (c.no_decay || []).join(", "),
    scheduleType: sch.type || "constant",
    warmupSteps: String(sch.warmup_steps ?? 0),
    totalSteps: sch.total_steps === null || sch.total_steps === undefined ? "" : String(sch.total_steps),
    minLrRatio: String(sch.min_lr_ratio ?? 0.0),
  };
}

export function OptimizerWorkbench() {
  const [env, setEnv] = useState<AnyRec | null>(null);
  const [session, setSession] = useState<AnyRec | null>(null);
  const [update, setUpdate] = useState<AnyRec | null>(null);
  const [momentEditResult, setMomentEditResult] = useState<AnyRec | null>(null);
  const [traceId, setTraceId] = useState("");
  const [handoffTrace, setHandoffTrace] = useState("");
  const [selectedParam, setSelectedParam] = useState("");
  const [selectedGroup, setSelectedGroup] = useState<string>("");
  const [groupDraft, setGroupDraft] = useState<AnyRec | null>(null);
  const [momentParam, setMomentParam] = useState("");
  const [momentName, setMomentName] = useState("exp_avg");
  const [momentOp, setMomentOp] = useState("set");
  const [momentValue, setMomentValue] = useState("0");
  const [momentFlat, setMomentFlat] = useState("");
  const [resetScope, setResetScope] = useState("all");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [cfgForm, setCfgForm] = useState<AnyRec>(() => formFromConfig({}));

  const refresh = useCallback(async () => {
    try {
      const e = await api.get<AnyRec>("/optimizer/state");
      setEnv(e);
      const eligible = (e.backward_traces || []).filter((t: AnyRec) => t.eligible_for_optimizer);
      setTraceId((cur) => {
        if (cur && eligible.some((t: AnyRec) => t.trace_id === cur)) return cur;
        return eligible[eligible.length - 1]?.trace_id || "";
      });
      setHandoffTrace((cur) => {
        if (cur && eligible.some((t: AnyRec) => t.trace_id === cur)) return cur;
        return eligible[eligible.length - 1]?.trace_id || "";
      });
      if (e.default_config && !session) setCfgForm(formFromConfig(e.default_config));
    } catch (e: any) {
      setError(errText(e));
    }
  }, [session]);

  useTrainingLists(refresh);

  const applySession = useCallback((res: AnyRec, opts?: { loadConfig?: boolean }) => {
    const s = res?.session || res;
    if (s && s.session_id) {
      setSession(s);
      if (opts?.loadConfig && s.config) setCfgForm(formFromConfig(s.config));
      const params: AnyRec[] = s.params || [];
      setSelectedParam((cur) => {
        if (cur && params.some((p) => p.param === cur)) return cur;
        const upd = (res?.update?.params || []).find((p: AnyRec) => p.updated);
        return upd?.param || params[0]?.param || "";
      });
      setMomentParam((cur) => {
        if (cur && params.some((p) => p.param === cur)) return cur;
        return params[0]?.param || "";
      });
      const groups: AnyRec[] = s.groups || [];
      setSelectedGroup((cur) => {
        if (cur && groups.some((g) => g.group_id === cur)) return cur;
        return groups[0]?.group_id || "";
      });
    }
  }, []);

  useEffect(() => {
    if (!session || !selectedGroup) { setGroupDraft(null); return; }
    const g = (session.groups || []).find((x: AnyRec) => x.group_id === selectedGroup);
    if (!g) { setGroupDraft(null); return; }
    setGroupDraft({
      group_id: g.group_id,
      name: g.name || g.group_id,
      frozen: Boolean(g.frozen),
      lr: g.lr === null || g.lr === undefined ? "" : String(g.lr),
      momentum: g.momentum === null || g.momentum === undefined ? "" : String(g.momentum),
      beta1: g.betas ? String(g.betas[0]) : "",
      beta2: g.betas ? String(g.betas[1]) : "",
      eps: g.eps === null || g.eps === undefined ? "" : String(g.eps),
      weightDecay: g.weight_decay === null || g.weight_decay === undefined ? "" : String(g.weight_decay),
      members: (g.members || []).join(", "),
    });
  }, [session, selectedGroup]);

  const run = async (label: string, fn: () => Promise<AnyRec | void>) => {
    setBusy(label); setError(null); setNotice(null);
    try {
      const res = await fn();
      if (res) applySession(res);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const configPayload = () => parseConfigForm(cfgForm);
  const eligible: AnyRec[] = (env?.backward_traces || []).filter((t: AnyRec) => t.eligible_for_optimizer);
  const allTraces: AnyRec[] = env?.backward_traces || [];
  const params: AnyRec[] = session?.params || [];
  const updateParams: AnyRec[] = update?.params || session?.pending_update?.params || session?.last_update?.params || [];
  const detailParam = useMemo(() => {
    return updateParams.find((p) => p.param === selectedParam)
      || params.find((p) => p.param === selectedParam)
      || null;
  }, [selectedParam, updateParams, params]);
  const groups: AnyRec[] = session?.groups || [];
  const activeGroup = groups.find((g) => g.group_id === selectedGroup) || null;
  const pending = Boolean(session?.pending_update) || session?.status === "stepped";

  const doStart = () => run("start", async () => {
    if (!traceId) throw new Error("choose a completed backward trace first");
    const res = await api.post<AnyRec>("/optimizer/start", { trace_id: traceId, config: configPayload() });
    setUpdate(null); setMomentEditResult(null);
    setCfgForm(formFromConfig(res.session.config));
    setNotice(`Optimizer session ${res.session_id} started: handed off ${res.handoff.present_params} present gradients weighted by valid tokens ${res.handoff.valid_token_weight}.`);
    applySession(res, { loadConfig: true });
    await refresh();
    return res;
  });

  const doHandoff = () => run("handoff", async () => {
    if (!session) throw new Error("start an optimizer session first");
    if (!handoffTrace) throw new Error("choose a completed backward trace to accumulate");
    const res = await api.post<AnyRec>("/optimizer/handoff", { session_id: session.session_id, trace_id: handoffTrace });
    setNotice(`Accumulated microbatch #${res.microbatch_index} (${res.handoff.valid_token_weight} valid tokens). Total valid tokens: ${res.accumulation.total_valid_tokens}.`);
    return res;
  });

  const doStep = () => run("step", async () => {
    if (!session) throw new Error("start an optimizer session first");
    const res = await api.post<AnyRec>("/optimizer/step", { session_id: session.session_id });
    setUpdate(res.update || res.session?.pending_update || null);
    if (res.skipped) setNotice(`Update skipped: ${res.update?.skip_reason}. Step counter and scheduler preserved.`);
    else setNotice(`Step ${res.update?.step_before} → ${res.update?.step_after} computed and paused before commit. Live weights are unchanged.`);
    return res;
  });

  const doCommit = () => run("commit", async () => {
    if (!session) throw new Error("start an optimizer session first");
    const res = await api.post<AnyRec>("/optimizer/commit", { session_id: session.session_id });
    setUpdate(res.update || null);
    setNotice(`Committed step ${res.update?.step_after} to the live model (model version ${res.model_version}).`);
    return res;
  });

  const doDiscard = () => run("discard", async () => {
    if (!session) throw new Error("start an optimizer session first");
    const res = await api.post<AnyRec>("/optimizer/discard", { session_id: session.session_id });
    setUpdate(null);
    setNotice(`Discarded pending proposal; restored pre-step session state at step ${res.restored_step}.`);
    return res;
  });

  const doFork = () => run("fork", async () => {
    if (!session) throw new Error("start an optimizer session first");
    const res = await api.post<AnyRec>("/optimizer/fork", { session_id: session.session_id });
    setUpdate(res.session?.pending_update || null);
    setNotice(`Forked into ${res.session_id} (from ${res.source_session_id}). Edit state in the fork; the source stays untouched.`);
    return res;
  });

  const doApplyConfig = () => run("config", async () => {
    if (!session) throw new Error("start an optimizer session first");
    const res = await api.post<AnyRec>("/optimizer/config", { session_id: session.session_id, ...configPayload() });
    setCfgForm(formFromConfig(res.config));
    setNotice("Optimizer config updated. Live weights were not touched.");
    return res;
  });

  const doFreeze = (g: AnyRec, frozen: boolean) => run(`freeze-${g.group_id}`, async () => {
    if (!session) throw new Error("start an optimizer session first");
    const res = await api.post<AnyRec>("/optimizer/group", { session_id: session.session_id, group_id: g.group_id, frozen });
    setNotice(`Group ${g.group_id} ${frozen ? "frozen" : "unfrozen"}.`);
    return res;
  });

  const doSaveGroup = () => run("group-save", async () => {
    if (!session || !groupDraft) throw new Error("select a group first");
    const numOrNull = (s: any) => String(s ?? "").trim() === "" ? null : Number(String(s).trim());
    const members = String(groupDraft.members || "").split(",").map((x) => x.trim()).filter(Boolean);
    const body: AnyRec = {
      session_id: session.session_id,
      group_id: groupDraft.group_id,
      name: groupDraft.name,
      frozen: Boolean(groupDraft.frozen),
      lr: numOrNull(groupDraft.lr),
      momentum: numOrNull(groupDraft.momentum),
      eps: numOrNull(groupDraft.eps),
      weight_decay: numOrNull(groupDraft.weightDecay),
      betas: String(groupDraft.beta1).trim() === "" && String(groupDraft.beta2).trim() === ""
        ? null : [Number(groupDraft.beta1), Number(groupDraft.beta2)],
      params: members,
    };
    const res = await api.post<AnyRec>("/optimizer/group", body);
    setNotice(`Group ${groupDraft.group_id} updated.`);
    return res;
  });

  const doResetMoments = () => run("reset-moments", async () => {
    if (!session) throw new Error("start an optimizer session first");
    const body: AnyRec = { session_id: session.session_id, scope: resetScope };
    if (resetScope === "param") body.param = momentParam || selectedParam;
    if (resetScope === "group") body.group_id = selectedGroup;
    const res = await api.post<AnyRec>("/optimizer/reset_moments", body);
    setMomentEditResult(null);
    setNotice(`Reset moments for ${res.reset_count} parameter(s); global step ${res.global_step_preserved} unchanged.`);
    return res;
  });

  const doEditMoment = () => run("edit-moment", async () => {
    if (!session) throw new Error("start an optimizer session first");
    const target = momentParam || selectedParam;
    if (!target) throw new Error("choose a parameter");
    const body: AnyRec = {
      session_id: session.session_id,
      param: target,
      moment: momentName,
      operation: momentOp,
      value: Number(momentValue),
    };
    const flat = momentFlat.trim();
    if (flat !== "") body.region = { kind: "index", flat: Number(flat) };
    const res = await api.post<AnyRec>("/optimizer/moments/edit", body);
    setMomentEditResult(res);
    setNotice(`Edited ${momentName} for ${res.param} (${res.operation}); live weights unchanged.`);
    return res;
  });

  const liveBadge = session
    ? (session.status === "committed" ? "live weights updated by last commit" : pending ? "pending proposal · live weights unchanged" : "live weights unchanged")
    : "no session";

  return (
    <Card title="Optimizer inspector · one real update" info="optimizer"
      hint="SGD+momentum / AdamW · accumulation · clipping · schedules · precommit pause">
      <div data-testid="optimizer-workbench">
        <p className="small" style={{ marginTop: 0 }}>
          Compose gradients from completed backward traces (valid-token weighted), configure optimizer groups/schedules, then <b>Step</b> to compute one real update on private session shadow weights. The update pauses before commit: live weights, caches and model bindings change only on <b>Commit</b>. Fork a session to edit moments/state without touching the source. All math is authoritative Python/PyTorch; previews and summaries are labeled derived displays.
        </p>

        <div className="grid2" style={{ gap: 12 }}>
          <div>
            <div className="label">1 · Session & gradient handoff (bound to active model/tokenizer)</div>
            <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 4 }}>
              <Field label="Completed backward trace">
                <select className="input" aria-label="Optimizer backward trace" data-testid="optimizer-trace-select"
                  value={traceId} onChange={(e) => setTraceId(e.target.value)} style={{ minWidth: "min(280px, 100%)" }}>
                  {eligible.length === 0 && <option value="">— no completed backward traces (run Backward above) —</option>}
                  {eligible.map((t) => (
                    <option key={t.trace_id} value={t.trace_id}>
                      {t.trace_id} · {t.binding?.plan_id || "plan"} · model rev {t.binding?.model_revision} · {t.edited ? "edited" : "raw"}
                    </option>
                  ))}
                </select>
              </Field>
              <button type="button" className="btn primary" data-testid="optimizer-start-button"
                disabled={!!busy || !traceId || !env?.available} onClick={() => void doStart()}>
                Start optimizer session
              </button>
              <button type="button" className="btn" disabled={!!busy} onClick={() => void refresh()}>Refresh traces</button>
              <Loading on={busy === "start"} label="handing off gradients…" />
            </div>
            {allTraces.length > 0 && (
              <div className="small faint" style={{ marginTop: 4 }}>
                {allTraces.map((t) => `${t.trace_id}:${t.status}${t.eligible_for_optimizer ? "" : ` (not eligible${t.stale ? ": stale live weights" : t.status !== "completed" ? ": incomplete" : ""})`}`).join(" · ")}
              </div>
            )}
            <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 8 }}>
              <Field label="Accumulate another completed trace (unequal microbatches weighted by valid tokens)">
                <select className="input" aria-label="Optimizer handoff trace" data-testid="optimizer-handoff-trace-select"
                  value={handoffTrace} onChange={(e) => setHandoffTrace(e.target.value)} style={{ minWidth: "min(240px, 100%)" }}>
                  {eligible.length === 0 && <option value="">— none —</option>}
                  {eligible.map((t) => <option key={t.trace_id} value={t.trace_id}>{t.trace_id} · weight {t.binding?.plan_id || "plan"}</option>)}
                </select>
              </Field>
              <button type="button" className="btn" data-testid="optimizer-handoff-button"
                disabled={!!busy || !session || !handoffTrace || pending} onClick={() => void doHandoff()}>
                Accumulate microbatch
              </button>
            </div>
            <ErrorBox error={error} />
            {notice && <div className="pill ok" data-testid="optimizer-notice" style={{ display: "block", whiteSpace: "normal", marginTop: 6 }}>{notice}</div>}
          </div>

          <div>
            <div className="label">Session state & binding</div>
            {!session ? <p className="faint small">No optimizer session yet. Run a backward trace to completion, then start here.</p> : (
              <div data-testid="optimizer-session">
                <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                  <span className={`pill ${session.status === "stepped" ? "warn" : session.status === "committed" ? "ok" : "accent"}`} data-testid="optimizer-status">
                    {session.status}{pending ? " · precommit" : ""}
                  </span>
                  <span className="pill mono">{session.session_id}</span>
                  {session.fork_of && <span className="pill">fork of {session.fork_of}</span>}
                  <span className="pill" data-testid="optimizer-live-badge">{liveBadge}</span>
                  <span className="pill">step {session.progress?.global_step ?? 0}</span>
                  <span className="pill">microbatches {session.accumulation?.microbatch_count ?? 0}</span>
                  <span className="pill">state {session.memory?.state_bytes ?? 0} / {session.limits?.max_state_bytes ?? "?"} B</span>
                </div>
                <div className="mono small" style={{ marginTop: 4 }}>
                  model rev {session.binding?.model_revision} · model version {session.model_version} · plan {session.binding?.plan_id} rev {session.binding?.plan_revision} · tokenizer {String(session.binding?.tokenizer_fingerprint || "").slice(0, 18)}… · live fp {String(session.live_fingerprint || "").slice(0, 22)}…
                </div>
                <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 8 }}>
                  <button type="button" className="btn primary" data-testid="optimizer-step-button"
                    disabled={!!busy || pending || !(session.accumulation?.microbatch_count > 0)} onClick={() => void doStep()}>
                    Step (precommit)
                  </button>
                  <button type="button" className="btn" data-testid="optimizer-commit-button"
                    disabled={!!busy || !pending} onClick={() => void doCommit()}>
                    Commit to live model
                  </button>
                  <button type="button" className="btn" data-testid="optimizer-discard-button"
                    disabled={!!busy || !pending} onClick={() => void doDiscard()}>
                    Discard proposal
                  </button>
                  <button type="button" className="btn" data-testid="optimizer-fork-button"
                    disabled={!!busy || session.status === "cancelled" || session.status === "expired"} onClick={() => void doFork()}>
                    Fork session
                  </button>
                  <Loading on={!!busy && ["step", "commit", "discard", "fork", "handoff"].includes(busy)} label={busy || "working…"} />
                </div>
                <div className="small" style={{ marginTop: 6 }} data-testid="optimizer-schedule">
                  schedule: {session.schedule?.type} · factor {numText(session.schedule?.factor, 5)} at step {session.schedule?.step_used}
                  {" "}(next: {numText(session.schedule_next_step_preview?.factor, 5)}) · {session.schedule?.formula}
                </div>
              </div>
            )}
          </div>
        </div>

        {session && (
          <>
            <hr style={{ border: 0, borderTop: "1px solid var(--border)", margin: "12px 0" }} />
            <div className="grid2" style={{ gap: 12 }}>
              <div>
                <div className="label">2 · Optimizer config (editable; apply while ready or in a fork if pending)</div>
                <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 4 }}>
                  <Field label="Optimizer">
                    <select className="input" data-testid="optimizer-kind-select" value={cfgForm.optimizer}
                      onChange={(e) => setCfgForm({ ...cfgForm, optimizer: e.target.value })}>
                      <option value="adamw">AdamW (decoupled decay)</option>
                      <option value="sgd">SGD with momentum</option>
                    </select>
                  </Field>
                  <Field label="lr"><input className="input mono" style={{ width: 86 }} data-testid="optimizer-lr-input" value={cfgForm.lr} onChange={(e) => setCfgForm({ ...cfgForm, lr: e.target.value })} /></Field>
                  <Field label="momentum (SGD)"><input className="input mono" style={{ width: 70 }} value={cfgForm.momentum} onChange={(e) => setCfgForm({ ...cfgForm, momentum: e.target.value })} /></Field>
                  <Field label="beta1"><input className="input mono" style={{ width: 64 }} value={cfgForm.beta1} onChange={(e) => setCfgForm({ ...cfgForm, beta1: e.target.value })} /></Field>
                  <Field label="beta2"><input className="input mono" style={{ width: 74 }} value={cfgForm.beta2} onChange={(e) => setCfgForm({ ...cfgForm, beta2: e.target.value })} /></Field>
                  <Field label="eps"><input className="input mono" style={{ width: 86 }} value={cfgForm.eps} onChange={(e) => setCfgForm({ ...cfgForm, eps: e.target.value })} /></Field>
                  <Field label="weight decay"><input className="input mono" style={{ width: 74 }} value={cfgForm.weightDecay} onChange={(e) => setCfgForm({ ...cfgForm, weightDecay: e.target.value })} /></Field>
                  <Field label="clip norm (blank off)"><input className="input mono" style={{ width: 74 }} data-testid="optimizer-clip-input" value={cfgForm.clipNorm} onChange={(e) => setCfgForm({ ...cfgForm, clipNorm: e.target.value })} /></Field>
                  <Field label="accumulation steps"><input className="input mono" style={{ width: 56 }} value={cfgForm.accumulationSteps} onChange={(e) => setCfgForm({ ...cfgForm, accumulationSteps: e.target.value })} /></Field>
                  <Field label="no-decay globs (comma separated)"><input className="input mono" style={{ width: 230 }} value={cfgForm.noDecay} onChange={(e) => setCfgForm({ ...cfgForm, noDecay: e.target.value })} /></Field>
                  <Field label="schedule"><select className="input" value={cfgForm.scheduleType} onChange={(e) => setCfgForm({ ...cfgForm, scheduleType: e.target.value })}>
                    <option value="constant">constant</option><option value="linear">linear</option><option value="cosine">cosine</option>
                  </select></Field>
                  <Field label="warmup steps"><input className="input mono" style={{ width: 56 }} value={cfgForm.warmupSteps} onChange={(e) => setCfgForm({ ...cfgForm, warmupSteps: e.target.value })} /></Field>
                  <Field label="total steps"><input className="input mono" style={{ width: 64 }} value={cfgForm.totalSteps} onChange={(e) => setCfgForm({ ...cfgForm, totalSteps: e.target.value })} /></Field>
                  <Field label="min lr ratio"><input className="input mono" style={{ width: 64 }} value={cfgForm.minLrRatio} onChange={(e) => setCfgForm({ ...cfgForm, minLrRatio: e.target.value })} /></Field>
                  <button type="button" className="btn primary" data-testid="optimizer-apply-config-button"
                    disabled={!!busy || pending} onClick={() => void doApplyConfig()}>Apply config</button>
                  <Loading on={busy === "config"} label="validating…" />
                </div>
                {pending && <p className="faint small">A step is pending. Commit/discard it, or Fork and edit the fork&apos;s config/state.</p>}
                <div className="label" style={{ marginTop: 10 }}>Accumulated microbatches · exact reduction order</div>
                <div className="small mono" data-testid="optimizer-accumulation" style={{ marginTop: 3 }}>
                  {session.accumulation?.formula} · total valid tokens = {numText(session.accumulation?.total_valid_tokens, 6)}
                </div>
                {(session.accumulation?.microbatches || []).length > 0 ? (
                  <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse", marginTop: 4 }}>
                    <thead><tr><th align="left">#</th><th align="left">trace</th><th align="left">plan</th><th align="right">valid tokens</th><th align="right">present</th><th align="right">zero</th><th align="left">edited</th></tr></thead>
                    <tbody>
                      {session.accumulation.microbatches.map((m: AnyRec) => (
                        <tr key={m.microbatch_index}>
                          <td>{m.microbatch_index}</td><td className="mono">{m.trace_id}</td>
                          <td>{m.plan_id} r{m.plan_revision}</td><td align="right" className="mono">{numText(m.valid_token_weight, 5)}</td>
                          <td align="right">{m.present_params}</td><td align="right">{m.zero_gradient_params}</td><td>{m.edited ? "yes" : "no"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table></div>
                ) : <p className="faint small">No accumulated microbatch gradients (consumed by pending step or none handed off).</p>}
              </div>

              <div>
                <div className="label">3 · Editable parameter groups (freeze / hyperparameter overrides / membership)</div>
                <div data-testid="optimizer-groups" style={{ maxHeight: 190, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 6, padding: 4, marginTop: 4 }}>
                  <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
                    <thead><tr><th align="left">group</th><th align="right">members</th><th align="left">eff. lr / wd</th><th align="left">frozen</th><th /></tr></thead>
                    <tbody>
                      {groups.map((g) => (
                        <tr key={g.group_id} style={{ background: selectedGroup === g.group_id ? "var(--accent-soft)" : undefined }}>
                          <td><button type="button" className="btn small" onClick={() => setSelectedGroup(g.group_id)}>{g.group_id}</button></td>
                          <td align="right">{g.member_count}</td>
                          <td className="mono">{numText(g.resolved?.lr, 4)} / {numText(g.resolved?.weight_decay_base, 4)}</td>
                          <td>{g.frozen ? <span className="pill warn">frozen</span> : <span className="pill ok">active</span>}</td>
                          <td>
                            <button type="button" className="btn small" data-testid={`optimizer-freeze-${g.group_id}`}
                              disabled={!!busy || pending} onClick={() => void doFreeze(g, !g.frozen)}>
                              {g.frozen ? "Unfreeze" : "Freeze"}
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table></div>
                </div>
                {groupDraft && activeGroup && (
                  <div style={{ border: "1px solid var(--border)", borderRadius: 6, padding: 8, marginTop: 6, background: "var(--surface-2)" }}>
                    <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                      <span className="pill mono">{activeGroup.group_id}</span>
                      <Field label="name"><input className="input mono" style={{ width: 130 }} value={groupDraft.name} onChange={(e) => setGroupDraft({ ...groupDraft, name: e.target.value })} /></Field>
                      <Field label="lr override"><input className="input mono" style={{ width: 84 }} placeholder="inherit" value={groupDraft.lr} onChange={(e) => setGroupDraft({ ...groupDraft, lr: e.target.value })} /></Field>
                      <Field label="momentum"><input className="input mono" style={{ width: 64 }} placeholder="inherit" value={groupDraft.momentum} onChange={(e) => setGroupDraft({ ...groupDraft, momentum: e.target.value })} /></Field>
                      <Field label="betas"><input className="input mono" style={{ width: 54 }} placeholder="b1" aria-label="beta 1" value={groupDraft.beta1} onChange={(e) => setGroupDraft({ ...groupDraft, beta1: e.target.value })} />
                        <input className="input mono" style={{ width: 62 }} placeholder="b2" aria-label="beta 2" value={groupDraft.beta2} onChange={(e) => setGroupDraft({ ...groupDraft, beta2: e.target.value })} /></Field>
                      <Field label="eps"><input className="input mono" style={{ width: 78 }} placeholder="inherit" value={groupDraft.eps} onChange={(e) => setGroupDraft({ ...groupDraft, eps: e.target.value })} /></Field>
                      <Field label="wd override"><input className="input mono" style={{ width: 74 }} placeholder="inherit" value={groupDraft.weightDecay} onChange={(e) => setGroupDraft({ ...groupDraft, weightDecay: e.target.value })} /></Field>
                    </div>
                    <Field label="members (canonical names, comma separated)">
                      <textarea className="input mono" rows={2} value={groupDraft.members} onChange={(e) => setGroupDraft({ ...groupDraft, members: e.target.value })} />
                    </Field>
                    <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                      <button type="button" className="btn primary small" data-testid="optimizer-group-save-button"
                        disabled={!!busy || pending} onClick={() => void doSaveGroup()}>Save group</button>
                      <Loading on={busy === "group-save"} label="saving…" />
                      <span className="faint small">Overrides empty = inherit global config. No-decay glob rules apply on top of group weight decay.</span>
                    </div>
                  </div>
                )}
                <div className="label" style={{ marginTop: 10 }}>Moments & state edits (edit in a fork if a step is pending)</div>
                <div className="row small" style={{ flexWrap: "wrap", gap: 6, marginTop: 4 }}>
                  <Field label="parameter">
                    <select className="input mono" data-testid="optimizer-moment-param-select" value={momentParam}
                      onChange={(e) => { setMomentParam(e.target.value); setSelectedParam(e.target.value); }} style={{ maxWidth: 290 }}>
                      {params.map((p) => <option key={p.param} value={p.param}>{p.param}</option>)}
                    </select>
                  </Field>
                  <Field label="moment">
                    <select className="input" data-testid="optimizer-moment-select" value={momentName} onChange={(e) => setMomentName(e.target.value)}>
                      <option value="exp_avg">exp_avg (m)</option><option value="exp_avg_sq">exp_avg_sq (v)</option><option value="momentum">momentum</option>
                    </select>
                  </Field>
                  <Field label="op">
                    <select className="input" data-testid="optimizer-moment-operation" value={momentOp} onChange={(e) => setMomentOp(e.target.value)}>
                      <option value="set">set</option><option value="scale">scale</option><option value="add">add</option><option value="zero">zero</option>
                    </select>
                  </Field>
                  <Field label="value"><input className="input mono" style={{ width: 74 }} data-testid="optimizer-moment-value" value={momentValue} onChange={(e) => setMomentValue(e.target.value)} /></Field>
                  <Field label="flat index (blank = all)"><input className="input mono" style={{ width: 74 }} value={momentFlat} onChange={(e) => setMomentFlat(e.target.value)} /></Field>
                  <button type="button" className="btn" data-testid="optimizer-moment-apply-button"
                    disabled={!!busy || (pending && !session.fork_of)} onClick={() => void doEditMoment()}>Apply moment edit</button>
                </div>
                <div className="row small" style={{ flexWrap: "wrap", gap: 6, marginTop: 4 }}>
                  <Field label="reset scope">
                    <select className="input" value={resetScope} onChange={(e) => setResetScope(e.target.value)}>
                      <option value="all">all</option><option value="param">parameter</option><option value="group">group</option>
                    </select>
                  </Field>
                  <button type="button" className="btn" data-testid="optimizer-reset-moments-button"
                    disabled={!!busy || (pending && !session.fork_of)} onClick={() => void doResetMoments()}>Reset moments</button>
                  <Loading on={busy === "edit-moment" || busy === "reset-moments"} label="editing state…" />
                  {momentEditResult && (
                    <span className="faint" data-testid="optimizer-moment-edit-result">
                      last edit {momentEditResult.moment} {momentEditResult.param}: before {summaryText(momentEditResult.before)} → after {summaryText(momentEditResult.after)}
                    </span>
                  )}
                </div>
                {pending && !session.fork_of && <p className="faint small">Pending proposal: fork the session, then edit moments/config/groups in the fork (or commit/discard). </p>}
              </div>
            </div>

            <hr style={{ border: 0, borderTop: "1px solid var(--border)", margin: "12px 0" }} />
            <div className="label">4 · Inspect a parameter update (authoritative Python/PyTorch values; previews are derived displays)</div>
            <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 4 }}>
              <Field label="Parameter">
                <select className="input mono" data-testid="optimizer-param-select" value={selectedParam} onChange={(e) => setSelectedParam(e.target.value)} style={{ maxWidth: 360 }}>
                  {(updateParams.length > 0 ? updateParams : params).map((p: AnyRec) => (
                    <option key={p.param} value={p.param}>
                      {p.param}{p.updated ? " · updated" : p.frozen ? " · frozen" : " · " + (p.gradient_status || "missing")}
                    </option>
                  ))}
                </select>
              </Field>
              {update && (
                <div className="row small" style={{ flexWrap: "wrap", gap: 6 }} data-testid="optimizer-update-summary">
                  <span className="pill mono">{update.update_id}</span>
                  <span className={`pill ${update.skipped ? "warn" : update.committed ? "ok" : "accent"}`}>
                    {update.skipped ? "skipped" : update.committed ? "committed" : "pending precommit"}
                  </span>
                  <span className="pill">step {update.step_before} → {update.step_after}</span>
                  <span className="pill">{update.optimizer}</span>
                  <span className="pill">global norm {numText(update.clipping?.global_grad_norm, 5)}</span>
                  <span className="pill">clip factor {numText(update.clipping?.coefficient, 5)}</span>
                  <span className="pill">updated {update.summary?.updated_params ?? 0} · skipped {update.summary?.missing_params ?? 0}</span>
                </div>
              )}
            </div>
            {update && (
              <div className="small" style={{ marginTop: 4 }}>
                <div><b>Reduction:</b> <span className="mono">{update.reduction?.formula}</span></div>
                <div><b>Clipping:</b> <span className="mono">{update.clipping?.formula}</span> · applied {String(update.clipping?.applied)} · global norm {numText(update.clipping?.global_grad_norm, 6)} · coef {numText(update.clipping?.coefficient, 6)}</div>
                <div><b>Schedule:</b> <span className="mono">{update.schedule?.formula}</span> · factor {numText(update.schedule?.factor, 6)} (step used {update.schedule?.step_used})</div>
              </div>
            )}
            {updateParams.length > 0 && (
              <div className="scroll-x" style={{ maxHeight: 190, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 6, padding: 4, marginTop: 6 }}>
                <table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
                  <thead><tr><th align="left">param</th><th align="left">group</th><th>gradient</th><th>updated</th><th align="right">raw L2</th><th align="right">clipped L2</th><th align="right">scheduled lr</th><th align="right">before L2</th><th align="right">after L2</th></tr></thead>
                  <tbody>
                    {updateParams.map((p: AnyRec) => (
                      <tr key={p.param} data-testid={`optimizer-param-row-${p.param}`} onClick={() => setSelectedParam(p.param)}
                        style={{ cursor: "pointer", background: selectedParam === p.param ? "var(--accent-soft)" : undefined }}>
                        <td className="mono">{p.param}</td><td>{p.group_id}</td>
                        <td>{p.gradient_status}{p.frozen ? " / frozen" : ""}</td>
                        <td>{p.updated ? "yes" : "no"}</td>
                        <td align="right" className="mono">{numText(p.raw_gradient?.l2, 5)}</td>
                        <td align="right" className="mono">{numText(p.clipped_gradient?.l2, 5)}</td>
                        <td align="right" className="mono">{numText(p.scheduled_lr, 5)}</td>
                        <td align="right" className="mono">{numText(p.weight_before?.l2, 5)}</td>
                        <td align="right" className="mono">{numText(p.weight_after?.l2, 5)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {detailParam && (
              <div data-testid="optimizer-param-detail" style={{ border: "1px solid var(--border)", borderRadius: 6, padding: 8, marginTop: 6, background: "var(--surface-2)" }}>
                <div className="row small" style={{ flexWrap: "wrap", gap: 6 }}>
                  <span className="pill mono">{detailParam.param}</span>
                  {detailParam.aliases && detailParam.aliases.length > 1 && <span className="pill">aliases {detailParam.aliases.join(", ")}</span>}
                  {detailParam.tied_shared && <span className="pill">tied/shared · updated once</span>}
                  <span className={`pill ${detailParam.gradient_status === "missing" ? "warn" : detailParam.gradient_status === "zero" ? "accent" : "ok"}`}>gradient: {detailParam.gradient_status}</span>
                  <span className="pill">{detailParam.group_id}</span>
                </div>
                {detailParam.reason && <div className="small faint">skipped reason: {detailParam.reason}</div>}
                <div className="grid2" style={{ gap: 10, marginTop: 6 }}>
                  <div>
                    <div className="small"><b>Raw gradient</b> <span className="faint">(weighted reduction of {session.accumulation?.microbatch_count ?? 0} microbatch(es), authoritative)</span></div>
                    <SummaryPreview summary={detailParam.raw_gradient} testid="optimizer-raw-gradient" />
                    <div className="small" style={{ marginTop: 6 }}><b>Clipped gradient</b> <span className="faint">(derived application of clip coefficient to raw gradient, authoritative tensor)</span></div>
                    <SummaryPreview summary={detailParam.clipped_gradient} testid="optimizer-clipped-gradient" />
                    {detailParam.normalized_direction && (
                      <>
                        <div className="small" style={{ marginTop: 6 }}><b>Normalized direction</b> <span className="faint">(m_hat / (sqrt(v)/sqrt(bc2) + eps))</span></div>
                        <SummaryPreview summary={detailParam.normalized_direction} testid="optimizer-normalized-direction" />
                      </>
                    )}
                    {detailParam.decoupled_decay && (
                      <>
                        <div className="small" style={{ marginTop: 6 }}><b>Decoupled decay</b> <span className="faint">(-lr * wd * p_before)</span></div>
                        <SummaryPreview summary={detailParam.decoupled_decay} testid="optimizer-decoupled-decay" />
                      </>
                    )}
                  </div>
                  <div>
                    <div className="small"><b>Weight before → after</b> <span className="faint">(authoritative tensors)</span></div>
                    <SummaryPreview summary={detailParam.weight_before} testid="optimizer-weight-before" />
                    <SummaryPreview summary={detailParam.weight_after} testid="optimizer-weight-after" />
                    {detailParam.bias_correction && (
                      <div className="small mono" style={{ marginTop: 4 }} data-testid="optimizer-bias-correction">
                        bias correction: t={detailParam.bias_correction.param_step} · bc1={numText(detailParam.bias_correction.bias_correction1, 6)} · bc2={numText(detailParam.bias_correction.bias_correction2, 6)} · {detailParam.bias_correction.formula}
                      </div>
                    )}
                    <div className="small mono" style={{ marginTop: 4 }}>scheduled lr {numText(detailParam.scheduled_lr, 6)} · base lr {numText(detailParam.base_lr, 5)} · factor {numText(detailParam.schedule_factor, 5)} · wd {numText(detailParam.weight_decay, 5)} {detailParam.decay_rule ? `(no-decay rule ${detailParam.decay_rule})` : ""}</div>
                    {detailParam.moments && Object.entries(detailParam.moments).map(([name, mom]: [string, any]) => (
                      <div key={name} className="small" style={{ marginTop: 5 }}>
                        <b>{name}</b> before: {summaryText(mom?.before)} · after: {summaryText(mom?.after)}
                        <SummaryPreview summary={mom?.after} testid={`optimizer-moment-${name}`} />
                      </div>
                    ))}
                    {detailParam.formula && <div className="small faint mono" style={{ marginTop: 4 }}>formula: {detailParam.formula}</div>}
                  </div>
                </div>
              </div>
            )}
            {session && detailParam && !updateParams.find((p) => p.param === selectedParam) && (
              <div className="small mono" style={{ marginTop: 4 }}>
                session state: weight {summaryText(detailParam.weight)} · raw gradient {summaryText(detailParam.raw_gradient)} · param step {detailParam.param_step} · moments {["momentum", "exp_avg", "exp_avg_sq"].map((m) => `${m}:${detailParam.moments?.[m] ? summaryText(detailParam.moments[m]) : "unset"}`).join(" · ")}
              </div>
            )}
          </>
        )}
      </div>
    </Card>
  );
}
