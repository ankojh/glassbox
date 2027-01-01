import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { Card, Explain, Stat } from "../components/ui";
import { big, bytes } from "../lib/color";
import { useLab } from "../store";

type Reason = { code: string; message: string; detail?: any };
type Capability = { supported?: boolean; detail?: string; [k: string]: any };

export type ModelEntry = {
  id: string;
  name?: string;
  compatible: boolean;
  loadable?: boolean;
  family?: string;
  adapter_id?: string;
  format?: string | null;
  config?: Record<string, any>;
  tokenizer?: Record<string, any>;
  weights?: Record<string, any>;
  estimate?: Record<string, any>;
  capabilities?: Record<string, Capability>;
  reasons?: Reason[];
  fingerprint?: string;
  offline?: boolean;
  active_candidate?: boolean;
  built?: boolean;
  source?: string;
  untrained?: boolean;
  trained?: boolean;
  created_at?: number;
  provenance?: Record<string, any> | null;
};

export type ModelActive = {
  loaded: boolean;
  state: "loaded" | "unloaded";
  model_id?: string | null;
  name?: string | null;
  family?: string | null;
  adapter_id?: string | null;
  model_revision: number;
  fingerprint?: string | null;
  params?: number;
  dtypes?: string[];
  format?: string | null;
  config?: Record<string, any>;
  weights?: Record<string, any>;
  capabilities?: Record<string, Capability>;
  recovery?: Record<string, any> | null;
  labels?: Record<string, any>;
  source?: string;
  untrained?: boolean;
  trained?: boolean;
  training_status?: string;
  builder?: Record<string, any> | null;
  provenance?: Record<string, any> | null;
};

export type ModelStatus = {
  ok: boolean;
  schema: string;
  version: number;
  workspace_id?: string;
  model_revision: number;
  active: ModelActive;
  swap?: {
    swap_id: string;
    target_model_id: string;
    started_at?: number;
    cancelling?: boolean;
    model_revision?: number;
  } | null;
  recovery?: Record<string, any> | null;
  revision_log?: Record<string, any>[];
  offline?: boolean;
  swapped?: boolean;
  unloaded?: boolean;
  already_unloaded?: boolean;
  previous_model_revision?: number;
  selection_persisted?: boolean;
  labels?: Record<string, any>;
};

export type ModelCatalog = ModelStatus & {
  models: ModelEntry[];
  roots_count?: number;
};

const CAP_ORDER = [
  "configuration", "shapes", "weights", "graph_operations", "cache",
  "edits", "gradients", "modality", "stop_policy", "tokenizer",
  "position_encoding", "long_context", "debugger", "rope", "gate", "moe", "cross",
];

const CAP_LABEL: Record<string, string> = {
  configuration: "Configuration",
  shapes: "Shapes",
  weights: "Weights",
  graph_operations: "Graph operations",
  cache: "KV cache",
  edits: "Edits",
  gradients: "Gradients",
  modality: "Modality",
  stop_policy: "Stop policy",
  tokenizer: "Tokenizer",
  position_encoding: "Position encoding",
  long_context: "Long context",
  debugger: "Debugger events",
  rope: "RoPE controls",
  gate: "Gate controls",
  moe: "MoE block",
  cross: "Encoder / cross-attention",
};

const modelApi = {
  status: () => api.get<ModelStatus>("/model/status"),
  catalog: () => api.get<ModelCatalog>("/models"),
  swap: (model_id: string, expected_model_revision: number, swap_id: string, signal?: AbortSignal) =>
    api.post<ModelStatus>("/model/swap", { model_id, expected_model_revision, swap_id }, { signal }),
  cancel: (swap_id?: string) =>
    api.post<any>("/model/swap/cancel", swap_id ? { swap_id } : {}),
  unload: (expected_model_revision: number) =>
    api.post<ModelStatus>("/model/unload", { expected_model_revision }),
};

function shortHash(fp?: string | null): string {
  if (!fp) return "—";
  return fp.length > 24 ? `${fp.slice(0, 18)}…` : fp;
}

function capabilitySummary(caps: Record<string, Capability> | undefined): string {
  if (!caps) return "—";
  const keys = CAP_ORDER.filter((k) => caps[k]);
  const ok = keys.filter((k) => caps[k]?.supported !== false).length;
  return `${ok}/${keys.length} supported`;
}

function CapabilityMatrix({ caps, title }: { caps?: Record<string, Capability>; title: string }) {
  const keys = useMemo(() => {
    const present = Object.keys(caps || {});
    const ordered = CAP_ORDER.filter((k) => present.includes(k));
    return [...ordered, ...present.filter((k) => !CAP_ORDER.includes(k))];
  }, [caps]);
  return (
    <Card title={title} hint="capability matrix · derived from local checkpoint metadata">
      {!caps || keys.length === 0 ? (
        <p className="muted small">No capability information available.</p>
      ) : (
        <div className="scroll-x"><table className="t">
          <thead>
            <tr><th>capability</th><th>status</th><th>detail</th></tr>
          </thead>
          <tbody>
            {keys.map((key) => {
              const cap = caps[key] || {};
              const ok = cap.supported !== false;
              return (
                <tr key={key}>
                  <td>{CAP_LABEL[key] || key}</td>
                  <td><span className={`pill ${ok ? "ok" : "danger"}`}>{ok ? "supported" : "unavailable"}</span></td>
                  <td className="small">
                    {cap.detail || "—"}
                    {key === "shapes" && (cap.layers != null || cap.hidden_size != null) && (
                      <span className="faint"> · {cap.layers}L × {cap.hidden_size}d · {cap.heads}Q/{cap.kv_heads}KV · vocab {cap.vocab_size} · ctx {cap.context}</span>
                    )}
                    {key === "configuration" && (
                      <span className="faint">
                        {cap.variant_profile ? ` · profile ${cap.variant_profile}` : ""}
                        {cap.tie_policy ? ` · tie ${cap.tie_policy}` : ""}
                        {cap.projection_biases ? ` · biases ${Object.entries(cap.projection_biases).filter(([, v]) => v).map(([k]) => k).join("/") || "none"}` : ""}
                      </span>
                    )}
                    {key === "weights" && (
                      <span className="faint"> · tie_word_embeddings={String(cap.tied_embeddings)} · {(cap.allowed_dtypes || []).join(", ")}</span>
                    )}
                    {key === "modality" && Array.isArray(cap.modalities) && (
                      <span className="faint"> · {(cap.modalities || []).join(", ")}</span>
                    )}
                    {key === "stop_policy" && Array.isArray(cap.eos_ids) && cap.eos_ids.length > 0 && (
                      <span className="faint"> · EOS {cap.eos_ids.join(", ")}</span>
                    )}
                    {key === "tokenizer" && cap.vocab_size != null && (
                      <span className="faint"> · vocab {cap.vocab_size} · merges {cap.merges}</span>
                    )}
                    {(key === "rope" || key === "gate" || cap.supported === false) && cap.reason && (
                      <span className="faint"> · reason: {String(cap.reason)}</span>
                    )}
                    {key === "cross" && (
                      <span className="faint"> · mode {cap.arch_mode} · source {cap.source_attention} · target {String(cap.target_attention)} · generation {String(cap.supports_generation)}</span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table></div>
      )}
    </Card>
  );
}

export function ModelPicker() {
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [unloading, setUnloading] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const swapIdRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const loadAll = useCallback(async (quiet = false) => {
    if (!quiet) setLoading(true);
    try {
      const [st, cat] = await Promise.all([modelApi.status(), modelApi.catalog()]);
      setStatus(st);
      setCatalog(cat);
      const activeId = st.active?.model_id || cat.active?.model_id;
      setSelectedId((prev) => {
        if (prev && cat.models.some((m) => m.id === prev)) return prev;
        if (activeId && cat.models.some((m) => m.id === activeId)) return activeId;
        return cat.models.find((m) => m.compatible)?.id ?? cat.models[0]?.id ?? null;
      });
    } catch (e: any) {
      setError(String(e?.message || e));
    } finally {
      if (!quiet) setLoading(false);
    }
  }, []);

  const syncWorkspaceAfterModelChange = useCallback(async () => {
    const st = useLab.getState();
    try {
      const info = await api.get<any>("/info");
      st.syncModelRevision(info.model_revision ?? info.model?.model_revision, info.model?.model_id);
      st.set({ info });
    } catch (e: any) {
      setError(String(e?.message || e));
    }
    await st.refresh();
    await loadAll(true);
  }, [loadAll]);

  useEffect(() => {
    void loadAll();
    return () => {
      if (swapIdRef.current) {
        // Best-effort cancellation if the picker unmounts while a local load is in flight.
        void modelApi.cancel(swapIdRef.current).catch(() => {});
      }
      abortRef.current?.abort();
    };
  }, [loadAll]);

  const currentRevision = status?.model_revision ?? status?.active?.model_revision ?? 0;
  const active = status?.active;
  const models = catalog?.models ?? [];
  const selected = useMemo(
    () => models.find((m) => m.id === selectedId)
      ?? (active?.model_id ? {
        id: active.model_id, name: active.name || active.model_id, compatible: active.loaded,
        family: active.family, adapter_id: active.adapter_id, capabilities: active.capabilities,
        reasons: [], config: active.config, weights: active.weights,
      } as ModelEntry : undefined),
    [models, selectedId, active],
  );

  const swap = async (modelId: string) => {
    if (!status || busyId || unloading) return;
    const swapId = `msw-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
    swapIdRef.current = swapId;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setBusyId(modelId);
    setError(null);
    setNotice(null);
    try {
      const res = await modelApi.swap(modelId, currentRevision, swapId, ctrl.signal);
      setStatus(res);
      setNotice(
        `Loaded ${res.active?.name || modelId} at model revision ${res.model_revision} (previous revision ${res.previous_model_revision ?? currentRevision}). ` +
        `Session, cache, traces, breakpoints, tours and jobs now address revision ${res.model_revision}; durable records/files stay in this workspace.`,
      );
      await syncWorkspaceAfterModelChange();
      setSelectedId(modelId);
    } catch (e: any) {
      const reason = e?.data?.error?.details?.reason;
      const reasons = e?.data?.error?.details?.reasons;
      const detail = Array.isArray(reasons) && reasons.length
        ? ` Incompatibility: ${reasons.map((r: Reason) => r.code).join(", ")}.`
        : "";
      if (e?.name === "AbortError" || reason === "swap_cancelled") {
        setNotice(`Swap cancelled (${reason || "aborted"}). Active state was preserved.`);
      } else {
        setError(`Swap rejected: ${String(e?.message || e)}.${detail} Active model state was preserved.`);
      }
      await loadAll(true);
    } finally {
      setBusyId(null);
      swapIdRef.current = null;
      abortRef.current = null;
    }
  };

  const cancelSwap = async () => {
    const sid = swapIdRef.current || status?.swap?.swap_id;
    if (!sid) return;
    setCancelling(true);
    try {
      const res = await modelApi.cancel(sid);
      if (res?.cancelling) setNotice(`Cancelling swap ${sid}… the active model revision remains ${res.model_revision}.`);
      else setNotice("No matching swap was in flight.");
    } catch (e: any) {
      setError(String(e?.message || e));
    } finally {
      setCancelling(false);
    }
  };

  const unload = async () => {
    if (!status || busyId || unloading) return;
    setUnloading(true);
    setError(null);
    setNotice(null);
    try {
      const res = await modelApi.unload(currentRevision);
      setStatus(res);
      setNotice(
        res.already_unloaded
          ? "No model is loaded; active state was already unloaded."
          : `Unloaded the live model at model revision ${res.model_revision}. Live memory was released; saved records/files stay durable in this workspace until loaded again.`,
      );
      await syncWorkspaceAfterModelChange();
    } catch (e: any) {
      setError(`Unload rejected: ${String(e?.message || e)}. Active model state was preserved.`);
      await loadAll(true);
    } finally {
      setUnloading(false);
    }
  };

  const swapActive = !!status?.swap || !!busyId;

  return (
    <Card
      title="Local model registry"
      hint="inspect before load · offline local roots · workspace-scoped swap/unload"
      actions={
        <div className="row" style={{ gap: 4 }}>
          <button type="button" className="btn sm" disabled={loading} onClick={() => void loadAll()}>
            {loading ? "Inspecting…" : "Refresh models"}
          </button>
          <button
            type="button"
            className="btn sm ghost"
            disabled={!active?.loaded || unloading || !!busyId || !!status?.swap}
            onClick={() => void unload()}
          >
            {unloading ? "Unloading…" : "Unload model"}
          </button>
          {swapActive && (
            <button type="button" className="btn sm" disabled={cancelling} onClick={() => void cancelSwap()}>
              {cancelling ? "Cancelling…" : "Cancel swap"}
            </button>
          )}
        </div>
      }
    >
      {error && <div className="error" style={{ marginBottom: 8 }}>{error}</div>}
      {notice && <div className="pill ok" style={{ display: "block", marginBottom: 8, whiteSpace: "normal" }}>{notice}</div>}
      {status?.swap && (
        <div className="pill warn" style={{ display: "block", marginBottom: 8, whiteSpace: "normal" }}>
          Swapping to <span className="mono">{status.swap.target_model_id}</span> (swap {status.swap.swap_id}) · active revision stays {status.model_revision} until activation completes.
        </div>
      )}
      {status?.recovery && (
        <div className="pill warn" style={{ display: "block", marginBottom: 8, whiteSpace: "normal" }}>
          Recovery record: {status.recovery.action} · {status.recovery.reason} ·{" "}
          {status.recovery.active_preserved ? "active state preserved" : status.recovery.message || "see details"}.
        </div>
      )}
      {active && (
        <div className="grid3">
          <Stat
            label="active checkpoint"
            value={active.loaded ? (active.provenance?.name || active.builder?.name || active.name || active.model_id || "loaded") : "unloaded"}
            sub={active.loaded
              ? `${active.family || "?"} · adapter ${active.adapter_id || "?"} · ${active.format || "?"}${active.untrained ? " · untrained randomly initialized model" : active.trained && active.source === "workspace_builder" ? " · trained from scratch" : ""}`
              : "load a compatible local checkpoint below to resume calculations"}
          />
          <Stat
            label="model revision"
            value={active.model_revision ?? currentRevision}
            sub={`session / traces / breakpoints / tours / jobs bound to this revision`}
          />
          <Stat
            label="parameters (derived)"
            value={active.loaded ? big(active.params || 0) : "—"}
            sub={active.loaded
              ? `${(active.dtypes || []).join(", ")} · fp32 compute ${bytes(active.weights?.compute_bytes || 0)} · storage ${bytes(active.weights?.storage_bytes || 0)}`
              : "memory released"}
          />
        </div>
      )}
      {active?.loaded && active.untrained && (
        <div className="dbg-alert dbg-alert-warn" role="status" data-testid="picker-untrained-label" style={{ marginTop: 8 }}>
          <strong>Untrained model</strong>
          <span>This checkpoint was randomly initialized from scratch by the model builder; no training has been performed. Its token predictions are not meaningful language yet.</span>
        </div>
      )}
      {active?.loaded && (
        <p className="muted small" style={{ marginTop: 8 }}>
          Checkpoint fingerprint <span className="mono">{shortHash(active.fingerprint)}</span> · model{" "}
          <span className="mono">{active.model_id}</span>. Logits, hooks, cache, edits, gradients and stop decisions are
          authoritative Python calculations on this revision; the matrix and size estimates below are derived by
          inspect-before-load. Local roots only, no network or remote code; checkpoint files are never modified.
        </p>
      )}

      <div className="scroll-x"><table className="t" style={{ marginTop: 10 }}>
        <thead>
          <tr><th>local model</th><th>compatibility</th><th>shapes / weights</th><th>capabilities</th><th></th></tr>
        </thead>
        <tbody>
          {models.length === 0 && (
            <tr><td colSpan={5} className="muted small">No local checkpoint directories were found below the configured model roots.</td></tr>
          )}
          {models.map((m) => {
            const isActive = !!active?.loaded && active.model_id === m.id;
            const busy = busyId === m.id;
            return (
              <tr key={m.id} className={selectedId === m.id ? "sel" : undefined}>
                <td>
                  <div>
                    <b>{m.provenance?.name || m.name || m.id}</b>{" "}
                    {m.active_candidate && <span className="pill ghost">default</span>}
                    {m.built && (
                      m.trained
                        ? <span className="pill ok" data-testid={`built-trained-${m.id}`}>built · trained</span>
                        : <span className="pill warn" data-testid={`built-untrained-${m.id}`}>built · untrained</span>
                    )}
                  </div>
                  <div className="mono small faint">{m.id} · {m.family || "?"} · {m.format || "no weights"}{m.source === "workspace_builder" ? " · owner-private builder store" : ""}</div>
                  {m.fingerprint && <div className="mono faint small">{shortHash(m.fingerprint)}</div>}
                </td>
                <td>
                  <span className={`pill ${m.compatible ? "ok" : "danger"}`}>
                    {m.compatible ? (isActive ? "active" : "compatible") : "incompatible"}
                  </span>
                  {(m.reasons || []).length > 0 && (
                    <ul className="small" style={{ margin: "6px 0 0 16px", padding: 0 }}>
                      {(m.reasons || []).slice(0, 4).map((r, i) => (
                        <li key={`${r.code}-${i}`}><span className="mono">{r.code}</span>: {r.message}</li>
                      ))}
                      {(m.reasons || []).length > 4 && (
                        <li className="faint">+{(m.reasons || []).length - 4} more reason(s)</li>
                      )}
                    </ul>
                  )}
                </td>
                <td className="small">
                  {m.config?.num_hidden_layers != null ? (
                    <>
                      <div>{m.config.num_hidden_layers}L × {m.config.hidden_size}d · {m.config.num_attention_heads}Q/{m.config.num_key_value_heads}KV</div>
                      <div className="faint">vocab {m.config.vocab_size} · ctx {m.config.max_position_embeddings} · act {m.config.hidden_act}</div>
                      <div className="faint">tie={String(m.config.tie_word_embeddings)} · {m.weights?.shard_count ?? "?"} shard(s) · {m.weights?.params ? big(m.weights.params) : "?"} params</div>
                      <div className="faint">est. allocation {bytes(m.estimate?.estimated_allocation_bytes || 0)} / {bytes(m.estimate?.limits?.max_alloc_bytes || 0)}</div>
                    </>
                  ) : "—"}
                </td>
                <td className="small">
                  {capabilitySummary(m.capabilities)}
                  <div className="faint">{m.tokenizer?.effective_vocab_size != null ? `tok vocab ${m.tokenizer.effective_vocab_size} · eos ${m.tokenizer.eos_id}` : "tokenizer unavailable"}</div>
                </td>
                <td>
                  <div className="row" style={{ gap: 4 }}>
                    <button
                      type="button"
                      className="btn sm ghost"
                      onClick={() => setSelectedId(m.id)}
                      aria-label={`Inspect ${m.id}`}
                    >
                      Inspect
                    </button>
                    <button
                      type="button"
                      className="btn sm primary"
                      disabled={!m.compatible || isActive || !!busyId || unloading || !!status?.swap}
                      onClick={() => void swap(m.id)}
                      aria-label={`${isActive ? "Active" : active?.loaded ? "Swap to" : "Load"} ${m.id}`}
                    >
                      {busy ? "Loading…" : isActive ? "Active" : active?.loaded ? "Swap to" : "Load"}
                    </button>
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table></div>

      {selected && (
        <div style={{ marginTop: 14 }}>
          <CapabilityMatrix
            caps={selected.capabilities}
            title={`Capability matrix · ${selected.name || selected.id}`}
          />
        </div>
      )}

      <Explain title="How inspect-before-load and recovery work">
        <p>
          The picker lists only local checkpoint directories found below configured local roots. Choosing a model
          never accepts an arbitrary filesystem path or code. Before any tensor is allocated, the registry validates
          <code>config.json</code>, <code>tokenizer.json</code>, safetensors headers or shard indexes, tensor keys,
          shapes, dtypes, tie rules, special token IDs, context length and bounded memory estimates.
        </p>
        <p>
          A failed or cancelled swap builds the new runtime off to the side and leaves the active model, session,
          cache, edits and jobs at the current <b>model revision</b>. Only a fully validated replacement is activated
          atomically at revision + 1. Unloading releases live memory but keeps durable owner records/files until you
          load a model again. Displayed parameters, memory estimates and capability flags are derived metadata;
          authoritative model mathematics happens in Python and every payload is bound to its model revision.
        </p>
      </Explain>
    </Card>
  );
}
