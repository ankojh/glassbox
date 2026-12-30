import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card } from "../components/ui";
import { controlApi } from "../control";
import { refreshStatus } from "../debug/controller";

type Mode = "v1" | "control";
type AnyObj = Record<string, any>;

let surgeryCmdSeq = 0;
function newCmd(prefix: string): string {
  surgeryCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${surgeryCmdSeq.toString(36)}`.slice(0, 100);
}

function errText(e: any): string {
  const body = e?.data;
  const err = body?.error;
  if (err && typeof err === "object") {
    const details = err.details || {};
    const reason = details.reason ? ` (${details.reason})` : "";
    return `${err.code || "error"}: ${err.message || body?.detail || e?.message || "request failed"}${reason}`;
  }
  return String(body?.detail || e?.message || e || "request failed");
}

function isAbortError(e: any): boolean {
  return e?.name === "AbortError" || /aborted|cancelled/i.test(String(e?.message || ""));
}

function isTransientControlRace(e: any): boolean {
  const err = e?.data?.error || {};
  const status = Number(e?.status ?? err.status ?? 0);
  return status === 409 || err.code === "stale" || err.code === "busy";
}

function strictNum(raw: string): number | null {
  const s = String(raw ?? "").trim();
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function fmtCell(v: any, digits = 6): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "string") return v;
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v !== "number") return String(v);
  if (Number.isNaN(v)) return "NaN";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "−∞";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function fmtBytes(n: any): string {
  const v = Number(n);
  if (!Number.isFinite(v)) return "—";
  if (v < 1024) return `${v} B`;
  if (v < 1024 * 1024) return `${(v / 1024).toFixed(2)} KB`;
  if (v < 1024 * 1024 * 1024) return `${(v / (1024 * 1024)).toFixed(2)} MB`;
  return `${(v / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function StatPill({ label, children, title }: { label: string; children: React.ReactNode; title?: string }) {
  return (
    <span className="pill" title={title || label}>
      <span className="faint">{label} </span>
      <b className="num">{children}</b>
    </span>
  );
}

function NumField({
  label, value, onChange, testId, width = 68, step = 1, min, max, disabled = false,
}: {
  label: string; value: string; onChange: (v: string) => void; testId: string;
  width?: number; step?: number; min?: number; max?: number; disabled?: boolean;
}) {
  return (
    <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
      <span className="faint">{label}</span>
      <input
        type="number"
        step={step}
        min={min}
        max={max}
        disabled={disabled}
        className="input num"
        style={{ width, padding: "3px 5px", height: 26 }}
        data-testid={testId}
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      />
    </label>
  );
}

type SlotDraft = {
  id: string;
  source: string;
  bypass: boolean;
  attn_scale: string;
  mlp_scale: string;
  mask: string;
  activation: string;
  input_norm: string;
  post_norm: string;
  rope: string;
  rope_theta: string;
  rope_scale: string;
};

function toDraft(slots: AnyObj[]): SlotDraft[] {
  return (slots || []).map((s: AnyObj, i: number) => ({
    id: String(s.id ?? `slot-${i}`),
    source: String(s.source ?? 0),
    bypass: !!s.bypass,
    attn_scale: String(s.attn_scale ?? 1),
    mlp_scale: String(s.mlp_scale ?? 1),
    mask: String(s.mask ?? "inherit"),
    activation: String(s.activation ?? "inherit"),
    input_norm: s.input_norm === true ? "true" : s.input_norm === false ? "false" : "inherit",
    post_norm: s.post_norm === true ? "true" : s.post_norm === false ? "false" : "inherit",
    rope: String(s.rope ?? "inherit"),
    rope_theta: s.rope_theta === null || s.rope_theta === undefined ? "" : String(s.rope_theta),
    rope_scale: s.rope_scale === null || s.rope_scale === undefined ? "" : String(s.rope_scale),
  }));
}

function parseSwitch(v: string): any {
  if (v === "true") return true;
  if (v === "false") return false;
  return "inherit";
}

function fromDraft(slots: SlotDraft[], emptyPolicy: string): { graph?: AnyObj; error?: string } {
  const out: AnyObj[] = [];
  for (let i = 0; i < slots.length; i++) {
    const s = slots[i];
    const src = Number(String(s.source).trim());
    if (!Number.isInteger(src)) return { error: `slot ${i} source must be an integer` };
    const attn = strictNum(s.attn_scale);
    const mlp = strictNum(s.mlp_scale);
    if (attn == null || mlp == null) return { error: `slot ${i} residual scales must be finite numbers` };
    let theta: number | null = null;
    if (String(s.rope_theta).trim() !== "") {
      theta = strictNum(s.rope_theta);
      if (theta == null) return { error: `slot ${i} rope_theta must be finite or empty` };
    }
    let rscale: number | null = null;
    if (String(s.rope_scale).trim() !== "") {
      rscale = strictNum(s.rope_scale);
      if (rscale == null) return { error: `slot ${i} rope_scale must be finite or empty` };
    }
    out.push({
      id: s.id,
      source: src,
      bypass: s.bypass,
      attn_scale: attn,
      mlp_scale: mlp,
      mask: s.mask,
      activation: s.activation,
      input_norm: parseSwitch(s.input_norm),
      post_norm: parseSwitch(s.post_norm),
      rope: s.rope,
      rope_theta: theta,
      rope_scale: rscale,
    });
  }
  return {
    graph: {
      schema: "glassbox.v2.graph",
      version: 1,
      active: true,
      name: "surgery",
      empty_policy: emptyPolicy,
      slots: out,
    },
  };
}

function uniqueSlotId(slots: SlotDraft[], base: string): string {
  const used = new Set(slots.map((s) => s.id));
  let id = base;
  let n = 1;
  while (used.has(id)) {
    n += 1;
    id = `${base}-${n}`;
  }
  return id;
}

export function SurgeryWorkbench({ mode, compact = false }: { mode: Mode; compact?: boolean }) {
  const labState = useLab((s) => s.state);
  const labInfo = useLab((s) => s.info);
  const labRev = useLab((s) => s.rev);
  const snap = useLab((s) => s.debug.snapshot);
  const cap = useLab((s) => s.debug.capability);
  const ownershipLost = useLab((s) => s.debug.ownershipLost);
  const pendingMap = useLab((s) => s.debug.pending);
  const pendingBusy = useMemo(
    () => Object.values(pendingMap || {}).some((p: any) => p && p.status === "inflight"),
    [pendingMap],
  );

  const [v1Data, setV1Data] = useState<AnyObj | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [refreshNonce, setRefreshNonce] = useState(0);
  const [draftSlots, setDraftSlots] = useState<SlotDraft[]>([]);
  const [draftEmptyPolicy, setDraftEmptyPolicy] = useState("reject");
  const [override, setOverride] = useState<{ params: AnyObj; label: string } | null>(null);
  const [presetName, setPresetName] = useState("my graph");
  const [previewData, setPreviewData] = useState<AnyObj | null>(null);
  const [previewBase, setPreviewBase] = useState<AnyObj | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const previewSeq = useRef(0);
  const [applying, setApplying] = useState(false);
  const [applyError, setApplyError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<AnyObj | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [previousOpen, setPreviousOpen] = useState(false);

  const controlReady = mode !== "control" || (!!snap && !!cap && !ownershipLost);
  const controlEditable =
    controlReady && !!snap && (snap.state === "ready" || snap.state === "paused") && !snap.closed;
  const steppingHeld = mode === "control" && (pendingBusy || snap?.state === "running" || snap?.state === "pause_requested");
  const controlSurgery = snap?.surgery || null;
  const serverGraph: AnyObj | null =
    mode === "v1" ? (v1Data?.graph || null) : (controlSurgery?.graph || null);
  const serverPlan: AnyObj[] = (mode === "v1" ? v1Data?.plan : controlSurgery?.plan) || [];
  const serverPresets: AnyObj[] =
    (mode === "v1" ? v1Data?.presets : controlSurgery?.presets) || [];
  const workspace: AnyObj =
    (mode === "v1" ? v1Data?.workspace : (previewData?.workspace || controlSurgery)) || {};
  const bind: AnyObj = (mode === "v1" ? (v1Data?.bind || {}) : (controlSurgery?.bind || {})) || {};
  const supported: AnyObj = v1Data?.supported || {
    activations: ["inherit", ...(((useLab.getState().info as any)?.activations || ["silu", "gelu", "relu", "identity"]))],
    mask_policies: ["inherit", "causal", "noncausal"],
    rope_policies: ["inherit", "on", "off"],
    empty_policies: ["reject", "allow"],
    layer_count: Number(useLab.getState().info?.arch?.n_layers ?? 30),
  };
  const layerCount = Number(supported.layer_count ?? useLab.getState().info?.arch?.n_layers ?? 30);
  const ropeSupported = (labInfo?.arch?.supports_rope !== false) && (labInfo?.model?.capabilities?.rope?.supported !== false);
  const ropeDisabledReason = String(labInfo?.arch?.rope_disabled_reason || labInfo?.model?.capabilities?.rope?.detail || "learned absolute position embeddings; RoPE controls are disabled");
  const staleGuard = mode === "control" ? (controlSurgery?.edit_safety || null) : null;
  const preDrawUnsafe = mode === "control" && !!staleGuard?.stale_pre_edit_logits;
  const boundary = mode === "control" ? (controlSurgery?.boundary || snap?.boundary || null) : null;
  const boundarySafe = mode !== "control" || !!controlSurgery?.boundary?.safe;
  const preDrawMessage = preDrawUnsafe
    ? String(staleGuard?.message || "Retained logits were computed under the previous graph. Finish draw/append to the next forward boundary or restart so logits are recomputed before editing the graph.")
    : null;

  const sessionRevLive = Number(labState?.revision ?? 0);
  const serverKey =
    mode === "v1"
      ? `${sessionRevLive}:${Number(workspace?.revision ?? 0)}:${refreshNonce}`
      : `${snap?.control_id || ""}:${snap?.revision ?? ""}:${snap?.cursor ?? ""}:${snap?.state ?? ""}:${Number(controlSurgery?.revision ?? 0)}`;
  const serverGraphJson = JSON.stringify(serverGraph ? { slots: serverGraph.slots, empty_policy: serverGraph.empty_policy } : null);
  const draftGraph = useMemo(() => fromDraft(draftSlots, draftEmptyPolicy), [draftSlots, draftEmptyPolicy]);
  const draftDirty = !!serverGraph && JSON.stringify(draftGraph.graph ? { slots: draftGraph.graph.slots, empty_policy: draftGraph.graph.empty_policy } : null) !== serverGraphJson;

  // Load read-only v1 state; control mode derives directly from the bound snapshot.
  useEffect(() => {
    if (mode !== "v1") return;
    let cancelled = false;
    api.get<AnyObj>("/surgery")
      .then((d) => {
        if (cancelled) return;
        setV1Data(d);
        setLoadError(null);
      })
      .catch((e: any) => {
        if (cancelled) return;
        setLoadError(errText(e));
      });
    return () => { cancelled = true; };
  }, [mode, refreshNonce, labRev, sessionRevLive]);

  // Reload draft whenever the authoritative server graph/revision changes.
  useEffect(() => {
    if (!serverGraph) return;
    setDraftSlots(toDraft(serverGraph.slots || []));
    setDraftEmptyPolicy(String(serverGraph.empty_policy || "reject"));
    setOverride(null);
    setPreviewData(null);
    setPreviewBase(null);
    setPreviewError(null);
    setApplyError(null);
  }, [mode, serverKey, serverGraphJson]);

  const updateSlot = useCallback((idx: number, patch: Partial<SlotDraft>) => {
    setDraftSlots((slots) => slots.map((s, i) => (i === idx ? { ...s, ...patch } : s)));
    setOverride(null);
  }, []);

  const moveSlot = useCallback((idx: number, delta: number) => {
    setDraftSlots((slots) => {
      const j = idx + delta;
      if (j < 0 || j >= slots.length) return slots;
      const out = [...slots];
      const [it] = out.splice(idx, 1);
      out.splice(j, 0, it);
      return out;
    });
    setOverride(null);
  }, []);

  const duplicateSlot = useCallback((idx: number) => {
    setDraftSlots((slots) => {
      const it = slots[idx];
      if (!it) return slots;
      const copy = { ...it, id: uniqueSlotId(slots, `${it.id}-r`) };
      return [...slots.slice(0, idx + 1), copy, ...slots.slice(idx + 1)];
    });
    setOverride(null);
  }, []);

  const removeSlot = useCallback((idx: number) => {
    setDraftSlots((slots) => slots.filter((_, i) => i !== idx));
    setOverride(null);
  }, []);

  const addSlot = useCallback(() => {
    setDraftSlots((slots) => [
      ...slots,
      {
        id: uniqueSlotId(slots, `slot-${slots.length}`),
        source: "0",
        bypass: false,
        attn_scale: "1",
        mlp_scale: "1",
        mask: "inherit",
        activation: "inherit",
        input_norm: "inherit",
        post_norm: "inherit",
        rope: "inherit",
        rope_theta: "",
        rope_scale: "",
      },
    ]);
    setOverride(null);
  }, []);

  const currentAction = useCallback((): { params: AnyObj; label: string } | { error: string } => {
    if (override) return override;
    if (!draftGraph.graph) return { error: draftGraph.error || "invalid draft graph" };
    return {
      params: { op: "set", graph: draftGraph.graph },
      label: "apply draft graph",
    };
  }, [override, draftGraph]);

  const actionKey = useMemo(() => {
    const a = currentAction();
    return "error" in a ? `error:${a.error}` : JSON.stringify(a.params);
  }, [currentAction]);

  const previewAction = useCallback(async (act: { params: AnyObj; label: string }) => {
    if (mode === "control" && (!controlReady || steppingHeld)) {
      setPreviewError("Pause/ready a live control before previewing graph changes.");
      return;
    }
    if (applying) return;
    const seq = ++previewSeq.current;
    setPreviewLoading(true);
    setPreviewData(null);
    setPreviewBase(null);
    setPreviewError(null);
    setApplyError(null);
    try {
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/surgery/preview", {
          op: "preview", params: act.params, expected_session_revision: useLab.getState().state?.revision,
        });
      } else {
        body = await controlApi.surgeryPreview({
          control_id: snap!.control_id, owner_capability: cap!,
          command_id: newCmd("surgery-preview"), expected_revision: snap!.revision, cursor: snap!.cursor,
          op: "preview", params: act.params,
        });
      }
      if (seq !== previewSeq.current) return;
      if (mode === "control") {
        if (body.control_id && body.control_id !== snap!.control_id) return;
        if (body.revision != null && Number(body.revision) !== Number(snap!.revision)) return;
        if (body.cursor != null && String(body.cursor) !== String(snap!.cursor)) return;
      }
      setPreviewData(body);
      setPreviewBase({
        sessionRev: Number(useLab.getState().state?.revision ?? NaN),
        revision: snap?.revision ?? null,
        cursor: snap?.cursor ?? null,
        wsRev: Number(mode === "v1" ? (body.workspace?.revision ?? workspace?.revision ?? 0) : (body.workspace_revision ?? 0)),
        actionKey: JSON.stringify(act.params),
      });
      setNotice(body.routed_to_builder
        ? `Routed to builder (ticket ${String(body.ticket || "35-builder")}) — no weights or graph were resized.`
        : `Previewed ${act.label} on read-only metadata/clone · live graph/cache/history untouched · explicit Apply required.`);
    } catch (e: any) {
      if (isAbortError(e) || seq !== previewSeq.current) return;
      if (mode === "control" && isTransientControlRace(e)) return;
      setPreviewError(errText(e));
    } finally {
      if (seq === previewSeq.current) setPreviewLoading(false);
    }
  }, [mode, controlReady, steppingHeld, applying, snap, cap, workspace?.revision]);

  const requestPreview = useCallback(async () => {
    const act = currentAction();
    if ("error" in act) { setPreviewError(act.error); return; }
    await previewAction(act);
  }, [currentAction, previewAction]);

  const runOverridePreview = useCallback(async (op: string, params: AnyObj, label: string) => {
    const nextParams = { op, ...params };
    setOverride({ params: nextParams, label });
    await previewAction({ params: nextParams, label });
  }, [previewAction]);

  const stalePreview = !!previewData && !!previewBase && (
    (mode === "v1"
      ? Number(previewBase.sessionRev ?? -1) !== Number(useLab.getState().state?.revision ?? -2)
      : !snap || Number(previewBase.revision ?? -1) !== Number(snap.revision) || String(previewBase.cursor ?? "") !== String(snap.cursor))
    || (previewBase.actionKey || "") !== actionKey
  );

  const reloadV1 = useCallback(async () => {
    try {
      const d = await api.get<AnyObj>("/surgery");
      setV1Data(d);
      setLoadError(null);
    } catch (e: any) {
      setLoadError(errText(e));
    }
  }, []);

  const applyPreviewed = useCallback(async () => {
    if (previewLoading) { setApplyError("Wait for the current preview to finish before applying."); return; }
    if (!previewData || stalePreview || !previewBase) { setApplyError("Preview again from the current revision before applying."); return; }
    if (previewData.routed_to_builder) { setApplyError("This change requires fresh weights; it is routed to the builder and cannot be applied here."); return; }
    if (mode === "control" && !controlEditable) { setApplyError("Pause/ready a live control before applying graph changes."); return; }
    if (mode === "control" && preDrawUnsafe) { setApplyError(preDrawMessage || "Retained logits are stale at this boundary."); return; }
    if (mode === "control" && !boundarySafe) { setApplyError("Graph surgery is unavailable at this control boundary."); return; }
    const act = currentAction();
    if ("error" in act) { setApplyError(act.error); return; }
    setApplying(true);
    setApplyError(null);
    setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/surgery/apply", {
          command_id: newCmd("surgery-apply"), op: "apply", params: act.params,
          expected_session_revision: useLab.getState().state?.revision,
        });
        if (body.state) useLab.getState().setState(body.state);
        const gr = body.graph_result || {};
        setLastResult({ ...gr, workspace: body.workspace, session_revision: body.session_revision, model_version: body.model_version, cache_version: body.cache_version });
        setPreviewData(null); setPreviewBase(null); setOverride(null);
        await reloadV1();
        setNotice(`Applied ${String(gr.action || "graph")} · changed ${String(!!gr.changed)} · cache event ${gr.cache_invalidation?.event?.seq ?? "—"} · workspace rev ${body.workspace?.revision ?? "—"} · prior graph preserved.`);
      } else {
        const body = await controlApi.surgeryApply({
          control_id: snap!.control_id, owner_capability: cap!,
          command_id: newCmd("surgery-apply"), expected_revision: snap!.revision, cursor: snap!.cursor,
          op: "apply", params: act.params,
        });
        const gr = body.surgery_result || {};
        setLastResult({ ...gr, snapshot_revision: body.revision, snapshot_cursor: body.cursor, session_revision: body.session_revision });
        setPreviewData(null); setPreviewBase(null); setOverride(null);
        await refreshStatus({ quiet: true, reason: "surgery graph applied" });
        setNotice(`Applied ${String(gr.action || "graph")} on live control · event ${gr.event_index ?? "?"} · checkpoint ${gr.checkpoint_id ?? "?"} · replay truthful ${String(!!gr.replay?.truthful)} · prior graph preserved.`);
      }
    } catch (e: any) {
      if (mode === "control" && isTransientControlRace(e)) {
        setApplyError(errText(e));
        try { await refreshStatus({ quiet: true, reason: "surgery apply race" }); } catch {}
        return;
      }
      setApplyError(errText(e));
    } finally {
      setApplying(false);
    }
  }, [previewLoading, previewData, stalePreview, previewBase, mode, controlEditable, preDrawUnsafe, preDrawMessage, boundarySafe, currentAction, snap, cap, reloadV1]);

  const savePreset = useCallback(async () => {
    const g = draftGraph.graph;
    if (!g) { setApplyError(draftGraph.error || "invalid draft graph"); return; }
    if (!presetName.trim()) { setApplyError("preset name is required"); return; }
    if (mode === "control" && !controlEditable) { setApplyError("Pause/ready a live control before saving graph presets."); return; }
    if (mode === "control" && preDrawUnsafe) { setApplyError(preDrawMessage || "Retained logits are stale at this boundary."); return; }
    setApplying(true); setApplyError(null); setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/surgery/apply", {
          command_id: newCmd("surgery-preset-save"), op: "preset_save",
          params: { name: presetName.trim(), graph: g },
          expected_session_revision: useLab.getState().state?.revision,
        });
        if (body.state) useLab.getState().setState(body.state);
        setLastResult(body.graph_result || null);
        await reloadV1();
        setNotice(`Saved graph preset “${presetName.trim()}” with model fingerprint ${String(body.graph_result?.preset?.model_fingerprint || "").slice(0, 18)}…`);
      } else {
        const body = await controlApi.surgeryApply({
          control_id: snap!.control_id, owner_capability: cap!,
          command_id: newCmd("surgery-preset-save"), expected_revision: snap!.revision, cursor: snap!.cursor,
          op: "preset_save", params: { name: presetName.trim(), graph: g },
        });
        setLastResult(body.surgery_result || null);
        await refreshStatus({ quiet: true, reason: "surgery preset saved" });
        setNotice(`Saved graph preset “${presetName.trim()}” with model fingerprint ${String(body.surgery_result?.preset?.model_fingerprint || "").slice(0, 18)}… · event ${body.surgery_result?.event_index ?? "?"} · checkpoint ${body.surgery_result?.checkpoint_id ?? "?"}.`);
      }
    } catch (e: any) {
      setApplyError(errText(e));
    } finally {
      setApplying(false);
    }
  }, [draftGraph, presetName, mode, controlEditable, preDrawUnsafe, preDrawMessage, snap, cap, reloadV1]);

  const deletePreset = useCallback(async (name: string) => {
    if (mode === "control" && !controlEditable) { setApplyError("Pause/ready a live control before deleting graph presets."); return; }
    setApplying(true); setApplyError(null); setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/surgery/apply", {
          command_id: newCmd("surgery-preset-del"), op: "preset_delete",
          params: { name },
          expected_session_revision: useLab.getState().state?.revision,
        });
        if (body.state) useLab.getState().setState(body.state);
        await reloadV1();
        setNotice(`Deleted graph preset “${name}”.`);
      } else {
        const body = await controlApi.surgeryApply({
          control_id: snap!.control_id, owner_capability: cap!,
          command_id: newCmd("surgery-preset-del"), expected_revision: snap!.revision, cursor: snap!.cursor,
          op: "preset_delete", params: { name },
        });
        setLastResult(body.surgery_result || null);
        await refreshStatus({ quiet: true, reason: "surgery preset deleted" });
        setNotice(`Deleted graph preset “${name}”.`);
      }
    } catch (e: any) {
      setApplyError(errText(e));
    } finally {
      setApplying(false);
    }
  }, [mode, controlEditable, snap, cap, reloadV1]);

  if (mode === "control" && !snap) {
    return (
      <Card title="Graph surgery · ordered slots, shared source weights & presets" hint="bound to live control">
        <div className="dbg-alert dbg-alert-info" role="status" data-testid="surgery-no-control">
          <span>No live control yet: start/pause a control in Debug to preview and apply reversible graph surgery or manage graph presets.</span>
        </div>
      </Card>
    );
  }
  if (mode === "control" && !controlReady) {
    return (
      <Card title="Graph surgery · ordered slots, shared source weights & presets" hint="bound to live control">
        <div className="dbg-alert dbg-alert-error" role="alert" data-testid="surgery-no-capability">
          <strong>Control capability unavailable</strong><span>Refresh the control session to inspect or edit the surgery graph.</span>
        </div>
      </Card>
    );
  }
  if (mode === "v1" && !serverGraph && !loadError) {
    return (
      <Card title="Graph surgery · ordered slots, shared source weights & presets" hint="your live session">
        <span className="faint">Loading Surgery graph state in Python…</span>
      </Card>
    );
  }

  const preview = previewData;
  const pSharing = preview?.parameter_sharing || lastResult?.parameter_sharing || null;
  const pMemory = preview?.memory || lastResult?.memory || null;
  const pShapes = preview?.shapes || lastResult?.shapes || null;
  const pEarliest = preview?.earliest_invalidated_execution_point || lastResult?.earliest_invalidated_execution_point || null;
  const pRemap = preview?.remap || lastResult?.remap || null;
  const pDiff = preview?.graph_diff || preview?.diff || lastResult?.diff || null;
  const pEffect = preview?.effect || lastResult?.effect || null;
  const routed = !!preview?.routed_to_builder;
  const serverPrevGraph = mode === "v1" ? (lastResult?.previous_graph || null) : (lastResult?.previous_graph || null);

  return (
    <div className="col" style={{ gap: 14 }} data-testid="surgery-workbench" data-surgery-mode={mode}>
      <Card
        title={compact
          ? "Graph surgery · ordered slots, source weights, reversible edits & presets"
          : "Graph surgery · ordered slots, source weights, policies, reversible transactions & named presets"}
        hint={
          mode === "v1"
            ? `your live session · workspace revision ${workspace?.revision ?? 0}`
            : `control-bound live graph · ws rev ${workspace?.revision ?? 0} · r${snap?.revision ?? "—"} · ${snap?.cursor ?? "—"}`
        }
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <button type="button" className="btn sm" data-testid="surgery-refresh-btn" onClick={() => setRefreshNonce((n) => n + 1)}>Refresh</button>
            <span className="pill" data-testid="surgery-mode-pill">{mode === "control" ? "Debug run" : "live session"}</span>
            <span className="pill">model math in Python</span>
          </span>
        }
      >
        {loadError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="surgery-load-error">
            <strong>Graph surgery state unavailable</strong><span>{loadError}</span>
          </div>
        )}
        <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="surgery-bind-row">
          <span className="pill">session rev {String(bind.session_revision ?? "—")}</span>
          <span className="pill">compute rev {String(bind.compute_revision ?? "—")}</span>
          <span className="pill">model v{String(bind.model_version ?? "—")}</span>
          <span className="pill">cache v{String(bind.cache_version ?? "—")}</span>
          <span className="pill">branch {String(bind.branch ?? "—")}</span>
          <span className="pill">ws rev {String(workspace?.revision ?? 0)}</span>
          <span className="pill">presets {String(serverPresets.length)}</span>
          {mode === "control" && (
            <span className={`pill ${controlEditable && boundarySafe && !preDrawUnsafe ? "ok" : "warn"}`} data-testid="surgery-safety-pill">
              control {String(snap?.state ?? "—")} · boundary {String(boundary?.next_stage ?? "—")} · safe {String(!!(boundarySafe && !preDrawUnsafe))}
            </span>
          )}
          {(steppingHeld || applying) && <span className="pill warn">stepping/applying — preview held</span>}
          {stalePreview && <span className="pill warn" data-testid="surgery-stale-preview">stale preview — preview again from current revision</span>}
          {draftDirty && <span className="pill warn" data-testid="surgery-dirty-pill">draft differs from live graph</span>}
        </div>
        <div className="small faint" style={{ marginTop: 6 }}>
          Graph slots are ordered and reference source weight tensors without copying them. Structural edits validate as one transaction,
          preserve the previous graph for comparison, remap or orphan scoped edits/breakpoints, rebuild KV cache and roll back atomically.
          Changes that would resize or synthesize weights are routed to the later builder (ticket {String(supported.builder_route_ticket || "35-builder")}).
        </div>
      </Card>

      {notice && (
        <div className="dbg-alert dbg-alert-info" role="status" data-testid="surgery-notice">
          <span>{notice}</span>
          <button type="button" className="btn sm ghost" onClick={() => setNotice(null)}>Dismiss</button>
        </div>
      )}
      {previewError && (
        <div className="dbg-alert dbg-alert-error" role="alert" data-testid="surgery-preview-error">
          <strong>Preview unavailable</strong><span>{previewError}</span>
        </div>
      )}
      {applyError && (
        <div className="dbg-alert dbg-alert-error" role="alert" data-testid="surgery-apply-error">
          <strong>Apply unavailable</strong><span>{applyError}</span>
        </div>
      )}
      {preDrawUnsafe && (
        <div className="dbg-alert dbg-alert-warn" role="status" data-testid="surgery-pre-draw-warning">
          <strong>Stale retained logits</strong><span>{preDrawMessage}</span>
        </div>
      )}

      <Card
        title="Ordered graph slots & source weights"
        hint={`${draftSlots.length} graph slots · ${serverPlan.length} active execution slots · ${layerCount} source layers`}
      >
        <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <button type="button" className="btn sm" onClick={addSlot} data-testid="surgery-add-slot-btn">+ Add slot</button>
          <button
            type="button"
            className="btn sm ghost"
            onClick={() => { setDraftSlots(toDraft(serverGraph?.slots || [])); setDraftEmptyPolicy(String(serverGraph?.empty_policy || "reject")); setOverride(null); }}
            data-testid="surgery-discard-draft-btn"
          >
            Discard draft
          </button>
          <label className="small">empty order policy{" "}
            <select
              className="input"
              aria-label="Empty order policy"
              data-testid="surgery-empty-policy-select"
              value={draftEmptyPolicy}
              onChange={(e) => { setDraftEmptyPolicy(e.target.value); setOverride(null); }}
            >
              {(supported.empty_policies || ["reject", "allow"]).map((p: string) => <option key={p} value={p}>{p}</option>)}
            </select>
          </label>
          <span className="pill">active graph: {String(!!serverGraph?.active)}</span>
          <span className="pill">can return to the original order: {String(v1Data?.v1_baseline_recoverable ?? true)}</span>
          {serverGraph?.active && <span className="pill ok">custom graph active</span>}
          {!serverGraph?.active && <span className="pill">layers in their usual order</span>}
        </div>
        <div className="small faint" style={{ margin: "6px 0" }}>
          Bypass removes a slot from execution while keeping it editable here; repeat duplicates a slot with a new stable id pointing at the same
          source layer; reorder uses the arrows. Residual scales multiply the attention / MLP branch contribution before it is added to the residual.
          {ropeSupported
            ? <> “inherit” policies follow the global knobs (RoPE θ {String(labState?.knobs?.rope_theta ?? "—")}, causal {String(labState?.knobs?.causal ?? "—")}).</>
            : <> RoPE controls are disabled: {ropeDisabledReason} (causal {String(labState?.knobs?.causal ?? "—")}).</>}
        </div>
        <div className="scroll-x" style={{ maxHeight: 430, overflowY: "auto" }} data-testid="surgery-slot-table">
          <table className="t small">
            <thead>
              <tr>
                <th># / slot id</th>
                <th>source</th>
                <th>bypass</th>
                <th>attn ×</th>
                <th>mlp ×</th>
                <th>mask</th>
                <th>activation</th>
                <th>pre norm / post norm</th>
                <th>RoPE / θ / scale</th>
                <th>slot ops</th>
              </tr>
            </thead>
            <tbody>
              {draftSlots.map((s, i) => (
                <tr key={`${s.id}-${i}`} data-testid={`surgery-slot-row-${i}`} data-slot-id={s.id}>
                  <td>
                    <div className="col" style={{ gap: 2 }}>
                      <span className="num">{i}</span>
                      <span className="mono faint" style={{ fontSize: 10 }}>{s.id}</span>
                    </div>
                  </td>
                  <td>
                    <NumField
                      label="" value={s.source} min={0} max={layerCount - 1} step={1}
                      onChange={(v) => updateSlot(i, { source: v })}
                      testId={`surgery-slot-${i}-source`} width={52}
                    />
                  </td>
                  <td>
                    <input
                      type="checkbox"
                      aria-label={`Bypass slot ${i}`}
                      data-testid={`surgery-slot-${i}-bypass`}
                      checked={s.bypass}
                      onChange={(e) => updateSlot(i, { bypass: e.target.checked })}
                    />
                  </td>
                  <td>
                    <NumField
                      label="" value={s.attn_scale} step={0.1}
                      onChange={(v) => updateSlot(i, { attn_scale: v })}
                      testId={`surgery-slot-${i}-attn-scale`} width={58}
                    />
                  </td>
                  <td>
                    <NumField
                      label="" value={s.mlp_scale} step={0.1}
                      onChange={(v) => updateSlot(i, { mlp_scale: v })}
                      testId={`surgery-slot-${i}-mlp-scale`} width={58}
                    />
                  </td>
                  <td>
                    <select
                      className="input"
                      aria-label={`Mask policy slot ${i}`}
                      data-testid={`surgery-slot-${i}-mask`}
                      value={s.mask}
                      onChange={(e) => updateSlot(i, { mask: e.target.value })}
                    >
                      {(supported.mask_policies || ["inherit", "causal", "noncausal"]).map((p: string) => <option key={p} value={p}>{p}</option>)}
                    </select>
                  </td>
                  <td>
                    <select
                      className="input"
                      aria-label={`Activation slot ${i}`}
                      data-testid={`surgery-slot-${i}-activation`}
                      value={s.activation}
                      onChange={(e) => updateSlot(i, { activation: e.target.value })}
                    >
                      {(supported.activations || ["inherit", "silu"]).map((a: string) => <option key={a} value={a}>{a}</option>)}
                    </select>
                  </td>
                  <td>
                    <div className="row" style={{ gap: 3 }}>
                      <select
                        className="input"
                        aria-label={`Input norm slot ${i}`}
                        data-testid={`surgery-slot-${i}-input-norm`}
                        value={s.input_norm}
                        onChange={(e) => updateSlot(i, { input_norm: e.target.value })}
                      >
                        <option value="inherit">inherit</option><option value="true">on</option><option value="false">off</option>
                      </select>
                      <select
                        className="input"
                        aria-label={`Post norm slot ${i}`}
                        data-testid={`surgery-slot-${i}-post-norm`}
                        value={s.post_norm}
                        onChange={(e) => updateSlot(i, { post_norm: e.target.value })}
                      >
                        <option value="inherit">inherit</option><option value="true">on</option><option value="false">off</option>
                      </select>
                    </div>
                  </td>
                  <td>
                    <div className="row" style={{ gap: 3 }}>
                      <select
                        className="input"
                        aria-label={`RoPE policy slot ${i}`}
                        data-testid={`surgery-slot-${i}-rope`}
                        value={s.rope}
                        disabled={!ropeSupported}
                        title={ropeSupported ? undefined : ropeDisabledReason}
                        onChange={(e) => updateSlot(i, { rope: e.target.value })}
                      >
                        {(ropeSupported ? (supported.rope_policies || ["inherit", "on", "off"]) : ["inherit"]).map((p: string) => <option key={p} value={p}>{p}</option>)}
                      </select>
                      <input
                        className="input num"
                        style={{ width: 58, padding: "3px 4px", height: 26 }}
                        placeholder="θ"
                        aria-label={`RoPE theta override slot ${i}`}
                        data-testid={`surgery-slot-${i}-rope-theta`}
                        value={s.rope_theta}
                        disabled={!ropeSupported}
                        title={ropeSupported ? undefined : ropeDisabledReason}
                        onChange={(e) => updateSlot(i, { rope_theta: e.target.value })}
                      />
                      <input
                        className="input num"
                        style={{ width: 48, padding: "3px 4px", height: 26 }}
                        placeholder="scale"
                        aria-label={`RoPE scale override slot ${i}`}
                        data-testid={`surgery-slot-${i}-rope-scale`}
                        value={s.rope_scale}
                        disabled={!ropeSupported}
                        title={ropeSupported ? undefined : ropeDisabledReason}
                        onChange={(e) => updateSlot(i, { rope_scale: e.target.value })}
                      />
                    </div>
                  </td>
                  <td>
                    <div className="row" style={{ gap: 2 }}>
                      <button type="button" className="btn sm ghost" aria-label={`Move slot ${i} up`} disabled={i === 0} onClick={() => moveSlot(i, -1)}>↑</button>
                      <button type="button" className="btn sm ghost" aria-label={`Move slot ${i} down`} disabled={i === draftSlots.length - 1} onClick={() => moveSlot(i, 1)}>↓</button>
                      <button type="button" className="btn sm ghost" aria-label={`Repeat slot ${i}`} data-testid={`surgery-slot-${i}-repeat`} onClick={() => duplicateSlot(i)}>+</button>
                      <button type="button" className="btn sm ghost" aria-label={`Remove slot ${i}`} data-testid={`surgery-slot-${i}-remove`} onClick={() => removeSlot(i)}>✕</button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {draftSlots.length === 0 && <span className="small faint">No graph slots. Apply requires empty_policy = allow (embed → final norm/logits only).</span>}
        </div>
        {override && (
          <div className="dbg-alert dbg-alert-info" role="status" data-testid="surgery-override-pill" style={{ marginTop: 8 }}>
            <span>Pending action: {override.label} ({JSON.stringify(override.params)}) · draft edits are not part of this action.</span>
            <button type="button" className="btn sm ghost" onClick={() => { setOverride(null); setPreviewData(null); setPreviewBase(null); }}>Use draft instead</button>
          </div>
        )}
        <div className="row" style={{ gap: 8, flexWrap: "wrap", marginTop: 10 }}>
          <button
            type="button"
            className="btn primary"
            data-testid="surgery-preview-btn"
            disabled={previewLoading || applying || steppingHeld || (mode === "control" && !controlEditable)}
            onClick={requestPreview}
          >
            {previewLoading ? "Previewing…" : "Preview draft transaction"}
          </button>
          <button
            type="button"
            className="btn"
            data-testid="surgery-apply-btn"
            disabled={!preview || stalePreview || previewLoading || applying || routed || steppingHeld || (mode === "control" && (!controlEditable || preDrawUnsafe || !boundarySafe))}
            onClick={applyPreviewed}
          >
            {applying ? "Applying…" : "Apply previewed transaction"}
          </button>
          <button
            type="button"
            className="btn ghost"
            data-testid="surgery-undo-btn"
            disabled={Number(workspace?.undo_count ?? 0) <= 0 || applying || steppingHeld || (mode === "control" && !controlEditable)}
            onClick={() => runOverridePreview("undo", {}, "undo last graph change")}
          >
            Preview undo ({Number(workspace?.undo_count ?? 0)})
          </button>
          <button
            type="button"
            className="btn ghost"
            data-testid="surgery-redo-btn"
            disabled={Number(workspace?.redo_count ?? 0) <= 0 || applying || steppingHeld || (mode === "control" && !controlEditable)}
            onClick={() => runOverridePreview("redo", {}, "redo graph change")}
          >
            Preview redo ({Number(workspace?.redo_count ?? 0)})
          </button>
          <button
            type="button"
            className="btn ghost"
            data-testid="surgery-reset-btn"
            disabled={applying || steppingHeld || (mode === "control" && !controlEditable)}
            onClick={() => runOverridePreview("reset", {}, "reset to the original order")}
          >
            Preview reset to the original order
          </button>
        </div>
      </Card>

      {preview?.routed_to_builder && (
        <div className="dbg-alert dbg-alert-warn" role="alert" data-testid="surgery-builder-route">
          <strong>Routed to model builder · ticket {String(preview.ticket || "35-builder")}</strong>
          <span>{String(preview.message || preview.builder_route?.message || "This change requires fresh/resized weights.")}</span>
          <div className="row" style={{ marginTop: 6, gap: 6, flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn sm primary"
              data-testid="open-builder-route"
              onClick={() => useLab.getState().setTab("builder")}
            >
              Open model builder to create fresh weights
            </button>
            <span className="small faint">Preserves the current model until you create and load a new checkpoint.</span>
          </div>
        </div>
      )}

      {preview && !preview.routed_to_builder && (
        <Card
          title="Preview · derived metadata, sharing, shapes, memory & invalidation"
          hint={`action ${String(preview.action || "—")} · read-only · session r${String(preview.bind?.session_revision ?? "—")} · model v${String(preview.bind?.model_version ?? "—")}`}
        >
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="surgery-preview-summary">
            <span className={`pill ${preview.semantic_changed ? "warn" : "ok"}`}>semantic change: {String(!!preview.semantic_changed)}</span>
            <span className="pill">graph active after: {String(!!preview.candidate?.active)}</span>
            <span className="pill">empty policy after: {String(preview.candidate?.empty_policy ?? "—")}</span>
            <StatPill label="active slots">{String(preview.plan?.length ?? "—")}</StatPill>
            <StatPill label="previous graph preserved">{preview.previous?.graph ? "custom graph" : "original order"}</StatPill>
            {preview.effect?.measured && (
              <span className={`pill ${preview.effect.restore?.restored_exact ? "ok" : "warn"}`} data-testid="surgery-effect-pill">
                probe max |Δlogit| {fmtCell(preview.effect.comparison?.max_abs_diff, 6)} · exact equal {String(!!preview.effect.comparison?.exact_equal)} · restore exact {String(!!preview.effect.restore?.restored_exact)}
              </span>
            )}
          </div>
          <div className="row" style={{ gap: 14, flexWrap: "wrap", marginTop: 8 }}>
            {pSharing && (
              <div className="col" style={{ gap: 4, minWidth: "min(280px, 100%)", flex: "1 1 300px" }} data-testid="surgery-sharing">
                <span className="label">Parameter sharing</span>
                <div className="row" style={{ gap: 5, flexWrap: "wrap" }}>
                  <StatPill label="unique sources">{String(pSharing.candidate?.unique_source_count ?? "—")}</StatPill>
                  <StatPill label="shared slots">{String(pSharing.candidate?.shared_slot_count ?? "—")}</StatPill>
                  <StatPill label="shared params">{Number(pSharing.shared_parameter_count ?? 0).toLocaleString()}</StatPill>
                  <StatPill label="unique active params">{Number(pSharing.candidate?.unique_active_parameters ?? 0).toLocaleString()}</StatPill>
                  <StatPill label="logical uses">{Number(pSharing.candidate?.logical_parameter_uses ?? 0).toLocaleString()}</StatPill>
                  <StatPill label="saved bytes by sharing">{fmtBytes(pSharing.saved_bytes_by_sharing ?? 0)}</StatPill>
                </div>
                {(pSharing.candidate?.source_reference_counts || []).length > 0 && (
                  <div className="small mono">
                    {(pSharing.candidate.source_reference_counts || []).map((r: AnyObj) => `L${r.source}→slots[${(r.slots || []).join(",")}] (${r.uses}×)`).join(" · ")}
                  </div>
                )}
                <span className="small faint">{String(pSharing.labels?.logical_vs_stored || "")}</span>
              </div>
            )}
            {pShapes && (
              <div className="col" style={{ gap: 4, minWidth: "min(260px, 100%)", flex: "1 1 280px" }} data-testid="surgery-shapes">
                <span className="label">Shapes & compatibility</span>
                <div className="row" style={{ gap: 5, flexWrap: "wrap" }}>
                  <span className={`pill ${pShapes.compatible ? "ok" : "warn"}`}>tensor shapes compatible: {String(!!pShapes.compatible)}</span>
                  <StatPill label="hidden">{String(pShapes.hidden_size ?? "—")}</StatPill>
                  <StatPill label="q heads">{String(pShapes.n_heads ?? "—")}</StatPill>
                  <StatPill label="kv heads">{String(pShapes.n_kv_heads ?? "—")}</StatPill>
                  <StatPill label="d_head">{String(pShapes.d_head ?? "—")}</StatPill>
                  <StatPill label="d_ff">{String(pShapes.d_ff ?? "—")}</StatPill>
                  <StatPill label="vocab">{String(pShapes.vocab_size ?? "—")}</StatPill>
                </div>
                <span className="small mono">
                  residual [{String((pShapes.slot_io?.residual || []).join("×"))}] · q [{String((pShapes.slot_io?.q || []).join("×"))}] · k/v [{String((pShapes.slot_io?.k || []).join("×"))}] · logits [{String((pShapes.slot_io?.logits || []).join("×"))}]
                </span>
                {(pShapes.issues || []).length > 0 && <span className="small warn">{JSON.stringify(pShapes.issues)}</span>}
                <span className="small faint">{String(pShapes.labels?.builder_route || "")}</span>
              </div>
            )}
            {pMemory && (
              <div className="col" style={{ gap: 4, minWidth: "min(260px, 100%)", flex: "1 1 280px" }} data-testid="surgery-memory">
                <span className="label">Memory estimate (derived, not allocated)</span>
                <div className="row" style={{ gap: 5, flexWrap: "wrap" }}>
                  <StatPill label="stored compute weights">{fmtBytes(pMemory.stored_model_compute_bytes)}</StatPill>
                  <StatPill label="stored original bf16">{fmtBytes(pMemory.stored_model_original_bytes)}</StatPill>
                  <StatPill label="candidate unique active bytes">{fmtBytes(pMemory.candidate?.unique_active_compute_bytes)}</StatPill>
                  <StatPill label="Δ active weights">{fmtBytes(pMemory.unique_active_compute_bytes_delta)}</StatPill>
                  <StatPill label="KV / token">{fmtBytes(pMemory.candidate?.kv_cache_bytes_per_token)}</StatPill>
                  <StatPill label="Δ KV / token">{fmtBytes(pMemory.kv_cache_bytes_per_token_delta)}</StatPill>
                  <StatPill label="context tokens">{String(pMemory.context_tokens ?? "—")}</StatPill>
                  <StatPill label="context cache bytes">{fmtBytes(pMemory.cache_bytes_for_context ?? 0)}</StatPill>
                </div>
                <span className="small faint">{String(pMemory.labels?.storage || "")}</span>
              </div>
            )}
            {pEarliest && (
              <div className="col" style={{ gap: 4, minWidth: "min(280px, 100%)", flex: "1 1 300px" }} data-testid="surgery-earliest">
                <span className="label">Earliest invalidated execution point</span>
                <div className="row" style={{ gap: 5, flexWrap: "wrap" }}>
                  <span className={`pill ${pEarliest.semantic_change ? "warn" : "ok"}`}>semantic change {String(!!pEarliest.semantic_change)}</span>
                  <StatPill label="first divergent slot">{pEarliest.first_divergent_slot == null ? "none" : String(pEarliest.first_divergent_slot)}</StatPill>
                  <StatPill label="recompute from slot">{pEarliest.recompute_from_slot == null ? "none" : String(pEarliest.recompute_from_slot)}</StatPill>
                  <StatPill label="earliest recorded event">{pEarliest.earliest_invalidated_event_index == null ? "—" : String(pEarliest.earliest_invalidated_event_index)}</StatPill>
                  <StatPill label="event reason">{String(pEarliest.earliest_invalidated_event_reason || "—")}</StatPill>
                  <StatPill label="earliest checkpoint event">{pEarliest.earliest_invalidated_checkpoint_event_index == null ? "—" : String(pEarliest.earliest_invalidated_checkpoint_event_index)}</StatPill>
                  <StatPill label="incompatible checkpoints">{String(pEarliest.incompatible_checkpoint_count ?? 0)}</StatPill>
                  <StatPill label="cache rebuild">{String(!!pEarliest.session_cache_rebuild_required)}</StatPill>
                  {pEarliest.live_control_boundary?.next_stage != null && <StatPill label="control stage">{String(pEarliest.live_control_boundary.next_stage)}</StatPill>}
                </div>
                <span className="small faint">{String(pEarliest.labels?.meaning || "")}</span>
              </div>
            )}
          </div>
          {pDiff?.slots_after && (
            <div className="small" style={{ marginTop: 8 }} data-testid="surgery-diff-summary">
              slot diff: +{Number((pDiff.added || []).length)} added · −{Number((pDiff.removed || []).length)} removed ·
              {" "}{Number((pDiff.changed || []).length)} changed · {Number(pDiff.unchanged_count ?? 0)} unchanged ·
              {" "}empty_policy {String(pDiff.empty_policy_before)} → {String(pDiff.empty_policy_after)} ·
              {" "}active {String(!!pDiff.active_before)} → {String(!!pDiff.active_after)}
              {(pDiff.changed || []).length > 0 && <span className="mono"> · changed: {(pDiff.changed || []).map((c: AnyObj) => `slot ${c.slot} [${(c.fields || []).join(",")}]`).join(" · ")}</span>}
            </div>
          )}
          {pRemap && (
            <div className="col" style={{ gap: 4, marginTop: 8 }} data-testid="surgery-remap">
              <span className="label">Scoped edits, interventions & breakpoints</span>
              <div className="row" style={{ gap: 5, flexWrap: "wrap" }}>
                <StatPill label="remapped">{String(pRemap.summary?.remapped ?? 0)}</StatPill>
                <StatPill label="orphaned">{String(pRemap.summary?.orphaned ?? 0)}</StatPill>
                <StatPill label="invalidated breakpoints">{String(pRemap.summary?.invalidated_breakpoints ?? 0)}</StatPill>
              </div>
              {(pRemap.interventions?.remapped || []).map((r: AnyObj, i: number) => (
                <div key={`ir-${i}`} className="small mono">remapped intervention #{String(r.id)} {String(r.type)}: {JSON.stringify(r.from)} → {JSON.stringify(r.to)}</div>
              ))}
              {(pRemap.interventions?.orphaned || []).map((r: AnyObj, i: number) => (
                <div key={`io-${i}`} className="small mono warn">orphaned intervention #{String(r.id)} {String(r.type)} · {String(r.reason)} · {JSON.stringify(r.previous_scope)}</div>
              ))}
              {(pRemap.edits?.orphaned || []).map((r: AnyObj, i: number) => (
                <div key={`eo-${i}`} className="small mono warn">orphaned edit {String(r.id)} · {String(r.reason)} · previous event #{String(r.previous_target?.event_index)} {String(r.previous_target?.operation)}</div>
              ))}
              {(pRemap.breakpoints?.remapped || []).map((r: AnyObj, i: number) => (
                <div key={`br-${i}`} className="small mono">remapped breakpoint {String(r.id)} · {JSON.stringify(r.remap)}</div>
              ))}
              {(pRemap.breakpoints?.invalidated || []).map((r: AnyObj, i: number) => (
                <div key={`bi-${i}`} className="small mono warn" data-testid={`surgery-invalidated-bp-${String(r.id || i)}`}>
                  invalidated breakpoint {String(r.id)} {String(r.label || "")} · {String(r.reason)} · {JSON.stringify(r.predicate)}
                </div>
              ))}
            </div>
          )}
          <div className="small faint" style={{ marginTop: 6 }}>
            {String(preview.labels?.memory || "")} {String(preview.labels?.explicit_commit_required || "")}
          </div>
        </Card>
      )}

      <Card title="Named graph presets" hint="saved with model fingerprint · built-ins: identity, v1_baseline">
        <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <input
            className="input"
            aria-label="Preset name"
            data-testid="surgery-preset-name"
            placeholder="preset name"
            value={presetName}
            onChange={(e) => setPresetName(e.target.value)}
            style={{ width: 190 }}
          />
          <button
            type="button"
            className="btn"
            data-testid="surgery-preset-save-btn"
            disabled={applying || !presetName.trim() || (mode === "control" && (!controlEditable || preDrawUnsafe))}
            onClick={savePreset}
          >
            Save draft as preset
          </button>
          <span className="small faint">current model fingerprint: {String(bind.model_fingerprint || "—").slice(0, 22)}…</span>
        </div>
        <div className="col" style={{ gap: 4, marginTop: 8 }} data-testid="surgery-preset-list">
          {serverPresets.map((p: AnyObj) => (
            <div key={p.name} className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }} data-testid={`surgery-preset-row-${p.name}`}>
              <span className="mono small">{String(p.name)}</span>
              {p.builtin && <span className="pill">built-in</span>}
              <span className="pill">{String(p.kind || "graph")}</span>
              <span className={`pill ${p.matches_current_model_fingerprint ? "ok" : "warn"}`}>
                fingerprint {p.matches_current_model_fingerprint ? "matches" : "mismatch"}
              </span>
              <StatPill label="active slots">{String(p.active_slot_count ?? 0)}</StatPill>
              <button
                type="button"
                className="btn sm ghost"
                data-testid={`surgery-preset-preview-${p.name}`}
                disabled={previewLoading || applying || steppingHeld || (mode === "control" && !controlEditable)}
                onClick={() => runOverridePreview("preset_load", { name: p.name }, `load preset ${p.name}`)}
              >
                Preview load
              </button>
              {!p.builtin && (
                <button
                  type="button"
                  className="btn sm ghost"
                  data-testid={`surgery-preset-delete-${p.name}`}
                  disabled={applying || (mode === "control" && !controlEditable)}
                  onClick={() => deletePreset(String(p.name))}
                >
                  Delete
                </button>
              )}
            </div>
          ))}
        </div>
        <span className="small faint">
          Loading a preset checks its stored model fingerprint first; presets saved against different weights are rejected instead of silently applying.
        </span>
      </Card>

      <Card
        title="Previous graph & transaction state"
        hint={`undo ${Number(workspace?.undo_count ?? 0)} · redo ${Number(workspace?.redo_count ?? 0)} · last action ${String(workspace?.last_action ?? "—")}`}
        actions={
          <button type="button" className="btn sm ghost" onClick={() => setPreviousOpen((v) => !v)}>
            {previousOpen ? "Hide comparison data" : "Show previous graph / active plan"}
          </button>
        }
      >
        <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="surgery-working-row">
          <span className="pill">active graph: {String(!!serverGraph?.active)}</span>
          <StatPill label="graph slots">{String((serverGraph?.slots || []).length)}</StatPill>
          <StatPill label="active slots">{String(serverPlan.length)}</StatPill>
          <StatPill label="empty policy">{String(serverGraph?.empty_policy || "—")}</StatPill>
          <span className="pill">source order [{serverPlan.map((p) => p.source).join(", ")}]</span>
        </div>
        <div className="small faint" style={{ marginTop: 4 }}>
          {String(workspace?.labels?.reversible || serverGraph?.active && v1Data?.labels ? "" : "")}
          Previous graph/plan is preserved in each surgery result, preview and undo entry for comparison.
        </div>
        {previousOpen && (
          <div className="col" style={{ gap: 8, marginTop: 8 }} data-testid="surgery-previous-panel">
            <div>
              <span className="label">Live graph plan (Python Model.graph_plan)</span>
              <pre className="mono small" style={{ whiteSpace: "pre-wrap", maxHeight: 180, overflow: "auto" }}>{JSON.stringify(serverPlan, null, 2)}</pre>
            </div>
            <div>
              <span className="label">Last applied previous graph (preserved for comparison)</span>
              <pre className="mono small" style={{ whiteSpace: "pre-wrap", maxHeight: 180, overflow: "auto" }} data-testid="surgery-previous-graph-json">
                {JSON.stringify(lastResult?.previous_graph ?? serverPrevGraph ?? preview?.previous?.graph ?? null, null, 2)}
              </pre>
            </div>
            <div>
              <span className="label">Last applied result</span>
              <pre className="mono small" style={{ whiteSpace: "pre-wrap", maxHeight: 220, overflow: "auto" }} data-testid="surgery-last-result-json">
                {JSON.stringify(lastResult ? {
                  action: lastResult.action,
                  changed: lastResult.changed,
                  semantic_changed: lastResult.semantic_changed,
                  event_index: lastResult.event_index,
                  checkpoint_id: lastResult.checkpoint_id,
                  cache_invalidation: lastResult.cache_invalidation ? {
                    reason: lastResult.cache_invalidation.reason,
                    cache_reset: lastResult.cache_invalidation.cache_reset,
                    exact_bytes: lastResult.cache_invalidation.exact_bytes,
                    event_seq: lastResult.cache_invalidation.event?.seq,
                  } : null,
                  remap_summary: lastResult.remap?.summary,
                  invalidated_breakpoints: lastResult.invalidated_breakpoints,
                  orphaned_edits: lastResult.orphaned_edits,
                  model_version_after: lastResult.model_version_after,
                  session_revision_after: lastResult.session_revision_after,
                  cache_version_after: lastResult.cache_version_after,
                  v1_baseline_recoverable: lastResult.v1_baseline_recoverable,
                } : null, null, 2)}
              </pre>
            </div>
          </div>
        )}
        {(workspace?.entries || []).length > 0 && (
          <div className="scroll-x" style={{ maxHeight: 160, overflowY: "auto", marginTop: 8 }}>
            <table className="t small" data-testid="surgery-log-table">
              <thead><tr><th>seq</th><th>action</th><th>changed</th><th>semantic</th><th>remap</th><th>cache event</th><th>model v</th></tr></thead>
              <tbody>
                {[...(workspace.entries || [])].reverse().slice(0, 12).map((e: AnyObj) => (
                  <tr key={`${e.seq}-${e.at}`}>
                    <td className="num">{String(e.seq)}</td>
                    <td>{String(e.action)}</td>
                    <td>{String(!!e.changed)}</td>
                    <td>{String(!!e.semantic_changed)}</td>
                    <td className="small">{JSON.stringify(e.remap_summary || {})}</td>
                    <td className="num">{String(e.cache_event_seq ?? "—")}</td>
                    <td className="num">{String(e.model_version_after ?? "—")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
