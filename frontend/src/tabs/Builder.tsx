import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, workspaceFetch } from "../api";
import { Fold, Page } from "../shell/Page";
import { openSection } from "../shell/sections";
import { BuildPicture } from "../builder/BuildPicture";
import { SIZES, sizeOf, STYLES, syncAfterModelChange as syncModelChange, useBuild, withSize, type SizeId } from "../builder/build";
import { useApi, useLab } from "../store";
import { Card, Check, Empty, Explain, Field, Seg, Stat } from "../components/ui";
import { big, bytes, fmt } from "../lib/color";
import { MoeWorkbench } from "../moe/MoeWorkbench";
import { CrossWorkbench } from "../cross/CrossWorkbench";
import { StateWorkbench } from "../state/StateWorkbench";
import { BuilderBindingPanel } from "../vocab/BuilderBindingPanel";

type FieldDef = {
  name: string;
  label: string;
  type: "text" | "int" | "float" | "bool" | "select" | "initializer";
  min?: number;
  max?: number;
  step?: number;
  nullable?: boolean;
  placeholder?: string;
  help?: string;
  options?: any[];
};

type PresetDef = { id: string; label: string; family: string; description: string; spec: Record<string, any> };
type FamilyDef = {
  label: string; allowed_templates: string[]; allowed_activations: string[];
  norm_type: string; position_scheme: string; attention_bias: boolean; mlp_bias: boolean;
  tie_options: boolean[]; default_preset: string;
};
type BuilderSchema = {
  schema: string; version: number; default_preset: string; presets: PresetDef[];
  fields: FieldDef[]; families: Record<string, FamilyDef>; limits: Record<string, any>;
  models?: BuiltModel[];
  model_revision?: number;
};
type BuiltModel = {
  id: string; name?: string; family?: string; built?: boolean; source?: string; untrained?: boolean; trained?: boolean;
  compatible?: boolean; config?: Record<string, any>; weights?: Record<string, any>;
  tokenizer?: Record<string, any>; created_at?: number; provenance?: any;
  files?: { name: string; bytes: number; sha256: string }[];
  fingerprint?: string; estimate?: Record<string, any>;
};

function errText(e: any): string {
  if (!e) return "unknown error";
  const errors = e?.data?.error?.details?.errors;
  if (Array.isArray(errors) && errors.length) return `${e.message}: ${errors.map((x: any) => `${x.field}: ${x.message}`).join("; ")}`;
  return String(e?.message || e);
}

function fmtBytes(n: any): string {
  const v = Number(n);
  if (!Number.isFinite(v)) return "—";
  if (v < 1024) return `${v} B`;
  if (v < 1024 * 1024) return `${(v / 1024).toFixed(1)} KiB`;
  return `${(v / (1024 * 1024)).toFixed(2)} MiB`;
}

function InitializerField({ def, value, onChange }: { def: FieldDef; value: any; onChange: (v: any) => void }) {
  const opts = def.options || [];
  const cur = value && typeof value === "object" ? value : { kind: "normal", std: 0.02 };
  const opt = opts.find((o) => o.kind === cur.kind) || opts[0];
  const paramKey = opt?.field || "std";
  const paramVal = cur[paramKey] ?? opt?.default ?? 0.02;
  return (
    <div className="field">
      <span className="label-row"><label>{def.label}</label></span>
      <div className="row" style={{ gap: 6 }}>
        <select
          className="input"
          value={cur.kind}
          data-testid="builder-field-initializer"
          aria-label="Initializer kind"
          onChange={(e) => {
            const no = opts.find((o) => o.kind === e.target.value) || opts[0];
            onChange({ kind: no.kind, [no.field]: no.default });
          }}
        >
          {opts.map((o) => <option key={o.kind} value={o.kind}>{o.label}</option>)}
        </select>
        <input
          className="input num"
          type="number"
          step="0.005"
          min={opt?.min ?? 1e-6}
          value={paramVal}
          aria-label={`Initializer ${paramKey}`}
          data-testid="builder-field-initializer-param"
          onChange={(e) => onChange({ kind: opt.kind, [paramKey]: e.target.value === "" ? 0 : Number(e.target.value) })}
          style={{ width: 120 }}
        />
        <span className="faint small">{paramKey}</span>
      </div>
      {def.help && <span className="faint small">{def.help}</span>}
    </div>
  );
}

function SpecField({ def, spec, update, schema }: { def: FieldDef; spec: any; update: (name: string, value: any) => void; schema: BuilderSchema }) {
  const val = spec[def.name];
  if (def.type === "initializer") return <InitializerField def={def} value={val} onChange={(v) => update(def.name, v)} />;
  if (def.type === "bool") {
    return (
      <div className="field" data-testid={`builder-field-${def.name}`}>
        <span className="label-row"><label>{def.label}</label></span>
        <Check
          label={<span className="mono small">{val ? "true" : "false"}</span>}
          checked={!!val}
          onChange={(v) => update(def.name, v)}
        />
        {def.help && <span className="faint small">{def.help}</span>}
      </div>
    );
  }
  if (def.type === "select") {
    const opts = (def.options || []).map((o: any) => typeof o === "object" ? o : { value: o, label: String(o) });
    return (
      <Field label={def.label}>
        <select
          className="input"
          value={val ?? ""}
          data-testid={`builder-field-${def.name}`}
          aria-label={def.label}
          onChange={(e) => {
            const next = e.target.value;
            if (def.name === "family") {
              const fam = schema.families[next];
              const pid = fam?.default_preset;
              const ps = schema.presets.find((p) => p.id === pid);
              if (ps) {
                // Load the compatible preset spec but keep the current checkpoint name.
                const loaded = { ...ps.spec, name: spec.name || ps.spec.name };
                const patchEvent = new CustomEvent("builder-preset-load", { detail: { presetId: pid, spec: loaded } });
                window.dispatchEvent(patchEvent);
                return;
              }
            }
            update(def.name, next);
          }}
        >
          {opts.map((o) => <option key={String(o.value)} value={o.value}>{String(o.label)}</option>)}
        </select>
        {def.help && <span className="faint small">{def.help}</span>}
      </Field>
    );
  }
  if (def.type === "text") {
    return (
      <Field label={def.label}>
        <input
          className="input"
          value={val ?? ""}
          placeholder={def.placeholder}
          data-testid={`builder-field-${def.name}`}
          aria-label={def.label}
          onChange={(e) => update(def.name, e.target.value)}
        />
        {def.help && <span className="faint small">{def.help}</span>}
      </Field>
    );
  }
  const isNullable = !!def.nullable;
  return (
    <Field label={def.label}>
      <input
        className="input num"
        type="number"
        step={def.step ?? (def.type === "float" ? "any" : 1)}
        min={def.min}
        max={def.max}
        value={val === null || val === undefined ? "" : val}
        placeholder={isNullable ? "null / default" : undefined}
        data-testid={`builder-field-${def.name}`}
        aria-label={def.label}
        onChange={(e) => {
          const raw = e.target.value;
          if (raw === "") { update(def.name, isNullable ? null : 0); return; }
          const n = Number(raw);
          if (def.name === "head_dim" && Number.isFinite(n) && n > 0) {
            const heads = Number(spec.num_attention_heads);
            update("head_dim", n);
            if (Number.isFinite(heads) && heads > 0 && Number.isInteger(n * heads)) update("hidden_size", n * heads);
            return;
          }
          if ((def.name === "hidden_size" || def.name === "num_attention_heads") && Number.isFinite(n) && n > 0) {
            const next = { ...spec, [def.name]: n };
            const heads = Number(next.num_attention_heads);
            const width = Number(next.hidden_size);
            update(def.name, n);
            if (Number.isFinite(heads) && heads > 0 && Number.isFinite(width) && width > 0 && width % heads === 0) {
              update("head_dim", width / heads);
            }
            return;
          }
          update(def.name, n);
        }}
      />
      {def.help && <span className="faint small">{def.help}</span>}
    </Field>
  );
}

/** What is wrong with the choices, field by field, and what the server warns about. */
function SpecProblems({ data }: { data: any }) {
  const errors: any[] = data?.errors || [];
  const warnings: any[] = data?.warnings || [];
  return (
    <>
      {errors.length > 0 && (
        <div className="dbg-alert dbg-alert-error" role="alert" data-testid="builder-errors">
          <strong>Validation errors ({errors.length})</strong>
          <ul className="small" style={{ margin: "4px 0 0 16px", padding: 0 }}>
            {errors.map((e, i) => (
              <li key={i} data-testid={`builder-error-${e.field || "config"}`}>
                <span className="mono">{e.field || "config"}</span> · <span className="mono">{e.code}</span>: {e.message}
              </li>
            ))}
          </ul>
        </div>
      )}
      {warnings.length > 0 && (
        <div className="dbg-alert dbg-alert-warn" role="status" data-testid="builder-warnings">
          <strong>Warnings</strong>
          <ul className="small" style={{ margin: "4px 0 0 16px", padding: 0 }}>
            {warnings.map((w, i) => <li key={i}><span className="mono">{w.field}</span>: {w.message}</li>)}
          </ul>
        </div>
      )}
    </>
  );
}

function PreviewPane({ data }: { data: any }) {
  if (!data) return <Card title="Preview"><Empty>Loading derived preview…</Empty></Card>;
  const p = data.preview;
  const errors: any[] = data.errors || [];
  return (
    <div className="col" style={{ gap: 14 }} data-testid="builder-preview">
      {!p ? (
        <Card title="Derived preview"><Empty>{errors.length ? "Fix the errors listed under “Choose every size yourself” to see the derived shapes and parameter counts." : "No preview available."}</Empty></Card>
      ) : (
        <>
          <Card
            title="Derived geometry & vocabulary"
            hint={`model ${data.resolved?.family || "—"} · template ${p.tokenizer_preview?.template || "—"} · model rev ${data.model_revision ?? "—"}`}
          >
            <div className="grid3">
              <Stat label="head dimension (derived)" value={p.resolved.head_dim} sub={`width ${p.resolved.hidden_size} ÷ ${p.resolved.num_attention_heads} query heads`} />
              <Stat label="MLP intermediate size" value={p.resolved.intermediate_size} sub={`expansion ${specExpansion(data)}`} />
              <Stat label="tokenizer vocab" value={p.vocab_breakdown.effective_tokenizer_vocab} sub={`256 bytes + ${p.vocab_breakdown.special_tokens?.length ?? 0} special · model rows ${p.vocab_breakdown.model_vocab_size}`} />
              <Stat label="norm / placement" value={`${p.resolved.norm_type} · ${p.resolved.norm_placement}`} sub={`ε ${p.resolved.norm_eps} · final norm included`} />
              <Stat label="activation / biases" value={p.resolved.activation} sub={`attention_bias=${String(p.resolved.attention_bias)} · mlp_bias=${String(p.resolved.mlp_bias)}`} />
              {p.resolved.moe ? (
                <Stat label="MoE block (optional)" value={`${p.resolved.moe.num_experts} experts · top-${p.resolved.moe.num_experts_per_tok}`} sub={`layers ${JSON.stringify(p.resolved.moe.layers)} · ff ${p.resolved.moe.expert_intermediate_size} · ${p.resolved.moe.overflow_policy} · shared=${String(p.resolved.moe.shared_expert)}`} />
              ) : (
                <Stat label="MoE block" value="dense" sub="no MoE tensors; original dense MLP path unchanged" />
              )}
              <Stat label="position / dropout" value={p.resolved.position_scheme === "rope" ? `RoPE θ ${p.resolved.rope_theta}` : "learned absolute table"} sub={`${p.resolved.rope_scaling_factor ? `linear scale ${p.resolved.rope_scaling_factor} · ` : ""}dropout ${p.resolved.dropout} (eval-disabled)`} />
            </div>
            <div className="row small" style={{ marginTop: 8, gap: 8, flexWrap: "wrap" }}>
              <span className="pill">arch mode {p.resolved.arch_mode || "decoder"}</span>
              <span className="pill">tie rows {String(p.resolved.tie_word_embeddings)}</span>
              <span className="pill">EOS {p.vocab_breakdown.resolved_token_ids?.eos}</span>
              <span className="pill">BOS {p.vocab_breakdown.resolved_token_ids?.bos ?? "—"}</span>
              <span className="pill">PAD {p.vocab_breakdown.resolved_token_ids?.pad ?? "—"}</span>
              {p.vocab_breakdown.resolved_token_ids?.mask != null && <span className="pill">MASK token {p.vocab_breakdown.resolved_token_ids.mask}</span>}
              <span className="pill">window {p.resolved.sliding_window ?? "global"}</span>
              <span className="pill">special ids {JSON.stringify((p.vocab_breakdown.special_tokens || []).map((s: any) => [s.content, s.id]))}</span>
            </div>
            {p.cross?.enabled && (
              <div className="dbg-alert" data-testid="builder-cross-summary" style={{ marginTop: 10 }}>
                <strong>Encoder / cross-attention mode (derived before allocation)</strong>
                <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                  <span className="pill accent">{p.cross.arch_mode}</span>
                  <span className="pill">source space {p.cross.source_vocab_size} · target space {p.cross.target_vocab_size}</span>
                  <span className="pill">{p.cross.encoder_layers} encoder L · {p.cross.decoder_layers} decoder L</span>
                  <span className="pill">source: {p.cross.source_attention}{p.cross.target_attention ? ` · target: ${p.cross.target_attention}` : ""}</span>
                  <span className="pill">shifted targets: {String(p.cross.shifted_targets)}</span>
                  <span className="pill">mask token id {p.cross.mask_token_id}</span>
                </div>
                <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                  <span className="pill">source head {p.cross.source_output_head}</span>
                  {p.cross.target_output_head && <span className="pill">target head {p.cross.target_output_head}</span>}
                  <span className="pill">position axes source{p.cross.decoder_layers ? " + target" : " only"}</span>
                  <span className="pill">separate caches {JSON.stringify(p.cross.separate_caches)}</span>
                </div>
                <p className="small faint" style={{ marginTop: 6 }}>
                  Encoder self-attention is bidirectional; decoder self-attention is causal; cross-attention is rectangular (Q from target decoder, K/V from source memory) using separate source/target embeddings, heads, masks, positions and caches. {p.labels?.cross}
                </p>
              </div>
            )}
            {p.state?.enabled && (
              <div className="dbg-alert" data-testid="builder-state-summary" style={{ marginTop: 10 }}>
                <strong>Selective recurrent state-space / hybrid mode (derived before allocation)</strong>
                <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                  <span className="pill accent">{p.state.arch_mode}</span>
                  <span className="pill">SSM layers {JSON.stringify(p.state.ssm_layers)} · attention layers {JSON.stringify(p.state.attention_layers)}</span>
                  <span className="pill">N={p.state.state_dim} · d_in={p.state.inner_size} · K={p.state.conv_kernel}</span>
                  <span className="pill">dt ∈ [{p.state.dt_min}, {p.state.dt_max}]</span>
                  <span className="pill">recurrent fixed {Number(p.memory.recurrent_memory_bytes_fp32 || 0).toLocaleString()} B</span>
                  <span className="pill">KV/token {Number(p.memory.kv_bytes_per_token_fp32 || 0).toLocaleString()} B</span>
                </div>
                <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                  <span className="pill">{p.state.recurrence?.name}</span>
                  <span className="pill">A = -softplus(A_log) &lt; 0</span>
                  <span className="pill">skip D · gate silu</span>
                  <span className="pill">trainable {Number(p.state.parameter_inventory?.trainable_params || 0).toLocaleString()} params</span>
                  {p.state.unavailable_attention_tools?.length > 0 && (
                    <span className="pill warn">attention tools unavailable: {p.state.unavailable_attention_tools.join(", ")}</span>
                  )}
                </div>
                <details style={{ marginTop: 6 }}>
                  <summary className="small">Exact recurrence equations</summary>
                  <ol className="small mono" style={{ margin: "4px 0 0 18px", padding: 0 }}>
                    {(p.state.recurrence?.equations || []).map((eq: string, i: number) => <li key={i}>{eq}</li>)}
                  </ol>
                </details>
                <p className="small faint" style={{ marginTop: 6 }}>
                  SSM layers learn input projection, causal depthwise convolution, input-dependent Δ/B/C, ZOH discretization, state update, skip D and SiLU gate. Recurrent state + conv buffer is fixed-size and distinct from attention KV. {p.labels?.state}
                </p>
              </div>
            )}
            <p className="faint small" style={{ marginTop: 8 }}>{data.labels?.preview}</p>
          </Card>

          <Card
            title="Parameter count per block (derived before allocation)"
            hint={`total ${Number(p.params.total).toLocaleString()} parameters · tied rows counted once`}
          >
            <div className="scroll-x"><table className="t" data-testid="builder-params-table">
              <thead><tr><th>block</th><th style={{ textAlign: "right" }}>parameters</th><th>breakdown / tied rows</th></tr></thead>
              <tbody>
                {(p.params.components || []).map((c: any) => (
                  <tr key={c.block + c.name}>
                    <td><b>{c.name}</b></td>
                    <td className="num" style={{ textAlign: "right" }}>{Number(c.params).toLocaleString()}</td>
                    <td className="small faint">
                      {c.tied_to ? `tied to ${c.tied_to}: ${c.note || "rows stored once"}` : null}
                      {c.attention != null ? `attention ${Number(c.attention).toLocaleString()}${c.cross_attention ? ` (self ${Number(c.self_attention || 0).toLocaleString()} + cross ${Number(c.cross_attention).toLocaleString()})` : ""} · MLP ${Number(c.mlp).toLocaleString()}${c.recurrent ? ` · recurrent SSM ${Number(c.recurrent).toLocaleString()}` : ""}${c.moe ? ` · MoE ${Number(c.moe).toLocaleString()}` : ""} · norms ${Number(c.norms).toLocaleString()}` : null}
                      {!c.tied_to && c.attention == null ? (c.tensors || []).map((t: any) => `${t.name.split(".").slice(-2).join(".")} [${t.shape.join("×")}]`).join(" · ") : null}
                    </td>
                  </tr>
                ))}
                <tr>
                  <td><b>Total (stored tensors = resident)</b></td>
                  <td className="num" style={{ textAlign: "right" }} data-testid="builder-param-total" data-param-count={p.params.total}>
                    <b>{Number(p.params.total).toLocaleString()}</b>
                  </td>
                  <td className="small faint">exact hand count; matches registry inspection after creation</td>
                </tr>
                <tr>
                  <td><b>Resident parameters</b></td>
                  <td className="num" style={{ textAlign: "right" }} data-testid="builder-param-resident">{Number(p.params.resident ?? p.params.total).toLocaleString()}</td>
                  <td className="small faint">all stored tensors including every expert</td>
                </tr>
                <tr>
                  <td><b>Active parameters ({p.params.moe?.enabled ? `top-${p.params.moe.top_k} proportional bound` : "dense"})</b></td>
                  <td className="num" style={{ textAlign: "right" }} data-testid="builder-param-active">{Number(p.params.active ?? p.params.total).toLocaleString()}</td>
                  <td className="small faint">{p.params.moe?.enabled ? p.params.moe.active_definition : "dense forward uses all stored parameters"}</td>
                </tr>
              </tbody>
            </table></div>
            <p className="small mono" style={{ marginTop: 6 }}>{p.params.formula}</p>
            <Explain title="Why tied rows are counted once">
              <p>When the embedding table and output head are tied, the checkpoint stores only <span className="mono">embed_tokens.weight</span> (or GPT-2 <span className="mono">wte.weight</span>). Its V×d rows are used for both lookup and logits, so they are counted once. Untied families store a separate V×d <span className="mono">lm_head.weight</span> and the preview adds it explicitly. GPT-2 also stores a P×d learned position table.</p>
            </Explain>
            {p.params.moe?.enabled && (
              <div className="dbg-alert" data-testid="builder-moe-summary" style={{ marginTop: 10 }}>
                <strong>Mixture-of-experts block (derived before allocation)</strong>
                <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                  <span className="pill">{p.params.moe.num_experts} experts</span>
                  <span className="pill">top-{p.params.moe.top_k}</span>
                  <span className="pill">expert ff {p.params.moe.expert_intermediate_size}</span>
                  <span className="pill">layers {JSON.stringify(p.params.moe.layers)}</span>
                  <span className="pill">shared expert {String(p.params.moe.config?.shared_expert)}</span>
                  <span className="pill">renormalize {String(p.params.moe.config?.renormalize)}</span>
                  <span className="pill">capacity factor {p.params.moe.config?.capacity_factor} · {p.params.moe.config?.overflow_policy}</span>
                  <span className="pill">aux weight {p.params.moe.config?.aux_loss_weight}</span>
                </div>
                <p className="small faint" style={{ marginTop: 6 }}>
                  Resident MoE {Number(p.params.moe.resident_moe_params).toLocaleString()} params ({p.params.moe.layer_count} layer(s) × [router {Number(p.params.moe.router_params_per_layer).toLocaleString()} + {p.params.moe.num_experts} × {Number(p.params.moe.params_per_expert).toLocaleString()} + shared {Number(p.params.moe.shared_params_per_layer).toLocaleString()}]) · active bound {Number(p.params.moe.active_moe_params).toLocaleString()} = router + shared + top-{p.params.moe.top_k} × one expert per MoE layer. {p.params.moe.labels?.active}
                </p>
              </div>
            )}
          </Card>

          <div className="grid2">
            <Card title="Training buffers (derived estimates)" hint="not allocated by creation or preview">
              <div className="scroll-x"><table className="t">
                <tbody>
                  <tr><td>fp32 weights</td><td className="num">{fmtBytes(p.training_buffers.weights_f32_bytes)}</td></tr>
                  <tr><td>fp32 gradients</td><td className="num">{fmtBytes(p.training_buffers.gradients_f32_bytes)}</td></tr>
                  <tr><td>Adam m (fp32)</td><td className="num">{fmtBytes(p.training_buffers.adam_m_f32_bytes)}</td></tr>
                  <tr><td>Adam v (fp32)</td><td className="num">{fmtBytes(p.training_buffers.adam_v_f32_bytes)}</td></tr>
                  <tr><td><b>total training state</b></td><td className="num"><b>{fmtBytes(p.training_buffers.total_training_state_bytes)}</b></td></tr>
                  <tr><td>loaded inference model (W + preserved original)</td><td className="num">{fmtBytes(p.training_buffers.loaded_inference_model_bytes)}</td></tr>
                  <tr><td>checkpoint safetensors (F32)</td><td className="num">{fmtBytes(p.training_buffers.checkpoint_f32_storage_bytes)}</td></tr>
                </tbody>
              </table></div>
              <p className="faint small">{p.training_buffers.basis}. {p.training_buffers.activation_scratch}.</p>
            </Card>
            <Card title="Memory budget & KV growth" hint={`within limits ${String(p.memory.within_limits)}`}>
              <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                <span className={`pill ${p.memory.within_limits ? "ok" : "danger"}`}>{p.memory.within_limits ? "within limits" : "over limit"}</span>
                <span className="pill">params {Number(p.params.total).toLocaleString()} / {Number(p.memory.limits.builder_max_params).toLocaleString()}</span>
                <span className="pill">est alloc {fmtBytes(p.memory.registry_estimated_allocation_bytes)} / {fmtBytes(p.memory.limits.max_alloc_bytes)}</span>
              </div>
              <div className="row small" style={{ marginTop: 8, gap: 8, flexWrap: "wrap" }}>
                <span className="pill">KV / token fp32 {fmtBytes(p.memory.kv_bytes_per_token_fp32)}</span>
                <span className="pill">context {p.memory.limits ? p.resolved.max_position_embeddings : ""} tokens → {fmtBytes(p.memory.kv_context_bytes_fp32)}</span>
                {p.memory.kv_window_bounded_bytes_fp32 != null && <span className="pill">window-bounded {fmtBytes(p.memory.kv_window_bounded_bytes_fp32)}</span>}
              </div>
              <p className="faint small" style={{ marginTop: 6 }}>{p.memory.kv_note}</p>
              <div className="scroll-x"><table className="t">
                <thead><tr><th>context tokens</th><th style={{ textAlign: "right" }}>KV cache bytes (fp32)</th></tr></thead>
                <tbody>
                  {(p.memory.kv_growth || []).map((r: any) => (
                    <tr key={r.tokens}><td className="num">{r.tokens}</td><td className="num" style={{ textAlign: "right" }}>{Number(r.bytes_fp32).toLocaleString()} ({fmtBytes(r.bytes_fp32)})</td></tr>
                  ))}
                </tbody>
              </table></div>
            </Card>
          </div>

          <Card title="Operation shapes" hint="symbolic batch B, pass tokens T, cached keys S">
            <div className="scroll-x">
              <table className="t">
                <thead><tr><th>operation</th><th>input shape(s)</th><th>weight shape</th><th>output shape</th><th>detail</th></tr></thead>
                <tbody>
                  {(p.operation_shapes.ops || []).map((o: any) => (
                    <tr key={o.op}>
                      <td className="mono">{o.op}</td>
                      <td className="mono small">{(o.inputs || []).map((s: any) => `[${s.join(",")}]`).join(" × ")}</td>
                      <td className="mono small">{o.weight ? `[${o.weight.join("×")}]` : "—"}</td>
                      <td className="mono small">{o.output ? `[${o.output.join(",")}]` : "—"}</td>
                      <td className="small faint">{o.detail || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <details className="explain">
              <summary>Tensor inventory ({p.tensor_inventory?.length ?? 0} storages)</summary>
              <div className="scroll-x"><table className="t">
                <thead><tr><th>tensor</th><th>shape</th><th style={{ textAlign: "right" }}>values</th></tr></thead>
                <tbody>
                  {(p.tensor_inventory || []).map((t: any) => (
                    <tr key={t.name}><td className="mono small">{t.name}</td><td className="mono small">[{t.shape.join("×")}]</td><td className="num" style={{ textAlign: "right" }}>{Number(t.numel).toLocaleString()}</td></tr>
                  ))}
                </tbody>
              </table></div>
            </details>
          </Card>
        </>
      )}
    </div>
  );
}

function specExpansion(data: any): string {
  const p = data?.preview?.resolved;
  if (!p) return "—";
  return `${(Number(p.intermediate_size) / Number(p.hidden_size)).toFixed(2)}×`;
}

function SavedModels({
  models, activeId, active, disabled, onReload, onExport, busyId,
}: {
  models: BuiltModel[]; activeId: string; active?: any; disabled: boolean;
  onReload: (m: BuiltModel) => void; onExport: (m: BuiltModel) => void; busyId: string | null;
}) {
  return (
    <Card
      title="Saved built checkpoints (owner-private, durable)"
      hint={`${models.length} in this workspace`}
      actions={<span className="pill">{models.some((m) => m.trained && !m.untrained) ? "saved models" : "untrained from scratch"}</span>}
    >
      {models.length === 0 ? (
        <Empty>No built checkpoints yet. Create one above; it is saved in your workspace, and you can reload or export it.</Empty>
      ) : (
        <div className="scroll-x">
          <table className="t" data-testid="builder-saved-table">
            <thead><tr><th>checkpoint</th><th>shape / parameters</th><th>files / provenance</th><th></th></tr></thead>
            <tbody>
              {models.map((m) => {
                const cfg = m.config || {};
                const moeCfg = cfg.glassbox_moe || cfg.moe;
                const isActive = activeId === m.id && active?.loaded;
                const busy = busyId === m.id;
                return (
                  <tr key={m.id} data-testid={`builder-saved-${m.id}`}>
                    <td>
                      <div><b>{m.name || m.id}</b> {isActive && <span className="pill ok">active</span>} {m.trained && !m.untrained ? <span className="pill ok">trained</span> : <span className="pill warn">untrained</span>}</div>
                      <div className="mono small faint">{m.id}</div>
                      <div className="small faint">{m.family || cfg.model_type} · created {m.created_at ? new Date(Number(m.created_at) * 1000).toLocaleString() : "—"}</div>
                    </td>
                    <td className="small">
                      <div>{cfg.num_hidden_layers}L × {cfg.hidden_size}d · {cfg.num_attention_heads}Q/{cfg.num_key_value_heads}KV · head {cfg.hidden_size && cfg.num_attention_heads ? cfg.hidden_size / cfg.num_attention_heads : "—"}</div>
                      <div className="faint">vocab {cfg.vocab_size} · ctx {cfg.max_position_embeddings} · {cfg.hidden_act} · tie={String(cfg.tie_word_embeddings)}</div>
                      {moeCfg && (
                        <div className="small" data-testid={`builder-saved-moe-${m.id}`}>
                          <span className="pill">MoE</span> {moeCfg.num_experts} experts · top-{moeCfg.num_experts_per_tok} · layers {JSON.stringify(moeCfg.layers)} · {moeCfg.overflow_policy}
                        </div>
                      )}
                      {cfg.glassbox_cross && (
                        <div className="small" data-testid={`builder-saved-cross-${m.id}`}>
                          <span className="pill accent">{cfg.glassbox_cross.arch_mode}</span> source {cfg.glassbox_cross.source_vocab_size} / target {cfg.glassbox_cross.target_vocab_size} · enc {cfg.glassbox_cross.encoder_layers}L dec {cfg.glassbox_cross.decoder_layers}L · shifted={String(cfg.glassbox_cross.shifted_targets)}
                        </div>
                      )}
                      {cfg.glassbox_ssm && (
                        <div className="small" data-testid={`builder-saved-state-${m.id}`}>
                          <span className="pill accent">{cfg.glassbox_ssm.arch_mode}</span> SSM layers {JSON.stringify(cfg.glassbox_ssm.layers)} · attention {JSON.stringify(cfg.glassbox_ssm.attention_layers)} · N={cfg.glassbox_ssm.state_dim} · d_in={cfg.glassbox_ssm.inner_size} · K={cfg.glassbox_ssm.conv_kernel}
                        </div>
                      )}
                      <div><b>{Number(m.weights?.params || m.estimate?.params || 0).toLocaleString()}</b> parameters <span className="faint">(registry inspected)</span></div>
                      <div className="faint">seed {m.provenance?.seed ?? "—"} · {m.compatible ? "compatible" : "incompatible"}</div>
                    </td>
                    <td className="small">
                      {(m.files || []).map((f) => <div key={f.name} className="mono faint">{f.name} · {fmtBytes(f.bytes)}</div>)}
                      {m.provenance?.weight_digest && <div className="mono faint">{String(m.provenance.weight_digest).slice(0, 24)}…</div>}
                      <div className="faint">{m.provenance?.labels?.training || "untrained: randomly initialized from scratch"}</div>
                    </td>
                    <td>
                      <div className="row" style={{ gap: 4 }}>
                        <button
                          type="button" className="btn sm primary"
                          disabled={disabled || busy || isActive}
                          data-testid={`builder-reload-${m.id}`}
                          onClick={() => onReload(m)}
                        >
                          {busy ? "Loading…" : isActive ? "Active" : "Reload"}
                        </button>
                        <button
                          type="button" className="btn sm"
                          disabled={disabled}
                          data-testid={`builder-export-${m.id}`}
                          onClick={() => onExport(m)}
                        >
                          Export .zip
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <Explain title="What reload and export do">
        <p><b>Reload</b> activates the saved checkpoint at model revision + 1 through the same validate-before-swap registry path as other local checkpoints; the previous live model, session and edits stay intact if loading fails. The selection is persisted in the owner-private workspace, so reopening the workspace restores it.</p>
        <p><b>Export .zip</b> downloads the exact stored <span className="mono">config.json</span>, <span className="mono">tokenizer.json</span>, safe <span className="mono">model.safetensors</span> and provenance metadata. Checkpoints are private to this owner workspace and are never added to shared model roots.</p>
      </Explain>
    </Card>
  );
}

/** The way to a model of the kind a fold is about, while the loaded one is of another kind. */
function MakeOne({ styles }: { styles: string }) {
  return (
    <p className="small">
      The loaded model is not of this kind. To make one, choose {styles} under{" "}
      <button type="button" className="link-btn" onClick={() => openSection("builder-families")}>Copy the style of a known model →</button>{" "}
      and press <b>Create this model</b> at the top.
    </p>
  );
}

export function Builder() {
  const info = useLab((s) => s.info);
  const state = useLab((s) => s.state);
  const [schema, setSchema] = useState<BuilderSchema | null>(null);
  const { spec, preset, created, previous } = useBuild();
  const setSpec = useCallback((next: any) => useBuild.setState((b) => ({ spec: typeof next === "function" ? next(b.spec) : next })), []);
  const setPreset = useCallback((next: string) => useBuild.setState({ preset: next }), []);
  const setCreated = useCallback((next: any) => useBuild.setState({ created: next }), []);
  const [models, setModels] = useState<BuiltModel[]>([]);
  const [preview, setPreview] = useState<any>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [schemaError, setSchemaError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [snapshotBusy, setSnapshotBusy] = useState(false);
  const [vocabExportId, setVocabExportId] = useState("");
  const [vocabPolicy, setVocabPolicy] = useState("");
  const [vocabInfo, setVocabInfo] = useState<any>(null);
  const previewSeq = useRef(0);
  const main = useRef<HTMLButtonElement>(null);
  const [tries, setTries] = useState(0);

  const selectVocabExport = useCallback((eid: string, info: any) => {
    setVocabExportId(eid);
    if (!eid) {
      setVocabPolicy("");
      setVocabInfo(null);
    } else if (info) {
      setVocabInfo(info);
    }
  }, []);
  const applyBuilderPatch = useCallback((patch: Record<string, any>) => {
    setSpec((cur: any) => (cur ? { ...cur, ...patch } : cur));
  }, []);

  const loadModels = useCallback(async () => {
    try {
      const r = await api.get<any>("/builder/models");
      setModels(r.models || []);
    } catch (e: any) {
      setActionError(`Could not list built checkpoints: ${errText(e)}`);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const s = await api.get<BuilderSchema>("/builder/schema");
        if (cancelled) return;
        setSchema(s);
        setModels(s.models || []);
        const def = s.presets.find((p) => p.id === s.default_preset) || s.presets[0];
        // Choices made earlier are still there after a look at another page.
        if (def && !useBuild.getState().spec) {
          setPreset(def.id);
          setSpec(def.spec);
        }
        setSchemaError(null);
      } catch (e: any) {
        if (!cancelled) setSchemaError(errText(e));
      }
    })();
    return () => { cancelled = true; };
  }, [tries, setPreset, setSpec]);

  useEffect(() => {
    const onLoad = (ev: any) => {
      if (ev?.detail?.spec) {
        setSpec(ev.detail.spec);
        setPreset(ev.detail.presetId || "");
      }
    };
    window.addEventListener("builder-preset-load", onLoad as any);
    return () => window.removeEventListener("builder-preset-load", onLoad as any);
  }, []);

  const update = useCallback((name: string, value: any) => {
    setSpec((cur: any) => {
      if (!cur) return cur;
      if (name === "head_dim") return { ...cur, head_dim: value };
      return { ...cur, [name]: value };
    });
  }, []);

  useEffect(() => {
    if (!spec || !schema) return;
    const seq = ++previewSeq.current;
    const ctrl = new AbortController();
    setPreviewLoading(true);
    const handle = window.setTimeout(async () => {
      try {
        const data = await api.post<any>("/builder/preview", { preset: preset || undefined, spec }, { signal: ctrl.signal });
        if (seq !== previewSeq.current) return;
        setPreview(data);
      } catch (e: any) {
        if (e?.name === "AbortError" || seq !== previewSeq.current) return;
        setPreview({ errors: [], warnings: [], preview: null, labels: {}, fetch_error: errText(e) });
      } finally {
        if (seq === previewSeq.current) setPreviewLoading(false);
      }
    }, 220);
    return () => { window.clearTimeout(handle); ctrl.abort(); };
  }, [spec, preset, schema, tries]);

  const chosenPreset = useMemo(() => schema?.presets.find((p) => p.id === preset), [schema, preset]);
  const activeId = String(info?.model?.model_id || "");
  const activeUntrained = !!(info?.model?.untrained || info?.model?.training_status === "untrained");
  const activeRev = Number(info?.model_revision ?? info?.model?.model_revision ?? useLab.getState().modelRevision ?? 0);

  const choosePreset = (pid: string) => {
    const ps = schema?.presets.find((p) => p.id === pid);
    if (!ps) return;
    setPreset(pid);
    setSpec({ ...ps.spec, name: spec?.name && spec.name !== chosenPreset?.spec?.name ? spec.name : ps.spec.name });
    setNotice(null); setActionError(null);
  };

  // A size, then a style: the style keeps the size that was chosen before it.
  const chooseSize = (id: SizeId) => { if (spec) { setSpec(withSize(spec, id)); setActionError(null); } };
  const chooseStyle = (pid: string) => {
    const ps = schema?.presets.find((p) => p.id === pid);
    if (!ps) return;
    const own = spec?.name && !/^tiny-/.test(String(spec.name)) ? { name: spec.name } : {};
    const next = { ...ps.spec, ...own };
    const size = sizeOf(spec);
    setPreset(pid);
    setSpec(size ? withSize(next, size) : next);
    setNotice(null); setActionError(null);
  };

  const selectFamilyInSpec = (family: string) => {
    if (!schema) return;
    const pid = schema.families[family]?.default_preset;
    const ps = schema.presets.find((p) => p.id === pid);
    if (!ps) return;
    setPreset(pid);
    setSpec({ ...ps.spec, name: spec?.name || ps.spec.name });
  };

  const syncAfterModelChange = (modelRevision: number, modelId?: string | null) =>
    syncModelChange(modelRevision, modelId, loadModels);

  const createModel = async () => {
    if (!spec || busy) return;
    if (vocabExportId && !vocabPolicy) {
      setActionError("Trained vocabulary binding requires an explicit weights policy: choose reinitialize or row_remap before creating the model.");
      return;
    }
    setBusy(true); setActionError(null); setNotice(null);
    try {
      const st = useLab.getState();
      const m = st.info?.model;
      const replaced = m?.model_id ? { id: String(m.model_id), name: String(m.provenance?.name || m.builder?.name || m.name || m.model_id) } : null;
      const rev = Number(st.info?.model_revision ?? st.info?.model?.model_revision ?? st.modelRevision ?? 0);
      const body: any = { spec, activate: true, expected_model_revision: rev };
      if (preset) body.preset = preset;
      if (vocabExportId) {
        body.vocab_binding = {
          export_id: vocabExportId,
          ...(vocabInfo?.fingerprint ? { fingerprint: vocabInfo.fingerprint } : {}),
          weights_policy: vocabPolicy,
        };
      }
      const res = await api.post<any>("/builder/create", body);
      setCreated(res);
      // Making a second model still leads back to the one the reader came with.
      if (!previous || !replaced || !models.some((x) => x.id === replaced.id)) useBuild.setState({ previous: replaced });
      const boundNote = res.vocab_binding ? ` · bound trained vocabulary ${res.vocab_binding.export_id} (${res.weights_policy})` : "";
      const rowNote = res.row_remap ? ` · row remap copied ${Number(res.row_remap.copied_rows || 0).toLocaleString()} row(s), initialized ${Number(res.row_remap.initialized_rows || 0).toLocaleString()}` : "";
      setNotice(`Created and loaded ${res.model_id} at model revision ${res.model_revision} (${Number(res.saved?.params || 0).toLocaleString()} parameters)${boundNote}${rowNote}. It is untrained — randomly initialized weights, no training performed.`);
      await syncAfterModelChange(Number(res.model_revision), res.model_id);
    } catch (e: any) {
      const dt = e?.data?.error?.details;
      const fieldErrs = Array.isArray(dt?.errors) ? ` Field errors: ${dt.errors.map((x: any) => `${x.field} (${x.code})`).join(", ")}.` : "";
      setActionError(`${errText(e)}${fieldErrs} The previous model state was preserved.`);
      await loadModels();
    } finally {
      setBusy(false);
    }
  };

  const reloadModel = async (m: BuiltModel) => {
    if (busy || busyId) return;
    setBusyId(m.id); setActionError(null); setNotice(null);
    try {
      const sid = `bld-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
      const res = await api.post<any>("/model/swap", {
        model_id: m.id, expected_model_revision: activeRev, swap_id: sid,
      });
      setNotice(`Reloaded ${m.id} at model revision ${res.model_revision} (previous revision ${res.previous_model_revision ?? activeRev}). Checkpoint verified by the registry.${m.untrained ? " Its weights are untrained." : ""}`);
      await syncAfterModelChange(Number(res.model_revision), m.id);
    } catch (e: any) {
      setActionError(`Reload rejected: ${errText(e)}. The active model state was preserved.`);
      await loadModels();
    } finally {
      setBusyId(null);
    }
  };

  const goBack = async () => {
    if (!previous || busy || busyId) return;
    setBusyId(previous.id); setActionError(null); setNotice(null);
    try {
      const res = await api.post<any>("/model/swap", { model_id: previous.id, expected_model_revision: activeRev, swap_id: `bld-${Date.now().toString(36)}` });
      main.current?.focus(); // The button that was pressed goes away with the model.
      await syncAfterModelChange(Number(res.model_revision), previous.id);
      setNotice(`${previous.name} is loaded again. The model you made is kept under “Models you have made”.`);
      useBuild.setState({ previous: null });
    } catch (e: any) {
      setActionError(`${previous.name} could not be loaded: ${errText(e)}. The model you have now is still loaded.`);
    } finally {
      setBusyId(null);
    }
  };

  const snapshotEdits = async () => {
    if (!activeId || snapshotBusy) return;
    setSnapshotBusy(true); setActionError(null); setNotice(null);
    try {
      const res = await api.post<any>(`/builder/models/${encodeURIComponent(activeId)}/snapshot`, { expected_model_revision: activeRev });
      setNotice(`Saved live weight edits as new checkpoint ${res.model_id} (${Number(res.saved?.params || 0).toLocaleString()} parameters, ${res.edited_tensors?.length || 0} modified tensor(s)). The original checkpoint and active model revision ${res.model_revision} are unchanged; reload or export the new checkpoint below. Still untrained.`);
      await loadModels();
    } catch (e: any) {
      setActionError(`Snapshot failed: ${errText(e)}. The active model and saved checkpoints were preserved.`);
    } finally {
      setSnapshotBusy(false);
    }
  };

  const exportModel = async (m: BuiltModel) => {
    setActionError(null);
    try {
      const r = await workspaceFetch(`/api/builder/models/${encodeURIComponent(m.id)}/export`);
      if (!r.ok) {
        let msg = `${r.status} ${r.statusText}`;
        try { const j = await r.json(); msg = j?.detail || j?.error?.message || msg; } catch {}
        throw new Error(msg);
      }
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = `${m.id}.zip`;
      document.body.appendChild(a); a.click(); a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setNotice(`Exported ${m.id}.zip (${blob.size.toLocaleString()} bytes): config.json, tokenizer.json, model.safetensors and provenance metadata.`);
    } catch (e: any) {
      setActionError(`Export failed: ${errText(e)}`);
    }
  };

  const size = sizeOf(spec);
  const arch = info?.arch;
  const invalid = !!preview && !preview.valid && !preview.fetch_error;
  const justMade = created && String(created.model_id) === activeId;
  const replaces = info?.model?.model_id && !justMade ? String(info.model.provenance?.name || info.model.builder?.name || info.model.name || info.model.model_id) : null;
  const edits = state?.modified_weights?.length || 0;
  const why = busy ? null : !schema || !spec ? null : invalid ? "The button is grey because these choices do not fit together." : !preview ? "The button is grey until the sizes have been worked out." : null;
  const canCreate = !busy && !busyId && !!preview?.valid;
  // Only promise a way back to a model this server can really load again.
  const { data: catalog } = useApi<any>("/models");
  const listed = (id?: string) => !!id && (catalog?.models || []).some((x: any) => x.id === id);
  const outcome = (
    <>
      {actionError && <div className="error" role="alert" data-testid="builder-action-error">{actionError}</div>}
      {notice && !justMade && <div className="pill ok" role="status" data-testid="builder-notice" style={{ display: "block", whiteSpace: "normal" }}>{notice}</div>}
    </>
  );

  return (
    <Page
      tab="builder"
      sentence="Choose a size and build a tiny model from scratch."
      picture={schemaError ? (
        <div className="row">
          <span className="error" role="alert">The choices could not be loaded. {schemaError}</span>
          <button type="button" className="btn sm" onClick={() => { setSchemaError(null); setTries((n) => n + 1); }}>Try again</button>
        </div>
      ) : (
        <>
          <div className="row build-sizes">
            <Seg label="Size of the model" value={size ?? ""} onChange={(v) => { if (v) chooseSize(v as SizeId); }} options={SIZES.map((s) => ({ v: s.id as string, l: s.label }))} />
            <span className="small muted">{size ? STYLES[preset]?.name ?? "Your own choices" : spec ? "Your own sizes" : ""}</span>
          </div>
          <BuildPicture data={preview} busy={previewLoading} />
          {preview?.fetch_error && (
            <div className="row">
              <span className="error" role="alert">The sizes could not be worked out. {preview.fetch_error}</span>
              <button type="button" className="btn sm" onClick={() => setTries((n) => n + 1)}>Try again</button>
            </div>
          )}
          {invalid && (
            <div className="error" role="alert" data-testid="build-invalid">
              These choices do not fit together. {preview.errors?.[0]?.message}{" "}
              <button type="button" className="link-btn" onClick={() => openSection("builder-fields")}>Change them →</button>
            </div>
          )}
        </>
      )}
      next={(
        <>
          <button ref={main} type="button" className="btn primary" data-testid="build-now" aria-disabled={!canCreate || undefined} onClick={() => { if (canCreate) void createModel(); }}>
            {busy ? "Making it…" : justMade ? "Create another one" : "Create this model"}
          </button>
          {justMade && <button type="button" className="btn" onClick={() => openSection("quick-training")}>Teach it a sentence →</button>}
          {justMade && previous && listed(previous.id) && (
            <button type="button" className="btn" data-testid="build-back" aria-disabled={busy || !!busyId || undefined} onClick={() => void goBack()}>{busyId === previous.id ? "Loading…" : `Go back to ${previous.name}`}</button>
          )}
          {why && <span className="small" role="status" data-testid="build-why">{why}</span>}
          {justMade ? (
            <p className="small build-line" role="status" data-testid="build-made">
              You made <b>{String(created.resolved?.name || created.model_id)}</b>, and it is loaded now: {Number(created.saved?.params || 0).toLocaleString()} numbers, all random, so it writes nonsense until you train it.
            </p>
          ) : replaces && (
            <p className="small muted build-line">
              It is saved for you and takes the place of {replaces}{!catalog ? "." : listed(info?.model?.model_id) ? ", which you can load again afterwards." : ". This server does not list that model, so it could not be loaded again here."}{edits > 0 && " The changes you made to its numbers would be lost."}
            </p>
          )}
          {outcome}
        </>
      )}
      about="Choose the sizes of a tiny model and create it. You see how many numbers it will hold (parameters) and how much memory it needs first. It starts with random numbers, so it writes nonsense until you train it. Then save, export or reload it."
      analogy="Like building a tiny engine from a drawing, with every part counted first."
    >
      <Fold id="builder-fields" hint="layers, width, heads, vocabulary, seed and more">
        {schema && spec ? (
          <>
            <SpecProblems data={preview} />
              <Card
                title="Model specification"
                hint={`${schema.schema} v${schema.version} · math in Python`}
                actions={<span className="pill">byte tokenizer</span>}
              >
                <Field label="Preset">
                  <select
                    className="input"
                    value={preset}
                    data-testid="builder-preset-select"
                    aria-label="Builder preset"
                    onChange={(e) => choosePreset(e.target.value)}
                  >
                    {schema.presets.map((p) => <option key={p.id} value={p.id}>{STYLES[p.id]?.name ?? p.label} — {p.label} — {p.description}</option>)}
                  </select>
                </Field>
                <p className="faint small" style={{ marginTop: 6 }}>
                  {chosenPreset?.description || "Custom specification"} · all fields below are editable; unsupported combinations are rejected with field-level diagnostics rather than ignored.
                </p>
                <div className="build-form" style={{ marginTop: 10 }}>
                  {schema.fields.map((def) => (
                    <SpecField
                      key={def.name}
                      def={def}
                      spec={spec}
                      update={(name, value) => {
                        if (name === "family") selectFamilyInSpec(String(value));
                        else update(name, value);
                      }}
                      schema={schema}
                    />
                  ))}
                </div>
                <div className="row" style={{ gap: 8, marginTop: 12, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="btn"
                    disabled={busy || !preview?.valid}
                    data-testid="builder-create-btn"
                    onClick={() => void createModel()}
                  >
                    {busy ? "Initializing & saving…" : "Create, save & load model"}
                  </button>
                  <button type="button" className="btn ghost" disabled={previewLoading} onClick={() => setSpec(schema.presets.find((p) => p.id === preset)?.spec || spec)}>
                    Reset preset fields
                  </button>
                  {previewLoading && <span className="faint small" role="status">Updating preview…</span>}
                  {preview && <span className={`pill ${preview.valid ? "ok" : "danger"}`}>{preview.valid ? "valid geometry" : "invalid geometry"}</span>}
                </div>
                <p className="faint small" style={{ marginTop: 8 }}>
                  Creating validates everything before allocation, initializes tensors deterministically on CPU, saves <span className="mono">config.json</span>, <span className="mono">tokenizer.json</span> and safe <span className="mono">model.safetensors</span> into this owner-private workspace, then activates it through the registry swap path. Any failure preserves the current model. Built models are always labelled <b>untrained</b>.
                </p>
              </Card>
            {actionError && <p className="error">{actionError}</p>}
            {notice && <p className="small">{notice}</p>}
          </>
        ) : <Empty>Loading the list of choices…</Empty>}
      </Fold>
      <Fold id="builder-families" hint="Llama, Qwen2, Mistral, GPT-2, encoders, state-space">
        {schema ? (
          <ul className="build-styles">
            {schema.presets.map((p) => (
              <li key={p.id}>
                <button type="button" className="build-style" aria-pressed={preset === p.id} data-testid={`build-style-${p.id}`} onClick={() => chooseStyle(p.id)}>
                  <b>{STYLES[p.id]?.name ?? p.label}{preset === p.id && " ✓"}</b>
                  <span>{STYLES[p.id]?.about ?? p.description}</span>
                </button>
              </li>
            ))}
          </ul>
        ) : <Empty>Loading the list of choices…</Empty>}
        <p className="small muted">These are small models in the style of each family. They do not contain its trained numbers. The size you chose above stays the same.</p>
      </Fold>
      <Fold id="builder-tokens" hint="from “Learn where to cut the text” in Training">
        {schema && spec ? (
              <BuilderBindingPanel
                spec={spec}
                exportId={vocabExportId}
                policy={vocabPolicy}
                onSelect={selectVocabExport}
                onPolicyChange={setVocabPolicy}
                onApplySpec={applyBuilderPatch}
              />
        ) : <Empty>Loading the list of choices…</Empty>}
      </Fold>
      <Fold id="cross-attention" hint="encoders and cross-attention">{!arch?.cross?.enabled && <MakeOne styles="Encoder or Encoder and decoder" />}<CrossWorkbench /></Fold>
      <Fold id="state-space" hint="state-space models (SSM)">{!arch?.state?.enabled && <MakeOne styles="State-space or Hybrid" />}<StateWorkbench /></Fold>
      <Fold id="experts" hint="mixture of experts (MoE)">{!arch?.moe?.enabled && <MakeOne styles="Llama style with experts" />}<MoeWorkbench /></Fold>
      <Fold id="builder-saved" hint="load, export or save them">
        {actionError && <p className="error">{actionError}</p>}
        {notice && <p className="small">{notice}</p>}
          {activeUntrained && (
            <div className="dbg-alert dbg-alert-warn" role="status" data-testid="builder-active-untrained">
              <strong>Active model is untrained</strong>
              <span>The active model <span className="mono">{activeId}</span> was randomly initialized from scratch by the builder. Its outputs are meaningless tokens, not useful language yet.</span>
            </div>
          )}
              {created && (
                <Card title="Last created model" hint={`${created.model_id} · model rev ${created.model_revision}`}>
                  <div className="grid3">
                    <Stat label="parameters (registry verified)" value={big(created.saved?.params || 0)} sub={`exact ${Number(created.saved?.params || 0).toLocaleString()}`} />
                    <Stat label="weight digest (seed parity)" value={String(created.saved?.weight_digest || "").slice(0, 18)} sub={`seed ${created.resolved?.seed} · ${created.resolved?.initializer?.kind}`} />
                    <Stat label="status" value="untrained" sub="randomly initialized from scratch; no training performed" />
                  </div>
                  <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 8 }}>
                    {(created.saved?.files || []).map((f: any) => (
                      <span key={f.name} className="pill mono small">{f.name} · {fmtBytes(f.bytes)} · {String(f.sha256).slice(0, 10)}…</span>
                    ))}
                  </div>
                  {created.vocab_binding && (
                    <div className="dbg-alert small" data-testid="builder-created-vocab" style={{ marginTop: 8 }}>
                      Bound vocabulary export <span className="mono">{created.vocab_binding.export_id}</span> · effective vocab {created.vocab_binding.effective_vocab} · {created.vocab_binding.merge_count} merges · policy <b>{created.weights_policy}</b> · fingerprint <span className="mono">{String(created.vocab_binding.fingerprint || "").slice(0, 30)}</span>
                      {created.row_remap && <> · copied {Number(created.row_remap.copied_rows || 0).toLocaleString()} row(s), initialized {Number(created.row_remap.initialized_rows || 0).toLocaleString()}, preserved {Number(created.row_remap.preserved_non_vocab_tensors || 0)} non-vocab tensor(s)</>}
                    </div>
                  )}
                  {created.distributions?.overall && (
                    <p className="small" style={{ marginTop: 8 }}>
                      Sampled weight distribution: mean <b className="num">{fmt(created.distributions.overall.mean, 5)}</b>, std <b className="num">{fmt(created.distributions.overall.std, 5)}</b>, range [{fmt(created.distributions.overall.min, 4)}, {fmt(created.distributions.overall.max, 4)}] over {Number(created.distributions.overall.values).toLocaleString()} values across {created.distributions.overall.tensors} tensors.
                      {created.distributions.theoretical?.std != null && <> Derived initializer theory: mean {created.distributions.theoretical.mean}, std {fmt(created.distributions.theoretical.std, 5)}.</>}
                    </p>
                  )}
                  <details className="explain">
                    <summary>Per-tensor initialized distributions ({created.distributions?.tensors?.length ?? 0})</summary>
                    <div className="scroll-x">
                      <table className="t">
                        <thead><tr><th>tensor</th><th>shape</th><th style={{ textAlign: "right" }}>mean</th><th style={{ textAlign: "right" }}>std</th><th style={{ textAlign: "right" }}>min</th><th style={{ textAlign: "right" }}>max</th></tr></thead>
                        <tbody>
                          {(created.distributions?.tensors || []).map((t: any) => (
                            <tr key={t.name}>
                              <td className="mono small">{t.name}</td>
                              <td className="mono small">[{t.shape.join("×")}]</td>
                              <td className="num" style={{ textAlign: "right" }}>{fmt(t.mean, 5)}</td>
                              <td className="num" style={{ textAlign: "right" }}>{fmt(t.std, 5)}</td>
                              <td className="num" style={{ textAlign: "right" }}>{fmt(t.min, 4)}</td>
                              <td className="num" style={{ textAlign: "right" }}>{fmt(t.max, 4)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </details>
                  <div className="row" style={{ marginTop: 8, gap: 6, flexWrap: "wrap" }}>
                    <button type="button" className="btn sm" onClick={() => useLab.getState().setTab("debug")} data-testid="builder-open-debug">Open Debug to step this model</button>
                    <button type="button" className="btn sm" onClick={() => useLab.getState().setTab("weights")}>Edit weights</button>
                    <button type="button" className="btn sm ghost" onClick={() => useLab.getState().setTab("overview")}>Overview</button>
                  </div>
                </Card>
              )}
          {activeUntrained && (state?.modified_weights?.length || 0) > 0 && (
            <div style={{ marginTop: 14 }}>
              <Card
                title="Save live weight edits as a new checkpoint"
                hint={`${state?.modified_weights?.length || 0} modified tensor(s) in active model ${activeId}`}
              >
                <p className="muted small">
                  The active untrained model has workspace weight edits. Saved checkpoints stay immutable; snapshot the current live weights into a new checkpoint to export or reload them later without training.
                </p>
                <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
                  <button type="button" className="btn" disabled={snapshotBusy} data-testid="builder-snapshot-edits" onClick={() => void snapshotEdits()}>
                    {snapshotBusy ? "Saving snapshot…" : "Save edited weights as new checkpoint"}
                  </button>
                  <span className="small faint">Modified: {String((state?.modified_weights || []).slice(0, 3).join(", "))}{(state?.modified_weights?.length || 0) > 3 ? "…" : ""}</span>
                </div>
              </Card>
            </div>
          )}
          <SavedModels
            models={models}
            activeId={activeId}
            active={info?.model}
            disabled={busy || !!busyId}
            onReload={(m) => void reloadModel(m)}
            onExport={(m) => void exportModel(m)}
            busyId={busyId}
          />
          <Card title="Working with an untrained model" hint="what is real vs not yet useful">
            <p className="muted small">
              The created model is a real transformer with real parameter tensors, a real byte tokenizer, and real forward passes: prefill, single-token decode, weight edits, activation inspection, Debug stepping and export/reload all execute the same Python model code as other checkpoints. When the optional sparse MoE block is enabled, its router and expert tensors are real trainable checkpoint weights; the workbench routes tokens from live hidden states, changes routing knobs, and computes true gradient probes without mutating weights. Its weights are random, so predictions are not coherent language until you train it in a later step. Every surface (model picker, runtime status, builder, Overview and Surgery) labels this state explicitly.
            </p>
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="pill">{state?.tokens?.length ?? 0} context tokens</span>
              <span className="pill">active {activeId || "—"}</span>
              <span className="pill">model rev {activeRev}</span>
              <span className={`pill ${activeUntrained ? "warn" : info?.model?.trained && info?.model?.source === "workspace_builder" ? "ok" : "ghost"}`}>
                {activeUntrained ? "untrained" : info?.model?.trained && info?.model?.source === "workspace_builder" ? "trained from scratch" : "not built-from-scratch"}
              </span>
            </div>
          </Card>
      </Fold>
      <Fold id="builder-shapes" hint="every table, its shape and its bytes"><PreviewPane data={preview} /></Fold>
    </Page>
  );
}

export default Builder;
