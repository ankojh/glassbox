import React, { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { useLab, viewportScopeKey, type ViewportScope } from "../store";
import { Card, Check, ErrorBox, Field, Seg } from "../components/ui";
import { Info } from "../components/Info";
import { useViewportSelection } from "../three/viewport/selection";
import { FeatureBasis3D } from "../three/FeatureBasis3D";
import { featuresApi, featuresErrText } from "./api";
import "./features.css";

type AnyRec = Record<string, any>;

function num(v: any, digits = 4): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e6 || a < 1e-4) return n.toExponential(Math.max(2, digits - 2));
  return Number(n.toPrecision(digits)).toString();
}

function pct(v: any, digits = 2): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return `${num(n * 100, digits)}%`;
}

function short(v: any, n = 14): string {
  const s = String(v ?? "");
  if (!s) return "—";
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function intOf(raw: string, fallback: number): number {
  const s = raw.trim();
  if (!s) return fallback;
  const n = Number(s);
  if (!Number.isFinite(n)) return fallback;
  return Math.trunc(n);
}

function floatOf(raw: string, fallback: number): number {
  const s = raw.trim();
  if (!s) return fallback;
  const n = Number(s);
  return Number.isFinite(n) ? n : fallback;
}

function Pill({ children, tone, title, testid }: { children: React.ReactNode; tone?: string; title?: string; testid?: string }) {
  return <span className={`pill${tone ? ` ${tone}` : ""}`} title={title} data-testid={testid}>{children}</span>;
}

function Stat({ label, value, title, testid }: { label: string; value: React.ReactNode; title?: string; testid?: string }) {
  return (
    <div className="ft-stat" data-testid={testid} title={title}>
      <span className="label">{label}</span>
      <b>{value}</b>
    </div>
  );
}

function MetricsBlock({ basis, capture }: { basis: AnyRec; capture: AnyRec }) {
  const probe = basis.metrics?.probe || null;
  const sae = basis.metrics?.sae || null;
  const checks = basis.checks || {};
  const synth = probe?.synthetic_control_comparison;
  const held = probe?.heldout_metrics;
  const shuf = probe?.shuffled_label_control?.heldout_metrics;
  const trainP = probe?.train_metrics;
  return (
    <div className="ft-grid2" data-testid="features-metrics">
      <div className="ft-panel">
        <div className="label">Linear probe <Info term="linear_probe" /></div>
        {probe?.available ? (
          <>
            <div className="ft-stat-grid">
              <Stat label="train acc (fit)" value={pct(trainP?.accuracy)} testid="features-probe-train-acc" />
              <Stat label="held-out acc" value={pct(held?.accuracy)} testid="features-probe-heldout-acc" />
              <Stat label="majority baseline" value={pct(held?.majority_baseline_accuracy)} />
              <Stat label="held-out log loss" value={num(held?.log_loss, 5)} />
              <Stat label="held-out brier" value={num(held?.brier, 5)} />
              <Stat label="shuffled-label control held-out acc" value={pct(shuf?.accuracy)} testid="features-probe-shuffled-acc" title="seeded permutation of train labels; evaluated on true held-out labels" />
            </div>
            <div className="ft-small faint" style={{ marginTop: 6 }}>
              Fit on train split only ({probe.train_sample_count} samples); held-out {probe.heldout_sample_count} samples ({checks.validation_sample_count ?? 0} validation, {checks.test_sample_count ?? 0} test).
              Validation acc {pct(probe.validation_metrics?.accuracy)} · test acc {pct(probe.test_metrics?.accuracy)} · direction norm {num(probe.direction_norm, 4)}.
              Preprocessing mean/std and shuffled-label permutation use train split only.
            </div>
            {synth && (
              <div className={`ft-banner ${synth.direction_recovered && synth.better_than_shuffled ? "ok" : "warn"}`} style={{ marginTop: 6 }} data-testid="features-synthetic-comparison">
                <Pill tone="warn">synthetic fixture truth</Pill>{" "}
                cosine to true direction <b>{num(synth.cosine_to_true_direction, 4)}</b> · held-out acc <b>{pct(synth.heldout_accuracy)}</b> vs shuffled control <b>{pct(synth.shuffled_heldout_accuracy)}</b>{" "}
                (margin {pct(synth.accuracy_margin_vs_shuffled)}) · direction recovered: <b>{String(synth.direction_recovered)}</b> · better than shuffled: <b>{String(synth.better_than_shuffled)}</b>.
                <div className="ft-small faint">{synth.note}</div>
              </div>
            )}
            {!synth && (
              <div className="ft-small faint" style={{ marginTop: 6 }}>
                Probe labels are derived from token rule <b>{String(basis.label_rule)}</b>; no ground-truth direction exists for model activations.
              </div>
            )}
          </>
        ) : (
          <div className="ft-banner warn" data-testid="features-probe-unavailable">
            Probe unavailable: <b>{String(probe?.reason || "not fitted")}</b>. {Array.isArray(probe?.train_classes) ? `Train classes present: [${probe!.train_classes.join(", ")}].` : ""} Labels come from rule {String(basis.label_rule)}.
          </div>
        )}
      </div>
      <div className="ft-panel">
        <div className="label">Tiny sparse autoencoder <Info term="sparse_autoencoder" /></div>
        {sae ? (
          <>
            <div className="ft-stat-grid">
              <Stat label="train reconstruction MSE" value={num(sae.train?.reconstruction_mse, 6)} testid="features-sae-train-mse" />
              <Stat label="held-out reconstruction MSE" value={num(sae.heldout?.reconstruction_mse, 6)} testid="features-sae-heldout-mse" />
              <Stat label="train relative residual" value={num(sae.train?.relative_residual, 5)} />
              <Stat label="held-out relative residual" value={num(sae.heldout?.relative_residual, 5)} />
              <Stat label="active fraction (train)" value={pct(sae.active_fraction, 2)} />
              <Stat label="dead features" value={`${Number(sae.dead_feature_count ?? 0)} / ${Number(basis.config?.width ?? 0)}`} testid="features-sae-dead" />
            </div>
            <div className="ft-small faint" style={{ marginTop: 6 }}>
              Width {basis.config?.width} · sparsity {num(basis.config?.sparsity, 4)} · seed {basis.config?.seed} · steps {basis.config?.steps} · lr {num(basis.config?.lr, 4)} ·
              objective {num(sae.initial_loss, 5)} → {num(sae.final_loss, 5)} ({sae.loss_history_kind})
            </div>
            <div className="ft-small faint" style={{ marginTop: 4 }}>
              Active = latent &gt; {num(sae.train?.active_threshold ?? 1e-6, 1)}; dead feature = zero active train samples. Fitted on train split only ({checks.train_sample_count} samples).
              {capture.source === "synthetic" ? " Capture source is the labelled synthetic fixture, not a language model." : ""}
            </div>
          </>
        ) : <span className="faint small">No SAE fitted yet.</span>}
      </div>
    </div>
  );
}

function FeaturePanel({
  data, basisId, onUpdated, onError, onNotice,
}: {
  data: AnyRec;
  basisId: string;
  onUpdated: (d: AnyRec) => void;
  onError: (msg: string | null) => void;
  onNotice: (msg: string | null) => void;
}) {
  const detail = data.selected_feature;
  const [hyp, setHyp] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const selectedFid = detail?.feature_id;
  const hypSaved = detail?.hypothesis?.text || "";
  useEffect(() => { setHyp(hypSaved); }, [selectedFid, hypSaved, basisId]);
  if (!detail) {
    return <div className="ft-panel"><span className="faint small">Select a feature in the 3D basis or the feature table to inspect its encoder and decoder weights.</span></div>;
  }
  const feature = detail.feature || {};
  const run = async (name: string, fn: () => Promise<void>) => {
    setBusy(name); onError(null); onNotice(null);
    try { await fn(); } catch (e: any) { onError(featuresErrText(e)); } finally { setBusy(null); }
  };
  const saveHyp = (clear = false) => run("hyp", async () => {
    const d = await featuresApi.hypothesis(basisId, Number(selectedFid), clear ? "" : hyp);
    onUpdated(d);
    onNotice(clear ? `Cleared user hypothesis for feature f${selectedFid}.` : `Stored user hypothesis for feature f${selectedFid} (unverified interpretation, not a fact).`);
  });
  const spans = feature.top_spans || [];
  const topEnc = detail.encoder_top_components || [];
  const topDec = detail.decoder_top_components || [];
  return (
    <div className="ft-panel" data-testid="features-feature-panel">
      <div className="ft-row" style={{ justifyContent: "space-between" }}>
        <div>
          <b>Feature f{selectedFid}</b>{" "}
          {feature.dead ? <Pill tone="warn">dead on train</Pill> : <Pill tone="ok">active on train</Pill>}{" "}
          <span className="small faint">
            active {pct(feature.active_fraction_train)} (train) · max act {num(feature.max_activation_train, 4)} · encoder norm {num(feature.encoder_norm, 4)} · decoder norm {num(feature.decoder_norm, 4)}
          </span>
        </div>
        <span className="small faint">basis {detail.basis_id}</span>
      </div>
      <div className="ft-grid2" style={{ marginTop: 8 }}>
        <div>
          <div className="ft-hyp" data-testid="features-hypothesis-box">
            <div className="small"><b>User hypothesis</b> <Pill tone="warn">unverified hypothesis — not a fact</Pill> <Info term="feature_hypothesis" /></div>
            {detail.hypothesis ? (
              <div className="small" style={{ marginTop: 3 }} data-testid="features-hypothesis-text">
                “{detail.hypothesis.text}” <span className="faint">({detail.hypothesis.label_kind}, verified: {String(detail.hypothesis.verified)}; {detail.hypothesis.disclaimer})</span>
              </div>
            ) : (
              <div className="small faint" style={{ marginTop: 3 }}>No interpretation attached. Type one below; it stays a labelled user hypothesis and is never named automatically.</div>
            )}
            <div className="ft-row" style={{ marginTop: 6 }}>
              <input
                className="input"
                aria-label="User hypothesis for selected feature"
                data-testid="features-hypothesis-input"
                placeholder="e.g. maybe responds to punctuation (unverified guess)"
                value={hyp}
                maxLength={120}
                onChange={(e) => setHyp(e.target.value)}
              />
              <button className="btn primary" data-testid="features-hypothesis-save" disabled={!!busy} onClick={() => saveHyp(false)}>Save hypothesis</button>
              <button className="btn" data-testid="features-hypothesis-clear" disabled={!!busy || !detail.hypothesis} onClick={() => saveHyp(true)}>Clear</button>
            </div>
          </div>
          <div className="label" style={{ marginTop: 8 }}>Inspect encoder &amp; decoder weights</div>
          <div className="ft-table-wrap">
            <table className="t small" data-testid="features-weight-components">
              <thead><tr><th>vector</th><th>top input dimensions (dim → weight)</th><th style={{ textAlign: "right" }}>bias</th></tr></thead>
              <tbody>
                <tr>
                  <td>encoder column f{selectedFid} <span className="faint">(dim → feature)</span></td>
                  <td className="mono">{topEnc.map((c: AnyRec) => `d${c.dim}: ${num(c.weight, 4)}`).join(" · ")}</td>
                  <td className="num" style={{ textAlign: "right" }}>{num(detail.encoder_bias, 5)}</td>
                </tr>
                <tr>
                  <td>decoder column f{selectedFid} <span className="faint">(feature → dim)</span></td>
                  <td className="mono">{topDec.map((c: AnyRec) => `d${c.dim}: ${num(c.weight, 4)}`).join(" · ")}</td>
                  <td className="num" style={{ textAlign: "right" }}>—</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div className="small faint" style={{ marginTop: 3 }}>{detail.axis_note}</div>
          <details style={{ marginTop: 4 }}>
            <summary className="small">Full encoder vector ({detail.encoder_vector?.length ?? 0} values) · decoder vector ({detail.decoder_vector?.length ?? 0} values)</summary>
            <div className="label" style={{ marginTop: 4 }}>Encoder column f{selectedFid}</div>
            <div className="mono ft-vec" data-testid="features-encoder-vector">{(detail.encoder_vector || []).map((v: number, i: number) => `d${i}:${num(v, 5)}`).join(" ")}</div>
            <div className="label" style={{ marginTop: 4 }}>Decoder column f{selectedFid}</div>
            <div className="mono ft-vec" data-testid="features-decoder-vector">{(detail.decoder_vector || []).map((v: number, i: number) => `d${i}:${num(v, 5)}`).join(" ")}</div>
          </details>
        </div>
        <div>
          <div className="label">Top activating spans <span className="faint">(derived from train split only)</span></div>
          {spans.length ? (
            <div className="ft-table-wrap">
              <table className="t small" data-testid="features-top-spans">
                <thead><tr><th>split</th><th>row</th><th>tok idx</th><th>token</th><th style={{ textAlign: "right" }}>activation</th><th style={{ textAlign: "right" }}>label</th></tr></thead>
                <tbody>
                  {spans.map((s: AnyRec, i: number) => (
                    <tr key={`${s.sample_index}-${i}`}>
                      <td>{String(s.split)}</td>
                      <td className="mono">{short(s.row_id, 16)}</td>
                      <td className="num">{s.token_index}</td>
                      <td className="mono" title={String(s.text ?? s.piece ?? "")}>{short(s.piece ?? s.text, 18)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{num(s.activation, 5)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{s.label}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : <div className="small faint">No positive activations on train samples for this feature (dead feature).</div>}
          <div className="ft-small faint" style={{ marginTop: 5 }}>
            Top spans are derived deterministically from training-split activations only; they are token samples, not evidence of a concept name.
            {feature.hypothesis?.text ? <> Current user hypothesis: <b>“{feature.hypothesis.text}”</b> (unverified).</> : null}
          </div>
        </div>
      </div>
    </div>
  );
}

function InterventionPanel({
  data, basisId, onUpdated, onError, onNotice,
}: {
  data: AnyRec;
  basisId: string;
  onUpdated: (d: AnyRec) => void;
  onError: (msg: string | null) => void;
  onNotice: (msg: string | null) => void;
}) {
  const capture = data.capture;
  const detail = data.selected_feature;
  const fid = detail?.feature_id;
  const [mode, setMode] = useState<"steer" | "ablate">("steer");
  const [strength, setStrength] = useState("1");
  const [prompt, setPrompt] = useState("The capital of France is");
  const [positionScope, setPositionScope] = useState<"last" | "all">("last");
  const [targetText, setTargetText] = useState("");
  const [controls, setControls] = useState("2");
  const [controlSeed, setControlSeed] = useState("0");
  const [busy, setBusy] = useState(false);
  const canSteer = capture?.source === "model" && !!basisId && fid !== undefined && fid !== null;
  const iv = data.intervention && data.intervention.basis_id === basisId && data.intervention.feature_id === fid ? data.intervention : null;
  const run = async () => {
    if (!canSteer || busy) return;
    setBusy(true); onError(null); onNotice(null);
    try {
      const body: AnyRec = {
        basis_id: basisId, feature_id: Number(fid), mode, prompt,
        position_scope: positionScope, random_controls: intOf(controls, 2),
        control_seed: intOf(controlSeed, 0),
      };
      if (mode === "steer") body.strength = floatOf(strength, 1);
      if (targetText.trim()) body.target_token_text = targetText.trim();
      const d = await featuresApi.steer(body);
      onUpdated(d);
      const res = d.intervention;
      onNotice(`Intervention computed on feature f${fid} (${mode}${mode === "steer" ? `, strength ${res?.strength}` : ""}); zero-intervention identity verified: ${String(res?.zero_intervention?.verified)}.`);
    } catch (e: any) {
      onError(featuresErrText(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="ft-panel" data-testid="features-intervention-panel">
      <div className="label">Ablate or steer selected feature <Info term="feature_steering" /> <Info term="reconstruction_residual" /></div>
      {!canSteer && (
        <div className="ft-banner warn small" style={{ marginTop: 5 }} data-testid="features-steer-unavailable">
          Steering runs real model forwards with the fitted SAE component. It is disabled for this capture
          ({capture?.source === "synthetic" ? "synthetic fixture has no model logits" : "no feature fitted"}); capture from the loaded model to enable it.
        </div>
      )}
      <div className="ft-row" style={{ marginTop: 6 }}>
        <Seg value={mode} onChange={(v) => setMode(v as "steer" | "ablate")} label="Mode" options={[{ v: "steer", l: "steer (+strength)" }, { v: "ablate", l: "ablate (zero feature)" }]} />
        <Field label="strength (steer; 0 = zero intervention)"><input className="input" style={{ width: 88 }} data-testid="features-steer-strength" value={strength} disabled={mode === "ablate"} onChange={(e) => setStrength(e.target.value)} /></Field>
        <Field label="position scope"><select className="input" value={positionScope} onChange={(e) => setPositionScope(e.target.value as "last" | "all")}><option value="last">last prompt token</option><option value="all">all prompt tokens</option></select></Field>
        <Field label="random controls (0–4)"><input className="input" style={{ width: 78 }} data-testid="features-steer-controls" value={controls} onChange={(e) => setControls(e.target.value)} /></Field>
        <Field label="control seed"><input className="input" style={{ width: 78 }} data-testid="features-steer-seed" value={controlSeed} onChange={(e) => setControlSeed(e.target.value)} /></Field>
      </div>
      <div className="ft-grid" style={{ gridTemplateColumns: "minmax(180px, 2fr) minmax(120px, 1fr)" }}>
        <Field label="prompt (no session/cache mutation)"><input className="input" data-testid="features-steer-prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)} /></Field>
        <Field label="target token text (blank = baseline argmax)"><input className="input" data-testid="features-steer-target" value={targetText} placeholder="baseline argmax" onChange={(e) => setTargetText(e.target.value)} /></Field>
      </div>
      <div className="ft-row" style={{ marginTop: 6 }}>
        <button className="btn primary" data-testid="features-steer-run" disabled={!canSteer || busy} onClick={run}>{busy ? "Running forwards…" : `Run ${mode} on f${fid ?? "?"}`}</button>
        <span className="small faint">Retains reconstruction residual: x' = (x − x̂) + decode(h modified) at selected positions. Zero steer strength must reproduce clean logits.</span>
      </div>
      {iv && (
        <div style={{ marginTop: 8 }} data-testid="features-intervention-result">
          <div className={`ft-banner ${iv.zero_intervention?.verified ? "ok" : "warn"}`} data-testid="features-zero-intervention">
            <b>Zero-intervention parity:</b> identity hook vs clean logits max |Δ| <b>{num(iv.zero_intervention?.identity_matches_clean_logits?.max_abs_diff, 8)}</b> ·
            bit exact <b>{String(iv.zero_intervention?.identity_matches_clean_logits?.bit_exact)}</b> ·
            verified <b>{String(iv.zero_intervention?.verified)}</b>
            {iv.zero_intervention?.steered_zero_strength_exact_identity ? " · steer strength 0 returned x unchanged" : ""}
          </div>
          <div className="ft-stat-grid">
            <Stat label="target token" value={<span className="mono">{String(iv.target?.text ?? iv.target?.token_id)} <span className="faint">#{iv.target?.token_id}</span></span>} testid="features-steer-target-token" />
            <Stat label="target logit Δ" value={num(iv.change?.target_logit_delta, 6)} testid="features-steer-logit-delta" />
            <Stat label="target prob Δ" value={num(iv.change?.target_prob_delta, 6)} />
            <Stat label="KL divergence" value={num(iv.change?.kl_divergence, 6)} />
            <Stat label="total variation" value={num(iv.change?.total_variation, 6)} />
            <Stat label="max |Δ logit|" value={num(iv.change?.max_abs_logit_diff, 6)} />
            <Stat label="feature activation (mean selected)" value={num(iv.residual?.feature_activation_mean, 5)} />
            <Stat label="relative SAE residual" value={num(iv.residual?.relative_residual, 5)} title="||x − x̂||² / ||x||² on selected positions; retained by the intervention" />
            <Stat label="residual norm / x norm" value={`${num(iv.residual?.residual_norm, 4)} / ${num(iv.residual?.activation_norm, 4)}`} />
            <Stat label="applied Δ L2 norm" value={num(iv.applied_delta?.l2_norm, 5)} />
          </div>
          <div className="ft-small faint" style={{ marginTop: 4 }}>
            {iv.formula}. Controls use same prompt/site/basis and seeded local generator; residual &amp; deltas are derived from real Python/PyTorch tensors.
            {iv.hypothesis?.text ? <> Current feature label remains a <b>user hypothesis (unverified)</b>: “{iv.hypothesis.text}”.</> : null}
          </div>
          <div className="ft-grid2" style={{ marginTop: 6 }}>
            <div>
              <div className="label">Top changed next tokens (derived)</div>
              <div className="ft-table-wrap">
                <table className="t small" data-testid="features-top-movers">
                  <thead><tr><th>token</th><th style={{ textAlign: "right" }}>Δ logit</th><th style={{ textAlign: "right" }}>prob base</th><th style={{ textAlign: "right" }}>prob steered</th></tr></thead>
                  <tbody>
                    {(iv.top_movers || []).map((m: AnyRec) => (
                      <tr key={m.token_id}><td className="mono">{short(m.text, 16)} <span className="faint">#{m.token_id}</span></td><td className="num" style={{ textAlign: "right" }}>{num(m.delta_logit, 5)}</td><td className="num" style={{ textAlign: "right" }}>{num(m.baseline_prob, 4)}</td><td className="num" style={{ textAlign: "right" }}>{num(m.steered_prob, 4)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
            <div>
              <div className="label">Random controls (same prompt / same strength / same norm)</div>
              <div className="ft-table-wrap">
                <table className="t small" data-testid="features-controls">
                  <thead><tr><th>control kind</th><th>id</th><th style={{ textAlign: "right" }}>target logit Δ</th><th style={{ textAlign: "right" }}>|Δ|</th><th style={{ textAlign: "right" }}>KL</th></tr></thead>
                  <tbody>
                    <tr><td><b>selected</b></td><td>f{iv.feature_id}</td><td className="num" style={{ textAlign: "right" }}>{num(iv.change?.target_logit_delta, 5)}</td><td className="num" style={{ textAlign: "right" }}>{num(Math.abs(Number(iv.change?.target_logit_delta ?? 0)), 5)}</td><td className="num" style={{ textAlign: "right" }}>{num(iv.change?.kl_divergence, 5)}</td></tr>
                    {(iv.controls?.random_feature_controls || []).map((c: AnyRec, i: number) => (
                      <tr key={`rf-${c.feature_id}-${i}`}><td>random feature</td><td>f{c.feature_id}</td><td className="num" style={{ textAlign: "right" }}>{num(c.target_logit_delta, 5)}</td><td className="num" style={{ textAlign: "right" }}>{num(c.target_logit_abs_delta, 5)}</td><td className="num" style={{ textAlign: "right" }}>{num(c.kl_divergence, 5)}</td></tr>
                    ))}
                    {(iv.controls?.random_direction_controls || []).map((c: AnyRec, i: number) => (
                      <tr key={`rd-${c.control_index}-${i}`}><td>random direction</td><td>#{c.control_index}</td><td className="num" style={{ textAlign: "right" }}>{num(c.target_logit_delta, 5)}</td><td className="num" style={{ textAlign: "right" }}>{num(c.target_logit_abs_delta, 5)}</td><td className="num" style={{ textAlign: "right" }}>{num(c.kl_divergence, 5)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="ft-small faint" style={{ marginTop: 4 }}>
                Random feature mean |Δ| {num(iv.controls?.summary?.random_feature?.mean_abs, 5)} · random direction mean |Δ| {num(iv.controls?.summary?.random_direction?.mean_abs, 5)} ·
                selected exceeds control mean: feature <b>{String(iv.controls?.summary?.selected_exceeds_random_feature_mean_abs)}</b>, direction <b>{String(iv.controls?.summary?.selected_exceeds_random_direction_mean_abs)}</b>.
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export function FeaturesWorkbench({ compact = false }: { compact?: boolean }) {
  const theme = useLab((s) => s.theme);
  const [data, setData] = useState<AnyRec | null>(null);
  const [defs, setDefs] = useState<AnyRec | null>(null);
  const [datasets, setDatasets] = useState<AnyRec[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  // capture inputs
  const [source, setSource] = useState<"synthetic" | "model">("synthetic");
  const [datasetPick, setDatasetPick] = useState("");
  const [site, setSite] = useState("resid_post");
  const [layer, setLayer] = useState("0");
  const [labelRule, setLabelRule] = useState("token_has_space");
  const [splitTrain, setSplitTrain] = useState(true);
  const [splitVal, setSplitVal] = useState(true);
  const [splitTest, setSplitTest] = useState(true);
  const [maxRows, setMaxRows] = useState("8");
  const [maxTokensRow, setMaxTokensRow] = useState("16");
  const [maxSamples, setMaxSamples] = useState("256");
  const [synDim, setSynDim] = useState("32");
  const [synStrength, setSynStrength] = useState("2");
  const [synNoise, setSynNoise] = useState("1");
  const [synSeed, setSynSeed] = useState("7");
  const [synTrain, setSynTrain] = useState("96");
  const [synVal, setSynVal] = useState("32");
  const [synTest, setSynTest] = useState("32");

  // fit inputs
  const [width, setWidth] = useState("8");
  const [sparsity, setSparsity] = useState("0.05");
  const [fitSeed, setFitSeed] = useState("0");
  const [steps, setSteps] = useState("120");
  const [lr, setLr] = useState("0.01");
  const [probeSteps, setProbeSteps] = useState("200");
  const [probeLr, setProbeLr] = useState("0.1");
  const [probeL2, setProbeL2] = useState("0.0001");

  const [coordsMode, setCoordsMode] = useState<"decoder" | "encoder">("decoder");

  const refreshDatasets = useCallback(async () => {
    try {
      const c = await featuresApi.corpusState();
      const ds = Array.isArray(c?.datasets) ? c.datasets : [];
      setDatasets(ds);
      setDatasetPick((prev) => (prev && ds.some((d: AnyRec) => d.id === prev) ? prev : (ds[0]?.id || "")));
    } catch {
      setDatasets([]);
    }
  }, []);

  const refreshState = useCallback(async () => {
    const s = await featuresApi.state();
    setData(s);
    return s;
  }, []);

  useEffect(() => {
    refreshState().catch((e) => setError(featuresErrText(e)));
    featuresApi.definitions().then(setDefs).catch((e) => setError(featuresErrText(e)));
    void refreshDatasets();
  }, [refreshState, refreshDatasets]);

  const run = async (name: string, fn: () => Promise<void>) => {
    setBusy(name);
    setError(null);
    setNotice(null);
    try {
      await fn();
    } catch (e: any) {
      setError(featuresErrText(e));
    } finally {
      setBusy(null);
    }
  };

  const basisId = data?.basis?.id || "";
  const capture = data?.capture || null;
  const basis = data?.basis || null;
  const features: AnyRec[] = basis?.features || [];

  const selectFeature = useCallback(async (fid: number) => {
    if (!basisId) return;
    try {
      const d = await featuresApi.select(basisId, fid);
      setData(d);
      setError(null);
    } catch (e: any) {
      setError(featuresErrText(e));
    }
  }, [basisId]);

  const featureItems = useMemo(() => features.map((f) => ({ id: `f${f.feature_id}` })), [features]);
  const selectedDetailId = data?.selected_feature ? `f${data.selected_feature.feature_id}` : null;
  const scopeKey = `${basisId}|${basis?.fingerprint || ""}|${coordsMode}|${data?.capture?.id || ""}`;
  const onPrimaryChange = useCallback((id: string | null) => {
    if (!id) return;
    const m = /^f(\d+)$/.exec(id);
    if (!m) return;
    void selectFeature(Number(m[1]));
  }, [selectFeature]);
  const sel = useViewportSelection({
    scopeKey, items: featureItems, externalPrimaryId: selectedDetailId, onPrimaryChange,
  });

  const viewportScope = useMemo<ViewportScope | null>(() => (
    data?.basis ? {
      revision: Number(data.model_revision ?? 0),
      run_id: String(data.basis.id),
      branch: 0,
      sequence: String(data.capture?.id ?? ""),
      model_version: Number(data.model?.model_version ?? 0) || 0,
      graph_plan: [],
    } : null
  ), [data?.basis?.id, data?.model_revision, data?.capture?.id, data?.model?.model_version]);

  const doCapture = () => run("capture", async () => {
    let body: AnyRec;
    if (source === "synthetic") {
      body = {
        source: "synthetic", dim: intOf(synDim, 32), strength: floatOf(synStrength, 2),
        noise: floatOf(synNoise, 1), seed: intOf(synSeed, 7),
        n_train: intOf(synTrain, 96), n_validation: intOf(synVal, 32), n_test: intOf(synTest, 32),
      };
    } else {
      const splits: string[] = [];
      if (splitTrain) splits.push("train");
      if (splitVal) splits.push("validation");
      if (splitTest) splits.push("test");
      if (!datasetPick) throw new Error("choose a corpus dataset first (create/import + split in Data, or click Create tiny-docs dataset)");
      if (!splits.length) throw new Error("select at least one split");
      body = {
        source: "model", dataset_id: datasetPick, site, layer: intOf(layer, 0), label_rule: labelRule,
        splits, max_rows_per_split: intOf(maxRows, 8), max_tokens_per_row: intOf(maxTokensRow, 16),
        max_samples: intOf(maxSamples, 256),
      };
    }
    const d = await featuresApi.capture(body);
    setData(d);
    setNotice(`Capture ${d.capture?.id} collected: ${d.capture?.sample_count} bounded samples (${d.capture?.source}, ${d.capture?.site_id}, dim ${d.capture?.dim}).`);
  });

  const doFit = () => run("fit", async () => {
    const body: AnyRec = {
      width: intOf(width, 8), sparsity: floatOf(sparsity, 0.05), seed: intOf(fitSeed, 0),
      steps: intOf(steps, 120), lr: floatOf(lr, 0.01),
      probe_steps: intOf(probeSteps, 200), probe_lr: floatOf(probeLr, 0.1), probe_l2: floatOf(probeL2, 0.0001),
    };
    if (data?.capture?.id) body.capture_id = data.capture.id;
    const d = await featuresApi.fit(body);
    setData(d);
    setNotice(`Fitted basis ${d.basis?.id} on train split only (${d.basis?.checks?.train_sample_count} train / ${d.basis?.checks?.heldout_sample_count} held-out samples); ${d.basis?.dead_feature_count} dead feature(s).`);
  });

  const createTinyDocs = () => run("tiny", async () => {
    const created = await api.post<AnyRec>("/corpus/datasets", { name: `features-tiny-docs-${Date.now() % 100000}` });
    const id = String(created.dataset_id);
    let rev = Number(created.dataset_revision ?? 1);
    const imported = await api.post<AnyRec>(`/corpus/datasets/${id}/import`, { format: "bundled", bundled_id: "tiny-docs", expected_revision: rev });
    rev = Number(imported.dataset_revision ?? rev + 1);
    await api.post<AnyRec>(`/corpus/datasets/${id}/split`, {
      seed: 2, ratios: { train: 0.5, validation: 0.25, test: 0.25 }, expected_revision: rev,
    });
    await refreshDatasets();
    setDatasetPick(id);
    setSource("model");
    setNotice(`Created split tiny-docs dataset ${id} for model activation capture.`);
  });

  const downloadExport = () => run("export", async () => {
    const payload = await featuresApi.exportPayload();
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `glassbox-v2-features-${payload?.basis?.id || payload?.capture?.id || "export"}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setNotice(`Reproducible export ${payload.export_id} · digest ${payload.export_digest} (canonical JSON, no timestamps).`);
  });

  const doReset = () => run("reset", async () => {
    const d = await featuresApi.reset();
    setData(d);
    setNotice("Reset feature capture, fitted basis, hypotheses and intervention results.");
  });

  const binding = data?.binding || {};
  const capId = capture?.id || "—";
  const basisLabel = basis?.id || "—";
  const diagnostics = capture?.diagnostics || {};
  const synTruth = capture?.synthetic_truth;

  return (
    <Card
      title="Inspect sparse features and linear probes"
      info="sparse_feature_probe"
      hint="bounded activation capture → linear probe + tiny SAE → 3D feature selection → residual-retaining steering"
    >
      <div className="ft-workbench" data-testid="features-workbench">
        <div className="ft-banner small" data-testid="features-binding">
          <div className="ft-chips">
            <Pill tone="ok">Python/PyTorch authoritative</Pill>
            <Pill tone="warn">derived/sampled labelled</Pill>
            <Pill tone="warn">user hypotheses unverified</Pill>
            <span className="faint">model revision <b>{String(data?.model_revision ?? "—")}</b> · model {String(binding.model_id || data?.model_id || "—")} · {binding.model_state || "—"}</span>
          </div>
          <div className="mono" style={{ marginTop: 4, wordBreak: "break-all" }}>
            capture <b data-testid="features-capture-id">{capId}</b> · basis <b data-testid="features-basis-id">{basisLabel}</b><br />
            capture fingerprint {short(capture?.fingerprint, 26)} · policy {short(capture?.policy_fingerprint, 22)} · sample {short(capture?.sample_fingerprint, 22)} · activation {short(capture?.activation_fingerprint, 22)} · checkpoint {short(capture?.checkpoint_fingerprint || basis?.checkpoint_fingerprint, 22)}
          </div>
          <div className="ft-small faint" style={{ marginTop: 3 }}>
            Capture and basis are bound to this workspace/model revision and fingerprints; a model swap/unload or weight/tokenizer change invalidates them. Any request naming an older basis is refused as stale_basis.
          </div>
        </div>

        <div className="ft-panel" data-testid="features-capture-panel">
          <div className="label">1 · Collect bounded activation samples at declared sites <Info term="activation_capture" /></div>
          <div className="ft-row" style={{ marginTop: 6 }}>
            <Seg value={source} onChange={(v) => setSource(v as "synthetic" | "model")} label="Capture source" options={[{ v: "synthetic", l: "synthetic fixture" }, { v: "model", l: "active model hook" }]} />
            {source === "synthetic" ? <Pill tone="warn">synthetic fixture — controlled separable direction</Pill> : <Pill tone="ok">real model activations</Pill>}
          </div>
          {source === "synthetic" ? (
            <div className="ft-grid">
              <Field label="dim"><input className="input" data-testid="features-syn-dim" value={synDim} onChange={(e) => setSynDim(e.target.value)} /></Field>
              <Field label="strength"><input className="input" data-testid="features-syn-strength" value={synStrength} onChange={(e) => setSynStrength(e.target.value)} /></Field>
              <Field label="noise"><input className="input" data-testid="features-syn-noise" value={synNoise} onChange={(e) => setSynNoise(e.target.value)} /></Field>
              <Field label="seed"><input className="input" data-testid="features-syn-seed" value={synSeed} onChange={(e) => setSynSeed(e.target.value)} /></Field>
              <Field label="n train"><input className="input" data-testid="features-syn-train" value={synTrain} onChange={(e) => setSynTrain(e.target.value)} /></Field>
              <Field label="n validation"><input className="input" data-testid="features-syn-val" value={synVal} onChange={(e) => setSynVal(e.target.value)} /></Field>
              <Field label="n test"><input className="input" data-testid="features-syn-test" value={synTest} onChange={(e) => setSynTest(e.target.value)} /></Field>
            </div>
          ) : (
            <>
              <div className="ft-grid">
                <Field label="corpus dataset (needs train/validation/test split)">
                  <select className="input" data-testid="features-dataset" value={datasetPick} onChange={(e) => setDatasetPick(e.target.value)}>
                    {datasets.length === 0 ? <option value="">no datasets — create one below</option> : null}
                    {datasets.map((d) => (
                      <option key={d.id} value={d.id}>{d.name} · rev {d.revision} · split {d.split_ready ? (d.split_stale ? "stale" : "ready") : "missing"}</option>
                    ))}
                  </select>
                </Field>
                <Field label="site">
                  <select className="input" data-testid="features-site" value={site} onChange={(e) => setSite(e.target.value)}>
                    {(defs?.sites || []).map((s: AnyRec) => <option key={s.site} value={s.site}>{s.site} ({s.kind === "global" ? "global" : `layer, width ${s.width}`})</option>)}
                  </select>
                </Field>
                <Field label="layer (global sites use -1)"><input className="input" data-testid="features-layer" value={layer} onChange={(e) => setLayer(e.target.value)} /></Field>
                <Field label="probe label rule (derived)">
                  <select className="input" data-testid="features-label-rule" value={labelRule} onChange={(e) => setLabelRule(e.target.value)}>
                    {(defs?.model_label_rules || ["token_has_space", "token_has_digit"]).map((r: string) => <option key={r} value={r}>{r}</option>)}
                  </select>
                </Field>
                <Field label="max rows per split"><input className="input" data-testid="features-max-rows" value={maxRows} onChange={(e) => setMaxRows(e.target.value)} /></Field>
                <Field label="max tokens per row"><input className="input" data-testid="features-max-tokens" value={maxTokensRow} onChange={(e) => setMaxTokensRow(e.target.value)} /></Field>
                <Field label="max samples (bounded)"><input className="input" data-testid="features-max-samples" value={maxSamples} onChange={(e) => setMaxSamples(e.target.value)} /></Field>
              </div>
              <div className="ft-row" style={{ marginTop: 6 }}>
                <Check label="train split" checked={splitTrain} onChange={setSplitTrain} />
                <Check label="validation split" checked={splitVal} onChange={setSplitVal} />
                <Check label="test split" checked={splitTest} onChange={setSplitTest} />
                <button className="btn" data-testid="features-create-tiny" disabled={!!busy} onClick={createTinyDocs}>Create tiny-docs dataset + split</button>
                <button className="btn" onClick={() => void refreshDatasets()}>Refresh datasets</button>
              </div>
              <div className="ft-small faint" style={{ marginTop: 4 }}>
                Bounded deterministic sampling: first rows by row_id per split, first token positions, total ≤ max samples; over-budget samples are trimmed round-robin across requested splits. No session, KV cache, sampler or RNG state is touched.
              </div>
            </>
          )}
          <div className="ft-row" style={{ marginTop: 8 }}>
            <button className="btn primary" data-testid="features-capture-run" disabled={!!busy || (source === "model" && !datasetPick)} onClick={doCapture}>{busy === "capture" ? "Collecting…" : "Collect bounded capture"}</button>
            {capture && <span className="small faint">last capture <b>{capture.id}</b> · {capture.sample_count} samples · dim {capture.dim} · {capture.source}</span>}
          </div>
          {capture && (
            <div style={{ marginTop: 7 }} data-testid="features-capture-summary">
              <div className="ft-chips">
                <Pill>{capture.source}</Pill>
                <Pill tone="ok">site {capture.site_id}</Pill>
                <Pill>dim {capture.dim}</Pill>
                <Pill>samples {capture.sample_count}</Pill>
                <Pill>split counts train {capture.split_counts?.train ?? 0} / val {capture.split_counts?.validation ?? 0} / test {capture.split_counts?.test ?? 0}</Pill>
                <Pill>labels 0:{capture.label_counts?.["0"] ?? 0} · 1:{capture.label_counts?.["1"] ?? 0}</Pill>
                <Pill>rule {capture.label_rule}</Pill>
                <Pill>{capture.activated_bytes} B float32 activation tensor</Pill>
                {synTruth && <Pill tone="warn">synthetic known direction fixture</Pill>}
              </div>
              <div className="ft-small faint" style={{ marginTop: 4 }}>
                {capture.label_rule_info?.description || "labels derived from capture policy"}
                {capture.source === "model" && diagnostics ? ` · rows selected ${JSON.stringify(diagnostics.rows_selected)} · rows omitted ${JSON.stringify(diagnostics.rows_omitted)} · token-truncated rows ${diagnostics.token_length_truncated_rows ?? 0} · budget-trimmed samples ${diagnostics.budget_trimmed_samples ?? 0}` : ""}
                {capture.source === "model" ? " · target labels are derived token rules, not human annotations" : ""}
              </div>
              {synTruth && (
                <div className="ft-small ft-truth" style={{ marginTop: 3 }}>
                  Synthetic fixture truth: true direction unit vector length {synTruth.true_direction?.length} (seed {synTruth.seed}, strength {synTruth.strength}, noise {synTruth.noise}). {synTruth.note}
                </div>
              )}
            </div>
          )}
        </div>

        <div className="ft-panel" data-testid="features-fit-panel">
          <div className="label">2 · Fit a simple linear probe and tiny sparse autoencoder <Info term="probe_split_discipline" /></div>
          <div className="ft-grid">
            <Field label="SAE width"><input className="input" data-testid="features-fit-width" value={width} onChange={(e) => setWidth(e.target.value)} /></Field>
            <Field label="sparsity penalty (L1)"><input className="input" data-testid="features-fit-sparsity" value={sparsity} onChange={(e) => setSparsity(e.target.value)} /></Field>
            <Field label="seed"><input className="input" data-testid="features-fit-seed" value={fitSeed} onChange={(e) => setFitSeed(e.target.value)} /></Field>
            <Field label="training steps"><input className="input" data-testid="features-fit-steps" value={steps} onChange={(e) => setSteps(e.target.value)} /></Field>
            <Field label="learning rate"><input className="input" data-testid="features-fit-lr" value={lr} onChange={(e) => setLr(e.target.value)} /></Field>
            <Field label="probe steps"><input className="input" data-testid="features-fit-probe-steps" value={probeSteps} onChange={(e) => setProbeSteps(e.target.value)} /></Field>
            <Field label="probe lr"><input className="input" data-testid="features-fit-probe-lr" value={probeLr} onChange={(e) => setProbeLr(e.target.value)} /></Field>
            <Field label="probe L2"><input className="input" data-testid="features-fit-probe-l2" value={probeL2} onChange={(e) => setProbeL2(e.target.value)} /></Field>
          </div>
          <div className="ft-row" style={{ marginTop: 8 }}>
            <button className="btn primary" data-testid="features-fit-run" disabled={!capture || !!busy} onClick={doFit}>{busy === "fit" ? "Fitting on train split…" : "Fit probe + sparse autoencoder"}</button>
            <span className="small faint">SAE loss = MSE reconstruction + sparsity × mean |latent|; probe minimizes mean BCE + L2 on train-standardized inputs. Both fit on train split only; validation/test are held out.</span>
          </div>
          {basis && (
            <div style={{ marginTop: 8 }} data-testid="features-basis-summary">
              <div className="ft-chips">
                <Pill tone="ok">basis {basis.id}</Pill>
                <Pill>width {basis.config?.width}</Pill>
                <Pill>seed {basis.config?.seed}</Pill>
                <Pill>steps {basis.config?.steps} · lr {basis.config?.lr}</Pill>
                <Pill>fit split train only</Pill>
                <Pill tone={basis.checks?.heldout_excluded_from_fit && basis.checks?.train_heldout_keys_disjoint ? "ok" : "warn"}>no validation fit: {String(basis.checks?.heldout_excluded_from_fit)} · disjoint keys: {String(basis.checks?.train_heldout_keys_disjoint)}</Pill>
                <Pill>fit sample fp {short(basis.checks?.fit_sample_fingerprint, 18)}</Pill>
              </div>
              <div className="ft-small faint" style={{ marginTop: 4 }}>
                basis fingerprint {short(basis.fingerprint, 28)} · checkpoint {short(basis.checkpoint_fingerprint, 24)} · capture {short(basis.capture_fingerprint, 24)} · weight fp {short(basis.weights_fingerprint, 24)} · projection: {basis.projection?.method}
              </div>
              {data?.capture?.source === "synthetic" && data?.intervention === null && (
                <div className="ft-small ft-truth" style={{ marginTop: 4 }}>Synthetic fixture basis: probe recovery above shuffled control is a controlled math check only, not a claim about the language model.</div>
              )}
            </div>
          )}
        </div>

        {basis && capture && <MetricsBlock basis={basis} capture={capture} />}

        {basis && (
          <div data-testid="features-basis-explorer">
            <div className="ft-panel">
              <div className="ft-row" style={{ justifyContent: "space-between", alignItems: "center" }}>
                <div className="label">3 · Select a feature in 3D and inspect it <Info term="feature_basis_3d" /></div>
                <Seg value={coordsMode} onChange={(v) => setCoordsMode(v as "decoder" | "encoder")} label="Projected vectors" options={[{ v: "decoder", l: "decoder columns" }, { v: "encoder", l: "encoder columns" }]} />
              </div>
              <FeatureBasis3D
                features={features}
                coordinates={coordsMode}
                scope={viewportScope}
                currentRevision={Number(data?.model_revision ?? 0)}
                theme={theme}
                selectedIds={sel.selectedIds}
                primaryId={sel.primaryId}
                onSelect={(id, additive) => sel.select(id, additive, "scene")}
                onClearSelection={() => sel.clear("clear")}
                height={compact ? 300 : 360}
              />
              {sel.scopeNotice && <div className="small faint" data-testid="features-scope-notice">{sel.scopeNotice}</div>}
              <div className="ft-small faint">
                Projection coordinates derived by canonicalized SVD of decoder weights; axes carry no semantic meaning. Selection is bound to basis {basis.id} ({short(basis.fingerprint, 16)}); selecting another basis clears stale selection.
              </div>
            </div>
            <FeaturePanel data={data!} basisId={basis.id} onUpdated={setData} onError={setError} onNotice={setNotice} />
            <InterventionPanel data={data!} basisId={basis.id} onUpdated={setData} onError={setError} onNotice={setNotice} />
          </div>
        )}

        <div className="ft-panel">
          <div className="label">4 · Export &amp; reset <Info term="feature_export" /></div>
          <div className="ft-row" style={{ marginTop: 6 }}>
            <button className="btn" data-testid="features-export" disabled={!!busy || (!capture && !basis)} onClick={downloadExport}>Download reproducible export (canonical JSON)</button>
            <button className="btn" data-testid="features-reset" disabled={!!busy || (!capture && !basis && !data?.intervention)} onClick={doReset}>Reset feature state</button>
            <span className="small faint">Export contains capture policy/manifest/fingerprints, full SAE &amp; probe weights, metrics, hypotheses and labels/formulas with no timestamps; identical state gives identical export_digest.</span>
          </div>
          {data?.invalidated && (
            <div className="ft-banner warn small" style={{ marginTop: 6 }} data-testid="features-invalidated">
              Previous feature state invalidated: <b>{String(data.invalidated.reason)}</b>. Captures/bases bound to a different model revision or workspace are never displayed as current.
            </div>
          )}
        </div>

        <ErrorBox error={error} />
        {notice && <div className="ft-banner ok small" data-testid="features-notice">{notice}</div>}
      </div>
    </Card>
  );
}

export default FeaturesWorkbench;
