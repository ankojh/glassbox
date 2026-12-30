import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card } from "../components/ui";
import { controlApi } from "../control";
import { refreshStatus } from "../debug/controller";

type Mode = "v1" | "control";
type AnyObj = Record<string, any>;

const STAGE_ORDER = ["bias", "repetition", "frequency", "no_repeat_ngram", "temperature", "top_k", "top_p", "min_p", "typical", "xtc"];
const STAGE_LABELS: Record<string, string> = {
  raw: "Raw logits → softmax",
  bias: "Logit bias",
  repetition: "Repetition penalty",
  frequency: "Frequency / presence",
  no_repeat_ngram: "No-repeat n-gram",
  temperature: "Temperature",
  top_k: "Top-k",
  top_p: "Top-p (nucleus)",
  min_p: "Min-p",
  typical: "Typical-p",
  xtc: "XTC",
  mirostat: "Mirostat",
  fallback: "All-filtered fallback",
};
const NUM_FIELDS = [
  "temperature", "top_k", "top_p", "min_p", "typical_p", "repetition_penalty",
  "frequency_penalty", "presence_penalty", "penalty_window", "no_repeat_ngram",
  "xtc_probability", "xtc_threshold", "mirostat_tau", "mirostat_eta", "seed",
];
const INT_FIELDS = new Set(["top_k", "penalty_window", "no_repeat_ngram", "seed"]);

let samplingCmdSeq = 0;
function newCmd(prefix: string): string {
  samplingCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${samplingCmdSeq.toString(36)}`.slice(0, 100);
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

function strictInt(raw: string): number | null {
  const s = raw.trim();
  if (!/^-?\d+$/.test(s)) return null;
  const n = Number(s);
  return Number.isSafeInteger(n) ? n : null;
}

function strictNum(raw: string): number | null {
  const s = raw.trim();
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function fmtCell(v: any, digits = 6): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "string") return v === "-inf" ? "−∞" : v === "inf" ? "+∞" : v;
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v !== "number") return String(v);
  if (Number.isNaN(v)) return "NaN";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "−∞";
  if (Object.is(v, -0)) return "-0";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function pctVal(v: any): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return fmtCell(v, 4);
  if (n === 0) return "0%";
  if (Math.abs(n) < 1e-4) return `${(n * 100).toExponential(2)}%`;
  return `${(n * 100).toFixed(Math.abs(n) < 0.01 ? 3 : 2)}%`;
}

function TokenLabel({ row }: { row: AnyObj | null | undefined }) {
  if (!row) return <span className="faint">—</span>;
  const txt = row.text ?? row.label ?? "";
  return (
    <span>
      <span className="chip-tok" title={`token id ${row.id} · piece ${row.piece ?? "—"}`}>{fmtCell(txt, 30)}</span>
      <span className="faint small"> #{row.id}</span>
      {row.special && <span className="pill warn" style={{ marginLeft: 4 }}>special</span>}
    </span>
  );
}

function Stat({ label, children, title }: { label: string; children: React.ReactNode; title?: string }) {
  return (
    <span className="pill" title={title || label}>
      <span className="faint">{label} </span>
      <b className="num">{children}</b>
    </span>
  );
}

function DraftField({ label, value, onChange, testId, width = 72 }: { label: string; value: string; onChange: (v: string) => void; testId: string; width?: number }) {
  return (
    <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
      <span className="faint">{label}</span>
      <input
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

function DraftValues({ before, after }: { before: AnyObj; after: AnyObj }) {
  const rows = [
    { label: "chosen id", b: before.chosen_id, a: after.chosen_id },
    { label: "mode", b: before.record?.mode, a: after.record?.mode },
    { label: "final mass", b: before.record?.final_mass, a: after.record?.final_mass },
    { label: "survivors", b: before.record?.final_survivors, a: after.record?.final_survivors },
    { label: "uniform draws consumed", b: (before.uniform_draws || []).length, a: (after.uniform_draws || []).length },
    { label: "next RNG digest", b: before.rng_next?.state_digest_after, a: after.rng_next?.state_digest_after },
    { label: "fallback applied", b: before.fallback?.applied, a: after.fallback?.applied },
    { label: "stop reason", b: before.outcome?.stop?.reason, a: after.outcome?.stop?.reason },
  ];
  return (
    <div className="scroll-x"><table className="t small" data-testid="sampling-preview-diff-table">
      <thead><tr><th>field</th><th>current workspace chain (before)</th><th>candidate (after)</th></tr></thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.label}>
            <td>{r.label}</td>
            <td className="num mono">{fmtCell(r.b, 10)}</td>
            <td className="num mono">{String(r.a ?? "—") === String(r.b ?? "—") ? fmtCell(r.a, 10) : <b className="warn">{fmtCell(r.a, 10)}</b>}</td>
          </tr>
        ))}
      </tbody>
    </table></div>
  );
}

function StageDetail({ stage, isFallback }: { stage: AnyObj; isFallback?: boolean }) {
  const before = stage.before || {};
  const after = stage.after || {};
  const rowsById = new Map<number, AnyObj>();
  for (const r of after.top || []) rowsById.set(Number(r.id), { ...r });
  for (const r of before.top || []) {
    const id = Number(r.id);
    const cur = rowsById.get(id) || { id };
    cur.before = r;
    rowsById.set(id, cur);
  }
  const unionRows = Array.from(rowsById.values());
  for (const r of unionRows) {
    if (r.before) continue;
    const br = (before.top || []).find((x: AnyObj) => Number(x.id) === Number(r.id));
    if (br) r.before = br;
  }
  const ordered = unionRows.sort((a, b) => {
    const pa = a.before?.p ?? 0;
    const pb = b.before?.p ?? 0;
    return pb - pa;
  });
  return (
    <div className="col" style={{ gap: 8 }} data-testid="sampling-stage-detail">
      <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
        <span className={`pill ${stage.applied ? (stage.changed ? "ok" : "") : ""}`}>status {stage.status || (stage.applied ? "applied" : "skipped")}</span>
        <span className="pill">applied {String(!!stage.applied)}</span>
        <span className="pill">changed {String(!!stage.changed)}</span>
        {stage.skip_reason && <span className="pill warn">skip reason {stage.skip_reason}</span>}
        <span className="pill">survivors {stage.survivors_before ?? before.survivor_count ?? before.alive} → {stage.survivors_after ?? after.survivor_count ?? after.alive}</span>
        <span className="pill">mass {fmtCell(stage.mass_before ?? before.mass, 8)} → {fmtCell(stage.mass_after ?? after.mass, 8)}</span>
        <span className="pill">entropy {fmtCell(before.entropy, 4)} → {fmtCell(after.entropy, 4)} bits</span>
        <span className="pill">exclusions {stage.excluded_count ?? 0}{stage.exclusions_truncated ? " (sample shown)" : ""}</span>
      </div>
      {stage.note && <div className="small faint">{stage.note}</div>}
      {stage.params && Object.keys(stage.params).length > 0 && (
        <div className="small" data-testid="sampling-stage-params">
          <b>Stage parameters:</b>{" "}
          {Object.entries(stage.params).map(([k, v]) => (
            <span key={k} className="pill" style={{ marginRight: 4 }}>
              <span className="faint">{k}=</span><span className="mono">{fmtCell(v, 8)}</span>
            </span>
          ))}
        </div>
      )}
      <div className="scroll-x" style={{ maxHeight: 230, overflow: "auto" }}>
        <table className="t small" data-testid="sampling-stage-before-after">
          <thead>
            <tr>
              <th>candidate</th>
              <th style={{ textAlign: "right" }}>before logit</th>
              <th style={{ textAlign: "right" }}>before prob</th>
              <th style={{ textAlign: "right" }}>after logit</th>
              <th style={{ textAlign: "right" }}>after prob</th>
              <th>after interval [lo, hi)</th>
            </tr>
          </thead>
          <tbody>
            {ordered.slice(0, 16).map((r: AnyObj) => {
              const b = r.before;
              const a = r.after || (after.top || []).find((x: AnyObj) => Number(x.id) === Number(r.id));
              const row = a || b || r;
              return (
                <tr key={row.id}>
                  <td><TokenLabel row={row} /></td>
                  <td className="num" style={{ textAlign: "right" }}>{fmtCell(b?.logit, 7)}</td>
                  <td className="num" style={{ textAlign: "right" }}>{fmtCell(b?.p, 8)}</td>
                  <td className="num" style={{ textAlign: "right" }}>{fmtCell(a?.logit, 7)}</td>
                  <td className="num" style={{ textAlign: "right" }}>{fmtCell(a?.p, 8)}</td>
                  <td className="num mono small">
                    {a?.cumulative_lo != null ? `[${fmtCell(a.cumulative_lo, 8)}, ${fmtCell(a.cumulative_hi, 8)})` : "—"}
                  </td>
                </tr>
              );
            })}
            {ordered.length === 0 && <tr><td colSpan={6} className="faint">No surviving or prior top candidates at this stage.</td></tr>}
          </tbody>
        </table>
      </div>
      {(stage.exclusions || []).length > 0 && (
        <div className="small" data-testid="sampling-stage-exclusions">
          <div className="dbg-subhead"><span>Exclusions</span><span className="faint">count {stage.excluded_count} · shown sample {stage.exclusions.length} with reasons</span></div>
          <div className="scroll-x" style={{ maxHeight: 130, overflow: "auto" }}>
            <table className="t small">
              <thead><tr><th>candidate</th><th>reason</th><th style={{ textAlign: "right" }}>logit before</th><th style={{ textAlign: "right" }}>prob before</th></tr></thead>
              <tbody>
                {(stage.exclusions || []).map((ex: AnyObj) => (
                  <tr key={`${ex.id}-${ex.reason}`}>
                    <td><TokenLabel row={ex} /></td>
                    <td className="mono">{ex.reason}</td>
                    <td className="num" style={{ textAlign: "right" }}>{fmtCell(ex.logit_before, 6)}</td>
                    <td className="num" style={{ textAlign: "right" }}>{fmtCell(ex.prob_before, 8)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
      {(stage.uniform_draws || []).length > 0 && (
        <div className="small" data-testid="sampling-stage-uniforms">
          <b>Uniform draw(s):</b>{" "}
          {(stage.uniform_draws || []).map((d: AnyObj, i: number) => (
            <span key={i} className="pill" style={{ marginRight: 4 }}>
              <span className="faint">{d.kind} u=</span>{fmtCell(d.u, 8)} <span className="faint">threshold=</span>{fmtCell(d.threshold, 8)} <span className="faint">triggered=</span>{String(d.triggered)}
            </span>
          ))}
        </div>
      )}
      {stage.adaptive?.kind === "mirostat" && (
        <div className="small" data-testid="sampling-stage-adaptive">
          <b>Adaptive state (mirostat):</b>{" "}
          <span className="pill">tau {fmtCell(stage.adaptive.tau, 4)}</span>
          <span className="pill">eta {fmtCell(stage.adaptive.eta, 4)}</span>
          <span className="pill">mu initial {fmtCell(stage.adaptive.mu_initial, 5)}</span>
          <span className="pill">mu stage {fmtCell(stage.adaptive.mu_stage, 5)}</span>
          <span className="pill">mu current {fmtCell(stage.adaptive.mu_current, 5)}</span>
        </div>
      )}
      {stage.seed_progress && (
        <div className="small faint" data-testid="sampling-stage-seed">
          seed {String(stage.seed_progress.seed)} · state digest {String(stage.seed_progress.state_digest || "—")} · initial digest {String(stage.seed_progress.initial_state_digest || "—")} · chain index {String(stage.seed_progress.chain_index)} / {String(stage.seed_progress.plan_length)} · uniform draws consumed {String(stage.seed_progress.uniform_draws_consumed)}
        </div>
      )}
      {isFallback && stage.params?.source && <div className="small faint">fallback source: {String(stage.params.source)}</div>}
    </div>
  );
}

function CdfBar({ record }: { record: AnyObj }) {
  const stages = Array.isArray(record?.stages) ? record.stages : [];
  const last = stages[stages.length - 1];
  const rows: AnyObj[] = last?.top || [];
  const draw = record?.draw || {};
  const chosenId = record?.chosen?.id ?? record?.chosen_id;
  const norm = Number(draw.normalizer) > 0 ? Number(draw.normalizer) : 1;
  const sampled = !draw.manual && !draw.greedy && typeof draw.u === "number";
  const chosenRow = rows.find((r) => Number(r.id) === Number(chosenId));
  const uPos = sampled ? Math.max(0, Math.min(1, Number(draw.u))) * 100 : null;
  const loPos = sampled ? Math.max(0, Math.min(1, Number(draw.lo) / norm)) * 100 : null;
  const hiPos = sampled ? Math.max(0, Math.min(1, Number(draw.hi) / norm)) * 100 : null;
  const colors = ["#4c6ef5", "#15aabf", "#37b24d", "#f59f00", "#e64980", "#7950f2", "#fd7e14", "#20c997"];
  return (
    <div className="col" style={{ gap: 4 }} data-testid="sampling-draw-bar">
      {/* The words stand outside the drawing, because it is stretched to the width of the page and would stretch them too. */}
      <div className="small" style={{ position: "relative", height: 18, fontFamily: "var(--mono)", color: "var(--text-2)" }} aria-hidden="true">
        <span style={{ position: "absolute", whiteSpace: "nowrap", ...(uPos === null ? { left: 0 } : uPos > 50 ? { right: `${100 - uPos}%` } : { left: `${uPos}%` }) }}>
          {sampled ? `u=${fmtCell(draw.u, 4)}` : draw.manual ? "manual next ID: no final uniform draw" : "greedy: no uniform draw; chosen is argmax"}
        </span>
      </div>
      <svg width="100%" height="46" viewBox="0 0 1000 46" preserveAspectRatio="none" role="img" aria-label="Final probability CDF intervals and uniform draw">
        <rect x={0} y={12} width={1000} height={22} fill="var(--surface-2)" stroke="var(--border)" />
        {rows.map((r, i) => {
          const lo = Math.max(0, Math.min(1, Number(r.cumulative_lo ?? 0) / norm));
          const hi = Math.max(0, Math.min(1, Number(r.cumulative_hi ?? 0) / norm));
          const isChosen = Number(r.id) === Number(chosenId);
          return (
            <rect
              key={`${r.id}-${i}`}
              x={lo * 1000}
              y={12}
              width={Math.max(0.4, (hi - lo) * 1000 - 0.5)}
              height={22}
              fill={isChosen ? "var(--accent)" : colors[i % colors.length]}
              opacity={isChosen ? 1 : 0.72}
            >
              <title>{`${r.text ?? ""} #${r.id} · p=${fmtCell(r.p, 8)} · [${fmtCell(r.cumulative_lo, 8)}, ${fmtCell(r.cumulative_hi, 8)})`}</title>
            </rect>
          );
        })}
        {sampled && !chosenRow && loPos != null && hiPos != null && (
          <rect x={(loPos / 100) * 1000} y={8} width={Math.max(1, ((hiPos - loPos) / 100) * 1000)} height={30} fill="none" stroke="var(--accent)" strokeWidth={2} />
        )}
        {sampled && uPos != null && (
          <line x1={uPos * 10} x2={uPos * 10} y1={2} y2={44} stroke="#e8590c" strokeWidth={3} />
        )}
      </svg>
      <span className="faint small">
        {sampled
          ? `u=${fmtCell(draw.u, 8)} · threshold=${fmtCell(draw.threshold, 8)} · chosen interval [${fmtCell(draw.lo, 8)}, ${fmtCell(draw.hi, 8)}) · rank ${fmtCell(draw.rank, 4)}/${fmtCell(draw.cdf_size, 6)} · normalizer ${fmtCell(draw.normalizer, 8)}`
          : draw.manual
            ? `manual next ID #${draw.id} · no final uniform draw consumed · fallback=${String(!!record?.fallback?.applied)}`
            : `greedy (${draw.greedy_reason || "mode_greedy"}) · chosen id ${draw.chosen_id} · no final uniform draw consumed`}
      </span>
    </div>
  );
}

function TrialsChart({ rows, other }: { rows: AnyObj[]; other: AnyObj | null }) {
  const all = [...rows, ...(other ? [other] : [])];
  const maxV = Math.max(0.0001, ...all.map((r) => Math.max(Number(r.empirical_frequency ?? 0), Number(r.theory_frequency ?? 0))));
  const W = 760;
  const H = 230;
  const padL = 44;
  const padB = 66;
  const padT = 16;
  const plotW = W - padL - 12;
  const plotH = H - padB - padT;
  const slot = plotW / Math.max(1, all.length);
  const barW = Math.min(22, Math.max(6, slot * 0.3));
  const y = (v: number) => padT + plotH * (1 - Math.max(0, Math.min(1, v / maxV)));
  return (
    <div className="scroll-x" data-testid="sampling-trials-chart">
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Empirical versus theoretical sampling frequency chart" style={{ minWidth: 520, maxHeight: 280 }}>
        <line x1={padL} y1={padT + plotH} x2={W - 8} y2={padT + plotH} stroke="var(--border-strong)" />
        <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="var(--border-strong)" />
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <g key={f}>
            <line x1={padL} y1={y(maxV * f)} x2={W - 8} y2={y(maxV * f)} stroke="var(--border)" strokeDasharray="2 3" />
            <text x={padL - 4} y={y(maxV * f) + 3} fontSize={12} textAnchor="end" fill="var(--text-3)" fontFamily="var(--mono)">{(maxV * f).toFixed(2)}</text>
          </g>
        ))}
        {all.map((r, i) => {
          const x0 = padL + slot * i + slot * 0.5;
          const ev = Number(r.empirical_frequency ?? 0);
          const tv = Number(r.theory_frequency ?? 0);
          return (
            <g key={r.id ?? "other"}>
              <rect x={x0 - barW - 1} y={y(tv)} width={barW} height={Math.max(0, padT + plotH - y(tv))} fill="#4c6ef5" opacity={0.85}>
                <title>{`theory ${fmtCell(tv, 6)}`}</title>
              </rect>
              <rect x={x0 + 1} y={y(ev)} width={barW} height={Math.max(0, padT + plotH - y(ev))} fill="#e8590c" opacity={0.85}>
                <title>{`empirical ${fmtCell(ev, 6)}`}</title>
              </rect>
              <text x={x0} y={H - padB + 14} fontSize={12} textAnchor="middle" fill="var(--text-2)" fontFamily="var(--mono)">{r.id === null ? "other" : `#${r.id}`}</text>
              <text x={x0} y={H - padB + 27} fontSize={12} textAnchor="middle" fill="var(--text-3)">{r.text === "(other tokens)" ? "" : String(r.text ?? "").slice(0, 8)}</text>
              <text x={x0} y={H - padB + 39} fontSize={12} textAnchor="middle" fill="var(--text-3)" fontFamily="var(--mono)">{(ev * 100).toFixed(1)}%</text>
            </g>
          );
        })}
        <g transform={`translate(${padL}, ${H - 14})`}>
          <rect x={0} y={-8} width={10} height={8} fill="#4c6ef5" /><text x={14} y={0} fontSize={12} fill="var(--text-2)">theoretical</text>
          <rect x={94} y={-8} width={10} height={8} fill="#e8590c" /><text x={108} y={0} fontSize={12} fill="var(--text-2)">empirical sampled</text>
        </g>
      </svg>
    </div>
  );
}

export function SamplingWorkbench({ mode, compact = false }: { mode: Mode; compact?: boolean }) {
  const labState = useLab((s) => s.state);
  const labRev = useLab((s) => s.rev);
  const snap = useLab((s) => s.debug.snapshot);
  const cap = useLab((s) => s.debug.capability);
  const ownershipLost = useLab((s) => s.debug.ownershipLost);
  const pendingMap = useLab((s) => s.debug.pending);
  const pendingBusy = useMemo(() => Object.values(pendingMap || {}).some((p: any) => p && p.status === "inflight"), [pendingMap]);

  const [inspectData, setInspectData] = useState<AnyObj | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [refreshNonce, setRefreshNonce] = useState(0);
  const reqSeqRef = useRef(0);
  const [previewData, setPreviewData] = useState<AnyObj | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const previewSeqRef = useRef(0);
  const previewAbortRef = useRef<AbortController | null>(null);
  const previewedSigRef = useRef<string>("");
  const [trialsData, setTrialsData] = useState<AnyObj | null>(null);
  const [trialsError, setTrialsError] = useState<string | null>(null);
  const [trialsLoading, setTrialsLoading] = useState(false);
  const [trialsNInput, setTrialsNInput] = useState("200");
  const trialsSeqRef = useRef(0);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [stageIdx, setStageIdx] = useState<number | null>(null);

  // Editable draft chain
  const [draftMode, setDraftMode] = useState("sample");
  const [draftFields, setDraftFields] = useState<Record<string, string>>({});
  const [draftOrder, setDraftOrder] = useState<string[]>([...STAGE_ORDER]);
  const [draftSeed, setDraftSeed] = useState("42");
  const [draftNextId, setDraftNextId] = useState("");
  const [draftIgnoreEos, setDraftIgnoreEos] = useState(false);
  const [draftStopStrings, setDraftStopStrings] = useState("");
  const serverWorkspaceRef = useRef<AnyObj | null>(null);
  const syncedWorkspaceKeyRef = useRef("");

  const syncDraft = useCallback((ws: AnyObj | null | undefined) => {
    const vc = ws?.virtual_chain;
    if (!vc) return;
    const cfg = vc.cfg || {};
    setDraftMode(String(cfg.mode ?? "sample"));
    const nf: Record<string, string> = {};
    for (const k of NUM_FIELDS) nf[k] = cfg[k] == null ? "" : String(cfg[k]);
    nf.seed = vc.seed == null ? "" : String(vc.seed);
    setDraftFields(nf);
    setDraftSeed(vc.seed == null ? "" : String(vc.seed));
    setDraftOrder(Array.isArray(vc.order) ? vc.order.map((x: any) => String(x)) : [...STAGE_ORDER]);
    setDraftNextId(vc.next_id == null ? "" : String(vc.next_id));
    setDraftIgnoreEos(Boolean(cfg.ignore_eos));
    setDraftStopStrings(Array.isArray(cfg.stop_strings) ? cfg.stop_strings.join(" | ") : "");
  }, []);

  const controlReady = mode !== "control" || (!!snap && !!cap && !ownershipLost);
  const controlPausedReady = controlReady && !!snap && (snap.state === "ready" || snap.state === "paused") && !snap.closed;
  const steppingHeld = mode === "control" && !!snap && (pendingBusy || snap.state === "running" || snap.state === "pause_requested");

  const [liveNotice, setLiveNotice] = useState<string | null>(null);
  const [liveError, setLiveError] = useState<string | null>(null);
  const activeWorkspace = inspectData?.workspace ?? (mode === "control" ? snap?.sampling ?? null : null) ?? null;
  const liveState: AnyObj | null = (snap as any)?.sampling_live ?? null;
  const liveBoundary: AnyObj | null = liveState?.boundary ?? null;
  const liveApplied: AnyObj | null = liveState?.last_applied ?? null;
  const liveRestorable = !!liveState?.restorable;
  const workspaceRev = Number(activeWorkspace?.revision ?? inspectData?.workspace_revision ?? 0);
  const liveSessionRev = Number(labState?.revision ?? 0);
  const sessionRev = mode === "v1" ? liveSessionRev : Number(snap?.session_revision ?? inspectData?.bind?.session_revision ?? liveSessionRev);
  const snapKey = mode === "control" && snap ? `${snap.control_id}:${snap.revision}:${snap.cursor}:${snap.state}:${snap.session_revision ?? ""}` : "";
  const workRev = mode === "control" ? `${snapKey}:${workspaceRev}` : `${labRev}:${Number(labState?.revision ?? 0)}:${Number(labState?.cache?.slots ?? 0)}:${workspaceRev}`;

  const inspectWorkspaceRev = Number(inspectData?.workspace_revision ?? inspectData?.workspace?.revision ?? 0);
  const staleInspect =
    !!inspectData &&
    (mode === "v1"
      ? Number(inspectData?.bind?.session_revision ?? inspectData?.session_revision) !== liveSessionRev || inspectWorkspaceRev !== workspaceRev
      : Number(inspectData?.control?.revision ?? inspectData?.revision ?? snap?.revision ?? -1) !== Number(snap?.revision ?? -1) ||
        (inspectData?.control?.cursor != null && snap?.cursor != null && String(inspectData.control.cursor) !== String(snap.cursor)) ||
        (inspectData?.cursor != null && snap?.cursor != null && String(inspectData.cursor) !== String(snap.cursor)) ||
        inspectWorkspaceRev !== workspaceRev) ||
    steppingHeld ||
    busy;
  const stalePreview =
    !!previewData &&
    ((mode === "control" &&
      (Number(previewData.revision ?? snap?.revision ?? -1) !== Number(snap?.revision ?? -1) ||
        (previewData.cursor != null && snap?.cursor != null && String(previewData.cursor) !== String(snap.cursor)) ||
        Number(previewData.workspace_revision ?? previewData.workspace?.revision ?? 0) !== workspaceRev ||
        steppingHeld ||
        busy)) ||
      (mode === "v1" && Number(previewData.session_revision ?? liveSessionRev) !== liveSessionRev && false));

  // Reset server workspace cache when control/workspace changes; sync draft only when workspace identity changes.
  useEffect(() => {
    const ws = inspectData?.workspace;
    if (!ws) return;
    const key = `${ws.workspace_id}:${ws.revision}:${mode === "control" ? `${snap?.control_id ?? ""}` : labRev}`;
    if (syncedWorkspaceKeyRef.current !== key) {
      syncedWorkspaceKeyRef.current = key;
      serverWorkspaceRef.current = ws;
      syncDraft(ws);
      previewedSigRef.current = "";
      setPreviewData(null);
      setPreviewError(null);
      setStageIdx(null);
    } else {
      serverWorkspaceRef.current = ws;
    }
  }, [inspectData?.workspace, snap?.control_id, snap?.revision, snap?.cursor, labRev, mode, syncDraft]);

  // Clear candidate preview/trials when the paused control or workspace revision changes.
  const lastWorkRev = useRef("");
  useEffect(() => {
    if (lastWorkRev.current && lastWorkRev.current !== workRev) {
      setPreviewData(null);
      setPreviewError(null);
      previewedSigRef.current = "";
      setTrialsData(null);
      setTrialsError(null);
    }
    lastWorkRev.current = workRev;
  }, [workRev]);

  // Authoritative inspect with abort and binding guard.
  useEffect(() => {
    if (mode === "control" && !snap) {
      setInspectData(null);
      setInspectError("No live control yet: start a control in Debug and pause to inspect sampling.");
      setLoading(false);
      return;
    }
    if (mode === "control" && !controlReady) {
      setInspectData(null);
      setInspectError("Control capability unavailable.");
      setLoading(false);
      return;
    }
    if (mode === "control" && steppingHeld) {
      setLoading(false);
      return;
    }
    if (mode === "control" && !controlPausedReady) {
      setInspectData(null);
      setInspectError(
        snap?.closed
          ? "Control is closed; start a new control to inspect sampling."
          : `Control is ${snap?.state}; pause to inspect sampling and isolated chain edits.`,
      );
      setLoading(false);
      return;
    }
    if (busy) {
      setLoading(false);
      return;
    }
    let cancelled = false;
    let ctrl: AbortController | null = null;
    const seq = ++reqSeqRef.current;
    setLoading(true);
    setInspectError(null);
    const timer = window.setTimeout(async () => {
      ctrl = new AbortController();
      try {
        let body: AnyObj;
        if (mode === "v1") {
          body = await api.post<AnyObj>("/sampling/inspect", {}, { signal: ctrl.signal });
        } else {
          body = await controlApi.samplingPreview({
            control_id: snap!.control_id,
            owner_capability: cap!,
            command_id: newCmd("sampling-inspect"),
            expected_revision: snap!.revision,
            cursor: snap!.cursor,
            op: "inspect",
            params: { top_n: 12 },
          }, { signal: ctrl.signal });
        }
        if (cancelled || ctrl.signal.aborted || seq !== reqSeqRef.current) return;
        if (mode === "control") {
          if (body.control_id && body.control_id !== snap!.control_id) return;
          if (body.revision != null && Number(body.revision) !== Number(snap!.revision)) return;
          if (body.cursor != null && String(body.cursor) !== String(snap!.cursor)) return;
        } else {
          const curRev = Number(useLab.getState().state?.revision ?? NaN);
          if (body.session_revision != null && Number.isFinite(curRev) && Number(body.session_revision) !== curRev) return;
        }
        if (body.ok === false) return;
        setInspectData(body);
      } catch (e: any) {
        if (cancelled || ctrl?.signal.aborted || isAbortError(e) || seq !== reqSeqRef.current) return;
        if (mode === "control" && isTransientControlRace(e)) return;
        setInspectError(errText(e));
      } finally {
        if (!cancelled && seq === reqSeqRef.current) setLoading(false);
      }
    }, mode === "v1" ? 80 : 60);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ctrl?.abort();
    };
  }, [mode, workRev, refreshNonce, controlReady, controlPausedReady, steppingHeld, busy, cap, snap?.control_id, snap?.revision, snap?.cursor, snap?.state]);

  const buildDraft = useCallback((): { params?: AnyObj; sig: string; error?: string } => {
    const base = serverWorkspaceRef.current?.virtual_chain;
    const baseCfg = base?.cfg || {};
    const patch: AnyObj = {};
    for (const field of NUM_FIELDS) {
      if (field === "seed") continue;
      const raw = String(draftFields[field] ?? "").trim();
      let val: number | null;
      if (INT_FIELDS.has(field)) {
        val = strictInt(raw);
        if (val == null) return { sig: "", error: `${field} must be an integer` };
      } else {
        val = strictNum(raw);
        if (val == null) return { sig: "", error: `${field} must be a finite number` };
      }
      if (Number(baseCfg[field]) !== Number(val)) patch[field] = val;
    }
    const seedRaw = draftSeed.trim();
    let seedVal: number | null = null;
    const baseSeed = base?.seed;
    if (!seedRaw) {
      if (baseSeed != null) return { sig: "", error: "seed must be an integer (set a seed to keep previews reproducible)" };
    } else {
      seedVal = strictInt(seedRaw);
      if (seedVal == null) return { sig: "", error: "seed must be an integer" };
    }
    const seedChanged = baseSeed == null ? seedVal != null : (seedVal == null || Number(baseSeed) !== seedVal);
    const nextRaw = draftNextId.trim();
    let nextVal: number | null = null;
    if (nextRaw) {
      nextVal = strictInt(nextRaw);
      if (nextVal == null || nextVal < 0) return { sig: "", error: "next ID must be a non-negative integer token id, or blank to sample" };
    }
    const baseMode = String(baseCfg.mode ?? "sample");
    const baseIgnore = Boolean(baseCfg.ignore_eos);
    const baseStops: string[] = Array.isArray(baseCfg.stop_strings) ? baseCfg.stop_strings : [];
    const stopVals = draftStopStrings.split("|").map((x) => x.trim()).filter(Boolean);
    const orderSame = draftOrder.length === (base?.order || []).length && draftOrder.every((x, i) => x === base.order[i]);
    if (!orderSame && draftOrder.length === 0) return { sig: "", error: "sampler order must contain at least one stage" };
    const params: AnyObj = {};
    if (Object.keys(patch).length) params.patch = patch;
    if (!orderSame) params.order = draftOrder;
    if (seedChanged) params.seed = seedVal;
    if (base?.next_id !== nextVal) params.next_id = nextVal;
    const extraPatch: AnyObj = {};
    if (draftMode !== baseMode) extraPatch.mode = draftMode;
    if (draftIgnoreEos !== baseIgnore) extraPatch.ignore_eos = draftIgnoreEos;
    if (JSON.stringify(stopVals) !== JSON.stringify(baseStops)) extraPatch.stop_strings = stopVals;
    if (Object.keys(extraPatch).length) {
      params.patch = { ...(params.patch || {}), ...extraPatch };
    }
    const sig = JSON.stringify(params);
    if (Object.keys(params).length === 0) return { sig, error: "No changes from the current workspace chain. Edit a parameter, order, seed or next ID first." };
    return { params, sig };
  }, [draftFields, draftSeed, draftNextId, draftMode, draftOrder, draftIgnoreEos, draftStopStrings]);

  const draftInfo = useMemo(() => buildDraft(), [buildDraft]);

  useEffect(() => {
    if (previewData && previewedSigRef.current && draftInfo.sig !== previewedSigRef.current) {
      setPreviewData(null);
      setPreviewError(null);
    }
  }, [draftInfo.sig, previewData]);

  const previewEdit = useCallback(async () => {
    if (mode === "control" && !controlPausedReady) {
      setPreviewError("Pause the control before previewing sampling edits.");
      return;
    }
    if (mode === "control" && steppingHeld) {
      setPreviewError("Stepping in progress: previews are held until the pass settles.");
      return;
    }
    if (busy || previewLoading) return;
    if (draftInfo.error || !draftInfo.params) {
      setPreviewError(draftInfo.error || "invalid draft");
      return;
    }
    previewAbortRef.current?.abort();
    const ctrl = new AbortController();
    previewAbortRef.current = ctrl;
    const seq = ++previewSeqRef.current;
    setPreviewLoading(true);
    setPreviewError(null);
    const wsRev = Number(serverWorkspaceRef.current?.revision ?? 0);
    try {
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/sampling/workspace/preview", {
          op: "preview_edit",
          params: draftInfo.params,
          expected_revision: wsRev,
          expected_session_revision: Number(useLab.getState().state?.revision ?? NaN),
        }, { signal: ctrl.signal });
      } else {
        body = await controlApi.samplingPreview({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd("sampling-preview"),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op: "preview_edit",
          params: draftInfo.params,
        }, { signal: ctrl.signal });
      }
      if (seq !== previewSeqRef.current || ctrl.signal.aborted) return;
      if (body.ok === false) throw { data: body };
      if (mode === "control") {
        if (body.control_id && body.control_id !== snap!.control_id) return;
        if (Number(body.revision ?? snap!.revision) !== Number(snap!.revision)) return;
        if (body.cursor != null && String(body.cursor) !== String(snap!.cursor)) return;
        if (Number(body.workspace_revision ?? body.workspace?.revision ?? 0) !== wsRev) return;
      }
      setPreviewData(body);
      previewedSigRef.current = draftInfo.sig;
      setTrialsData(null);
    } catch (e: any) {
      if (isAbortError(e) || seq !== previewSeqRef.current) return;
      if (mode === "control" && isTransientControlRace(e)) return;
      setPreviewError(errText(e));
    } finally {
      if (seq === previewSeqRef.current) setPreviewLoading(false);
    }
  }, [mode, controlPausedReady, steppingHeld, busy, previewLoading, draftInfo, snap?.control_id, snap?.revision, snap?.cursor, cap]);

  const runCommand = useCallback(async (op: "edit" | "undo" | "reset") => {
    if (mode === "control" && !controlPausedReady) {
      setError("Pause the control before running sampling workspace commands.");
      return;
    }
    if (busy) return;
    let params: AnyObj = {};
    if (op === "edit") {
      if (!previewData || stalePreview) {
        setError("Preview the candidate edit before applying it to the isolated workspace.");
        return;
      }
      if (draftInfo.error || !draftInfo.params || draftInfo.sig !== previewedSigRef.current) {
        setError(draftInfo.error || "Draft changed since preview; preview the candidate again before applying.");
        return;
      }
      params = draftInfo.params;
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    const wsRev = Number(serverWorkspaceRef.current?.revision ?? 0);
    try {
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/sampling/workspace/command", {
          command_id: newCmd(`sampling-${op}`),
          op,
          params,
          expected_revision: wsRev,
          expected_session_revision: Number(useLab.getState().state?.revision ?? NaN),
        });
        if (body.state) useLab.getState().setState(body.state);
        setNotice(`${op} saved in a separate copy · revision ${body.workspace_revision ?? body.workspace?.revision ?? "?"} · live session/cache/RNG untouched`);
        setPreviewData(null);
        previewedSigRef.current = "";
        setTrialsData(null);
        setRefreshNonce((n) => n + 1);
      } else {
        body = await controlApi.samplingApply({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd(`sampling-${op}`),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op,
          params,
        });
        if (body.ok === false) throw { data: body };
        const ws = body.sampling_result?.workspace ?? body.sampling ?? null;
        if (ws) {
          serverWorkspaceRef.current = ws;
          syncedWorkspaceKeyRef.current = `${ws.workspace_id}:${ws.revision}:${snap!.control_id}:${body.revision}:${body.cursor}`;
          syncDraft(ws);
        }
        await refreshStatus({ quiet: true, reason: "sampling workspace apply" });
        setNotice(`${op} committed to isolated sampling workspace · rev ${body.sampling_result?.workspace_revision ?? ws?.revision ?? "?"} · parent control/session/cache/RNG/output untouched`);
        setPreviewData(null);
        previewedSigRef.current = "";
        setTrialsData(null);
        setRefreshNonce((n) => n + 1);
      }
    } catch (e: any) {
      if (mode === "control" && isTransientControlRace(e)) {
        setError(`${errText(e)} · refresh the paused control and retry`);
      } else {
        setError(errText(e));
      }
    } finally {
      setBusy(false);
    }
  }, [mode, controlPausedReady, busy, previewData, stalePreview, draftInfo, snap?.control_id, snap?.revision, snap?.cursor, cap, syncDraft]);

  const runApplyNext = useCallback(async () => {
    if (mode !== "control") {
      setLiveError("Live paused-control apply is available only for a live debug control.");
      return;
    }
    if (!controlPausedReady) {
      setLiveError("Pause the control before applying an edited chain to the next uncommitted decision.");
      return;
    }
    if (busy) return;
    if (draftInfo.error || !draftInfo.params) {
      setLiveError(draftInfo.error || "invalid draft");
      return;
    }
    if (liveBoundary && !liveBoundary.safe) {
      setLiveError(String(liveBoundary.message || "Current stage is not a safe pre-sampling boundary."));
      return;
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    setLiveError(null);
    setLiveNotice(null);
    try {
      const body = await controlApi.samplingApplyNext({
        control_id: snap!.control_id,
        owner_capability: cap!,
        command_id: newCmd("sampling-live"),
        expected_revision: snap!.revision,
        cursor: snap!.cursor,
        params: draftInfo.params,
      });
      if ((body as AnyObj).ok === false) throw { data: body };
      await refreshStatus({ quiet: true, reason: "sampling live next decision apply" });
      const info = body.sampling_apply_next?.live_apply || {};
      const resetNote = info.sample_chain_restarted
        ? " Uncommitted cloned-RNG sampler stages were reset so the edited chain runs before draw."
        : "";
      setLiveNotice(
        `Live paused control updated for the next uncommitted decision · edit event ${info.event_index ?? "?"} · checkpoint ${info.checkpoint_id ?? "?"} · live RNG consumed: false · token appended: false · basis matches isolated preview: ${String(!!info.basis_matches_isolated_preview)}.${resetNote} Step or Run to continue with the edited chain. Isolated workspace revision stayed ${String(body.sampling_apply_next?.workspace_revision_unchanged ?? workspaceRev)}.`,
      );
      previewedSigRef.current = "";
      setPreviewData(null);
      setPreviewError(null);
      setTrialsData(null);
      setRefreshNonce((n) => n + 1);
    } catch (e: any) {
      if (isTransientControlRace(e)) {
        setLiveError(`${errText(e)} · refresh the paused control and retry`);
      } else {
        setLiveError(errText(e));
      }
    } finally {
      setBusy(false);
    }
  }, [mode, controlPausedReady, busy, draftInfo, liveBoundary, snap?.control_id, snap?.revision, snap?.cursor, cap, workspaceRev]);

  const runRestoreLive = useCallback(async () => {
    if (mode !== "control") return;
    if (!controlPausedReady) {
      setLiveError("Pause the control before restoring the pre-edit live chain.");
      return;
    }
    if (busy) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    setLiveError(null);
    setLiveNotice(null);
    try {
      const body = await controlApi.samplingRestoreLive({
        control_id: snap!.control_id,
        owner_capability: cap!,
        command_id: newCmd("sampling-restore-live"),
        expected_revision: snap!.revision,
        cursor: snap!.cursor,
        params: {},
      });
      if ((body as AnyObj).ok === false) throw { data: body };
      await refreshStatus({ quiet: true, reason: "sampling restore pre-edit live chain" });
      const rev = body.sampling_restore_live?.reverted || {};
      setLiveNotice(
        `Restored the pre-edit live sampling chain · restore event ${rev.restored_event_index ?? "?"} · checkpoint ${rev.restored_checkpoint_id ?? "?"} · no RNG consumed, no token appended.${rev.sample_chain_progress_reset ? " An active uncommitted sampler chain will rerun from its pre-sampling start with the original chain." : ""}`,
      );
      previewedSigRef.current = "";
      setPreviewData(null);
      setPreviewError(null);
      setTrialsData(null);
      setRefreshNonce((n) => n + 1);
    } catch (e: any) {
      if (isTransientControlRace(e)) {
        setLiveError(`${errText(e)} · refresh the paused control and retry`);
      } else {
        setLiveError(errText(e));
      }
    } finally {
      setBusy(false);
    }
  }, [mode, controlPausedReady, busy, snap?.control_id, snap?.revision, snap?.cursor, cap]);

  const runTrials = useCallback(async () => {
    if (mode === "control" && !controlPausedReady) {
      setTrialsError("Pause the control before running bounded trials.");
      return;
    }
    if (mode === "control" && steppingHeld) {
      setTrialsError("Stepping in progress: trials are held until the pass settles.");
      return;
    }
    if (busy || trialsLoading) return;
    const n = strictInt(trialsNInput);
    if (n == null || n < 1 || n > 4000) {
      setTrialsError("trials must be an integer between 1 and 4000");
      return;
    }
    const seq = ++trialsSeqRef.current;
    setTrialsLoading(true);
    setTrialsError(null);
    const wsRev = Number(serverWorkspaceRef.current?.revision ?? 0);
    try {
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/sampling/workspace/preview", {
          op: "trials",
          params: { trials: n, top_n: 8 },
          expected_revision: wsRev,
          expected_session_revision: Number(useLab.getState().state?.revision ?? NaN),
        });
      } else {
        body = await controlApi.samplingPreview({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd("sampling-trials"),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op: "trials",
          params: { trials: n, top_n: 8 },
        });
      }
      if (seq !== trialsSeqRef.current) return;
      if (body.ok === false) throw { data: body };
      if (mode === "control") {
        if (Number(body.revision ?? snap!.revision) !== Number(snap!.revision)) return;
        if (body.cursor != null && String(body.cursor) !== String(snap!.cursor)) return;
        if (Number(body.workspace_revision ?? body.workspace?.revision ?? 0) !== wsRev) return;
      }
      setTrialsData(body);
    } catch (e: any) {
      if (seq !== trialsSeqRef.current) return;
      if (mode === "control" && isTransientControlRace(e)) return;
      setTrialsError(errText(e));
    } finally {
      if (seq === trialsSeqRef.current) setTrialsLoading(false);
    }
  }, [mode, controlPausedReady, steppingHeld, busy, trialsLoading, trialsNInput, snap?.control_id, snap?.revision, snap?.cursor, cap]);

  const moveOrder = (i: number, d: number) => {
    const next = [...draftOrder];
    const j = i + d;
    if (j < 0 || j >= next.length) return;
    [next[i], next[j]] = [next[j], next[i]];
    setDraftOrder(next);
  };
  const resetOrder = () => {
    const current = new Set(draftOrder);
    const missing = STAGE_ORDER.filter((s) => !current.has(s));
    setDraftOrder([...draftOrder, ...missing]);
  };
  const defaultOrder = () => {
    setDraftOrder([...STAGE_ORDER]);
  };

  const activeResult = previewData ? previewData.after : inspectData?.chain;
  const baselineResult = previewData ? previewData.before : null;
  const record: AnyObj = activeResult?.record || activeResult?.chain || inspectData?.chain?.record || {};
  const trace: AnyObj[] = Array.isArray(record?.stage_trace) ? record.stage_trace : [];
  const selectedIdx = stageIdx != null && trace[stageIdx] ? stageIdx : trace.length ? trace.length - 1 : -1;
  const selectedStage: AnyObj | null = selectedIdx >= 0 ? trace[selectedIdx] : null;
  const outcome: AnyObj | null = activeResult?.outcome || inspectData?.outcome || null;
  const live = activeResult?.live_rng || inspectData?.chain?.live_rng || null;
  const validation = activeResult?.validation || inspectData?.chain?.validation || null;
  const bind = inspectData?.bind || {};
  const trials = trialsData?.trials || null;
  const trialsRows: AnyObj[] = trials?.rows || [];
  const workspace = previewData?.workspace ?? inspectData?.workspace ?? activeWorkspace;

  if (mode === "control" && !snap) {
    return (
      <Card title="Sampling decisions & random draws · v2 workbench" info="sample_mode">
        <p className="faint">
          Start a run in Debug to pause at sampling, inspect every registered sampler stage and its real order,
          edit parameters/order/seed/next ID on cloned RNG state, chart bounded empirical vs theoretical frequencies, and trace
          decoded bytes to appended text and stop reason.
        </p>
      </Card>
    );
  }

  return (
    <div className="col" style={{ gap: 14 }} data-testid="sampling-workbench" data-sampling-mode={mode}>
      <Card
        title={compact ? "Sampling · every stage, CDF draw, isolated chain & bounded trials" : "Sampling decisions · stages, CDF draw, edits, trials & outcome trace"}
        info="sample_mode"
        hint={inspectData ? `bind rev ${bind.session_revision ?? "?"} · cache v${bind.cache_version ?? "?"} · ws rev ${workspaceRev}` : mode === "control" ? "control-bound isolated" : "separate copy · your session stays as it is"}
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <button type="button" className="btn sm" data-testid="sampling-refresh-btn" onClick={() => setRefreshNonce((n) => n + 1)}>Refresh</button>
            <span className="pill" data-testid="sampling-mode-pill">{mode === "control" ? "separate copy of the Debug run" : "separate copy"}</span>
            <span className="pill">sampler stage math in Python</span>
          </span>
        }
      >
        {mode === "control" && steppingHeld && (
          <div className="dbg-alert dbg-alert-info" role="status" data-testid="sampling-stepping-held">
            <span>Polling and previews are held while the control steps/runs; values stay bound to the settled revision.</span>
          </div>
        )}
        {inspectError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="sampling-inspect-error">
            <strong>Sampling inspect unavailable</strong><span>{inspectError}</span>
          </div>
        )}
        {loading && !inspectData && <span className="faint">Inspecting authoritative sampler chain on cloned RNG state…</span>}
        {inspectData && (
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="sampling-bind-row">
            <span className="pill">{snap?.revision == null ? "no Debug run" : `Debug run revision ${snap.revision}`}</span>
            <span className="pill">session rev {String(sessionRev)}</span>
            <span className="pill">workspace rev {String(workspaceRev)}</span>
            <span className="pill">logits <span className="mono">{String(inspectData.logits?.source ?? "—")}</span></span>
            <span className="pill">context {String(inspectData.logits?.context_length ?? "—")} tok · digest <span className="mono">{String(inspectData.logits?.context_digest ?? "—")}</span></span>
            {(staleInspect || stalePreview) && <span className="pill warn" data-testid="sampling-stale-pill">stale — refresh from settled revision</span>}
            {validation && (
              <span className={`pill ${validation.matches ? "ok" : "danger"}`} data-testid="sampling-validation-pill">
                validation {validation.matches ? "mass 1 + fast/stepped parity" : "CHECK FAILED"} · float64 mass err {fmtCell(validation.final?.mass_abs_error_from_one, 2)}
              </span>
            )}
            {live && (
              <span className={`pill ${live.live_rng_unchanged ? "ok" : "danger"}`} data-testid="sampling-live-rng-pill">
                live RNG unchanged: {String(live.live_rng_unchanged)} · live mu unchanged: {String(live.live_mu_unchanged)}
              </span>
            )}
            {validation?.fast_stepped_parity && (
              <span className={`pill ${validation.fast_stepped_parity.matches_chosen_id && validation.fast_stepped_parity.matches_next_rng_state ? "ok" : "danger"}`} data-testid="sampling-parity-pill">
                fast↔stepped ID {String(validation.fast_stepped_parity.matches_chosen_id)} · next RNG state {String(validation.fast_stepped_parity.matches_next_rng_state)}
              </span>
            )}
          </div>
        )}
        {inspectData && (
          <div className="small faint" style={{ marginTop: 6 }} data-testid="sampling-labels">
            {String(inspectData.labels?.chain || "")}. {String(inspectData.labels?.draw || "")}. {String(inspectData.labels?.outcome || "")}. All previews run on cloned RNG state and never append to the live output or context.
          </div>
        )}
      </Card>

      <Card
        title="Editable paused chain · parameters, ordering, seed & next ID"
        info="seed"
        hint="candidate preview on cloned RNG; Apply commits only the isolated workspace; previous chain restorable"
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <span className={`pill ${draftInfo.error ? "" : "warn"}`} data-testid="sampling-draft-state-pill">{draftInfo.error ? "draft matches workspace chain" : "draft has uncommitted edits"}</span>
            <button type="button" className="btn sm primary" data-testid="sampling-preview-btn" disabled={previewLoading || busy || staleInspect || (mode === "control" && !controlPausedReady)} onClick={() => void previewEdit()}>
              {previewLoading ? "Previewing…" : "Preview candidate on cloned RNG"}
            </button>
            <button type="button" className="btn sm" data-testid="sampling-apply-btn" disabled={busy || !previewData || stalePreview || !!draftInfo.error || (mode === "control" && !controlPausedReady)} onClick={() => void runCommand("edit")}>
              Apply preview to workspace
            </button>
            <button type="button" className="btn sm" data-testid="sampling-undo-btn" disabled={busy || !(activeWorkspace?.undo_count > 0) || (mode === "control" && !controlPausedReady)} onClick={() => void runCommand("undo")}>
              Undo workspace edit
            </button>
            <button type="button" className="btn sm" data-testid="sampling-reset-btn" disabled={busy || !activeWorkspace?.active || (mode === "control" && !controlPausedReady)} onClick={() => void runCommand("reset")}>
              Reset to live chain
            </button>
          </span>
        }
      >
        <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="faint">mode</span>
            <select className="input" style={{ height: 26, padding: "2px 5px" }} data-testid="sampling-mode-select" aria-label="Sampler mode" value={draftMode} onChange={(e) => setDraftMode(e.target.value)}>
              <option value="sample">sample</option>
              <option value="greedy">greedy</option>
              <option value="mirostat">mirostat</option>
            </select>
          </label>
          {NUM_FIELDS.filter((f) => f !== "seed").map((f) => (
            <DraftField
              key={f}
              label={f === "temperature" ? "temperature (0 = greedy)" : f}
              value={String(draftFields[f] ?? "")}
              onChange={(v) => setDraftFields((cur) => ({ ...cur, [f]: v }))}
              testId={`sampling-field-${f}`}
              width={f === "repetition_penalty" || f === "frequency_penalty" || f === "presence_penalty" ? 76 : 62}
            />
          ))}
          <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="faint">seed</span>
            <input className="input num" style={{ width: 86, padding: "3px 5px", height: 26 }} data-testid="sampling-field-seed" aria-label="seed" value={draftSeed} onChange={(e) => setDraftSeed(e.target.value)} />
          </label>
          <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="faint">next ID (manual)</span>
            <input className="input num" style={{ width: 76, padding: "3px 5px", height: 26 }} data-testid="sampling-field-next-id" aria-label="next token ID" placeholder="auto" value={draftNextId} onChange={(e) => setDraftNextId(e.target.value)} />
          </label>
          <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <input type="checkbox" data-testid="sampling-field-ignore-eos" checked={draftIgnoreEos} onChange={(e) => setDraftIgnoreEos(e.target.checked)} />
            ignore EOS
          </label>
          <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="faint">stop strings ( | separated)</span>
            <input className="input" style={{ width: 160, padding: "3px 5px", height: 26 }} data-testid="sampling-field-stop-strings" aria-label="stop strings" value={draftStopStrings} onChange={(e) => setDraftStopStrings(e.target.value)} />
          </label>
        </div>

        <div className="col" style={{ gap: 5, marginTop: 8 }}>
          <div className="row" style={{ gap: 4, flexWrap: "wrap", alignItems: "center" }}>
            <span className="small faint">Real chain order:</span>
            {draftOrder.map((name, i) => (
              <span key={name} className="pill" style={{ gap: 2, padding: "1px 4px" }} title={`${i + 1}. ${STAGE_LABELS[name] ?? name}`}>
                <button type="button" className="btn ghost sm" style={{ padding: "0 3px" }} aria-label={`Move ${name} earlier`} data-testid={`sampling-order-up-${name}`} onClick={() => moveOrder(i, -1)} disabled={i === 0}>‹</button>
                <span className="mono">{name}</span>
                <button type="button" className="btn ghost sm" style={{ padding: "0 3px" }} aria-label={`Move ${name} later`} data-testid={`sampling-order-down-${name}`} onClick={() => moveOrder(i, 1)} disabled={i === draftOrder.length - 1}>›</button>
              </span>
            ))}
            <button type="button" className="btn ghost sm" data-testid="sampling-order-reset-btn" onClick={resetOrder}>append missing stages</button>
            <button type="button" className="btn ghost sm" data-testid="sampling-order-default-btn" onClick={defaultOrder}>reset order</button>
          </div>
          <span className="small faint">
            Raw logits/probabilities are exposed first, then these stages run in this exact order; mirostat is applied as the mode stage after the order when mode=mirostat. Any registered stage not in the order is exposed as omitted. Editing seed or mirostat_tau resets the preview generator to a fresh seed state (and sets mu to 2*tau); other edits clone the current live RNG state and adaptive mu. A manual next ID consumes no final uniform draw.
          </span>
        </div>

        {previewError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="sampling-preview-error">
            <strong>Preview rejected</strong><span>{previewError}</span>
          </div>
        )}
        {notice && <div className="dbg-alert dbg-alert-info" role="status" data-testid="sampling-notice"><span>{notice}</span></div>}
        {error && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="sampling-error"><strong>Workspace command failed</strong><span>{error}</span></div>}

        {previewData && (
          <div className="col" style={{ gap: 8, marginTop: 10 }} data-testid="sampling-preview-result">
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="pill warn">candidate preview (not committed)</span>
              <span className="pill">edit <span className="mono">{String(previewData.edit?.field ?? "chain")}</span> · changes {String(previewData.edit?.change_count ?? 0)}</span>
              <span className="pill">workspace rev {String(previewData.workspace_revision ?? workspaceRev)} (unchanged until Apply)</span>
              <span className={`pill ${previewData.previous_chain_preserved ? "ok" : "danger"}`}>previous chain preserved: {String(!!previewData.previous_chain_preserved)}</span>
              <span className={`pill ${previewData.live_rng_unchanged ? "ok" : "danger"}`}>live RNG unchanged: {String(!!previewData.live_rng_unchanged)}</span>
              {stalePreview && <span className="pill warn">stale candidate — preview again</span>}
            </div>
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="sampling-preview-diff-pills">
              <span className="pill">chosen {fmtCell(previewData.diff?.before_chosen_id)} → {fmtCell(previewData.diff?.after_chosen_id)}</span>
              <span className="pill">mode {String(previewData.diff?.before_mode)} → {String(previewData.diff?.after_mode)}</span>
              <span className="pill">uniform draws {fmtCell(previewData.diff?.before_uniform_draws)} → {fmtCell(previewData.diff?.after_uniform_draws)}</span>
              <span className="pill">fallback {String(!!previewData.diff?.before_fallback)} → {String(!!previewData.diff?.after_fallback)}</span>
              <span className={`pill ${previewData.diff?.next_rng_changed ? "warn" : ""}`}>next RNG digest {String(previewData.diff?.before_next_rng_digest ?? "—")} → {String(previewData.diff?.after_next_rng_digest ?? "—")}</span>
            </div>
            {(previewData.workspace_before || previewData.workspace_after) && (
              <div className="small faint" data-testid="sampling-preview-chain-state">
                Workspace chain before: mode {String(previewData.workspace_before?.cfg?.mode)} · seed {String(previewData.workspace_before?.seed)} · next_id {String(previewData.workspace_before?.next_id)} · rng_basis {String(previewData.workspace_before?.rng_basis)} → candidate after: mode {String(previewData.workspace_after?.cfg?.mode)} · seed {String(previewData.workspace_after?.seed)} · next_id {String(previewData.workspace_after?.next_id)} · rng_basis {String(previewData.workspace_after?.rng_basis)}. Unpreviewed workspace revision stays {String(previewData.workspace_revision ?? workspaceRev)}.
              </div>
            )}
            {baselineResult && activeResult && (
              <div className="scroll-x" style={{ maxHeight: 220, overflow: "auto" }}>
                <DraftValues before={baselineResult} after={activeResult} />
              </div>
            )}
          </div>
        )}
      </Card>

      {mode === "control" && (
        <Card
          title="Live paused control · apply edited chain to the next uncommitted decision"
          info="seed"
          hint="separate from isolated workspace previews/trials · guarded by owner capability + revision + cursor · idempotent command ids"
          actions={
            <span className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <span className={`pill ${liveBoundary?.safe ? "ok" : "warn"}`} data-testid="sampling-live-boundary-pill">
                safe pre-sampling boundary: {String(!!liveBoundary?.safe)}
              </span>
              <span className="pill">stage {String(liveBoundary?.next_stage ?? snap?.run?.next_stage ?? "—")} · state {String(liveBoundary?.state ?? snap?.state ?? "—")}</span>
              <span className={`pill ${liveRestorable ? "warn" : ""}`} data-testid="sampling-live-restorable-pill">restorable: {String(liveRestorable)}</span>
            </span>
          }
        >
          <div className="col" style={{ gap: 8 }} data-testid="sampling-live-card">
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="sampling-live-boundary">
              <span className="pill">boundary kind {String(liveBoundary?.boundary_kind ?? "—")}</span>
              <span className="pill">state {String(liveBoundary?.state ?? snap?.state ?? "—")} · next stage {String(liveBoundary?.next_stage ?? snap?.run?.next_stage ?? "—")}</span>
              <span className="pill">effective manual next ID {String(liveBoundary?.effective_manual_next_id ?? "auto")}</span>
              <span className="pill">queued manual tokens {String(liveBoundary?.manual_tokens_remaining ?? 0)}</span>
              <span className="pill">history event {String(liveBoundary?.history_event_index ?? "—")}</span>
              {liveBoundary?.chain_restart && (
                <span className="pill warn" data-testid="sampling-live-chain-restart-pill">uncommitted cloned-RNG sampler stages will reset to rerun the edited chain (no RNG consumed, no token appended)</span>
              )}
              {liveBoundary?.restart_needed && <span className="pill warn">restart/rewind may be needed</span>}
            </div>
            <div className={liveBoundary?.safe ? "small faint" : "small"} data-testid="sampling-live-boundary-message" style={liveBoundary?.safe ? undefined : { borderLeft: "3px solid var(--warn, #f59f00)", paddingLeft: 8 }}>
              <b>{liveBoundary?.safe ? "Safe boundary: " : "Live apply unavailable here: "}</b>
              {String(liveBoundary?.message || "No live control boundary information yet.")}
              {liveBoundary?.reason && <span className="pill warn" style={{ marginLeft: 6 }}>reason {String(liveBoundary.reason)}</span>}
              {liveBoundary?.guidance && <span className="pill" style={{ marginLeft: 4 }}>guidance {String(liveBoundary.guidance)}</span>}
              {liveBoundary?.restart_needed && <span className="pill warn" style={{ marginLeft: 4 }}>restart or rewind needed</span>}
            </div>
            <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }} data-testid="sampling-live-actions">
              <button
                type="button"
                className="btn sm primary"
                data-testid="sampling-apply-next-btn"
                disabled={busy || !controlPausedReady || staleInspect || !liveBoundary?.safe || !!draftInfo.error || !draftInfo.params}
                title={liveBoundary?.safe ? "Install the edited candidate chain (and one-shot manual next ID) on the paused control for its next uncommitted decision; no RNG is consumed and no token is appended." : String(liveBoundary?.message || "Current stage is not a safe pre-sampling boundary.")}
                onClick={() => void runApplyNext()}
              >
                {busy ? "Applying…" : "Apply candidate to live paused control (next decision)"}
              </button>
              <button
                type="button"
                className="btn sm"
                data-testid="sampling-restore-live-btn"
                disabled={busy || !controlPausedReady || !liveRestorable}
                title={liveRestorable ? "Restore the pre-edit live sampler config/RNG/mu and manual queue; available until the control advances." : "No pre-edit live chain remains restorable; stepping/running/seeking clears this guard."}
                onClick={() => void runRestoreLive()}
              >
                Restore pre-edit live chain
              </button>
              <span className="small faint">
                Separate from isolated preview/workspace/trials. This explicit action mutates only the paused control's next uncommitted sampling decision (installing the edited config/order/seed and optional one-shot manual next ID); it never consumes RNG or appends a token. The isolated workspace revision stays unchanged. Restore is guarded until Step/Run/seek or terminal state.
              </span>
            </div>
            {liveBoundary && !liveBoundary.safe && (
              <div className="small faint" data-testid="sampling-live-unavailable-hint">
                To use the edited chain here, complete or rewind the pending stage to a safe pre-sampling boundary (compose/template/encode/pending_input, after-forward sample, or uncommitted sample stages before draw) as described above, then preview and apply. Otherwise restart or start a new control. Previews and trials remain isolated regardless.
              </div>
            )}
            {liveError && (
              <div className="dbg-alert dbg-alert-error" role="alert" data-testid="sampling-live-error">
                <strong>Live paused apply rejected</strong><span>{liveError}</span>
              </div>
            )}
            {liveNotice && (
              <div className="dbg-alert dbg-alert-info" role="status" data-testid="sampling-live-notice"><span>{liveNotice}</span></div>
            )}
            {liveApplied && (
              <div className="col" style={{ gap: 4, borderTop: "1px solid var(--border)", paddingTop: 6 }} data-testid="sampling-live-applied">
                <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  <span className="pill accent">last applied live edit</span>
                  <span className="pill">edit event {String(liveApplied.event_index ?? "—")} · checkpoint {String(liveApplied.checkpoint_id ?? "—")} (event {String(liveApplied.checkpoint_event_index ?? "—")})</span>
                  <span className="pill">command <span className="mono">{String(liveApplied.command_id ?? "—")}</span></span>
                  <span className="pill">boundary {String(liveApplied.boundary_kind ?? "—")} · stage before {String(liveApplied.boundary_stage_before ?? "—")} → next {String(liveApplied.next_stage_after ?? "—")}</span>
                  <span className="pill">effective manual next ID {String(liveApplied.effective_manual_next_id ?? "auto")}</span>
                  <span className={`pill ${liveApplied.sample_chain_restarted ? "warn" : ""}`}>sample chain restarted {String(!!liveApplied.sample_chain_restarted)} · uncommitted stages reset {String(!!liveApplied.uncommitted_sampler_stages_reset)}</span>
                  <span className={`pill ${liveRestorable ? "ok" : "warn"}`} data-testid="sampling-live-restorable-state">
                    {liveRestorable ? "pre-edit chain restorable until Step/Run/seek" : "restore guard cleared by advance/terminal state"}
                  </span>
                </div>
                <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  <span className="pill">live RNG consumed {String(!!liveApplied.live_rng_consumed)} · mu consumed {String(!!liveApplied.live_rng_consumed)} · appended {String(!!liveApplied.appended)}</span>
                  <span className="pill">context unchanged {String(!!liveApplied.context_unchanged)} · cache unchanged {String(!!liveApplied.cache_unchanged)} · output unchanged {String(!!liveApplied.output_unchanged)} · session revision unchanged {String(!!liveApplied.session_revision_unchanged)}</span>
                  <span className="pill">basis matched isolated preview {String(liveApplied.basis_matches_isolated_preview)} · preview available {String(!!liveApplied.preview_available)}</span>
                  <span className="pill">isolated workspace rev unchanged {String(liveApplied.workspace_isolated_revision_unchanged)} · workspace on-disk next id {String(liveApplied.workspace_chain_next_id ?? "auto")} · basis {String(liveApplied.workspace_rng_basis ?? "—")}</span>
                </div>
                <div className="small faint" data-testid="sampling-live-applied-detail">
                  Live before: cfg mode {String(liveApplied.live_before?.sampler_cfg?.mode)} · seed {String(liveApplied.live_before?.sampler_cfg?.seed)} · RNG {String(liveApplied.live_before?.rng_state_digest ?? "—")} · mu {fmtCell(liveApplied.live_before?.mu, 6)} · manual queue [{((liveApplied.live_before?.manual_tokens) || []).join(", ")}] @ {String(liveApplied.live_before?.manual_idx)} · next stage {String(liveApplied.live_before?.next_stage)}.
                  {" "}Live after: cfg mode {String(liveApplied.live_after?.sampler_cfg?.mode)} · seed {String(liveApplied.live_after?.sampler_cfg?.seed)} · RNG {String(liveApplied.live_after?.rng_state_digest ?? "—")} · mu {fmtCell(liveApplied.live_after?.mu, 6)} · manual queue [{((liveApplied.live_after?.manual_tokens) || []).join(", ")}] @ {String(liveApplied.live_after?.manual_idx)} · next stage {String(liveApplied.live_after?.next_stage)}.
                  {" "}Changes: {(((liveApplied.isolated_edit?.changes) || []) as AnyObj[]).map((c) => `${c.field}: ${fmtCell(c.old, 5)} → ${fmtCell(c.new, 5)}`).join(" · ") || "none"}.
                </div>
              </div>
            )}
            {!liveApplied && (
              <div className="small faint" data-testid="sampling-live-no-edit">
                No live sampling edit applied to this paused control yet. Isolated preview/workspace edits do not affect the live run; use the separate action above when you are ready for the next uncommitted decision.
              </div>
            )}
          </div>
        </Card>
      )}

      {activeResult && (
        <Card
          title="Every registered stage, real order, before/after distributions & exclusions"
          info="sample_mode"
          hint="trace includes applied and skipped stages with reasons; probabilities use float32 sampler parity"
        >
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="sampling-chain-summary">
            <span className="pill accent">chosen id {String(activeResult.chosen_id)}</span>
            <TokenLabel row={activeResult.chosen || record.chosen} />
            <span className="pill">{record.mode === "greedy" ? "greedy" : record.draw?.manual ? "manual" : record.mode === "mirostat" ? "mirostat sampled" : "sampled"}</span>
            <span className="pill">base mode {String(record.base_mode)}</span>
            <span className="pill">final alive {String(record.final_alive)} · mass {fmtCell(record.final_mass, 9)} · entropy {fmtCell(record.final_entropy, 4)} bits</span>
            <span className={`pill ${record.fallback?.applied ? "warn" : ""}`} data-testid="sampling-fallback-pill">
              fallback {String(!!record.fallback?.applied)}{record.fallback?.applied ? ` · ${record.fallback.source} (${record.fallback.reason})` : ""}
            </span>
            <span className="pill">registered stages {Array.isArray(record.registered_stages) ? record.registered_stages.length : 0}</span>
            <span className="pill">plan {Array.isArray(record.plan) ? record.plan.join(" → ") : "—"}</span>
          </div>
          {Array.isArray(record.registered_stages) && record.registered_stages.length > 0 && (
            <div className="row" style={{ gap: 4, flexWrap: "wrap", marginTop: 6 }} data-testid="sampling-registered-stages">
              <span className="small faint">Registered stages:</span>
              {record.registered_stages.map((rs: AnyObj) => (
                <span
                  key={rs.name}
                  className={`pill ${rs.scheduled ? "ok" : "warn"}`}
                  title={`${STAGE_LABELS[rs.name] ?? rs.name} · kind ${rs.kind} · in order ${String(!!rs.in_order)}${rs.order_position != null ? ` at position ${rs.order_position + 1}` : ""} · scheduled ${String(!!rs.scheduled)} · enabled hint ${String(!!rs.enabled_hint)}`}
                >
                  <span className="mono">{rs.name}</span>
                  <span className="faint"> {rs.scheduled ? (rs.in_order ? `#${Number(rs.order_position) + 1}` : "mode") : "omitted"} · {rs.enabled_hint ? "active/eligible" : "inactive/skipped"}</span>
                </span>
              ))}
            </div>
          )}
          <div className="small faint" style={{ marginTop: 4 }} data-testid="sampling-order-note">
            Configured order: {Array.isArray(record.order) ? record.order.join(" → ") : "—"} · real plan: raw → {Array.isArray(record.plan) ? record.plan.slice(1).join(" → ") : "—"} · raw logits/probabilities are recorded before every configured stage; all-filtered fallback is evaluated at draw time and recorded even when skipped. {activeResult.basis?.description ? `RNG basis: ${activeResult.basis.description}.` : ""}
          </div>
          <div className="row" style={{ gap: 4, flexWrap: "wrap", marginTop: 8 }} role="tablist" aria-label="Sampler stage trace">
            {trace.map((st, i) => (
              <button
                key={`${st.stage}-${i}`}
                type="button"
                role="tab"
                aria-selected={selectedIdx === i}
                className={`btn sm ${selectedIdx === i ? "primary" : ""}`}
                data-testid={`sampling-stage-tab-${i}`}
                onClick={() => setStageIdx(i)}
                title={`${i + 1}. ${st.stage} · ${st.status}${st.skip_reason ? ` (${st.skip_reason})` : ""}`}
              >
                {i + 1}. {st.stage} · {st.status === "applied" ? "applied" : st.status === "evaluated_no_change" ? "no change" : "skipped"}{st.skip_reason ? ` (${st.skip_reason})` : ""}
              </button>
            ))}
          </div>
          {selectedStage ? (
            <div style={{ marginTop: 8 }} role="tabpanel">
              <div className="dbg-subhead"><span>{selectedIdx + 1}. {STAGE_LABELS[selectedStage.stage] ?? selectedStage.stage}</span><span className="faint">stage <span className="mono">{selectedStage.stage}</span> · before → after logits/probabilities, survivor count, mass, entropy</span></div>
              <StageDetail stage={selectedStage} isFallback={selectedStage.stage === "fallback"} />
            </div>
          ) : <p className="faint">No stage trace available.</p>}
          {Array.isArray(record.chosen_path) && record.chosen_path.length > 0 && (
            <div className="small faint" style={{ marginTop: 8 }} data-testid="sampling-chosen-path">
              Chosen token probability through applied snapshots: {record.chosen_path.map((p: number, i: number) => `${record.stages?.[i]?.stage ?? i}: ${fmtCell(p, 7)}`).join(" · ")}
            </div>
          )}
        </Card>
      )}

      {activeResult && (
        <Card
          title="Draw decision: uniform draws, CDF interval & seed progress"
          info="probability"
          hint="sampled value is authoritative; manual and greedy consume no final uniform draw"
        >
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="sampling-draw-result">
            <span className="pill accent">chosen id {String(activeResult.chosen_id)}</span>
            <TokenLabel row={activeResult.chosen || record.chosen} />
            <span className="pill">final p {fmtCell(activeResult.draw?.chosen_prob ?? record.chosen_final_p, 9)}</span>
            <span className="pill">raw rank {fmtCell(record.raw_rank, 4)}</span>
            <span className="pill">decision {record.draw?.manual ? "manual pick" : record.draw?.greedy ? `greedy (${record.draw?.greedy_reason ?? "greedy"})` : "random CDF draw"}</span>
            {record.draw && typeof record.draw.u === "number" && (
              <span className="pill">u {fmtCell(record.draw.u, 9)} · rank {fmtCell(record.draw.rank, 4)} · interval [{fmtCell(record.draw.lo, 9)}, {fmtCell(record.draw.hi, 9)})</span>
            )}
            {record.draw?.manual && <span className="pill">requested manual ID #{String(record.draw.id ?? activeResult.chosen_id)} · no final uniform draw</span>}
            <span className={`pill ${activeResult.rng_next?.final_draw_consumed ? "warn" : "ok"}`}>final draw consumed: {String(!!activeResult.rng_next?.final_draw_consumed)}</span>
          </div>
          <CdfBar record={record} />
          <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 8 }} data-testid="sampling-seed-progress">
            <span className="pill">seed configured {String(activeResult.seed?.configured ?? "—")}</span>
            <span className="pill">basis {String(activeResult.basis?.kind ?? "—")} · before digest <span className="mono">{String(activeResult.basis?.state_digest ?? "—")}</span></span>
            <span className="pill">after digest <span className="mono">{String(activeResult.rng_next?.state_digest_after ?? "—")}</span></span>
            <span className="pill">uniform draws consumed {String(activeResult.rng_next?.uniform_draws_consumed ?? 0)}</span>
            <span className="pill">manual no final draw {String(!!activeResult.rng_next?.manual_no_final_draw)} · greedy no final draw {String(!!activeResult.rng_next?.greedy_no_final_draw)}</span>
          </div>
          <div className="small faint" style={{ marginTop: 4 }} data-testid="sampling-live-rng-detail">
            Live sampler proof: RNG digest {String(activeResult.live_rng?.state_digest_before ?? "—")} → {String(activeResult.live_rng?.state_digest_after ?? "—")} · unchanged {String(!!activeResult.live_rng?.live_rng_unchanged)} · mu {fmtCell(activeResult.live_rng?.mu_before, 6)} → {fmtCell(activeResult.live_rng?.mu_after, 6)} unchanged {String(!!activeResult.live_rng?.live_mu_unchanged)} · session revision unchanged {String(!!activeResult.live_rng?.session_revision_unchanged)} · cache unchanged {String(!!activeResult.live_rng?.cache_unchanged)}.
          </div>
          {(record.uniform_draws || []).length > 0 && (
            <div className="small" style={{ marginTop: 6 }} data-testid="sampling-all-uniform-draws">
              <b>Uniform draws in this chain:</b>{" "}
              {(record.uniform_draws || []).map((d: AnyObj, i: number) => (
                <span key={i} className="pill" style={{ marginRight: 4 }}>
                  #{i} {d.kind} · u={fmtCell(d.u, 8)} · threshold={fmtCell(d.threshold, 6)} · triggered={String(d.triggered)} {d.triggered ? "" : ""}
                </span>
              ))}
            </div>
          )}
          {record.adaptive?.kind === "mirostat" && (
            <div className="small" style={{ marginTop: 6 }} data-testid="sampling-adaptive-record">
              <b>Mirostat adaptive state:</b>{" "}
              <span className="pill">tau {fmtCell(record.adaptive.tau, 4)}</span>
              <span className="pill">eta {fmtCell(record.adaptive.eta, 4)}</span>
              <span className="pill">mu before draw {fmtCell(record.adaptive.mu_before, 6)}</span>
              <span className="pill">mu after draw {fmtCell(record.adaptive.mu_after, 6)}</span>
              <span className="pill">chosen surprise {fmtCell(record.adaptive.chosen_surprise_bits, 5)} bits</span>
              <span className="pill">updated {String(!!record.adaptive.updated)}</span>
            </div>
          )}
          {!record.adaptive && <div className="small faint" style={{ marginTop: 4 }}>Adaptive state: none (mode is not mirostat).</div>}
        </Card>
      )}

      {outcome && (
        <Card title="Outcome trace: decoded bytes → appended text → stop reason" info="decode" hint="derived preview only; live output/context is not appended">
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="sampling-outcome">
            <span className="pill accent">token #{String(outcome.chosen_id)}</span>
            <TokenLabel row={outcome.token} />
            <span className="pill">bytes <span className="mono">{String(outcome.bytes?.hex ?? "")}</span> ({String(outcome.bytes?.len ?? 0)} bytes) · utf8 {JSON.stringify(outcome.bytes?.utf8_preview ?? "")}</span>
            <span className="pill">piece {JSON.stringify(outcome.decode?.piece ?? "")} · decoded token {JSON.stringify(outcome.decode?.decoded_token ?? "")}</span>
            <span className={`pill ${outcome.stop?.will_stop ? "warn" : "ok"}`} data-testid="sampling-stop-pill">stop reason {String(outcome.stop?.reason)} · will stop {String(!!outcome.stop?.will_stop)}</span>
          </div>
          <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }} data-testid="sampling-outcome-decode">
            <span className="pill">previous text {JSON.stringify(outcome.decode?.previous_text ?? outcome.append?.previous_text ?? "")}</span>
            <span className="pill">appended text {JSON.stringify(outcome.decode?.new_text ?? outcome.append?.appended_text ?? "")}</span>
            <span className="pill">cumulative decoded text {JSON.stringify(outcome.decode?.decoded_text ?? outcome.append?.cumulative_text ?? "")}</span>
            <span className="pill">boundary shift {String(!!outcome.decode?.decode_boundary_shift)} · byte fallback {String(!!outcome.decode?.byte_fallback)} · ambiguous bytes {String(!!outcome.decode?.ambiguous_bytes)}</span>
          </div>
          <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }} data-testid="sampling-outcome-append">
            <span className="pill">simulated append target {String(outcome.append?.target)}</span>
            <span className="pill">output count {String(outcome.append?.previous_count)} → {String(outcome.append?.output_count_after)}</span>
            <span className="pill">token index {String(outcome.append?.token_index)} · position {fmtCell(outcome.append?.position, 6)}</span>
            <span className="pill">committed {String(!!outcome.append?.committed)}</span>
            <span className="pill">length check available {String(!!outcome.stop?.length_check_available)}</span>
          </div>
          <div className="small faint" style={{ marginTop: 5 }} data-testid="sampling-outcome-checks">
            Stop checks under candidate cfg: eos {String(!!outcome.stop?.checks?.eos)} (ids [{((outcome.stop?.checks?.eos_ids) || []).join(", ")}]) · ignore_eos {String(!!outcome.stop?.checks?.ignore_eos)} · stop string {outcome.stop?.checks?.stop_string != null ? JSON.stringify(outcome.stop.checks.stop_string) : "none"} · length {String(outcome.stop?.checks?.length)} (count {String(outcome.stop?.checks?.output_count)} / max {String(outcome.stop?.checks?.max_tokens)}) · context limit {String(outcome.stop?.checks?.context_limit)}. {String(outcome.label || "")}
          </div>
        </Card>
      )}

      <Card
        title="Bounded trials: empirical vs theoretical frequency"
        info="many_futures"
        hint="sampled empirical counts vs derived statistical theory; frozen adaptive basis; no live RNG consumed"
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <span className="faint">trials</span>
              <input className="input num" style={{ width: 70, height: 26, padding: "3px 5px" }} data-testid="sampling-trials-input" aria-label="Bounded trials count" value={trialsNInput} onChange={(e) => setTrialsNInput(e.target.value)} />
            </label>
            <button type="button" className="btn sm primary" data-testid="sampling-trials-btn" disabled={trialsLoading || busy || staleInspect || (mode === "control" && !controlPausedReady)} onClick={() => { void runTrials(); }}>
              {trialsLoading ? "Running bounded trials…" : "Run bounded trials on workspace chain"}
            </button>
            <span className="pill">limit 1..4000</span>
          </span>
        }
      >
        <div className="small faint" data-testid="sampling-trials-note">
          Trials use the committed isolated workspace chain (apply edits first). {!draftInfo.error ? "The draft has uncommitted changes; trials below reflect the previous committed workspace chain." : ""} Empirical counts are sampled; theoretical probabilities are derived from the deterministic chain distribution (or exact XTC two-branch mixture / one-hot manual & greedy). Adaptive mu is frozen at the workspace basis for repeated trials.
        </div>
        {trialsError && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="sampling-trials-error"><strong>Trials rejected</strong><span>{trialsError}</span></div>}
        {trials && (
          <div className="col" style={{ gap: 8, marginTop: 8 }} data-testid="sampling-trials-result">
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="pill">run {String(trials.run)} / requested {String(trials.requested)} (limit {String(trials.limit)})</span>
              <span className="pill">mode {String(trials.mode)} · manual {String(!!trials.manual)} · greedy {String(!!trials.greedy)} · xtc mixture {String(!!trials.xtc_mixture)}</span>
              <span className="pill">adaptive state frozen {String(!!trials.adaptive_state_frozen)}{trials.adaptive_state_frozen ? ` (mu ${fmtCell(trials.adaptive_mu_frozen, 5)})` : ""}</span>
              <span className={`pill ${trials.live_rng?.live_rng_unchanged ? "ok" : "danger"}`}>live RNG unchanged {String(!!trials.live_rng?.live_rng_unchanged)}</span>
              <span className="pill">observed total {String(trials.observed_total)} / {String(trials.run)}</span>
              <span className="pill">max |freq error| {fmtCell(trials.max_abs_frequency_error, 5)} · TV {fmtCell(trials.total_variation_distance, 5)}</span>
              <span className="pill">uniform draws total {String(trials.uniform_draws_consumed)}</span>
            </div>
            <div className="small faint" data-testid="sampling-trials-basis">
              Theory basis: {String(trials.theory_basis)}. {String(trials.theory_method || "")}. Seed progress: configured {String(trials.seed?.configured)} · state digest {String(trials.seed?.state_digest_before)} → {String(trials.seed?.state_digest_after)} · live digest {String(trials.live_rng?.state_digest_before)} → {String(trials.live_rng?.state_digest_after)}.
            </div>
            <TrialsChart rows={trialsRows} other={trials.other} />
            <div className="scroll-x" style={{ maxHeight: 240, overflow: "auto" }}>
              <table className="t small" data-testid="sampling-trials-table">
                <thead>
                  <tr>
                    <th>token</th>
                    <th style={{ textAlign: "right" }}>theoretical prob</th>
                    <th style={{ textAlign: "right" }}>expected count</th>
                    <th style={{ textAlign: "right" }}>observed count</th>
                    <th style={{ textAlign: "right" }}>empirical freq</th>
                    <th style={{ textAlign: "right" }}>diff</th>
                  </tr>
                </thead>
                <tbody>
                  {trialsRows.map((r: AnyObj) => (
                    <tr key={String(r.id)}>
                      <td><TokenLabel row={r} /></td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.theoretical_prob, 8)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.expected_count, 4)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{String(r.observed_count)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.empirical_frequency, 6)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.diff, 6)}</td>
                    </tr>
                  ))}
                  {trials.other && (
                    <tr>
                      <td className="faint">(other tokens)</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(trials.other.theoretical_prob, 8)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(trials.other.expected_count, 4)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{String(trials.other.observed_count)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(trials.other.empirical_frequency, 6)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(trials.other.diff, 6)}</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </Card>

      {activeWorkspace && (
        <Card title="Isolated workspace state & parent binding" info="seed" hint="workspace edits never mutate the live control/session/sampler/RNG/output">
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="sampling-workspace-row">
            <span className="pill">workspace rev {String(activeWorkspace.revision ?? 0)} · seq {String(activeWorkspace.seq ?? 0)}</span>
            <span className="pill">active {String(!!activeWorkspace.active)} · undo count {String(activeWorkspace.undo_count ?? 0)}</span>
            <span className="pill">chain mode {String(activeWorkspace.virtual_chain?.cfg?.mode)} · seed {String(activeWorkspace.virtual_chain?.seed)} · next id {String(activeWorkspace.virtual_chain?.next_id ?? "auto")}</span>
            <span className="pill">rng basis {String(activeWorkspace.virtual_chain?.rng_basis ?? "live")}</span>
            <span className="pill">parent untouched {String(!!activeWorkspace.parent?.parent_untouched)} · stale parent {String(!!activeWorkspace.parent?.stale_parent_revision)}</span>
          </div>
          {(activeWorkspace.entries || []).length > 0 && (
            <div className="scroll-x" style={{ maxHeight: 150, overflow: "auto", marginTop: 6 }}>
              <table className="t small" data-testid="sampling-workspace-entries">
                <thead><tr><th>edit id</th><th>fields</th><th>changes</th></tr></thead>
                <tbody>
                  {(activeWorkspace.entries || []).map((e: AnyObj) => (
                    <tr key={String(e.id)}>
                      <td className="mono">{e.id}</td>
                      <td>{e.field}</td>
                      <td className="mono small">{(e.changes || []).map((c: AnyObj) => `${c.field}: ${fmtCell(c.old, 6)} → ${fmtCell(c.new, 6)}`).join(" · ")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
