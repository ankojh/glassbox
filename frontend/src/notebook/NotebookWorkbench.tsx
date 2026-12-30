import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { Card } from "../components/ui";
import {
  notebookApi,
  notebookErrText,
  type AnyObj,
  type ManifestExport,
  type RecordSummary,
  type ReopenedChild,
  type SweepJobResponse,
} from "./api";
import { applySavedViewState, captureViewState } from "./viewState";
import "./notebook.css";

type AxisDraft = { control: string; valuesText: string; minText: string; maxText: string };
type ObjectiveDraft = { metric: string; direction: "max" | "min" };

const CONTROL_OPTIONS: { v: string; l: string; kind: "float" | "int" | "bool" | "enum" }[] = [
  { v: "temperature", l: "temperature", kind: "float" },
  { v: "top_k", l: "top_k", kind: "int" },
  { v: "top_p", l: "top_p", kind: "float" },
  { v: "min_p", l: "min_p", kind: "float" },
  { v: "typical_p", l: "typical_p", kind: "float" },
  { v: "repetition_penalty", l: "repetition_penalty", kind: "float" },
  { v: "frequency_penalty", l: "frequency_penalty", kind: "float" },
  { v: "presence_penalty", l: "presence_penalty", kind: "float" },
  { v: "no_repeat_ngram", l: "no_repeat_ngram", kind: "int" },
  { v: "xtc_threshold", l: "xtc_threshold", kind: "float" },
  { v: "xtc_probability", l: "xtc_probability", kind: "float" },
  { v: "mirostat_tau", l: "mirostat_tau", kind: "float" },
  { v: "mirostat_eta", l: "mirostat_eta", kind: "float" },
  { v: "penalty_window", l: "penalty_window", kind: "int" },
  { v: "ignore_eos", l: "ignore_eos", kind: "bool" },
  { v: "mode", l: "mode", kind: "enum" },
];

const METRIC_OPTIONS: { v: string; l: string }[] = [
  { v: "mean_logprob", l: "mean_logprob (nats/tok)" },
  { v: "mean_entropy_bits", l: "mean_entropy_bits (bits/tok)" },
  { v: "sequence_logprob", l: "sequence_logprob (nats)" },
  { v: "perplexity", l: "perplexity" },
  { v: "length", l: "length (tokens)" },
  { v: "distinct_1", l: "distinct_1" },
  { v: "distinct_2", l: "distinct_2" },
  { v: "repeat_rate", l: "repeat_rate" },
];

const DEFAULT_AXES: AxisDraft[] = [
  { control: "temperature", valuesText: "0.2,0.8", minText: "0.2", maxText: "1.2" },
  { control: "top_p", valuesText: "0.5,0.8,0.95", minText: "0.5", maxText: "0.95" },
];

function numText(v: any, digits = 5): string {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number") return String(v);
  if (!Number.isFinite(v)) return String(v);
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-4 || a >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function coordText(v: any): string {
  if (!Array.isArray(v)) return "";
  return v.map((x) => (Number.isFinite(Number(x)) ? Number(x).toFixed(3) : String(x))).join(", ");
}

function short(s: any, n = 20): string {
  const t = String(s ?? "");
  return t.length > n ? `${t.slice(0, n)}…` : t;
}

function clampInt(raw: any, fallback: number, lo: number, hi: number): number {
  const n = Number(raw);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(lo, Math.min(hi, Math.trunc(n)));
}

function isFiniteNumber(x: any): boolean {
  return typeof x === "number" && Number.isFinite(x);
}

function parseGridValues(control: string, raw: string): any[] | null {
  const kind = CONTROL_OPTIONS.find((o) => o.v === control)?.kind || "float";
  const parts = raw.split(/[,\s]+/).map((x) => x.trim()).filter(Boolean);
  if (!parts.length) return null;
  if (kind === "enum") return parts;
  if (kind === "bool") {
    const out: boolean[] = [];
    for (const p of parts) {
      if (p === "true" || p === "1") out.push(true);
      else if (p === "false" || p === "0") out.push(false);
      else return null;
    }
    return out;
  }
  const nums = parts.map((p) => Number(p));
  if (nums.some((n) => !Number.isFinite(n))) return null;
  if (kind === "int" && nums.some((n) => !Number.isInteger(n))) return null;
  return nums;
}

function buildSweepSpec(args: {
  mode: "grid" | "random";
  axes: AxisDraft[];
  trials: string;
  seed: string;
  maxNewTokens: string;
  randomPoints: string;
  randomSeed: string;
  objectives: ObjectiveDraft[];
}): { spec: AnyObj | null; error: string | null } {
  const { mode, axes, trials, seed, maxNewTokens, randomPoints, randomSeed, objectives } = args;
  if (!axes.length) return { spec: null, error: "Add at least one control axis." };
  const seen = new Set<string>();
  const resolvedAxes: AnyObj[] = [];
  for (const ax of axes) {
    if (!ax.control) return { spec: null, error: "Pick a control for every axis." };
    if (seen.has(ax.control)) return { spec: null, error: `Control ${ax.control} appears in more than one axis.` };
    seen.add(ax.control);
    if (mode === "grid") {
      const values = parseGridValues(ax.control, ax.valuesText);
      if (!values) return { spec: null, error: `Values for ${ax.control} must be a comma-separated list of valid values.` };
      resolvedAxes.push({ control: ax.control, values });
    } else {
      if (ax.valuesText.trim()) {
        const values = parseGridValues(ax.control, ax.valuesText);
        if (!values) return { spec: null, error: `Values for ${ax.control} must be valid.` };
        resolvedAxes.push({ control: ax.control, values });
      } else {
        const lo = Number(ax.minText), hi = Number(ax.maxText);
        if (!ax.minText.trim() || !ax.maxText.trim() || !Number.isFinite(lo) || !Number.isFinite(hi)) {
          return { spec: null, error: `Random axis ${ax.control} needs finite min and max (or values).` };
        }
        resolvedAxes.push({ control: ax.control, min: lo, max: hi });
      }
    }
  }
  const spec: AnyObj = {
    mode,
    axes: resolvedAxes,
    trials: clampInt(trials, 1, 1, 8),
    seed: clampInt(seed, 42, -(2 ** 31), 2 ** 31 - 1),
    max_new_tokens: clampInt(maxNewTokens, 3, 1, 32),
    objectives: objectives.map((o) => ({ metric: o.metric, direction: o.direction })),
  };
  if (mode === "random") {
    spec.points = clampInt(randomPoints, 4, 1, 64);
    spec.random_seed = clampInt(randomSeed, 42, -(2 ** 31), 2 ** 31 - 1);
  }
  return { spec, error: null };
}

function downloadText(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 500);
}

function Pill({ tone, children, testId, title }: { tone?: "ok" | "warn" | "ghost" | "accent" | "danger"; children: React.ReactNode; testId?: string; title?: string }) {
  return <span className={`pill${tone ? ` ${tone}` : ""}`} data-testid={testId} title={title}>{children}</span>;
}

function DistributionChart({ metric, data }: { metric: string; data: AnyObj | null }) {
  if (!data) return null;
  const counts: number[] = Array.isArray(data.counts) ? data.counts : [];
  const maxC = Math.max(1, ...counts.map((x) => Number(x) || 0));
  const w = 340, h = 120, padL = 32, padB = 22, padT = 10, padR = 8;
  const n = counts.length || 1;
  const bw = (w - padL - padR) / n;
  return (
    <div className="nb-chart" data-testid={`nb-dist-chart-${metric}`}>
      <div className="nb-chart-title mono">{metric} distribution <span className="faint">n={data.n ?? 0}</span></div>
      {counts.length ? (
        <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`Histogram distribution of ${metric} across committed trials`}>
          <line x1={padL} y1={h - padB} x2={w - padR} y2={h - padB} className="nb-axis" />
          <line x1={padL} y1={padT} x2={padL} y2={h - padB} className="nb-axis" />
          {counts.map((c, i) => {
            const bh = (Number(c) / maxC) * (h - padT - padB);
            return (
              <rect
                key={i}
                data-testid="nb-dist-bar"
                x={padL + bw * i + 0.8}
                y={h - padB - bh}
                width={Math.max(1, bw - 1.6)}
                height={Math.max(0, bh)}
                className="nb-bar"
                rx={1}
              />
            );
          })}
          {counts.map((c, i) => (
            <text key={`t-${i}`} x={padL + bw * (i + 0.5)} y={h - 6} textAnchor="middle" className="nb-tick">{i + 1}</text>
          ))}
          <text x={4} y={padT + 8} className="nb-tick">{maxC}</text>
          <text x={4} y={h - padB} className="nb-tick">0</text>
        </svg>
      ) : (
        <div className="faint small">No committed trial values yet.</div>
      )}
      <div className="faint small mono">range [{numText(data.lo, 4)}, {numText(data.hi, 4)}] · bins {data.bins ?? 0}</div>
    </div>
  );
}

function UncertaintyChart({ result, metric }: { result: AnyObj; metric: string }) {
  const points: AnyObj[] = Array.isArray(result.points) ? result.points : [];
  const rows = points.map((p) => ({
    label: p.label || p.point_id,
    point_id: p.point_id,
    n: p.metrics?.[metric]?.n ?? 0,
    mean: p.metrics?.[metric]?.mean,
    ci: p.metrics?.[metric]?.ci95,
  })).filter((r) => isFiniteNumber(r.mean));
  if (!rows.length) return null;
  let lo = Math.min(...rows.map((r) => (Array.isArray(r.ci) ? Number(r.ci[0]) : Number(r.mean))));
  let hi = Math.max(...rows.map((r) => (Array.isArray(r.ci) ? Number(r.ci[1]) : Number(r.mean))));
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) { lo = 0; hi = 1; }
  if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
  const w = 420, padL = 120, padR = 24, rowH = 24, padT = 8, padB = 22;
  const h = padT + padB + rows.length * rowH;
  const x = (v: number) => padL + ((v - lo) / (hi - lo)) * (w - padL - padR);
  return (
    <div className="nb-chart" data-testid={`nb-uncertainty-${metric}`}>
      <div className="nb-chart-title mono">{metric}: per-point mean ± 95% CI (n committed)</div>
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`Uncertainty of ${metric} per sweep point`}>
        <line x1={padL} y1={padT} x2={padL} y2={h - padB} className="nb-axis" />
        <line x1={padL} y1={h - padB} x2={w - padR} y2={h - padB} className="nb-axis" />
        {rows.map((r, i) => {
          const y = padT + rowH * i + rowH / 2;
          const mx = x(Number(r.mean));
          const hasCi = Array.isArray(r.ci) && isFiniteNumber(Number(r.ci[0])) && isFiniteNumber(Number(r.ci[1]));
          const c0 = hasCi ? x(Number(r.ci[0])) : mx;
          const c1 = hasCi ? x(Number(r.ci[1])) : mx;
          return (
            <g key={r.point_id}>
              <text x={padL - 6} y={y + 3} textAnchor="end" className="nb-tick">{short(r.label, 18)}</text>
              {hasCi && <line x1={c0} y1={y} x2={c1} y2={y} className="nb-err" />}
              {hasCi && <line x1={c0} y1={y - 4} x2={c0} y2={y + 4} className="nb-err" />}
              {hasCi && <line x1={c1} y1={y - 4} x2={c1} y2={y + 4} className="nb-err" />}
              <circle cx={mx} cy={y} r={3.5} className="nb-dot" data-testid="nb-uncertainty-point" />
              <text x={w - 4} y={y + 3} textAnchor="end" className="nb-tick">{r.n}t</text>
            </g>
          );
        })}
        <text x={padL} y={h - 6} className="nb-tick">{numText(lo, 4)}</text>
        <text x={w - padR} y={h - 6} textAnchor="end" className="nb-tick">{numText(hi, 4)}</text>
      </svg>
    </div>
  );
}

function ParetoChart({ result }: { result: AnyObj }) {
  const objectives: AnyObj[] = Array.isArray(result.objectives) ? result.objectives : [];
  const members: AnyObj[] = Array.isArray(result.pareto?.members) ? result.pareto.members : [];
  const frontier = new Set<string>(Array.isArray(result.pareto?.frontier) ? result.pareto.frontier : []);
  if (objectives.length < 2 || !members.length) {
    return (
      <div className="nb-chart faint small" data-testid="nb-pareto-chart">
        Pareto chart needs at least two objectives and committed trial aggregates.
      </div>
    );
  }
  const oa = objectives[0], ob = objectives[1];
  const pts = members.map((m) => ({
    id: String(m.point_id),
    label: String(m.label || m.point_id),
    x: Number(m.objectives?.[oa.metric]),
    y: Number(m.objectives?.[ob.metric]),
    frontier: frontier.has(String(m.point_id)),
    complete: !!m.complete,
  })).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (!pts.length) return null;
  let x0 = Math.min(...pts.map((p) => p.x)), x1 = Math.max(...pts.map((p) => p.x));
  let y0 = Math.min(...pts.map((p) => p.y)), y1 = Math.max(...pts.map((p) => p.y));
  if (x1 - x0 < 1e-9) { x0 -= 0.5; x1 += 0.5; }
  if (y1 - y0 < 1e-9) { y0 -= 0.5; y1 += 0.5; }
  const w = 420, h = 220, padL = 52, padR = 20, padT = 16, padB = 36;
  const sx = (v: number) => padL + ((v - x0) / (x1 - x0)) * (w - padL - padR);
  const sy = (v: number) => h - padB - ((v - y0) / (y1 - y0)) * (h - padT - padB);
  return (
    <div className="nb-chart" data-testid="nb-pareto-chart">
      <div className="nb-chart-title mono">
        Pareto tradeoff: {oa.metric} ({oa.direction}) vs {ob.metric} ({ob.direction})
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`Pareto tradeoff between ${oa.metric} and ${ob.metric}`}>
        <line x1={padL} y1={h - padB} x2={w - padR} y2={h - padB} className="nb-axis" />
        <line x1={padL} y1={padT} x2={padL} y2={h - padB} className="nb-axis" />
        {pts.map((p) => (
          <g key={p.id}>
            <circle
              cx={sx(p.x)} cy={sy(p.y)} r={p.frontier ? 6 : 4}
              className={p.frontier ? "nb-dot-frontier" : "nb-dot"}
              data-testid={p.frontier ? "nb-pareto-frontier" : "nb-pareto-dominated"}
            >
              <title>{`${p.id} ${p.label}: ${oa.metric}=${numText(p.x, 5)}, ${ob.metric}=${numText(p.y, 5)}${p.frontier ? " (non-dominated)" : " (dominated)"}`}</title>
            </circle>
            <text x={sx(p.x) + 7} y={sy(p.y) - 5} className="nb-tick">{p.id}</text>
          </g>
        ))}
        <text x={(padL + w - padR) / 2} y={h - 10} textAnchor="middle" className="nb-tick">{oa.metric} →</text>
        <text x={12} y={(padT + h - padB) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(padT + h - padB) / 2})`} className="nb-tick">{ob.metric} →</text>
        <text x={padL} y={h - padB + 12} className="nb-tick">{numText(x0, 4)}</text>
        <text x={w - padR} y={h - padB + 12} textAnchor="end" className="nb-tick">{numText(x1, 4)}</text>
        <text x={padL - 4} y={h - padB} textAnchor="end" className="nb-tick">{numText(y0, 4)}</text>
        <text x={padL - 4} y={padT + 8} textAnchor="end" className="nb-tick">{numText(y1, 4)}</text>
      </svg>
      <div className="faint small">Filled/larger points are non-dominated (Pareto frontier): {Array.from(frontier).join(", ") || "—"}</div>
    </div>
  );
}

export function NotebookWorkbench() {
  // ---- records state
  const ids = useId();
  const [records, setRecords] = useState<RecordSummary[]>([]);
  const [recordsLoading, setRecordsLoading] = useState(false);
  const [recordName, setRecordName] = useState("Experiment 1");
  const [outputTokens, setOutputTokens] = useState("4");
  const [includePrompt, setIncludePrompt] = useState(false);
  const [includeWeights, setIncludeWeights] = useState(false);
  const [recordsError, setRecordsError] = useState<string | null>(null);
  const [recordsNotice, setRecordsNotice] = useState<string | null>(null);
  const [saveBusy, setSaveBusy] = useState(false);
  const [reopenBusy, setReopenBusy] = useState(false);
  const [reopened, setReopened] = useState<ReopenedChild | null>(null);
  const [reopenedRecordId, setReopenedRecordId] = useState<string | null>(null);
  const [restoreInfo, setRestoreInfo] = useState<{ applied: string[]; skipped: string[] } | null>(null);
  const [exportInfo, setExportInfo] = useState<{ redacted: boolean; filename: string; prompt_included: boolean; weights_included: boolean } | null>(null);
  const [importText, setImportText] = useState("");
  const [importBusy, setImportBusy] = useState(false);
  const [importNotice, setImportNotice] = useState<string | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [lastImportVerified, setLastImportVerified] = useState<AnyObj | null>(null);

  // ---- sweep state
  const [mode, setMode] = useState<"grid" | "random">("grid");
  const [axes, setAxes] = useState<AxisDraft[]>(() => DEFAULT_AXES.map((a) => ({ ...a })));
  const [trials, setTrials] = useState("1");
  const [seed, setSeed] = useState("42");
  const [maxNewTokens, setMaxNewTokens] = useState("4");
  const [randomPoints, setRandomPoints] = useState("4");
  const [randomSeed, setRandomSeed] = useState("42");
  const [objectives, setObjectives] = useState<ObjectiveDraft[]>([
    { metric: "mean_logprob", direction: "max" },
    { metric: "mean_entropy_bits", direction: "min" },
  ]);
  const [estimate, setEstimate] = useState<AnyObj | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [sweepBusy, setSweepBusy] = useState(false);
  const [job, setJob] = useState<SweepJobResponse | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobError, setJobError] = useState<string | null>(null);
  const [selectedTrial, setSelectedTrial] = useState<AnyObj | null>(null);
  const pollRef = useRef<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const loadRecords = useCallback(async () => {
    setRecordsLoading(true);
    setRecordsError(null);
    try {
      const res = await notebookApi.list();
      setRecords(Array.isArray(res.records) ? res.records : []);
    } catch (e: any) {
      setRecordsError(notebookErrText(e));
    } finally {
      setRecordsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadRecords();
    return () => {
      if (pollRef.current !== null) window.clearTimeout(pollRef.current);
      abortRef.current?.abort();
    };
  }, [loadRecords]);

  const saveChild = async () => {
    setSaveBusy(true);
    setRecordsError(null);
    setRecordsNotice(null);
    try {
      const view_state = captureViewState();
      const res = await notebookApi.save({
        name: recordName.trim() || "Experiment",
        output_tokens: clampInt(outputTokens, 4, 1, 16),
        view_state,
      });
      setRecordsNotice(`Saved local child ${res.id} (${res.output_token_count} reference tokens). Snapshot is private on this machine; downloads are redacted unless prompt opt-in is checked.`);
      await loadRecords();
    } catch (e: any) {
      setRecordsError(notebookErrText(e));
    } finally {
      setSaveBusy(false);
    }
  };

  const reopenRecord = async (recordId: string) => {
    setReopenBusy(true);
    setRecordsError(null);
    setRestoreInfo(null);
    try {
      const res = await notebookApi.reopen({ record_id: recordId });
      setReopened(res.reopened);
      setReopenedRecordId(recordId);
      const applied = res.reopened.matches ? applySavedViewState(res.reopened.view_state) : { applied: [], skipped: [] };
      setRestoreInfo(applied);
      setRecordsNotice(res.reopened.matches
        ? `Reopened ${recordId}: output parity ${res.reopened.parity.output_match ? "matched" : "MISMATCH"}, selected cells ${res.reopened.parity.selected_cells_match ? "matched" : "MISMATCH"}. Live session was not mutated.`
        : `Reopened ${recordId}, but parity check failed. The saved reference is reported truthfully; nothing was applied.`);
    } catch (e: any) {
      setReopened(null);
      setReopenedRecordId(recordId);
      setRecordsError(notebookErrText(e));
    } finally {
      setReopenBusy(false);
    }
  };

  const exportManifest = async (recordId: string) => {
    setRecordsError(null);
    setRecordsNotice(null);
    try {
      const res: ManifestExport = await notebookApi.exportManifest({
        record_id: recordId,
        include_prompt: includePrompt,
        include_weights: includePrompt && includeWeights,
      });
      downloadText(res.filename, res.json_text, "application/json");
      setExportInfo({
        redacted: res.redacted,
        filename: res.filename,
        prompt_included: res.prompt_included,
        weights_included: res.weights_included,
      });
      setRecordsNotice(`Downloaded ${res.filename} (${res.redacted ? "redacted; no prompt" : "full; includes prompt"}${res.weights_included ? ", modified weights included" : ", weights external"}).`);
    } catch (e: any) {
      setRecordsError(notebookErrText(e));
    }
  };

  const deleteRecord = async (recordId: string) => {
    setRecordsError(null);
    setRecordsNotice(null);
    try {
      await notebookApi.deleteRecord({ record_id: recordId });
      if (reopenedRecordId === recordId) {
        setReopened(null);
        setReopenedRecordId(null);
      }
      setRecordsNotice(`Deleted local record ${recordId}.`);
      await loadRecords();
    } catch (e: any) {
      setRecordsError(notebookErrText(e));
    }
  };

  const onImportFile = async (file: File | null | undefined) => {
    if (!file) return;
    try {
      const text = await file.text();
      setImportText(text);
      setImportError(null);
      setImportNotice(`Loaded ${file.name} (${text.length} chars). Click Import manifest to validate; nothing is saved until validation passes.`);
    } catch (e: any) {
      setImportError(String(e?.message || e));
    }
  };

  const importManifest = async () => {
    setImportBusy(true);
    setImportError(null);
    setImportNotice(null);
    setLastImportVerified(null);
    try {
      let parsed: any;
      try {
        parsed = JSON.parse(importText);
      } catch {
        throw new Error("Manifest text is not valid JSON.");
      }
      if (parsed && parsed.manifest && parsed.schema === "glassbox.v2.notebook") parsed = parsed.manifest;
      const res = await notebookApi.importManifest({ manifest: parsed });
      setLastImportVerified(res.verified || null);
      setImportNotice(`Imported as ${res.record?.id}. Reopen supported: ${res.verified?.reopen_supported ? "yes" : `no (${res.verified?.reopen_reason || "unsupported"})`}. Compatibility, integrity and assets validated before writing.`);
      await loadRecords();
    } catch (e: any) {
      setImportError(notebookErrText(e));
    } finally {
      setImportBusy(false);
    }
  };

  // ---- sweep actions
  const makeSpec = () => buildSweepSpec({ mode, axes, trials, seed, maxNewTokens, randomPoints, randomSeed, objectives });

  const previewSweep = async () => {
    setPreviewError(null);
    setEstimate(null);
    const built = makeSpec();
    if (built.error || !built.spec) {
      setPreviewError(built.error || "Invalid sweep specification.");
      return;
    }
    try {
      const res = await notebookApi.sweepPreview({ spec: built.spec });
      if (res.feasible === false) {
        const err = res.error || { message: "Sweep exceeds resource limits", details: res.estimate?.violations || [] };
        const reason = err.details && !Array.isArray(err.details) ? err.details.reason : "sweep_budget_exceeded";
        throw { data: { error: { ...err, details: Array.isArray(err.details) ? { reason, violations: err.details } : { ...(err.details || {}), reason } } } };
      }
      setEstimate(res.estimate);
    } catch (e: any) {
      setPreviewError(notebookErrText(e));
      if (e?.data?.error?.details?.estimate) setEstimate(e.data.error.details.estimate);
    }
  };

  const pollStatus = useCallback((jid: string) => {
    if (pollRef.current !== null) window.clearTimeout(pollRef.current);
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;
    const tick = async () => {
      try {
        const res = await notebookApi.sweepStatus({ job_id: jid }, { signal: ac.signal });
        setJob(res);
        if (res.result) setEstimate(res.estimate || null);
        if (["queued", "running"].includes(String(res.status))) {
          pollRef.current = window.setTimeout(tick, 160);
        }
      } catch (e: any) {
        if (ac.signal.aborted) return;
        setJobError(notebookErrText(e));
      }
    };
    void tick();
  }, []);

  const startSweep = async () => {
    setJobError(null);
    setPreviewError(null);
    setSelectedTrial(null);
    const built = makeSpec();
    if (built.error || !built.spec) {
      setPreviewError(built.error || "Invalid sweep specification.");
      return;
    }
    setSweepBusy(true);
    try {
      const res = await notebookApi.sweepStart({ spec: built.spec });
      setJob(res);
      setJobId(res.job_id);
      setEstimate(res.estimate || null);
      if (res.result) setSelectedTrial(null);
      pollStatus(res.job_id);
    } catch (e: any) {
      setJobError(notebookErrText(e));
    } finally {
      setSweepBusy(false);
    }
  };

  const cancelSweep = async () => {
    if (!jobId) return;
    setJobError(null);
    try {
      const res = await notebookApi.sweepCancel({ job_id: jobId });
      setJob(res);
    } catch (e: any) {
      setJobError(notebookErrText(e));
    }
  };

  const resumeSweep = async () => {
    if (!jobId) return;
    setJobError(null);
    try {
      const res = await notebookApi.sweepResume({ job_id: jobId });
      setJob(res);
      pollStatus(jobId);
    } catch (e: any) {
      setJobError(notebookErrText(e));
    }
  };

  const downloadResults = async (fmt: "csv" | "json") => {
    if (!jobId) return;
    setJobError(null);
    try {
      const res = await notebookApi.sweepResults({ job_id: jobId, format: fmt });
      downloadText(res.filename, res.content, res.mime);
    } catch (e: any) {
      setJobError(notebookErrText(e));
    }
  };

  const result: AnyObj | null = job?.result || null;
  const trialsList: AnyObj[] = useMemo(() => (Array.isArray(result?.trials) ? result!.trials : []), [result]);
  const objectivesResolved: AnyObj[] = useMemo(() => (Array.isArray(result?.objectives) ? result!.objectives : []), [result]);
  const primaryMetric = objectivesResolved[0]?.metric || "mean_logprob";
  const secondMetric = objectivesResolved[1]?.metric || "mean_entropy_bits";

  const addAxis = () => {
    if (axes.length >= 6) return;
    const used = new Set(axes.map((a) => a.control));
    const next = CONTROL_OPTIONS.find((o) => !used.has(o.v))?.v || "temperature";
    setAxes([...axes, { control: next, valuesText: "0.5,1.0", minText: "0.2", maxText: "1.0" }]);
  };

  const patchAxis = (idx: number, patch: Partial<AxisDraft>) => {
    setAxes(axes.map((a, i) => (i === idx ? { ...a, ...patch } : a)));
  };

  return (
    <div className="nb-workbench" data-testid="notebook-workbench">
      <Card
        title="Saved children, manifests & local records"
        hint="local save/reopen · redacted export by default"
        actions={<Pill tone="ghost">local only</Pill>}
      >
        <div className="nb-note small">
          Local records save the child snapshot, reference output and viewport state privately on this machine (files mode 0600).
          Downloaded manifests omit prompt text, token ids, snapshots, outputs, derived selected values and prompt-derived hashes unless prompt opt-in is checked;
          modified weights stay external unless explicitly exported.
        </div>
        <div className="nb-row">
          <label className="nb-field">
            <span className="label">name</span>
            <input className="input nb-name" value={recordName} onChange={(e) => setRecordName(e.target.value)} data-testid="nb-record-name" maxLength={120} />
          </label>
          <label className="nb-field">
            <span className="label">reference output tokens</span>
            <input className="input nb-num" type="number" min={1} max={16} value={outputTokens} onChange={(e) => setOutputTokens(e.target.value)} data-testid="nb-output-tokens" />
          </label>
          <button type="button" className="btn primary" disabled={saveBusy} onClick={() => void saveChild()} data-testid="nb-save">
            {saveBusy ? "Saving…" : "Save current child"}
          </button>
        </div>
        <div className="nb-row small">
          <label className="check">
            <input type="checkbox" checked={includePrompt} onChange={(e) => { setIncludePrompt(e.target.checked); if (!e.target.checked) setIncludeWeights(false); }} data-testid="nb-include-prompt" />
            include prompt in manifest download (explicit opt-in)
          </label>
          <label className="check">
            <input type="checkbox" checked={includeWeights} disabled={!includePrompt} onChange={(e) => setIncludeWeights(e.target.checked)} data-testid="nb-include-weights" />
            include modified weights (explicit opt-in)
          </label>
        </div>
        {recordsError && <div className="error" role="alert" data-testid="nb-records-error">{recordsError}</div>}
        {recordsNotice && <div className="dbg-alert dbg-alert-info" role="status" data-testid="nb-records-notice">{recordsNotice}</div>}
        {exportInfo && (
          <div className="small faint" data-testid="nb-export-info">
            Last download: {exportInfo.filename} · {exportInfo.redacted ? "redacted (no raw prompt)" : "full (prompt included)"} · weights {exportInfo.weights_included ? "included (modified only)" : "external"}
          </div>
        )}

        <div className="nb-section-title">Saved local records {recordsLoading ? "· loading…" : `· ${records.length}`}</div>
        {records.length === 0 ? (
          <div className="faint small" data-testid="nb-no-records">No local records yet.</div>
        ) : (
          <div className="scroll-x">
            <table className="t nb-table" data-testid="nb-records-table">
              <thead>
                <tr>
                  <th>name / id</th>
                  <th>output tokens</th>
                  <th>reopen</th>
                  <th>lineage</th>
                  <th style={{ textAlign: "right" }}>actions</th>
                </tr>
              </thead>
              <tbody>
                {records.map((r) => (
                  <tr key={r.id} data-testid={`nb-record-${r.id}`}>
                    <td><b>{r.name}</b><div className="mono small faint">{r.id}</div></td>
                    <td className="num">{r.output_token_count}</td>
                    <td>
                      {r.reopen_supported
                        ? <Pill tone="ok">supported</Pill>
                        : <Pill tone="warn" title={r.reopen_reason || "unsupported"}>{r.reopen_reason || "unsupported"}</Pill>}
                      <div className="faint small">prompt redacted in API</div>
                    </td>
                    <td className="mono small">
                      {r.lineage?.run_id || "—"} · b{r.lineage?.branch ?? "?"} {r.lineage?.parent_branch != null ? `← b${r.lineage.parent_branch}` : ""}
                    </td>
                    <td style={{ textAlign: "right" }}>
                      <div className="nb-actions">
                        <button type="button" className="btn sm primary" disabled={reopenBusy} onClick={() => void reopenRecord(r.id)} data-testid={`nb-reopen-${r.id}`}>Reopen</button>
                        <button type="button" className="btn sm" onClick={() => void exportManifest(r.id)} data-testid={`nb-download-${r.id}`}>Download manifest</button>
                        <button type="button" className="btn sm danger" onClick={() => void deleteRecord(r.id)} data-testid={`nb-delete-${r.id}`}>Delete</button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {reopened && (
          <div className="nb-panel" data-testid="nb-reopen-result">
            <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <b>Reopened child</b>
              <span className="mono small">{reopened.record_id}</span>
              <Pill tone={reopened.matches ? "ok" : "danger"} testId="nb-reopen-match">{reopened.matches ? "parity matched" : "parity mismatch"}</Pill>
              <Pill tone="accent">isolated replay · live session untouched</Pill>
              <Pill tone="ghost" testId="nb-reopen-prompt-redacted">{reopened.prompt?.redacted ? "prompt redacted" : "prompt included (opt-in)"}</Pill>
            </div>
            <div className="nb-kv small">
              <dt>output parity</dt>
              <dd data-testid="nb-reopen-output-parity">{reopened.parity.output_match ? "exact token ids match" : "MISMATCH"} · ids [{reopened.output.ids.join(", ")}] · {reopened.output.stop_reason}</dd>
              <dt>selected cells parity</dt>
              <dd data-testid="nb-reopen-cells-parity">{reopened.parity.selected_cells_match ? "view-state digest matched" : "MISMATCH"} · {reopened.selected_cells.length} selected cell record(s)</dd>
              <dt>reopened output</dt>
              <dd className="mono" data-testid="nb-reopen-output">{reopened.output.text || "(empty)"}</dd>
              <dt>view restore</dt>
              <dd data-testid="nb-restore-info">
                applied: {restoreInfo?.applied.length ? restoreInfo.applied.join(", ") : "none"}
                {restoreInfo?.skipped.length ? ` · skipped (not mounted): ${restoreInfo.skipped.join(", ")}` : ""}
              </dd>
              <dt>selected cells</dt>
              <dd>
                <div className="nb-cells" data-testid="nb-reopen-cells">
                  {reopened.selected_cells.length === 0 ? <span className="faint">none</span> : reopened.selected_cells.map((c: AnyObj, i: number) => (
                    <div key={i} className="nb-cell mono small">
                      {c.kind === "viewport_selection"
                        ? `${c.kind} ${c.viewKey}: [${(c.selectedIds || []).join(", ")}] primary=${c.primaryId ?? "—"}`
                        : `${c.kind || "cell"} ${c.coord ? `coord [${coordText(c.coord)}]` : ""} ${c.id || c.token_uid ? `token=${c.token_uid ?? c.id}` : ""}`}
                    </div>
                  ))}
                </div>
              </dd>
              <dt>camera/saved views</dt>
              <dd className="mono small">{Object.keys(reopened.camera?.viewports || {}).join(", ") || "none"} · saved views {Object.values(reopened.camera?.saved_views || {}).reduce((n: number, v: any) => n + (Array.isArray(v) ? v.length : 0), 0)}</dd>
            </div>
            <div className="faint small">{reopened.labels?.replay}</div>
          </div>
        )}

        <div className="nb-section-title">Import a versioned manifest</div>
        <div className="nb-import">
          <input
            ref={fileRef}
            type="file"
            aria-label="Manifest file"
            accept="application/json,.json"
            onChange={(e) => void onImportFile(e.target.files?.[0])}
            data-testid="nb-import-file"
          />
          <textarea
            className="input nb-import-text"
            aria-label="Manifest JSON"
            rows={3}
            value={importText}
            onChange={(e) => setImportText(e.target.value)}
            placeholder="paste a manifest JSON (or choose a .json file). Validation checks schema/version, integrity, safety and model/tokenizer/knob/assets compatibility before writing a new local record."
            data-testid="nb-import-text"
          />
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <button type="button" className="btn primary" disabled={importBusy || !importText.trim()} onClick={() => void importManifest()} data-testid="nb-import">
              {importBusy ? "Validating…" : "Import manifest"}
            </button>
            <button type="button" className="btn" onClick={() => { setImportText(""); setImportError(null); setImportNotice(null); setLastImportVerified(null); }} data-testid="nb-import-clear">Clear</button>
            {lastImportVerified && <Pill tone="ok" testId="nb-import-verified">validated schema v{lastImportVerified.schema_version ? "1" : "?"} · compatibility/assets/integrity</Pill>}
          </div>
          {importError && <div className="error" role="alert" data-testid="nb-import-error">{importError}</div>}
          {importNotice && <div className="dbg-alert dbg-alert-info" role="status" data-testid="nb-import-notice">{importNotice}</div>}
        </div>
      </Card>

      <Card
        title="Parameter sweeps"
        hint="grid / seeded random · paired draws · cancel & resume"
        actions={<Pill tone="ghost">isolated snapshot clones</Pill>}
      >
        <div className="nb-note small">
          Sweeps vary only validated sampler controls on isolated clones of the captured live context snapshot. Model calculations (logits, logprobs, entropy) run in Python;
          aggregate means/std/CI, distributions and Pareto dominance are derived in Python from committed trials. Live context/cache/RNG are never mutated.
        </div>
        <div className="nb-row">
          <div className="seg" role="group" aria-label="Sweep mode">
            <button type="button" className={mode === "grid" ? "on" : ""} onClick={() => setMode("grid")} data-testid="nb-sweep-mode-grid">grid</button>
            <button type="button" className={mode === "random" ? "on" : ""} onClick={() => setMode("random")} data-testid="nb-sweep-mode-random">seeded random</button>
          </div>
          <label className="nb-field"><span className="label">trials (repeated seeds)</span><input className="input nb-num" type="number" min={1} max={8} value={trials} onChange={(e) => setTrials(e.target.value)} data-testid="nb-sweep-trials" /></label>
          <label className="nb-field"><span className="label">base seed</span><input className="input nb-num" type="number" value={seed} onChange={(e) => setSeed(e.target.value)} data-testid="nb-sweep-seed" /></label>
          <label className="nb-field"><span className="label">max new tokens</span><input className="input nb-num" type="number" min={1} max={32} value={maxNewTokens} onChange={(e) => setMaxNewTokens(e.target.value)} data-testid="nb-sweep-max-tokens" /></label>
          {mode === "random" && (
            <>
              <label className="nb-field"><span className="label">random points</span><input className="input nb-num" type="number" min={1} max={64} value={randomPoints} onChange={(e) => setRandomPoints(e.target.value)} data-testid="nb-sweep-points" /></label>
              <label className="nb-field"><span className="label">random seed</span><input className="input nb-num" type="number" value={randomSeed} onChange={(e) => setRandomSeed(e.target.value)} data-testid="nb-sweep-random-seed" /></label>
            </>
          )}
        </div>

        <div className="nb-axes" data-testid="nb-sweep-axes">
          {axes.map((ax, idx) => (
            <div className="nb-axis" key={`${idx}-${ax.control}`}>
              <select className="input nb-select" value={ax.control} onChange={(e) => patchAxis(idx, { control: e.target.value })} aria-label={`axis ${idx + 1} control`} data-testid={`nb-axis-control-${idx}`}>
                {CONTROL_OPTIONS.map((o) => <option key={o.v} value={o.v}>{o.l}</option>)}
              </select>
                <input
                className="input nb-axis-values mono"
                value={ax.valuesText}
                onChange={(e) => patchAxis(idx, { valuesText: e.target.value })}
                placeholder={mode === "random"
                  ? (CONTROL_OPTIONS.find((o) => o.v === ax.control)?.kind === "enum" ? "sample,greedy,mirostat (discrete; leave blank to use min..max for floats)" : "optional discrete values; blank = min..max")
                  : (CONTROL_OPTIONS.find((o) => o.v === ax.control)?.kind === "enum" ? "sample,greedy,mirostat" : "values: 0.2,0.8")}
                aria-label={`axis ${idx + 1} values`}
                aria-describedby={mode === "random" ? `${ids}-random` : undefined}
                data-testid={`nb-axis-values-${idx}`}
              />
            {mode === "random" && (
              <>
                <input className="input nb-num-sm mono" value={ax.minText} onChange={(e) => patchAxis(idx, { minText: e.target.value })} placeholder="min" aria-label={`axis ${idx + 1} min`} data-testid={`nb-axis-min-${idx}`} />
                <input className="input nb-num-sm mono" value={ax.maxText} onChange={(e) => patchAxis(idx, { maxText: e.target.value })} placeholder="max" aria-label={`axis ${idx + 1} max`} data-testid={`nb-axis-max-${idx}`} />
                <button type="button" className="btn sm ghost" onClick={() => patchAxis(idx, { valuesText: "" })} title="Clear discrete values to sample the min..max range" data-testid={`nb-axis-range-${idx}`}>range</button>
              </>
            )}
              <button type="button" className="btn sm ghost" disabled={axes.length <= 1} onClick={() => setAxes(axes.filter((_, i) => i !== idx))} data-testid={`nb-axis-remove-${idx}`}>remove</button>
            </div>
          ))}
          <button type="button" className="btn sm" onClick={addAxis} disabled={axes.length >= 6} data-testid="nb-axis-add">Add axis</button>
        </div>
        {mode === "random" && (
          <div id={`${ids}-random`} className="faint small">For random mode leave values blank to sample uniformly between min/max, or enter discrete values to sample from that list.</div>
        )}

        <div className="nb-objectives">
          {objectives.map((ob, i) => (
            <div className="nb-axis" key={i}>
              <label className="label small" htmlFor={`${ids}-objective-${i}`}>objective {i + 1}</label>
              <select id={`${ids}-objective-${i}`} aria-label={`objective ${i + 1} metric`} className="input nb-select" value={ob.metric} onChange={(e) => setObjectives(objectives.map((o, j) => j === i ? { ...o, metric: e.target.value } : o))} data-testid={`nb-objective-metric-${i}`}>
                {METRIC_OPTIONS.map((m) => <option key={m.v} value={m.v}>{m.l}</option>)}
              </select>
              <select aria-label={`objective ${i + 1} direction`} className="input nb-select-sm" value={ob.direction} onChange={(e) => setObjectives(objectives.map((o, j) => j === i ? { ...o, direction: e.target.value as "max" | "min" } : o))} data-testid={`nb-objective-direction-${i}`}>
                <option value="max">maximize</option>
                <option value="min">minimize</option>
              </select>
            </div>
          ))}
        </div>

        <div className="nb-row">
          <button type="button" className="btn" onClick={() => void previewSweep()} data-testid="nb-sweep-preview">Preview cost estimate</button>
          <button type="button" className="btn primary" disabled={sweepBusy} onClick={() => void startSweep()} data-testid="nb-sweep-start">{sweepBusy ? "Starting…" : "Start sweep"}</button>
          {estimate && (
            <Pill tone={estimate.within_budget === false ? "warn" : "ok"} testId="nb-sweep-budget">
              {estimate.points} points · {estimate.trials} trial(s) · {estimate.total_runs} runs · ≤{estimate.estimated_forward_tokens_upper_bound} token-forwards
            </Pill>
          )}
        </div>
        {estimate && (
          <div className="nb-panel nb-estimate" data-testid="nb-sweep-estimate">
            <div className="nb-kv small">
              <dt>cost estimate (derived)</dt>
              <dd>runs <b>{estimate.total_runs}</b> = {estimate.points} points × {estimate.trials} trial(s) · upper-bound forwards {estimate.estimated_forwards_upper_bound} · token-forwards bound {estimate.estimated_forward_tokens_upper_bound}</dd>
              <dt>paired draws</dt>
              <dd>within each trial all points share seed: {Array.isArray(estimate.seeds) ? estimate.seeds.join(", ") : "—"} · max_new_tokens {estimate.max_new_tokens}</dd>
              <dt>limits</dt>
              <dd className="mono">max_runs {estimate.limits?.max_runs} · max_points {estimate.limits?.max_points} · max_trials {estimate.limits?.max_trials} · max_forward_tokens {estimate.limits?.max_forward_tokens}</dd>
              <dt>within budget</dt>
              <dd>{estimate.within_budget === false ? `NO — ${(estimate.violations || []).map((v: AnyObj) => `${v.kind} ${v.requested}/${v.limit}`).join(", ")}` : "yes — all limits pass"}</dd>
            </div>
            <div className="faint small">{estimate.labels?.cost}</div>
          </div>
        )}
        {previewError && <div className="error" role="alert" data-testid="nb-sweep-preview-error">{previewError}</div>}
        {jobError && <div className="error" role="alert" data-testid="nb-sweep-error">{jobError}</div>}

        {job && (
          <div className="nb-panel" data-testid="nb-sweep-job">
            <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <b>Sweep job</b>
              <span className="mono small">{job.job_id}</span>
              <Pill tone={job.status === "completed" ? "ok" : job.status === "cancelled" ? "warn" : job.status === "failed" ? "danger" : "accent"} testId="nb-sweep-status">{job.status}</Pill>
              {job.stale_against_live && <Pill tone="warn" testId="nb-sweep-stale">binding differs from live now ({job.stale_reasons?.join(", ")})</Pill>}
              <button type="button" className="btn sm" disabled={job.status !== "running" && job.status !== "queued"} onClick={() => void cancelSweep()} data-testid="nb-sweep-cancel">Cancel</button>
              <button type="button" className="btn sm" disabled={!job.job?.can_resume} onClick={() => void resumeSweep()} data-testid="nb-sweep-resume">Resume</button>
              <button type="button" className="btn sm" onClick={() => void downloadResults("csv")} data-testid="nb-sweep-csv">Download CSV</button>
              <button type="button" className="btn sm" onClick={() => void downloadResults("json")} data-testid="nb-sweep-json">Download JSON</button>
            </div>
            <div className="nb-kv small">
              <dt>progress</dt>
              <dd data-testid="nb-sweep-progress">{job.job?.progress?.completed_units ?? 0} / {job.job?.progress?.total_units ?? 0} units committed · resume count {job.job?.resume_count ?? 0} · partial: {String(!!job.result?.partial)}</dd>
              <dt>staged frontier</dt>
              <dd data-testid="nb-sweep-staged"><b>{job.staged_count}</b> planned units not yet committed {job.staged_frontier?.length ? `[${job.staged_frontier.join(", ")}]` : ""}</dd>
              <dt>committed frontier</dt>
              <dd data-testid="nb-sweep-committed"><b>{job.committed_count}</b> completed units stored {job.committed_frontier?.length ? `[${job.committed_frontier.join(", ")}]` : ""}</dd>
              <dt>captured binding</dt>
              <dd className="mono small">run {job.binding?.run_id} · branch {job.binding?.branch} · session rev {job.binding?.session_revision} · model {short(job.binding?.model_fingerprint, 18)} · {job.binding?.framing}</dd>
            </div>
            {job.job?.error && <div className="error small">job error: {job.job.error.message}</div>}
          </div>
        )}

        {result && (
          <div className="nb-results" data-testid="nb-sweep-results">
            <div className="nb-section-title">Committed results · {result.status} {result.partial ? "(partial; resume to finish staged units)" : "(complete)"}</div>
            <div className="nb-charts">
              <DistributionChart metric={primaryMetric} data={result.distributions?.[primaryMetric]} />
              <DistributionChart metric={secondMetric} data={result.distributions?.[secondMetric]} />
              <UncertaintyChart result={result} metric={primaryMetric} />
              <ParetoChart result={result} />
            </div>

            <div className="scroll-x">
              <table className="t nb-table" data-testid="nb-points-table">
                <thead>
                  <tr>
                    <th>point</th>
                    <th>controls</th>
                    <th>{primaryMetric} mean ± 95% CI</th>
                    <th>{secondMetric} mean ± 95% CI</th>
                    <th>trials</th>
                    <th>pareto</th>
                  </tr>
                </thead>
                <tbody>
                  {(result.points || []).map((p: AnyObj) => {
                    const a = p.metrics?.[primaryMetric];
                    const b = p.metrics?.[secondMetric];
                    const frontier = new Set(result.pareto?.frontier || []);
                    return (
                      <tr key={p.point_id}>
                        <td className="mono">{p.point_id}</td>
                        <td className="mono small">{p.label}</td>
                        <td className="num">{a?.n ? `${numText(a.mean, 4)}${Array.isArray(a.ci95) ? ` ± ${numText((a.ci95[1] - a.ci95[0]) / 2, 4)}` : ""}` : "—"}</td>
                        <td className="num">{b?.n ? `${numText(b.mean, 4)}${Array.isArray(b.ci95) ? ` ± ${numText((b.ci95[1] - b.ci95[0]) / 2, 4)}` : ""}` : "—"}</td>
                        <td className="num">{p.trials_committed}/{p.trials_planned}</td>
                        <td>{frontier.has(p.point_id) ? <Pill tone="ok">frontier</Pill> : p.trials_committed ? <Pill>dominated</Pill> : <Pill tone="ghost">staged</Pill>}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="nb-section-title">Exact committed trial runs & links</div>
            <div className="scroll-x">
              <table className="t nb-table" data-testid="nb-trials-table">
                <thead>
                  <tr>
                    <th>run link</th>
                    <th>point / trial</th>
                    <th>seed</th>
                    <th>metrics</th>
                    <th>output (sampled)</th>
                  </tr>
                </thead>
                <tbody>
                  {trialsList.map((t: AnyObj) => (
                    <tr key={t.run_id} className={`click${selectedTrial?.run_id === t.run_id ? " sel" : ""}`} onClick={() => setSelectedTrial(t)} data-testid="nb-trial-row" data-run-id={t.run_id}>
                      <td>
                        <a
                          href={t.run_link?.hash || "#"}
                          className="mono small"
                          data-testid="nb-trial-link"
                          onClick={(e) => { e.preventDefault(); setSelectedTrial(t); try { window.history.replaceState(null, "", t.run_link?.hash || ""); } catch {} }}
                        >{t.run_id}</a>
                        <div className="faint small mono">{t.run_link?.hash}</div>
                      </td>
                      <td className="mono small">{t.point_id} · t{t.trial_index} · {t.overrides ? Object.entries(t.overrides).map(([k, v]) => `${k}=${v}`).join(",") : ""}</td>
                      <td className="num">{t.seed}<div className="faint small">paired</div></td>
                      <td className="mono small">
                        lp {numText(t.metrics?.mean_logprob, 4)} · ent {numText(t.metrics?.mean_entropy_bits, 3)}b · len {t.metrics?.length}
                      </td>
                      <td className="mono small">{t.output_text || "(empty)"} {t.stop_reason === "eos" ? "· EOS" : ""}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {selectedTrial && (
              <div className="nb-panel" data-testid="nb-trial-detail">
                <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                  <b>Exact run link</b>
                  <span className="mono small">{selectedTrial.run_id}</span>
                  <a href={selectedTrial.run_link?.hash || "#"} className="mono small" onClick={(e) => { e.preventDefault(); try { window.history.replaceState(null, "", selectedTrial.run_link?.hash || ""); } catch {} }}>{selectedTrial.run_link?.hash}</a>
                  <Pill tone="ghost">sampled tokens · Python model metrics</Pill>
                </div>
                <div className="nb-kv small">
                  <dt>binding</dt>
                  <dd className="mono">run {selectedTrial.run_link?.baseline_binding?.run_id} · branch {selectedTrial.run_link?.baseline_binding?.branch} · session rev {selectedTrial.run_link?.baseline_binding?.session_revision} · model {short(selectedTrial.run_link?.baseline_binding?.model_fingerprint, 20)}</dd>
                  <dt>resolved controls</dt>
                  <dd className="mono">{Object.entries(selectedTrial.resolved_controls || {}).map(([k, v]) => `${k}=${v}`).join(" · ")}</dd>
                  <dt>output / tokens</dt>
                  <dd className="mono">{selectedTrial.output_text || "(empty)"} · {Array.isArray(selectedTrial.tokens) ? selectedTrial.tokens.map((tk: AnyObj) => `${tk.id}:${tk.text}(lp ${numText(tk.logprob, 3)}, H ${numText(tk.entropy_bits, 3)}b)`).join(" ") : ""}</dd>
                  <dt>metrics</dt>
                  <dd className="mono">{Object.entries(selectedTrial.metrics || {}).map(([k, v]) => `${k}=${numText(v, 5)}`).join(" · ")}</dd>
                </div>
              </div>
            )}
            <div className="faint small">{result.labels?.sampled} {result.labels?.frontier}</div>
          </div>
        )}
      </Card>
    </div>
  );
}
