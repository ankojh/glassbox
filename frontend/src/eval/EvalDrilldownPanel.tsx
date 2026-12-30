import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card, ErrorBox, Loading } from "../components/ui";

type AnyRec = Record<string, any>;

function numText(v: any, digits = 5): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e6 || a < 1e-4) return n.toExponential(Math.max(2, digits - 3));
  return Number(n.toPrecision(digits)).toString();
}

function errText(e: any): string {
  const err = e?.data?.error || e?.error;
  const reason = err?.details?.reason ? ` (${err.details.reason})` : "";
  return `${err?.code || "error"}${reason}: ${err?.message || e?.data?.detail || e?.message || e || "request failed"}`;
}

function shortHash(v: any, n = 18): string {
  const s = String(v || "");
  if (!s) return "—";
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

export function EvalDrilldownPanel() {
  const drill = useLab((s) => s.evalDrilldown);
  const setDrill = useLab((s) => s.setEvalDrilldown);
  const setDebug = useLab((s) => s.setDebug);
  const setTab = useLab((s) => s.setTab);
  const [data, setData] = useState<AnyRec | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const key = drill ? JSON.stringify([
    drill.checkpoint_id, drill.dataset_id, drill.expected_revision, drill.split,
    drill.confirm_final_test, drill.config, drill.example_index, drill.position,
  ]) : "";

  useEffect(() => {
    if (!drill) { setData(null); setError(null); return; }
    let cancelled = false;
    setLoading(true);
    setError(null);
    setNotice(null);
    const body: AnyRec = {
      checkpoint_id: drill.checkpoint_id,
      dataset_id: drill.dataset_id,
      split: drill.split,
      config: drill.config || {},
      example_index: drill.example_index,
      position: drill.position,
    };
    if (drill.expected_revision !== null && drill.expected_revision !== undefined) body.expected_revision = drill.expected_revision;
    if (drill.confirm_final_test) body.confirm_final_test = true;
    api.post<AnyRec>("/eval/drilldown", body)
      .then((res) => { if (!cancelled) setData(res); })
      .catch((e) => { if (!cancelled) setError(errText(e)); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [key]);

  const useAsPrompt = useCallback(() => {
    const text = data?.position?.context_text;
    if (typeof text !== "string" || !text) {
      setError("No decoded context text is available for this position.");
      return;
    }
    setDebug({ promptDraft: text, promptMode: "raw" });
    setNotice("Copied the exact scored prefix into the Debug prompt draft (nothing was started; press Start control to step it).");
    setTab("debug");
  }, [data, setDebug, setTab]);

  const loadWeights = useCallback(async () => {
    if (!drill || busy) return;
    setBusy("load");
    setError(null);
    setNotice(null);
    try {
      const r = await api.post<AnyRec>(`/checkpoints/${encodeURIComponent(drill.checkpoint_id)}/reopen`, {});
      try {
        const info = await api.get<AnyRec>("/info");
        useLab.getState().set({ info: info as any });
      } catch {}
      setNotice(`Loaded checkpoint ${drill.checkpoint_id} weights into the active model at revision ${r.model_revision ?? "?"}. Evaluation itself never did this; this explicit click changed the live model revision for Debug inspection.`);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, [drill, busy]);

  if (!drill) return null;
  const pos = data?.position || {};
  const sel = data?.selected || {};
  const topLogits: AnyRec[] = sel.top_logits || [];
  const windowTokens: AnyRec[] = data?.window_tokens || [];

  return (
    <Card
      title="Evaluation drilldown"
      hint={`checkpoint ${drill.checkpoint_name || drill.checkpoint_id} · example ${drill.example_index} · position ${drill.position}`}
      actions={<button type="button" className="btn sm ghost" data-testid="eval-drilldown-clear" onClick={() => setDrill(null)}>Close drilldown</button>}
    >
      <div data-testid="eval-drilldown-panel">
        <p className="small" style={{ marginTop: 0 }}>
          Exact Python forward for one worst/evaluated position using the saved snapshot in a private shadow model. Bound to{" "}
          <span className="mono">{drill.checkpoint_id}</span>, dataset <span className="mono">{drill.dataset_id}</span> rev {drill.expected_revision ?? "current"}, split <b>{drill.split}</b>.
          {drill.source === "comparison" && <> Comparison delta vs <span className="mono">{drill.baseline_checkpoint_id || "baseline"}</span>: <b className="num">{numText(drill.delta_nll)}</b> nats (candidate − baseline).</>}
        </p>
        {loading && <Loading on label="recomputing exact position…" />}
        <ErrorBox error={error} />
        {notice && <div className="pill ok" role="status" style={{ display: "block", whiteSpace: "normal", marginTop: 6 }}>{notice}</div>}
        {data && (
          <>
            <div className="row small" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }}>
              <span className="pill">row <span className="mono">{pos.row_id}</span></span>
              <span className="pill">window {pos.window_index ?? "—"} / {pos.window_count ?? "—"}</span>
              <span className="pill">input token <b className="mono">{pos.input_id}</b> {JSON.stringify(pos.input_text || "")}</span>
              <span className="pill accent">target <b className="mono">{pos.label_id}</b> {JSON.stringify(pos.label_text || "")}</span>
              <span className="pill">NLL <b className="num">{numText(pos.nll)}</b></span>
              <span className="pill">p(target) <b className="num">{numText(pos.target_probability)}</b></span>
              <span className="pill">rank <b className="num">{pos.target_rank ?? "—"}</b></span>
              {pos.scored_utf8_bytes !== null && pos.scored_utf8_bytes !== undefined && <span className="pill">byte span {pos.scored_utf8_bytes} B</span>}
              {data.state_safety?.rng_unchanged && <span className="pill ok">RNG unchanged</span>}
              {data.live_state_safety?.live_weights_unchanged && <span className="pill ok">live weights unchanged</span>}
            </div>
            <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 8 }}>
              <button type="button" className="btn sm" data-testid="eval-drilldown-use-prompt" disabled={!pos.context_text} onClick={useAsPrompt}>Use prefix as Debug prompt</button>
              <button type="button" className="btn sm primary" data-testid="eval-drilldown-load-weights" disabled={!!busy} onClick={() => void loadWeights()}>Load checkpoint into Debug (explicit)</button>
              <span className="faint small">Evaluation does not mutate live weights; loading weights is an explicit user action that bumps the model revision.</span>
            </div>
            <div className="grid2" style={{ marginTop: 10, alignItems: "start" }}>
              <div>
                <span className="label">Scored context prefix</span>
                <div className="mono small" style={{ whiteSpace: "pre-wrap", wordBreak: "break-word", background: "var(--bg-2, rgba(127,127,127,.08))", padding: 8, borderRadius: 6, maxHeight: 160, overflow: "auto" }}>
                  {pos.context_text || "—"}
                </div>
                <div className="small" style={{ marginTop: 6 }}>
                  raw target logit <b className="num">{numText(sel.target_logit)}</b> · logsumexp <b className="num">{numText(sel.stable_logsumexp?.logsumexp)}</b> · target logprob <b className="num">{numText(sel.target_logprob)}</b>
                </div>
                <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse", marginTop: 8 }}>
                  <thead><tr><th align="left">top logits at this exact row</th><th align="right">logit</th><th align="right">prob</th><th align="left">token</th></tr></thead>
                  <tbody>
                    {topLogits.map((t) => (
                      <tr key={t.id} className={Number(t.id) === Number(pos.label_id) ? "sel-row" : ""}>
                        <td className="mono">{t.id}</td>
                        <td align="right" className="mono">{numText(t.logit)}</td>
                        <td align="right" className="mono">{numText(t.prob)}</td>
                        <td>{JSON.stringify(t.text)} <span className="faint mono">{t.piece}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table></div>
              </div>
              <div>
                <span className="label">Window tokens ({windowTokens.length} shown, target marked)</span>
                <div className="small" style={{ maxHeight: 260, overflow: "auto", border: "1px solid var(--border)", borderRadius: 6, marginTop: 4 }}>
                  <table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
                    <thead><tr><th align="left">#</th><th align="left">id</th><th align="left">text</th><th align="left">role / kind</th></tr></thead>
                    <tbody>
                      {windowTokens.map((t) => (
                        <tr key={t.index} className={t.is_target ? "sel-row" : ""} style={t.is_target ? { fontWeight: 700 } : undefined}>
                          <td className="mono">{t.index}</td>
                          <td className="mono">{t.id}</td>
                          <td>{JSON.stringify(t.text)} <span className="faint mono">{t.piece}</span></td>
                          <td className="faint">{t.role} / {t.kind}{t.is_target ? " · TARGET" : ""}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="faint small" style={{ marginTop: 6 }}>
                  Binding: checkpoint <span className="mono">{data.subject?.checkpoint_id}</span> step {data.subject?.step ?? "—"} · weights {shortHash(data.subject?.weights_digest, 22)} · dataset rev {data.dataset?.dataset_revision} · fp {shortHash(data.dataset?.evaluation_rows_fingerprint, 22)} · config seq {data.config?.sequence_length} stride {data.config?.stride} truncation {String(data.config?.truncation)} add_bos {String(data.config?.add_bos)} add_eos {String(data.config?.add_eos)}.
                </p>
              </div>
            </div>
          </>
        )}
      </div>
    </Card>
  );
}
