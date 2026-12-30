import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { Card, Field } from "../components/ui";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error;
  const reason = err?.details?.reason ? ` (${err.details.reason})` : "";
  return `${err?.code || "error"}${reason}: ${err?.message || e?.message || e || "request failed"}`;
}

function shortHash(v: any, n = 24): string {
  const s = String(v ?? "");
  return s.length > n ? `${s.slice(0, n)}…` : (s || "—");
}

/** Ticket 41 builder sidebar: bind a trained vocab export and pick an explicit weight policy. */
export function BuilderBindingPanel({
  spec,
  exportId,
  policy,
  onSelect,
  onPolicyChange,
  onApplySpec,
}: {
  spec: AnyRec | null;
  exportId: string;
  policy: string;
  onSelect: (exportId: string, info: AnyRec | null) => void;
  onPolicyChange: (policy: string) => void;
  onApplySpec: (patch: AnyRec) => void;
}) {
  const [exportsList, setExportsList] = useState<AnyRec[]>([]);
  const [binding, setBinding] = useState<AnyRec | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const loadExports = useCallback(async () => {
    try {
      const r = await api.get<AnyRec>("/vocab/state");
      setExportsList(r.exports || []);
      setError(null);
    } catch (e: any) {
      setError(errText(e));
    }
  }, []);

  useEffect(() => {
    void loadExports();
  }, [loadExports]);

  useEffect(() => {
    let alive = true;
    if (!exportId) {
      setBinding(null);
      return () => { alive = false; };
    }
    setLoading(true);
    api.get<AnyRec>(`/vocab/exports/${encodeURIComponent(exportId)}/binding`)
      .then((r) => {
        if (!alive) return;
        setBinding(r);
        onSelect(exportId, r);
        setError(null);
      })
      .catch((e: any) => {
        if (!alive) return;
        setBinding(null);
        onSelect(exportId, null);
        setError(errText(e));
      })
      .finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [exportId]);

  const family = String(spec?.family || "");
  const compatibleTemplates: string[] = binding?.compatible_templates_by_family?.[family] || [];
  const active = binding?.active || {};
  const policyRequired = !!exportId && !policy;

  const applyBinding = () => {
    if (!binding || !spec) return;
    const currentTemplate = String(spec.tokenizer_template || "");
    const template = compatibleTemplates.includes(currentTemplate)
      ? currentTemplate
      : (compatibleTemplates[0] || "");
    const patch: AnyRec = {
      vocab_size: Math.max(Number(spec.vocab_size) || 0, Number(binding.effective_vocab) || 0),
    };
    if (template) patch.tokenizer_template = template;
    onApplySpec(patch);
  };

  return (
    <Card title="Vocabulary binding" hint="optional: bind a trained byte-level BPE tokenizer" actions={
      <button type="button" className="btn sm ghost" data-testid="builder-vocab-refresh" onClick={() => void loadExports()}>Refresh exports</button>
    }>
      <div data-testid="builder-vocab-panel">
        <Field label="Trained vocabulary export">
          <select
            className="input"
            aria-label="Trained vocabulary export"
            data-testid="builder-vocab-export-select"
            value={exportId}
            onChange={(e) => { onPolicyChange(""); onSelect(e.target.value, null); }}
          >
            <option value="">— byte vocabulary (zero merges, default) —</option>
            {exportsList.map((e) => (
              <option key={e.export_id} value={e.export_id}>
                {e.export_id} · {e.effective_vocab} ids · {e.merge_count} merges · {shortHash(e.fingerprint, 18)}
              </option>
            ))}
          </select>
        </Field>
        {exportsList.length === 0 && (
          <p className="faint small" data-testid="builder-vocab-empty">No trained exports yet. Export one in Training, under “Learn where to cut the text”, then return here to bind it.</p>
        )}
        {loading && <p className="faint small">Reading binding info…</p>}
        {error && <div className="error small" role="alert" data-testid="builder-vocab-error">{error}</div>}
        {binding && (
          <div className="small" data-testid="builder-vocab-binding-info" style={{ marginTop: 8 }}>
            <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
              <span className="pill accent">{binding.effective_vocab} token ids</span>
              <span className="pill">{binding.merge_count} merges</span>
              <span className="pill">required vocab_size ≥ {binding.required_vocab_size}</span>
              <span className="pill mono">{shortHash(binding.fingerprint, 22)}</span>
            </div>
            <div style={{ marginTop: 6 }}>
              specials <span className="mono">{JSON.stringify(binding.special_ids)}</span> · compliant templates for {family || "selected family"}: <span className="mono">{compatibleTemplates.length ? compatibleTemplates.join(", ") : "none"}</span>
            </div>
            {compatibleTemplates.length === 0 && family && (
              <div className="small" style={{ color: "var(--danger, #b91c1c)", marginTop: 4 }}>
                This export's special IDs do not match any template supported by family {family}. Train/export with matching reserved symbols or pick a compatible family.
              </div>
            )}
            <div style={{ marginTop: 6 }} data-testid="builder-vocab-active">
              active model: {active.loaded ? (
                <>
                  <b className="mono">{active.model_id}</b> · vocab {active.vocab_size} · {active.matches_export_tokenizer ? <span className="pill ok">tokenizer matches export</span> : <span className="pill warn">weights/tokenizer differ from export</span>}
                  {active.has_builder_spec ? <span> · built model spec available{active.can_row_remap ? " (row remap possible)" : ""}</span> : <span> · not a built-from-scratch model (row remap unavailable)</span>}
                </>
              ) : "none loaded"}
            </div>
            {active.loaded && !active.matches_export_tokenizer && (
              <div className="small" style={{ marginTop: 4 }}>
                Binding this vocabulary changes token rows; you must explicitly choose <b>reinitialize</b> (fresh random weights) or <b>row_remap</b> (copy matching old rows, initialize new ones). Nothing is silently reshaped.
              </div>
            )}
            <div className="row" style={{ marginTop: 8, flexWrap: "wrap" }}>
              <button
                type="button"
                className="btn sm"
                data-testid="builder-vocab-apply-spec"
                disabled={!compatibleTemplates.length}
                onClick={applyBinding}
              >
                Apply binding requirements to spec
              </button>
              <span className="faint small">sets vocab_size ≥ {binding.required_vocab_size} and a compatible template</span>
            </div>
          </div>
        )}
        {exportId && (
          <Field label="Explicit weights policy (required for binding)">
            <select
              className="input"
              aria-label="Vocabulary binding weights policy"
              data-testid="builder-vocab-policy"
              value={policy}
              onChange={(e) => onPolicyChange(e.target.value)}
            >
              <option value="">— choose reinitialize or row_remap —</option>
              <option value="reinitialize">reinitialize — fresh random weights for the new vocabulary</option>
              <option value="row_remap">row_remap — preserve active built-model rows by matching token pieces</option>
            </select>
          </Field>
        )}
        {policyRequired && (
          <div className="dbg-alert dbg-alert-warn small" role="status" data-testid="builder-vocab-policy-required">
            Explicit weights policy required before creating a model with this trained vocabulary.
          </div>
        )}
        {exportId && (
          <div className="row" style={{ marginTop: 6 }}>
            <button type="button" className="btn sm ghost" data-testid="builder-vocab-clear" onClick={() => { onPolicyChange(""); onSelect("", null); }}>Clear vocabulary binding</button>
          </div>
        )}
      </div>
    </Card>
  );
}
