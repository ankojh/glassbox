import React, { useMemo } from "react";
import type { ControlSnapshot } from "../control";
import { useLab } from "../store";
import {
  Fields,
  PendingBlock,
  PrimitiveValue,
  RenderedPromptView,
  RevisionStamp,
  ValueKindChip,
  ValueTree,
  fmtClock,
  fmtMs,
  fmtNumber,
  showWs,
} from "./widgets";

export type ViewMode = "live" | "recorded" | "progress" | "pending" | "last";

function stampKind(mode: ViewMode): "live" | "recorded" | "progress" | "last" {
  if (mode === "recorded") return "recorded";
  if (mode === "progress") return "progress";
  if (mode === "pending" || mode === "last") return "last";
  return "live";
}

function tokenTextLookup(snap: ControlSnapshot | null) {
  const map = new Map<number, string>();
  const enc = snap?.run?.prompt?.encoding;
  if (enc?.tokens) for (const t of enc.tokens) if (!map.has(t.id)) map.set(t.id, t.text || t.piece);
  const out = snap?.run?.output?.tokens;
  if (out) for (const t of out) map.set(t.id, t.text || t.piece);
  const pd = snap?.run?.pass_detail;
  if (pd) for (const t of pd.tokens as any[]) if (t.text && !map.has(t.id)) map.set(t.id, String(t.text));
  return map;
}

// ------------------------------------------------------------------ prompt
export function PromptPanel({ snapshot, mode }: { snapshot: ControlSnapshot | null; mode: ViewMode }) {
  const debug = useLab((s) => s.debug);
  const setDebug = useLab((s) => s.setDebug);
  const prompt = snapshot?.run?.prompt;
  const enc = prompt?.encoding;
  const rendered = prompt?.rendered;
  const compose = prompt?.compose as any;
  const tokens = enc?.tokens ?? [];
  const units = enc?.source_units ?? [];
  const selTok = debug.selToken != null && tokens[debug.selToken] ? tokens[debug.selToken] : null;
  const selWord = debug.selWord != null && units[debug.selWord] ? units[debug.selWord] : null;
  const outputTokens = snapshot?.run?.output?.tokens ?? [];
  const passDetail = snapshot?.run?.pass_detail;
  const passIndices = new Set<number>((passDetail?.pending_indices as number[] | undefined) ?? []);
  const passUids = new Set<number>(((passDetail?.tokens as any[] | undefined) ?? []).map((t) => t.uid));

  if (!snapshot) return null;

  const pickToken = (i: number) => {
    const t = tokens[i];
    let word = debug.selWord;
    if (t) {
      const wi = units.findIndex((u) => u.token_indices.includes(t.index));
      if (wi >= 0) word = wi;
    }
    setDebug({ selToken: i, selWord: word, selOutputToken: null });
  };
  const pickWord = (i: number) => {
    const u = units[i];
    const first = u?.token_indices?.[0];
    setDebug({ selWord: i, ...(first != null ? { selToken: first } : {}), selOutputToken: null });
  };

  if (!prompt) {
    return (
      <section className="card dbg-card" aria-label="Pinned prompt">
        <div className="card-head">
          <h3>Pinned prompt</h3>
          <RevisionStamp snapshot={snapshot} kind={stampKind(mode)} />
        </div>
        <p className="faint">This control has no submitted prompt (legacy pending pass).</p>
      </section>
    );
  }

  const specialRaw = enc?.special_tokens?.raw?.length ?? 0;
  const specialChat = enc?.special_tokens?.chat?.length ?? 0;
  const chatComposeText =
    compose?.mode === "raw"
      ? String(compose.raw ?? "")
      : Array.isArray(compose?.messages)
        ? compose.messages.map((m: any, i: number) => (
            <div key={i} className="row dbg-msg-row">
              <span className="pill">{m.role}</span>
              <span className="mono">{m.content}</span>
            </div>
          ))
        : null;

  return (
    <section className="card dbg-card" aria-label="Pinned prompt">
      <div className="card-head">
        <h3>
          Pinned prompt
          <span className="pill accent">{prompt.compose ? "submitted" : "pending"}</span>
          {rendered?.mode && <span className="pill">{rendered.mode}</span>}
          {rendered?.default_system_applied && <span className="pill">default system applied</span>}
          {rendered?.template_mismatch && <span className="pill warn">template mismatch</span>}
          {rendered?.mapping_approximate && <span className="pill warn">mapping approximate</span>}
        </h3>
        <div className="row">
          <span className="faint">tokenizer input · metadata</span>
          <RevisionStamp snapshot={snapshot} kind={stampKind(mode)} />
        </div>
      </div>

      {rendered ? (
        <div className="dbg-prompt-block">
          <div className="dbg-subhead">
            <span>Rendered text</span>
            <span className="faint">
              {String(rendered.rendered_text ?? "").length} chars · {rendered.segments?.length ?? 0} source segments ·{" "}
              {rendered.template_spans?.length ?? 0} template spans
            </span>
          </div>
          <RenderedPromptView
            rendered={rendered}
            wordSpan={selWord ? [selWord.rendered_span[0], selWord.rendered_span[1]] : null}
            tokenSpan={selTok ? [selTok.rendered_span[0], selTok.rendered_span[1]] : null}
          />
          <div className="row dbg-legend-row">
            <span className="faint">
              <span className="dbg-swatch dbg-swatch-content" /> content
            </span>
            <span className="faint">
              <span className="dbg-swatch dbg-swatch-template" /> template
            </span>
            <span className="faint">
              <span className="dbg-swatch dbg-swatch-special" /> special token
            </span>
            <span className="faint">
              <span className="dbg-swatch dbg-swatch-word" /> selected word
            </span>
          </div>
        </div>
      ) : (
        <div className="dbg-prompt-block">
          <div className="dbg-subhead">
            <span>Prompt before template</span>
            <span className="faint">rendered text is pending — step template</span>
          </div>
          <div className="dbg-compose-preview">
            {compose ? chatComposeText : <span className="faint">compose pending…</span>}
          </div>
        </div>
      )}

      {enc ? (
        <>
          <div className="row dbg-meta-row">
            <span className="pill">encoder {enc.encoder}</span>
            <span className="pill">mode {enc.mode}</span>
            <span className="pill">ids {enc.ids.length}</span>
            <span className="pill" title="Special tokens that appeared in raw text">
              raw specials {specialRaw}
            </span>
            <span className="pill" title="Special tokens inserted by chat template">
              chat specials {specialChat}
            </span>
            {enc.ambiguous_tokens?.length > 0 && (
              <span className="pill warn">ambiguous tokens {enc.ambiguous_tokens.length}</span>
            )}
            {enc.ambiguous_byte_tokens?.length > 0 && (
              <span className="pill warn">byte-ambiguous {enc.ambiguous_byte_tokens.length}</span>
            )}
            {enc.ambiguous_template_tokens?.length > 0 && (
              <span className="pill warn">template-ambiguous {enc.ambiguous_template_tokens.length}</span>
            )}
            <span className="faint">{enc.source_segments?.length ?? 0} source segments</span>
          </div>

          <div className="dbg-subhead">
            <span>Token strip</span>
            <span className="faint">
              Click a prompt token to select it for inspection and Step token. Generated tokens are appended on the right.
            </span>
          </div>
          <div className="dbg-tok-strip" role="group" aria-label="Prompt token strip">
            {tokens.length === 0 && <span className="faint">(no encoded prompt tokens)</span>}
            {tokens.map((t, i) => {
              const cls = [
                "dbg-tok",
                debug.selToken === i ? "sel" : "",
                selWord && selWord.token_indices.includes(t.index) ? "wordhit" : "",
                passIndices.has(t.index) || (t.uid != null && passUids.has(t.uid)) ? "inpass" : "",
                t.cached ? "cached" : "",
                t.special ? "special" : "",
                t.template ? "template" : "",
                t.ambiguous ? "ambiguous" : "",
              ]
                .filter(Boolean)
                .join(" ");
              return (
                <button
                  key={`${t.index}-${t.id}`}
                  type="button"
                  className={cls}
                  data-dbg-focus={`dbg-tok-${i}`}
                  aria-pressed={debug.selToken === i}
                  title={[
                    `token #${t.index + 1} · id ${t.id}`,
                    `text ${JSON.stringify(t.text)} · piece ${JSON.stringify(t.piece)}`,
                    `offsets [${t.offsets[0]}, ${t.offsets[1]}) · rendered [${t.rendered_span[0]}, ${t.rendered_span[1]})`,
                    `source ${t.source}${t.source_span ? ` [${t.source_span[0]}, ${t.source_span[1]})` : ""}`,
                    t.uid != null ? `uid ${t.uid}` : "uid pending",
                    t.position != null ? `position ${fmtNumber(t.position)}` : null,
                    t.cached ? "cached" : "not cached",
                    t.special ? `special ${t.special_kind} · ${t.special_source}` : null,
                    t.ambiguous ? `ambiguous: ${(t.ambiguous_reasons || []).join(", ")}` : null,
                  ]
                    .filter(Boolean)
                    .join("\n")}
                  onClick={() => pickToken(i)}
                  onFocus={() => setDebug({ focusId: `dbg-tok-${i}` })}
                >
                  <span className="dbg-tok-main">{showWs(t.text || t.piece)}</span>
                  <span className="dbg-tok-sub">
                    #{t.index} · id {t.id}
                  </span>
                  <span className="dbg-tok-flags">
                    {t.special && <em title={`special ${t.special_kind}: ${t.special_source}`}>{t.special_kind || "special"}</em>}
                    {t.template && <em title="overlaps template">tpl</em>}
                    {t.ambiguous && <em className="warnflag" title={(t.ambiguous_reasons || []).join(", ")}>amb</em>}
                    {t.cached && <em title="already cached">kv</em>}
                  </span>
                </button>
              );
            })}
            {outputTokens.length > 0 && (
              <>
                <span className="dbg-tok-divider" aria-hidden="true">
                  →
                </span>
                <span className="dbg-tok-group-label">generated</span>
                {outputTokens.map((t, i) => (
                  <button
                    key={`out-${t.index}-${t.uid}`}
                    type="button"
                    className={`dbg-tok dbg-tok-gen ${debug.selOutputToken === i ? "sel" : ""} ${t.ambiguous_bytes ? "ambiguous" : ""}`}
                    data-dbg-focus={`dbg-outtok-${i}`}
                    aria-pressed={debug.selOutputToken === i}
                    title={`generated token #${t.index + 1} · uid ${t.uid} · id ${t.id} · position ${fmtNumber(t.position)} · ${t.manual ? "manual" : "sampled"}`}
                    onClick={() => setDebug({ selOutputToken: i })}
                    onFocus={() => setDebug({ focusId: `dbg-outtok-${i}` })}
                  >
                    <span className="dbg-tok-main">{showWs(t.text || t.piece)}</span>
                    <span className="dbg-tok-sub">
                      #{t.index + 1} · id {t.id}
                    </span>
                    <span className="dbg-tok-flags">
                      {t.special && <em>special</em>}
                      {t.manual && <em>manual</em>}
                      {t.ambiguous_bytes && <em className="warnflag">bytes?</em>}
                    </span>
                  </button>
                ))}
              </>
            )}
          </div>
          <div className="row dbg-legend-row">
            <span className="faint">
              <span className="dbg-dot dbg-dot-inpass" /> in current pass
            </span>
            <span className="faint">
              <span className="dbg-dot dbg-dot-cached" /> cached
            </span>
            <span className="faint">
              <span className="dbg-dot dbg-dot-ambiguous" /> ambiguous mapping
            </span>
            <span className="faint">hover a token for offsets, UID, position and flags</span>
          </div>

          {selTok && (
            <div className="dbg-inline-detail" aria-label="Selected token details">
              <div className="dbg-subhead">
                <span>
                  Selected token #{selTok.index + 1} · id {selTok.id} · <span className="chip-tok">{showWs(selTok.text || selTok.piece)}</span>
                </span>
                <span className="faint">
                  source {selTok.source}
                  {selTok.uid != null ? ` · uid ${selTok.uid}` : ""}
                  {selTok.position != null ? ` · pos ${fmtNumber(selTok.position)}` : ""}
                </span>
              </div>
              <Fields
                items={[
                  { label: "piece / text", value: `${JSON.stringify(selTok.piece)} / ${JSON.stringify(selTok.text)}`, mono: true },
                  { label: "offsets", value: `[${selTok.offsets[0]}, ${selTok.offsets[1]})`, mono: true },
                  { label: "rendered span", value: `[${selTok.rendered_span[0]}, ${selTok.rendered_span[1]})`, mono: true },
                  { label: "source span", value: selTok.source_span ? `[${selTok.source_span[0]}, ${selTok.source_span[1]})` : "—", mono: true },
                  { label: "uid / position", value: `${selTok.uid ?? "pending"} / ${selTok.position != null ? fmtNumber(selTok.position) : "pending"}` },
                  {
                    label: "consumes / predicts",
                    value: `${selTok.consuming_position != null ? fmtNumber(selTok.consuming_position) : "—"} → ${selTok.predicting_position != null ? fmtNumber(selTok.predicting_position) : "—"}`,
                  },
                  { label: "cached / context source", value: `${selTok.cached ? "yes" : "no"} / ${selTok.context_source ?? "—"}` },
                  { label: "special", value: selTok.special ? `${selTok.special_kind} (${selTok.special_source})` : "no" },
                  { label: "template / ambiguous", value: `${selTok.template ? "template" : "content"} / ${selTok.ambiguous ? (selTok.ambiguous_reasons || []).join(", ") || "yes" : "no"}` },
                ]}
              />
            </div>
          )}

          <div className="dbg-word-head">
            <div className="dbg-subhead">
              <span>Source words & whitespace</span>
              <span className="faint">Each unit maps to every overlapping token; words spanning several tokens show all of them.</span>
            </div>
            <label className="dbg-inline-label">
              <span className="faint">Word target</span>
              <select
                className="input dbg-select"
                aria-label="Selected source word"
                data-dbg-focus="dbg-word-select"
                value={debug.selWord ?? ""}
                onChange={(e) => {
                  if (e.target.value === "") setDebug({ selWord: null });
                  else pickWord(Number(e.target.value));
                }}
                onFocus={() => setDebug({ focusId: "dbg-word-select" })}
              >
                <option value="">Select a word…</option>
                {units.map((u) => (
                  <option key={u.index} value={u.index}>
                    #{u.index} · {u.kind} · {JSON.stringify(u.text)} → token{u.token_indices.length === 1 ? "" : "s"}{" "}
                    {u.token_indices.length ? u.token_indices.map((x) => `#${x}`).join(",") : "(none)"}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="dbg-word-strip" role="group" aria-label="Source words and whitespace">
            {units.length === 0 && <span className="faint">(no source units — empty or template-only prompt)</span>}
            {units.map((u) => (
              <button
                key={u.index}
                type="button"
                className={[
                  "dbg-word",
                  debug.selWord === u.index ? "sel" : "",
                  u.kind === "whitespace" ? "ws" : "",
                  u.token_indices.length === 0 ? "unmapped" : "",
                  u.ambiguous ? "ambiguous" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                title={`unit #${u.index} · ${u.kind} · ${JSON.stringify(u.text)}\nsource ${u.source} · source span [${u.source_span[0]}, ${u.source_span[1]}) · rendered [${u.rendered_span[0]}, ${u.rendered_span[1]})\ntokens ${u.token_indices.join(", ") || "none"}${u.ambiguous ? `\nambiguous: ${(u.ambiguous_reasons || []).join(", ")}` : ""}`}
                aria-pressed={debug.selWord === u.index}
                onClick={() => pickWord(u.index)}
              >
                <span>{u.kind === "whitespace" ? showWs(u.text) : u.text}</span>
                <small>
                  {u.token_indices.length ? u.token_indices.map((x) => `#${x}`).join(" ") : "no token"}
                </small>
              </button>
            ))}
          </div>
          {selWord && (
            <div className="dbg-inline-detail" aria-label="Selected word details">
              <div className="dbg-subhead">
                <span>
                  Selected {selWord.kind} #{selWord.index} · <span className="chip-tok">{showWs(selWord.text)}</span>
                </span>
                <span className="faint">
                  tokens {selWord.token_indices.length ? selWord.token_indices.map((x) => `#${x}`).join(", ") : "none"} · span{" "}
                  [{selWord.rendered_span[0]}, {selWord.rendered_span[1]})
                </span>
              </div>
              <div className="row">
                {selWord.ambiguous && (
                  <span className="pill warn">ambiguous: {(selWord.ambiguous_reasons || []).join(", ") || "yes"}</span>
                )}
                {selWord.ambiguous_template && <span className="pill warn">template-ambiguous</span>}
                {selWord.ambiguous_bytes && <span className="pill warn">byte-ambiguous</span>}
                {selWord.token_indices.length === 0 && <span className="pill danger">no encoded token overlaps this span</span>}
                <span className="faint">
                  source {selWord.source} [{(selWord.source_span || [0, 0])[0]}, {(selWord.source_span || [0, 0])[1]})
                </span>
              </div>
            </div>
          )}
        </>
      ) : (
        <p className="faint">Encoding is pending: step through encode to see token ids, offsets, source units and word mapping.</p>
      )}
    </section>
  );
}

// ---------------------------------------------------------- boundary inputs
function TokenChipList({ tokens, lookup }: { tokens: any[]; lookup: Map<number, string> }) {
  if (!tokens?.length) return <span className="faint">(none)</span>;
  return (
    <div className="dbg-pass-tokens">
      {tokens.map((t, i) => (
        <span key={`${t.index ?? i}-${t.uid ?? i}`} className="dbg-pass-token" title={JSON.stringify(t)}>
          <span className="chip-tok">{showWs(lookup.get(t.id) ?? String(t.text ?? t.piece ?? `id ${t.id}`))}</span>
          <small>
            {t.index != null ? `#${t.index} ` : ""}id {t.id}
            {t.uid != null ? ` · uid ${t.uid}` : ""}
            {t.pos != null ? ` · pos ${fmtNumber(Number(t.pos))}` : ""}
            {t.source ? ` · ${t.source}` : ""}
            {t.hidden ? " · hidden" : ""}
          </small>
        </span>
      ))}
    </div>
  );
}

export function InputsSummary({ snapshot }: { snapshot: ControlSnapshot }) {
  const b = snapshot.boundary;
  const run = snapshot.run;
  const d: any = b?.details ?? {};
  const lookup = useMemo(() => tokenTextLookup(snapshot), [snapshot]);
  if (!b) return <p className="faint">Nothing has run yet. Press Next step to run the first one.</p>;

  if (Array.isArray(d.tokens) && Array.isArray(d.pending_indices)) {
    const eq = d.equivalence ?? run?.equivalence;
    return (
      <div className="dbg-inputs">
        <div className="dbg-subhead">
          <span>Inputs for this operation</span>
          <span className="faint">pass metadata, not tensor values</span>
        </div>
        <div className="row dbg-meta-row">
          <span className="pill">{d.mode ?? run?.prefill} pass</span>
          <span className="pill">phase {d.phase ?? "—"}</span>
          <span className="pill">batch {d.batch_size ?? (d.tokens as any[]).length}</span>
          <span className="pill">pending indices [{d.pending_indices.join(", ")}]</span>
          {d.positions && <span className="pill">positions [{d.positions.map((x: number) => fmtNumber(x)).join(", ")}]</span>}
        </div>
        <TokenChipList tokens={d.tokens} lookup={lookup} />
        <Fields
          items={[
            { label: "pass / epoch", value: d.pass_index != null ? `pass ${d.pass_index}` : "—" },
            {
              label: "predicting → consuming",
              value: `${d.predicting_position != null ? fmtNumber(d.predicting_position) : "—"} → ${d.consuming_position != null ? fmtNumber(d.consuming_position) : "—"}`,
            },
            { label: "next append position", value: d.next_append_position != null ? fmtNumber(d.next_append_position) : "—" },
            { label: "hits / misses delta", value: d.hits_delta != null ? `${d.hits_delta} / ${d.misses_delta ?? "—"}` : "—" },
            { label: "cached before", value: d.cached_before != null ? d.cached_before : "—" },
            { label: "recompute slot / uid", value: `${d.recompute_slot ?? "—"} / ${d.recompute_uid ?? "—"}` },
            ...(d.cache
              ? [
                  {
                    label: "cache (policy/slots/hits/misses/rev)",
                    value: `${d.cache.policy ?? "—"} · slots ${d.cache.slots ?? "—"} · hits ${d.cache.hits ?? "—"} · misses ${d.cache.misses ?? "—"} · rev ${d.cache.revision ?? "—"}${d.cache.recompute ? " · recompute" : ""}`,
                  },
                ]
              : []),
            ...(d.processed_tokens
              ? [{ label: "processed tokens", value: (d.processed_tokens as any[]).length + " token(s)" }]
              : []),
            ...(d.serial_remaining != null ? [{ label: "serial remaining", value: d.serial_remaining }] : []),
            ...(d.remaining_pending != null ? [{ label: "remaining pending", value: d.remaining_pending }] : []),
            ...(d.serial_index != null ? [{ label: "serial index / total", value: `${d.serial_index} / ${d.serial_total}` }] : []),
          ]}
        />
        {eq && (
          <div className="row">
            <span className={`pill ${eq.serial_parallel_valid ? "ok" : "warn"}`}>
              {eq.serial_parallel_valid ? "serial ↔ parallel equivalent" : `not equivalent: ${eq.reason ?? "noncausal"}`}
            </span>
            <span className="faint">{eq.message}</span>
          </div>
        )}
      </div>
    );
  }

  if (d.logits) {
    return (
      <div className="dbg-inputs">
        <div className="dbg-subhead">
          <span>Forward pass completion</span>
          <span className="faint">real logits tensor metadata</span>
        </div>
        <Fields
          items={[
            { label: "logits shape / dtype", value: d.logits.shape ? `[${d.logits.shape.join(", ")}] · ${d.logits.dtype}` : "—" },
            { label: "value kind", value: d.value_kind ?? "computed" },
            { label: "committed", value: d.committed ? "yes (staged cache committed)" : "no" },
            { label: "cache after", value: d.cache ? `slots ${d.cache.slots} · hits ${d.cache.hits} · misses ${d.cache.misses} · rev ${d.cache.revision}` : "—" },
            { label: "forward ms", value: fmtMs(d.ms_forward) },
            { label: "next append position", value: d.next_append_position != null ? fmtNumber(d.next_append_position) : "—" },
          ]}
        />
        {Array.isArray(d.processed_tokens) && <TokenChipList tokens={d.processed_tokens} lookup={lookup} />}
      </div>
    );
  }

  if (d.snapshot) {
    const snap = d.snapshot;
    return (
      <div className="dbg-inputs">
        <div className="dbg-subhead">
          <span>Sampler stage input → result</span>
          <span className="faint">derived on a cloned RNG state · {d.label ?? "sampler stage"}</span>
        </div>
        <Fields
          items={[
            { label: "stage", value: `${d.stage} · ${d.index + 1} / ${d.total}` },
            { label: "applied / changed", value: `${d.applied ? "yes" : "no"} / ${d.changed ? "yes" : "no"}` },
            { label: "alive words", value: snap.alive },
            { label: "entropy (bits)", value: fmtNumber(snap.entropy) },
            { label: "sample cycle", value: d.sample_cycle },
            { label: "ms sample", value: fmtMs(d.ms_sample) },
          ]}
        />
        <TopList top={snap.top} />
        {snap.note && <p className="faint">{snap.note}</p>}
      </div>
    );
  }

  if (d.record && d.draw !== undefined) {
    return (
      <div className="dbg-inputs">
        <div className="dbg-subhead">
          <span>Draw input → chosen token</span>
          <span className="faint">RNG draw happens on a cloned state until append</span>
        </div>
        <Fields
          items={[
            { label: "chosen id", value: d.token_id },
            { label: "manual / value kind", value: `${d.manual ? "yes" : "no"} / ${d.value_kind ?? "sampled"}` },
            { label: "predicting → consuming", value: `${fmtNumber(d.predicting_position)} → ${fmtNumber(d.consuming_position)}` },
            { label: "token index", value: d.token_index },
            { label: "draw u / rank / interval", value: d.draw ? `u=${fmtNumber(d.draw.u)} · rank ${d.draw.rank ?? "—"} · [${fmtNumber(d.draw.lo)}, ${fmtNumber(d.draw.hi)})` : "no random draw (manual/greedy)" },
            { label: "rng", value: `cloned ${d.rng?.cloned ? "yes" : "no"} · committed ${d.rng?.committed ? "yes" : "no"} · mu ${d.rng?.mu != null ? fmtNumber(d.rng.mu) : "—"}` },
            { label: "record mode", value: d.record.mode ?? "—" },
            { label: "chosen path", value: d.record.chosen_path ? `[${d.record.chosen_path.join(", ")}]` : "—" },
            { label: "ms sample", value: fmtMs(d.ms_sample) },
          ]}
        />
      </div>
    );
  }

  if (d.decoded_token !== undefined) {
    return (
      <div className="dbg-inputs">
        <div className="dbg-subhead">
          <span>Decode input → derived text</span>
          <span className="faint">bytes decoded from token id before append</span>
        </div>
        <Fields
          items={[
            { label: "token id / piece", value: `${d.token_id} / ${JSON.stringify(d.piece)}` },
            { label: "decoded token", value: JSON.stringify(d.decoded_token) },
            { label: "decoded text (cumulative)", value: JSON.stringify(d.decoded_text) },
            { label: "previous text", value: JSON.stringify(d.previous_text) },
            { label: "new text", value: JSON.stringify(d.new_text) },
            { label: "ambiguous bytes / byte fallback", value: `${d.ambiguous_bytes ? "yes" : "no"} / ${d.byte_fallback ? "yes" : "no"}` },
            { label: "decode boundary shift", value: d.decode_boundary_shift ? "yes (cumulative changed earlier bytes)" : "no" },
            { label: "predicting → consuming", value: `${d.predicting_position != null ? fmtNumber(d.predicting_position) : "—"} → ${d.consuming_position != null ? fmtNumber(d.consuming_position) : "—"}` },
          ]}
        />
      </div>
    );
  }

  if (d.sampler_state_committed !== undefined || (d.position !== undefined && d.uid !== undefined && d.index !== undefined && d.record)) {
    return (
      <div className="dbg-inputs">
        <div className="dbg-subhead">
          <span>Append → committed token</span>
          <span className="faint">context and sampler state commit together</span>
        </div>
        <Fields
          items={[
            { label: "token id / text", value: `${d.token_id} / ${JSON.stringify(d.text)}` },
            { label: "context index", value: d.index },
            { label: "uid / position", value: `${d.uid} / ${d.position != null ? fmtNumber(d.position) : "—"}` },
            { label: "manual / revision", value: `${d.manual ? "yes" : "no"} / rev ${d.revision}` },
            { label: "sampler state committed", value: d.sampler_state_committed ? "yes" : "no" },
            { label: "output count", value: d.output_count },
            { label: "predicting → consuming", value: `${fmtNumber(d.predicting_position)} → ${fmtNumber(d.consuming_position)}` },
            { label: "decoded text", value: JSON.stringify(d.decoded_text) },
          ]}
        />
      </div>
    );
  }

  if (d.stop !== undefined) {
    return (
      <div className="dbg-inputs">
        <div className="dbg-subhead">
          <span>Stop check inputs</span>
          <span className="faint">after append, before next pass</span>
        </div>
        <Fields
          items={[
            { label: "decision", value: d.stop ? `stop · reason ${d.reason ?? "—"}` : "continue" },
            { label: "eos / eos ids / ignore_eos", value: `${d.eos ? "yes" : "no"} · [${(d.eos_ids || []).join(", ")}] · ${d.ignore_eos ? "ignored" : "respected"}` },
            { label: "length check", value: d.length ? `yes (${d.output_count} ≥ ${d.max_tokens})` : `no (${d.output_count} < ${d.max_tokens})` },
            { label: "stop string", value: d.stop_string != null ? JSON.stringify(d.stop_string) : `none of ${JSON.stringify(d.stop_strings || [])}` },
            { label: "context limit", value: `${d.context_limit ? "yes" : "no"} · context ${d.context_length} / max ${d.max_positions ?? "—"}` },
            { label: "token", value: `id ${d.token_id} · index ${d.token_index}` },
            { label: "output text so far", value: JSON.stringify(d.output_text ?? "") },
          ]}
        />
      </div>
    );
  }

  if (Array.isArray(d.tokens) && Array.isArray(d.ids)) {
    const applied = d.applied as any;
    return (
      <div className="dbg-inputs">
        <div className="dbg-subhead">
          <span>Encode → applied to session</span>
          <span className="faint">tokenizer output is committed when this step succeeds</span>
        </div>
        <Fields
          items={[
            { label: "encoder / mode", value: `${d.encoder} / ${d.mode}` },
            { label: "empty", value: d.empty ? "yes" : "no" },
            { label: "token count", value: d.token_count },
            { label: "ids", value: `[${d.ids.slice(0, 24).join(", ")}${d.ids.length > 24 ? ", …" : ""}]` },
            { label: "ambiguous token / byte / template", value: `${d.ambiguous_tokens?.length ?? 0} / ${d.ambiguous_byte_tokens?.length ?? 0} / ${d.ambiguous_template_tokens?.length ?? 0}` },
            {
              label: "before → after revision",
              value: applied ? `${applied.before?.revision} → ${applied.after?.revision}` : "—",
            },
            {
              label: "sequence fingerprint",
              value: applied ? `${applied.before?.sequence ?? "—"} → ${applied.after?.sequence ?? "—"}` : "—",
            },
            {
              label: "cache slots after",
              value: applied ? `${applied.before?.cache_slots ?? "—"} → ${applied.after?.cache_slots ?? "—"} (rev ${applied.after?.cache_version ?? "—"})` : "—",
            },
            {
              label: "prefix reused / invalidated",
              value: applied ? `${applied.prefix_reused ? "yes" : "no"} / ${applied.previous_prompt_invalidated ? "yes" : "no"}` : "—",
            },
          ]}
        />
        <TokenChipList tokens={d.tokens} lookup={lookup} />
      </div>
    );
  }

  if (d.rendered_text !== undefined) {
    return (
      <div className="dbg-inputs">
        <div className="dbg-subhead">
          <span>Template → rendered text</span>
          <span className="faint">special tokens inserted by the chat template are marked</span>
        </div>
        <Fields
          items={[
            { label: "mode", value: d.mode },
            { label: "text length", value: d.text_length },
            { label: "template spans", value: d.template_spans?.length ?? 0 },
            { label: "default system applied", value: d.default_system_applied ? "yes" : "no" },
            { label: "template mismatch", value: d.template_mismatch ? "yes" : "no" },
            { label: "mapping approximate", value: d.mapping_approximate ? "yes" : "no" },
          ]}
        />
        <RenderedPromptView rendered={{ rendered_text: d.rendered_text, segments: d.segments }} />
      </div>
    );
  }

  if (d.mode && (d.raw !== undefined || d.messages !== undefined)) {
    return (
      <div className="dbg-inputs">
        <div className="dbg-subhead">
          <span>Compose input</span>
          <span className="faint">raw text or chat messages before template</span>
        </div>
        <Fields items={[{ label: "mode", value: d.mode }, { label: "raw", value: d.raw ?? "—" }, { label: "messages", value: d.messages ? `${d.messages.length} message(s)` : "—" }]} />
        {d.messages && (
          <div className="col dbg-compose-messages">
            {d.messages.map((m: any, i: number) => (
              <div className="row" key={i}>
                <span className="pill">{m.role}</span>
                <span className="mono">{String(m.content)}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="dbg-inputs">
      <div className="dbg-subhead">
        <span>Details</span>
        <span className="faint">stage metadata</span>
      </div>
      <ValueTree value={d} />
    </div>
  );
}

function TopList({ top }: { top: any[] }) {
  if (!top?.length) return <span className="faint">(no candidates)</span>;
  return (
    <div className="dbg-top-list">
      {top.map((r, i) => (
        <div className="dbg-top-row" key={`${r.id}-${i}`}>
          <span className="chip-tok">{showWs(r.text ?? `id ${r.id}`)}</span>
          <span className="dbg-top-id">#{r.id}</span>
          <span className="dbg-top-track">
            <span className="dbg-top-fill" style={{ width: `${Math.max(0, Math.min(100, (r.p ?? 0) * 100))}%` }} />
          </span>
          <span className="num dbg-top-val" title={`p=${r.p}`}>
            p {fmtNumber(r.p)}
          </span>
          <span className="num faint dbg-top-logit" title={`logit=${r.logit}`}>
            {r.logit != null ? `logit ${fmtNumber(r.logit)}` : ""}
          </span>
        </div>
      ))}
    </div>
  );
}

// --------------------------------------------------------- operation panel
const NEXT_STAGE_HINT: Record<string, string> = {
  compose: "Prompt compose has not run yet.",
  template: "Prompt is composed; template has not run yet.",
  encode: "Text is rendered; tokenization and session apply have not run yet.",
  pending_input: "Prompt is encoded; the pending pass has not been prepared.",
  model: "A pending pass is prepared; the next step executes the next real model operation.",
  forward: "Forward pass still has real operations to execute.",
  sample: "Forward pass committed; sampler stages have not run yet.",
  draw: "Logits are retained; no token has been drawn yet — stops BEFORE draw.",
  decode: "A token was drawn (sampled, not committed); decode has not run — stops BEFORE decode.",
  append: "Token decoded (derived text preview); nothing appended yet — stops BEFORE append.",
  stop: "Token appended; the stop check has not run yet.",
  done: "The run reached its terminal state.",
  complete: "The control is complete.",
};

export function OperationPanel({
  snapshot,
  mode,
  pendingLabel,
}: {
  snapshot: ControlSnapshot | null;
  mode: ViewMode;
  pendingLabel?: string;
}) {
  if (!snapshot) {
    return (
      <section className="card dbg-card" aria-label="Current and next operation">
        <div className="card-head">
          <h3>Current & next operation</h3>
        </div>
        <PendingBlock
          title={pendingLabel ? `Pending — ${pendingLabel}` : "Pending — waiting for server acknowledgement"}
          detail="No boundary is shown as current until the server acknowledges it."
        />
      </section>
    );
  }
  const b = snapshot.boundary;
  const run = snapshot.run;
  const nextStage = run?.next_stage ?? b?.next_stage ?? "—";
  const hint = NEXT_STAGE_HINT[nextStage] ?? (nextStage ? "Next stage to execute." : "No next stage reported.");
  const detailPhase = (b?.phase ?? (b?.details?.phase as any)) as string | undefined;
  const detailStage = (b?.stage ?? (b?.details?.stage as any)) as string | undefined;
  const detailKind = typeof b?.details?.value_kind === "string" ? (b.details.value_kind as string) : undefined;
  const layer = b ? b.source_layer : null;
  return (
    <section
      className="card dbg-card dbg-op-card"
      aria-label="Current and next operation"
      data-op={b?.operation ?? ""}
      data-phase={b?.phase ?? ""}
      data-stage={b?.stage ?? ""}
      data-next-stage={nextStage}
      data-steps={b?.steps ?? ""}
      data-boundary-index={b?.index ?? ""}
      data-source-layer={b?.source_layer ?? ""}
      data-slot={b?.slot ?? ""}
    >
      <div className="card-head">
        <h3>
          Current & next operation
          <StateBadgeInline snapshot={snapshot} />
          <RevisionStamp snapshot={snapshot} kind={stampKind(mode)} />
        </h3>
        <span className="faint">{mode === "progress" ? "status poll progress (read-only)" : "server-acknowledged boundary"}</span>
      </div>
      {!b ? (
        <div className="dbg-empty-boundary">
          <strong>Nothing has run yet</strong>
          <p className="faint">
            State <span className="mono">{snapshot.state}</span>. Next stage to execute: <span className="chip-tok">{nextStage}</span>.{" "}
            {hint}
          </p>
        </div>
      ) : (
        <>
          <div className="dbg-op-hero">
            <div>
              <div className="dbg-op-name" data-operation={b.operation}>
                {b.operation}
              </div>
              <div className="row dbg-meta-row">
                <span className="pill accent">phase {b.phase ?? "—"}</span>
                <span className="pill">stage {b.stage ?? "—"}</span>
                {detailPhase && detailPhase !== b.phase && <span className="pill">details.phase {String(detailPhase)}</span>}
                {detailStage && detailStage !== b.stage && <span className="pill">details.stage {String(detailStage)}</span>}
                {detailKind && <ValueKindChip kind={detailKind} />}
              </div>
            </div>
            <div className="dbg-next-box">
              <span className="faint">Next stage (not run yet)</span>
              <strong className="mono">{nextStage}</strong>
              <span className="faint">
                {run ? `run.phase ${run.phase} · run.stage ${run.stage}` : "no runner snapshot"}
              </span>
            </div>
          </div>
          <p className="dbg-next-hint">{hint}</p>
          <div className="dbg-op-grid">
            <Fields
              items={[
                { label: "boundary index", value: b.index, mono: true, title: "Index within the current forward pass / stage sequence" },
                { label: "global step", value: b.steps, mono: true, title: "Total acknowledged operations in this control" },
                { label: "run step", value: b.run_step ?? run?.stats?.steps ?? "—", mono: true },
                { label: "operation", value: b.operation, mono: true },
                { label: "phase / stage", value: `${b.phase ?? "—"} / ${b.stage ?? "—"}`, mono: true },
                { label: "slot / layer", value: `slot ${b.slot} · ${layer != null && layer >= 0 ? `L${layer}` : "no layer"}`, mono: true },
                { label: "occurrence", value: b.occurrence, mono: true },
                { label: "address", value: b.address ?? "— (address not captured without an event sink)", mono: true },
                { label: "dtype", value: b.dtype, mono: true },
                { label: "axes", value: b.axes?.length ? `[${b.axes.join(", ")}]` : "—", mono: true },
                { label: "shape", value: b.shape?.length ? `[${b.shape.join(", ")}]` : "— (metadata only)", mono: true },
                { label: "output elements", value: b.shape?.length ? b.shape.reduce((a, c) => a * c, 1) : "—", mono: true },
                { label: "committed / pass status", value: `${b.committed ? "yes" : "no"} / ${b.pass_status}`, mono: true },
                { label: "pass pending tokens / steps", value: `${snapshot.pass?.pending_tokens ?? "—"} / ${snapshot.pass?.steps ?? "—"}`, mono: true },
              ]}
            />
            <InputsSummary snapshot={snapshot} />
          </div>
          <div className="dbg-shape-line">
            <span className="faint">tensor shape</span>
            <span className="chip-tok">{b.shape?.length ? b.shape.join(" × ") : "no tensor (stage metadata)"}</span>
            <span className="faint">axes</span>
            <span className="chip-tok">{b.axes?.length ? b.axes.join(" × ") : "—"}</span>
            <span className="faint">dtype</span>
            <span className="chip-tok">{b.dtype}</span>
          </div>
        </>
      )}
    </section>
  );
}

function StateBadgeInline({ snapshot }: { snapshot: ControlSnapshot }) {
  return <span className={`pill dbg-mini-state dbg-state-${snapshot.state}`}>{snapshot.state.replaceAll("_", " ")}</span>;
}

// --------------------------------------------------------------- pass panel
export function PassPanel({ snapshot, mode }: { snapshot: ControlSnapshot | null; mode: ViewMode }) {
  const debug = useLab((s) => s.debug);
  const setDebug = useLab((s) => s.setDebug);
  const run = snapshot?.run;
  const pd = run?.pass_detail;
  const lookup = useMemo(() => tokenTextLookup(snapshot), [snapshot]);
  if (!snapshot || !run) return null;
  const queued = run.serial?.queue_remaining ?? [];
  const pdTokens = (pd?.tokens as any[]) ?? [];
  return (
    <section className="card dbg-card" aria-label="Current pass">
      <div className="card-head">
        <h3>
          Current pass
          <RevisionStamp snapshot={snapshot} kind={stampKind(mode)} />
        </h3>
        <span className="faint">{mode === "progress" ? "status poll" : "acknowledged"}</span>
      </div>
      {!pd ? (
        <p className="faint">No forward pass prepared yet. Step to <span className="chip-tok">pending_input</span> to plan the pass.</p>
      ) : (
        <>
          <div className="row dbg-meta-row">
            <span className="pill accent">pass {pd.pass_index}</span>
            <span className="pill">{pd.mode} prefill</span>
            <span className="pill">phase {pd.phase}</span>
            <span className="pill">batch {pd.batch_size}</span>
            <span className={`pill ${pd.committed ? "ok" : "warn"}`}>{pd.committed ? "committed" : "staged — not committed"}</span>
            {pd.committed && pd.cache_after && (
              <span className="pill ok">
                cache {pd.cache_after.slots} slots · hits {pd.cache_after.hits} · misses {pd.cache_after.misses}
              </span>
            )}
          </div>
          <Fields
            items={[
              { label: "pending indices", value: `[${(pd.pending_indices || []).join(", ")}]`, mono: true },
              { label: "positions", value: (pd.positions || []).length ? `[${pd.positions.map((x) => fmtNumber(x)).join(", ")}]` : "—", mono: true },
              { label: "hits / misses delta", value: `${pd.hits_delta} / ${pd.misses_delta}`, mono: true },
              { label: "cached before", value: pd.cached_before, mono: true },
              { label: "recompute slot / uid", value: `${pd.recompute_slot ?? "—"} / ${pd.recompute_uid ?? "—"}`, mono: true },
              {
                label: "predicting → consuming",
                value: `${pd.predicting_position != null ? fmtNumber(pd.predicting_position) : "—"} → ${pd.consuming_position != null ? fmtNumber(pd.consuming_position) : "—"}`,
                mono: true,
              },
              { label: "next append position", value: pd.next_append_position != null ? fmtNumber(pd.next_append_position) : "—", mono: true },
              { label: "serial index / total", value: `${pd.serial_index ?? "—"} / ${pd.serial_total ?? "—"}`, mono: true },
              { label: "committed at revision", value: pd.committed_at_revision ?? (pd.cache_after?.revision ?? "—"), mono: true },
              { label: "forward ms", value: fmtMs(pd.ms_forward ?? run.stats?.forward_ms), mono: true },
            ]}
          />
          <div className="dbg-subhead">
            <span>Tokens in this pass</span>
            <span className="faint">{pdTokens.length} row{pdTokens.length === 1 ? "" : "s"}</span>
          </div>
          <TokenChipList tokens={pdTokens} lookup={lookup} />
        </>
      )}
      {run.serial && (run.serial.total > 0 || queued.length > 0) && (
        <div className="dbg-queue-box">
          <div className="dbg-subhead">
            <span>Queued prompt tokens (serial prefill)</span>
            <span className="faint">
              {queued.length} queued of {run.serial.total} total
            </span>
          </div>
          <div className="row">
            {queued.length === 0 && <span className="faint">queue empty</span>}
            {queued.map((idx) => {
              const t = run.prompt?.encoding?.tokens?.[idx];
              return (
                <span className="dbg-pass-token" key={idx}>
                  <span className="chip-tok">{t ? showWs(t.text) : `#${idx}`}</span>
                  <small>
                    #{idx}
                    {t ? ` · id ${t.id}` : ""}
                  </small>
                </span>
              );
            })}
          </div>
        </div>
      )}
      <div className="row">
        <span className={`pill ${run.equivalence?.serial_parallel_valid ? "ok" : "warn"}`}>
          {run.equivalence?.serial_parallel_valid ? "serial ↔ parallel valid" : `serial ↔ parallel invalid: ${run.equivalence?.reason ?? "noncausal"}`}
        </span>
        <span className="faint">{run.equivalence?.message}</span>
      </div>
      <div className="row">
        <button
          type="button"
          className="btn sm ghost"
          data-dbg-focus="dbg-close-pass"
          onClick={() => setDebug({ notice: `Pass ${pd?.pass_index ?? "—"} · stats: ${JSON.stringify(run.stats)}` })}
          title="Show run statistics in the notice bar"
        >
          Run stats: {run.stats.steps} steps · {run.stats.passes} passes · {run.stats.tokens_generated} tokens · fwd {fmtMs(run.stats.forward_ms)} · sample {fmtMs(run.stats.sample_ms)}
        </button>
      </div>
    </section>
  );
}

// ------------------------------------------------------------ details panel
export function BoundaryDetailsPanel({ snapshot, mode }: { snapshot: ControlSnapshot | null; mode: ViewMode }) {
  if (!snapshot) return null;
  const b = snapshot.boundary;
  return (
    <section className="card dbg-card" aria-label="Boundary details">
      <div className="card-head">
        <h3>
          Boundary details
          <RevisionStamp snapshot={snapshot} kind={stampKind(mode)} />
        </h3>
        <span className="faint">raw server metadata bound to this revision</span>
      </div>
      {!b ? (
        <p className="faint">Nothing has run yet. Press Next step to run the first one.</p>
      ) : (
        <>
          <div className="row dbg-meta-row">
            <span className="pill">{b.operation}</span>
            <span className="faint">
              #{b.index} in pass · global step {b.steps}
            </span>
          </div>
          <details className="dbg-details" open>
            <summary>boundary.details ({Object.keys(b.details || {}).length} fields)</summary>
            <div className="dbg-details-body">
              <ValueTree value={b.details || {}} />
            </div>
          </details>
          <details className="dbg-details">
            <summary>boundary envelope (raw)</summary>
            <div className="dbg-details-body">
              <ValueTree
                value={Object.fromEntries(
                  Object.entries(b).filter(([k]) => k !== "details" && k !== "pass"),
                )}
              />
            </div>
          </details>
        </>
      )}
      <details className="dbg-details">
        <summary>
          Full snapshot JSON — {snapshot.control_id} · rev {snapshot.revision} · cursor {snapshot.cursor}
        </summary>
        <pre className="dbg-json">{JSON.stringify(snapshot, null, 1)}</pre>
      </details>
    </section>
  );
}

// ------------------------------------------------------------- output panel
export function OutputPanel({
  snapshot,
  mode,
  pendingLabel,
}: {
  snapshot: ControlSnapshot | null;
  mode: ViewMode;
  pendingLabel?: string;
}) {
  const debug = useLab((s) => s.debug);
  const setDebug = useLab((s) => s.setDebug);
  const run = snapshot?.run;
  if (!snapshot || !run) {
    return (
      <section className="card dbg-card" aria-label="Actual summary and output">
        <div className="card-head">
          <h3>Actual summary & output</h3>
        </div>
        <PendingBlock
          title={pendingLabel ? `Pending — ${pendingLabel}` : "Pending — waiting for acknowledgement"}
          detail="Output and stop values are shown only after they are acknowledged or committed."
        />
      </section>
    );
  }
  const out = run.output;
  const nextStage = run.next_stage;
  const draw = run.draw;
  const dec = run.decode;
  const app = run.append;
  const stop = run.stop;
  const drawStaged = !!draw && nextStage === "decode";
  const decodeStaged = !!dec && nextStage === "append";
  const selOut = debug.selOutputToken != null && out.tokens[debug.selOutputToken] ? out.tokens[debug.selOutputToken] : null;
  const drawChosen = (draw?.record as any)?.chosen;
  return (
    <section
      className="card dbg-card dbg-output-card"
      aria-label="Actual summary and output"
      data-output-count={out.count}
      data-output-text={out.text}
      data-output-next={nextStage}
    >
      <div className="card-head">
        <h3>
          Actual summary & output
          <RevisionStamp snapshot={snapshot} kind={stampKind(mode)} />
        </h3>
        <span className="faint">{mode === "progress" ? "status poll · awaiting command acknowledgement" : "committed output only"}</span>
      </div>

      <div className="dbg-output-hero">
        <div>
          <span className="faint">Output text</span>
          <div className="dbg-output-text" data-output-count={out.count}>
            {out.text ? showWs(out.text) : <span className="faint">(empty — no token appended yet)</span>}
          </div>
        </div>
        <div className="dbg-output-counts">
          <div>
            <strong className="num">{out.count}</strong>
            <span className="faint">token{out.count === 1 ? "" : "s"} appended</span>
          </div>
          <div>
            <strong className="num">{out.token_ids.length}</strong>
            <span className="faint">output ids [{(out.token_ids || []).slice(0, 8).join(", ")}{out.token_ids.length > 8 ? ", …" : ""}]</span>
          </div>
        </div>
      </div>

      <div className="row dbg-meta-row">
        <span className="pill">next stage {nextStage}</span>
        <span className={`pill ${run.pass?.committed ? "ok" : ""}`}>pass committed {run.pass?.committed ? "yes" : "no"}</span>
        <span className="pill">max new tokens {run.max_tokens}</span>
        {run.loop ? <span className="pill">loop run</span> : <span className="pill">prompt only</span>}
        {stop?.reason && <span className="pill ok">stop reason {stop.reason}</span>}
      </div>

      {drawStaged && (
        <div className="dbg-staged-box" role="status">
          <span className="pill warn">staged before decode — not appended</span>
          <span>
            Drawn token <strong className="chip-tok">{drawChosen?.text != null ? showWs(String(drawChosen.text)) : `id ${draw?.chosen_id}`}</strong>{" "}
            (id {draw?.chosen_id}) is sampled on a cloned RNG state. Output count stays {out.count} until decode → append.
          </span>
        </div>
      )}
      {decodeStaged && (
        <div className="dbg-staged-box" role="status">
          <span className="pill warn">derived preview — stops before append</span>
          <span>
            Decoded text <strong className="chip-tok">{showWs(dec?.new_text ?? "")}</strong> (piece {JSON.stringify(dec?.piece ?? "")}) is staged.
            It is not in the context or output yet; press Next step to append.
          </span>
        </div>
      )}

      <div className="dbg-card-grid">
        <div className="dbg-subcard">
          <div className="dbg-subhead">
            <span>Last draw</span>
            {draw && <ValueKindChip kind={draw.manual ? "manual" : "sampled"} />}
          </div>
          {!draw ? (
            <span className="faint">No draw yet.</span>
          ) : (
            <>
              <Fields
                items={[
                  { label: "chosen", value: `${drawChosen?.text != null ? JSON.stringify(drawChosen.text) : "—"} · id ${draw.chosen_id}` },
                  { label: "manual", value: draw.manual ? "yes (manual token id)" : "no (sampled)" },
                  { label: "draw info", value: draw.draw_info ? (("u" in (draw.draw_info as any)) ? `u=${fmtNumber((draw.draw_info as any).u)} · rank ${(draw.draw_info as any).rank} · lo ${fmtNumber((draw.draw_info as any).lo)} · hi ${fmtNumber((draw.draw_info as any).hi)}` : JSON.stringify(draw.draw_info)) : "no random draw" },
                  { label: "mu / mode", value: `${fmtNumber(draw.mu)} / ${draw.record?.mode ?? "—"}` },
                  { label: "sample cycle / token idx", value: `${draw.sample_cycle} / ${draw.token_index}` },
                  { label: "predicting → consuming", value: `${draw.predicting_position != null ? fmtNumber(draw.predicting_position) : "—"} → ${draw.consuming_position != null ? fmtNumber(draw.consuming_position) : "—"}` },
                  { label: "chosen final p / raw rank", value: `${draw.record?.chosen_final_p != null ? fmtNumber(draw.record.chosen_final_p) : "—"} / ${draw.record?.raw_rank ?? "—"}` },
                  { label: "final alive / entropy", value: `${draw.record?.final_alive ?? "—"} / ${draw.record?.final_entropy != null ? fmtNumber(draw.record.final_entropy) : "—"}` },
                  { label: "ms sample", value: fmtMs(draw.ms_sample) },
                ]}
              />
              {drawStaged && <p className="faint">Staged: this draw is not committed; it becomes current only after decode and append.</p>}
            </>
          )}
        </div>

        <div className="dbg-subcard">
          <div className="dbg-subhead">
            <span>Last decode</span>
            {dec && <ValueKindChip kind={dec.value_kind || "derived"} />}
          </div>
          {!dec ? (
            <span className="faint">No decoded token yet.</span>
          ) : (
            <>
              <Fields
                items={[
                  { label: "token id / piece", value: `${dec.token_id} / ${JSON.stringify(dec.piece)}` },
                  { label: "decoded token", value: JSON.stringify(dec.decoded_token) },
                  { label: "previous → new text", value: `${JSON.stringify(dec.previous_text)} → ${JSON.stringify(dec.new_text)}` },
                  { label: "cumulative decoded text", value: JSON.stringify(dec.decoded_text) },
                  { label: "ambiguous bytes", value: dec.ambiguous_bytes ? "yes — byte boundary may split text" : "no" },
                  { label: "byte fallback / boundary shift", value: `${dec.byte_fallback ? "yes" : "no"} / ${dec.decode_boundary_shift ? "yes" : "no"}` },
                  { label: "token index", value: dec.token_index },
                  { label: "value kind", value: dec.value_kind || "derived" },
                ]}
              />
              {decodeStaged && <p className="faint">Staged decoded preview: not yet appended to output or context.</p>}
            </>
          )}
        </div>

        <div className="dbg-subcard">
          <div className="dbg-subhead">
            <span>Last append</span>
            {app && <span className="pill ok">committed</span>}
          </div>
          {!app ? (
            <span className="faint">No token appended yet.</span>
          ) : (
            <Fields
              items={[
                { label: "token id / text", value: `${app.token_id} / ${JSON.stringify(app.text)}` },
                { label: "context index / uid", value: `${app.index} / ${app.uid}` },
                { label: "position", value: fmtNumber(app.position) },
                { label: "decoded text", value: JSON.stringify(app.decoded_text) },
                { label: "revision", value: app.revision },
                { label: "sampler state committed", value: app.sampler_state_committed ? "yes" : "no" },
                { label: "output count", value: app.output_count },
                { label: "manual", value: app.manual ? "yes" : "no" },
                { label: "predicting → consuming", value: `${app.predicting_position != null ? fmtNumber(app.predicting_position) : "—"} → ${app.consuming_position != null ? fmtNumber(app.consuming_position) : "—"}` },
              ]}
            />
          )}
        </div>

        <div className="dbg-subcard">
          <div className="dbg-subhead">
            <span>Stop</span>
            {stop && <span className="pill ok">decided</span>}
          </div>
          {!stop ? (
            <span className="faint">
              {snapshot.stop_reason ? `Control pause reason: ${snapshot.stop_reason}. ` : ""}
              No terminal model stop has been decided yet.
            </span>
          ) : (
            <Fields
              items={[
                { label: "reason", value: stop.reason },
                { label: "output count", value: stop.output_count },
                { label: "max tokens", value: stop.max_tokens },
                { label: "context length / max", value: `${stop.context_length ?? "—"} / ${stop.max_positions ?? "—"}` },
                { label: "eos", value: stop.eos ? "yes" : "no" },
                { label: "length", value: stop.length ? "yes" : "no" },
                { label: "context limit", value: stop.context_limit ? "yes" : "no" },
                { label: "stop string", value: stop.stop_string != null ? JSON.stringify(stop.stop_string) : "none" },
              ]}
            />
          )}
        </div>
      </div>

      <div className="dbg-subhead">
        <span>Committed output tokens</span>
        <span className="faint">Click a token below or in the strip to inspect it.</span>
      </div>
      {out.tokens.length === 0 ? (
        <span className="faint">No tokens appended to output yet.</span>
      ) : (
        <div className="scroll-x">
          <table className="t dbg-table">
            <thead>
              <tr>
                <th>ctx #</th>
                <th>uid</th>
                <th>id</th>
                <th>text</th>
                <th>piece</th>
                <th>pos</th>
                <th>predict → consume</th>
                <th>kind</th>
                <th>flags</th>
              </tr>
            </thead>
            <tbody>
              {out.tokens.map((t, i) => (
                <tr
                  key={`${t.index}-${t.uid}`}
                  className={`click ${debug.selOutputToken === i ? "sel" : ""}`}
                  onClick={() => setDebug({ selOutputToken: i })}
                >
                  <td className="num">{t.index}</td>
                  <td className="num">{t.uid}</td>
                  <td className="num">{t.id}</td>
                  <td className="mono">{showWs(t.text)}</td>
                  <td className="mono faint">{JSON.stringify(t.piece)}</td>
                  <td className="num">{fmtNumber(t.position)}</td>
                  <td className="num">
                    {t.predicting_position != null ? fmtNumber(t.predicting_position) : "—"} →{" "}
                    {t.consuming_position != null ? fmtNumber(t.consuming_position) : "—"}
                  </td>
                  <td>{t.manual ? "manual" : "sampled"}</td>
                  <td>{t.special ? "special " : ""}{t.ambiguous_bytes ? "ambiguous bytes" : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {selOut && (
        <div className="dbg-inline-detail">
          <div className="dbg-subhead">
            <span>
              Selected generated token #{selOut.index + 1} · uid {selOut.uid} · id {selOut.id} · <span className="chip-tok">{showWs(selOut.text)}</span>
            </span>
            <span className="faint">
              {selOut.manual ? "manual choice" : "sampled"} · position {fmtNumber(selOut.position)}
            </span>
          </div>
        </div>
      )}
      <div className="row dbg-stats-row">
        <span className="faint">run stats</span>
        <span className="pill">steps {run.stats.steps}</span>
        <span className="pill">passes {run.stats.passes}</span>
        <span className="pill">tokens generated {run.stats.tokens_generated}</span>
        <span className="pill">forward {fmtMs(run.stats.forward_ms)}</span>
        <span className="pill">sample {fmtMs(run.stats.sample_ms)}</span>
      </div>
    </section>
  );
}

// ------------------------------------------------------------ sampler panel
export function SamplerPanel({ snapshot, mode }: { snapshot: ControlSnapshot | null; mode: ViewMode }) {
  const debug = useLab((s) => s.debug);
  const setDebug = useLab((s) => s.setDebug);
  const run = snapshot?.run;
  if (!snapshot || !run) return null;
  const sampling = run.sampling;
  const draw = run.draw;
  const record = draw?.record as any;
  const drawChosen = record?.chosen;
  const stages: any[] = Array.isArray(record?.stages) ? record.stages : [];
  const validSel = debug.selSamplerStage != null && stages[debug.selSamplerStage] ? debug.selSamplerStage : stages.length ? stages.length - 1 : null;
  const selected = validSel != null ? stages[validSel] : null;
  const plan: string[] = sampling?.plan ?? [];
  return (
    <section className="card dbg-card" aria-label="Sampler stages and draw">
      <div className="card-head">
        <h3>
          Sampler stages & draw
          <RevisionStamp snapshot={snapshot} kind={stampKind(mode)} />
        </h3>
        <span className="faint">derived values computed on cloned RNG state</span>
      </div>
      {sampling && (
        <div className="dbg-sampling-plan">
          <div className="dbg-subhead">
            <span>Sampling plan</span>
            <span className="faint">
              {sampling.completed_stages}/{sampling.plan?.length ?? 0} stages completed{sampling.active ? " · active" : ""}
            </span>
          </div>
          <div className="row dbg-plan-chips">
            {plan.length === 0 && <span className="faint">No sampling plan yet.</span>}
            {plan.map((name, i) => {
              const done = i < (sampling.completed ?? 0);
              const current = sampling.active && i === (sampling.completed ?? 0);
              return (
                <span key={`${name}-${i}`} className={`pill ${done ? "ok" : current ? "warn" : ""}`} title={`${i + 1}. ${name}`}>
                  {i + 1}. {name}
                  {done ? " ✓" : current ? " …" : ""}
                </span>
              );
            })}
          </div>
        </div>
      )}
      {!draw ? (
        <p className="faint">
          No draw yet. {run.next_stage === "sample" ? "Next stage is sampler stage work." : run.next_stage === "draw" ? "Next stage is draw." : ""}
        </p>
      ) : (
        <>
          <div className="row dbg-meta-row">
            <span className="pill accent">chosen id {draw.chosen_id}</span>
            {drawChosen && <span className="pill">text {JSON.stringify(drawChosen.text ?? drawChosen.piece ?? "")}</span>}
            <span className="pill">{draw.manual ? "manual" : record?.mode === "greedy" ? "greedy" : "sampled"}</span>
            {draw.draw_info && "u" in (draw.draw_info as any) && (
              <span className="pill">
                u {fmtNumber((draw.draw_info as any).u)} · rank {(draw.draw_info as any).rank}
              </span>
            )}
            <span className="pill">mu {fmtNumber(draw.mu)}</span>
          </div>
          {draw.draw_info && "lo" in (draw.draw_info as any) && (
            <div className="dbg-draw-bar" aria-label="Chosen interval">
              <div className="dbg-draw-track">
                <span
                  className="dbg-draw-interval"
                  style={{
                    left: `${Math.max(0, Math.min(100, (draw.draw_info as any).lo * 100))}%`,
                    width: `${Math.max(0.2, Math.min(100, ((draw.draw_info as any).hi - (draw.draw_info as any).lo) * 100))}%`,
                  }}
                />
                <span className="dbg-draw-marker" style={{ left: `${Math.max(0, Math.min(100, (draw.draw_info as any).u * 100))}%` }} />
              </div>
              <span className="faint num">
                interval [{fmtNumber((draw.draw_info as any).lo)}, {fmtNumber((draw.draw_info as any).hi)}) · u={fmtNumber((draw.draw_info as any).u)}
              </span>
            </div>
          )}
          {stages.length > 0 && (
            <>
              <div className="dbg-subhead">
                <span>Recorded stage snapshots</span>
                <span className="faint">{stages.length} stage snapshot{stages.length === 1 ? "" : "s"} (unchanged stages may be omitted)</span>
              </div>
              <div className="row dbg-stage-tabs" role="tablist" aria-label="Sampler stage snapshots">
                {stages.map((st, i) => (
                  <button
                    key={`${st.stage}-${i}`}
                    type="button"
                    role="tab"
                    aria-selected={validSel === i}
                    className={`btn sm ${validSel === i ? "primary" : ""}`}
                    data-dbg-focus={`dbg-sampler-stage-${i}`}
                    onClick={() => setDebug({ selSamplerStage: i })}
                    onFocus={() => setDebug({ focusId: `dbg-sampler-stage-${i}` })}
                  >
                    {i + 1} · {st.stage}
                  </button>
                ))}
              </div>
              {selected && (
                <div className="dbg-inline-detail" role="tabpanel">
                  <div className="dbg-subhead">
                    <span>
                      Stage <strong className="mono">{selected.stage}</strong>
                    </span>
                    <span className="faint">
                      alive {selected.alive} · entropy {fmtNumber(selected.entropy)} bits · {selected.top?.length ?? 0} top candidates
                    </span>
                  </div>
                  <TopList top={selected.top || []} />
                  {selected.note && <p className="faint">{selected.note}</p>}
                </div>
              )}
            </>
          )}
        </>
      )}
    </section>
  );
}

// --------------------------------------------------------------- stop panel
export function StopPanel({ snapshot, mode }: { snapshot: ControlSnapshot | null; mode: ViewMode }) {
  if (!snapshot) return null;
  const run = snapshot.run;
  const stop = run?.stop;
  const b = snapshot.boundary;
  const stopBoundary = b?.operation === "stop" ? (b.details as any) : null;
  const recovery = snapshot.recovery;
  return (
    <section className="card dbg-card" aria-label="Stop reason and state">
      <div className="card-head">
        <h3>
          Stop reason & control state
          <RevisionStamp snapshot={snapshot} kind={stampKind(mode)} />
        </h3>
        <span className="faint">{mode === "progress" ? "status poll" : "acknowledged"}</span>
      </div>
      <div className="row dbg-meta-row">
        <span className={`pill ${snapshot.state === "failed" || snapshot.state === "expired" ? "danger" : snapshot.state === "complete" ? "ok" : snapshot.state === "paused" || snapshot.state === "ready" ? "accent" : "warn"}`}>
          state {snapshot.state}
        </span>
        <span className="pill">stop reason {snapshot.stop_reason ?? "—"}</span>
        <span className="pill">{snapshot.closed ? "closed" : "open"}</span>
        <span className="pill">valid: {(snapshot.valid_actions || []).join(", ") || "none"}</span>
      </div>
      {snapshot.failure && (
        <div className="dbg-error-box">
          <strong>Failure: {snapshot.failure.reason}</strong>
          <span>{snapshot.failure.message}</span>
        </div>
      )}
      {stop ? (
        <Fields
          items={[
            { label: "model stop reason", value: stop.reason },
            { label: "checks", value: `eos ${stop.eos ? "yes" : "no"} · length ${stop.length ? "yes" : "no"} · context limit ${stop.context_limit ? "yes" : "no"} · stop string ${stop.stop_string != null ? JSON.stringify(stop.stop_string) : "none"}` },
            { label: "max tokens / output count", value: `${stop.max_tokens} / ${stop.output_count}` },
            { label: "eos ids / ignore_eos", value: `[${((stop.eos_ids as any[]) || []).join(", ")}] / ${stop.ignore_eos ? "ignored" : "respected"}` },
            { label: "context length / max positions", value: `${stop.context_length ?? "—"} / ${stop.max_positions ?? "—"}` },
            { label: "stop strings", value: JSON.stringify(stop.stop_strings || []) },
          ]}
        />
      ) : stopBoundary ? (
        <>
          <Fields
            items={[
              { label: "stop check decision", value: stopBoundary.stop ? "stop" : "continue" },
              { label: "reason", value: stopBoundary.reason ?? "—" },
              { label: "eos / length / context", value: `${stopBoundary.eos ? "eos" : "not eos"} · ${stopBoundary.length ? "length reached" : "under length"} · ${stopBoundary.context_limit ? "context limit" : "within context"}` },
              { label: "max tokens / output count", value: `${stopBoundary.max_tokens} / ${stopBoundary.output_count}` },
              { label: "stop string", value: stopBoundary.stop_string != null ? JSON.stringify(stopBoundary.stop_string) : "none" },
            ]}
          />
          <p className="faint">This is the most recent stop-check boundary; no terminal model stop reason has been decided yet.</p>
        </>
      ) : (
        <p className="faint">No terminal model stop has been decided yet.</p>
      )}
      <details className="dbg-details">
        <summary>Recovery hint & allowed actions</summary>
        <div className="dbg-details-body">
          <Fields
            items={[
              { label: "action", value: recovery?.action },
              { label: "reason", value: recovery?.reason },
              { label: "retryable", value: recovery?.retryable ? "yes" : "no" },
              { label: "message", value: recovery?.message },
              { label: "valid actions", value: (recovery?.valid_actions || []).join(", ") || "—" },
              { label: "session revision", value: snapshot.session_revision },
              { label: "compute revision", value: snapshot.compute_revision },
            ]}
          />
        </div>
      </details>
    </section>
  );
}

export { fmtClock };
