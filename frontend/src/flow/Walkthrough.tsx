import { useMemo, useState } from "react";
import { decode } from "../api";
import { useLab } from "../store";
import { css, vis } from "../lib/color";
import { attentionLayer, buildAttentionCaption, tokenCaption } from "./narratorScript";
import { AttentionBeams } from "./AttentionBeams";
import { visibleSamplerStages, type WalkSnapshot } from "./useWalkthrough";
import type { FlowData, SamplerPreview, SamplerStage, LocalSamplerCfg } from "./samplerPreview";

export function walkthroughCaption(
  s: WalkSnapshot,
  step: number,
  cfg: LocalSamplerCfg,
  vocab: number,
  dim: number,
) {
  const f = s.flow,
    p = s.preview,
    last = f.tokens[f.pos],
    chosen = p.chosen;
  const state = useLab.getState().state;
  const gen = state?.tokens.filter((t) => t.src === "gen").length ?? 0;
  return (
    [
      `This is everything the model can see: ${f.tokens.length - gen} pieces from your prompt${gen ? `, and ${gen} it wrote itself` : ""}. It will predict what comes next.`,
      f.compose.template_used
        ? "It’s wrapped in the chat format, so the model knows it’s the assistant’s turn to reply."
        : "No chat template: the text goes in exactly as written.",
      `The text is cut into ${f.tokens.length} pieces called tokens. Common words are one piece; rare words get split.`,
      `The model never sees letters. Each piece is swapped for its number in a dictionary of ${vocab.toLocaleString()} tokens: “${tokenCaption(last.text)}” is #${last.id}.`,
      `Each number picks one row out of a big table. That row, ${dim} numbers long, is the token’s starting meaning. Similar words have similar rows.`,
      "Each layer does two things: it looks back at earlier words (attention), then thinks about what it found (MLP). Both add to the token’s numbers instead of replacing them.",
      buildAttentionCaption(f),
      "Each layer refines the same token’s numbers. The large word is the best guess at this layer, not a word added to the text yet.",
      `The final numbers are compared with every one of the ${vocab.toLocaleString()} tokens. Each gets a score; here are the top ones. “${tokenCaption(f.top[0]?.text ?? "")}” leads with ${Math.round((f.top[0]?.p ?? 0) * 100)}%.`,
      p.greedy
        ? "Greedy mode: no randomness, the top word always wins."
        : cfg.temperature === 1
          ? "Temperature is 1, so it leaves the chances as they are. Filters then remove words and the remaining chances add up to 100%."
          : `Temperature ${cfg.temperature} makes the chances ${cfg.temperature > 1 ? "more even" : "sharper"}. Filters then remove words and the remaining chances add up to 100%.`,
      p.approximate || p.u === null
        ? `The next word will most likely be “${tokenCaption(chosen?.text ?? "")}”. This preview is approximate.`
        : `A random number between 0 and 1 is drawn: ${p.u.toFixed(4)}. It lands in “${tokenCaption(chosen?.text ?? "")}”’s slice, so “${tokenCaption(chosen?.text ?? "")}” is picked (${chance(chosen?.p ?? 0)} chance).`,
      `“${tokenCaption(chosen?.text ?? "")}” ${p.approximate ? "will most likely be" : "would be"} added to the text. The model has already stored what it worked out about every earlier word (the KV cache), so for the next word it only processes this one new token. Press Add the word to keep this prediction.`,
    ][step - 1] ?? ""
  );
}

export function Walkthrough({
  snapshot,
  step,
  cfg,
}: {
  snapshot: WalkSnapshot;
  step: number;
  cfg: LocalSamplerCfg;
}) {
  const { flow: f, preview: p } = snapshot;
  const [cell, setCell] = useState(f.layers.length - 1);
  const [stage, setStage] = useState(0);
  const [lookup, setLookup] = useState(f.pos);
  const last = f.tokens[f.pos];
  const tokenIndices = f.tokens.map((_, i) => i).slice(-12);
  const strips = useMemo(() => decode(f.embeddings.strips)!.data, [f]);
  const attention = attentionLayer(f);
  const stages = visibleSamplerStages(p);
  const stageNow = stages[stage],
    stagePrev = stages[Math.max(0, stage - 1)];
  const contextGroups: { generated: boolean; text: string }[] = [];
  f.tokens.forEach((token, i) => {
    const generated = useLab.getState().state?.tokens[i]?.src === "gen";
    const previous = contextGroups.at(-1);
    if (previous && previous.generated === generated) previous.text += token.text;
    else contextGroups.push({ generated, text: token.text });
  });
  const slices = pickSlices(f, p);
  const shownToken = f.tokens[lookup] ?? last;
  const ribbon = (idx: number) => {
    const vals = Array.from(strips.slice(idx * 48, idx * 48 + 48));
    const max = Math.max(...vals.map(Math.abs), 1e-6);
    return (
      <div className="lookup-ribbon" data-token-id={f.tokens[idx]?.id}>
        {vals.map((v, j) => (
          <i key={j} data-value={v} style={{ background: css("div", 0.5 + v / max / 2) }} />
        ))}
      </div>
    );
  };
  const pieces = (
    <div className="walk-pieces">
      {f.tokens.length > 12 && (
        <small className="walk-batch">{f.tokens.length - 12} earlier pieces together</small>
      )}
      {tokenIndices.map((i) => (
        <span key={i} data-token-id={f.tokens[i].id} className={i === f.pos ? "walk-last" : ""}>
          <span className="walk-piece-text">{vis(f.tokens[i].text)}</span>
          {step === 4 && <strong> · {f.tokens[i].id}</strong>}
        </span>
      ))}
    </div>
  );
  return (
    <div className="walk-explanation" data-walk-step={step}>
      {step === 1 && (
        <div className="walk-context">
          {contextGroups.map((group, i) => (
            <span key={i} className={group.generated ? "model-written" : ""}>
              {group.text}
              {group.generated && <small> written by the model </small>}
            </span>
          ))}
        </div>
      )}
      {step === 2 && (
        <div className="walk-template">
          {f.compose.rendered.split(/(<\|[^|]+\|>)/g).map((s, i) => (
            <span key={i} className={s.startsWith("<|") ? "flow-special" : ""}>
              {s}
            </span>
          ))}
        </div>
      )}
      {(step === 3 || step === 4) && pieces}
      {step === 5 && (
        <>
          <label>
            Token{" "}
            <select value={lookup} onChange={(e) => setLookup(Number(e.target.value))}>
              {f.tokens.map((token, i) => (
                <option key={i} value={i}>
                  {i + 1} · {tokenCaption(token.text)}
                </option>
              ))}
            </select>
          </label>
          <div className="walk-lookup">
            <div className="lookup-table">
              <small>Embedding table</small>
              <div>#0 …</div>
              <div className="lookup-row" data-row-id={shownToken.id}>
                #{shownToken.id} · {vis(shownToken.text)}
              </div>
              <div>… #{(useLab.getState().info?.arch.vocab ?? 49152) - 1}</div>
            </div>
            <div>
              <b>
                Row #{shownToken.id} → {useLab.getState().info?.arch.d_model ?? 576} numbers
              </b>
              {ribbon(lookup)}
              <small>The 48 beads summarize groups of the real embedding numbers.</small>
            </div>
          </div>
        </>
      )}
      {step === 6 && (
        <div className="walk-layer-model">
          <p>Layer {f.layers.find((l) => l.layer >= 0)?.layer}: two additions to the same stream</p>
          <div className="walk-addends">
            {[
              ["attention", f.layers.find((l) => l.layer >= 0)?.attn_norm],
              ["MLP", f.layers.find((l) => l.layer >= 0)?.mlp_norm],
            ].map(([name, n]) => (
              <div key={String(name)}>
                {name}
                <small>size {Number(n ?? 0).toFixed(2)}</small>
                <b
                  style={{
                    fontSize:
                      14 +
                      (38 * Number(n ?? 0)) /
                        Math.max(
                          1,
                          ...f.layers
                            .filter((l) => l.layer >= 0)
                            .slice(0, 1)
                            .flatMap((l) => [l.attn_norm ?? 0, l.mlp_norm ?? 0]),
                        ),
                  }}
                >
                  +
                </b>
              </div>
            ))}
          </div>
          <div className="walk-stream">{vis(last.text)} · running numbers → updated numbers</div>
        </div>
      )}
      {step === 7 &&
        (attention ? (
          <>
            <b>
              Layer {attention.layer} · information returns to “{tokenCaption(last.text)}”
            </b>
            {attention !== f.layers.at(-1) && (
              <p>
                The final layer adds no attention output. This diagram uses layer {attention.layer},
                which does contribute.
              </p>
            )}
            <AttentionBeams attends={attention.attends} lastPos={f.pos} lastText={vis(last.text)} />
          </>
        ) : (
          <p className="walk-no-attention">No layer currently adds attention information.</p>
        ))}
      {step === 8 && (
        <div className="walk-guess" data-layer={f.layers[cell]?.layer}>
          <small>
            {(f.layers[cell]?.layer ?? -1) < 0
              ? "Before the layers (just the embedding)"
              : `Layer ${f.layers[cell]?.layer} · best guess so far`}
          </small>
          <select
            aria-label="Inspect layer"
            value={cell}
            onChange={(e) => setCell(Number(e.target.value))}
          >
            {f.layers.map((l, i) => (
              <option key={i} value={i}>
                {l.layer < 0 ? "Embedding" : "Layer " + l.layer}
              </option>
            ))}
          </select>
          <strong key={cell}>{vis(f.layers[cell]?.guess.text ?? "")}</strong>
          <span className="walk-last">
            {vis(last.text)} · {cell + 1} / {f.layers.length}
          </span>
        </div>
      )}
      {step === 9 && (
        <div className="walk-lookup">
          <div className="output-table lookup-table">
            One vector in
            <br />↓<br />
            one score per token out
          </div>
          <div className="walk-score">
            {f.top.slice(0, 6).map((r) => (
              <div key={r.id}>
                {vis(r.text)}{" "}
                <span className="walk-bar">
                  <i className="walk-bar-fill" style={{ transform: `scaleX(${r.p})` }} />
                </span>
                {(r.p * 100).toFixed(1)}%
              </div>
            ))}
          </div>
        </div>
      )}
      {step === 10 && (
        <>
          {!p.greedy && stages.length > 1 && (
            <div className="row">
              {stages.map((item, i) => (
                <button
                  type="button"
                  key={i}
                  className={stage === i ? "btn sm primary" : "btn sm"}
                  aria-pressed={stage === i}
                  onClick={() => setStage(i)}
                >
                  {i + 1} · {item.stage.replaceAll("_", " ")}
                </button>
              ))}
            </div>
          )}
          <b>{p.greedy ? "Greedy: keep the top word" : stageCaption(stageNow, cfg)}</b>
          <p className="faint">
            {cfg.top_k === 0 ? "Top-k is off. " : ""}
            {cfg.top_p === 1 ? "Top-p is off. " : ""}
            {cfg.min_p === 0 ? "Min-p is off. " : ""}The top 12 words are shown. Unchanged stages
            are skipped.
          </p>
          <div className="walk-stage-bars" data-stage={stageNow?.stage}>
            {Array.from(
              new Set([
                ...(stagePrev?.top.slice(0, 12).map((r) => r.id) ?? []),
                ...(stageNow?.top.slice(0, 12).map((r) => r.id) ?? []),
              ]),
            )
              .slice(0, 12)
              .map((id) => {
                const old = stagePrev?.top.find((r) => r.id === id),
                  r = stageNow?.top.find((r) => r.id === id),
                  gone =
                    (stageNow?.removedIds?.includes(id) ?? false) ||
                    (!r &&
                      (Boolean(stageNow?.complete) ||
                        (stageNow?.alive ?? 0) <= (stageNow?.top.length ?? 0)));
                return (
                  <div className="walk-stage-bar" data-id={id} data-removed={gone} key={id}>
                    {vis(r?.text ?? old?.text ?? "")}
                    <span className="walk-bar">
                      <i
                        style={{
                          transform: `scaleX(${r?.p ?? 0})`,
                        }}
                      />
                    </span>
                    <small>
                      {gone
                        ? "removed"
                        : r
                          ? `${(r.p * 100).toFixed(1)}%`
                          : "outside shown leaders"}
                    </small>
                  </div>
                );
              })}
          </div>
        </>
      )}
      {step === 11 && (
        <div className="walk-random">
          <div className="walk-slices">
            {slices.map((slice, i) => (
              <span
                key={i}
                data-id={slice.id}
                className={`walk-slice ${slice.chosen ? "chosen" : ""}`}
                style={{ left: `${slice.start * 100}%`, width: `${slice.p * 100}%` }}
                title={`${vis(slice.text)}: ${slice.p}`}
              >
                {vis(slice.text)}
              </span>
            ))}
            <i className="walk-pointer" data-u={p.u} style={{ left: `${(p.u ?? 0) * 100}%` }} />
          </div>
          {p.chosen && (
            <div className="walk-pick-callout" data-token-id={p.chosen.id}>
              <span
                className="walk-pick-link"
                style={{ left: `${(p.u ?? 0) * 100}%` }}
                aria-hidden="true"
              />
              <strong>
                {p.approximate ? "Most likely" : "Picked"}: {vis(p.chosen.text)}
              </strong>
              <span>
                {chance(p.chosen.p)} chance · token #{p.chosen.id}
              </span>
            </div>
          )}
          <small>
            {p.approximate || p.u === null ? "Approximate: most likely" : `u = ${p.u.toFixed(4)}`}
          </small>
        </div>
      )}
      {step === 12 && (
        <>
          <div className="walk-memory">K/V slot · {vis(p.chosen?.text ?? "")}</div>
          <p>Use Add the word to keep this prediction.</p>
        </>
      )}
    </div>
  );
}
export function stageCaption(stage: SamplerStage | undefined, cfg: LocalSamplerCfg) {
  if (!stage) return "The remaining words are ready for the random pick.";
  const { stage: name, alive } = stage;
  const count = alive.toLocaleString();
  if (name === "raw")
    return `All ${count} tokens are still in play (top 12 shown). These are the starting chances.`;
  if (name === "bias") {
    const banned = stage.removedText?.map((text) => `“${tokenCaption(text)}”`).join(", ");
    return `${banned ? `Ban ${banned}; remove the banned words at this point in the sampler order.` : "Apply the token bans and score adjustments."} ${count} tokens remain in play.`;
  }
  if (name === "temperature" && cfg.temperature === 1)
    return "Temperature is 1, so it does not change these chances.";
  if (name === "top_k" && cfg.top_k === 0) return "Top-k is off; it removes no words.";
  if (name === "temperature")
    return `Temperature ${cfg.temperature} makes the chances ${cfg.temperature > 1 ? "more even" : "sharper"}. All ${count} tokens are still in play (top 12 shown).`;
  const title =
    name === "top_k"
      ? `Keep the ${cfg.top_k} words with the highest scores`
      : name === "top_p"
        ? `Keep the most likely words until their chances add up to ${Math.round(cfg.top_p * 100)}%`
        : name === "min_p"
          ? `Keep words with at least ${Math.round(cfg.min_p * 100)}% of the favourite’s chance`
          : `Apply ${name.replaceAll("_", " ")}`;
  return `${title}. ${count} words remain; their chances now add up to 100%.`;
}

/** Keep the exact chosen interval visible even when it falls beyond the shown leaders. */
export function pickSlices(flow: FlowData, preview: SamplerPreview) {
  type Slice = { id?: number; text: string; p: number; chosen: boolean; start: number };
  const chosen = !preview.approximate ? preview.chosen : null;
  const draw = flow.sampler?.draw;
  let lo: number | undefined, hi: number | undefined;
  if (
    chosen &&
    flow.sampler?.chosen?.id === chosen.id &&
    Number.isFinite(draw?.lo) &&
    Number.isFinite(draw?.hi)
  ) {
    // topk() and the draw's sort() need not order equal probabilities alike.
    // The recorded interval, including for a displayed leader, is authoritative.
    lo = draw.lo;
    hi = draw.hi;
  } else if (chosen) {
    const final = preview.stages.at(-1);
    const rank = final?.top.findIndex((row) => row.id === chosen.id) ?? -1;
    if (final?.complete && rank >= 0) {
      lo = final.top.slice(0, rank).reduce((sum, row) => sum + row.p, 0);
      hi = lo + chosen.p;
    }
  }
  let rows = [...preview.rows];
  if (chosen && lo !== undefined && rows.some((row) => row.id === chosen.id)) {
    const tied = rows.filter((row) => row.p === chosen.p);
    const otherTies = tied.filter((row) => row.id !== chosen.id);
    const higher = rows.filter((row) => row.p > chosen.p);
    const lower = rows.filter((row) => row.p < chosen.p);
    const groupStart = higher.reduce((sum, row) => sum + row.p, 0);
    const slot = Math.max(
      0,
      Math.min(otherTies.length, Math.round((lo - groupStart) / Math.max(chosen.p, 1e-30))),
    );
    otherTies.splice(slot, 0, chosen);
    rows = [...higher, ...otherTies, ...lower];
  }
  const slices: Slice[] = [];
  let cursor = 0,
    inserted = false;
  const insertChosen = () => {
    if (!chosen || lo === undefined || hi === undefined || inserted) return;
    if (cursor < lo) slices.push({ text: "other", p: lo - cursor, chosen: false, start: cursor });
    slices.push({ id: chosen.id, text: chosen.text, p: hi - lo, chosen: true, start: lo });
    cursor = hi;
    inserted = true;
  };
  for (const row of rows) {
    if (row.id === chosen?.id && lo !== undefined) {
      insertChosen();
      continue;
    }
    if (!inserted && lo !== undefined && cursor + row.p > lo + 1e-7) insertChosen();
    slices.push({ ...row, chosen: row.id === chosen?.id, start: cursor });
    cursor += row.p;
  }
  insertChosen();
  if (cursor < 1 - 1e-9)
    slices.push({ text: "other", p: 1 - cursor, chosen: false, start: cursor });
  return slices;
}

/** Keep tiny but real chances readable without inflating their probability slices. */
export function chance(probability: number) {
  return `${new Intl.NumberFormat(undefined, { maximumSignificantDigits: 3 }).format(probability * 100)}%`;
}
