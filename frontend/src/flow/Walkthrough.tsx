import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { decode } from "../api";
import { useLab } from "../store";
import { css, vis } from "../lib/color";
import { FlightController } from "./flight";
import {
  attentionLayer,
  buildAttentionCaption,
  computeLayerCues,
  tokenCaption,
} from "./narratorScript";
import { AttentionBeams } from "./AttentionBeams";
import { layerStops, visibleSamplerStages, STEP_STATIONS, type WalkSnapshot } from "./useWalkthrough";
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
      `“${tokenCaption(s.replay ? last.text : (chosen?.text ?? ""))}” ${s.replay ? "was" : p.approximate ? "will most likely be" : "would be"} added to the text. The model has already stored what it worked out about every earlier word (the KV cache), so for the next word it only processes this one new token.${s.replay ? "" : " Press Add the word to keep this prediction."}`,
    ][step - 1] ?? ""
  );
}

export function Walkthrough({
  snapshot,
  step,
  epoch,
  paused,
  reduced,
  mult,
  root,
  cfg,
  onCaption,
}: {
  snapshot: WalkSnapshot;
  step: number;
  epoch: number;
  paused: boolean;
  reduced: boolean;
  mult: number;
  root: HTMLElement | null;
  cfg: LocalSamplerCfg;
  onCaption: (s: string) => void;
}) {
  const { flow: f, preview: p, replay } = snapshot;
  const [pickLanded, setPickLanded] = useState(false);
  const [cell, setCell] = useState(0),
    [stage, setStage] = useState(0),
    [lookup, setLookup] = useState(f.pos);
  const panel = useRef<HTMLDivElement>(null),
    flight = useRef(new FlightController());
  const last = f.tokens[f.pos],
    tokenIndices = useMemo(() => f.tokens.map((_, i) => i).slice(-12), [f]);
  const strips = useMemo(() => decode(f.embeddings.strips)!.data, [f]);
  const attention = attentionLayer(f);
  const stages = useMemo(() => visibleSamplerStages(p), [p]);
  const at = Math.min(stage, stages.length - 1),
    stageNow = stages[at],
    stagePrev = stages[Math.max(0, at - 1)];
  const target = root?.querySelector(`[data-station="${STEP_STATIONS[step - 1]}"] > .card`);
  useEffect(() => {
    if (!root || !step) return;
    const overlay = document.createElement("div");
    overlay.className = "flight-layer";
    overlay.setAttribute("aria-hidden", "true");
    root.append(overlay);
    flight.current.attach(overlay);
    flight.current.setReduced(reduced);
    const timers: number[] = [],
      animations: Animation[] = [];
    const instant = reduced || paused;
    setPickLanded(instant);
    const later = (ms: number, fn: () => void) => {
      if (!instant) timers.push(window.setTimeout(fn, ms * mult));
    };
    const animate = (el: Element | null, frames: Keyframe[], duration = 800, delay = 0) => {
      if (!el || instant) return;
      const a = el.animate(frames, {
        duration: duration * mult,
        delay: delay * mult,
        easing: "cubic-bezier(.22,1,.36,1)",
      });
      animations.push(a);
      a.onfinish = () => a.cancel();
    };
    const q = (sel: string) => panel.current?.querySelector(sel) ?? null;
    const fly = (from: Element | null, to: Element | null, label: string, duration = 800) => {
      if (!instant)
        flight.current.flyChip({ fromEl: from, toEl: to, label, duration: duration * mult });
    };
    setCell(instant ? f.layers.length - 1 : 0);
    setStage(instant ? stages.length - 1 : 0);
    setLookup(f.pos);
    if (instant && step === 8) {
      const cues = computeLayerCues(f);
      onCaption(
        cues.at(-1)?.text ??
          `The final guess is “${tokenCaption(f.layers.at(-1)?.guess.text ?? "")}”.`,
      );
    }
    if (instant && step === 10)
      onCaption(
        p.greedy
          ? "Greedy mode: no randomness, the top word always wins."
          : stageCaption(stages.at(-1), cfg),
      );
    const view = panel.current;
    if (view) view.scrollIntoView({ block: "nearest", behavior: "instant" });
    // Mark the token we follow throughout; IDs remain visible even in Simple here.
    const original = root.querySelector(".flow-tok:last-child");
    original?.classList.add("walk-last");
    if (step === 2)
      q(".walk-template")
        ?.querySelectorAll("span")
        .forEach((el, i) =>
          animate(
            el,
            [
              { transform: `translateX(${i % 2 ? -100 : 100}px)`, opacity: 0 },
              { transform: "none", opacity: 1 },
            ],
            900,
          ),
        );
    if (step === 3) {
      later(800, () =>
        fly(
          root.querySelector(".walk-batch"),
          root.querySelector(".flow-tok"),
          `${Math.max(0, f.tokens.length - 12)} earlier tokens`,
          850,
        ),
      );
      root
        .querySelector(".walk-split-origin")
        ?.scrollIntoView({ block: "center", behavior: "instant" });
      later(650, () =>
        root
          .querySelector(".flow-tok-list")
          ?.scrollIntoView({ block: "center", behavior: "smooth" }),
      );
      root
        .querySelector(".walk-split-origin")
        ?.querySelectorAll("span[data-token-id]")
        .forEach((el, i) => {
          animate(el, [{ transform: `translateX(${-i * 8}px)` }, { transform: "none" }], 700);
          later(750 + i * 55, () =>
            fly(
              el,
              root.querySelectorAll(".flow-tok")[tokenIndices[i]],
              vis(f.tokens[tokenIndices[i]].text),
              850,
            ),
          );
        });
    }
    if (step === 4)
      q(".walk-pieces")
        ?.querySelectorAll("[data-token-id]")
        .forEach((el, i) => {
          animate(
            el,
            [
              { transform: "rotateY(0deg)" },
              { transform: "rotateY(90deg)", offset: 0.3 },
              { transform: "rotateY(0deg)", offset: 0.55 },
              { transform: "rotateY(-90deg)", offset: 0.75 },
              { transform: "none" },
            ],
            800,
            i * 60,
          );
          animate(
            el.querySelector(".walk-piece-text"),
            [
              { opacity: 1 },
              { opacity: 0, offset: 0.3 },
              { opacity: 0, offset: 0.75 },
              { opacity: 1 },
            ],
            800,
            i * 60,
          );
          animate(
            el.querySelector("strong"),
            [
              { opacity: 0 },
              { opacity: 0, offset: 0.3 },
              { opacity: 1, offset: 0.55 },
              { opacity: 1 },
            ],
            800,
            i * 60,
          );
        });
    if (step === 5) {
      const run = (idx: number, offset: number, duration: number) =>
        later(offset, () => {
          setLookup(idx);
          fly(
            root.querySelectorAll(".flow-tok")[idx],
            q(".lookup-row"),
            `#${f.tokens[idx].id}`,
            duration,
          );
          later(duration, () => {
            const strip = root.querySelector(`.flow-vec-row[data-token-index="${idx}"]`);
            if (!instant)
              flight.current.flyChip({
                fromEl: q(".lookup-row"),
                toEl: strip,
                label: "",
                clone: q(".lookup-ribbon"),
                duration: duration * mult,
              });
            animate(
              q(".lookup-ribbon"),
              [{ transform: "scaleX(0)" }, { transform: "scaleX(1)" }],
              duration,
            );
          });
        });
      if (!instant) {
        run(f.pos, 0, 700);
        tokenIndices
          .filter((i) => i !== f.pos)
          .slice(-2)
          .forEach((idx, k) => run(idx, 1500 + k * 600, 280));
        later(2800, () => setLookup(f.pos));
      }
    }
    if (step === 6) {
      fly(
        root.querySelector(".flow-vec-row:last-child .flow-vec"),
        q(".walk-stream"),
        vis(last.text),
        800,
      );
      q(".walk-addends")
        ?.querySelectorAll("b")
        .forEach((el, i) =>
          animate(
            el,
            [
              { transform: "translateY(-65px)", opacity: 0 },
              { transform: "translateY(45px)", opacity: 1 },
              { transform: "translateY(65px)", opacity: 0 },
            ],
            850,
            800 + i * 350,
          ),
        );
    }
    if (step === 8) {
      const cells = Array.from(root.querySelectorAll(".flow-lc"));
      let offset = 0;
      layerStops(f).forEach((duration, i) => {
        later(offset, () => {
          setCell(i);
          const l = f.layers[i];
          const cue = computeLayerCues(f).find((c) => c.cellIndex === i);
          if (cue) onCaption(cue.text);
          if (!instant)
            flight.current.flyChip({
              fromEl: i ? cells[i - 1] : root.querySelector(".flow-vec-row:last-child"),
              toEl: cells[i],
              label: vis(last.text),
              guess: vis(l.guess.text),
              duration: duration * mult,
            });
          cells.forEach((el, k) => el.classList.toggle("walk-cell-active", k === i));
          animate(cells[i], [{ transform: "scale(1.15)" }, { transform: "none" }], duration);
        });
        offset += duration;
      });
    }
    if (step === 9) {
      fly(root.querySelector(".flow-lc:last-child"), q(".output-table"), vis(last.text), 800);
      q(".walk-score")
        ?.querySelectorAll(".walk-bar-fill")
        .forEach((el) =>
          animate(
            el,
            [{ transform: "scaleX(0)" }, { transform: (el as HTMLElement).style.transform }],
            900,
            800,
          ),
        );
    }
    if (step === 10 && !p.greedy) {
      stages.forEach((s, i) => {
        later(i * 1800, () => {
          setStage(i);
          onCaption(stageCaption(s, cfg));
        });
      });
    }
    if (step === 11) {
      later(2200, () => setPickLanded(true));
      animate(
        q(".walk-pointer"),
        [{ transform: `translateX(${-(p.u ?? 0) * 100}cqw)` }, { transform: "translateX(0)" }],
        2200,
      );
      animate(
        q(".walk-slice.chosen"),
        [{ transform: "translateY(0)" }, { transform: "translateY(-10px)" }],
        500,
        2200,
      );
    }
    if (step === 12) {
      const newToken = replay
        ? root.querySelector(".flow-tok:last-child")
        : root.querySelector(".walk-new-token");
      later(150, () => newToken?.scrollIntoView({ block: "center", behavior: "smooth" }));
      if (replay && snapshot.origin && !instant) {
        flight.current.flyChip({
          origin: snapshot.origin,
          toEl: newToken,
          label: snapshot.origin.label,
          duration: 900 * mult,
        });
      } else {
        fly(
          root.querySelector('[data-station="7"] .marker') ??
            root.querySelector('[data-station="7"]'),
          newToken,
          vis(replay ? last.text : (p.chosen?.text ?? "")),
          900,
        );
      }
      later(1000, () => {
        const slots = Array.from(
          root.querySelectorAll(".flow-slot:not(.new):not(.ghost):not(.more)"),
        );
        const memory = replay ? (slots.at(-1) ?? null) : root.querySelector(".flow-slot.new");
        memory?.scrollIntoView({ block: "nearest", behavior: "smooth" });
        fly(newToken, memory, `K/V · ${vis(replay ? last.text : (p.chosen?.text ?? ""))}`, 700);
        animate(
          memory,
          [
            { transform: "translateY(-45px)", opacity: 0 },
            { transform: "none", opacity: 1 },
          ],
          700,
        );
        animate(
          q(".walk-memory"),
          [
            { transform: "translateY(-45px)", opacity: 0 },
            { transform: "none", opacity: 1 },
          ],
          700,
        );
      });
    }
    return () => {
      timers.forEach(clearTimeout);
      animations.forEach((a) => a.cancel());
      flight.current.clearAll();
      overlay.remove();
      original?.classList.remove("walk-last");
      root
        .querySelectorAll(".walk-cell-active")
        .forEach((el) => el.classList.remove("walk-cell-active"));
    };
    // A step owns all timers, clones, and WAAPI animations; Pause jumps to its end state.
  }, [step, epoch, paused, reduced, mult, root, snapshot]);
  useEffect(() => {
    if (step !== 10 || !stageNow || !panel.current || reduced || paused) return;
    const animations: Animation[] = [];
    panel.current.querySelectorAll<HTMLElement>(".walk-stage-bar").forEach((row) => {
      const id = Number(row.dataset.id);
      const oldP = stagePrev?.top.find((r) => r.id === id)?.p ?? 0;
      const newP = stageNow.top.find((r) => r.id === id)?.p ?? 0;
      const removed = row.dataset.removed === "true";
      const el = removed ? row : row.querySelector("i");
      if (!el) return;
      const frames = removed
        ? [
            { transform: "translateY(0)", opacity: 1 },
            { transform: "translateY(18px)", opacity: 0.3 },
          ]
        : [{ transform: `scaleX(${oldP})` }, { transform: `scaleX(${newP})` }];
      const a = el.animate(frames, { duration: 850 * mult, easing: "ease-out" });
      animations.push(a);
      a.onfinish = () => {
        if (removed) {
          const fill = row.querySelector<HTMLElement>("i");
          if (fill) fill.style.transform = "scaleX(0)";
        }
        a.cancel();
      };
    });
    return () => animations.forEach((a) => a.cancel());
  }, [step, stage, stageNow, stagePrev, reduced, paused, mult]);
  if (!target || !step) return null;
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
    <>
      {step === 3 &&
        root?.querySelector('[data-station="1"] > .card') &&
        createPortal(
          <div className="walk-split-origin">{pieces}</div>,
          root.querySelector('[data-station="1"] > .card')!,
        )}
      {createPortal(
        <div ref={panel} className="walk-explanation" data-walk-step={step}>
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
          {step === 3 && (
            <p>
              Pieces travel from your text above into the token row. Each boundary is a real
              tokenizer boundary.
            </p>
          )}
          {step === 4 && pieces}
          {step === 5 && (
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
          )}
          {step === 6 && (
            <div className="walk-layer-model">
              <p>
                Layer {f.layers.find((l) => l.layer >= 0)?.layer}: two additions to the same stream
              </p>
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
              <div className="walk-stream">
                {vis(last.text)} · running numbers → updated numbers
              </div>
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
                    The final layer adds no attention output. This diagram uses layer{" "}
                    {attention.layer}, which does contribute.
                  </p>
                )}
                <AttentionBeams
                  teachingScale={mult}
                  attends={attention.attends}
                  lastPos={f.pos}
                  lastText={vis(last.text)}
                  layerKey={attention.layer}
                  isTimelineActive={false}
                  teaching={!paused && !reduced}
                />
              </>
            ) : (
              <p className="walk-no-attention">
                No layer currently adds attention information. No attention lines or information
                dots are drawn.
              </p>
            ))}
          {step === 8 && (
            <div className="walk-guess" data-layer={f.layers[cell]?.layer}>
              <small>
                {(f.layers[cell]?.layer ?? -1) < 0
                  ? "Before the layers (just the embedding)"
                  : `Layer ${f.layers[cell]?.layer} · best guess so far`}
              </small>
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
              <b>{p.greedy ? "Greedy: keep the top word" : stageCaption(stageNow, cfg)}</b>
              <p className="faint">
                {cfg.top_k === 0 ? "Top-k is off. " : ""}
                {cfg.top_p === 1 ? "Top-p is off. " : ""}
                {cfg.min_p === 0 ? "Min-p is off. " : ""}The top 12 words are shown. Unchanged
                stages are skipped.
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
                              transform: `scaleX(${gone && !paused && !reduced ? (old?.p ?? 0) : (r?.p ?? 0)})`,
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
            <div className={`walk-random${pickLanded ? " pick-landed" : ""}`}>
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
              {pickLanded && p.chosen && (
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
                {p.approximate || p.u === null
                  ? "Approximate: most likely"
                  : `u = ${p.u.toFixed(4)}`}
              </small>
            </div>
          )}
          {step === 12 && (
            <>
              <div className="walk-memory">
                K/V slot · {vis(replay ? last.text : (p.chosen?.text ?? ""))}
              </div>
              <p>
                {replay
                  ? "The word is now in the context. Only this new token needs processing."
                  : "Prediction preview: Add the word keeps it in your context."}
              </p>
            </>
          )}
        </div>,
        target,
      )}
    </>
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
