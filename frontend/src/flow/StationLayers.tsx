import { tokenCaption } from "./narratorScript";
import React, { useState } from "react";
import { api } from "../api";
import { FlowChange, useLab } from "../store";
import { Info } from "../components/Info";
import { Skeleton, Slider } from "../components/ui";
import { fmt, heatStyle, pct, vis } from "../lib/color";
import { AnimatedNumber } from "../lib/motion";
import { AttentionBeams } from "./AttentionBeams";
import type { FlowData } from "./samplerPreview";

type TimelineState = "idle" | "pending" | "on" | "done";

type Props = {
  flow: FlowData;
  isStale: boolean;
  isFirstStale: boolean;
  onRerun: () => void;
  rerunning: boolean;
  busy: boolean;
  changes: FlowChange[];
  onEdit: (change: Omit<FlowChange, "id">) => void;
  onUndo: (changeId: string) => void;
  runMuted: <T>(fn: () => Promise<T>) => Promise<T>;
  withEditLock: (fn: () => Promise<void>) => Promise<void>;
  timelineState: TimelineState;
  stationRef?: React.Ref<HTMLElement>;
  onInteract?: () => void;
};

export function StationLayers({
  flow,
  isStale,
  isFirstStale,
  onRerun,
  rerunning,
  busy,
  changes,
  onEdit,
  onUndo,
  runMuted,
  withEditLock,
  timelineState,
  stationRef,
  onInteract,
}: Props) {
  const { state, info, flowState, setFlowState } = useLab();
  const [steerOpen, setSteerOpen] = useState(false);
  const [changeOpen, setChangeOpen] = useState(false);
  const [vecName, setVecName] = useState("");
  const [coef, setCoef] = useState(5);
  const [buildingHappy, setBuildingHappy] = useState(false);

  const defaultLayer = flow.layers.length > 0 ? flow.layers[flow.layers.length - 1].layer : -1;
  const selLayerNum = flowState.selLayerNum ?? defaultLayer;
  const foundIdx = flow.layers.findIndex((l) => l.layer === selLayerNum);
  const safeIdx = foundIdx >= 0 ? foundIdx : Math.max(0, flow.layers.length - 1);
  const cell = flow.layers[safeIdx];

  const lastTok = flow.tokens[flow.pos];
  const nTotalLayers = info?.arch?.n_layers ?? 30;
  const nActiveLayers = Math.max(0, flow.layers.filter((l) => l.layer >= 0).length);
  const fullOrder = Array.from({ length: nTotalLayers }, (_, i) => i);
  const curOrder: number[] = state?.knobs?.layer_order ?? fullOrder;
  const skippedLayers = fullOrder.filter((l) => !curOrder.includes(l));

  const isLayerSkipped = cell && cell.layer >= 0 && !curOrder.includes(cell.layer);
  const canSkipCurrent = !isLayerSkipped && curOrder.length > 1;
  const attnOffIv =
    cell && cell.layer >= 0
      ? state?.interventions.find(
          (iv) => iv.enabled && iv.type === "component" && iv.component === "attn" && iv.layer === cell.layer && Number(iv.scale) === 0,
        )
      : undefined;
  const mlpOffIv =
    cell && cell.layer >= 0
      ? state?.interventions.find(
          (iv) => iv.enabled && iv.type === "component" && iv.component === "mlp" && iv.layer === cell.layer && Number(iv.scale) === 0,
        )
      : undefined;

  const chosenVec = vecName || state?.vectors.at(-1)?.name || "";

  const setLayerOrder = async (next: number[] | null) => {
    await runMuted(() => useLab.getState().act("/knobs", { layer_order: next }));
  };

  const unskipLayer = (layerNum: number) => {
    onInteract?.();
    return withEditLock(async () => {
      const liveCur: number[] = useLab.getState().state?.knobs?.layer_order ?? fullOrder;
      if (liveCur.includes(layerNum)) return;
      const next = [...liveCur, layerNum].sort((a, b) => a - b);
      const val = JSON.stringify(next) === JSON.stringify(fullOrder) ? null : next;
      await setLayerOrder(val);
      onEdit({
        label: `Layer ${layerNum} restored`,
        undo: async () => {
          const curNow: number[] = useLab.getState().state?.knobs?.layer_order ?? fullOrder;
          const reverted = curNow.filter((l) => l !== layerNum);
          if (reverted.length === 0) return;
          await setLayerOrder(reverted);
        },
      });
    });
  };

  const toggleSkipLayer = () => {
    onInteract?.();
    return withEditLock(async () => {
      if (!cell || cell.layer < 0) return;
      const layerNum = cell.layer;
      const liveCur: number[] = useLab.getState().state?.knobs?.layer_order ?? fullOrder;
      const currentlySkipped = !liveCur.includes(layerNum);
      if (currentlySkipped) {
        const next = [...liveCur, layerNum].sort((a, b) => a - b);
        const val = JSON.stringify(next) === JSON.stringify(fullOrder) ? null : next;
        await setLayerOrder(val);
        onEdit({
          label: `Layer ${layerNum} restored`,
          undo: async () => {
            const curNow: number[] = useLab.getState().state?.knobs?.layer_order ?? fullOrder;
            const reverted = curNow.filter((l) => l !== layerNum);
            if (reverted.length === 0) return;
            await setLayerOrder(reverted);
          },
        });
      } else {
        const next = liveCur.filter((l) => l !== layerNum);
        if (next.length === 0) return;
        await setLayerOrder(next);
        onEdit({
          label: `Layer ${layerNum} skipped`,
          undo: async () => {
            const curNow: number[] = useLab.getState().state?.knobs?.layer_order ?? fullOrder;
            if (curNow.includes(layerNum)) return;
            const restored = [...curNow, layerNum].sort((a, b) => a - b);
            const val = JSON.stringify(restored) === JSON.stringify(fullOrder) ? null : restored;
            await setLayerOrder(val);
          },
        });
      }
    });
  };

  const toggleComponent = (comp: "attn" | "mlp") => {
    onInteract?.();
    return withEditLock(async () => {
      if (!cell || cell.layer < 0) return;
      const layerNum = cell.layer;
      const existing = comp === "attn" ? attnOffIv : mlpOffIv;
      const labelName = comp === "attn" ? "Attention" : "MLP";
      if (existing) {
        const removed = existing;
        await runMuted(() =>
          api.del(`/interventions/${removed.id}`).then((s) => useLab.getState().setState(s)),
        );
        onEdit({
          label: `L${layerNum} ${labelName} turned back on`,
          undo: async () => {
            await runMuted(() =>
              useLab.getState().act("/interventions", { type: "component", component: comp, layer: layerNum, scale: 0 }),
            );
          },
        });
      } else {
        const res = await runMuted(() =>
          useLab.getState().act("/interventions", { type: "component", component: comp, layer: layerNum, scale: 0 }),
        );
        const createdId: number | undefined = res?.created?.id;
        onEdit({
          label: `${labelName} turned off (L${layerNum})`,
          ivId: createdId,
          undo: async () => {
            if (createdId !== undefined) {
              await runMuted(() =>
                api.del(`/interventions/${createdId}`).then((s) => useLab.getState().setState(s)),
              );
            }
          },
        });
      }
    });
  };

  const buildHappyPreset = () => {
    onInteract?.();
    return withEditLock(async () => {
      if (!cell || cell.layer < 0) return;
      setBuildingHappy(true);
      try {
        await runMuted(() =>
          useLab.getState().act("/vectors", {
            kind: "contrast",
            name: "happy",
            positive: [
              "I love this. What a wonderful, happy, joyful day!",
              "This is great, I'm so delighted.",
            ],
            negative: [
              "I hate this. What a terrible, sad, miserable day.",
              "This is awful, I'm so upset.",
            ],
            layer: cell.layer,
            hook: "resid_pre",
            reduce: "mean",
          }),
        );
        setVecName("happy");
      } finally {
        setBuildingHappy(false);
      }
    });
  };

  const applySteer = () => {
    onInteract?.();
    return withEditLock(async () => {
      if (!cell || cell.layer < 0 || !chosenVec) return;
      const layerNum = cell.layer;
      const vec = chosenVec;
      const strength = coef;
      const res = await runMuted(() =>
        useLab.getState().act("/interventions", {
          type: "steer",
          vector: vec,
          layer: layerNum,
          coef: strength,
          hook: "resid_pre",
          positions: "all",
        }),
      );
      const createdId: number | undefined = res?.created?.id;
      setSteerOpen(false);
      onEdit({
        label: `Steered “${vec}” ×${strength} at L${layerNum}`,
        ivId: createdId,
        undo: async () => {
          if (createdId !== undefined) {
            await runMuted(() =>
              api.del(`/interventions/${createdId}`).then((s) => useLab.getState().setState(s)),
            );
          }
        },
      });
    });
  };

  const stCls = [
    "flow-station",
    isStale ? "stale" : "",
    timelineState === "on" ? "on" : "",
    timelineState === "done" ? "done" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <section
      ref={stationRef}
      className={stCls}
      data-station="5"
      style={{ "--layer-count": flow.layers.length } as React.CSSProperties}
    >
      <span className="flow-num">5</span>
      <div className="card">
        <div className="card-head">
          <h3>Thinking, layer by layer</h3>
          <span className="flow-term">
            {nActiveLayers} transformer {nActiveLayers === 1 ? "layer" : "layers"}
            <Info term="layer" />
          </span>
          <span className="spacer" />
          <div className="row">
            {isStale ? (
              <span className="pill warn">Out of date</span>
            ) : (
              changes.map((ch) => (
                <span key={ch.id} className="flow-change-item">
                  <span className="pill warn">Changed: {ch.label}</span>
                  <button
                    type="button"
                    className="link-btn"
                    disabled={busy}
                    onClick={() => {
                      onInteract?.();
                      onUndo(ch.id);
                    }}
                  >
                    Undo
                  </button>
                </span>
              ))
            )}
            {!isStale && (
              <button
                type="button"
                className="btn sm ghost"
                disabled={busy}
                onClick={() => {
                  onInteract?.();
                  setChangeOpen((v) => !v);
                }}
              >
                {changeOpen ? "Close ▴" : "Change ▾"}
              </button>
            )}
          </div>
        </div>

        <p className="flow-analogy">
          <i>
            Like {nActiveLayers} editors passing a draft along. Each cell is the best guess so far for the next word.
          </i>{" "}
          <Info term="logit_lens" />
        </p>

        {isFirstStale && (
          <div className="flow-rerun">
            <button type="button" className="btn primary" disabled={rerunning} onClick={onRerun}>
              {rerunning ? "Rerunning…" : "Rerun from here"}
            </button>
            <span className="faint">Your change hasn&apos;t been run yet. These results are from before it.</span>
          </div>
        )}

        {rerunning && isStale ? (
          <Skeleton kind="bars" rows={4} />
        ) : (
          <>
            <div className="flow-layers">
              {flow.layers.map((l, idx) => {
                const st = heatStyle("seq", 0.6 * Math.sqrt(l.guess.p));
                const label = l.name === "embed" ? "emb" : l.name;
                return (
                  <button
                    key={`${l.name}-${idx}`}
                    type="button"
                    className={`flow-lc anim${idx === safeIdx ? " sel" : ""}`}
                    style={{ ...st, "--i": idx } as React.CSSProperties}
                    title={`${label}: best guess ${vis(l.guess.text)} (${pct(l.guess.p, 0)})`}
                    onClick={() => {
                      onInteract?.();
                      setFlowState({ selLayerNum: l.layer });
                    }}
                  >
                    <b>{label}</b>
                    <span>{vis(l.guess.text)}</span>
                    <em className="detail-only">{pct(l.guess.p, 0)}</em>
                  </button>
                );
              })}
            </div>

            {skippedLayers.length > 0 && (
              <div className="row" style={{ gap: 6 }}>
                <span className="faint">Skipped layers:</span>
                {skippedLayers.map((li) => (
                  <span key={li} className="flow-change-item">
                    <span className="pill">L{li}</span>
                    <button
                      type="button"
                      className="btn sm"
                      disabled={busy}
                      onClick={() => unskipLayer(li)}
                    >
                      Unskip
                    </button>
                  </span>
                ))}
              </div>
            )}

            {cell && (
              <div className="flow-detail">
                {cell.layer < 0 ? (
                  <>
                    <div className="row">
                      <b>Embedding (before layers)</b>
                      <span className="faint">
                        top guesses: {cell.top.map((g) => `“${g.text}” ${pct(g.p, 0)}`).join(" · ")}
                      </span>
                    </div>
                    <span className="faint">
                      Click any numbered layer L0–L{Math.max(0, nTotalLayers - 1)} to see its attention beams and edit controls.
                    </span>
                  </>
                ) : (
                  <>
                    <div className="row">
                      <b>Layer {cell.layer}</b>
                      <span className="faint">
                        best guess “{cell.guess.text}”{" "}
                        <AnimatedNumber value={cell.guess.p} format={(v) => pct(v, 0)} className="num" />
                      </span>
                      <span className="faint detail-only label-row">
                        · attn size {fmt(cell.attn_norm, 1)} · MLP size {fmt(cell.mlp_norm, 1)}
                        <Info term="norm" />
                      </span>
                    </div>
                    <span className="faint label-row">
                      Where the last token “{tokenCaption(lastTok?.text ?? "")}” looked to decide (attention):
                      <Info term="attention_pattern" />
                    </span>

                    <AttentionBeams
                      attends={cell.attends}
                      lastPos={flow.pos}
                      lastText={tokenCaption(lastTok?.text ?? "")}
                      layerKey={cell.layer}
                      isTimelineActive={timelineState === "on"}
                    />

                    <div className="row" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className={`btn sm${isLayerSkipped ? " active-toggle" : ""}`}
                        aria-pressed={isLayerSkipped}
                        disabled={busy || (!isLayerSkipped && !canSkipCurrent)}
                        title={!isLayerSkipped && !canSkipCurrent ? "At least one layer must remain" : undefined}
                        onClick={toggleSkipLayer}
                      >
                        {isLayerSkipped ? "Unskip this layer" : "Skip this layer"}
                      </button>
                      <button
                        type="button"
                        className={`btn sm${attnOffIv ? " active-toggle" : ""}`}
                        aria-pressed={!!attnOffIv}
                        disabled={busy}
                        onClick={() => toggleComponent("attn")}
                      >
                        {attnOffIv ? "Attention is off" : "Turn off attention"}
                      </button>
                      <button
                        type="button"
                        className={`btn sm${mlpOffIv ? " active-toggle" : ""}`}
                        aria-pressed={!!mlpOffIv}
                        disabled={busy}
                        onClick={() => toggleComponent("mlp")}
                      >
                        {mlpOffIv ? "MLP is off" : "Turn off MLP"}
                      </button>
                      <button
                        type="button"
                        className={`btn sm${steerOpen || changeOpen ? " active-toggle" : ""}`}
                        disabled={busy}
                        onClick={() => {
                          onInteract?.();
                          setSteerOpen((v) => !v);
                        }}
                      >
                        Add a steering vector…
                      </button>
                      <Info term="ablation" />
                    </div>

                    {(steerOpen || changeOpen) && (
                      <div className="flow-inline-edit">
                        <div className="row">
                          <span className="label-row label">
                            Steering vector <Info term="steering_vector" />
                          </span>
                          {(state?.vectors ?? []).length > 0 ? (
                            <select
                              className="input"
                              value={chosenVec}
                              onChange={(e) => setVecName(e.target.value)}
                              aria-label="Steering vector"
                            >
                              {state!.vectors.map((v) => (
                                <option key={v.name} value={v.name}>
                                  {v.name} ({v.source})
                                </option>
                              ))}
                            </select>
                          ) : (
                            <span className="faint">No vectors built yet.</span>
                          )}
                          <button
                            type="button"
                            className="btn sm"
                            disabled={busy || buildingHappy}
                            onClick={buildHappyPreset}
                          >
                            {buildingHappy ? "Building…" : "Build “happy” preset"}
                          </button>
                        </div>
                        <Slider
                          label="Strength (coefficient)"
                          info="steering_coefficient"
                          value={coef}
                          min={-15}
                          max={15}
                          step={0.5}
                          compact
                          onChange={setCoef}
                        />
                        <div className="row">
                          <button
                            type="button"
                            className="btn sm primary"
                            disabled={busy || !chosenVec}
                            onClick={applySteer}
                          >
                            Apply steering at L{cell.layer}
                          </button>
                          <button
                            type="button"
                            className="btn sm ghost"
                            onClick={() => {
                              setSteerOpen(false);
                              setChangeOpen(false);
                            }}
                          >
                            Cancel
                          </button>
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            )}
          </>
        )}
      </div>
    </section>
  );
}
