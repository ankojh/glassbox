import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card, ErrorBox, Field } from "../components/ui";
import { Info } from "../components/Info";
import Multimodal3D from "../three/Multimodal3D";
import type { MultimodalPatch } from "../three/Multimodal3D";
import "./multimodal.css";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error || e?.error;
  if (!err) return String(e?.message || e || "request failed");
  const d = err?.details || {};
  const reason = d.reason ? ` (${d.reason})` : "";
  const field = d.field ? ` @ ${d.field}` : "";
  return `${err.code || "error"}${reason}${field}: ${err.message || e?.data?.detail || "request failed"}`;
}

function numf(v: any, digits = 4): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e5 || a < 1e-4) return n.toExponential(Math.max(2, digits - 2));
  return Number(n.toPrecision(digits)).toString();
}

function probf(v: any): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return `${(n * 100).toFixed(2)}%`;
}

function hexDigest(v: any, n = 12): string {
  const s = String(v ?? "");
  return s ? (s.length > n ? `${s.slice(0, n)}…` : s) : "—";
}

function tokLabel(t: AnyRec): string {
  const s = String(t?.text ?? t?.piece ?? "");
  if (s === " ") return "␠";
  if (s === "\n") return "⏎";
  if (s === "") return "∅";
  return s;
}

function readFileB64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("could not read file"));
    reader.onload = () => {
      const s = String(reader.result || "");
      const idx = s.indexOf(",");
      resolve(idx >= 0 ? s.slice(idx + 1) : s);
    };
    reader.readAsDataURL(file);
  });
}

function PatchPreview({
  image,
  selectedPatch,
  patchMask,
  onPickPatch,
}: {
  image: AnyRec;
  selectedPatch: number;
  patchMask: boolean[];
  onPickPatch: (p: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const pixels: number[] = Array.isArray(image.pixels) ? image.pixels : [];
    const size = 256;
    const cell = size / 16;
    ctx.clearRect(0, 0, size, size);
    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 16; x++) {
        const i = (y * 16 + x) * 3;
        const r = pixels[i] ?? 0, g = pixels[i + 1] ?? 0, b = pixels[i + 2] ?? 0;
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(x * cell, y * cell, cell + 0.5, cell + 0.5);
      }
    }
    ctx.strokeStyle = "rgba(255,255,255,0.35)";
    ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) {
      ctx.beginPath();
      ctx.moveTo(k * 64, 0);
      ctx.lineTo(k * 64, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, k * 64);
      ctx.lineTo(size, k * 64);
      ctx.stroke();
    }
    for (let p = 0; p < 16; p++) {
      if (!patchMask[p]) {
        const r = Math.floor(p / 4), c = p % 4;
        ctx.fillStyle = "rgba(15,23,42,0.62)";
        ctx.fillRect(c * 64, r * 64, 64, 64);
        ctx.strokeStyle = "rgba(248,113,113,0.95)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(c * 64 + 8, r * 64 + 8);
        ctx.lineTo((c + 1) * 64 - 8, (r + 1) * 64 - 8);
        ctx.moveTo((c + 1) * 64 - 8, r * 64 + 8);
        ctx.lineTo(c * 64 + 8, (r + 1) * 64 - 8);
        ctx.stroke();
      }
    }
  }, [image.pixels, patchMask]);

  const click = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(0.9999, (e.clientX - r.left) / r.width));
    const y = Math.max(0, Math.min(0.9999, (e.clientY - r.top) / r.height));
    const col = Math.floor(x * 4), row = Math.floor(y * 4);
    onPickPatch(row * 4 + col);
  };
  const selRow = Math.floor(selectedPatch / 4), selCol = selectedPatch % 4;
  return (
    <div className="mm-image-wrap" data-testid="mm-image-preview">
      <canvas
        ref={canvasRef}
        width={256}
        height={256}
        className="mm-image-canvas"
        onClick={click}
        role="img"
        aria-label="Resized 16 by 16 image with 4 by 4 patch grid; click a patch to select it"
        data-testid="mm-image-canvas"
      />
      <div className="mm-overlay" aria-hidden="true">
        <div
          className="mm-overlay-box"
          style={{ left: `${selCol * 25}%`, top: `${selRow * 25}%`, width: "25%", height: "25%" }}
        />
      </div>
    </div>
  );
}

function LossChart({ history }: { history: AnyRec[] }) {
  if (!history?.length) return <div className="small faint">No optimizer steps yet.</div>;
  const vals = history.map((p) => Number(p.loss));
  const min = Math.min(...vals), max = Math.max(...vals);
  const span = Math.max(1e-9, max - min);
  const n = vals.length;
  const pts = vals.map((v, i) => {
    const x = n <= 1 ? 30 : 12 + (i / (n - 1)) * 276;
    const y = 78 - ((v - min) / span) * 66;
    return `${x.toFixed(2)},${y.toFixed(2)}`;
  }).join(" ");
  return (
    <svg className="mm-loss-chart" viewBox="0 0 300 90" role="img" aria-label="connector training loss curve" data-testid="mm-loss-chart">
      <polyline fill="none" stroke="#f07a1a" strokeWidth="1.8" points={pts} />
      <text x="6" y="12" fontSize="12" fill="currentColor" opacity="0.7">max {numf(max, 3)}</text>
      <text x="6" y="86" fontSize="12" fill="currentColor" opacity="0.7">min {numf(min, 3)} · {n} step(s)</text>
    </svg>
  );
}

export function MultimodalWorkbench() {
  const theme = useLab((s) => s.theme || "light");
  const [data, setData] = useState<AnyRec | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [prompt, setPrompt] = useState("shape: ");
  const [target, setTarget] = useState("circle");
  const [prefixIndex, setPrefixIndex] = useState(0);
  const [patchMask, setPatchMask] = useState<boolean[]>(() => Array(16).fill(true));
  const [selectedPatch, setSelectedPatch] = useState(5);
  const [labelMask, setLabelMask] = useState<boolean[] | null>(null);
  const [uploadName, setUploadName] = useState("");
  const [existingFileId, setExistingFileId] = useState("");
  const [trainLr, setTrainLr] = useState(0.05);
  const [trainMaxSteps, setTrainMaxSteps] = useState(60);
  const [runSteps, setRunSteps] = useState(10);
  const [ckptName, setCkptName] = useState("connector-step");
  const [running, setRunning] = useState(false);
  const pauseRequested = useRef(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const refreshState = useCallback(async () => {
    const d = await api.get<AnyRec>("/multimodal/state");
    setData(d);
    return d;
  }, []);

  useEffect(() => {
    refreshState().catch((e) => setError(errText(e)));
    const onRefresh = () => { refreshState().catch((e) => setError(errText(e))); };
    window.addEventListener("mm-refresh", onRefresh);
    return () => window.removeEventListener("mm-refresh", onRefresh);
  }, [refreshState]);

  const busyRun = useCallback(async (name: string, fn: () => Promise<void>) => {
    setBusy(name);
    setError(null);
    setNotice(null);
    try {
      await fn();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, []);

  const image: AnyRec | null = data?.image || null;
  const fwd: AnyRec | null = data?.forward_result || data?.last_forward || null;
  const connector: AnyRec | null = data?.connector || null;
  const decoder: AnyRec | null = data?.decoder || null;
  const training: AnyRec | null = data?.training || null;
  const binding: AnyRec | null = data?.binding || null;
  const limits: AnyRec = data?.limits || {};

  const patchesFor3D = useMemo<MultimodalPatch[]>(() => {
    if (fwd?.patches?.length) return fwd.patches as MultimodalPatch[];
    if (image?.patches?.length) {
      return image.patches.map((p: AnyRec) => ({
        ...p,
        included: !!patchMask[p.patch_id],
        masked: !patchMask[p.patch_id],
        decoder_position: null,
        encoder_output_norm: 0,
        connector_output_norm: 0,
        world: [p.col, 0, p.row],
      })) as MultimodalPatch[];
    }
    return [];
  }, [fwd, image, patchMask]);

  const applyForwardResponse = (res: AnyRec, message: string) => {
    setData(res);
    const f = res.forward_result || res.last_forward;
    if (f?.target?.label_mask) setLabelMask(f.target.label_mask);
    if (f?.config?.patch_mask) setPatchMask(f.config.patch_mask);
    if (f?.config?.selected_patch !== undefined) setSelectedPatch(Number(f.config.selected_patch));
    setNotice(message);
  };

  const loadFixture = (fixtureId: string) => busyRun("image", async () => {
    const res = await api.post<AnyRec>("/multimodal/image", { fixture_id: fixtureId });
    setData(res);
    setPatchMask(Array(16).fill(true));
    setSelectedPatch(5);
    setPrefixIndex(0);
    setLabelMask(null);
    const fx = (res.fixtures || []).find((x: AnyRec) => x.fixture_id === fixtureId);
    if (fx) {
      setPrompt(fx.prompt || "shape: ");
      setTarget(fx.caption || "circle");
    }
    setNotice(`Loaded bundled synthetic fixture ${fixtureId}. Run forward to trace a patch; untrained examples are labelled.`);
  });

  const loadUploaded = () => busyRun("upload", async () => {
    const f = fileInputRef.current?.files?.[0];
    if (!f) throw new Error("choose a local PNG or PPM/PGM image first (<= 512 KiB, side <= 512 px)");
    if (f.size > limits.max_image_bytes) throw new Error(`image is ${f.size} bytes; limit is ${limits.max_image_bytes} bytes`);
    const b64 = await readFileB64(f);
    const res = await api.post<AnyRec>("/multimodal/image", {
      content_b64: b64,
      name: uploadName.trim() || f.name || "image.png",
      content_type: f.type || "application/octet-stream",
    });
    setData(res);
    setPatchMask(Array(16).fill(true));
    setSelectedPatch(5);
    setPrefixIndex(0);
    setLabelMask(null);
    setNotice(`Uploaded local image into the owner-private file store and resized it to 16×16.`);
  });

  const loadExisting = () => busyRun("image", async () => {
    if (!existingFileId) throw new Error("select an owner-stored image file first");
    const res = await api.post<AnyRec>("/multimodal/image", { file_id: existingFileId });
    setData(res);
    setPatchMask(Array(16).fill(true));
    setSelectedPatch(5);
    setPrefixIndex(0);
    setLabelMask(null);
    setNotice(`Loaded owner-stored file ${res.image?.name || existingFileId}; freshness is checked on every state/forward.`);
  });

  const runForward = (patchOverride?: number) => busyRun("forward", async () => {
    if (!image) throw new Error("load a bundled fixture or local image first");
    const sel = patchOverride ?? selectedPatch;
    const body: AnyRec = {
      text: prompt,
      selected_patch: sel,
      patch_mask: patchMask,
      prefix_index: prefixIndex,
    };
    if (target.trim()) {
      body.target = target;
      if (labelMask && labelMask.length) body.label_mask = labelMask;
    }
    const res = await api.post<AnyRec>("/multimodal/forward", body);
    applyForwardResponse(res, `Forward complete: ${res.forward_result?.sequence?.visual_token_count ?? "?"} visual token(s), ${res.forward_result?.sequence?.total_positions ?? "?"} positions, selected patch ${sel}.`);
  });

  const pickPatch = (p: number) => {
    if (p < 0 || p >= 16) return;
    setSelectedPatch(p);
    if (image && !busy) void runForward(p);
  };

  const togglePatch = (p: number) => {
    setPatchMask((prev) => prev.map((v, i) => (i === p ? !v : v)));
  };

  const resetWorkbench = () => busyRun("reset", async () => {
    const res = await api.post<AnyRec>("/multimodal/reset", {});
    setData(res);
    setPatchMask(Array(16).fill(true));
    setSelectedPatch(0);
    setPrefixIndex(0);
    setLabelMask(null);
    setNotice("Cleared selected image, trace and volatile training run; saved connector checkpoints remain.");
  });

  const startTraining = () => busyRun("train-start", async () => {
    const res = await api.post<AnyRec>("/multimodal/train/start", { lr: trainLr, max_steps: trainMaxSteps });
    setData(res);
    setNotice(`Training run ready from seeded untrained connector (lr ${trainLr}, max ${trainMaxSteps} steps). Previous forward results were released because weights reset.`);
  });

  const stepTraining = (steps = 1) => busyRun("train-step", async () => {
    const res = await api.post<AnyRec>("/multimodal/train/step", { steps });
    setData(res);
    const t = res.training;
    setNotice(`Optimizer step ${t?.step ?? "?"}: batch loss ${numf(t?.last_loss, 4)}. Forward results were released; run forward again.`);
  });

  const runTraining = async () => {
    if (running) return;
    setRunning(true);
    pauseRequested.current = false;
    setError(null);
    setNotice(null);
    try {
      const cur = data;
      if (!cur?.training) {
        const started = await api.post<AnyRec>("/multimodal/train/start", { lr: trainLr, max_steps: trainMaxSteps });
        setData(started);
      } else if (cur.paused && cur.training?.status !== "completed") {
        const resumed = await api.post<AnyRec>("/multimodal/train/resume", {});
        setData(resumed);
      }
      const n = Math.max(1, Math.min(64, Math.round(runSteps) || 10));
      let last: AnyRec | null = null;
      for (let i = 0; i < n; i++) {
        if (pauseRequested.current) break;
        const res = await api.post<AnyRec>("/multimodal/train/run", { steps: 1 });
        last = res;
        setData(res);
        const t = res.training;
        if (t?.status === "completed" || t?.paused) break;
      }
      setNotice(`Training stopped at a clean optimizer-step boundary${last?.training ? ` after step ${last.training.step}, loss ${numf(last.training.last_loss, 4)}` : ""}.`);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setRunning(false);
    }
  };

  const pauseTraining = () => busyRun("train-pause", async () => {
    pauseRequested.current = true;
    const res = await api.post<AnyRec>("/multimodal/train/pause", {});
    setData(res);
    setNotice("Training paused at an optimizer-step boundary; no update is in progress.");
  });

  const resumeTraining = () => busyRun("train-resume", async () => {
    const res = await api.post<AnyRec>("/multimodal/train/resume", {});
    setData(res);
    setNotice("Training resumed; run steps to continue.");
  });

  const saveCheckpoint = () => busyRun("save-ckpt", async () => {
    const res = await api.post<AnyRec>("/multimodal/checkpoints/save", { name: ckptName.trim() || "connector-step" });
    setData(res);
    const sc = res.saved_checkpoint;
    setNotice(`Saved owner-private connector checkpoint ${sc?.checkpoint_id} at optimizer step ${sc?.step}.`);
  });

  const reloadCheckpoint = (cid: string) => busyRun("reload-ckpt", async () => {
    const res = await api.post<AnyRec>("/multimodal/checkpoints/reload", { checkpoint_id: cid });
    setData(res);
    const par = res.reload_parity;
    setNotice(`Validated and reloaded ${cid}; forward probe parity identical=${par?.identical}, saved connector digest match=${par?.matches_saved_connector_digest}.`);
  });

  const deleteCheckpoint = (cid: string) => busyRun("delete-ckpt", async () => {
    const res = await api.post<AnyRec>("/multimodal/checkpoints/delete", { checkpoint_id: cid });
    setData(res);
    setNotice(`Deleted connector checkpoint ${cid}.`);
  });

  const images: AnyRec[] = Array.isArray(data?.images) ? data.images : [];
  const fixtures: AnyRec[] = Array.isArray(data?.fixtures) ? data.fixtures : [];
  const checkpoints: AnyRec[] = Array.isArray(data?.checkpoints) ? data.checkpoints : [];
  const selDetail: AnyRec | null = fwd?.selected_patch || null;
  const attention: AnyRec | null = fwd?.attention || null;
  const logits: AnyRec | null = fwd?.logits || null;
  const targetInfo: AnyRec | null = fwd?.target || null;
  const sequence: AnyRec | null = fwd?.sequence || null;
  const config: AnyRec | null = fwd?.config || null;
  const activeLabelMask: boolean[] = targetInfo
    ? (labelMask && labelMask.length === targetInfo.label_mask?.length ? labelMask : targetInfo.label_mask || [])
    : [];
  const scope = useMemo(() => ({
    revision: Number(fwd?.revision ?? data?.revision ?? 0),
    model_version: Number(data?.model_revision ?? 0),
    run_id: "multimodal",
    sequence: `${binding?.image_id || "no-image"}|${binding?.connector_revision ?? 0}|${binding?.connector_digest || ""}|${config?.prefix_index ?? prefixIndex}`,
  }), [fwd?.revision, data?.revision, data?.model_revision, binding?.image_id, binding?.connector_revision, binding?.connector_digest, config?.prefix_index, prefixIndex]);

  return (
    <div className="mm-workbench">
    <Card
      title="Trace an image into language tokens"
      info="multimodal_adapter"
      hint="tiny local vision-language adapter · same stepper"
    >
      <ErrorBox error={error} />
      {notice && <div className="small" data-testid="mm-notice" role="status">{notice}</div>}
      {!data && <div className="small faint">Loading multimodal workbench…</div>}
      {data && (
        <div className="col" style={{ gap: 12 }} data-testid="mm-workbench">
          <div className={`mm-banner ${connector?.trained ? "ok" : "warn"}`} data-testid="mm-untrained-banner">
            <b>{connector?.trained ? "Connector trained on bundled synthetic fixture" : "Untrained example"}</b>
            {" · "}decoder: {decoder?.model_id || "—"} ({decoder?.params ?? "?"} params, untrained/random) · connector {connector?.param_count ?? "?"} params, {connector?.status}.
            {" "}Only connector parameters train; vision encoder and scratch decoder stay randomly initialized. Bundled fixture images are synthetic 16×16 shapes with synthetic captions; this is not general image understanding.
            {" "}<span className="mm-binding">Binding: model rev {binding?.model_revision ?? "—"}, connector rev {binding?.connector_revision ?? "—"}, digest {hexDigest(binding?.connector_digest)}.</span>
          </div>
          {data.invalidated && (
            <div className="small warn" data-testid="mm-invalidated">
              Previous state was invalidated ({data.invalidated.reason}): {data.invalidated.note}. Saved checkpoints and owner files remain.
            </div>
          )}

          <div className="mm-grid2">
            <div className="mm-panel">
              <div className="label-row" style={{ justifyContent: "space-between" }}>
                <span className="label">1 · Bounded local image input</span>
                <span className="faint small">≤ {limits.max_image_bytes} B · side ≤ {limits.max_image_side} px · ≤ {limits.max_image_pixels} pixels</span>
              </div>
              <div className="mm-flex" style={{ marginBottom: 8 }}>
                {fixtures.map((fx) => (
                  <button
                    key={fx.fixture_id}
                    type="button"
                    className={`btn sm ${image?.fixture_id === fx.fixture_id ? "primary" : ""}`}
                    onClick={() => loadFixture(fx.fixture_id)}
                    disabled={!!busy}
                    data-testid={`mm-fixture-${fx.shape}`}
                  >
                    synthetic {fx.shape}
                  </button>
                ))}
              </div>
              <div className="mm-flex" style={{ marginBottom: 8 }}>
                <Field label="Upload local PNG or PPM/PGM">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/png,.png,.ppm,.pgm,.pnm,image/x-portable-pixmap"
                    className="input"
                    data-testid="mm-file-input"
                    aria-label="Choose local image file"
                  />
                </Field>
                <Field label="Saved file name">
                  <input className="input" value={uploadName} onChange={(e) => setUploadName(e.target.value)} placeholder="optional name" data-testid="mm-upload-name" />
                </Field>
                <button type="button" className="btn sm" onClick={loadUploaded} disabled={!!busy} data-testid="mm-upload-btn">Upload &amp; load</button>
              </div>
              <div className="mm-flex" style={{ marginBottom: 8 }}>
                <Field label="Or load an owner-stored workspace file">
                  <select className="input" value={existingFileId} onChange={(e) => setExistingFileId(e.target.value)} data-testid="mm-file-select" aria-label="Owner-stored file">
                    <option value="">— select file —</option>
                    {images.map((f) => (
                      <option key={f.file_id} value={f.file_id}>{f.name} ({f.size} B)</option>
                    ))}
                  </select>
                </Field>
                <button type="button" className="btn sm" onClick={loadExisting} disabled={!!busy || !existingFileId} data-testid="mm-load-existing-btn">Load file</button>
              </div>
              {image ? (
                <div className="col" style={{ gap: 8 }}>
                  <div className="row" style={{ gap: 10, alignItems: "flex-start", flexWrap: "wrap" }}>
                    <PatchPreview image={image} selectedPatch={selectedPatch} patchMask={patchMask} onPickPatch={pickPatch} />
                    <div className="col small" style={{ gap: 2, minWidth: "min(170px, 100%)" }}>
                      <div><b>{image.name || image.fixture_id || image.image_id}</b> {image.synthetic ? <span className="pill warn">synthetic</span> : <span className="pill">local</span>}</div>
                      <div>source: {image.source} · format {image.format}</div>
                      <div>original {image.original_width}×{image.original_height} → resized {image.resized_width}×{image.resized_height}</div>
                      <div>normalize: (pixel/255 − 0.5) / 0.5 · mean [0.5,0.5,0.5]</div>
                      <div>patch grid {image.grid?.patch_rows}×{image.grid?.patch_cols} = {image.grid?.num_patches} patches · {image.grid?.patch_values} values/patch</div>
                      <div className="mm-mono">sha256 {hexDigest(image.sha256, 16)} · {image.bytes} B</div>
                      <div className="faint">{image.synthetic_label}</div>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="small faint">Load a bundled synthetic shape fixture or a bounded local image to begin. Untrained examples are labelled.</div>
              )}
            </div>

            <div className="mm-panel">
              <div className="label-row" style={{ justifyContent: "space-between" }}>
                <span className="label">2 · Editable prompt, patch mask, prefix placement, label mask</span>
                <span className="faint small"><Info term="patch_mask" /> patch mask</span>
              </div>
              <div className="mm-flex" style={{ marginBottom: 8 }}>
                <Field label="Prompt text (byte tokenizer)">
                  <input className="input" value={prompt} onChange={(e) => { setPrompt(e.target.value); }} data-testid="mm-prompt-input" style={{ minWidth: "min(150px, 100%)" }} />
                </Field>
                <Field label="Target caption (supervised tokens)">
                  <input className="input" value={target} onChange={(e) => { setTarget(e.target.value); setLabelMask(null); }} data-testid="mm-target-input" style={{ minWidth: 130 }} />
                </Field>
                <Field label="Prefix placement index (0 = before prompt)">
                  <input
                    className="input num"
                    type="number"
                    min={0}
                    max={limits.max_prompt_tokens ?? 40}
                    value={prefixIndex}
                    onChange={(e) => setPrefixIndex(Math.max(0, Math.round(Number(e.target.value) || 0)))}
                    data-testid="mm-prefix-index"
                    style={{ width: 92 }}
                  />
                </Field>
              </div>
              <div className="small faint" style={{ marginBottom: 4 }}>
                Prefix max is the prompt token count ({config?.prefix_index_max ?? "run forward"}). Masked patches are omitted from the encoder attention and visual prefix. Click the image, patch grid buttons or 3D viewport to select a patch and re-run its trace.
              </div>
              <div className="row" style={{ gap: 10, alignItems: "flex-start", flexWrap: "wrap" }}>
                <div>
                  <span className="label">Patch mask (click to toggle include/exclude)</span>
                  <div className="mm-patch-grid" data-testid="mm-patch-mask-grid">
                    {patchMask.map((on, p) => {
                      const row = Math.floor(p / 4), col = p % 4;
                      return (
                        <button
                          key={p}
                          type="button"
                          className={`mm-patch-btn${on ? "" : " masked"}${selectedPatch === p ? " selected" : ""}`}
                          onClick={() => togglePatch(p)}
                          aria-pressed={on}
                          aria-label={`patch ${p} row ${row} col ${col} ${on ? "included" : "masked"}; click to toggle mask`}
                          data-testid={`mm-mask-patch-${p}`}
                          title={`patch ${p} (row ${row}, col ${col}) · ${on ? "included" : "masked"}`}
                        >
                          p{p} r{row}c{col}<br />{on ? "keep" : "mask"}
                        </button>
                      );
                    })}
                  </div>
                </div>
                <div className="col" style={{ gap: 6, minWidth: "min(190px, 100%)", flex: 1 }}>
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                    <button type="button" className="btn primary sm" onClick={() => runForward()} disabled={!!busy || !image} data-testid="mm-run-forward">
                      {busy === "forward" ? "running forward…" : "Run forward & trace patch"}
                    </button>
                    <button type="button" className="btn sm" onClick={resetWorkbench} disabled={!!busy} data-testid="mm-reset">Reset workbench</button>
                    <button type="button" className="btn sm ghost" onClick={() => setPatchMask(Array(16).fill(true))} data-testid="mm-mask-all">Include all patches</button>
                  </div>
                  {targetInfo && (
                    <div>
                      <span className="label">Target label mask (checked = supervised; loss excludes unchecked)</span>
                      <div className="mm-token-list" data-testid="mm-label-mask-list">
                        {targetInfo.tokens.map((t: AnyRec) => {
                          const checked = !!activeLabelMask[t.index];
                          return (
                            <label key={t.index} className={`mm-token${checked ? "" : " masked"}`} data-testid={`mm-label-token-${t.index}`}>
                              <input
                                type="checkbox"
                                checked={checked}
                                onChange={(e) => {
                                  const next = activeLabelMask.slice();
                                  next[t.index] = e.target.checked;
                                  setLabelMask(next);
                                }}
                                data-testid={`mm-label-check-${t.index}`}
                              />{" "}
                              #{t.index} <span className="mono">“{tokLabel(t)}”</span> (id {t.token_id}) {checked ? "supervised" : "ignored"}
                            </label>
                          );
                        })}
                      </div>
                      <div className="small faint" style={{ marginTop: 3 }}>
                        supervised {targetInfo.supervised_count} · masked {targetInfo.masked_count} · loss mean {numf(targetInfo.loss_mean, 5)} (sum {numf(targetInfo.loss_sum, 5)}) · <Info term="target_label_mask" />. Toggle and run forward to recompute.
                      </div>
                    </div>
                  )}
                  {config && (
                    <div className="small mm-mono" data-testid="mm-forward-config">
                      config: prompt {config.prompt_tokens} tok · target {config.target_tokens} tok · prefix_index {config.prefix_index}/{config.prefix_index_max} · visual {sequence?.visual_token_count} tok · positions {sequence?.total_positions}/{sequence?.context_limit} · masked patches [{sequence?.masked_patch_ids?.join(",") || "none"}]
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>

          <div className="mm-panel">
            <div className="label-row" style={{ justifyContent: "space-between" }}>
              <span className="label">3 · Interactive 3D patch grid (shared Viewport) — select a patch</span>
              <span className="faint small">every selection has exact tensor values below and in the viewport table</span>
            </div>
            {patchesFor3D.length > 0 ? (
              <Multimodal3D
                patches={patchesFor3D}
                selectedPatch={selectedPatch}
                onSelectPatch={pickPatch}
                theme={theme === "dark" ? "dark" : "light"}
                scope={scope}
                currentRevision={Number(fwd?.revision ?? data.revision ?? 0)}
                height={330}
                bindingDigest={fwd?.binding?.connector_digest || binding?.connector_digest}
              />
            ) : (
              <div className="small faint">Load an image to populate the 16-patch 3D grid.</div>
            )}
          </div>

          {fwd && selDetail && (
            <div className="mm-grid2">
              <div className="mm-panel" data-testid="mm-patch-trace">
                <div className="label-row" style={{ justifyContent: "space-between" }}>
                  <span className="label">4 · Selected patch trace: {selDetail.label} (row {selDetail.row}, col {selDetail.col})</span>
                  <span className={`pill ${selDetail.masked ? "warn" : ""}`} data-testid="mm-selected-mask-state">{selDetail.masked ? "masked · omitted" : `in decoder position ${selDetail.decoder_position}`}</span>
                </div>
                <div className="small" style={{ marginBottom: 4 }}>
                  pixel bbox x [{selDetail.pixel_bbox[0]}, {selDetail.pixel_bbox[2]}) · y [{selDetail.pixel_bbox[1]}, {selDetail.pixel_bbox[3]}) · pos coords [{numf(selDetail.pos_coords?.[0], 4)}, {numf(selDetail.pos_coords?.[1], 4)}] · world ({numf(selDetail.world?.[0], 2)}, {numf(selDetail.world?.[1], 5)}, {numf(selDetail.world?.[2], 2)}) — x=col, y=connector norm, z=row · <Info term="patch_grid" />
                </div>
                <div className="mm-scroll">
                  <table className="t small" data-testid="mm-trace-table">
                    <thead><tr><th>stage</th><th>shape</th><th style={{ textAlign: "right" }}>L2 norm</th><th>values (first 8 of authoritative tensor)</th></tr></thead>
                    <tbody>
                      {(selDetail.trace_stages || []).map((st: AnyRec) => (
                        <tr key={st.stage} data-testid={`mm-trace-stage-${st.stage}`}>
                          <td className="mono">{st.stage}</td>
                          <td className="mono">[{st.shape?.join(", ")}]</td>
                          <td className="num" style={{ textAlign: "right" }}>{st.norm === undefined ? "—" : numf(st.norm, 5)}</td>
                          <td className="mm-mono">
                            {(st.values || []).slice(0, 8).map((v: any) => numf(v, 4)).join(", ")}
                            {(st.values || []).length > 8 ? ` … (${st.values.length} values)` : ""}
                            <details>
                              <summary>full values</summary>
                              <span className="mm-mono">{(st.values || []).map((v: any) => numf(v, 6)).join(", ")}</span>
                            </details>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <details className="small" style={{ marginTop: 6 }}>
                  <summary>exact 3D location and tensor labels</summary>
                  <div className="mm-mono">world = [{selDetail.world?.join(", ")}] · {selDetail.world_axes}</div>
                  <div className="faint">pixel patch comes from the decoded resized 16×16 image; projection/position/encoder/connector values are authoritative Python tensors labelled above. Uniform labels are derived in Python.</div>
                </details>
                {selDetail.encoder_attention && (
                  <details className="small" style={{ marginTop: 6 }}>
                    <summary>vision encoder attention from selected patch ({selDetail.encoder_attention.heads} heads, derived)</summary>
                    <div className="mm-token-list" style={{ marginTop: 4 }}>
                      {(selDetail.encoder_attention.mean_outgoing || []).map((x: AnyRec) => (
                        <span key={x.patch_id} className="pill">p{x.patch_id}: {numf(x.weight, 4)}</span>
                      ))}
                    </div>
                  </details>
                )}
              </div>

              <div className="mm-panel" data-testid="mm-attention-panel">
                <div className="label-row" style={{ justifyContent: "space-between" }}>
                  <span className="label">5 · Attention links for selected patch (real decoder pattern hooks)</span>
                  <span className="faint small"><Info term="attention_links" /></span>
                </div>
                {attention?.selected_in_sequence ? (
                  <>
                    <div className="small" style={{ marginBottom: 4 }}>
                      layers captured {attention.layers_captured} · heads {attention.heads} · position {attention.selected_patch_position} · outgoing total {numf(attention.selected_patch_outgoing_total, 5)} · mean incoming {numf(attention.selected_patch_incoming_mean, 5)} · target queries {JSON.stringify(attention.target_queries)}.
                      {" "}Mean weights are derived from real captured softmax rows; masked keys have zero weight under the causal mask.
                    </div>
                    <div className="mm-grid2">
                      <div>
                        <span className="label">Outgoing from selected patch → keys</span>
                        <div className="scroll-x"><table className="t small" data-testid="mm-attn-outgoing">
                          <thead><tr><th>key</th><th>kind</th><th>text</th><th style={{ textAlign: "right" }}>weight</th></tr></thead>
                          <tbody>
                            {(attention.outgoing_by_key || []).slice(0, 8).map((k: AnyRec) => (
                              <tr key={k.position}><td className="num">{k.position}</td><td>{k.key_kind}{k.patch_id !== null && k.patch_id !== undefined ? ` p${k.patch_id}` : ""}</td><td className="mono">{k.key_kind === "text" ? `“${tokLabel(k)}”` : k.text}</td><td className="num" style={{ textAlign: "right" }}>{numf(k.weight, 6)}</td></tr>
                            ))}
                          </tbody>
                        </table></div>
                      </div>
                      <div>
                        <span className="label">Incoming to selected patch key</span>
                        <div className="scroll-x"><table className="t small" data-testid="mm-attn-incoming">
                          <thead><tr><th>query</th><th>kind</th><th>text</th><th style={{ textAlign: "right" }}>weight</th></tr></thead>
                          <tbody>
                            {(attention.incoming_by_query || []).slice(0, 8).map((k: AnyRec) => (
                              <tr key={k.position}><td className="num">{k.position}</td><td>{k.key_kind}{k.patch_id !== null && k.patch_id !== undefined ? ` p${k.patch_id}` : ""}</td><td className="mono">{k.key_kind === "text" ? `“${tokLabel(k)}”` : k.text}</td><td className="num" style={{ textAlign: "right" }}>{numf(k.weight, 6)}</td></tr>
                            ))}
                          </tbody>
                        </table></div>
                      </div>
                    </div>
                    <div style={{ marginTop: 6 }}>
                      <span className="label">Layer / head summary</span>
                      <div className="scroll-x"><table className="t small" data-testid="mm-attn-layers">
                        <thead><tr><th>capture</th><th>layer</th><th>slot</th><th style={{ textAlign: "right" }}>outgoing patch mass</th><th style={{ textAlign: "right" }}>self mass</th><th style={{ textAlign: "right" }}>incoming mean</th><th style={{ textAlign: "right" }}>incoming from target queries</th></tr></thead>
                        <tbody>
                          {(attention.layer_head || []).map((h: AnyRec) => (
                            <tr key={h.capture_index}><td className="num">{h.capture_index}</td><td className="num">{h.layer}</td><td className="num">{h.slot}</td><td className="num" style={{ textAlign: "right" }}>{numf(h.outgoing_patch_mass, 5)}</td><td className="num" style={{ textAlign: "right" }}>{numf(h.outgoing_self_mass, 5)}</td><td className="num" style={{ textAlign: "right" }}>{numf(h.incoming_mean_from_all_queries, 5)}</td><td className="num" style={{ textAlign: "right" }}>{numf(h.incoming_mean_from_target_queries, 5)}</td></tr>
                          ))}
                        </tbody>
                      </table></div>
                    </div>
                    <details className="small" style={{ marginTop: 6 }}>
                      <summary>top (layer, head, query → key) links</summary>
                      <div className="scroll-x"><table className="t small">
                        <thead><tr><th>L</th><th>head</th><th>query</th><th>key</th><th style={{ textAlign: "right" }}>weight</th></tr></thead>
                        <tbody>
                          {(attention.top_links || []).map((l: AnyRec, i: number) => (
                            <tr key={i}><td>{l.layer}</td><td>{l.head}</td><td className="mono">{l.query_position} {l.query_kind === "text" ? `“${tokLabel(l)}”` : l.query_label}</td><td className="mono">{l.key_position} {l.key_kind === "text" ? `“${tokLabel(l)}` : l.key_label}{l.key_kind === "text" ? "”" : ""}</td><td className="num" style={{ textAlign: "right" }}>{numf(l.weight, 6)}</td></tr>
                          ))}
                        </tbody>
                      </table></div>
                    </details>
                  </>
                ) : (
                  <div className="small warn" data-testid="mm-attention-unavailable">
                    Selected patch is masked and omitted from the decoder sequence ({attention?.reason || "not included"}), so no patch-to-token attention links exist. Include it in the patch mask and run forward.
                  </div>
                )}
              </div>
            </div>
          )}

          {fwd && logits && (
            <div className="mm-grid2">
              <div className="mm-panel" data-testid="mm-logits-panel">
                <div className="label-row" style={{ justifyContent: "space-between" }}>
                  <span className="label">6 · Next-token logits and measured image effect</span>
                  <span className="faint small">digest {hexDigest(logits.next_logits_digest, 16)}</span>
                </div>
                <div className="small" style={{ marginBottom: 4 }}>
                  query position {logits.query_position} (last prompt token) · argmax <span className="pill">{tokLabel({ text: logits.argmax_text })}</span> id {logits.argmax_token_id} · entropy {numf(logits.entropy, 4)} · probability sum {numf(logits.probabilities_sum, 6)} · <Info term="logit_effect" />
                </div>
                <div className="mm-grid2">
                  <div>
                    <span className="label">Image-conditioned next-token top-k (derived)</span>
                    <div className="scroll-x"><table className="t small" data-testid="mm-logits-top">
                      <thead><tr><th>#</th><th>token</th><th style={{ textAlign: "right" }}>prob</th><th style={{ textAlign: "right" }}>logit</th></tr></thead>
                      <tbody>
                        {(logits.top_k || []).map((r: AnyRec) => (
                          <tr key={r.token_id}><td>{r.rank}</td><td className="mono">“{tokLabel(r)}” <span className="faint">#{r.token_id}</span></td><td className="num" style={{ textAlign: "right" }}>{probf(r.prob)}</td><td className="num" style={{ textAlign: "right" }}>{numf(r.logit, 4)}</td></tr>
                        ))}
                      </tbody>
                    </table></div>
                  </div>
                  <div>
                    <span className="label">Text-only baseline (normal embedding path, no image)</span>
                    <div className="scroll-x"><table className="t small" data-testid="mm-logits-baseline">
                      <thead><tr><th>#</th><th>token</th><th style={{ textAlign: "right" }}>baseline prob</th><th style={{ textAlign: "right" }}>delta vs image</th></tr></thead>
                      <tbody>
                        {(logits.text_only_baseline?.top_k || []).map((r: AnyRec, i: number) => (
                          <tr key={r.token_id}><td>{i + 1}</td><td className="mono">“{tokLabel(r)}” <span className="faint">#{r.token_id}</span></td><td className="num" style={{ textAlign: "right" }}>{probf(r.prob)}</td><td className="num" style={{ textAlign: "right" }}>{numf(r.delta_prob, 5)}</td></tr>
                        ))}
                      </tbody>
                    </table></div>
                    <div className="small faint" style={{ marginTop: 3 }}>
                      text-only argmax “{tokLabel({ text: logits.text_only_baseline?.argmax_text })}” · baseline query position {logits.text_only_baseline?.query_position} · digest {hexDigest(logits.text_only_baseline?.baseline_logits_digest, 12)}. Text-only path is unchanged and independent of image input.
                    </div>
                  </div>
                </div>
                <div style={{ marginTop: 8 }}>
                  <span className="label">Image vs text-only logits (measured)</span>
                  <div className="small" data-testid="mm-effect-text">
                    max |Δlogit| {numf(logits.effect_vs_text_only?.max_abs_logit_diff, 5)} · L2 {numf(logits.effect_vs_text_only?.l2_logit_diff, 5)} · KL(image‖text) {numf(logits.effect_vs_text_only?.kl_divergence, 5)} · changed <b>{String(logits.effect_vs_text_only?.changed)}</b> · argmax image #{logits.effect_vs_text_only?.expected_token} vs text #{logits.effect_vs_text_only?.baseline_expected_token}
                  </div>
                  <div className="scroll-x"><table className="t small" data-testid="mm-effect-movers">
                    <thead><tr><th>mover token</th><th style={{ textAlign: "right" }}>image prob</th><th style={{ textAlign: "right" }}>baseline prob</th><th style={{ textAlign: "right" }}>Δ prob</th><th style={{ textAlign: "right" }}>Δ logit</th></tr></thead>
                    <tbody>
                      {(logits.effect_vs_text_only?.top_movers || []).map((m: AnyRec) => (
                        <tr key={m.token_id}><td className="mono">“{tokLabel(m)}” #{m.token_id}</td><td className="num" style={{ textAlign: "right" }}>{probf(m.prob)}</td><td className="num" style={{ textAlign: "right" }}>{probf(m.baseline_prob)}</td><td className="num" style={{ textAlign: "right" }}>{numf(m.delta_prob, 5)}</td><td className="num" style={{ textAlign: "right" }}>{numf(m.logit - m.baseline_logit, 5)}</td></tr>
                      ))}
                    </tbody>
                  </table></div>
                </div>
                <div style={{ marginTop: 8 }} data-testid="mm-ablation-panel">
                  <span className="label">Selected patch ablation (same forward with the selected patch masked)</span>
                  {logits.selected_patch_ablation?.comparison ? (
                    <>
                      <div className="small">
                        ablated patch {logits.selected_patch_ablation.ablated_patch_id} · visual tokens {logits.selected_patch_ablation.ablated_visual_token_count} · sequence length {logits.selected_patch_ablation.sequence_length} · max |Δlogit| {numf(logits.selected_patch_ablation.comparison.max_abs_logit_diff, 5)} · KL(current‖ablated) {numf(logits.selected_patch_ablation.comparison.kl_divergence, 5)} · changed <b>{String(logits.selected_patch_ablation.comparison.changed)}</b>.
                      </div>
                      <div className="scroll-x"><table className="t small" data-testid="mm-ablation-movers">
                        <thead><tr><th>mover token</th><th style={{ textAlign: "right" }}>current prob</th><th style={{ textAlign: "right" }}>ablated prob</th><th style={{ textAlign: "right" }}>Δ prob</th></tr></thead>
                        <tbody>
                          {(logits.selected_patch_ablation.comparison.top_movers || []).slice(0, 5).map((m: AnyRec) => (
                            <tr key={m.token_id}><td className="mono">“{tokLabel(m)}” #{m.token_id}</td><td className="num" style={{ textAlign: "right" }}>{probf(m.prob)}</td><td className="num" style={{ textAlign: "right" }}>{probf(m.baseline_prob)}</td><td className="num" style={{ textAlign: "right" }}>{numf(m.delta_prob, 5)}</td></tr>
                          ))}
                        </tbody>
                      </table></div>
                    </>
                  ) : (
                    <div className="small faint">
                      {logits.selected_patch_ablation?.reason === "selected_patch_masked"
                        ? "Selected patch is already masked; include it to measure the single-patch ablation effect."
                        : "No single-patch ablation available for the current selection."}
                    </div>
                  )}
                </div>
              </div>

              <div className="mm-panel" data-testid="mm-sequence-panel">
                <div className="label-row" style={{ justifyContent: "space-between" }}>
                  <span className="label">7 · Sequence, prefix placement, target loss</span>
                  <span className="faint small">scratch decoder context {sequence?.context_limit}</span>
                </div>
                <div className="small mm-mono">
                  positions {sequence?.total_positions}: {sequence?.visual_token_count} visual + {sequence?.text_token_count} text · visual positions [{sequence?.visual_positions?.join(", ")}] · prompt positions [{sequence?.prompt_positions?.join(", ")}] · target positions [{sequence?.target_positions?.join(", ")}] · next-token query pos {sequence?.next_token_query_position}
                </div>
                <div className="mm-token-list" style={{ marginTop: 6 }}>
                  {(sequence?.text_tokens || []).map((t: AnyRec) => (
                    <span key={t.index} className="mm-token" title={`text token index ${t.index}, sequence position ${t.sequence_position}`}>
                      {t.role} #{t.index} → pos {t.sequence_position} · <span className="mono">“{tokLabel(t)}”</span>
                    </span>
                  ))}
                </div>
                {targetInfo ? (
                  <div className="scroll-x"><table className="t small" style={{ marginTop: 8 }} data-testid="mm-target-table">
                    <thead><tr><th>#</th><th>target tok</th><th>predictor pos</th><th>label mask</th><th style={{ textAlign: "right" }}>loss (unmasked value)</th><th>included in loss</th></tr></thead>
                    <tbody>
                      {targetInfo.tokens.map((t: AnyRec) => {
                        const active = !!activeLabelMask[t.index];
                        return (
                          <tr key={t.index} className={active ? "" : "faint"}>
                            <td>{t.index}</td>
                            <td className="mono">“{tokLabel(t)}” #{t.token_id}</td>
                            <td className="num">{t.predictor_position}</td>
                            <td>{active ? "supervised" : "masked/ignored"}</td>
                            <td className="num" style={{ textAlign: "right" }}>{numf(t.loss_if_unmasked, 5)}</td>
                            <td>{active ? (t.loss === null || t.loss === undefined ? "pending rerun" : numf(t.loss, 5)) : "excluded"}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table></div>
                ) : (
                  <div className="small faint" style={{ marginTop: 8 }}>Enter a target caption to score supervised caption tokens and edit their label mask.</div>
                )}
                {targetInfo && (
                  <div className="small" style={{ marginTop: 4 }}>
                    supervised {targetInfo.supervised_count}/{targetInfo.token_count} · mean loss <b data-testid="mm-target-loss">{numf(targetInfo.loss_mean, 5)}</b> · sum {numf(targetInfo.loss_sum, 5)} · {targetInfo.loss_natured}
                    {targetInfo.empty_supervision && <span className="warn"> · all labels masked: no supervised loss (empty supervision)</span>}
                    {" "}Masks are recomputed in Python on the true target ids.
                  </div>
                )}
                <div className="small faint" style={{ marginTop: 6 }}>
                  text-only baseline is computed through the scratch decoder's ordinary embedding forward on the same prompt+target text with no visual tokens; ordinary text generation is not affected.
                </div>
              </div>
            </div>
          )}

          <div className="mm-panel" data-testid="mm-training-panel">
            <div className="label-row" style={{ justifyContent: "space-between" }}>
              <span className="label">8 · Train connector on bundled synthetic shape-caption fixture · pause · save · reload</span>
              <span className={`pill ${connector?.trained ? "ok" : "warn"}`} data-testid="mm-connector-status">{connector?.trained ? "connector trained (synthetic fixture)" : "untrained example"}</span>
            </div>
            <div className="small faint" style={{ marginBottom: 8 }}>
              Actual AdamW updates on connector parameters only (GELU MLP 24→64→32); vision encoder and scratch decoder remain randomly initialized/untrained. Each update is a complete optimizer-step boundary; pause stops before the next update; checkpoints are validated owner-private files. <Info term="synthetic_fixture" />
            </div>
            <div className="mm-flex" style={{ marginBottom: 8 }}>
              <Field label="Learning rate">
                <input className="input num" type="number" step="0.01" min={0.0001} max={1} value={trainLr} onChange={(e) => setTrainLr(Number(e.target.value))} data-testid="mm-train-lr" style={{ width: 90 }} />
              </Field>
              <Field label="Max steps">
                <input className="input num" type="number" min={1} max={limits.max_train_steps ?? 200} value={trainMaxSteps} onChange={(e) => setTrainMaxSteps(Math.max(1, Math.round(Number(e.target.value) || 1)))} data-testid="mm-train-max-steps" style={{ width: 84 }} />
              </Field>
              <button type="button" className="btn sm" onClick={startTraining} disabled={!!busy || running} data-testid="mm-train-start">Start / reset connector</button>
              <button type="button" className="btn sm" onClick={() => stepTraining(1)} disabled={!!busy || running} data-testid="mm-train-step">Step 1 update</button>
              <Field label="Run N steps">
                <input className="input num" type="number" min={1} max={64} value={runSteps} onChange={(e) => setRunSteps(Math.max(1, Math.round(Number(e.target.value) || 1)))} data-testid="mm-run-steps" style={{ width: 70 }} />
              </Field>
              <button type="button" className="btn primary sm" onClick={runTraining} disabled={busy === "train-start" || running} data-testid="mm-train-run">{running ? "training…" : "Train"}</button>
              <button type="button" className="btn sm" onClick={pauseTraining} disabled={!!busy || running} data-testid="mm-train-pause">Pause</button>
              <button type="button" className="btn sm" onClick={resumeTraining} disabled={!!busy || running} data-testid="mm-train-resume">Resume</button>
            </div>
            {training ? (
              <div className="mm-grid2">
                <div>
                  <div className="small" data-testid="mm-training-status">
                    status <b>{training.status}</b> · step <b>{training.step}</b>/{training.max_steps} · paused {String(training.paused)} · last loss <b>{numf(training.last_loss, 5)}</b> · best {numf(training.best_loss, 5)} · initial {numf(training.initial_loss, 5)} · optimizer {training.optimizer}
                  </div>
                  <div className="small faint" style={{ marginBottom: 4 }}>
                    fixture {training.fixture} · fingerprint {hexDigest(training.fixture_fingerprint, 12)} · synthetic captions; decoder/vision encoder untrained.
                  </div>
                  <LossChart history={training.history || []} />
                  <div className="small faint">history points are recorded after complete optimizer steps ({training.history_count} total).</div>
                </div>
                <div>
                  <span className="label">Initial vs latest step</span>
                  <div className="scroll-x"><table className="t small" data-testid="mm-training-history">
                    <thead><tr><th>step</th><th style={{ textAlign: "right" }}>batch loss</th><th style={{ textAlign: "right" }}>grad norm</th><th>per-fixture losses</th></tr></thead>
                    <tbody>
                      {(training.history || []).slice(-6).map((p: AnyRec) => (
                        <tr key={p.step}><td className="num">{p.step}</td><td className="num" style={{ textAlign: "right" }}>{numf(p.loss, 5)}</td><td className="num" style={{ textAlign: "right" }}>{numf(p.grad_norm, 5)}</td><td className="mm-mono">{(p.per_item || []).map((x: AnyRec) => `${x.shape}:${numf(x.loss, 3)}`).join(" ")}</td></tr>
                      ))}
                    </tbody>
                  </table></div>
                </div>
              </div>
            ) : (
              <div className="small faint">No training run yet — start/reset connector to create one seeded untrained connector and AdamW state.</div>
            )}

            <div style={{ marginTop: 10 }}>
              <div className="label-row" style={{ justifyContent: "space-between" }}>
                <span className="label">Owner-private connector checkpoints (pause/save/reload)</span>
                <span className="faint small">safetensors + checked manifest, atomic writes</span>
              </div>
              <div className="mm-flex" style={{ marginBottom: 6 }}>
                <Field label="Checkpoint name">
                  <input className="input" value={ckptName} onChange={(e) => setCkptName(e.target.value)} data-testid="mm-ckpt-name" />
                </Field>
                <button type="button" className="btn sm" onClick={saveCheckpoint} disabled={!!busy || running} data-testid="mm-ckpt-save">Pause boundary · Save connector</button>
                <span className="small faint">Save records connector weights, optimizer state, step and digests; vision/decoder never replaced.</span>
              </div>
              {data.loaded_checkpoint && (
                <div className="small" data-testid="mm-loaded-checkpoint">
                  loaded checkpoint <b>{data.loaded_checkpoint.checkpoint_id}</b> at step {data.loaded_checkpoint.step} · connector digest {hexDigest(data.loaded_checkpoint.connector_digest)} · optimizer state restored {String(data.loaded_checkpoint.optimizer_state_restored)}
                  {" · "}parity: {data.checkpoint_parity?.identical ? <span className="pill ok">identical={String(data.checkpoint_parity.identical)}</span> : <span className="pill warn">identical={String(data.checkpoint_parity?.identical)}</span>}
                  {" "}saved digest match {String(data.checkpoint_parity?.matches_saved_connector_digest)} · probe {hexDigest(data.checkpoint_parity?.before_load_digest, 10)} → {hexDigest(data.checkpoint_parity?.after_load_digest, 10)}
                </div>
              )}
              <div className="mm-scroll" data-testid="mm-checkpoints-list">
                {checkpoints.length === 0 && <div className="small faint">No saved connector checkpoints yet.</div>}
                {checkpoints.map((c: AnyRec) => (
                  <div key={c.checkpoint_id} className="mm-ckpt-row" data-testid={`mm-ckpt-row-${c.checkpoint_id}`}>
                    <span className="mono small">{c.checkpoint_id}</span>
                    <span className="small">{c.name} · step {c.step} · {c.corrupt ? "corrupt manifest" : `${c.trained ? "trained connector" : "untrained"} · files ${c.files?.length ?? 0}`}</span>
                    <span className="spacer" />
                    <button type="button" className="btn sm" onClick={() => reloadCheckpoint(c.checkpoint_id)} disabled={!!busy || running || c.corrupt} data-testid={`mm-ckpt-reload-${c.checkpoint_id}`}>Reload</button>
                    <button type="button" className="btn sm ghost" onClick={() => deleteCheckpoint(c.checkpoint_id)} disabled={!!busy || running} data-testid={`mm-ckpt-delete-${c.checkpoint_id}`}>Delete</button>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </Card>
    </div>
  );
}
