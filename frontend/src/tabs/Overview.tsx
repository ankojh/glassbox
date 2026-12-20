import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { decode } from "../api";
import { useApi, useLab, TabId, layerName } from "../store";
import { Card, Empty, Explain, Seg, Skeleton, Stat, TabHead, Loading } from "../components/ui";
import { Info } from "../components/Info";
import { Narrator } from "../components/Narrator";
import { big, bytes, fmt } from "../lib/color";
import { useReducedMotion } from "../lib/motion";

const Skyline3D = lazy(() => import("../three/Skyline3D"));

type ArchNode =
  | "text"
  | "tokenizer"
  | "embedding"
  | "layers"
  | "attn"
  | "mlp"
  | "norm"
  | "unembed"
  | "sampler"
  | "feedback"
  | null;

function Box({
  x, y, w, h, title, sub, tab, accent, active,
}: {
  x: number; y: number; w: number; h: number; title: string; sub?: string; tab?: TabId; accent?: boolean; active?: boolean;
}) {
  const setTab = useLab((s) => s.setTab);
  return (
    <g
      className={`arch-box${active ? " arch-active" : ""}`}
      style={{ cursor: tab ? "pointer" : "default" }}
      onClick={() => tab && setTab(tab)}
      role={tab ? "button" : undefined}
      tabIndex={tab ? 0 : undefined}
      onKeyDown={(e) => e.key === "Enter" && tab && setTab(tab)}
    >
      <rect
        x={x - w / 2}
        y={y - h / 2}
        width={w}
        height={h}
        rx={7}
        fill={active ? "var(--accent-soft)" : accent ? "var(--accent-soft)" : "var(--surface)"}
        stroke={active ? "var(--accent)" : accent ? "var(--accent)" : "var(--border-strong)"}
        strokeWidth={active ? 2.4 : 1}
      />
      <text x={x} y={sub ? y - 4 : y + 4} textAnchor="middle" fontSize="13" fontWeight={600} fill="var(--text)">{title}</text>
      {sub && <text x={x} y={y + 12} textAnchor="middle" fontSize="11" fill="var(--text-2)">{sub}</text>}
    </g>
  );
}

function Arrow({
  d,
  dashed,
  pathRef,
  active,
}: {
  d: string;
  dashed?: boolean;
  pathRef?: React.Ref<SVGPathElement>;
  active?: boolean;
}) {
  return (
    <path
      ref={pathRef}
      d={d}
      fill="none"
      stroke={active ? "var(--accent)" : "var(--text-3)"}
      strokeWidth={active ? 2.2 : 1.4}
      markerEnd="url(#ah)"
      strokeDasharray={dashed ? "4 4" : undefined}
    />
  );
}

function Plus({ x, y }: { x: number; y: number }) {
  return (
    <g>
      <circle cx={x} cy={y} r={10} fill="var(--surface)" stroke="var(--text-2)" />
      <path d={`M${x - 5},${y}H${x + 5}M${x},${y - 5}V${y + 5}`} stroke="var(--text)" strokeWidth={1.5} />
    </g>
  );
}

type PassSegment = {
  id: string;
  pathKey: string;
  active: ArchNode[];
  stepNum: number;
  caption: string;
  dur: number;
  layerPulse?: number;
};

function ArchCard() {
  const info = useLab((s) => s.info);
  const reduced = useReducedMotion();
  const a = info?.arch;
  const nL = a?.n_layers ?? 30;
  const dModel = a?.d_model ?? 576;
  const vocab = a?.vocab ?? 49152;
  const R = 130; // residual stream x
  const C = 350; // blocks x

  const pathRefs = useRef<Record<string, SVGPathElement | null>>({});
  const rafRef = useRef<number>(0);
  const timerRef = useRef<number | null>(null);

  const [playing, setPlaying] = useState(false);
  const [finished, setFinished] = useState(false);
  const [activeNodes, setActiveNodes] = useState<ArchNode[]>([]);
  const [layerPulse, setLayerPulse] = useState(0);
  const [dot, setDot] = useState<{ x: number; y: number } | null>(null);
  const [narr, setNarr] = useState<{ step: string; caption: string; progress: number }>({
    step: "Ready",
    caption: "Press “Watch a forward pass” to trace one token through the network.",
    progress: 0,
  });

  const stopAnim = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    }
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    setPlaying(false);
    setActiveNodes([]);
    setLayerPulse(0);
    setDot(null);
  }, []);

  useEffect(() => () => stopAnim(), [stopAnim]);

  const startPass = () => {
    stopAnim();
    setFinished(false);
    setPlaying(true);

    const segments: PassSegment[] = [
      {
        id: "text",
        pathKey: "p_text_tok",
        active: ["text"],
        stepNum: 1,
        caption: "Text enters at the top.",
        dur: 650,
      },
      {
        id: "tok",
        pathKey: "p_tok_emb",
        active: ["tokenizer"],
        stepNum: 2,
        caption: "Tokenizer cuts your text into numbered token IDs.",
        dur: 750,
      },
      {
        id: "emb",
        pathKey: "p_emb_res",
        active: ["embedding"],
        stepNum: 3,
        caption: `Embedding lookup turns each ID into ${dModel} numbers and places it on the residual stream.`,
        dur: 850,
      },
      {
        id: "layer1",
        pathKey: "p_layer_loop",
        active: ["layers", "attn"],
        stepNum: 4,
        caption: `×${nL} layers: attention, then MLP, each adding to the stream.`,
        dur: 950,
        layerPulse: 1,
      },
      {
        id: "layer2",
        pathKey: "p_layer_loop",
        active: ["layers", "mlp"],
        stepNum: 4,
        caption: `×${nL} layers: attention, then MLP, each adding to the stream.`,
        dur: 950,
        layerPulse: 2,
      },
      {
        id: "layer3",
        pathKey: "p_layer_loop",
        active: ["layers", "attn", "mlp"],
        stepNum: 4,
        caption: `×${nL} layers: attention, then MLP, each adding to the stream.`,
        dur: 950,
        layerPulse: 3,
      },
      {
        id: "norm",
        pathKey: "p_res_norm",
        active: ["norm"],
        stepNum: 5,
        caption: "Final RMSNorm steadies the residual vector before scoring.",
        dur: 750,
      },
      {
        id: "unembed",
        pathKey: "p_norm_unemb",
        active: ["unembed"],
        stepNum: 6,
        caption: `Unembedding scores all ${vocab.toLocaleString()} tokens in the vocabulary.`,
        dur: 750,
      },
      {
        id: "sampler",
        pathKey: "p_unemb_samp",
        active: ["sampler"],
        stepNum: 7,
        caption: "Sampler picks one next token from those probabilities.",
        dur: 700,
      },
      {
        id: "feedback",
        pathKey: "p_feedback",
        active: ["feedback"],
        stepNum: 8,
        caption: "Append and repeat: the chosen token joins the input for the next step.",
        dur: 950,
      },
    ];

    const totalSteps = 8;

    if (reduced) {
      let idx = 0;
      const runStep = () => {
        if (idx >= segments.length) {
          stopAnim();
          setFinished(true);
          setNarr({
            step: "Done",
            caption: "One token chosen, appended, and ready to repeat.",
            progress: 1,
          });
          return;
        }
        const seg = segments[idx];
        setActiveNodes(seg.active);
        setLayerPulse(seg.layerPulse ?? 0);
        setNarr({
          step: `Step ${seg.stepNum} of ${totalSteps}`,
          caption: seg.caption,
          progress: seg.stepNum / totalSteps,
        });
        idx++;
        timerRef.current = window.setTimeout(runStep, 450);
      };
      runStep();
      return;
    }

    const totalDur = segments.reduce((s, x) => s + x.dur, 0);
    const t0 = performance.now();

    const frame = (now: number) => {
      const elapsed = now - t0;
      if (elapsed >= totalDur) {
        stopAnim();
        setFinished(true);
        setNarr({
          step: "Done",
          caption: "One token chosen, appended, and ready to repeat.",
          progress: 1,
        });
        return;
      }

      let acc = 0;
      let cur = segments[segments.length - 1];
      let localT = 0;
      for (const seg of segments) {
        if (elapsed < acc + seg.dur) {
          cur = seg;
          localT = (elapsed - acc) / seg.dur;
          break;
        }
        acc += seg.dur;
      }

      setActiveNodes(cur.active);
      setLayerPulse(cur.layerPulse ?? 0);
      setNarr({
        step: `Step ${cur.stepNum} of ${totalSteps}`,
        caption: cur.caption,
        progress: elapsed / totalDur,
      });

      const pEl = pathRefs.current[cur.pathKey];
      if (pEl) {
        try {
          const len = pEl.getTotalLength();
          const pt = pEl.getPointAtLength(Math.max(0, Math.min(1, localT)) * len);
          setDot({ x: pt.x, y: pt.y });
        } catch {
          setDot(null);
        }
      }

      rafRef.current = requestAnimationFrame(frame);
    };

    rafRef.current = requestAnimationFrame(frame);
  };

  const isOn = (n: ArchNode) => activeNodes.includes(n);

  return (
    <Card
      title="Architecture"
      info="residual_stream"
      hint="click a block"
      actions={
        playing ? (
          <button type="button" className="btn sm" onClick={stopAnim}>
            Stop
          </button>
        ) : (
          <button type="button" className="btn sm primary" onClick={startPass}>
            ▶ Watch a forward pass
          </button>
        )
      }
    >
      <svg viewBox="0 0 600 770" style={{ width: "100%", maxWidth: 620, display: "block" }} role="img" aria-label="Architecture of the transformer">
        <defs>
          <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0L10,5L0,10z" fill="var(--text-3)" />
          </marker>
        </defs>
        <Box x={C} y={26} w={200} h={34} title="Text" sub="what you type" active={isOn("text")} />
        <Arrow d={`M${C},43V68`} pathRef={(el) => { pathRefs.current.p_text_tok = el; }} active={isOn("text")} />
        <Box x={C} y={90} w={260} h={40} title="Tokenizer" sub={`byte-level BPE · ${big(vocab)} vocab`} tab="tokens" accent active={isOn("tokenizer")} />
        <Arrow d={`M${C},110V134`} pathRef={(el) => { pathRefs.current.p_tok_emb = el; }} active={isOn("tokenizer")} />
        <Box x={C} y={156} w={260} h={40} title="Embedding lookup" sub={`${big(vocab)} × ${dModel} table`} tab="embeddings" accent active={isOn("embedding")} />
        <Arrow d={`M${C - 130},156H${R + 4}V206`} pathRef={(el) => { pathRefs.current.p_emb_res = el; }} active={isOn("embedding")} />

        {/* layer block */}
        <rect
          x={40}
          y={200}
          width={540}
          height={330}
          rx={12}
          fill={isOn("layers") ? "var(--accent-soft)" : "none"}
          fillOpacity={isOn("layers") ? 0.35 : 0}
          stroke={isOn("layers") ? "var(--accent)" : "var(--border-strong)"}
          strokeWidth={isOn("layers") ? 2 : 1}
          strokeDasharray="5 4"
        />
        <text x={566} y={222} textAnchor="end" fontSize="12" fill={isOn("layers") ? "var(--accent)" : "var(--text-2)"} fontWeight={600}>
          × {nL} layers{layerPulse ? ` · pass ${layerPulse}/3` : ""}
        </text>
        <line x1={R} y1={200} x2={R} y2={560} stroke="var(--accent)" strokeWidth={4} strokeOpacity={isOn("layers") ? 0.7 : 0.35} />
        <text x={R - 12} y={380} textAnchor="middle" fontSize="11" fill="var(--accent)" transform={`rotate(-90 ${R - 12} 380)`}>
          residual stream · {dModel} numbers per token
        </text>

        {/* Hidden traversal path through one layer: stream -> Attn -> stream -> MLP -> stream */}
        <path
          ref={(el) => { pathRefs.current.p_layer_loop = el; }}
          d={`M${R},210 V240 H${C} V305 H${R} V370 H${C} V438 H${R} V545`}
          fill="none"
          stroke="none"
        />

        <Arrow d={`M${R},240H${C - 90}`} />
        <Box x={C} y={240} w={170} h={30} title="RMSNorm" tab="surgery" />
        <Arrow d={`M${C},255V280`} />
        <Box x={C} y={305} w={250} h={46} title="Attention" sub={`${a?.n_heads ?? 9} query heads · ${a?.n_kv_heads ?? 3} KV heads · RoPE`} tab="attention" accent active={isOn("attn")} />
        <Box x={530} y={305} w={80} h={40} title="KV cache" tab="cache" />
        <Arrow d={`M${C + 125},305H${488}`} dashed />
        <Arrow d={`M${C - 125},305H${R + 12}`} />
        <Plus x={R} y={305} />

        <Arrow d={`M${R},370H${C - 90}`} />
        <Box x={C} y={370} w={170} h={30} title="RMSNorm" tab="surgery" />
        <Arrow d={`M${C},385V412`} />
        <Box x={C} y={438} w={250} h={46} title="MLP (SwiGLU)" sub={`${dModel} → ${a?.d_ff ?? 1536} neurons → ${dModel}`} tab="mlp" accent active={isOn("mlp")} />
        <Arrow d={`M${C - 125},438H${R + 12}`} />
        <Plus x={R} y={438} />
        <text x={C} y={510} textAnchor="middle" fontSize="11" fill="var(--text-3)">each block reads the stream, then adds its result back</text>

        <Arrow d={`M${R},560V585H${C - 90}`} pathRef={(el) => { pathRefs.current.p_res_norm = el; }} active={isOn("norm")} />
        <Box x={C} y={590} w={180} h={30} title="Final RMSNorm" tab="surgery" active={isOn("norm")} />
        <Arrow d={`M${C},605V628`} pathRef={(el) => { pathRefs.current.p_norm_unemb = el; }} active={isOn("unembed")} />
        <Box x={C} y={650} w={280} h={40} title="Unembedding → logits" sub={`tied to the embedding · ${big(vocab)} scores`} tab="residual" accent active={isOn("unembed")} />
        <Arrow d={`M${C},670V694`} pathRef={(el) => { pathRefs.current.p_unemb_samp = el; }} active={isOn("sampler")} />
        <Box x={C} y={716} w={280} h={40} title="Sampler → next token" sub="temperature · top-k/p · penalties · seed" tab="sampling" accent active={isOn("sampler")} />
        <Arrow d={`M${C + 140},716H585V90H${C + 134}`} dashed pathRef={(el) => { pathRefs.current.p_feedback = el; }} active={isOn("feedback")} />
        <text x={590} y={420} fontSize="11" fill={isOn("feedback") ? "var(--accent)" : "var(--text-3)"} transform="rotate(90 590 420)" textAnchor="middle">
          append and repeat (autoregressive)
        </text>

        {dot && (
          <g className="arch-dot" aria-hidden="true">
            <circle cx={dot.x} cy={dot.y} r={10} fill="var(--accent)" fillOpacity={0.22} />
            <circle cx={dot.x} cy={dot.y} r={5.5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={1.8} />
          </g>
        )}
      </svg>

      {(playing || finished) && (
        <Narrator stepLabel={narr.step} caption={narr.caption} progress={narr.progress} />
      )}

      <Explain title="How to read this diagram">
        <p>Text becomes tokens, tokens become vectors, and the vectors flow down the <b>residual stream</b>. In each of the 30 layers, attention lets tokens exchange information and the MLP transforms each token on its own. Both add their output back into the stream.</p>
        <p>At the end, the vector of the last token is compared against every vocabulary token to get scores (logits). The sampler picks one token, which is appended to the text, and the whole thing runs again. That loop is all that &quot;generation&quot; means.</p>
      </Explain>
    </Card>
  );
}

function Numbers() {
  const info = useLab((s) => s.info);
  if (!info) return null;
  const a = info.arch;
  const p = a.params;
  const rows = [
    ["Embedding table (shared with output)", p.embedding],
    ["Attention, per layer", p.attention_per_layer],
    ["MLP, per layer", p.mlp_per_layer],
    ["Norm gains, per layer", p.norms_per_layer],
    [`All ${a.n_layers} layers`, p.all_layers],
    ["Total", p.total],
  ] as const;
  return (
    <Card title="The model in numbers" info="parameter" hint="SmolLM2-135M-Instruct, full fp32">
      <div className="grid3">
        <Stat label="parameters" info="parameter" value={big(p.total)} />
        <Stat label="layers × heads" info="layer" value={`${a.n_layers} × ${a.n_heads}`} sub={`${a.n_kv_heads} key/value heads (GQA)`} />
        <Stat label="width" info="dimensions" value={a.d_model} sub={`head size ${a.d_head}, MLP ${a.d_ff}`} />
        <Stat label="compute per token" value={`${(a.flops_per_token / 1e6).toFixed(0)} MFLOP`} sub="≈ 2 × parameters" />
        <Stat label="KV cache per token" info="kv_cache" value={bytes(a.kv_bytes_per_token_fp32)} sub={`would be ${bytes(a.kv_bytes_per_token_if_mha)} without GQA`} />
        <Stat label="trained context" info="rope" value={big(a.max_position_embeddings)} sub={`RoPE base ${a.rope_theta}`} />
      </div>
      <table className="t">
        <thead><tr><th>Where the parameters live</th><th style={{ textAlign: "right" }}>count</th><th style={{ textAlign: "right" }}>share</th></tr></thead>
        <tbody>
          {rows.map(([k, v]) => (
            <tr key={k}><td>{k}</td><td className="num" style={{ textAlign: "right" }}>{v.toLocaleString()}</td><td className="num" style={{ textAlign: "right" }}>{((v / p.total) * 100).toFixed(1)}%</td></tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

function Skyline() {
  const state = useLab((s) => s.state);
  const { selPos, selLayer, select, theme } = useLab();
  const [metric, setMetric] = useState<"resid" | "attn" | "mlp">("resid");
  const { data, loading } = useApi<any>(state?.tokens.length ? "/norms" : null);
  const arr = decode(data?.[metric]);
  return (
    <Card title="The forward pass in 3D" info="norm" hint="every column is one token at one layer"
      actions={<Seg value={metric} onChange={setMetric} label="Metric" info="residual_stream" options={[{ v: "resid", l: "residual size" }, { v: "attn", l: "attention writes" }, { v: "mlp", l: "MLP writes" }]} />}>
      <p className="muted small">
        Tokens run left to right, layers run front to back. Height is the vector's size (log scale) after that layer. Drag to orbit, scroll to zoom, click a column to select that token and layer everywhere in the lab.
        The first token usually towers over the rest: models park huge values there and use it as an attention sink <Info term="attention_sink" />.
      </p>
      <div className="three-wrap">
        {arr ? (
          <Suspense fallback={<Skeleton kind="three" />}>
            <Skyline3D values={arr.data} L={arr.shape[0]} T={arr.shape[1]} selPos={selPos} selLayer={selLayer} theme={theme} onPick={(l, t) => select({ selLayer: l, selPos: t })} />
          </Suspense>
        ) : (
          <div style={{ padding: 20 }}><Loading on={loading} kind="three" /></div>
        )}
        <div className="overlay">selected: {layerName(selLayer, state)} · token #{selPos ?? "–"}</div>
        {data && <div className="hud">full pass {fmt(data.ms, 0)} ms</div>}
      </div>
    </Card>
  );
}

export function Overview() {
  const state = useLab((s) => s.state);
  return (
    <>
      <TabHead
        title="Overview"
        sub="Click any block in the architecture diagram to inspect and edit that part of the 135-million-parameter model."
        analogy="Like a cutaway blueprint of an engine: every part you can inspect or tweak is wired together on one conveyor belt."
      >
        <button type="button" className="btn primary" onClick={() => { useLab.getState().set({ lesson: 0, tourOpen: true }); useLab.getState().setTab("sampling"); }}>Start the guided tour</button>
      </TabHead>
      <div className="grid2">
        <ArchCard />
        <div className="col" style={{ gap: 16, alignContent: "start" }}>
          <Numbers />
          <Card title="Where to start">
            <ol className="muted" style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 6 }}>
              <li>Press <b>Step</b> on the left a few times, then open <b>Sampling</b> to see how each token was chosen.</li>
              <li>Click a token, open <b>Residual → logit lens</b>, and watch the prediction form layer by layer.</li>
              <li>Open <b>Attention</b>, find a head that looks at the previous token, and ablate it.</li>
              <li>Build a steering vector in <b>Residual</b> and generate again.</li>
              <li>Set the KV cache policy to <b>keep stale</b>, delete a token, and see the model still remember it.</li>
              <li>Open <b>Learn</b> for every concept in one place.</li>
            </ol>
          </Card>
        </div>
      </div>
      {state?.tokens.length ? <Skyline /> : <Empty>Apply a prompt to see the 3D view.</Empty>}
    </>
  );
}
