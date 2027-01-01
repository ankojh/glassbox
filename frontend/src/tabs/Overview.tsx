import { lazy, Suspense, useMemo, useRef, useState } from "react";
import { decode } from "../api";
import { useApi, useLab, TabId } from "../store";
import { Card, NoPrompt, Explain, Seg, Skeleton, Stat, Loading } from "../components/ui";
import { Info } from "../components/Info";
import { Narrator } from "../components/Narrator";
import { big, bytes, fmt, pct, vis } from "../lib/color";
import { openLesson, useLessonWait } from "../tour/actions";
import { WorkspaceCard } from "../workspace/WorkspaceCard";
import { ModelPicker } from "../model/ModelPicker";
import { ContextWorkbench } from "../context/ContextWorkbench";
import { CrossWorkbench } from "../cross/CrossWorkbench";
import { StateWorkbench } from "../state/StateWorkbench";
import { CompareWorkbench } from "../compare/CompareWorkbench";
import { isByteOnly, modelDisplayName } from "../flow/glass/partShared";
import { some, useModelShape } from "../model/shape";
import { Fold, Page } from "../shell/Page";
import { focusOn } from "../shell/followSection";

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
      {sub && <text x={x} y={y + 12} textAnchor="middle" fontSize="12" fill="var(--text-2)">{sub}</text>}
    </g>
  );
}

function Arrow({
  d,
  dashed,
  active,
}: {
  d: string;
  dashed?: boolean;
  active?: boolean;
}) {
  return (
    <path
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
  active: ArchNode[];
  caption: string;
};

function ArchCard() {
  const info = useLab((s) => s.info);
  const a = info?.arch;
  const m = useModelShape();
  const width = some(m.width, "numbers");
  const layerCount = m.layers === 1 ? "1 layer" : some(m.layers, "layers");
  const vocab = m.vocab === null ? "" : `${big(m.vocab)} `;
  const normLabel = m.norm;
  const positionLabel = m.rope ? "RoPE" : "learned positions";
  const headLabel = m.heads === null ? "query heads · KV heads"
    : m.kvHeads === m.heads ? `${m.heads} heads, each with its own KV` : `${m.heads} query heads · ${m.kvHeads} KV ${m.kvHeads === 1 ? "head" : "heads"}`;
  const mlpLabel = a?.moe?.enabled
    ? `MoE ${a.moe.num_experts} experts (top-${a.moe.top_k})`
    : !m.gated ? `MLP (${m.activation.toUpperCase().replace(/_.*/, "")}, no gate)` : m.activation === "silu" ? "MLP (SwiGLU)" : `MLP (gated ${m.activation.toUpperCase().replace(/_.*/, "")})`;
  const R = 130; // residual stream x
  const C = 350; // blocks x

  const [index, setIndex] = useState(-1);
  const segments: PassSegment[] = [
    {
      active: ["text"],
      caption: "Text enters at the top.",
    },
    {
      active: ["tokenizer"],
      caption: "Tokenizer cuts your text into numbered token IDs.",
    },
    {
      active: ["embedding"],
      caption: `Embedding lookup turns each ID into ${width}${m.rope ? "" : ", adds the learned vector for its position,"} and places it on the residual stream.`,
    },
    {
      active: ["layers", "attn", "mlp"],
      caption: `${m.layers === null ? "Every layer" : `×${layerCount}`}: attention, then MLP, each adding to the stream.`,
    },
    {
      active: ["norm"],
      caption: `Final ${normLabel} steadies the residual vector before scoring.`,
    },
    {
      active: ["unembed"],
      caption: `Unembedding scores all ${some(m.vocab, "tokens")} in the vocabulary.`,
    },
    {
      active: ["sampler"],
      caption: "Sampler picks one next token from those probabilities.",
    },
    {
      active: ["feedback"],
      caption: "Append and repeat: the chosen token joins the input for the next step.",
    },
  ];
  const current = segments[index];
  const isOn = (n: ArchNode) => current?.active.includes(n) ?? false;

  return (
    <Card
      title="Architecture"
      info="residual_stream"
      hint="click a block"
      actions={
        current ? <div className="row">
          <button className="btn sm" disabled={!index} onClick={() => setIndex(index - 1)}>Back</button>
          <button className="btn sm" onClick={() => setIndex(index + 1 === segments.length ? -1 : index + 1)}>
            {index + 1 === segments.length ? "Finish" : "Next"}
          </button>
          <button className="btn sm ghost" onClick={() => setIndex(-1)}>Close</button>
        </div> : <button className="btn sm primary" onClick={() => setIndex(0)}>Explore a forward pass</button>
      }
    >
      {current && <Narrator stepLabel={`Step ${index + 1} of ${segments.length}`} caption={current.caption} progress={(index + 1) / segments.length} />}
      <div className="scroll-x">
      <svg viewBox="0 0 600 770" style={{ width: "100%", minWidth: 600, maxWidth: 620, display: "block" }} role="group" aria-label="Architecture of the transformer">
        <defs>
          <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0L10,5L0,10z" fill="var(--text-3)" />
          </marker>
        </defs>
        <Box x={C} y={26} w={200} h={34} title="Text" sub="what you type" active={isOn("text")} />
        <Arrow d={`M${C},43V68`} active={isOn("text")} />
        <Box x={C} y={90} w={260} h={40} title="Tokenizer" sub={`${isByteOnly(info) ? "single bytes" : "byte-level BPE"} · ${vocab}vocab`} tab="tokens" accent active={isOn("tokenizer")} />
        <Arrow d={`M${C},110V134`} active={isOn("tokenizer")} />
        <Box x={C} y={156} w={260} h={40} title="Embedding lookup" sub={m.vocab === null || m.width === null ? "one row per token" : `${big(m.vocab)} × ${m.width} table${m.rope ? "" : " + learned positions"}`} tab="embeddings" accent active={isOn("embedding")} />
        <Arrow d={`M${C - 130},156H${R + 4}V206`} active={isOn("embedding")} />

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
          {m.layers === null ? "every layer" : `× ${layerCount}`}
        </text>
        <line x1={R} y1={200} x2={R} y2={560} stroke="var(--accent)" strokeWidth={4} strokeOpacity={isOn("layers") ? 0.7 : 0.35} />
        <text x={R - 12} y={380} textAnchor="middle" fontSize="12" fill="var(--accent)" transform={`rotate(-90 ${R - 12} 380)`}>
          residual stream · {width} per token
        </text>

        {/* Hidden traversal path through one layer: stream -> Attn -> stream -> MLP -> stream */}
        <path
          d={`M${R},210 V240 H${C} V305 H${R} V370 H${C} V438 H${R} V545`}
          fill="none"
          stroke="none"
        />

        <Arrow d={`M${R},240H${C - 90}`} />
        <Box x={C} y={240} w={170} h={30} title={normLabel} tab="surgery" />
        <Arrow d={`M${C},255V280`} />
        <Box x={C} y={305} w={250} h={46} title="Attention" sub={m.rope ? `${headLabel} · ${positionLabel}` : headLabel} tab="attention" accent active={isOn("attn")} />
        <Box x={530} y={305} w={80} h={40} title="KV cache" tab="cache" />
        <Arrow d={`M${C + 125},305H${488}`} dashed />
        <Arrow d={`M${C - 125},305H${R + 12}`} />
        <Plus x={R} y={305} />

        <Arrow d={`M${R},370H${C - 90}`} />
        <Box x={C} y={370} w={170} h={30} title={normLabel} tab="surgery" />
        <Arrow d={`M${C},385V412`} />
        <Box x={C} y={438} w={250} h={46} title={mlpLabel} sub={a?.moe?.enabled ? m.layers !== null && m.expertLayers.length < m.layers ? `experts in ${m.expertLayers.length} of ${m.layers} layers, plain MLP in the rest` : `${a.moe.num_experts} routed experts · active ≤ top-${a.moe.top_k} · capacity ${a.moe.config?.capacity_factor}` : m.width === null || m.neurons === null ? "out to the neurons and back" : `${m.width} → ${m.neurons.toLocaleString()} neurons → ${m.width}`} tab={a?.moe?.enabled ? "builder" : "mlp"} accent active={isOn("mlp")} />
        <Arrow d={`M${C - 125},438H${R + 12}`} />
        <Plus x={R} y={438} />
        <text x={C} y={510} textAnchor="middle" fontSize="12" fill="var(--text-3)">each block reads the stream, then adds its result back</text>

        <Arrow d={`M${R},560V585H${C - 90}`} active={isOn("norm")} />
        <Box x={C} y={590} w={180} h={30} title={`Final ${normLabel}`} tab="surgery" active={isOn("norm")} />
        <Arrow d={`M${C},605V628`} active={isOn("unembed")} />
        <Box x={C} y={650} w={280} h={40} title="Unembedding → logits" sub={`${m.tied ? "tied to the embedding" : "its own table"} · ${m.vocab === null ? "one score per token" : `${vocab}scores`}`} tab="residual" accent active={isOn("unembed")} />
        <Arrow d={`M${C},670V694`} active={isOn("sampler")} />
        <Box x={C} y={716} w={280} h={40} title="Sampler → next token" sub="temperature · top-k/p · penalties · seed" tab="sampling" accent active={isOn("sampler")} />
        <Arrow d={`M${C + 140},716H585V90H${C + 134}`} dashed active={isOn("feedback")} />
        <text x={590} y={420} fontSize="12" fill={isOn("feedback") ? "var(--accent)" : "var(--text-3)"} transform="rotate(90 590 420)" textAnchor="middle">
          append and repeat (autoregressive)
        </text>

      </svg>
      </div>

      <Explain title="How to read this diagram">
        <p>Text becomes tokens, tokens become vectors, and the vectors flow down the <b>residual stream</b>. In {m.layers === 1 ? "its one layer" : m.layers === null ? "each layer" : `each of the ${m.layers} layers`}, attention lets tokens exchange information and the MLP transforms each token on its own. Both add their output back into the stream.</p>
        <p>At the end, the vector of the last token is compared against every vocabulary token to get scores (logits). The sampler picks one token, which is appended to the text, and the whole thing runs again. That loop is all that &quot;generation&quot; means.</p>
      </Explain>
    </Card>
  );
}

function CrossArchCard() {
  const info = useLab((s) => s.info);
  const a = info?.arch;
  const c = a?.cross;
  if (!c?.enabled) return null;
  const enc = c.arch_mode === "encoder";
  const R = 130, C = 350;
  return (
    <Card title="Encoder / cross-attention architecture" hint={`derived from Python architecture · ${c.arch_mode}`}>
      <div className="scroll-x"><svg viewBox={`0 0 720 ${enc ? 400 : 436}`} role="img" aria-label="encoder and cross-attention architecture diagram" style={{ width: "100%", minWidth: 720, maxWidth: 760, display: "block" }}>
        <defs>
          <marker id="cross-ah" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="var(--text-3)" /></marker>
        </defs>
        {[{ y: 54, title: "Source text → source tokens", sub: `token space ${c.source_vocab_size}` },
          { y: 132, title: `Encoder × ${c.enc_layers} (bidirectional)`, sub: "self-attention sees past + future · pad/span mask keys" },
          { y: 218, title: "Encoder memory", sub: "source residual stream after final RMSNorm" }].map((b) => (
          <g key={b.title}>
            <rect x={20} y={b.y - 22} width={310} height={46} rx={7} fill="var(--surface)" stroke="var(--accent)" />
            <text x={175} y={b.y - 2} textAnchor="middle" fontSize={13} fontWeight={600} fill="var(--text)">{b.title}</text>
            <text x={175} y={b.y + 14} textAnchor="middle" fontSize={12} fill="var(--text-2)">{b.sub}</text>
          </g>
        ))}
        <line x1={175} y1={76} x2={175} y2={108} stroke="var(--text-3)" strokeWidth={1.5} markerEnd="url(#cross-ah)" />
        <line x1={175} y1={154} x2={175} y2={194} stroke="var(--text-3)" strokeWidth={1.5} markerEnd="url(#cross-ah)" />
        {enc ? (
          <>
            <g>
              <rect x={390} y={196} width={310} height={46} rx={7} fill="var(--accent-soft)" stroke="var(--accent)" />
              <text x={545} y={216} textAnchor="middle" fontSize={13} fontWeight={600} fill="var(--text)">Masked-token output head</text>
              <text x={545} y={232} textAnchor="middle" fontSize={12} fill="var(--text-2)">{c.source_output_head} · source token space {c.source_vocab_size}</text>
            </g>
            <line x1={336} y1={218} x2={384} y2={218} stroke="var(--accent)" strokeWidth={1.8} markerEnd="url(#cross-ah)" />
            <g>
              <rect x={390} y={134} width={310} height={46} rx={7} fill="var(--surface-2)" stroke="var(--border-strong)" strokeDasharray="5 4" />
              <text x={545} y={154} textAnchor="middle" fontSize={12.5} fontWeight={600} fill="var(--text-2)">No target decoder / cross-attention</text>
              <text x={545} y={170} textAnchor="middle" fontSize={12} fill="var(--text-3)">causal generation & teacher forcing disabled</text>
            </g>
          </>
        ) : (
          <>
            <g>
              <rect x={390} y={36} width={310} height={46} rx={7} fill="var(--surface)" stroke="var(--border-strong)" />
              <text x={545} y={56} textAnchor="middle" fontSize={13} fontWeight={600} fill="var(--text)">Target text → shifted target inputs</text>
              <text x={545} y={72} textAnchor="middle" fontSize={12} fill="var(--text-2)">separate target token space {c.target_vocab_size} · positions reset at 0</text>
            </g>
            <g>
              <rect x={390} y={116} width={310} height={58} rx={7} fill="var(--surface)" stroke="var(--border-strong)" />
              <text x={545} y={138} textAnchor="middle" fontSize={13} fontWeight={600} fill="var(--text)">Causal target decoder × {c.dec_layers}</text>
              <text x={545} y={154} textAnchor="middle" fontSize={12} fill="var(--text-2)">causal self-attention · Q←decoder, K/V←source</text>
              <text x={545} y={168} textAnchor="middle" fontSize={12} fill="var(--text-3)">separate self-attn, cross-attn and MLP residual branches</text>
            </g>
            <g>
              <rect x={390} y={214} width={310} height={44} rx={7} fill="var(--accent-soft)" stroke="var(--accent)" />
              <text x={545} y={232} textAnchor="middle" fontSize={13} fontWeight={600} fill="var(--text)">Target output head → shifted labels</text>
              <text x={545} y={247} textAnchor="middle" fontSize={12} fill="var(--text-2)">{c.target_output_head} · target space {c.target_vocab_size}</text>
            </g>
            <line x1={545} y1={82} x2={545} y2={112} stroke="var(--text-3)" strokeWidth={1.5} markerEnd="url(#cross-ah)" />
            <line x1={545} y1={174} x2={545} y2={210} stroke="var(--text-3)" strokeWidth={1.5} markerEnd="url(#cross-ah)" />
            <line x1={336} y1={210} x2={386} y2={145} stroke="var(--accent)" strokeWidth={1.8} markerEnd="url(#cross-ah)" />
            <text x={340} y={282} fontSize={12} fill="var(--accent)">Blue arrow: the decoder reads the source memory (keys and values).</text>
          </>
        )}
        <g>
          <rect x={20} y={310} width={680} height={enc ? 78 : 114} rx={8} fill="var(--surface-2)" stroke="var(--border)" />
          <text x={34} y={332} fontSize={12.5} fontWeight={600} fill="var(--text)">Separate masks · positions · token spaces · caches</text>
          <text x={34} y={352} fontSize={12} fill="var(--text-2)">Source encoder: bidirectional attention, source pad + hidden-span masks, source position axis, source embedding/head.</text>
          {!enc && <text x={34} y={370} fontSize={12} fill="var(--text-2)">Target decoder: causal self-attention, target pad masks, target position axis, target embedding/head, shifted targets.</text>}
          {!enc && <text x={34} y={388} fontSize={12} fill="var(--text-2)">Cross-attention: Q [Tt] from decoder hidden state × K/V [Ts] from encoder memory — rectangular [Tt, Ts] pattern.</text>}
          <text x={34} y={enc ? 374 : 410} fontSize={12} fill="var(--text-3)">Model is {info?.model?.untrained ? "untrained (random weights): real math, not useful language" : "a local checkpoint"}. All attention/loss values computed in Python.</text>
        </g>
      </svg></div>
      <p className="muted small">{enc
        ? "Cache: the encoder's memory of the source text. Editing the source makes it out of date."
        : "Caches: the encoder's memory of the source, the keys and values cross-attention reads from it, and the decoder's own keys and values. Editing the source makes the first two out of date. Editing the start of the target makes the decoder's own out of date."}</p>
    </Card>
  );
}

function StateArchCard() {
  const info = useLab((s) => s.info);
  const a = info?.arch;
  const c = a?.state;
  if (!c?.enabled) return null;
  const ssmLayers: number[] = c.ssm_layers || [];
  const attnLayers: number[] = c.attention_layers || [];
  const mem = c.memory_comparison;
  return (
    <Card title="Selective state-space / hybrid architecture" hint={`derived from Python architecture · ${c.arch_mode}`}>
      <div className="scroll-x"><svg viewBox="0 0 720 396" role="img" aria-label="selective state-space architecture diagram" style={{ width: "100%", minWidth: 720, maxWidth: 760, display: "block" }}>
        <defs>
          <marker id="state-ah" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="var(--text-3)" /></marker>
        </defs>
        {[{ y: 54, title: "Text → tokens", sub: `vocab ${a.vocab} · causal LM` },
          { y: 132, title: `${c.ssm_layer_count} selective SSM layer(s) ${JSON.stringify(ssmLayers)}`, sub: `N=${c.state_dim} state/channel · d_in=${c.inner_size} · causal conv K=${c.conv_kernel}` },
          { y: 218, title: "Recurrent memory + conv buffer", sub: "fixed-size per SSM layer, independent of sequence length" }].map((b) => (
          <g key={b.title}>
            <rect x={20} y={b.y - 22} width={330} height={46} rx={7} fill="var(--surface)" stroke="var(--accent)" />
            <text x={185} y={b.y - 2} textAnchor="middle" fontSize={12.5} fontWeight={600} fill="var(--text)">{b.title}</text>
            <text x={185} y={b.y + 14} textAnchor="middle" fontSize={12} fill="var(--text-2)">{b.sub}</text>
          </g>
        ))}
        <line x1={185} y1={76} x2={185} y2={108} stroke="var(--text-3)" strokeWidth={1.5} markerEnd="url(#state-ah)" />
        <line x1={185} y1={154} x2={185} y2={194} stroke="var(--text-3)" strokeWidth={1.5} markerEnd="url(#state-ah)" />
        {c.attention_layer_count > 0 ? (
          <>
            <g>
              <rect x={390} y={116} width={310} height={58} rx={7} fill="var(--surface)" stroke="var(--border-strong)" />
              <text x={545} y={138} textAnchor="middle" fontSize={13} fontWeight={600} fill="var(--text)">Attention layers × {c.attention_layer_count} {JSON.stringify(attnLayers)}</text>
              <text x={545} y={154} textAnchor="middle" fontSize={12} fill="var(--text-2)">causal self-attention + gated MLP (hybrid stack)</text>
              <text x={545} y={168} textAnchor="middle" fontSize={12} fill="var(--text-3)">its KV cache grows; SSM memory does not</text>
            </g>
            <line x1={356} y1={132} x2={384} y2={132} stroke="var(--accent)" strokeWidth={1.8} markerEnd="url(#state-ah)" />
            <text x={545} y={202} textAnchor="middle" fontSize={12} fill="var(--text-2)">attention KV: {Number(mem?.kv?.bytes_per_token_fp32 || 0).toLocaleString()} B/token · cross-attention unavailable</text>
          </>
        ) : (
          <g>
            <rect x={390} y={116} width={310} height={58} rx={7} fill="var(--surface-2)" stroke="var(--border-strong)" strokeDasharray="5 4" />
            <text x={545} y={138} textAnchor="middle" fontSize={12.5} fontWeight={600} fill="var(--text-2)">No attention layers / no KV cache</text>
            <text x={545} y={154} textAnchor="middle" fontSize={12} fill="var(--text-3)">so no attention patterns or head ablation</text>
            <text x={545} y={168} textAnchor="middle" fontSize={12} fill="var(--text-3)">recurrent state + conv buffer are the only token memory</text>
          </g>
        )}
        {c.attention_layer_count > 0 && <line x1={355} y1={220} x2={545} y2={210} stroke="var(--text-3)" strokeWidth={1.2} strokeDasharray="4 3" />}
        <g>
          <rect x={390} y={36} width={310} height={46} rx={7} fill="var(--accent-soft)" stroke="var(--accent)" />
          <text x={545} y={56} textAnchor="middle" fontSize={13} fontWeight={600} fill="var(--text)">Final RMSNorm → output head</text>
          <text x={545} y={72} textAnchor="middle" fontSize={12} fill="var(--text-2)">tied embedding.T or separate lm_head · logits [B,T,V]</text>
        </g>
        <line x1={185} y1={242} x2={185} y2={292} stroke="var(--text-3)" strokeWidth={1.5} markerEnd="url(#state-ah)" />
        <g>
          <rect x={20} y={296} width={680} height={92} rx={8} fill="var(--surface-2)" stroke="var(--border)" />
          <text x={34} y={318} fontSize={12.5} fontWeight={600} fill="var(--text)">Exact recurrence per SSM layer (Python/PyTorch)</text>
          <text x={34} y={338} fontSize={12} fill="var(--text-2)">{`x=RMSNorm(h); [u,z]=x·W_in^T; c=causal_conv(u) with K-1 buffer; Δ=scale·clamp(softplus(c·W_Δ^T+b_Δ), ${c.dt_min}, ${c.dt_max})`}</text>
          <text x={34} y={356} fontSize={12} fill="var(--text-2)">{"B=c·W_B^T; C=c·W_C^T; A=-softplus(A_log)<0; Ā=exp(Δ·A); B̄=Δ·B; s_t=Ā⊙s_{t-1}+B̄⊙c"}</text>
          <text x={34} y={374} fontSize={12} fill="var(--text-2)">{"y=Σ C⊙s_t + D⊙c (skip); out=(y⊙silu(z))·W_out^T; h←h+out"}</text>
        </g>
      </svg></div>
      <p className="muted small">Memory: the state-space part takes {Number(mem?.recurrent?.bytes_total_fp32 || 0).toLocaleString()} bytes however long the text is (state {JSON.stringify(mem?.recurrent?.state_shape_per_layer)} and conv buffer {JSON.stringify(mem?.recurrent?.conv_buffer_shape_per_layer)} in each SSM layer).{" "}
        {c.attention_layer_count > 0 && `The KV cache of its attention layers takes ${Number(mem?.kv?.bytes_per_token_fp32 || 0).toLocaleString()} bytes more for every token. `}
        Attention tools this model can't use: {(c.unavailable_attention_tools ?? []).join(", ").replace(/_/g, " ") || "none"}. {info?.model?.untrained ? "It is untrained: the math is real, but what it writes is not language." : "It was loaded from a local checkpoint."}</p>
    </Card>
  );
}

function Numbers() {
  const info = useLab((s) => s.info);
  if (!info || !info.arch) return null;
  const a = info.arch;
  const p = a.params;
  const cross = !!a.cross?.enabled;
  const state = !!a.state?.enabled;
  // Layers of different kinds (dense next to routed experts) differ in size, so say when it is a mean.
  const each = p.layers_equal === false ? "average per layer" : "per layer";
  const experts = !!a.moe?.enabled;
  const rows: [string, number][] = state ? [
    ["Embedding table", p.embedding],
    ["Output head (separate if untied)", p.unembedding],
    ["Selective SSM layers (in_proj/conv/dt/B/C/A_log/D/out_proj)", p.recurrent_params],
    ["Attention + MLP layers", p.attention_params],
    ["Final norm", p.final_norm],
    ["Total", p.total],
  ] : cross ? [
    ["Source embedding table", p.source_embedding],
    ["Encoder source output head", p.source_output_head],
    ["Target embedding table (separate space)", p.target_embedding],
    ["Decoder target output head (separate space)", p.target_output_head],
    ["Encoder bidirectional attention", p.encoder_attention],
    ["Decoder causal self-attention", p.decoder_self_attention],
    ["Cross-attention K/V/O projections", p.decoder_cross_attention],
    ["MLP (encoder + decoder)", p.mlp],
    ["All layers", p.all_layers],
    ["Total", p.total],
  ] : [
    [a.tied_embeddings === false ? "Embedding table" : "Embedding table (shared with output)", p.embedding],
    ...(p.position_embedding ? [["Learned position table", p.position_embedding] as [string, number]] : []),
    [`Attention, ${each}`, p.attention_per_layer],
    [`MLP${a.moe?.enabled ? " and experts" : ""}, ${each}`, p.mlp_per_layer],
    [`Norms, ${each}`, p.norms_per_layer],
    [a.n_layers === 1 ? "The 1 layer" : `All ${a.n_layers} layers`, p.all_layers],
    ["Final norm", p.final_norm],
    ...(p.unembedding ? [["Output table (separate)", p.unembedding] as [string, number]] : []),
    ["Total", p.total],
  ];
  return (
    <Card title="The model in numbers" info="parameter" hint={`${modelDisplayName(info) ?? info.model?.model_id ?? "active model"} · model rev ${info.model_revision ?? info.model?.model_revision ?? "?"} · fp32 compute${info.model?.untrained ? " · untrained" : ""}`}>
      <div className="grid3">
        <Stat label="parameters" info="parameter" value={big(p.total)} />
        <Stat label="layers × heads" info="layer" value={cross ? `${a.n_encoder_layers ?? 0}E + ${a.n_decoder_layers ?? 0}D × ${a.n_heads}` : state ? `${a.n_layers}L · ${a.state.ssm_layer_count} SSM + ${a.state.attention_layer_count} attn × ${a.n_heads}` : `${a.n_layers} × ${a.n_heads}`} sub={state ? `SSM layers ${JSON.stringify(a.state.ssm_layers)} · attention ${JSON.stringify(a.state.attention_layers)}` : a.n_kv_heads === a.n_heads ? "ordinary multi-head (MHA)" : `${a.n_kv_heads} key/value heads (GQA)`} />
        <Stat label="width" info="dimensions" value={a.d_model} sub={`head size ${a.d_head}, MLP ${a.d_ff}`} />
        <Stat label={experts ? "compute per token, at most" : "compute per token, estimated"} value={`${a.flops_per_token >= 1e6 ? (a.flops_per_token / 1e6).toFixed(1) : (a.flops_per_token / 1e6).toPrecision(2)} MFLOP`} sub={cross ? "encoder + decoder + cross projections" : state ? "recurrent + optional attention projections" : experts ? `2 per weight, counting all ${a.moe.num_experts} experts; only ${a.moe.top_k} run for each token` : "2 per weight used; attention over earlier tokens adds more"} />
        <Stat label="KV cache per token" info="kv_cache" value={state ? bytes(a.kv_bytes_per_token_fp32) : bytes(a.kv_bytes_per_token_fp32)} sub={cross ? `separate: source ${bytes(a.kv_breakdown?.encoder_self_bytes ?? 0)} · cross ${bytes(a.kv_breakdown?.cross_source_kv_bytes ?? 0)} · target ${bytes(a.kv_breakdown?.decoder_self_bytes ?? 0)}` : state ? `attention layers only ${JSON.stringify(a.state.attention_layers)}; recurrent memory ${bytes(a.kv_breakdown?.recurrent_bytes_fp32 ?? 0)} fixed & distinct` : (a.n_kv_heads === a.n_heads ? "ordinary MHA (no GQA sharing)" : `would be ${bytes(a.kv_bytes_per_token_if_mha)} without GQA`)} />
        <Stat
          label="trained context"
          info={a.position_scheme === "learned_absolute_table" ? undefined : "rope"}
          value={big(a.max_position_embeddings)}
          sub={a.position_scheme === "learned_absolute_table" ? `learned position table · ${a.position_table_rows ?? a.max_position_embeddings} rows (no RoPE)` : `RoPE base ${a.rope_theta}${cross ? " · separate source/target axes" : ""}`}
        />
      </div>
      <div className="scroll-x"><table className="t">
        <thead><tr><th>Where the parameters live</th><th style={{ textAlign: "right" }}>count</th><th style={{ textAlign: "right" }}>share</th></tr></thead>
        <tbody>
          {rows.map(([k, v]) => (
            <tr key={k}><td>{k}</td><td className="num" style={{ textAlign: "right" }}>{Number(v).toLocaleString(undefined, { maximumFractionDigits: 1 })}</td><td className="num" style={{ textAlign: "right" }}>{((Number(v) / p.total) * 100).toFixed(1)}%</td></tr>
          ))}
        </tbody>
      </table></div>
    </Card>
  );
}

function Skyline() {
  const state = useLab((s) => s.state);
  const { selPos, selLayer, select, theme } = useLab();
  const [metric, setMetric] = useState<"resid" | "attn" | "mlp">("resid");
  const { data, loading } = useApi<any>(state?.tokens.length ? "/norms" : null);
  const arr = useMemo(() => decode(data?.[metric]), [data, metric]);
  const metricLabel = metric === "resid" ? "residual size" : metric === "attn" ? "attention writes" : "MLP writes";
  return (
    <Card title="The forward pass in 3D" info="norm" hint="every column is one token at one layer"
      actions={<Seg value={metric} onChange={setMetric} label="Metric" info="residual_stream" options={[{ v: "resid", l: "residual size" }, { v: "attn", l: "attention writes" }, { v: "mlp", l: "MLP writes" }]} />}>
      <p className="muted small">
        Tokens run left to right, layers run front to back. Height is the vector's size (log scale) after that layer. Drag to orbit, scroll to zoom, click a column to select that token and layer everywhere in the lab.
        The first token usually towers over the rest: models park huge values there and use it as an attention sink <Info term="attention_sink" />.
      </p>
      {arr ? (
        <Suspense fallback={<Skeleton kind="three" />}>
          <Skyline3D
            values={arr.data}
            L={arr.shape[0]}
            T={arr.shape[1]}
            selPos={selPos}
            selLayer={selLayer}
            theme={theme}
            onPick={(l, t) => select({ selLayer: l, selPos: t })}
            onClearSelection={() => select({ selPos: null })}
            scope={data?.scope}
            currentRevision={state?.revision}
            tokenUids={data?.token_uids ?? state?.tokens.map((t) => t.uid)}
            tokenTexts={state?.tokens.map((t) => t.text)}
            metricLabel={metricLabel}
            labels={data?.labels}
            hud={data ? `full pass ${fmt(data.ms, 0)} ms` : undefined}
            height={340}
          />
        </Suspense>
      ) : (
        <div style={{ padding: 20 }}><Loading on={loading} kind="three" /></div>
      )}
    </Card>
  );
}

type Stop = { tab: TabId; name: string; what: string };

/** One pressable place on the map. */
function MapStop({ s }: { s: Stop }) {
  const setTab = useLab((x) => x.setTab);
  return (
    <button type="button" className="ov-stop" onClick={() => setTab(s.tab)}>
      <strong>{s.name}</strong><span>{s.what}</span>
    </button>
  );
}

/** First-screen picture: the way the reader's own text takes through the model. */
function MapPicture() {
  const state = useLab((s) => s.state);
  const m = useModelShape();
  const n = state?.tokens.length ?? 0;
  const { data, loading } = useApi<any>(n ? "/peek" : null);
  const top = data?.stages?.[0]?.top?.[0];
  // Layers can be skipped or repeated in Surgery, so count what runs, not what is stored.
  const runs: number | null = state?.knobs?.layer_order?.length ?? m.layers;
  const custom = !!state?.knobs?.graph;
  const experts = m.expertLayers.length > 0;
  return (
    <figure className="ov-map" data-testid="overview-map">
      <ol>
        <li><MapStop s={{ tab: "tokens", name: "Tokens", what: n ? `Your text is cut into ${n.toLocaleString()} ${n === 1 ? "token" : "tokens"}.` : "Your text is cut into small parts." }} /></li>
        <li><MapStop s={{ tab: "embeddings", name: "Embeddings", what: `Each token becomes a list of ${some(m.width, "numbers")}.` }} /></li>
        <li className="ov-layers">
          <span className="ov-layers-name">{custom ? "Your own order of layers" : runs === null ? "Layer after layer" : runs === 1 ? "1 layer" : `${runs} layers, one after another`}</span>
          <MapStop s={{ tab: "attention", name: "Attention", what: "Each token looks back at earlier ones." }} />
          <MapStop s={{ tab: "mlp", name: "MLP", what: experts ? "Each token is worked on alone, in some layers by a few experts." : "Each token is worked on alone." }} />
        </li>
        <li><MapStop s={{ tab: "residual", name: "Scores", what: `${m.vocab === null ? "Every token it knows" : `All ${m.vocab.toLocaleString()} tokens it knows`} get a score.` }} /></li>
        <li>
          <button type="button" className="ov-stop" onClick={() => useLab.getState().setTab("sampling")}>
            <strong>Sampling</strong>
            <span>One token is picked.{top ? <> Likeliest now: <b className="chip-tok">{vis(top.text)}</b> {pct(top.p, 0)}</> : loading && " Looking up the likeliest…"}</span>
          </button>
        </li>
      </ol>
      <figcaption className="faint">The picked token joins your text, and it all runs again. Press a part to look inside it.</figcaption>
    </figure>
  );
}

/** The same map for models that are not one stack of attention layers. Their one page is the workbench below. */
function OtherMap() {
  const a = useLab((s) => s.info)?.arch;
  const c = a?.cross, s = a?.state;
  const layers = (n: number) => `${n} ${n === 1 ? "layer" : "layers"}`;
  const stops: [string, string][] = c?.enabled ? [
    ["Source text", "It is cut into tokens."],
    ["Encoder", `${layers(c.enc_layers)}. Each token looks at the whole text, before it and after it.`],
    ...(c.arch_mode === "encoder" ? [["Output", "It guesses the tokens that were hidden in the text."]] as [string, string][] : [
      ["Decoder", `${layers(c.dec_layers)}. It looks back at what it wrote, and at the source text (cross-attention).`],
      ["Output", "It picks the next token of the target text."],
    ] as [string, string][]),
  ] : [
    ["Your text", "It is cut into tokens."],
    ["State-space layers", `${layers(s?.ssm_layer_count ?? 0)}. Each keeps a memory of fixed size and updates it token by token.`],
    ...(s?.attention_layer_count ? [["Attention layers", `${layers(s.attention_layer_count)}. Each token looks back at earlier ones.`]] as [string, string][] : []),
    ["Output", `All ${Number(a?.vocab ?? 0).toLocaleString()} tokens it knows get a score.`],
  ];
  return (
    <figure className="ov-map" data-testid="overview-map">
      <ol>{stops.map(([name, what]) => <li key={name}><div className="ov-stop"><strong>{name}</strong><span>{what}</span></div></li>)}</ol>
    </figure>
  );
}

export function Overview() {
  const wait = useLessonWait();
  const state = useLab((s) => s.state);
  const info = useLab((s) => s.info);
  const setTab = useLab((s) => s.setTab);
  const { special } = useModelShape();
  const cross = !!info?.arch?.cross?.enabled;
  const bench = useRef<HTMLDivElement>(null);
  const toBench = () => { bench.current?.scrollIntoView({ block: "start", behavior: "instant" }); focusOn(bench.current?.querySelector<HTMLElement>("h2, h3") ?? null); };
  return (
    <Page
      tab="overview"
      sentence="This is the whole model on one map, from your text to its next token."
      picture={(
        <>
          {info?.model?.untrained && (
            <div className="dbg-alert dbg-alert-warn" role="status" data-testid="overview-untrained-label">
              <strong>Untrained model</strong>
              <span>Its numbers are random, so what it writes is not language yet. The calculations are real.</span>
            </div>
          )}
          {special ? <OtherMap /> : <MapPicture />}
        </>
      )}
      next={(
        <>
          {special
            ? <button type="button" className="btn primary" data-testid="overview-next" onClick={toBench}>Run this model</button>
            : <button type="button" className="btn primary" data-testid="overview-next" onClick={() => setTab("tokens")}>Open the first part: Tokens</button>}
          <button type="button" className="btn ghost" disabled={wait !== null} onClick={() => void openLesson(0)}>Start the guided tour</button>
        </>
      )}
    >
      {special && <div ref={bench} className="col" data-testid="overview-workbench">{cross ? <CrossWorkbench /> : <StateWorkbench />}</div>}
      <Fold id="overview-map" hint="architecture: every block, with its sizes">
        {info?.model?.untrained && <p className="faint">This checkpoint was built from scratch with random seeded initialization by the model builder. It has not been trained; predictions and generated text are not useful language yet, while all forward/debug/edit calculations are real.</p>}
        <p className="faint">Think of a cutaway drawing of an engine. Press a block to look inside that part or change it.</p>
        {cross ? <CrossArchCard /> : info?.arch?.state?.enabled ? <StateArchCard /> : <ArchCard />}
      </Fold>
      <Fold id="overview-next" hint="a few first experiments">
        {info?.arch?.state?.enabled ? (
          <ol className="muted" style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 6 }}>
            <li>Use the <b>Recurrent state-space workbench</b> on this page to run real Python forward passes.</li>
            <li>Inspect per-channel state × time × layer, the exact recurrence, and one single update (prev state, A_bar, B/C, gate, skip).</li>
            <li>Edit decay scale or a recurrent state cell, apply or compare against baseline, and reset edits.</li>
            <li>Compare fixed recurrent memory with attention KV growth; attention tools are marked unavailable for pure SSM.</li>
            <li>Check sequential ↔ chunked parity with gradients, reset independence, branch isolation and hand fixture.</li>
            <li>Step, replay, compute gradients and save snapshots, all from the same workbench.</li>
          </ol>
        ) : info?.arch?.cross?.enabled ? (
          <ol className="muted" style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 6 }}>
            <li>Use the <b>Encoder / cross-attention workbench</b> on this page to run real Python forward passes.</li>
            <li>Inspect encoder memory, bidirectional self-attention and (encoder-decoder) causal target self-attention + rectangular cross-attention.</li>
            <li>Mask a source span, select a target query, interact with the 3D cross-attention graph, and compare baseline with intervention.</li>
            <li>Change the loss selector / positions to see a masked loss use only selected positions.</li>
            <li>Step real Python operations manually, or check cached target parity and source invalidation.</li>
            {info.arch.cross.arch_mode === "encoder"
              ? <li><b>Encoder-only:</b> generation, teacher forcing, target cache parity and cross-attention actions are disabled.</li>
              : <li><b>Encoder-decoder:</b> greedily generate one or more target tokens manually (no autoplay).</li>}
          </ol>
        ) : (
          <ol className="muted" style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 6 }}>
            <li>Press <b>Step</b> under “Your text” a few times, then open <b>Sampling</b> to see how each token was chosen.</li>
            <li>Click a token, open <b>Residual → logit lens</b>, and watch the prediction form layer by layer.</li>
            <li>Open <b>Attention</b>, find a head that looks at the previous token, and ablate it.</li>
            <li>Build a steering vector in <b>Residual</b> and generate again.</li>
            <li>Set the KV cache policy to <b>keep stale</b>, delete a token, and see the model still remember it.</li>
            <li>Open <b>Learn</b> for every concept in one place.</li>
          </ol>
        )}
      </Fold>
      <Fold id="overview-numbers" hint="layers, sizes, cost, and where the parameters live">
        <Numbers />
      </Fold>
      <Fold id="choose-model" hint="load, swap or unload a model, and what each one supports">
        <ModelPicker />
      </Fold>
      <Fold id="compare-models" hint="the same text through two models">
        <CompareWorkbench />
      </Fold>
      {!special && (
        <Fold id="overview-3d" hint="how large each token’s numbers get, layer by layer">
          {state?.tokens.length ? <Skyline /> : <NoPrompt />}
        </Fold>
      )}
      {!special && (
        <Fold id="overview-long" hint="rotary variant and long context">
          <ContextWorkbench compact />
        </Fold>
      )}
      <Fold id="overview-saved" hint="private files and records">
        <WorkspaceCard />
      </Fold>
    </Page>
  );
}
