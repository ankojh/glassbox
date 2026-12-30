import { createPortal } from "react-dom";
import React, { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { fmt } from "../../lib/color";
import { useLab } from "../../store";
import { layerName, timeOf } from "../layerOrder";
import { useJourney, type Journey } from "../journey/data";
import { AddStreamPage } from "./AddStreamPage";
import { AllLayersPage } from "./AllLayersPage";
import { LayerPage } from "./LayerPage";
import { AttentionPage } from "./AttentionPage";
import { handsOnOther, mostlyFrom, numberWord, topLook, topScore, type AttnPageProps } from "./attnShared";
import { AzPage } from "./AzPage";
import { HeadsPage } from "./HeadsPage";
import { MapPage } from "./MapPage";
import { MaskPage } from "./MaskPage";
import { OutputPage } from "./OutputPage";
import { PositionPage } from "./PositionPage";
import { QkvPage } from "./QkvPage";
import { ScoresPage } from "./ScoresPage";
import { SoftmaxPage } from "./SoftmaxPage";
import { SumPage } from "./SumPage";
import { GatePage } from "./GatePage";
import { MlpPage } from "./MlpPage";
import { NarrowPage } from "./NarrowPage";
import { NeuronsPage } from "./NeuronsPage";
import { WidenPage } from "./WidenPage";
import { EmbeddingPage } from "./EmbeddingPage";
import { IdsPage } from "./IdsPage";
import { OpenTurnPage } from "./OpenTurnPage";
import { PromptPage } from "./PromptPage";
import { TemplatePage } from "./TemplatePage";
import { TextPage } from "./TextPage";
import { TokenizerPage } from "./TokenizerPage";
import { OtherMlp, curveOf, useMlp } from "./mlpShared";
import { answerOf, percent } from "./moments";
import { CachePage } from "./CachePage";
import { ChancesPage } from "./ChancesPage";
import { DrawPage } from "./DrawPage";
import { FinalNormPage } from "./FinalNormPage";
import { LoopPage } from "./LoopPage";
import { NextPage } from "./NextPage";
import { SamplingPage } from "./SamplingPage";
import { StoppingPage } from "./StoppingPage";
import { UnembeddingPage } from "./UnembeddingPage";
import { cacheWarning } from "../journey/steps";
import { endState, stopTokens } from "./out";
import type { FlowActs, OutPageProps } from "./outShared";
import { ModelFacts } from "./ModelFacts";
import { NormPage } from "./NormPage";
import {
  nextPart,
  partById,
  partLabel,
  prevPart,
  siblingInfo,
  trailOf,
  type PartId,
  isLayerScoped,
} from "./parts";
import { quotedWord, namedWord } from "./partShared";
import { StreamPage } from "./StreamPage";
import { TransformerMap } from "./TransformerMap";
import type { WeightsSummary } from "./weights";

export type ReturnTour = {
  id: string;
  title: string;
  at: number;
  total: number;
};

/** The nine steps inside attention, each with its own page. */
const ATTENTION_STEPS = {
  qkv: QkvPage, position: PositionPage, scores: ScoresPage, mask: MaskPage, softmax: SoftmaxPage,
  sum: SumPage, heads: HeadsPage, map: MapPage, output: OutputPage,
} as const;
function AttentionStep({ partId, ...rest }: { partId: keyof typeof ATTENTION_STEPS } & AttnPageProps) {
  const Page = ATTENTION_STEPS[partId];
  return <Page {...rest} />;
}

/** The MLP and its four steps. A layer built another way gets one short page instead. */
const MLP_STEPS = { widen: WidenPage, gate: GatePage, neurons: NeuronsPage, narrow: NarrowPage } as const;
function MlpStep({ partId, stations, ...rest }: { partId: keyof typeof MLP_STEPS | "mlp"; stations: Record<string, () => React.ReactNode> } & AttnPageProps) {
  const { other } = useMlp();
  if (other) return <OtherMlp />;
  if (partId === "mlp") return <MlpPage {...rest} stations={stations} />;
  const Page = MLP_STEPS[partId];
  return <Page {...rest} />;
}

/** From your text to the first list of numbers. */
const WAY_IN = {
  text: TextPage, prompt: PromptPage, template: TemplatePage, openturn: OpenTurnPage,
  tokenizer: TokenizerPage, ids: IdsPage, embedding: EmbeddingPage,
} as const;
function WayInStep({ partId, ...rest }: { partId: keyof typeof WAY_IN; stations: Record<string, () => React.ReactNode> } & AttnPageProps) {
  const Page = WAY_IN[partId];
  return <Page {...rest} />;
}

/** From the last layer to the next word. */
const WAY_OUT = {
  finalnorm: FinalNormPage, unembedding: UnembeddingPage, probabilities: ChancesPage, sampling: SamplingPage, draw: DrawPage,
  next: NextPage, loop: LoopPage, cache: CachePage, stopping: StoppingPage,
} as const;
function WayOutStep({ partId, ...rest }: { partId: keyof typeof WAY_OUT } & OutPageProps) {
  const Page = WAY_OUT[partId];
  return <Page {...rest} />;
}

/** Dynamic headline for each inside screen: "[Real name.] [One clear everyday sentence.]" */
function headlineFor(
  partId: PartId,
  j: Journey,
  info: any,
  weights: WeightsSummary | null,
): [string, string] {
  const part = partById[partId];
  const layerNum = j.flow.layers[j.slot + 1]?.layer ?? j.slot;
  const d = j.inside;

  if (partId === "transformer") {
    return ["The transformer.", part.line];
  }
  if (partId === "model") {
    const name = info?.model?.name ?? info?.arch?.name ?? "This model";
    return [
      `${name}.`,
      weights
        ? `${weights.total.toLocaleString()} learned numbers in a decoder-only transformer.`
        : "A decoder-only transformer, by the numbers.",
    ];
  }
  const activeD = d && d.slot === j.slot ? d : null;
  if (partId === "layer") {
    return [`Layer ${layerName(j.flow.layers, j.slot)}.`, "Look around, then think. Both results are added on."];
  }
  if (partId === "norm1") {
    const n = activeD?.norm1;
    if (n && !n.enabled) {
      return ["Norm.", `Switched off in layer ${layerNum}, so the numbers enter attention unchanged.`];
    }
    return ["Norm.", "Evens out the numbers before attention reads them."];
  }
  if (partId === "norm2") {
    const n = activeD?.mlp.norm;
    if (n && !n.enabled) {
      return ["Norm.", `Switched off in layer ${layerNum}, so the numbers enter the MLP unchanged.`];
    }
    return ["Norm.", "Evens out the numbers before the MLP reads them."];
  }
  if (partId === "add1") {
    if (activeD) {
      const a = activeD.stream.attn.norm;
      return [
        "Add to the stream.",
        a === 0
          ? `Attention is switched off in layer\u00a0${layerNum}, so it adds +\u00a00.0.`
          : `Layer\u00a0${layerNum}’s attention adds ${fmt(a, 1)} onto ${fmt(activeD.stream.pre.norm, 1)}, giving ${fmt(activeD.stream.mid.norm, 1)}.`,
      ];
    }
    return ["Add to the stream.", part.line];
  }
  if (partId === "add2") {
    if (activeD) {
      const m = activeD.stream.mlp.norm;
      return [
        "Add to the stream.",
        m === 0
          ? `The MLP is switched off in layer\u00a0${layerNum}, so it adds +\u00a00.0.`
          : `Layer\u00a0${layerNum}’s MLP adds ${fmt(m, 1)} onto ${fmt(activeD.stream.mid.norm, 1)}, giving ${fmt(activeD.stream.post.norm, 1)}.`,
      ];
    }
    return ["Add to the stream.", part.line];
  }
  if (partId === "stream") {
    return [
      "Residual stream.",
      "Every token carries a list of numbers that each layer adds to.",
    ];
  }
  if (partId === "layers") {
    return [
      "All layers.",
      "A guess takes shape, layer by layer.",
    ];
  }
  if (partId === "attention") return ["Attention.", "Each token looks back at itself and earlier tokens and takes what it needs."];
  if (partId === "qkv") return ["Query, key, value.", "Each token asks a question, wears a label and makes an offer."];
  if (partId === "position") {
    if (info?.arch?.supports_rope === false) {
      return ["Position.", "This model adds a learned position list at the start instead of turning queries and keys here."];
    }
    return ["Position.", activeD && !activeD.rope.enabled ? "This layer does not turn its lists by place." : "Each token is turned by its place, so order counts."];
  }
  if (partId === "scores") {
    const best = activeD ? topScore(activeD.query.keys) : undefined;
    return ["Scores.", best ? `${namedWord(best.text)} fits best with what the last token is looking for.` : "How well does each token fit the question?"];
  }
  if (partId === "mask") {
    return ["Causal mask.", activeD && !activeD.mask.causal && !activeD.mask.window ? "Switched off here, so tokens can look ahead." : "No token may look ahead."];
  }
  if (partId === "softmax") {
    const best = activeD ? topLook(activeD.query.keys) : undefined;
    return ["Softmax.", best ? `Scores become shares, and ${namedWord(best.text)} takes ${percent(best.w)}.` : "Scores become shares of attention."];
  }
  if (partId === "sum") {
    const most = activeD ? mostlyFrom(activeD.query.keys) : undefined;
    if (activeD && handsOnOther(activeD)) return ["Weighted sum.", `Your edit changes what head\u00a0${activeD.head} hands on.`];
    return ["Weighted sum.", most ? `What the last token takes home is mostly ${namedWord(most.text)}.` : "The last token takes a little of every token it looked at."];
  }
  if (partId === "heads") {
    const n = Number(activeD?.dims.heads ?? info?.arch?.n_heads ?? 0);
    return ["Heads.", n === 1 ? "One search over the same tokens." : `${n ? numberWord(n) : "Several"} searches at once, each with its own eye.`];
  }
  if (partId === "map") return ["Attention map.", "Who looks at whom, for every token."];
  if (partId === "output") {
    const n = Number(activeD?.dims.heads ?? info?.arch?.n_heads ?? 0);
    return ["Output.", n === 1 ? "One finding becomes the update." : `${n ? numberWord(n) : "Several"} findings become one update.`];
  }
  if (partId === "mlp") return ["MLP.", "A small network works on each token alone."];
  if (partId === "widen" || partId === "gate" || partId === "neurons" || partId === "narrow") {
    const m = activeD?.mlp;
    if (m?.kind === "other") return [`${part.name}.`, "This layer does it in a way of its own."];
    if (partId === "widen") return ["Widen.", "The token’s list is opened out, to check it for many patterns at once."];
    if (partId === "gate") {
      if (m?.kind === "plain" || (!m && info?.arch?.supports_gate === false)) {
        const act = m?.activation ?? String(info?.arch?.activation ?? "");
        return [`Activation (${curveOf(act).name}).`, "A curve lets good fits through and holds the rest back."];
      }
      const kind = m ? curveOf(m.activation ?? "").gated : "";
      return [`Gate${kind ? ` (${kind})` : ""}.`, "Each neuron opens a lot, a little, or not at all."];
    }
    if (partId === "neurons") return ["Neurons.", m?.busy != null && m.width ? `${m.busy.toLocaleString()} of ${m.width.toLocaleString()} respond to the last token.` : "Who responds to the last token?"];
    return ["Narrow.", `Every neuron adds its part, and the list folds back to ${j.dim.toLocaleString()}.`];
  }
  if (partId === "text") return ["Your text.", "All the model ever gets is one long text."];
  if (partId === "prompt") return ["Prompt.", "Everything starts with the words you write."];
  if (partId === "template") return ["Chat template.", j.turns ? "Markers tell the model who is speaking." : part.line];
  if (partId === "openturn") {
    const last = j.turns?.[j.turns.length - 1];
    return ["Open turn.", !last ? "There is none here: the model just carries on." : last.closed ? "The model has ended its turn." : "The last turn is left unfinished, for the model to fill."];
  }
  if (partId === "tokenizer") return ["Tokenizer.", "Your text is cut into tokens: words, parts of words and punctuation."];
  if (partId === "ids") return ["Token IDs.", "Every token is swapped for its number."];
  if (partId === "embedding") return ["Embedding.", "Every number is swapped for a list that carries its meaning."];
  if (partId === "finalnorm") return ["Final norm.", "Only the last token’s list goes on, levelled one last time."];
  if (partId === "unembedding") return ["Unembedding.", `${stopTokens(j.flow).some((e) => e.id === j.flow.top[0].id) ? "The end marker" : quotedWord(j.flow.top[0].text)} fits the finished list better than any other token.`];
  if (partId === "probabilities") {
    const top = j.flow.top[0];
    return ["Softmax.", `Every token gets a chance to be next, and ${stopTokens(j.flow).some((e) => e.id === top.id) ? "the end marker" : quotedWord(top.text)} leads with ${percent(top.p)}.`];
  }
  const ans = answerOf(j), over = endState(j);
  if (partId === "sampling") {
    const n = j.preview.alive;
    if (j.preview.greedy) return ["Sampling.", "Greedy mode takes the favourite, every time."];
    return ["Sampling.", n === 1 ? "The settings drop every token but one." : n < j.vocab ? `The settings leave ${n.toLocaleString()} tokens to choose from.` : "The settings leave every token in the running."];
  }
  if (partId === "draw") {
    if (!ans) return ["The draw.", part.line];
    if (ans.ends) return ["The draw.", "It picks the end marker, so the reply is about to end."];
    if (j.preview.greedy) return ["The draw.", `It is switched off, so ${quotedWord(ans.text)} wins by itself.`];
    if (j.preview.approximate) return ["The draw.", "A random point picks the token."];
    return ["The draw.", `A random point picks ${quotedWord(ans.text)}.`];
  }
  if (partId === "next") {
    if (over === "closed") return ["Next token.", "There is none: the reply is finished."];
    if (over === "about") return ["Next token.", "It is the end marker, so the reply is about to end."];
    if (j.full !== null) return ["Next token.", "There is no place left for one."];
    return ["Next token.", ans ? `${quotedWord(ans.text)} joins the text, for good.` : part.line];
  }
  if (partId === "loop") return ["The loop.", over === "closed" ? "The reply is finished, so it stops here." : "Round and round, one token at a time."];
  if (partId === "cache") return ["KV cache.", cacheWarning(j) ? "The keys and values of earlier tokens are kept, but here they may not be enough." : "The keys and values of earlier tokens are kept, so only the new one is worked out."];
  if (partId === "stopping") return ["Stopping.", over === "closed" ? "The reply is finished."
    : j.flow.run_end?.reason === "stop string" ? "The model wrote your stop phrase, so it stopped."
    : j.flow.run_end?.reason === "stopped" ? "You pressed Stop, so it stopped."
    : "A reply ends when the model picks its end marker."];
  return [`${part.name}.`, part.line];
}

/** How far down the reader was on each page they left. */
const placeOf = new Map<string, number>();
/** Called just before the open page is left, while its height is still its own. */
export function rememberPlace() {
  const root = document.querySelector<HTMLElement>(".fi-root"), main = root?.closest<HTMLElement>(".main");
  if (root?.dataset.partView && main) placeOf.set(root.dataset.partView, main.scrollTop);
}

/** Full inside-the-transformer view: breadcrumb, focused headline, stacked sheet, footer navigation. */
export function InsideView({
  partId,
  azOpen = false,
  targetSection = null,
  returning = false,
  onClearSection,
  onOpen,
  onOpenAz,
  onBackOut,
  onHome,
  returnStep,
  returnTour,
  onReturnToTour,
  weights,
  weightsLoading,
  promptText,
  stations,
  acts,
}: {
  partId: PartId;
  azOpen?: boolean;
  targetSection?: string | null;
  /** This page was reached with the browser’s Back or Forward button, not by opening a part. */
  returning?: boolean;
  onClearSection?: () => void;
  onOpen: (id: PartId, section?: string) => void;
  onOpenAz: () => void;
  onBackOut: () => void;
  /** Back to the start of the page: the glass with the reader’s words. */
  onHome: () => void;
  returnStep?: string;
  returnTour?: ReturnTour | null;
  onReturnToTour?: () => void;
  weights: WeightsSummary | null;
  weightsLoading: boolean;
  promptText: string;
  stations: Record<string, () => React.ReactNode>;
  acts: FlowActs;
}) {
  const j = useJourney();
  const info = useLab((s) => s.info);
  const headRef = useRef<HTMLHeadingElement>(null);
  const sheetRef = useRef<HTMLDivElement>(null);
  const crumbRef = useRef<HTMLElement>(null);

  const part = partById[partId];
  const layerNum = j.flow.layers[j.slot + 1]?.layer ?? j.slot;
  const layerTag = layerName(j.flow.layers, j.slot);
  const trail = useMemo(() => trailOf(partId), [partId]);
  const prev = azOpen ? "transformer" : prevPart(partId);
  const next = azOpen ? null : nextPart(partId);
  const sib = azOpen ? null : siblingInfo(partId);
  const [title, line] = azOpen
    ? ["A to Z.", "Every part and term in the transformer, in plain words."]
    : headlineFor(partId, j, info, weights);
  // A name such as “part of a character” can come first, and a sentence starts with a capital.
  const subtitle = line.charAt(0).toUpperCase() + line.slice(1);

  // Where the path is wider than a phone, show its end: that is where the reader is.
  useEffect(() => {
    if (crumbRef.current) crumbRef.current.scrollLeft = crumbRef.current.scrollWidth;
  }, [partId, azOpen, layerTag]);

  // Only opening another part moves the page: to its top, with the focus on its headline. Nothing that happens
  // while a part is open may do that, whether a request ends, numbers arrive or a setting on the page changes.
  const view = azOpen ? "a-z" : partId;
  const cameBack = useRef(returning);
  cameBack.current = returning;
  useLayoutEffect(() => {
    const main = headRef.current?.closest<HTMLElement>(".main") ?? null;
    headRef.current?.focus({ preventScroll: true });
    const go = (y: number) => { if (main) main.scrollTop = y; };
    window.scrollTo(0, 0);
    // The browser's Back button leads to where the reader was. The page can still be growing, so try again for a moment.
    const goal = cameBack.current ? placeOf.get(view) ?? 0 : 0;
    go(goal);
    let tries = goal > 0 ? 60 : 0, frame = 0;
    const settle = () => {
      if (!main || tries-- <= 0 || Math.abs(main.scrollTop - goal) < 1) { tries = 0; return; }
      go(goal);
      frame = window.requestAnimationFrame(settle);
    };
    if (goal > 0) frame = window.requestAnimationFrame(settle);
    const stop = () => { tries = 0; };
    main?.addEventListener("wheel", stop, { passive: true });
    main?.addEventListener("touchstart", stop, { passive: true });
    return () => {
      window.cancelAnimationFrame(frame);
      main?.removeEventListener("wheel", stop);
      main?.removeEventListener("touchstart", stop);
    };
  }, [view]);

  // While another layer is on its way the sheet keeps its height, so nothing below or around it jumps.
  const empty = !azOpen && isLayerScoped(partId) && j.inside === null;
  const tall = useRef(0), isEmpty = useRef(empty);
  isEmpty.current = empty;
  useEffect(() => { tall.current = isEmpty.current ? 0 : sheetRef.current?.offsetHeight ?? 0; }, [partId, azOpen]);
  useEffect(() => {
    const el = sheetRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => { if (!isEmpty.current) tall.current = el.offsetHeight; });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // A term in the glossary can ask for one section of a page. It is opened once, as soon as it is there.
  const cleared = useRef(onClearSection);
  cleared.current = onClearSection;
  const hasDetails = Boolean(j.inside);
  useEffect(() => {
    if (azOpen || !targetSection || !sheetRef.current) return;
    const needle = targetSection.toLowerCase();
    const all = Array.from(sheetRef.current.querySelectorAll<HTMLDetailsElement>("details"));
    const name = (d: HTMLDetailsElement) => (d.querySelector("summary")?.textContent ?? "").trim().toLowerCase();
    const match = all.find((d) => name(d) === needle) ?? all.find((d) => name(d).startsWith(needle)) ?? all.find((d) => name(d).includes(needle));
    if (match) {
      match.open = true;
      window.requestAnimationFrame(() => match.scrollIntoView({ block: "start", behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth" }));
    }
    if (match || hasDetails) cleared.current?.();
  }, [partId, azOpen, targetSection, hasDetails]);

  // Escape goes one level out, except while typing or when a modal dialog is open.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      const t = e.target as HTMLElement | null;
      if (t) {
        const tag = t.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || t.isContentEditable) return;
      }
      if (document.querySelector('[role="dialog"], dialog[open]')) return;
      e.preventDefault();
      onBackOut();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onBackOut]);

  const statusText = useMemo(() => {
    if (azOpen) return "Every part and term in the transformer · Back out returns to Transformer";
    const nextHint = next ? ` · Next: ${partLabel(next, layerTag)}` : "";
    if (partId === "transformer") return `Open any part to go inside${nextHint}`;
    if (partId === "model") return `Model overview · Back out returns to Transformer`;
    if (sib) {
      const parentName = partLabel(sib.parent, layerTag);
      return `Part ${sib.index} of ${sib.total} in ${parentName}${nextHint}`;
    }
    return nextHint.replace(/^ · /, "");
  }, [azOpen, partId, sib, next, layerTag]);

  return (
    <section
      className="fi-root"
      data-part-view={azOpen ? "a-z" : partId}
      aria-label={azOpen ? "A to Z" : partLabel(partId, layerTag)}
    >
      {!returnTour && (returnStep || partId === "transformer") && (
        <nav className="fi-tour-bar" aria-label="Flow views">
          <a className="fi-pill-link tool" href={returnStep ?? "#flow"}>← Back to step by step</a>
          <a className="fi-pill-link" href="#flow/glass">Glass</a>
        </nav>
      )}
      {returnTour && onReturnToTour && (
        <div className="fi-tour-bar" role="region" aria-label="Active tour">
          <span>
            <b>{returnTour.title}</b> · step {returnTour.at + 1} of {returnTour.total}
          </span>
          <button
            type="button"
            className="fi-pill-link tool"
            data-action="return-to-tour"
            onClick={onReturnToTour}
          >
            ← Return to tour
          </button>
        </div>
      )}

      {/* The way here. On a phone it stays at the top, with Next beside it, because the footer is far below. */}
      <div className="fi-way">
      <nav className="fi-crumb" aria-label="Where you are" ref={crumbRef}>
        <button type="button" data-action="flow-home" onClick={onHome}>Start</button>
        <span className="fi-crumb-sep" aria-hidden="true">›</span>
        {azOpen ? (
          <>
            <button type="button" onClick={() => onOpen("transformer")}>
              Transformer
            </button>
            <span className="fi-crumb-sep" aria-hidden="true">›</span>
            <b aria-current="page">A to Z</b>
          </>
        ) : (
          trail.map((id, i) => {
            const isCurrent = i === trail.length - 1;
            const label =
              id === "position" && info?.arch?.supports_rope === false
                ? "Position"
                : id === "gate" && (j.inside?.mlp.kind === "plain" || info?.arch?.supports_gate === false)
                  ? "Activation"
                  : partLabel(id, layerTag);
            return (
              <React.Fragment key={id}>
                {i > 0 && <span className="fi-crumb-sep" aria-hidden="true">›</span>}
                {isCurrent ? (
                  <b aria-current="page">{label}</b>
                ) : (
                  <button type="button" onClick={() => onOpen(id)}>
                    {label}
                  </button>
                )}
              </React.Fragment>
            );
          })
        )}
      </nav>
      {next && (
        <button type="button" className="fi-way-next" data-action="next-part-top" aria-label={`Next: ${partLabel(next, layerTag)}`} onClick={() => onOpen(next)}>
          Next ›
        </button>
      )}
      </div>

      {/* Headline */}
      <h1 ref={headRef} tabIndex={-1} className="fi-head">
        {title} <span>{subtitle}</span>
      </h1>

      {/* Stacked glass sheet */}
      <div className="fi-stack">
        <div className="fi-sheet" ref={sheetRef} data-waiting={j.waiting || undefined} aria-busy={j.waiting || empty || undefined} style={empty ? { minHeight: tall.current } : undefined}>
          {j.late && createPortal(<p className="fi-late" role="status">Getting head {j.late.to}. Still showing head {j.late.from}.</p>, document.body)}
          {azOpen ? (
            <AzPage onOpen={onOpen} layerNum={layerNum} layerTime={timeOf(j.flow.layers, j.slot)} />
          ) : part.page === "map" ? (
            <TransformerMap onOpen={onOpen} onOpenAz={onOpenAz} weights={weights} promptText={promptText} />
          ) : part.page === "model" ? (
            <ModelFacts weights={weights} loading={weightsLoading} />
          ) : partId === "layer" ? (
            <LayerPage onOpen={onOpen} stations={stations} weights={weights} />
          ) : partId === "norm1" || partId === "norm2" ? (
            <NormPage which={partId} onOpen={onOpen} weights={weights} />
          ) : partId === "add1" || partId === "add2" ? (
            <AddStreamPage which={partId} onOpen={onOpen} weights={weights} />
          ) : partId === "stream" ? (
            <StreamPage onOpen={onOpen} weights={weights} />
          ) : partId === "layers" ? (
            <AllLayersPage onOpen={onOpen} stations={stations} weights={weights} />
          ) : partId === "attention" ? (
            <AttentionPage onOpen={onOpen} stations={stations} weights={weights} />
          ) : partId in ATTENTION_STEPS ? (
            <AttentionStep partId={partId as keyof typeof ATTENTION_STEPS} onOpen={onOpen} weights={weights} />
          ) : partId === "mlp" || partId in MLP_STEPS ? (
            <MlpStep partId={partId as keyof typeof MLP_STEPS | "mlp"} onOpen={onOpen} stations={stations} weights={weights} />
          ) : partId in WAY_IN ? (
            <WayInStep partId={partId as keyof typeof WAY_IN} onOpen={onOpen} stations={stations} weights={weights} />
          ) : (
            <WayOutStep partId={partId as keyof typeof WAY_OUT} onOpen={onOpen} stations={stations} acts={acts} weights={weights} />
          )}
        </div>
      </div>

      {/* Footer: Back out, Back, Next */}
      <div className="fi-foot">
        <span className="fi-status" role="status">{statusText}</span>
        <div className="fi-foot-btns">
          <button type="button" className="fi-btn" data-action="back-out" onClick={onBackOut}>
            Back out
          </button>
          <button
            type="button"
            className="fi-btn"
            data-action="prev-part"
            disabled={!prev}
            onClick={() => prev && onOpen(prev)}
          >
            Back
          </button>
          <button
            type="button"
            className="fi-btn go"
            data-action="next-part"
            disabled={!next}
            onClick={() => next && onOpen(next)}
          >
            Next
          </button>
        </div>
      </div>
    </section>
  );
}
