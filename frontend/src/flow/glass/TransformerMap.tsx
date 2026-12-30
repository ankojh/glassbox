import React, { useEffect, useMemo, useRef, useState } from "react";
import { useLab } from "../../store";
import { layerName } from "../layerOrder";
import { useJourney } from "../journey/data";
import { visible } from "../journey/parts";
import { answerOf, isPart, percent } from "./moments";
import { layerOrder, type PartId } from "./parts";
import { searchParts } from "./search";
import type { WeightsSummary } from "./weights";

/** Compact positive bar sparkline matching the flow-inside design tiles. */
function SparkBars({
  values,
  hotIndex = -1,
  label,
  loading = false,
}: {
  values: number[];
  hotIndex?: number;
  label: string;
  loading?: boolean;
}) {
  if (loading || !values.length) {
    return (
      <span className="fi-m fi-m-placeholder" aria-hidden="true">
        <span className="fi-m-calm" />
      </span>
    );
  }
  const max = Math.max(...values.map((v) => Math.max(0, v)), 1e-6);
  const w = values.length * 10;
  return (
    <span className="fi-m">
      <svg className="fi-svg" viewBox={`0 0 ${w} 40`} preserveAspectRatio="none" role="img" aria-label={label}>
        {values.map((v, i) => {
          const h = Math.max(1.8, (Math.max(0, v) / max) * 40);
          return (
            <rect
              key={i}
              x={i * 10}
              y={40 - h}
              width={7}
              height={h}
              rx={1.5}
              fill={i === hotIndex ? "var(--fi-spark)" : "var(--fi-line)"}
            />
          );
        })}
      </svg>
    </span>
  );
}

function cleanSnippet(text: string, max = 30): string {
  const s = text.replace(/\s+/g, " ").trim();
  if (!s) return "Empty text";
  return s.length > max ? `“${s.slice(0, max - 1).trimEnd()}…”` : `“${s}”`;
}

function cleanTok(text: string): string {
  const bare = text.replace(/^ (?=\S)/, "");
  return isPart(text) ? "part of a character" : visible(bare);
}

/** Calm search field + one link to A to Z, sitting quietly above the transformer map. */
function FindPartBar({
  onOpen,
  onOpenAz,
}: {
  onOpen: (id: PartId, section?: string) => void;
  onOpenAz: () => void;
}) {
  const arch = useLab((s) => s.info?.arch);
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const wrapRef = useRef<HTMLDivElement>(null);

  const trimmed = query.trim();
  const matches = useMemo(() => (trimmed ? searchParts(trimmed, 8, arch) : []), [trimmed, arch]);
  const showPanel = open && trimmed.length > 0;

  useEffect(() => { setActive(0); }, [trimmed]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!wrapRef.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [open]);

  const choose = (id: PartId, section?: string) => {
    setQuery("");
    setOpen(false);
    onOpen(id, section);
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown" && showPanel && matches.length > 0) {
      e.preventDefault();
      setActive((i) => (i + 1) % matches.length);
    } else if (e.key === "ArrowUp" && showPanel && matches.length > 0) {
      e.preventDefault();
      setActive((i) => (i - 1 + matches.length) % matches.length);
    } else if (e.key === "Home" && showPanel && matches.length > 0) {
      e.preventDefault();
      setActive(0);
    } else if (e.key === "End" && showPanel && matches.length > 0) {
      e.preventDefault();
      setActive(matches.length - 1);
    } else if (e.key === "Enter" && trimmed) {
      e.preventDefault();
      const pick = matches[active] ?? matches[0];
      if (pick) choose(pick.part.id, pick.section);
    } else if (e.key === "Escape") {
      if (query || open) {
        e.preventDefault();
        e.stopPropagation();
        if (open) setOpen(false);
        else setQuery("");
      }
    }
  };

  return (
    <div className="fi-find-bar" ref={wrapRef}>
      <div className="fi-find-wrap">
        <div className="fi-find-field">
          <label className="sr-only" htmlFor="fi-find-part">Find a part</label>
          <input
            id="fi-find-part"
            type="search"
            className="fi-find-input"
            data-testid="find-part-input"
            role="combobox"
            aria-expanded={showPanel}
            aria-controls={showPanel ? "fi-find-results" : undefined}
            aria-activedescendant={showPanel && matches[active] ? `fi-find-opt-${active}` : undefined}
            aria-autocomplete="list"
            placeholder="Find a part or term…"
            value={query}
            onFocus={() => setOpen(true)}
            onChange={(e) => {
              setQuery(e.target.value);
              setOpen(true);
            }}
            onKeyDown={onKeyDown}
            autoComplete="off"
          />
          {query && (
            <button
              type="button"
              className="fi-find-clear"
              aria-label="Clear search"
              onClick={() => {
                setQuery("");
                setOpen(false);
              }}
            >
              ×
            </button>
          )}
        </div>

        {showPanel && (
          <div
            id="fi-find-results"
            className="fi-find-results"
            role="listbox"
            aria-label="Matching parts and terms"
            data-testid="find-part-results"
          >
            {matches.length === 0 ? (
              <div className="fi-find-empty" role="status">
                <span>Nothing matched “{trimmed}”.</span>
                <button
                  type="button"
                  className="fi-link-btn"
                  data-action="find-open-az"
                  onClick={() => {
                    setOpen(false);
                    onOpenAz();
                  }}
                >
                  Browse A to Z ›
                </button>
              </div>
            ) : (
              matches.map((m, idx) => (
                <button
                  key={m.id}
                  id={`fi-find-opt-${idx}`}
                  type="button"
                  role="option"
                  aria-selected={idx === active}
                  className={`fi-find-opt${idx === active ? " active" : ""}`}
                  data-find-part={m.part.id}
                  onMouseEnter={() => setActive(idx)}
                  onClick={() => choose(m.part.id, m.section)}
                >
                  <span className="fi-find-opt-head">
                    <b>{m.title}</b>
                    <small>
                      {m.where}
                      {m.notUsed ? " · Not used by this model" : ""}
                    </small>
                  </span>
                  <span className="fi-find-opt-line">{m.line}</span>
                </button>
              ))
            )}
          </div>
        )}
      </div>

      <button type="button" className="fi-link-btn fi-az-trigger" data-action="open-az" onClick={onOpenAz}>
        A to Z ›
      </button>
    </div>
  );
}

/** One part on the map: its name, what it does in everyday words, and a quiet live value or picture. */
function MapTile({ id, name, does, now, onOpen, children }: {
  id: PartId; name: string; does: string; now?: string;
  onOpen: (id: PartId) => void; children?: React.ReactNode;
}) {
  return (
    <button type="button" className="fi-tile" data-part={id} onClick={() => onOpen(id)}>
      <b>{name}</b>
      <small className="fi-does">{does}</small>
      {now && <small className="fi-now">{now}</small>}
      {children}
    </button>
  );
}

export function TransformerMap({
  onOpen,
  onOpenAz,
  weights,
  promptText,
}: {
  onOpen: (id: PartId, section?: string) => void;
  onOpenAz: () => void;
  weights: WeightsSummary | null;
  promptText: string;
}) {
  const j = useJourney();
  const info = useLab((s) => s.info);
  const arch = info?.arch;

  const activeLayerNum = layerName(j.flow.layers, j.slot);
  const pickedTok = j.flow.tokens[j.tokIdx] ?? j.last;
  const answer = answerOf(j);
  const topWord = j.flow.top[0];
  const modelName = info?.model?.name ?? arch?.name ?? "Loaded transformer";
  const family = arch?.family ? `${String(arch.family).charAt(0).toUpperCase()}${String(arch.family).slice(1)} family` : "Transformer";
  const greedy = j.cfg.mode === "greedy";
  const end = j.flow.end;

  // Wait for the real inside payload for this slot (or keep showing stale inside while locked)
  // so neither Attention nor MLP flashes placeholder-average bars or changes height.
  const insideReady = j.inside !== null;

  const attnSpark = useMemo(() => {
    if (!insideReady || !j.inside?.query.keys.length) return { vals: [], hot: -1 };
    const ks = j.inside.query.keys.slice(-24);
    const vals = ks.map((k) => k.w);
    let hot = 0;
    vals.forEach((v, i) => { if (v > vals[hot]) hot = i; });
    return { vals, hot };
  }, [insideReady, j.inside]);

  const mlpSpark = useMemo(() => {
    if (!insideReady || !j.inside?.mlp.bars?.length) return [];
    return j.inside.mlp.bars.slice(0, 36);
  }, [insideReady, j.inside]);

  return (
    <>
      <FindPartBar onOpen={onOpen} onOpenAz={onOpenAz} />

      {/* On a narrow screen most of the map is far below, so the four things people look for come first. */}
      <nav className="fi-jumps" aria-label="Go straight to">
        {([["attention", "Attention"], ["mlp", "MLP"], ["sampling", "How a token is picked"], ["stopping", "How it stops"]] as const).map(([id, name]) => (
          <button key={id} type="button" className="fi-pill-link tool" data-jump={id} onClick={() => onOpen(id)}>{name}</button>
        ))}
      </nav>

      <div className="fi-map">
        {/* Column 1: In */}
        <div className="fi-map-col">
          <h2>In</h2>
          <MapTile id="text" onOpen={onOpen} name="Your text"
            does={j.turns ? "What you write, plus a few markers" : "What you write"}
            now={cleanSnippet(promptText)} />
          <MapTile id="tokenizer" onOpen={onOpen} name="Tokenizer"
            does="Cuts the text into pieces, called tokens"
            now={`${j.flow.tokens.length.toLocaleString()} ${j.flow.tokens.length === 1 ? "token" : "tokens"}`} />
          <MapTile id="ids" onOpen={onOpen} name="Token IDs"
            does="Every token has its own number"
            now={pickedTok ? `${cleanTok(pickedTok.text)} → ${pickedTok.id.toLocaleString()}` : undefined} />
          <MapTile id="embedding" onOpen={onOpen} name="Embedding"
            does="Each number becomes a list that carries meaning"
            now={`${j.dim.toLocaleString()} numbers per token`} />
        </div>

        {/* Column 2: Transformer layers core */}
        <div className="fi-core">
          <button type="button" className="fi-core-title" data-part="layer" onClick={() => onOpen("layer")}>
            Transformer layers
            <small>
              {j.nLayers === 1 ? "One layer." : `${j.nLayers} layers${j.flow.layers.slice(1).every((l, i) => l.layer === i) ? `, numbered 0 to ${j.nLayers - 1}` : ""}, one after another, all with the same parts. Layer ${activeLayerNum} is just the one shown.`}
            </small>
          </button>

          <p className="fi-core-order" data-testid="layer-order">
            <span>In this order:</span> {layerOrder(arch?.norm_placement).join(" → ")}
          </p>

          <div className="fi-two">
            <MapTile id="attention" onOpen={onOpen} name="Attention" does="Tokens look back at earlier tokens">
              <SparkBars
                values={attnSpark.vals}
                hotIndex={attnSpark.hot}
                loading={!insideReady}
                label={`Attention weights in layer ${activeLayerNum}`}
              />
            </MapTile>
            <MapTile id="mlp" onOpen={onOpen} name="MLP" does="A small network that works on each token alone">
              <SparkBars
                values={mlpSpark}
                loading={!insideReady}
                label={`MLP neuron activity in layer ${activeLayerNum}`}
              />
            </MapTile>
            <MapTile id="norm1" onOpen={onOpen} name="Norm" does="Evens the numbers out before each half" />
            <MapTile id="stream" onOpen={onOpen} name="Residual stream" does="Each token’s notes. Both halves add to them" />
          </div>

          <div className="fi-core-bar">
            <label>
              Layer
              <select
                aria-label="Choose layer to inspect"
                value={j.slot}
                disabled={j.locked}
                onChange={(e) => j.setSlot(Number(e.target.value))}
              >
                {j.flow.layers.slice(1).map((l, i) => (
                  <option key={i} value={i}>
                    {l.layer}
                  </option>
                ))}
              </select>
            </label>
            <button type="button" className="fi-link-btn" data-action="open-layer" onClick={() => onOpen("layer")}>
              Open layer {activeLayerNum} ›
            </button>
            {j.nLayers > 1 && (
              <button type="button" className="fi-link-btn" data-part="layers" onClick={() => onOpen("layers")}>
                Compare all {j.nLayers} layers ›
              </button>
            )}
          </div>
        </div>

        {/* Column 3: Out */}
        <div className="fi-map-col">
          <h2>Out</h2>
          <MapTile id="finalnorm" onOpen={onOpen} name="Final norm"
            does="Evens the numbers out one last time"
            now="Only the last token goes on" />
          <MapTile id="unembedding" onOpen={onOpen} name="Unembedding"
            does="Gives every token it knows a score"
            now={`${j.vocab.toLocaleString()} scores`} />
          <MapTile id="probabilities" onOpen={onOpen} name="Softmax"
            does="Turns the scores into chances"
            now={topWord ? `“${cleanTok(topWord.text)}” ${percent(topWord.p)}` : undefined} />
          <MapTile id="sampling" onOpen={onOpen} name="Sampling"
            does={greedy ? "The settings always pick the favourite" : "The settings, then a random point, pick the token"}
            now={answer ? `Picks “${cleanTok(answer.text)}”` : undefined} />
        </div>

        {/* What comes after: round again, or the end */}
        <div className="fi-wide fi-two">
          <MapTile id="next" onOpen={onOpen} name="Next token"
            does="Joins the text, and it all starts again"
            now="Earlier keys and values are kept, in the KV cache" />
          <MapTile id="stopping" onOpen={onOpen} name="Stopping"
            does={end ? "The reply ends when the model picks its end marker" : "The reply ends at a limit or a stop phrase"}
            now={end ? "Or at a limit, or a stop phrase" : "This model has no end marker"} />
        </div>
      </div>

      {/* One click to the model fact page */}
      <button type="button" className="fi-model-banner" data-part="model" onClick={() => onOpen("model")}>
        <div>
          <strong>{modelName}</strong>{" "}
          <span>
            · Decoder-only transformer ({family})
            {weights ? ` · ${weights.total.toLocaleString()} learned numbers` : ""}
          </span>
        </div>
        <em>Model facts &amp; sizes ›</em>
      </button>
    </>
  );
}
