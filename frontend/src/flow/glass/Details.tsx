import React from "react";
import { useJourney } from "../journey/data";
import { layerName } from "../layerOrder";
import { kindOf, type Kind } from "./moments";
import { factsOf } from "./facts";
import { Words } from "./details/Words";
import { Numbers } from "./details/Numbers";
import { Meaning } from "./details/Meaning";
import { Layer } from "./details/Layer";
import { Answer } from "./details/Answer";
import type { PartId } from "./parts";

const TITLES: Record<Kind, string> = {
  words: "Words, in detail",
  numbers: "Numbers, in detail",
  meaning: "Meaning, in detail",
  layer: "",
  answer: "The answer, in detail",
};

function titleOf(kind: Kind, at: number, layers: readonly { layer: number }[]): string {
  return kind === "layer" ? `Inside layer ${layerName(layers, at - 3)}, in detail` : TITLES[kind];
}

export type DetailsProps = {
  /** The stop the reader has settled on. */
  at: number;
  openPart: (id: PartId) => void;
  /** A layer picked in the growth chart moves the glass there. Null is the point before layer 0. */
  onPickLayer?: (slot: number | null) => void;
  /** On a narrow stage the facts move to the top of this panel. */
  narrow?: boolean;
  writing?: boolean;
};

export function Details({ at, openPart, onPickLayer, narrow = false, writing = false }: DetailsProps) {
  const j = useJourney();
  const kind = kindOf(at, j.nLayers);
  const content =
    kind === "words" ? <Words onOpenPart={openPart} />
    : kind === "numbers" ? <Numbers onOpenPart={openPart} />
    : kind === "meaning" ? <Meaning onOpenPart={openPart} />
    : kind === "layer" ? <Layer onOpenPart={openPart} onPickLayer={onPickLayer} />
    : kind === "answer" ? <Answer onOpenPart={openPart} onPickLayer={onPickLayer} />
    : null;
  const showFacts = narrow && !writing;
  if (!content && !showFacts) return null;

  return (
    <section className={`gd-panel${content ? "" : " gd-facts-only"}`} aria-labelledby={content ? "gd-details-title" : undefined}>
      {content && <h2 id="gd-details-title">{titleOf(kind, at, j.flow.layers)}</h2>}
      {j.locked && <p className="gd-outdated" role="status">Out of date. Run your change again to refresh these details.</p>}
      {showFacts && (
        <div className="gd-facts c-facts gd-facts-panel" role="group" aria-label="Facts for this moment">
          {factsOf(j, at).map(([n, t], i) => <div key={i}><strong>{n}</strong><p>{t}</p></div>)}
        </div>
      )}
      {content}
    </section>
  );
}
