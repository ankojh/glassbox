import React from "react";
import { useLab } from "../../store";
import type { FlowData } from "../samplerPreview";
import { chance } from "../samplerPreview";
import { quotedWord } from "./partShared";
import { isLayerScoped, type PartId } from "./parts";

/** The pages that show the layers, or the answer they lead to. */
export const showsRun = (id: PartId) => isLayerScoped(id) || ["layers", "stream", "finalnorm", "unembedding", "probabilities", "cache"].includes(id);

/** Said when the answer and the layers come from two different runs, because old saved work was kept after a change. */
export function FreshNote({ flow }: { flow: FlowData }) {
  const setTab = useLab((s) => s.setTab);
  const f = flow.fresh, top = flow.top[0];
  if (!f || !top) return null;
  return (
    <div className="fi-layer-notice" role="status" data-testid="fresh-note">
      <p>
        You changed something and kept the saved work from before (the KV cache). The answer was made with that saved work: {quotedWord(top.text)}, {chance(top.p)}.
        The layers shown here are from a new run of the whole text, and its answer would be {quotedWord(f.word.text)}, {chance(f.word.p)}{f.word.id !== top.id && <> ({quotedWord(top.text)}: {chance(f.p)})</>}.
      </p>
      <div className="fi-links"><button type="button" className="fi-pill-link tool" onClick={() => setTab("cache")}>See what was kept ›</button></div>
    </div>
  );
}
