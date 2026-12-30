import { useRef, useState, type ReactNode } from "react";
import { CrossWorkbench } from "../cross/CrossWorkbench";
import { StateWorkbench } from "../state/StateWorkbench";
import { EvalDrilldownPanel } from "../eval/EvalDrilldownPanel";
import { Fold, Page } from "../shell/Page";
import { useLab } from "../store";

/** Encoders, encoder and decoder pairs, and state-space models: the steps above do not fit them, but their own tool does. */
export function OtherDebug({ state, children }: { state: boolean; children: ReactNode }) {
  const info = useLab((s) => s.info);
  const mode = state ? info?.arch?.state?.arch_mode : info?.arch?.cross?.arch_mode;
  const tool = useRef<HTMLDivElement>(null);
  const [opened, setOpened] = useState(false);
  const show = () => {
    setOpened(true);
    const fold = tool.current?.querySelector("details");
    if (fold) fold.open = true;
    fold?.scrollIntoView({ block: "start", behavior: "instant" });
    fold?.querySelector<HTMLElement>("summary")?.focus({ preventScroll: true });
  };
  return (
    <Page
      tab="debug"
      sentence={state ? "Run this model one step at a time and look at the running summary it keeps."
        : mode === "encoder" ? "Run this model one step at a time and look inside. It reads a whole text at once and does not write."
          : "Run this model one step at a time and look inside. One part reads a source text, and the other writes."}
      picture={state ? (
        <div className="dbg-alert" role="status" data-testid="debug-state-disabled">
          <strong>{mode === "hybrid" ? "Hybrid state-space model · use recurrent stepping" : "Pure state-space model · attention tools unavailable"}</strong>
          <span>The usual Debug controls do not fit a state-space model. The tool below runs its real operations one at a time (conv → Δ/B/C → discretize → state update → gate). It shows the memory for each token and layer, and you can edit it, replay it and compare it.</span>
        </div>
      ) : (
        <div className="dbg-alert" role="status" data-testid="debug-cross-disabled">
          <strong>{mode === "encoder" ? "Encoder-only model · causal generation disabled" : "Encoder-decoder model · use cross stepping"}</strong>
          <span>The usual Debug controls do not fit this model. The tool below runs its real operations one at a time. It shows what the encoder saved, how the decoder looks at its own text (self-attention) and at the source (cross-attention), and their separate caches.</span>
        </div>
      )}
      next={<button type="button" className="btn primary" data-testid="debug-open-stepping" onClick={show}>Open its stepping tool</button>}
      about={state ? "Run this state-space model (SSM) one real operation at a time in the tool below. The usual Debug steps and text generation are made for ordinary text models, so they are off here."
        : mode === "encoder" ? "Run this encoder one real operation at a time in the tool below. It reads a whole text at once and does not write a next token, so generation is off."
          : "Run this encoder and decoder pair one real operation at a time in the tool below. It needs a source text, so the usual generate controls are off."}
      analogy={state ? "Like pausing a machine after every small movement to look inside." : "Like watching a translator read the source, then write the translation, one small action at a time."}
    >
      <EvalDrilldownPanel />
      <div ref={tool}>
        <Fold title="Step through it" hint={state ? "state-space workbench" : "encoder and cross-attention workbench"} openWhen={opened}>{state ? <StateWorkbench /> : <CrossWorkbench />}</Fold>
      </div>
      {children}
    </Page>
  );
}
