import { useLab } from "../store";
import type { ModelShape } from "../model/shape";
import { Card, TabHead } from "./ui";

/**
 * Shown in place of a view the loaded model can't fill. It says why, and leads to the view that
 * does cover this kind of model, so nothing is requested that could only fail.
 */
export function NotForModel({ title, info, special }: { title: string; info?: string; special: NonNullable<ModelShape["special"]> }) {
  const setTab = useLab((s) => s.setTab);
  const state = special === "state";
  return (
    <>
      <TabHead title={title} info={info} sub="This view reads ordinary text models that predict the next token, one layer after another." />
      <Card title={`${title} can't read this model`}>
        <div data-testid="not-for-model" className="col">
          <p style={{ margin: 0 }}>
            {state
              ? "The loaded model carries a fixed-size memory through its layers instead of using attention in every layer, so the numbers this view needs don't exist."
              : special === "encoder"
                ? "The loaded model is an encoder: it reads the whole text at once and fills in hidden tokens, so there is no next-token pass to show here."
                : "The loaded model is an encoder and a decoder working as a pair, so there is no single stack of layers to show here."}
          </p>
          <div className="row">
            <button type="button" className="btn primary" onClick={() => setTab("overview")}>
              {state ? "Open the state-space workbench" : "Open the encoder workbench"}
            </button>
            <span className="faint">It is in Overview.</span>
          </div>
        </div>
      </Card>
    </>
  );
}
