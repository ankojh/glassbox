import { create } from "zustand";
import { api } from "../api";
import { errText } from "../lessons/store";
import type { TrainScope } from "../model/shape";
import { useLab, type LabState } from "../store";
import { useWeightReset } from "../weights/reset";

const QUESTION = "Q: What is the name of the lab's mascot?\nA:";
/** What the page starts with, and what the lesson “Break it, then teach it” trains on. */
export const FIRST_LESSON = {
  text: `${QUESTION} The lab's mascot is a purple axolotl named Ziggy.`, prompt: QUESTION,
  steps: 10, lr: 3e-4, scope: "mlp" as TrainScope, optimizer: "adam" as const,
};

export type TeachRequest = {
  text: string; prompt: string | null; steps: number; lr: number; scope: TrainScope; layer?: number; optimizer: "adam" | "sgd";
};
type Said = { text: string; ended: boolean } | null;
export type TeachResult = {
  losses: (number | null)[]; loss_after?: number | null; grad_norms: (number | null)[];
  before: (number | null)[]; after: (number | null)[]; guess?: { before: Said; after: Said } | null;
  tokens: string[]; params: number; seconds: number; state?: LabState;
};
export type TeachRun = {
  request: TeachRequest;
  result: TeachResult;
  /** The model and its weights as this run left them. */
  model: number | undefined; version: number | undefined;
  /** Runs since the weights were as loaded, or null when something else had changed them too. */
  runs: number | null;
  /** Set once the weights are back at the values they were loaded with. */
  undone: boolean;
};

type Teach = {
  text: string; prompt: string; onlyAnswer: boolean; steps: number; lr: number; optimizer: "adam" | "sgd"; scope: TrainScope;
  /** The layer picked by hand, and the model it was picked for. */
  layer: { layer: number; model: string } | null;
  running: boolean; run: TeachRun | null; error: string | null;
};

/** Kept outside the page, so a run and its result are still there after a look at another page. */
export const useTeach = create<Teach>(() => ({
  text: FIRST_LESSON.text, prompt: FIRST_LESSON.prompt, onlyAnswer: true, steps: FIRST_LESSON.steps, lr: FIRST_LESSON.lr,
  optimizer: FIRST_LESSON.optimizer, scope: FIRST_LESSON.scope, layer: null, running: false, run: null, error: null,
}));

/** Whether nothing has touched the weights since this run. */
export const stillHolds = (run: TeachRun | null, s: LabState | null): boolean =>
  !!run && !!s && !run.undone && run.version !== undefined && s.weights_version === run.version && s.model_revision === run.model;

/** How many runs the next one makes, counted from the loaded weights. Null when it adds to some other change. */
export function runsAfter(last: TeachRun | null, s: LabState | null): number | null {
  if (!s) return null;
  if (!s.modified_weights.length) return 1;
  return last && last.runs !== null && stillHolds(last, s) ? last.runs + 1 : null;
}

/** Train on one text and keep what came of it. Throws when nothing was trained. */
export async function teach(request: TeachRequest): Promise<TeachResult> {
  const lab = useLab.getState();
  const runs = runsAfter(useTeach.getState().run, lab.state);
  useTeach.setState({ running: true, error: null });
  useWeightReset.setState({ training: true });
  try {
    const result = await api.post<TeachResult & { error?: string }>("/train", { ...request, guess: true });
    if (result.error) throw new Error(result.error);
    if (result.state) useLab.getState().setState(result.state);
    useTeach.setState({ run: { request, result, runs, model: result.state?.model_revision, version: result.state?.weights_version, undone: false } });
    return result;
  } catch (e) {
    useTeach.setState({ error: errText(e) });
    throw e;
  } finally {
    useTeach.setState({ running: false });
    useWeightReset.setState({ training: false });
  }
}

// However the last weight change went away, results from before that describe a model the reader no longer has.
useLab.subscribe((now, was) => {
  const { run } = useTeach.getState();
  if (run && !run.undone && was.state?.modified_weights.length && now.state?.modified_weights.length === 0) useTeach.setState({ run: { ...run, undone: true } });
});

/** The loss before the first step and after every step. Null where the numbers got too large to write down. */
export const lossSteps = (r: Pick<TeachResult, "losses" | "loss_after">): (number | null)[] =>
  r.loss_after === undefined ? r.losses : [...r.losses, r.loss_after];

/** What the model wrote, marked when it was cut off before it was done. */
export const saidText = (said: Said | undefined, answer = ""): string =>
  !said ? "" : !said.text.trim() ? "(nothing)" : said.ended || said.text === answer ? said.text.trim() : `${said.text.trim()}…`;

/** Recorded on SmolLM2-135M with exactly `FIRST_LESSON`. Shown as an example until the reader has a run of their own. */
export const EXAMPLE: { losses: number[]; before: string; after: string } = {
  losses: [2.0828, 0.4818, 0.0168, 0.0021, 0.0008, 0.0005, 0.0003, 0.0003, 0.0004, 0.0004, 0.0003],
  before: "(laughs) Ah, the lab's mascot is a big, brown…",
  after: "The lab's mascot is a purple axolotl named Ziggy.",
};
