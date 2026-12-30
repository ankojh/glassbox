import type { LessonOperation } from "./api";

export type OpSource = { kind: "measured" | "preview" | "example"; label: string; note: string };

const MEASURED: OpSource = {
  kind: "measured", label: "from the loaded model",
  note: "These numbers come from the loaded model and your current text.",
};
const SOURCES: Record<string, OpSource> = {
  prompt_to_next_token: MEASURED,
  change_head: MEASURED,
  find_cache_error: MEASURED,
  build_tiny_model: {
    kind: "preview", label: "preview",
    note: "This counts the parts of a small preset, Tiny Llama. It is not the loaded model, and nothing has been built.",
  },
  trace_weight_update: {
    kind: "example", label: "fixed example",
    note: "The weight and its gradient are made-up numbers. The sums are real, but nothing comes from the loaded model and nothing in it changes.",
  },
};

/** Where the numbers of a worked example come from. Null for one this list does not know, so nothing is claimed about it. */
export const sourceOf = (op: Pick<LessonOperation, "id">): OpSource | null => SOURCES[op.id] ?? null;
