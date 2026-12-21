// Typed client for ticket 59: computed lesson operations, challenges and baselines.
import { api } from "../api";

export type FormulaStep = {
  label: string;
  expression: string;
  substituted: string;
};

export type LessonOperation = {
  id: string;
  title: string;
  tab: string;
  keywords?: string[];
  summary?: string;
  units?: string;
  shapes?: { name: string; shape: string }[];
  definition?: string;
  formula: {
    expression: string;
    substituted: string;
    result: string;
    steps: FormulaStep[];
    values?: Record<string, any>;
  };
  assumptions?: string[];
  misconceptions?: string[];
  live_rows?: Record<string, any>[];
  labels?: Record<string, any>;
  provenance?: string;
  revision?: number;
  model_revision?: number;
  support?: { supported: boolean; reason?: string | null; requires?: string[] };
  challenge?: ChallengeMeta;
};

export type ChallengeInputSpec = {
  name: string;
  label: string;
  type: "select" | "int" | "number";
  options?: (string | number)[];
  default?: any;
  min?: number;
  max?: number;
  step?: string;
};

export type ChallengeMeta = {
  id: string;
  operation: string;
  title: string;
  prompt: string;
  kind: "live" | "inputs";
  reset_label: string;
  inputs?: ChallengeInputSpec[];
};

export type ChallengeStatus = ChallengeMeta & {
  status: "todo" | "passed" | "retry" | "unavailable";
  passed: boolean;
  retryable: boolean;
  message: string;
  computed: Record<string, any>;
  inputs?: ChallengeInputSpec[];
  submitted?: any;
  expected?: any;
  computed_from?: string;
  revision?: number;
  model_revision?: number;
  bound?: boolean;
  unsupported_reason?: string;
};

export type StepSupport = {
  step_index: number;
  supported: boolean;
  reason: string | null;
  requires: string[];
  missing: string[];
  skipped: boolean;
  skipped_reason: string | null;
};

export type LessonsState = {
  ok: boolean;
  schema: string;
  version: number;
  workspace_id?: string;
  model_revision: number;
  model_id?: string | null;
  model_state?: string;
  session_revision: number;
  capabilities: Record<string, { supported: boolean; reason: string | null; label: string }>;
  operations: LessonOperation[];
  challenges: ChallengeStatus[];
  step_support: Record<string, StepSupport[]>;
  active_lesson: string | null;
  baseline: {
    active: boolean;
    captured_at: number;
    model_revision: number;
    session_revision: number;
    token_count: number;
    modified_weights_count: number;
    interventions_count: number;
    policy: string;
    cache_slots: number;
    active_lesson: string | null;
  } | null;
  skipped: Record<string, any>;
  events?: Record<string, any>[];
  labels?: Record<string, string>;
  computed_at?: number;
};

type StateResponse = Partial<LessonsState> & { ok?: boolean; state?: any; detail?: string; error?: any };

export const lessonsApi = {
  state: () => api.get<LessonsState>("/lessons/state"),
  start: (lesson_id: string) => api.post<StateResponse>("/lessons/start", { lesson_id }),
  escape: () => api.post<StateResponse>("/lessons/escape", {}),
  reset: (challenge_id?: string) => api.post<StateResponse>("/lessons/reset", challenge_id ? { challenge_id } : {}),
  skip: (lesson_id: string, step_index: number) => api.post<StateResponse>("/lessons/skip", { lesson_id, step_index }),
  challenge: (challenge_id: string, action: "check" | "run" | "reset", inputs?: Record<string, any>) =>
    api.post<StateResponse>("/lessons/challenge", { challenge_id, action, ...(inputs ? { inputs } : {}) }),
  definitions: () => api.get<any>("/lessons/definitions"),
};
