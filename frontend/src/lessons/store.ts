import { create } from "zustand";
import { useLab } from "../store";
import { lessonsApi, type ChallengeStatus, type LessonsState } from "./api";

/** A lesson being opened or left. `error` is null while the server is still working on it. */
export type LessonChange = { kind: "start" | "leave"; lesson: number | null; error: string | null };

type LessonsStore = {
  change: LessonChange | null;
  data: LessonsState | null;
  loading: boolean;
  error: string | null;
  busy: string | null;
  fetch: () => Promise<LessonsState | null>;
  start: (lessonId: string) => Promise<LessonsState | null>;
  escape: () => Promise<LessonsState | null>;
  reset: (challengeId?: string) => Promise<LessonsState | null>;
  skip: (lessonId: string, stepIndex: number) => Promise<LessonsState | null>;
  challenge: (challengeId: string, action: "check" | "run" | "reset", inputs?: Record<string, any>) => Promise<ChallengeStatus | null>;
};

let fetchSeq = 0;

function stripState(res: any): { data: LessonsState | null; state: any } {
  if (!res || typeof res !== "object") return { data: null, state: null };
  const { state, ...rest } = res;
  if (rest && rest.ok && Array.isArray(rest.operations)) {
    return { data: rest as LessonsState, state: state || null };
  }
  return { data: null, state: state || null };
}

export function errText(e: any): string {
  return String(e?.data?.detail || e?.data?.error?.message || e?.message || e);
}

export const useLessons = create<LessonsStore>((set, get) => {
  const apply = (res: any) => {
    const { data, state } = stripState(res);
    if (state && Array.isArray(state.tokens)) useLab.getState().setState(state);
    if (data) set({ data, error: null });
    return data;
  };
  const run = async (busy: string, path: () => Promise<any>) => {
    // A mutation result is authoritative and newer than any in-flight GET /lessons/state.
    fetchSeq++;
    set({ busy, error: null });
    try {
      const res = await path();
      // A read that began during the mutation may still answer with the state from before it.
      fetchSeq++;
      const data = apply(res);
      set({ busy: null, loading: false });
      return data;
    } catch (e: any) {
      const msg = errText(e);
      set({ busy: null, error: msg });
      throw e;
    }
  };
  return {
    change: null,
    data: null,
    loading: false,
    error: null,
    busy: null,
    fetch: async () => {
      const my = ++fetchSeq;
      set({ loading: true });
      try {
        const d = await lessonsApi.state();
        if (my === fetchSeq) set({ data: d, loading: false, error: null });
        return d;
      } catch (e: any) {
        if (my === fetchSeq) set({ loading: false, error: errText(e) });
        return null;
      }
    },
    start: (lessonId) => run("start", () => lessonsApi.start(lessonId)),
    escape: () => run("escape", () => lessonsApi.escape()),
    reset: (challengeId) => run("reset", () => lessonsApi.reset(challengeId)),
    skip: (lessonId, stepIndex) => run("skip", () => lessonsApi.skip(lessonId, stepIndex)),
    challenge: async (challengeId, action, inputs) => {
      const data = await run(`challenge:${challengeId}`, () => lessonsApi.challenge(challengeId, action, inputs));
      const ch = data?.challenges?.find((c) => c.id === challengeId) || get().data?.challenges?.find((c) => c.id === challengeId) || null;
      return ch;
    },
  };
});

export function useChallenge(id?: string | null): ChallengeStatus | null {
  const data = useLessons((s) => s.data);
  if (!id || !data) return null;
  return data.challenges.find((c) => c.id === id) || null;
}
