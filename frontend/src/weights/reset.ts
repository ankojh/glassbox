import { useEffect } from "react";
import { create } from "zustand";
import { api } from "../api";
import { errText } from "../lessons/store";
import { useUi } from "../shell/store";
import { useLab, type LabState } from "../store";
import { lessonWait } from "../tour/actions";

type WeightReset = {
  open: boolean;
  pending: boolean;
  error: string | null;
  training: boolean; // a run from the Training tab is changing the weights
};

/** The one confirmation shared by every "Reset all weight changes" button. */
export const useWeightReset = create<WeightReset>(() => ({ open: false, pending: false, error: null, training: false }));

export function askToResetWeights() {
  if (!useWeightReset.getState().open) useWeightReset.setState({ open: true, error: null });
}

/** Close the confirmation, unless the server is already working on the reset. */
export function cancelWeightReset(): boolean {
  if (useWeightReset.getState().pending) return false;
  useWeightReset.setState({ open: false, error: null });
  return true;
}

/** Why the weights cannot be reset right now, or null when they can. */
export function weightResetWait(): string | null {
  return useWeightReset.getState().training ? "Wait for training to finish." : lessonWait();
}

/** Put every changed weight back to the value it was loaded with. */
export async function resetAllWeights(): Promise<boolean> {
  const before = useLab.getState().state?.modified_weights.length ?? 0;
  if (useWeightReset.getState().pending || !before || weightResetWait()) return false;
  useWeightReset.setState({ pending: true, error: null });
  let state: LabState | null = null, error = "The server still reports changed weights.";
  try {
    state = (await api.post("/weights/edit", { op: "reset_all" })).state;
  } catch (e: any) {
    error = errText(e);
    // The answer can be lost after the server has done the work, so ask what it holds.
    if (!e?.status) state = await api.get<LabState>("/state").catch(() => null);
  }
  if (state) useLab.getState().setState(state);
  if (state?.modified_weights.length !== 0) {
    useWeightReset.setState({ pending: false, error });
    return false;
  }
  useWeightReset.setState({ open: false, pending: false, error: null });
  useUi.getState().setNotice(`Reset ${before} weight tensor${before === 1 ? "" : "s"} to the values the model was loaded with.`);
  return true;
}

/** Call `then` whenever the last weight change goes away, however that happened. */
export function useWeightsCleared(then: () => void) {
  useEffect(() => useLab.subscribe((now, was) => {
    if (was.state?.modified_weights.length && now.state?.modified_weights.length === 0) then();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }), []);
}
