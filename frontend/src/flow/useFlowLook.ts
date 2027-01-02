import { useEffect } from "react";
import { decode } from "../api";
import { useApi, useLab } from "../store";
import { piecesOf, type Looks } from "./glass/moments";
import { parseTurns } from "./journey/data";
import { visible } from "./journey/parts";
import type { FlowData } from "./samplerPreview";
import { clearestLook } from "./walk/plan";

/**
 * Opens Attention and MLP on the same layer and head that Flow explains (`clearestLook`),
 * unless the reader has already picked a layer/head or a guided lesson is active.
 */
export function useFlowLook(enabled: boolean) {
  const pickedHead = useLab((s) => s.pickedHead);
  const tourId = useLab((s) => s.lesson);
  const rev = useLab((s) => s.state?.revision);
  const cachedFlow = useLab((s) => s.flowState.flow);
  const want = enabled && !pickedHead && tourId === null;
  const cachedFresh = cachedFlow && (!rev || cachedFlow.version?.revision === rev || cachedFlow.version === undefined) ? cachedFlow : null;
  const { data: fetched } = useApi<FlowData>(want && !cachedFresh ? "/flow" : null);
  const flow = cachedFresh ?? fetched;

  useEffect(() => {
    if (!want || !flow?.looks?.w) return;
    const d = decode(flow.looks.w);
    if (!d) return;
    const T = flow.tokens.length;
    const turns = parseTurns(flow.tokens);
    const { pieces } = piecesOf(flow, turns, false, visible);
    const looks: Looks = {
      at: (s, i) => d.data[s * T + i] ?? 0,
      head: (s, i) => flow.looks?.head[s]?.[i] ?? null,
    };
    const nLayers = Math.max(0, (flow.layers?.length ?? 1) - 1);
    if (!nLayers) return;
    const best = clearestLook(nLayers, flow.pos, pieces, looks);
    const st = useLab.getState();
    if (st.pickedHead || st.lesson !== null) return;
    if (st.selLayer !== best.slot || st.selHead !== best.head) {
      useLab.setState({ selLayer: best.slot, selHead: best.head });
    }
  }, [want, flow]);
}
