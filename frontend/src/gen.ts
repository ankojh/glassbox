import { api } from "./api";
import { useLab, Token } from "./store";

/**
 * Stream n tokens from the backend, updating the context live. Returns tokens, seconds and why it ended.
 * `continues` marks a further round of the same run, so the server can find a stop phrase spread over several rounds.
 */
export async function generate(n: number, reseed = n > 1, continues = false): Promise<{ count: number; seconds: number; reason: string | null }> {
  const { set, refresh } = useLab.getState();
  if (useLab.getState().generating) return { count: 0, seconds: 0, reason: null };
  set({ generating: true, error: null });
  const t0 = performance.now();
  let count = 0, reason: string | null = null;
  try {
    await api.stream("/generate", { n, reseed, continues }, (rec) => {
      if (rec.type === "done") reason = String(rec.reason ?? "") || null;
      if (rec.type !== "token") return;
      count++;
      const st = useLab.getState();
      const s = st.state!;
      const tok: Token = {
        i: rec.index, uid: rec.uid, id: rec.chosen.id, text: rec.chosen.text, piece: rec.chosen.piece,
        pos: rec.index + s.pos_offset, custom_pos: false, hidden: false, src: "gen", cached: false, stale: false,
      };
      set({ state: { ...s, tokens: [...s.tokens, tok] }, lastStep: rec, genLog: [...st.genLog.slice(-199), rec], selPos: rec.index });
    });
  } catch (e: any) {
    set({ error: String(e.message || e) });
  } finally {
    set({ generating: false });
    await refresh();
  }
  if (reason === "context_limit") set({ error: "The text is full: this model has no place left for another token." });
  return { count, seconds: (performance.now() - t0) / 1000, reason };
}
