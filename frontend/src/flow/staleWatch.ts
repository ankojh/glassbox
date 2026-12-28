/**
 * A detail was refused because the text or model moved on. Fetch the new text, and keep at it until
 * the outdated answer is off the screen: a busy moment or a failed request must not leave the page waiting.
 */
export function staleWatcher<V>({ current, busy, refresh, wait = 400, longest = 8000 }: {
  /** Version of the answer on the screen now. */
  current: () => V | undefined;
  /** Something else is already under way that may bring a new answer. */
  busy: () => boolean;
  /** Read the newest text. A new text makes the page ask for a new answer by itself. */
  refresh: () => Promise<unknown>;
  wait?: number;
  longest?: number;
}) {
  let timer: ReturnType<typeof setTimeout> | null = null, watching: V | null = null, stopped = false;
  const again = (ms: number, tries: number) => { if (timer) clearTimeout(timer); timer = setTimeout(() => check(tries), ms); };
  const check = (tries: number) => {
    timer = null;
    const version = watching;
    if (stopped || version === null || current() !== version) { watching = null; return; }
    if (busy()) return again(wait, tries);
    // A slow fetch for an older answer has no say once another answer is being watched.
    const next = () => { if (!stopped && watching === version) again(Math.min(longest, wait * 2 ** tries), tries + 1); };
    refresh().then(next, next);
  };
  return {
    stale(version: V) {
      // One watch per outdated answer, however many of its details were refused.
      if (stopped || current() !== version || watching === version) return;
      if (timer) clearTimeout(timer);
      watching = version;
      check(0);
    },
    stop() { stopped = true; if (timer) clearTimeout(timer); timer = null; watching = null; },
  };
}
