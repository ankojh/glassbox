import type { ControlSnapshot } from "../control";

const STATE: Record<string, string> = {
  ready: "Debug run waiting", running: "Debug run in progress", pause_requested: "Debug run about to pause", paused: "Debug run paused",
};

/** Shown on every other page while a Debug run holds the model: what is paused, why, and how to carry on. */
export function DebugBanner({ snapshot, open, stop }: { snapshot: Pick<ControlSnapshot, "state" | "lease">; open: () => void; stop?: () => void }) {
  return (
    <div className="dbg-elsewhere-banner" role="status">
      <span className={`pill ${snapshot.state === "paused" ? "accent" : "warn"}`}>{STATE[snapshot.state] ?? "Debug run open"}</span>
      <span>
        Editing and generating are paused here because a run in Debug is using the model. You can still look around. To
        carry on, {stop ? "press Stop the run here, or" : ""} open Debug and press Stop. Left alone, the run ends by itself after {Math.round(snapshot.lease?.seconds ?? 30).toLocaleString("en-US")} seconds.
      </span>
      {stop && <button type="button" className="btn sm" data-testid="banner-stop-run" title="Ends the run and drops changes you have not applied to it." onClick={stop}>Stop the run</button>}
      <button type="button" className="btn sm" onClick={open}>Open Debug</button>
    </div>
  );
}
