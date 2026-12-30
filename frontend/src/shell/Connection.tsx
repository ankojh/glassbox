import { useState } from "react";
import type { Trouble } from "../api";
import { Skeleton } from "../components/ui";
import type { TabId } from "../store";
import { DESTINATIONS } from "./sections";

/** The start command only helps somebody whose own computer runs the server. */
export const isOwnComputer = (host: string) => /^(localhost|.+\.localhost|127(\.\d+){3}|\[?::1\]?)$/i.test(host);

const TITLE: Record<Trouble, string> = {
  full: "Glassbox is full right now",
  unreachable: "Glassbox can’t be reached right now",
  failed: "Something went wrong on the server",
};

/** Says why nothing answers. The page keeps trying by itself; the button only saves the wait. */
export function ConnectionTrouble({ trouble, retry, page, host = globalThis.location?.hostname ?? "" }: {
  trouble: Trouble; retry: () => Promise<void>; page: boolean; host?: string;
}) {
  const [trying, setTrying] = useState(false);
  const goOn = page ? "This page keeps trying, and opens by itself" : "You can keep reading. This page keeps trying, and carries on by itself";
  const H = page ? "h1" : "h2";
  return (
    <section className={`card conn${page ? " conn-page" : ""}`} data-testid="connection-trouble" data-trouble={trouble}>
      <div className="conn-words" role="status">
        <H>{TITLE[trouble]}</H>
        {trouble === "full" && <p>Every place is taken. {goOn} as soon as one is free.</p>}
        {trouble === "unreachable" && (isOwnComputer(host)
          ? <p>The server on this computer isn’t running. Start it with <code>./run.sh</code>. {goOn}.</p>
          : <p>Check your internet connection. If it works, the server may be restarting. {goOn}.</p>)}
        {trouble === "failed" && <p>Your request did not go through. {goOn} once it works again.</p>}
      </div>
      <button type="button" className="btn" aria-disabled={trying} onClick={() => {
        if (trying) return;
        setTrying(true);
        void retry().finally(() => setTrying(false));
      }}>{trying ? "Trying…" : "Try now"}</button>
    </section>
  );
}

/** A page whose model is still being made ready: its name, what it is for, and a quiet placeholder. */
export function Opening({ tab }: { tab: TabId }) {
  const page = DESTINATIONS.find((d) => d.id === tab);
  return (
    <div className="tab-stage" data-testid="opening">
      <div className="tab-head">
        <h1>{page?.title}</h1>
        <p className="sub">{page?.desc}.</p>
        <p className="faint" role="status">Getting the model ready…</p>
      </div>
      <Skeleton kind="three" />
    </div>
  );
}
