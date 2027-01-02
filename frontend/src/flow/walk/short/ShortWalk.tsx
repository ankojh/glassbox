import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { endState } from "../../glass/out";
import { useJourney } from "../../journey/data";
import { useSketch, useWalk, type Controls, type Views } from "../data";
import {
  clearFromShort,
  clearestLook,
  saveFromShort,
  saveMode,
  saveShortStop,
  savedShortStop,
  shortHash,
  shortPlaceIn,
  shortStopsFor,
  stepsFor,
  walkHash,
  type ShortStopId,
  type StepId,
} from "../plan";
import { World } from "../world/World";
import { buildWorldData, createWorldCache } from "../world/worldData";
import { shortCopyFor } from "./shortCopy";
import "./short.css";

type Props = Pick<Controls, "acts" | "prompt" | "write" | "openPart"> & {
  requested: ShortStopId | null;
  reader: Controls & { choice: { slot: number; head: number } | null };
  views: Views;
  retry: () => void;
};

/** 12-stop short walk built around one persistent 3D world. */
export function ShortWalk({ requested, reader, views, retry, ...controls }: Props) {
  const j = useJourney();
  const sketch = useSketch(j);
  const { pieces, looks } = sketch;
  const choice = reader.choice && reader.choice.slot < j.nLayers && reader.choice.head < j.model.heads ? reader.choice : null;
  const opened = useMemo(() => {
    if (!choice) return clearestLook(j.nLayers, j.flow.pos, pieces, looks);
    const { slot, head } = choice;
    const top = j.inside?.slot === slot ? j.inside.heads.find((h) => h.head === head)?.top : null;
    return { slot, head, i: top?.i ?? j.flow.pos, w: top?.w ?? 0 };
  }, [choice, j.nLayers, j.flow, j.inside, pieces, looks]);

  useLayoutEffect(() => {
    if (j.locked || !j.nLayers) return;
    if (j.slot !== opened.slot) j.setSlot(opened.slot);
    if (j.head !== opened.head) j.setHead(opened.head);
  }, [j, opened]);

  const infoHas = {
    chat: Boolean(j.turns),
    several: j.flow.tokens.length > 1,
    rope: j.model.rope && j.inside?.rope.enabled !== false,
    learnedPlaces: j.model.learnedPlaces,
    norm: j.inside?.norm1.enabled !== false,
    causal: j.inside?.mask.causal !== false,
    attention: Boolean(j.flow.looks && j.flow.looks.heads),
    neurons: j.inside ? j.inside.mlp.kind !== "other" : true,
    below: opened.slot > 0,
    heads: j.model.heads > 1,
  };
  const stops = useMemo(() => shortStopsFor(infoHas), [JSON.stringify(infoHas)]);
  const fullSteps = useMemo(() => stepsFor(infoHas), [JSON.stringify(infoHas)]);
  const stopIdx = shortPlaceIn(stops, requested ?? savedShortStop());
  const stop = stops[stopIdx] ?? stops[0];

  // Fetch lazy details appropriate for the active stop.
  const dataStep: StepId = stop.telling;
  const W = useWalk(j, opened, dataStep, sketch, { ...controls, ...reader, custom: !!choice });
  const cacheRef = useRef(createWorldCache());
  const worldData = useMemo(() => buildWorldData(W, cacheRef.current), [W]);
  const copy = useMemo(() => shortCopyFor(stop.id, W, worldData), [stop.id, W, worldData]);

  const [draft, setDraft] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const headlineRef = useRef<HTMLHeadingElement>(null);

  useLayoutEffect(() => {
    if (location.hash !== shortHash(stop.id)) {
      history.replaceState(history.state, "", shortHash(stop.id));
    }
    saveMode("short");
    saveShortStop(stop.id);
    setDraft(null);
  }, [stop.id]);

  // Move keyboard focus smoothly when changing stops without pulling the page away.
  useEffect(() => {
    headlineRef.current?.focus({ preventScroll: true });
  }, [stop.id]);

  const prev = stops[stopIdx - 1];
  const next = stops[stopIdx + 1];

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.altKey || e.metaKey || e.ctrlKey || e.shiftKey) return;
      const el = e.target as HTMLElement;
      if (el.isContentEditable || el.closest?.('input,select,textarea,[role="slider"],[role="dialog"],.w-scene')) return;
      const to = e.key === "ArrowLeft" ? prev : e.key === "ArrowRight" ? next : null;
      if (to) {
        e.preventDefault();
        location.hash = shortHash(to.id);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [prev, next]);

  const openFullStep = (stepId: StepId) => {
    const hash = walkHash(stepId);
    saveFromShort(stop.id);
    history.pushState({ fromShort: stop.id }, "", hash);
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  };

  const switchToEvery = () => {
    clearFromShort();
    saveMode("walk");
    location.hash = walkHash(stop.telling);
  };

  const handleAddToken = async () => {
    if (adding || !W.acts.canAdd) return;
    setAdding(true);
    try {
      await W.acts.add();
      location.hash = shortHash(stops[0].id);
    } finally {
      setAdding(false);
    }
  };

  const isEnd = endState(W.j) === "closed";
  const isFull = W.j.full !== null;
  const FallbackView = views[stop.telling]?.picture;
  const modeSwitch = (
    <nav className="ws-modes" aria-label="Walk length">
      <a href={shortHash(stop.id)} aria-current="page">Short walk · {stops.length} stops</a>
      <button type="button" onClick={switchToEvery}>Every step · {fullSteps.length}</button>
    </nav>
  );

  return (
    <section className="w-root ws-root" data-short-stop={stop.id} aria-label="Short walk">
      <header className="ws-top">
        <p className="ws-count" data-testid="short-progress">
          <b>Stop {stopIdx + 1} of {stops.length}</b>
        </p>
        <div className="ws-top-modes">{modeSwitch}</div>
        <details className="ws-menu">
          <summary>Menu</summary>
          <div>
            {modeSwitch}
            <button type="button" className="w-quiet" onClick={() => controls.openPart("transformer")}>Open Map</button>
            {stopIdx > 0 && <a className="w-again" href={shortHash(stops[0].id)}>Start again</a>}
          </div>
        </details>
      </header>

      {W.error && !j.locked && (
        <p role="alert" className="ws-alert">
          Some numbers couldn’t be loaded. {W.error}{" "}
          <button type="button" className="w-quiet" onClick={retry}>Try again</button>
        </p>
      )}

      <div className="ws-stage-wrap">
        <World
          data={worldData}
          pose={stop.pose}
          className="ws-world"
          fallback={
            <div className="ws-flat-fallback" data-short-fallback={stop.telling}>
              {FallbackView ? <FallbackView W={W} /> : <p className="ws-no3d">Flat view unavailable.</p>}
            </div>
          }
        />
      </div>

      <div className="ws-say">
        <h1 ref={headlineRef} tabIndex={-1}>{copy.title}</h1>
        <p className="ws-line" aria-live="polite">{copy.line}</p>

        <div className="ws-meta">
          <ul className="ws-stats" aria-label="Real numbers">
            {copy.stats.map((s) => <li key={s}>{s}</li>)}
          </ul>

          {stop.id === "job" && (
            <div className="ws-inline-tools">
              <div className="ws-mobile-switch">{modeSwitch}</div>
              {draft === null ? (
                <button type="button" className="ws-pill-btn" disabled={W.acts.busy} onClick={() => setDraft(W.prompt)}>
                  Write your own
                </button>
              ) : (
                <form
                  className="ws-write-form"
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (draft.trim()) {
                      W.write(draft.trim());
                      setDraft(null);
                    }
                  }}
                >
                  <input
                    type="text"
                    value={draft}
                    dir="auto"
                    aria-label="Write your own text"
                    onChange={(e) => setDraft(e.target.value)}
                    autoFocus
                  />
                  <button type="submit" className="ws-pill-btn primary" disabled={W.acts.busy || !draft.trim()}>Try it</button>
                  <button type="button" className="w-quiet" onClick={() => setDraft(null)}>Cancel</button>
                </form>
              )}
            </div>
          )}

          {stop.id === "again" && (
            <div className="ws-inline-tools">
              <a className="w-quiet" href={shortHash(stops[0].id)}>Start again</a>
              {isEnd && <span className="ws-status" role="status">Reply finished (end marker).</span>}
              {isFull && <span className="ws-status" role="status">Text is full ({W.j.full} places).</span>}
            </div>
          )}
        </div>

        <details className="ws-deeper">
          <summary>Look closer ({stop.liveSteps.length})</summary>
          <ul>
            {stop.liveSteps.map((s) => {
              const v = views[s.id];
              const tech = v?.term(W) ?? s.id;
              const plain = v?.plain?.(W);
              return (
                <li key={s.id}>
                  <button type="button" onClick={() => openFullStep(s.id)}>
                    {plain && plain !== tech ? <>{plain} <span className="w-step-tech">· {tech}</span></> : tech}
                  </button>
                </li>
              );
            })}
          </ul>
        </details>
      </div>

      <nav className="ws-move" aria-label="Move between stops">
        <a
          className={`ws-btn ws-back${prev ? "" : " is-disabled"}`}
          href={prev ? shortHash(prev.id) : undefined}
          aria-disabled={!prev}
          tabIndex={prev ? undefined : -1}
        >
          Back
        </a>
        <div className="ws-dots" role="group" aria-label="Stops">
          {stops.map((s, i) => (
            <a
              key={s.id}
              href={shortHash(s.id)}
              aria-current={i === stopIdx ? "step" : undefined}
              aria-label={`Stop ${i + 1}: ${shortCopyFor(s.id, W, worldData).title}`}
            >
              <i />
            </a>
          ))}
        </div>
        {next ? (
          <a className="ws-btn ws-next" href={shortHash(next.id)}>Next</a>
        ) : !isEnd && !isFull ? (
          <button
            type="button"
            className="ws-btn ws-next"
            data-action="short-add-token"
            disabled={!W.acts.canAdd || adding}
            onClick={handleAddToken}
          >
            {adding ? "Adding…" : "Add the token"}
          </button>
        ) : (
          <a className="ws-btn ws-next" href={shortHash(stops[0].id)}>Start again</a>
        )}
      </nav>
    </section>
  );
}
