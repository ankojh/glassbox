import React, { useMemo, useRef, useState } from "react";
import { useSketch, useWalk, type Controls } from "../data";
import { useJourney } from "../../journey/data";
import { clearestLook } from "../plan";
import type { useReader } from "../Walk";
import { World } from "./World";
import { buildWorldData, createWorldCache } from "./worldData";
import type { WorldHandle } from "./createWorld";

const POSE_NAMES = [
  "1 Job",
  "2 Tokens",
  "3 Lists",
  "4 Alone",
  "5 Layers",
  "6 Look",
  "7 Add",
  "8 Think",
  "9 Every",
  "10 Chances",
  "11 Pick",
  "12 Join",
];

type Props = Pick<Controls, "acts" | "prompt" | "write" | "openPart"> & {
  reader: ReturnType<typeof useReader>;
};

/** Hidden builder view (`#flow/world-check`) for inspecting all 12 poses and mid-flight timing. Remove after ticket 07. */
export function WorldCheck({ reader, acts, prompt, write, openPart }: Props) {
  const j = useJourney();
  const sketch = useSketch(j);
  const opened = useMemo(() => clearestLook(j.nLayers, j.flow.pos, sketch.pieces, sketch.looks), [j.nLayers, j.flow.pos, sketch.pieces, sketch.looks]);
  const [pose, setPose] = useState(0);
  const [rowSeen, setRowSeen] = useState<number | null>(null);
  const [stats, setStats] = useState({ frames: 0, lastMs: 0, maxMs: 0, active: false });
  const cacheRef = useRef(createWorldCache());
  const handleRef = useRef<WorldHandle | null>(null);

  // Ask Walk for the right chapter's lazy data depending on the inspected pose.
  const stepId = pose <= 3 ? "ids" : pose <= 6 ? "shares" : pose === 7 ? "answers" : pose <= 10 ? "chances" : "append";
  const W = useWalk(j, opened, stepId, sketch, { ...reader, acts, prompt, write, openPart, custom: false });
  const data = useMemo(() => buildWorldData(W, cacheRef.current), [W]);

  const pollStats = () => {
    if (handleRef.current) setStats(handleRef.current.stats());
  };

  return (
    <div style={{ display: "grid", gap: 14, padding: 12 }} data-world-check="1">
      <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
        <strong>World check</strong>
        <span style={{ fontSize: 13, opacity: 0.75 }}>
          Pose {pose + 1}/12 · row {rowSeen ?? "–"} · frames {stats.frames} · last {stats.lastMs.toFixed(1)} ms · max {stats.maxMs.toFixed(1)} ms
        </span>
        {data.countLabel && <span style={{ fontSize: 13, opacity: 0.75 }}>({data.countLabel} tokens)</span>}
        {data.experts && <span style={{ fontSize: 13, opacity: 0.75 }}>({data.experts.topK ?? "?"} of {data.experts.count} experts)</span>}
      </div>
      <World
        data={data}
        pose={pose}
        onRow={setRowSeen}
        onHandle={(h) => {
          handleRef.current = h;
          (window as unknown as { __worldCheck?: WorldHandle | null }).__worldCheck = h;
        }}
      />
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
        {POSE_NAMES.map((name, i) => (
          <button
            key={name}
            type="button"
            className="btn sm"
            aria-pressed={pose === i}
            onClick={() => { setPose(i); window.setTimeout(pollStats, 250); }}
          >
            {name}
          </button>
        ))}
        <button type="button" className="btn sm" onClick={pollStats}>Stats</button>
      </div>
    </div>
  );
}
