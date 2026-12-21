import React from "react";

type Coord = { chunk_id: string; x: number; y: number };
type AnyRec = Record<string, any>;

function num(v: any): string {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(4) : "—";
}

export function NeighborhoodPlot({
  neighborhood,
  chunks,
  includedIds,
  excludedIds,
  selectedChunkId,
  onSelect,
  activeScores,
}: {
  neighborhood: AnyRec | null | undefined;
  chunks: AnyRec[];
  includedIds: string[];
  excludedIds: string[];
  selectedChunkId: string | null;
  onSelect: (chunkId: string) => void;
  activeScores: Record<string, number>;
}) {
  const coords: Coord[] = Array.isArray(neighborhood?.coordinates) ? neighborhood.coordinates : [];
  const byId = React.useMemo(() => new Map(chunks.map((c) => [String(c.chunk_id), c])), [chunks]);
  if (coords.length === 0) {
    return (
      <div className="empty small" data-testid="retrieval-plot-empty">
        {chunks.length === 0
          ? "The index has no chunks, so there is no neighborhood to plot."
          : "No neighborhood coordinates are available for this index."}
      </div>
    );
  }
  const W = 560, H = 300, PAD = 42;
  const xs = coords.map((c) => Number(c.x) || 0);
  const ys = coords.map((c) => Number(c.y) || 0);
  let minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  let spanX = maxX - minX, spanY = maxY - minY;
  if (!Number.isFinite(spanX) || spanX < 1e-9) { const m = (minX + maxX) / 2; minX = m - 1; maxX = m + 1; spanX = 2; }
  if (!Number.isFinite(spanY) || spanY < 1e-9) { const m = (minY + maxY) / 2; minY = m - 1; maxY = m + 1; spanY = 2; }
  const px = (x: number) => PAD + ((x - minX) / spanX) * (W - 2 * PAD);
  const py = (y: number) => H - PAD - ((y - minY) / spanY) * (H - 2 * PAD);
  const includedSet = new Set(includedIds);
  const excludedSet = new Set(excludedIds);
  return (
    <div className="retr-plot-wrap" data-testid="retrieval-neighborhood-plot-wrap">
      <svg
        className="retr-plot"
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label="Clickable chunk neighborhood plot projected from pooled chunk embeddings"
        data-testid="retrieval-neighborhood-plot"
      >
        <line x1={PAD} y1={H - PAD} x2={W - PAD} y2={H - PAD} stroke="var(--border-strong, #94a3b8)" strokeWidth={1} />
        <line x1={PAD} y1={PAD} x2={PAD} y2={H - PAD} stroke="var(--border-strong, #94a3b8)" strokeWidth={1} />
        <text x={W / 2} y={H - 10} textAnchor="middle" fontSize={11} fill="currentColor" opacity={0.7}>
          {neighborhood?.axes?.[0] ?? "pc1"} ({(Number(neighborhood?.explained_variance_ratio?.[0] ?? 0) * 100).toFixed(1)}% variance)
        </text>
        <text x={14} y={H / 2} textAnchor="middle" fontSize={11} fill="currentColor" opacity={0.7} transform={`rotate(-90 14 ${H / 2})`}>
          {neighborhood?.axes?.[1] ?? "pc2"} ({(Number(neighborhood?.explained_variance_ratio?.[1] ?? 0) * 100).toFixed(1)}% variance)
        </text>
        {coords.map((c) => {
          const cid = String(c.chunk_id);
          const chunk = byId.get(cid);
          const included = includedSet.has(cid);
          const excluded = excludedSet.has(cid);
          const selected = selectedChunkId === cid;
          const cx = px(Number(c.x) || 0);
          const cy = py(Number(c.y) || 0);
          const fill = selected ? "#f07a1a" : excluded ? "#94a3b8" : included ? "#2563eb" : "#64748b";
          const score = activeScores[cid];
          const title = `${cid} · ${chunk?.source ?? "unknown source"} · chars ${chunk?.char_start ?? "?"}-${chunk?.char_end ?? "?"} · ${included ? "in prompt selection" : excluded ? "excluded" : "not included"}${score !== undefined ? ` · active score ${num(score)}` : ""} · click to select`;
          return (
            <g key={cid} className="retr-plot-point">
              <title>{title}</title>
              {selected && <circle cx={cx} cy={cy} r={13} fill="none" stroke="#f07a1a" strokeWidth={2} style={{ pointerEvents: "none" }} />}
              <circle cx={cx} cy={cy} r={16} fill="transparent" onClick={() => onSelect(cid)} style={{ cursor: "pointer" }} />
              <circle
                cx={cx}
                cy={cy}
                r={selected ? 8 : 6}
                fill={fill}
                stroke={included ? "#1e3a8a" : "none"}
                strokeWidth={included ? 2 : 0}
                role="button"
                tabIndex={0}
                aria-label={`Select ${cid}`}
                aria-pressed={selected}
                data-testid={`retrieval-point-${cid}`}
                data-selected={selected ? "1" : "0"}
                data-included={included ? "1" : "0"}
                onClick={() => onSelect(cid)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onSelect(cid);
                  }
                }}
                style={{ cursor: "pointer" }}
              />
              <text x={cx + 11} y={cy + 4} fontSize={10} fill="currentColor" style={{ pointerEvents: "none" }} fontFamily="var(--mono)">
                {cid.replace(/^chunk-/, "c")}
              </text>
            </g>
          );
        })}
      </svg>
      <div className="retr-plot-legend small">
        <span><i className="dot" style={{ background: "#2563eb" }} /> selected for prompt</span>
        <span><i className="dot" style={{ background: "#94a3b8" }} /> excluded / omitted</span>
        <span><i className="dot" style={{ background: "#f07a1a" }} /> clicked selection</span>
        <span className="faint">click any point to select it for source-to-attention links</span>
      </div>
      {neighborhood?.note && <div className="small faint" style={{ padding: "0 10px 8px" }}>{neighborhood.note}</div>}
    </div>
  );
}
