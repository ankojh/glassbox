import React from "react";
import type { ControlSnapshot, ControlState } from "../control";

export function fmtNumber(v: number): string {
  if (Number.isInteger(v)) return String(v);
  if (!Number.isFinite(v)) return String(v);
  const abs = Math.abs(v);
  if (abs !== 0 && (abs < 1e-4 || abs >= 1e7)) return v.toExponential(4);
  return Number(v.toFixed(6)).toString();
}

export function showWs(s: string): string {
  if (!s) return "∅";
  return s.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "⇥");
}

export function fmtBytes(n: number | null | undefined): string {
  if (n == null || !Number.isFinite(n)) return "–";
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(2)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
}

export function fmtMs(n: number | null | undefined): string {
  if (n == null || !Number.isFinite(n)) return "–";
  return `${fmtNumber(n)} ms`;
}

export function fmtClock(ts: number): string {
  try {
    return new Date(ts).toLocaleTimeString([], { hour12: false });
  } catch {
    return String(ts);
  }
}

export function PrimitiveValue({ value }: { value: any }) {
  if (value === null) return <span className="dbg-null">null</span>;
  if (value === undefined) return <span className="dbg-null">—</span>;
  if (typeof value === "boolean") return <span className="dbg-bool">{String(value)}</span>;
  if (typeof value === "number") {
    return (
      <span className="dbg-num" title={String(value)}>
        {fmtNumber(value)}
      </span>
    );
  }
  if (typeof value === "string") {
    return <span className="dbg-str">{value === "" ? "(empty)" : value}</span>;
  }
  return <span>{String(value)}</span>;
}

export function ValueTree({ value, depth = 0 }: { value: any; depth?: number }) {
  if (value === null || value === undefined || typeof value !== "object") return <PrimitiveValue value={value} />;
  if (Array.isArray(value)) {
    if (value.length === 0) return <span className="dbg-null">[]</span>;
    const allPrimitive = value.every((x) => x === null || typeof x !== "object");
    if (allPrimitive) {
      return (
        <span className="dbg-array">
          [
          {value.map((x, i) => (
            <React.Fragment key={i}>
              {i > 0 ? ", " : null}
              <PrimitiveValue value={x} />
            </React.Fragment>
          ))}
          ]
        </span>
      );
    }
    if (depth > 2 || value.length > 24) {
      return (
        <details className="dbg-nested">
          <summary>
            {value.length} item{value.length === 1 ? "" : "s"}
          </summary>
          <pre className="dbg-pre">{JSON.stringify(value, null, 1).slice(0, 6000)}</pre>
        </details>
      );
    }
    return (
      <div className="dbg-arr">
        {value.map((x, i) => (
          <div className="dbg-arr-row" key={i}>
            <span className="dbg-idx">[{i}]</span>
            <ValueTree value={x} depth={depth + 1} />
          </div>
        ))}
      </div>
    );
  }
  const entries = Object.entries(value);
  if (!entries.length) return <span className="dbg-null">{"{}"}</span>;
  if (depth > 3) {
    return (
      <details className="dbg-nested">
        <summary>
          {entries.length} field{entries.length === 1 ? "" : "s"}
        </summary>
        <pre className="dbg-pre">{JSON.stringify(value, null, 1).slice(0, 6000)}</pre>
      </details>
    );
  }
  return (
    <dl className="dbg-kv">
      {entries.map(([k, v]) => (
        <React.Fragment key={k}>
          <dt>{k}</dt>
          <dd>
            <ValueTree value={v} depth={depth + 1} />
          </dd>
        </React.Fragment>
      ))}
    </dl>
  );
}

export function Fields({ items }: { items: { label: string; value: any; mono?: boolean; title?: string }[] }) {
  return (
    <dl className="dbg-fields">
      {items.map((it) => (
        <React.Fragment key={it.label}>
          <dt>{it.label}</dt>
          <dd className={it.mono ? "num" : undefined} title={it.title}>
            {it.value === null || it.value === undefined || typeof it.value === "string" || typeof it.value === "number" || typeof it.value === "boolean" ? (
              <PrimitiveValue value={it.value} />
            ) : (
              it.value
            )}
          </dd>
        </React.Fragment>
      ))}
    </dl>
  );
}

const STATE_TONE: Record<ControlState, string> = {
  ready: "accent",
  running: "warn",
  pause_requested: "warn",
  paused: "accent",
  complete: "ok",
  cancelled: "ghost",
  failed: "danger",
  expired: "danger",
};

export function StateBadge({ state, closed }: { state: ControlState | string; closed?: boolean }) {
  const tone = STATE_TONE[state as ControlState] ?? "";
  return (
    <span className={`pill dbg-state-pill ${tone ? tone : ""}`} data-state={state}>
      {String(state).replaceAll("_", " ")}
      {closed ? " · closed" : ""}
    </span>
  );
}

export function RevisionStamp({
  snapshot,
  kind,
  prefix,
}: {
  snapshot: ControlSnapshot | null;
  kind: "live" | "recorded" | "progress" | "last";
  prefix?: string;
}) {
  if (!snapshot) return null;
  const label =
    kind === "recorded"
      ? "recorded"
      : kind === "progress"
        ? "status poll · waiting for ack"
        : kind === "last"
          ? "last acknowledged"
          : "live";
  return (
    <span className={`dbg-stamp dbg-stamp-${kind}`} data-revision={snapshot.revision} data-cursor={snapshot.cursor}>
      {prefix ? `${prefix} · ` : ""}
      {label} · rev {snapshot.revision} · cursor {snapshot.cursor}
    </span>
  );
}

export function ValueKindChip({ kind }: { kind?: string | null }) {
  if (!kind) return null;
  const k = String(kind);
  const tone = k === "computed" ? "ok" : k === "derived" ? "accent" : k === "sampled" || k === "manual" ? "ghost" : "";
  return (
    <span className={`pill ${tone}`} title="Where this value came from">
      {k}
    </span>
  );
}

export function PendingBlock({
  title,
  detail,
  tone = "pending",
}: {
  title: string;
  detail?: React.ReactNode;
  tone?: "pending" | "progress";
}) {
  return (
    <div className={`dbg-pending-block ${tone === "progress" ? "dbg-progress-block" : ""}`} role="status">
      <div className="dbg-pending-title">
        <span className="dbg-pulse" aria-hidden="true" />
        {title}
      </div>
      {detail && <div className="dbg-pending-detail">{detail}</div>}
    </div>
  );
}

export function RenderedPromptView({
  rendered,
  wordSpan,
  tokenSpan,
}: {
  rendered: any;
  wordSpan?: [number, number] | null;
  tokenSpan?: [number, number] | null;
}) {
  const text = String(rendered?.rendered_text ?? "");
  if (!text) return <span className="faint">(empty rendered prompt)</span>;
  const segments: any[] = Array.isArray(rendered?.segments) ? rendered.segments : [];
  const clamp = (n: number) => Math.max(0, Math.min(text.length, Number.isFinite(n) ? n : 0));
  const cuts = new Set<number>([0, text.length]);
  for (const s of segments) {
    cuts.add(clamp(Number(s.start)));
    cuts.add(clamp(Number(s.end)));
  }
  for (const span of [wordSpan, tokenSpan]) {
    if (span) {
      cuts.add(clamp(span[0]));
      cuts.add(clamp(span[1]));
    }
  }
  const specialRe = /<\|[^|]+\|>/g;
  let match: RegExpExecArray | null;
  while ((match = specialRe.exec(text))) {
    cuts.add(match.index);
    cuts.add(match.index + match[0].length);
  }
  const sorted = [...cuts].filter((n) => n >= 0 && n <= text.length).sort((a, b) => a - b);
  const nodes: React.ReactNode[] = [];
  for (let i = 0; i < sorted.length - 1; i++) {
    const a = sorted[i];
    const b = sorted[i + 1];
    if (b <= a) continue;
    const chunk = text.slice(a, b);
    const seg = segments.find((s) => a >= Number(s.start) && b <= Number(s.end)) ?? segments.find((s) => a < Number(s.end) && b > Number(s.start));
    const cls = ["dbg-rseg"];
    if (seg && (seg.template || String(seg.kind || "").includes("template"))) cls.push("template");
    else if (seg) cls.push("content");
    if (/^[\s]+$/.test(chunk)) cls.push("ws");
    if (/^<\|[^|]+\|>$/.test(chunk)) cls.push("special");
    if (wordSpan && a < wordSpan[1] && b > wordSpan[0]) cls.push("wordsel");
    if (tokenSpan && a < tokenSpan[1] && b > tokenSpan[0]) cls.push("tokensel");
    nodes.push(
      <span key={`${a}-${b}`} className={cls.join(" ")}>
        {chunk}
      </span>,
    );
  }
  return (
    <pre className="dbg-rendered" aria-label="Rendered prompt text">
      {nodes}
    </pre>
  );
}
