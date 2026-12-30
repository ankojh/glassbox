import { useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent, MouseEvent } from "react";
import type { ViewportColumn, ViewportItem } from "./types";

const ROW_H = 26;
const VIEW_H = 156;
const OVERSCAN = 6;

export function TableView({
  sceneKind,
  tableLabel,
  items,
  columns,
  selectedIds,
  primaryId,
  onSelect,
  onClearSelection,
  onFocusPrimary,
  derivedLabels = [],
  searchPlaceholder = "filter rows (token, layer, id…)",
}: {
  sceneKind: string;
  tableLabel: string;
  items: ViewportItem[];
  columns: ViewportColumn[];
  selectedIds: string[];
  primaryId: string | null;
  onSelect: (id: string, additive: boolean, source: "table") => void;
  onClearSelection?: () => void;
  onFocusPrimary?: (id?: string) => void;
  derivedLabels?: string[];
  searchPlaceholder?: string;
}) {
  const [query, setQuery] = useState("");
  const [scrollTop, setScrollTop] = useState(0);
  const scrollRef = useRef<HTMLDivElement>(null);
  const gridTemplateColumns = useMemo(
    () => columns.map((c) => c.width ?? "minmax(0, 1fr)").join(" "),
    [columns],
  );
  // The headings and rows share one width, so on a small screen they scroll sideways together.
  const minWidth = useMemo(() => 16 + columns.reduce((sum, c) => sum + (parseFloat(/\d+/.exec(c.width ?? "")?.[0] ?? "") || 72), 0), [columns]);
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter((it) => it.searchText.toLowerCase().includes(q));
  }, [items, query]);
  const selSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const idxById = useMemo(() => {
    const m = new Map<string, number>();
    filtered.forEach((it, i) => m.set(it.id, i));
    return m;
  }, [filtered]);
  const primaryIdx = primaryId ? idxById.get(primaryId) ?? -1 : -1;

  useEffect(() => {
    setScrollTop(0);
    if (scrollRef.current) scrollRef.current.scrollTop = 0;
  }, [query]);

  const scrollToIndex = (idx: number) => {
    const el = scrollRef.current;
    if (!el || idx < 0) return;
    const top = idx * ROW_H;
    const bottom = top + ROW_H;
    let next = el.scrollTop;
    if (top < next) next = top;
    else if (bottom > next + VIEW_H) next = bottom - VIEW_H;
    if (next !== el.scrollTop) {
      el.scrollTop = next;
      setScrollTop(next);
    }
  };

  useEffect(() => {
    if (primaryIdx >= 0) scrollToIndex(primaryIdx);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [primaryId, filtered]);

  const start = Math.max(0, Math.floor(scrollTop / ROW_H) - OVERSCAN);
  const end = Math.min(filtered.length, Math.ceil((scrollTop + VIEW_H) / ROW_H) + OVERSCAN);
  const visible = filtered.slice(start, end);

  const chooseRow = (idx: number, additive: boolean) => {
    const it = filtered[idx];
    if (!it) return;
    onSelect(it.id, additive, "table");
    scrollToIndex(idx);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "Escape") {
      if (!selectedIds.length) return;
      e.preventDefault();
      onClearSelection?.();
      return;
    }
    const len = filtered.length;
    if (!len) return;
    const additive = e.shiftKey || e.ctrlKey || e.metaKey;
    const base = primaryIdx >= 0 ? primaryIdx : 0;
    switch (e.key) {
      case "ArrowDown":
        e.preventDefault();
        chooseRow(primaryIdx < 0 ? 0 : Math.min(len - 1, primaryIdx + 1), additive);
        break;
      case "ArrowUp":
        e.preventDefault();
        chooseRow(primaryIdx < 0 ? len - 1 : Math.max(0, primaryIdx - 1), additive);
        break;
      case "Home":
        e.preventDefault();
        chooseRow(0, additive);
        break;
      case "End":
        e.preventDefault();
        chooseRow(len - 1, additive);
        break;
      case "PageDown": {
        e.preventDefault();
        const step = Math.max(1, Math.floor(VIEW_H / ROW_H));
        chooseRow(Math.min(len - 1, base + step), additive);
        break;
      }
      case "PageUp": {
        e.preventDefault();
        const step = Math.max(1, Math.floor(VIEW_H / ROW_H));
        chooseRow(Math.max(0, base - step), additive);
        break;
      }
      case " ":
        e.preventDefault();
        if (primaryIdx >= 0) chooseRow(primaryIdx, true);
        else chooseRow(0, false);
        break;
      case "Enter":
        e.preventDefault();
        if (primaryIdx >= 0) onFocusPrimary?.(filtered[primaryIdx].id);
        else chooseRow(0, false);
        break;
      default:
        break;
    }
  };

  const handleRowClick = (e: MouseEvent<HTMLDivElement>, id: string) => {
    const additive = e.shiftKey || e.ctrlKey || e.metaKey;
    onSelect(id, additive, "table");
    scrollRef.current?.focus({ preventScroll: true });
  };

  return (
    <div className="vp-table-wrap" data-testid={`vp-table-${sceneKind}`}>
      <div className="vp-table-head">
        <span className="label vp-table-title">{tableLabel}</span>
        <input
          className="input vp-search"
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={searchPlaceholder}
          aria-label={`Filter ${tableLabel} rows`}
          data-testid={`vp-search-${sceneKind}`}
        />
        <span className="faint vp-row-count" data-testid={`vp-row-count-${sceneKind}`}>
          {filtered.length} / {items.length} rows
        </span>
        {derivedLabels.some((d) => !/sample|bounded/i.test(d)) && (
          <span className="pill ghost" title={derivedLabels.filter((d) => !/sample|bounded/i.test(d)).join(" ")}>derived</span>
        )}
        {derivedLabels.some((d) => /sample|bounded/i.test(d)) && (
          <span className="pill warn" title={derivedLabels.filter((d) => /sample|bounded/i.test(d)).join(" ")}>sampled</span>
        )}
        <span className="spacer" />
        {selectedIds.length > 0 && (
          <span className="pill accent" data-testid={`vp-selected-count-${sceneKind}`}>
            {selectedIds.length} selected
          </span>
        )}
        {selectedIds.length > 0 && onClearSelection && (
          <button type="button" className="btn sm ghost" onClick={onClearSelection}>
            Clear selection
          </button>
        )}
      </div>
      <div className="scroll-x"><div style={{ minWidth }}>
      <div className="vp-table-cols" style={{ gridTemplateColumns }} role="presentation">
        {columns.map((c) => (
          <span key={c.key} className={`vp-th${c.align === "right" ? " num" : ""}`} title={c.title ?? c.label}>
            {c.label}
          </span>
        ))}
      </div>
      <div
        className="vp-table-scroll"
        ref={scrollRef}
        tabIndex={0}
        role="grid"
        aria-label={tableLabel}
        aria-rowcount={filtered.length}
        aria-colcount={columns.length}
        data-testid={`vp-grid-${sceneKind}`}
        onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}
        onKeyDown={handleKeyDown}
      >
        {filtered.length === 0 ? (
          <div className="vp-table-empty">No rows match “{query}”.</div>
        ) : (
          <div style={{ height: filtered.length * ROW_H, position: "relative" }}>
            {visible.map((it, j) => {
              const idx = start + j;
              const selected = selSet.has(it.id);
              const primary = it.id === primaryId;
              return (
                <div
                  key={it.id}
                  role="row"
                  aria-selected={selected}
                  aria-rowindex={idx + 1}
                  data-item-id={it.id}
                  data-testid={`vp-row-${sceneKind}-${it.id}`}
                  className={`vp-row${selected ? " sel" : ""}${primary ? " primary" : ""}`}
                  style={{ top: idx * ROW_H, height: ROW_H, gridTemplateColumns }}
                  onClick={(e) => handleRowClick(e, it.id)}
                  onDoubleClick={() => onFocusPrimary?.(it.id)}
                  title={it.label}
                >
                  {it.cells.map((cell, ci) => (
                    <span
                      key={ci}
                      role="gridcell"
                      className={`vp-cell${columns[ci]?.align === "right" ? " num" : ""}`}
                    >
                      {cell}
                    </span>
                  ))}
                </div>
              );
            })}
          </div>
        )}
      </div>
      </div></div>
      <div className="vp-table-foot">
        <span className="faint">
          keys: ↑↓ / PgUp PgDn rows · Shift/⌘ add · Space toggle · Enter focus 3D · Esc clear
        </span>
        <span className="spacer" />
        <span className="faint" data-testid={`vp-primary-label-${sceneKind}`}>
          {primaryId ? items.find((it) => it.id === primaryId)?.label ?? primaryId : "no selection"}
        </span>
      </div>
    </div>
  );
}
