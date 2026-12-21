import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export type SelectionSource = "scene" | "table" | "external" | "clear" | "scope";
export type SelectionMeta = { additive: boolean; source: SelectionSource };

export type ViewportSelection = {
  selectedIds: string[];
  primaryId: string | null;
  select: (id: string, additive: boolean, source?: SelectionSource) => void;
  clear: (source?: SelectionSource) => void;
  scopeNotice: string | null;
  setScopeNotice: (notice: string | null) => void;
};

/**
 * Shared multi-selection model bound to a data scope. Primary selection drives
 * the linked crosshair and table; stable item IDs let a selection survive a
 * revision/plan change when the same slot/token still exists, or clear with a
 * visible notice when it does not.
 */
export function useViewportSelection(opts: {
  scopeKey: string;
  items: { id: string }[];
  externalPrimaryId?: string | null;
  onPrimaryChange?: (id: string | null, meta: SelectionMeta) => void;
}): ViewportSelection {
  const ids = useMemo(() => new Set(opts.items.map((it) => it.id)), [opts.items]);
  const initialExt = opts.externalPrimaryId !== undefined && opts.externalPrimaryId !== null && ids.has(opts.externalPrimaryId)
    ? opts.externalPrimaryId
    : null;
  const [selectedIds, setSelectedIds] = useState<string[]>(initialExt ? [initialExt] : []);
  const [primaryId, setPrimaryId] = useState<string | null>(initialExt);
  const [scopeNotice, setScopeNotice] = useState<string | null>(null);

  const selectedRef = useRef(selectedIds);
  const primaryRef = useRef(primaryId);
  const idsRef = useRef(ids);
  const scopeRef = useRef(opts.scopeKey);
  const extRef = useRef(opts.externalPrimaryId);
  const lastNotifiedRef = useRef<string | null | undefined>(undefined);
  const callbackRef = useRef(opts.onPrimaryChange);
  idsRef.current = ids;
  callbackRef.current = opts.onPrimaryChange;

  const apply = useCallback((nextIds: string[], nextPrimary: string | null, meta: SelectionMeta, notify = true) => {
    const prevPrimary = primaryRef.current;
    const sameIds = nextIds.length === selectedRef.current.length && nextIds.every((x, i) => x === selectedRef.current[i]);
    if (!sameIds) {
      selectedRef.current = nextIds;
      setSelectedIds(nextIds);
    }
    if (nextPrimary !== prevPrimary) {
      primaryRef.current = nextPrimary;
      setPrimaryId(nextPrimary);
      if (notify) {
        lastNotifiedRef.current = nextPrimary;
        callbackRef.current?.(nextPrimary, meta);
      }
    }
  }, []);

  // Sync external primary selection (store / parent state) into the local model.
  useEffect(() => {
    const currentExt = opts.externalPrimaryId;
    if (currentExt === undefined) return;
    const extChanged = currentExt !== extRef.current;
    extRef.current = currentExt;
    if (!extChanged) {
      if (currentExt !== null && idsRef.current.has(currentExt)
        && (primaryRef.current === null || !idsRef.current.has(primaryRef.current))) {
        apply([currentExt], currentExt, { additive: false, source: "external" }, false);
      }
      return;
    }
    // Echo of our own onPrimaryChange notification: keep any multi-selection.
    if (lastNotifiedRef.current === currentExt) {
      lastNotifiedRef.current = undefined;
      if (currentExt !== null && idsRef.current.has(currentExt) && primaryRef.current !== currentExt) {
        apply([currentExt], currentExt, { additive: false, source: "external" }, false);
      }
      return;
    }
    if (currentExt === null) {
      if (selectedRef.current.length || primaryRef.current !== null) {
        apply([], null, { additive: false, source: "external" }, false);
      }
      return;
    }
    if (!idsRef.current.has(currentExt)) {
      // External target is not in the current item set (for example while new
      // revision data is loading); wait for items to catch up without keeping
      // an unrelated selection.
      if (selectedRef.current.length || primaryRef.current !== null) {
        apply([], null, { additive: false, source: "external" }, false);
      }
      return;
    }
    if (primaryRef.current !== currentExt || selectedRef.current.length !== 1 || selectedRef.current[0] !== currentExt) {
      apply([currentExt], currentExt, { additive: false, source: "external" }, false);
    }
  }, [opts.externalPrimaryId, ids, apply]);

  // Reconcile selection with item-list/scope changes using stable IDs.
  useEffect(() => {
    const scopeChanged = opts.scopeKey !== scopeRef.current;
    scopeRef.current = opts.scopeKey;
    const idSet = idsRef.current;
    const prevIds = selectedRef.current;
    const filtered = prevIds.filter((id) => idSet.has(id));
    const prevPrimary = primaryRef.current;
    const nextPrimary = prevPrimary && idSet.has(prevPrimary) ? prevPrimary : (filtered[0] ?? null);
    if (filtered.length !== prevIds.length || nextPrimary !== prevPrimary) {
      if (scopeChanged) {
        if (nextPrimary && prevPrimary && filtered.includes(prevPrimary)) {
          setScopeNotice(`Selection kept across scope change (stable id ${prevPrimary})`);
        } else if (prevIds.length && !nextPrimary) {
          setScopeNotice("Selection cleared: selected item is not in the new revision/plan");
        } else {
          setScopeNotice("Selection updated: missing items removed for the new revision/plan");
        }
      } else {
        setScopeNotice((cur) => (nextPrimary ? cur : prevIds.length ? "Selection cleared: item is not in the current data" : cur));
      }
      apply(filtered, nextPrimary, { additive: false, source: "scope" }, true);
    } else if (scopeChanged) {
      setScopeNotice(filtered.length ? "Selection preserved across scope change (stable id)" : null);
    }
  }, [ids, opts.scopeKey, apply]);

  const select = useCallback((id: string, additive: boolean, source: SelectionSource = "scene") => {
    if (!idsRef.current.has(id)) return;
    const cur = selectedRef.current;
    let nextIds: string[];
    let nextPrimary: string | null;
    if (additive) {
      if (cur.includes(id)) {
        nextIds = cur.filter((x) => x !== id);
        nextPrimary = primaryRef.current === id ? (nextIds[nextIds.length - 1] ?? null) : primaryRef.current;
      } else {
        nextIds = [...cur, id];
        nextPrimary = id;
      }
    } else {
      nextIds = [id];
      nextPrimary = id;
    }
    apply(nextIds, nextPrimary, { additive, source }, true);
  }, [apply]);

  const clear = useCallback((source: SelectionSource = "clear") => {
    if (selectedRef.current.length || primaryRef.current !== null) {
      apply([], null, { additive: false, source }, true);
    }
  }, [apply]);

  return { selectedIds, primaryId, select, clear, scopeNotice, setScopeNotice };
}
