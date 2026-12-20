import React, { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { GLOSSARY } from "../glossary";
import { useLab } from "../store";

// Singleton coordination: only one info popover is open at a time.
let activeCloser: (() => void) | null = null;
function claimActive(closeFn: () => void) {
  if (activeCloser && activeCloser !== closeFn) activeCloser();
  activeCloser = closeFn;
}
function releaseActive(closeFn: () => void) {
  if (activeCloser === closeFn) activeCloser = null;
}

export function Info({ term }: { term: string }) {
  const entry = GLOSSARY[term];
  const popId = useId();
  const btnRef = useRef<HTMLButtonElement>(null);
  const popRef = useRef<HTMLDivElement>(null);
  const learnBtnRef = useRef<HTMLButtonElement>(null);
  const openedByKeyRef = useRef(false);
  const hoverTimer = useRef<number | null>(null);
  const leaveTimer = useRef<number | null>(null);
  const [open, setOpen] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number; ready: boolean }>({ top: -9999, left: -9999, ready: false });

  useEffect(() => {
    if (!entry && import.meta.env.DEV) {
      console.warn(`[Info] Missing glossary term: "${term}"`);
    }
  }, [entry, term]);

  const clearTimers = () => {
    if (hoverTimer.current !== null) {
      window.clearTimeout(hoverTimer.current);
      hoverTimer.current = null;
    }
    if (leaveTimer.current !== null) {
      window.clearTimeout(leaveTimer.current);
      leaveTimer.current = null;
    }
  };

  const closeRef = useRef<() => void>(() => {});
  closeRef.current = () => {
    clearTimers();
    openedByKeyRef.current = false;
    setOpen(false);
    setPinned(false);
    releaseActive(closeStable);
  };
  const closeStable = useRef(() => closeRef.current()).current;

  useEffect(() => () => {
    clearTimers();
    releaseActive(closeStable);
  }, [closeStable]);

  // Reposition popover so it stays within viewport and flips above/left as needed.
  useLayoutEffect(() => {
    if (!open) {
      setPos({ top: -9999, left: -9999, ready: false });
      return;
    }
    const update = () => {
      const btn = btnRef.current;
      const pop = popRef.current;
      if (!btn || !pop) return;
      const r = btn.getBoundingClientRect();
      const pr = pop.getBoundingClientRect();
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const pad = 12;
      const gap = 8;

      let top = r.bottom + gap;
      if (top + pr.height > vh - pad) {
        const above = r.top - pr.height - gap;
        top = above >= pad ? above : Math.max(pad, vh - pr.height - pad);
      }

      let left = r.left;
      if (left + pr.width > vw - pad) {
        const flipped = r.right - pr.width;
        left = flipped >= pad ? flipped : Math.max(pad, vw - pr.width - pad);
      }
      if (left < pad) left = pad;

      setPos({ top, left, ready: true });
    };
    update();
    window.addEventListener("resize", update);
    window.addEventListener("scroll", update, true);
    return () => {
      window.removeEventListener("resize", update);
      window.removeEventListener("scroll", update, true);
    };
  }, [open, term]);

  // When opened via keyboard, move focus into the popover (preferring the "Learn more" link).
  useEffect(() => {
    if (!open || !pos.ready || !openedByKeyRef.current) return;
    openedByKeyRef.current = false;
    if (learnBtnRef.current) {
      learnBtnRef.current.focus();
    } else {
      popRef.current?.focus();
    }
  }, [open, pos.ready]);

  // Escape & outside click handlers
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        closeStable();
        btnRef.current?.focus();
      }
    };
    const onDown = (e: MouseEvent) => {
      const t = e.target as Node | null;
      if (!t) return;
      if (btnRef.current?.contains(t) || popRef.current?.contains(t)) return;
      closeStable();
    };
    document.addEventListener("keydown", onKey, true);
    document.addEventListener("mousedown", onDown, true);
    return () => {
      document.removeEventListener("keydown", onKey, true);
      document.removeEventListener("mousedown", onDown, true);
    };
  }, [open, closeStable]);

  if (!entry) return null;

  const openPreview = () => {
    claimActive(closeStable);
    setOpen(true);
  };

  const onBtnClick = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    clearTimers();
    if (open && pinned) {
      closeStable();
    } else {
      openedByKeyRef.current = e.detail === 0;
      claimActive(closeStable);
      setOpen(true);
      setPinned(true);
    }
  };

  const onEnter = () => {
    if (leaveTimer.current !== null) {
      window.clearTimeout(leaveTimer.current);
      leaveTimer.current = null;
    }
    if (!open) {
      hoverTimer.current = window.setTimeout(() => {
        hoverTimer.current = null;
        openPreview();
      }, 300);
    }
  };

  const onLeave = () => {
    if (hoverTimer.current !== null) {
      window.clearTimeout(hoverTimer.current);
      hoverTimer.current = null;
    }
    if (!pinned && open) {
      leaveTimer.current = window.setTimeout(() => {
        leaveTimer.current = null;
        closeStable();
      }, 120);
    }
  };

  const goLearn = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const id = entry.learn;
    closeStable();
    if (!id) return;
    useLab.getState().setTab("learn");
    window.setTimeout(() => {
      const el = document.getElementById(`concept-${id}`);
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "center" });
        el.classList.add("concept-flash");
        window.setTimeout(() => el.classList.remove("concept-flash"), 1400);
      }
    }, 80);
  };

  return (
    <>
      <button
        ref={btnRef}
        type="button"
        className={`info-btn${open ? " open" : ""}`}
        aria-label={`What is ${entry.title}?`}
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-controls={open ? popId : undefined}
        aria-describedby={open ? popId : undefined}
        onClick={onBtnClick}
        onMouseEnter={onEnter}
        onMouseLeave={onLeave}
      >
        i
      </button>
      {open &&
        createPortal(
          <div
            id={popId}
            ref={popRef}
            tabIndex={-1}
            className="info-popover"
            role="dialog"
            aria-label={entry.title}
            style={{ top: pos.top, left: pos.left, visibility: pos.ready ? "visible" : "hidden" }}
            onMouseEnter={onEnter}
            onMouseLeave={onLeave}
          >
            <h4>{entry.title}</h4>
            <p>{entry.what}</p>
            {entry.up && (
              <p>
                <b>Turn it up:</b> {entry.up}
              </p>
            )}
            {entry.down && (
              <p>
                <b>Turn it down:</b> {entry.down}
              </p>
            )}
            {entry.why && (
              <p>
                <b>Why it matters:</b> {entry.why}
              </p>
            )}
            {entry.example && (
              <p className="muted">
                <b>Example:</b> {entry.example}
              </p>
            )}
            {entry.learn && (
              <button ref={learnBtnRef} type="button" className="info-learn" onClick={goLearn}>
                Learn more →
              </button>
            )}
          </div>,
          document.body,
        )}
    </>
  );
}
