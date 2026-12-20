import React, { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { GLOSSARY } from "../glossary";
import { useLab } from "../store";
import { useReducedMotion } from "../lib/motion";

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
  const reduced = useReducedMotion();
  const btnRef = useRef<HTMLButtonElement>(null);
  const popRef = useRef<HTMLDivElement>(null);
  const learnBtnRef = useRef<HTMLButtonElement>(null);
  const openedByKeyRef = useRef(false);
  const hoverTimer = useRef<number | null>(null);
  const leaveTimer = useRef<number | null>(null);
  const closeTimer = useRef<number | null>(null);
  const [open, setOpen] = useState(false);
  const [closing, setClosing] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number; ox: number; oy: number; ready: boolean }>({
    top: -9999,
    left: -9999,
    ox: 12,
    oy: 0,
    ready: false,
  });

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
    if (closeTimer.current !== null) {
      window.clearTimeout(closeTimer.current);
      closeTimer.current = null;
    }
  };

  const closeRef = useRef<(immediate?: boolean) => void>(() => {});
  closeRef.current = (immediate = false) => {
    clearTimers();
    openedByKeyRef.current = false;
    setPinned(false);
    releaseActive(closeStable);
    if (immediate || reduced || !open) {
      setClosing(false);
      setOpen(false);
      return;
    }
    setClosing(true);
    closeTimer.current = window.setTimeout(() => {
      closeTimer.current = null;
      setClosing(false);
      setOpen(false);
    }, 100);
  };
  const closeStable = useRef(() => closeRef.current(false)).current;

  useEffect(() => () => {
    clearTimers();
    releaseActive(closeStable);
  }, [closeStable]);

  // Reposition popover so it stays within viewport and anchors transform-origin to the icon.
  useLayoutEffect(() => {
    if (!open) {
      setPos({ top: -9999, left: -9999, ox: 12, oy: 0, ready: false });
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

      const ox = Math.max(0, Math.min(pr.width, r.left + r.width / 2 - left));
      const oy = Math.max(0, Math.min(pr.height, r.top + r.height / 2 - top));

      setPos({ top, left, ox, oy, ready: true });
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
    if (!open || closing || !pos.ready || !openedByKeyRef.current) return;
    openedByKeyRef.current = false;
    if (learnBtnRef.current) {
      learnBtnRef.current.focus();
    } else {
      popRef.current?.focus();
    }
  }, [open, closing, pos.ready]);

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
    clearTimers();
    setClosing(false);
    claimActive(closeStable);
    setOpen(true);
  };

  const onBtnClick = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    clearTimers();
    if (open && !closing && pinned) {
      closeStable();
    } else {
      openedByKeyRef.current = e.detail === 0;
      setClosing(false);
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
    if (closing) {
      clearTimers();
      setClosing(false);
      return;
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
    if (!pinned && open && !closing) {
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
    closeRef.current(true);
    if (!id) return;
    useLab.getState().setTab("learn");
    window.setTimeout(() => {
      const el = document.getElementById(`concept-${id}`);
      if (el) {
        el.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
        el.classList.add("concept-flash");
        window.setTimeout(() => el.classList.remove("concept-flash"), 1400);
      }
    }, 80);
  };

  const isShown = open && !closing;

  return (
    <>
      <button
        ref={btnRef}
        type="button"
        className={`info-btn${isShown ? " open" : ""}`}
        aria-label={`What is ${entry.title}?`}
        aria-expanded={isShown}
        aria-haspopup="dialog"
        aria-controls={isShown ? popId : undefined}
        aria-describedby={isShown ? popId : undefined}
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
            className={`info-popover${pos.ready ? (closing ? " closing" : " ready") : ""}`}
            role="dialog"
            aria-label={entry.title}
            style={{
              top: pos.top,
              left: pos.left,
              transformOrigin: `${pos.ox}px ${pos.oy}px`,
              visibility: pos.ready ? "visible" : "hidden",
            }}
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
