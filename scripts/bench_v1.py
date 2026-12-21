#!/usr/bin/env python3
"""Same-machine default v1 benchmark with tracing disabled (ticket 56).

Uses the active local checkpoint, direct ``Model.forward`` (no hook capture / no
event sink / no trace) and plain ``Session.generate`` on fresh sessions.  Run
before and after runtime changes on the same CPU/threads and compare medians.

    .venv/bin/python scripts/bench_v1.py [--out path.json] [--trials 7]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import torch  # noqa: E402

import server  # noqa: E402
from lab.session import Session  # noqa: E402

PROMPT = "The capital of France is"
LONG_PROMPT = " ".join(["the quick brown fox jumps over the lazy dog"] * 4)
GEN_TOKENS = 8


def _raw_session(rt, prompt: str) -> Session:
    s = Session(rt.model, rt.tok, auto_compose=False)
    s.compose["mode"] = "raw"
    s.compose["raw"] = prompt
    s.set_ids(rt.tok.encode(prompt))
    # deterministic greedy sampling for a stable token path; default v1 math unchanged
    s.sampler.cfg["mode"] = "greedy"
    return s


def _gen_plain(s: Session, n: int) -> list[float]:
    steps = []
    for rec in s.generate(n):
        if rec.get("type") == "token":
            steps.append(float(rec["ms_forward"]))
    return steps


def run(trials: int) -> dict:
    rt = server._DEFAULT_RUNTIME
    assert rt is not None and rt.model is not None and rt.tok is not None
    model, tok = rt.model, rt.tok
    threads = int(torch.get_num_threads())
    warmups = 2

    ids_short = torch.tensor([tok.encode(PROMPT)], dtype=torch.long)
    ids_long = torch.tensor([tok.encode(LONG_PROMPT)], dtype=torch.long)
    pos_short = torch.arange(ids_short.shape[1])
    pos_long = torch.arange(ids_long.shape[1])

    def forward_once(ids, pos):
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.forward(ids, pos, logits="last")
        ms = (time.perf_counter() - t0) * 1000.0
        return ms, out

    for _ in range(warmups):
        forward_once(ids_short, pos_short)
        forward_once(ids_long, pos_long)
        s = _raw_session(rt, PROMPT)
        _gen_plain(s, 2)

    fwd_short, fwd_long, gen_total, gen_prefill, gen_decode, ttft = [], [], [], [], [], []
    traced_flags = []
    for _ in range(trials):
        ms, _ = forward_once(ids_short, pos_short)
        fwd_short.append(ms)
        ms, _ = forward_once(ids_long, pos_long)
        fwd_long.append(ms)

        s = _raw_session(rt, PROMPT)
        t0 = time.perf_counter()
        steps_ms = _gen_plain(s, GEN_TOKENS)
        total = (time.perf_counter() - t0) * 1000.0
        gen_total.append(total)
        if steps_ms:
            gen_prefill.append(steps_ms[0])
            ttft.append(steps_ms[0])
            gen_decode.extend(steps_ms[1:])
        traced_flags.append(s.trace is None and s.trace_dirty)

    def summary(values):
        return {
            "n": len(values),
            "min": min(values),
            "median": statistics.median(values),
            "mean": statistics.mean(values),
            "max": max(values),
            "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
            "values": values,
        }

    return {
        "kind": "v1_baseline_trace_disabled",
        "captured_at": time.time(),
        "host": platform.node(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "threads": threads,
        "interop_threads": int(torch.get_num_interop_threads()),
        "LAB_THREADS_env": os.environ.get("LAB_THREADS"),
        "model": getattr(model, "name", None),
        "model_revision": int(rt.model_revision),
        "prompt_tokens": int(ids_short.shape[1]),
        "long_prompt_tokens": int(ids_long.shape[1]),
        "gen_tokens": GEN_TOKENS,
        "trials": trials,
        "warmups": warmups,
        "trace_never_created": all(traced_flags),
        "ms": {
            "forward_short": summary(fwd_short),
            "forward_long": summary(fwd_long),
            "generate_total": summary(gen_total),
            "ttft_prefill": summary(ttft),
            "decode_forward": summary(gen_decode),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--trials", type=int, default=7)
    args = ap.parse_args()
    res = run(max(1, int(args.trials)))
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
