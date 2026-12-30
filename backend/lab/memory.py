"""How the server keeps its memory small: weights shared between workspaces, and freed memory handed back.

**Shared weights.** Every workspace needs the model's weights as float32 and as they were stored. Untouched, they are the
same bytes for everybody, so they are written once to a sealed anonymous file. Each model maps that file privately. The
kernel gives a model its own copy of a 4 KiB page the moment anything writes to it, whatever code does the writing, so an
edit is never visible in another workspace. The seal means nothing, this process included, can change the file itself.

**Handing memory back.** glibc keeps freed memory for later use, and a server that has closed many workspaces would hold
gigabytes of it. ``Trimmer`` collects and returns it from a thread of its own, so no request waits for it.
"""
from __future__ import annotations

import ctypes
import gc
import mmap
import os
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

# Small models are copied as before: sharing them saves nothing worth a file handle.
MIN_SHARED_BYTES = 16 * 1024 * 1024
_ALIGN = 64
_PIECE = 64 * 1024 * 1024


class _Sealed:
    """One checkpoint's tensors, stored form and float32, in a file nobody can write to."""

    def __init__(self, tensors: Mapping[str, torch.Tensor]):
        import fcntl

        self.fd = -1
        self.spec = _spec(tensors)
        self.places: list[tuple[str, str, torch.dtype, tuple[int, ...], int]] = []
        self.fd = os.memfd_create("glassbox-weights", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        at = 0
        for kind in ("original", "live"):
            for name, tensor in tensors.items():
                t = (tensor if kind == "original" else tensor.float()).contiguous()
                self.places.append((kind, name, t.dtype, tuple(t.shape), at))
                self._write(t, at)
                at += -(-t.numel() * t.element_size() // _ALIGN) * _ALIGN
        self.size = at
        os.ftruncate(self.fd, at)
        fcntl.fcntl(self.fd, fcntl.F_ADD_SEALS,
                    fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL)

    def __del__(self):
        if self.fd >= 0:
            os.close(self.fd)  # Maps already made stay valid.

    def _write(self, t: torch.Tensor, at: int) -> None:
        view = memoryview(t.reshape(-1).view(torch.uint8).numpy())
        done = 0
        while done < len(view):
            done += os.pwrite(self.fd, view[done:done + _PIECE], at + done)

    def map(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """A private pair (original, live). Pages are shared until they are written to, then belong to this pair alone."""
        area = mmap.mmap(self.fd, self.size, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        out: dict[str, dict[str, torch.Tensor]] = {"original": {}, "live": {}}
        for kind, name, dtype, shape, at in self.places:
            count = 1
            for n in shape:
                count *= n
            out[kind][name] = torch.frombuffer(area, dtype=dtype, count=count, offset=at).reshape(shape)
        return out["original"], out["live"]


def _spec(tensors: Mapping[str, torch.Tensor]) -> tuple:
    return tuple((k, str(t.dtype), tuple(t.shape)) for k, t in tensors.items())


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


_SEALED: list["weakref.ref[_Sealed]"] = []
_SEALED_LOCK = threading.Lock()


def _copies(tensors: Mapping[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], None]:
    return {k: v.clone() for k, v in tensors.items()}, {k: v.float().contiguous() for k, v in tensors.items()}, None


def model_weights(tensors: Mapping[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], Any]:
    """(original, live, keep) for a freshly read checkpoint. The model holds ``keep`` for as long as others may join it.

    A checkpoint is shared only with one that has exactly the same bytes, compared here and not by name or path. Where
    the system has no sealed files (macOS, older kernels) every model gets its own copies, as it always did.
    """
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    if sum(t.numel() * t.element_size() for t in tensors.values()) < MIN_SHARED_BYTES or any(t.numel() == 0 for t in tensors.values()):
        return _copies(tensors)
    try:
        with _SEALED_LOCK:
            spec = _spec(tensors)
            _SEALED[:] = [r for r in _SEALED if r() is not None]
            for held in [r() for r in _SEALED]:
                if held is None or held.spec != spec:
                    continue
                original, live = held.map()
                if all(_same_bytes(original[k], t) for k, t in tensors.items()):
                    return original, live, held
            held = _Sealed(tensors)
            original, live = held.map()
            _SEALED.append(weakref.ref(held))
            return original, live, held
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError):
        return _copies(tensors)


def free_bytes() -> int | None:
    """Memory this process could still use: the machine's, or less where a service or container has a limit."""
    try:
        with open("/proc/meminfo") as f:
            free = next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        return None  # macOS
    try:
        with open("/proc/self/cgroup") as f:
            group = next(line.strip()[3:] for line in f if line.startswith("0::"))
        root = Path("/sys/fs/cgroup")
        here = root / group.lstrip("/")
        for folder in (here, *here.parents):
            limit = folder / "memory.max"
            if limit.is_file() and (most := limit.read_text().strip()) != "max":
                used = int((folder / "memory.current").read_text())
                stat = dict(line.split() for line in (folder / "memory.stat").read_text().splitlines())
                free = min(free, int(most) - used + int(stat.get("inactive_file", 0)))
            if folder == root:
                break
    except (OSError, StopIteration, ValueError):
        pass
    return free


def _find_malloc_trim() -> Callable[[], Any] | None:
    try:
        trim = ctypes.CDLL(None).malloc_trim
        trim.argtypes, trim.restype = [ctypes.c_size_t], ctypes.c_int
        return lambda: trim(0)
    except (AttributeError, OSError, TypeError):
        return None  # macOS and musl


class Trimmer:
    """Returns freed memory to the system from its own thread.

    ``released()`` says something large was let go: garbage is collected, then freed memory is returned. ``used()`` says
    requests were served: their leftovers are returned now and then, without the collection.
    """

    def __init__(self, *, settle: float = 1.0, every: float = 60.0, trim: Callable[[], Any] | None = None):
        self.settle, self.every = float(settle), float(every)
        self.trim = trim if trim is not None else _find_malloc_trim()
        self._wake = threading.Event()
        self._busy = False
        self._jobs: list[Callable[[], Any]] = []
        self._closing = 0  # jobs asked for whose memory has not been handed back
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="memory-trimmer", daemon=True)
            self._thread.start()

    def used(self) -> None:
        self._busy = True

    def released(self, close: Callable[[], Any] | None = None) -> None:
        """Something large was let go. ``close`` finishes letting it go, on this thread instead of the caller's."""
        with self._lock:
            if close is not None:
                self._jobs.append(close)
                self._closing += 1
        self._wake.set()

    def closing(self) -> bool:
        return self._closing > 0

    def finish(self) -> int:
        with self._lock:
            jobs, self._jobs = self._jobs, []
        for job in jobs:
            try:
                job()
            except Exception:
                pass
        return len(jobs)

    def run_once(self, *, collect: bool = True, finished: int = 0) -> None:
        finished += self.finish()
        try:
            if collect:
                gc.collect()
            if self.trim is not None:
                self.trim()
        finally:
            with self._lock:
                self._closing -= finished

    def _loop(self) -> None:
        while True:
            finished = 0
            woken = self._wake.wait(self.every)
            if woken:
                finished = self.finish()
                # The request that let go still holds what it is answering with. Several closing together count once.
                time.sleep(self.settle)
                self._wake.clear()
            elif not self._busy:
                continue
            self._busy = False
            try:
                self.run_once(collect=woken, finished=finished)
            except Exception:
                pass
