"""Stable model/tokenizer adapter interfaces (ticket 32).

The debugger, workspace runtime and model registry depend on these structural
contracts rather than on a particular checkpoint class.  The existing
``Model`` and ``Tok`` implementations already satisfy the runtime-facing
protocols; adapters additionally validate a local checkpoint *before* any
tensors or tokenizer objects are allocated.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

import torch


@runtime_checkable
class ModelInterface(Protocol):
    """Authoritative model surface used by the Python calculations."""

    path: Path
    name: str
    cfg: Mapping[str, Any]
    d: int
    H: int
    Hkv: int
    dh: int
    L: int
    ff: int
    V: int
    tied: bool
    W: Mapping[str, torch.Tensor]
    original: Mapping[str, torch.Tensor]
    knobs: Mapping[str, Any]
    default_knobs: Mapping[str, Any]
    version: int

    def forward(self, *args: Any, **kwargs: Any) -> Any: ...
    def graph_plan(self, knobs: Mapping[str, Any] | None = None) -> list[dict[str, Any]]: ...
    def order(self, knobs: Mapping[str, Any] | None = None) -> list[int]: ...
    def param_count(self) -> int: ...
    def architecture(self) -> dict[str, Any]: ...
    def interface_contract(self) -> dict[str, Any]: ...


@runtime_checkable
class TokenizerInterface(Protocol):
    """Tokenizer surface: encoding, decoding, chat template and special IDs."""

    size: int
    vocab: Mapping[str, int]
    special: Mapping[str, int]
    eos_id: int
    template: Mapping[str, Any]

    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Any) -> str: ...
    def piece(self, i: int) -> str: ...
    def text(self, i: int) -> str: ...
    def profile(self) -> dict[str, Any]: ...
    def render_chat(self, messages: list[dict], template: Mapping[str, Any] | None = None) -> str: ...
    def validate_id(self, tid: Any) -> int: ...
    def interface_contract(self) -> dict[str, Any]: ...


@runtime_checkable
class AdapterContract(Protocol):
    """Contract implemented by every local checkpoint family adapter."""

    adapter_id: str
    family: str

    def inspect(self, path: Path, *, limits: Mapping[str, Any] | None = None) -> dict[str, Any]: ...
    def load(self, path: Path, *, inspection: Mapping[str, Any] | None = None, cancel_event: Any = None) -> Any: ...
