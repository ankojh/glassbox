"""Ticket 53 · Constrained decoding and local mock tool exchange.

Authoritative work lives in Python:

* a bounded byte-level finite-state constraint engine supports literal choices
  and a documented JSON Schema subset; every byte transition is explicit and
  bounded by an output-byte budget, so token boundaries may fall anywhere
  (including inside a multi-byte UTF-8 code point or across JSON syntax);
* token masks are computed by walking a trie of exact token byte pieces from
  the current parser state.  Only tokens whose complete byte sequence leaves a
  valid state survive.  Stop/EOS tokens are permitted only in accepting states
  and use the actual tokenizer stop policy; an ordinary token id 0 is just an
  ordinary token;
* the mask interacts explicitly with the sampler chain: ``pre_chain`` masks
  logits before any sampler stage, ``post_chain`` intersects and renormalizes
  the final sampler distribution;
* the local mock tool exchange serializes model/user arguments into a chat
  template, inserts a user-supplied deterministic result as markup-escaped
  JSON data, traces rendered segments and tokenization into the next context,
  and never executes model output or contacts any external service;
* dead ends, conflicts and budget exhaustion are detected without corrupting
  committed state, and snapshot-based undo restores the previous revision.

The live v1 generation path, sampler, session and cache are never mutated.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from . import adapt as ADAPTMOD
from . import batch as BATCHMOD
from . import text as TEXTMOD
from .runner import (
    build_prompt_encoding,
    evaluate_stop_decision,
    render_prompt_spec,
    tokenizer_stop_ids,
)
from .sampler import (
    DEFAULT_SAMPLER,
    NEG,
    STAGES,
    Sampler,
    SamplerContinuation,
    entropy_bits,
    rng_digest,
    safe_probs,
    select_from_cdf,
)
from .tokenizer import Tok

STRUCTURED_SCHEMA = "glassbox.v2.structured"
STRUCTURED_VERSION = 1

MAX_PROMPT_TOKENS = 128
MAX_PROMPT_CHARS = 4000
MAX_LITERAL_CHOICES = 16
MAX_LITERAL_CHARS = 128
MAX_LITERAL_TOTAL_BYTES = 512
MAX_SCHEMA_JSON_CHARS = 12000
MAX_SCHEMA_DEPTH = 4
MAX_SCHEMA_NODES = 96
MAX_OBJECT_PROPERTIES = 16
MAX_ARRAY_ITEMS = 16
DEFAULT_MAX_ITEMS = 4
MAX_STRING_LENGTH = 64
DEFAULT_MAX_STRING_LENGTH = 32
MAX_NUMBER_CHARS = 24
MIN_OUTPUT_BYTES = 4
MAX_OUTPUT_BYTES = 1024
DEFAULT_MAX_OUTPUT_BYTES = 512
MAX_TOKENS = 64
DEFAULT_MAX_TOKENS = 16
MAX_TOOL_NAME_CHARS = 48
MAX_TOOL_DESCRIPTION_CHARS = 400
MAX_TOOL_RESULT_CHARS = 4000
MAX_TOOL_CONTEXT_TOKENS = 512
MAX_TOOL_MESSAGES = 16
MAX_EXCHANGE_ROUNDS = 4
MAX_UNDO_HISTORY = 32
MAX_STEP_HISTORY = 64
MAX_EVENTS = 64
MAX_PROMPT_HISTORY = 12
MIB = 1024 * 1024

LABELS = {
    "authoritative": (
        "constraint byte transitions, schema validation, token masks, model logits, sampler stage "
        "arithmetic, probability renormalization, EOS decisions, template rendering, tokenization "
        "and context-update checks are computed in Python/PyTorch from the loaded local model and "
        "tokenizer"
    ),
    "derived": (
        "allowed-byte previews, parser-state descriptions, token continuation rows, mask counts and "
        "digests, omitted probability tails, entropy, decoded/normalized previews and serialization "
        "escaping summaries are derived from authoritative values"
    ),
    "sampled": (
        "tokens drawn in sample mode are sampled from the constrained distribution using the cloned "
        "ticket-19 sampler continuation and recorded uniforms; manual picks consume no randomness and "
        "greedy/mirostat draws follow the sampler continuation exactly"
    ),
    "measured": (
        "timings are measured wall-clock milliseconds around actual Python/PyTorch/rendering calls; "
        "user pause time between API calls is excluded"
    ),
    "data_only": (
        "tool results are user-supplied deterministic text inserted as markup-escaped JSON data; no "
        "model-generated code or arguments are executed, no network or external tool is contacted, "
        "and injected markup such as <|im_end|> or <script> is escaped before tokenization and shown "
        "as data"
    ),
    "isolation": (
        "constrained decoding and the local mock tool exchange own isolated KV caches, RNG state, "
        "output buffers and histories; the live v1 session, sampler, cache, generation and training "
        "paths are untouched, and a model revision/weight/tokenizer change invalidates this workspace"
    ),
    "v1": (
        "ticket 53 is additive (/api/structured/* and the Sampling workbench card); v1 stop policy "
        "defaults and /api/generate, /api/train and all earlier feature routes remain unchanged"
    ),
    "stop_policy": (
        "structured EOS uses the actual tokenizer stop ids (eos_id plus token 0 only when 0 is the "
        "tokenizer eos_id or a special token); an ordinary token id 0 is decoded by its bytes like "
        "any other token; EOS is masked out until the parser is in an accepting state"
    ),
    "sampler_order": (
        "pre_chain applies the constraint mask to logits before the configured sampler stage order, "
        "so temperature/penalties/filters only see allowed tokens; post_chain runs the sampler stage "
        "order on raw logits and then intersects/renormalizes the final distribution over allowed "
        "tokens, which can remove all survivors and produce a dead end"
    ),
}

PROHIBITED_SCHEMA_KEYWORDS = sorted({
    "$ref", "$defs", "definitions", "allOf", "anyOf", "oneOf", "not", "if", "then", "else",
    "pattern", "patternProperties", "dependentRequired", "dependentSchemas", "prefixItems",
    "contains", "uniqueItems", "multipleOf", "propertyNames", "minProperties", "maxProperties",
    "format", "contentMediaType", "contentEncoding",
})


class StructuredError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> StructuredError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return StructuredError(code, message, status=status, details=d)


def _jnum(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    return v


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _tok_text(tok: Any, tid: int) -> str:
    try:
        t = tok.text(int(tid))
        if isinstance(t, str):
            return t
    except Exception:
        pass
    try:
        return str(tok.piece(int(tid)))
    except Exception:
        return str(tid)


def _model_context_limit(model: Any) -> int | None:
    vals: list[int] = []
    for attr in ("effective_position_limit", "position_context_limit", "P"):
        v = getattr(model, attr, None)
        if _is_int(v) and int(v) > 0:
            vals.append(int(v))
    cfg = getattr(model, "cfg", {}) if isinstance(getattr(model, "cfg", None), Mapping) else {}
    v = cfg.get("max_position_embeddings")
    if _is_int(v) and int(v) > 0:
        vals.append(int(v))
    return min(vals) if vals else None


def _model_fingerprint(model: Any) -> str:
    try:
        return ADAPTMOD._fingerprint_w(model.W)
    except Exception:
        return "w:" + _sha256_json(sorted((str(k), list(t.shape)) for k, t in (getattr(model, "W", {}) or {}).items()))


def _tokenizer_fingerprint(tok: Any) -> str:
    try:
        fp = BATCHMOD._active_tokenizer_fingerprint(tok)[0]
        if fp:
            return str(fp)
    except Exception:
        pass
    return "tok:" + _sha256_json({
        "size": int(getattr(tok, "size", 0) or 0),
        "eos": getattr(tok, "eos_id", None),
        "special": getattr(tok, "special", {}),
    })


def _schema_path_key(path: str, key: str) -> str:
    return f"{path}.{key}"


def _schema_path_prop(path: str, name: str) -> str:
    return f"{path}.properties[{json.dumps(name, ensure_ascii=True)}]"


# ===================================================================== schemas
@dataclass(frozen=True, slots=True)
class SchemaNode:
    id: int
    path: str
    kind: str
    description: str = ""
    prop_names: tuple[str, ...] = ()
    prop_ids: tuple[int, ...] = ()
    required_mask: int = 0
    item_id: int | None = None
    min_items: int = 0
    max_items: int = 0
    min_len: int = 0
    max_len: int = 0
    string_values: tuple[str, ...] | None = None
    min_value: Any = None
    max_value: Any = None
    min_exclusive: bool = False
    max_exclusive: bool = False
    integer: bool = False
    enum_values: tuple[Any, ...] | None = None


@dataclass(frozen=True, slots=True)
class CompiledSchema:
    root_id: int
    nodes: tuple[SchemaNode, ...]
    source: Any

    def node(self, node_id: int | None) -> SchemaNode:
        return self.nodes[int(self.root_id if node_id is None else node_id)]

    def summary(self) -> dict[str, Any]:
        return {
            "root_id": int(self.root_id),
            "node_count": len(self.nodes),
            "nodes": [
                {
                    "id": int(n.id), "path": n.path, "type": n.kind,
                    "description": n.description or None,
                    "properties": list(n.prop_names) if n.kind == "object" else None,
                    "required": [
                        name for i, name in enumerate(n.prop_names) if n.required_mask & (1 << i)
                    ] if n.kind == "object" else None,
                    "additional_properties": False if n.kind == "object" else None,
                    "items": (self.nodes[n.item_id].path if n.item_id is not None else None) if n.kind == "array" else None,
                    "min_items": int(n.min_items) if n.kind == "array" else None,
                    "max_items": int(n.max_items) if n.kind == "array" else None,
                    "min_length": int(n.min_len) if n.kind == "string" else None,
                    "max_length": int(n.max_len) if n.kind == "string" else None,
                    "enum": list(n.enum_values) if n.enum_values is not None else None,
                    "min_value": n.min_value, "max_value": n.max_value,
                    "exclusive_min": bool(n.min_exclusive) if n.kind in ("integer", "number") else None,
                    "exclusive_max": bool(n.max_exclusive) if n.kind in ("integer", "number") else None,
                }
                for n in self.nodes
            ],
        }


_SCHEMA_ALLOWED_COMMON = {"type", "description", "title", "enum", "const"}
_SCHEMA_ALLOWED_BY_TYPE = {
    "object": {"properties", "required", "additionalProperties"},
    "array": {"items", "minItems", "maxItems"},
    "string": {"minLength", "maxLength"},
    "integer": {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"},
    "number": {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"},
    "boolean": set(),
    "null": set(),
}
_JSON_TYPES = ("object", "array", "string", "integer", "number", "boolean", "null")


def _schema_err(message: str, *, reason: str, path: str, **details: Any) -> StructuredError:
    return _err("invalid_schema", message, status=400, reason=reason, path=path, **details)


def _infer_primitive_type(value: Any) -> str | None:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if _is_int(value):
        return "integer"
    if _is_number(value):
        return "number"
    if isinstance(value, str):
        return "string"
    return None


def _value_matches_type(kind: str, value: Any) -> bool:
    if kind == "null":
        return value is None
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "integer":
        return _is_int(value)
    if kind == "number":
        return _is_number(value)
    if kind == "string":
        return isinstance(value, str)
    if kind == "array":
        return isinstance(value, list)
    if kind == "object":
        return isinstance(value, dict)
    return False


def _json_scalar_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if type(a) is not type(b):
        return False
    return a == b


def _number_in_bounds(node: SchemaNode, value: int | float) -> bool:
    if not _is_number(value):
        return False
    f = float(value)
    if node.min_value is not None:
        lo = float(node.min_value)
        if f < lo or (node.min_exclusive and f == lo):
            return False
    if node.max_value is not None:
        hi = float(node.max_value)
        if f > hi or (node.max_exclusive and f == hi):
            return False
    return True


class SchemaCompiler:
    def __init__(self):
        self.nodes: list[SchemaNode | None] = []
        self.source: Any = None

    def compile(self, raw: Any) -> CompiledSchema:
        if not isinstance(raw, Mapping):
            raise _schema_err("schema must be a JSON object", reason="schema_not_object", path="$")
        try:
            text = json.dumps(raw, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        except Exception as exc:
            raise _schema_err(f"schema is not serializable JSON: {exc}", reason="schema_not_json", path="$")
        if len(text) > MAX_SCHEMA_JSON_CHARS:
            raise _schema_err(
                f"schema JSON exceeds {MAX_SCHEMA_JSON_CHARS} characters",
                reason="schema_too_large", path="$", max_chars=MAX_SCHEMA_JSON_CHARS, chars=len(text),
            )
        self.source = copy.deepcopy(dict(raw))
        root_id = self._compile_node(copy.deepcopy(dict(raw)), "$", 0)
        nodes = tuple(n for n in self.nodes if n is not None)
        if len(nodes) != len(self.nodes) or any(n is None for n in self.nodes):
            raise _schema_err("schema compilation produced incomplete nodes", reason="schema_compile_failed", path="$")
        # Verify ids are dense and aligned.
        ordered = tuple(self._remap_nodes(nodes))
        return CompiledSchema(root_id=int(root_id), nodes=ordered, source=copy.deepcopy(self.source))

    def _remap_nodes(self, nodes: Sequence[SchemaNode]) -> list[SchemaNode]:
        # Nodes are created with stable ids; children compile after placeholder
        # fill but ids stay dense by construction.
        return list(nodes)

    def _compile_node(self, raw: Any, path: str, depth: int) -> int:
        if depth > MAX_SCHEMA_DEPTH:
            raise _schema_err(
                f"schema nesting exceeds maximum depth {MAX_SCHEMA_DEPTH}",
                reason="schema_too_deep", path=path, max_depth=MAX_SCHEMA_DEPTH,
            )
        if len(self.nodes) >= MAX_SCHEMA_NODES:
            raise _schema_err(
                f"schema has more than {MAX_SCHEMA_NODES} nodes",
                reason="schema_too_many_nodes", path=path, max_nodes=MAX_SCHEMA_NODES,
            )
        if not isinstance(raw, Mapping):
            raise _schema_err("every schema node must be a JSON object", reason="schema_not_object", path=path)
        unknown_keys = [str(k) for k in raw.keys() if not isinstance(k, str)]
        if unknown_keys:
            raise _schema_err("schema keywords must be strings", reason="schema_keyword_not_string", path=path)
        for key in raw.keys():
            if key in PROHIBITED_SCHEMA_KEYWORDS:
                raise _schema_err(
                    f"schema keyword {key!r} is outside the bounded JSON Schema subset",
                    reason="unsupported_keyword", path=path, keyword=str(key),
                    supported=["type", "enum", "const", "properties", "required", "additionalProperties",
                               "items", "minItems", "maxItems", "minLength", "maxLength", "minimum",
                               "maximum", "exclusiveMinimum", "exclusiveMaximum", "description", "title"],
                )
        kind = raw.get("type")
        enum_raw = raw.get("enum")
        const_raw = raw.get("const") if "const" in raw else None
        if kind is None:
            inferred: list[str] = []
            if enum_raw is not None:
                if not isinstance(enum_raw, list) or not enum_raw:
                    raise _schema_err("enum must be a non-empty list", reason="invalid_enum", path=path)
                inferred = [t for t in (_infer_primitive_type(v) for v in enum_raw) if t]
            if "const" in raw:
                t = _infer_primitive_type(const_raw)
                if t:
                    inferred.append(t)
            if not inferred:
                raise _schema_err("schema node requires type", reason="missing_type", path=path)
            # Allow integer/number mix.
            uniq = list(dict.fromkeys(inferred))
            if "number" in uniq and "integer" in uniq:
                uniq = ["number" if t == "integer" else t for t in uniq]
                uniq = list(dict.fromkeys(uniq))
            if len(uniq) != 1:
                raise _schema_err("cannot infer a single type for schema node; specify type", reason="ambiguous_type", path=path, inferred=uniq)
            kind = uniq[0]
        if not isinstance(kind, str) or kind not in _JSON_TYPES:
            raise _schema_err(
                f"type must be one of {', '.join(_JSON_TYPES)}",
                reason="unsupported_type", path=path, value=kind,
            )
        allowed = _SCHEMA_ALLOWED_COMMON | _SCHEMA_ALLOWED_BY_TYPE[kind]
        for key in raw.keys():
            if key not in allowed:
                raise _schema_err(
                    f"keyword {key!r} is not supported for type {kind!r}",
                    reason="keyword_for_type", path=path, keyword=str(key), type=kind,
                    supported=sorted(allowed),
                )
        desc = raw.get("description", "")
        if "description" in raw and not isinstance(desc, str):
            raise _schema_err("description must be a string", reason="invalid_description", path=path)
        if len(str(desc)) > 400:
            raise _schema_err("description is longer than 400 chars", reason="description_too_long", path=path)
        title = raw.get("title")
        if "title" in raw and (not isinstance(title, str) or len(title) > 120):
            raise _schema_err("title must be a string of at most 120 chars", reason="invalid_title", path=path)

        enum_values: tuple[Any, ...] | None = None
        if "enum" in raw:
            if kind in ("object", "array"):
                raise _schema_err("enum is supported only for primitive schema types", reason="enum_only_primitives", path=path)
            if not isinstance(enum_raw, list) or not enum_raw or len(enum_raw) > 16:
                raise _schema_err("enum must be a non-empty list with at most 16 entries", reason="invalid_enum", path=path)
            vals: list[Any] = []
            for idx, v in enumerate(enum_raw):
                if not _value_matches_type(kind, v):
                    raise _schema_err(
                        f"enum[{idx}] does not match schema type {kind!r}",
                        reason="enum_type_mismatch", path=path, index=idx, type=kind,
                    )
                if not any(_json_scalar_equal(v, old) for old in vals):
                    vals.append(v)
            enum_values = tuple(vals)
        if "const" in raw:
            if kind in ("object", "array"):
                raise _schema_err("const is supported only for primitive schema types", reason="const_only_primitives", path=path)
            if not _value_matches_type(kind, const_raw):
                raise _schema_err(
                    f"const does not match schema type {kind!r}",
                    reason="const_type_mismatch", path=path, type=kind,
                )
            if enum_values is not None and not any(_json_scalar_equal(const_raw, v) for v in enum_values):
                raise _schema_err("const is not a member of enum", reason="const_enum_conflict", path=path)
            enum_values = (const_raw,)

        node_id = len(self.nodes)
        self.nodes.append(None)  # reserve id so child ids differ
        kwargs: dict[str, Any] = {
            "id": node_id, "path": path, "kind": kind, "description": str(desc or ""),
            "enum_values": enum_values,
        }

        if kind == "object":
            props_raw = raw.get("properties", {})
            if props_raw is None:
                props_raw = {}
            if not isinstance(props_raw, Mapping):
                raise _schema_err("properties must be an object mapping names to schemas", reason="invalid_properties", path=path)
            if len(props_raw) > MAX_OBJECT_PROPERTIES:
                raise _schema_err(
                    f"object has {len(props_raw)} properties; maximum is {MAX_OBJECT_PROPERTIES}",
                    reason="too_many_properties", path=path, max_properties=MAX_OBJECT_PROPERTIES,
                )
            prop_names: list[str] = []
            prop_ids: list[int] = []
            for name, subschema in props_raw.items():
                if not isinstance(name, str) or not name or len(name) > 48:
                    raise _schema_err("property names must be 1..48 character strings", reason="invalid_property_name", path=path)
                prop_path = _schema_path_prop(path, name)
                child_id = self._compile_node(subschema, prop_path, depth + 1)
                prop_names.append(name)
                prop_ids.append(child_id)
            required_raw = raw.get("required", [])
            if required_raw is None:
                required_raw = []
            if not isinstance(required_raw, list) or any(not isinstance(x, str) for x in required_raw):
                raise _schema_err("required must be a list of property names", reason="invalid_required", path=path)
            req_seen: set[str] = set()
            for name in required_raw:
                if name in req_seen:
                    raise _schema_err(f"duplicate required property {name!r}", reason="duplicate_required", path=path, property=name)
                req_seen.add(name)
                if name not in prop_names:
                    raise _schema_err(
                        f"required property {name!r} is not declared in properties",
                        reason="unknown_required_property", path=path, property=name,
                    )
            req_mask = 0
            for i, name in enumerate(prop_names):
                if name in req_seen:
                    req_mask |= (1 << i)
            addl = raw.get("additionalProperties", False)
            if addl is not False:
                raise _schema_err(
                    "bounded objects require additionalProperties=false (closed objects only)",
                    reason="additional_properties_unbounded", path=path,
                )
            kwargs.update({
                "prop_names": tuple(prop_names), "prop_ids": tuple(prop_ids),
                "required_mask": int(req_mask),
            })

        elif kind == "array":
            min_items = raw.get("minItems", 0)
            max_items = raw.get("maxItems", DEFAULT_MAX_ITEMS)
            if not _is_int(min_items) or not _is_int(max_items):
                raise _schema_err("minItems/maxItems must be integers", reason="invalid_items_bounds", path=path)
            if min_items < 0 or max_items < 0 or max_items > MAX_ARRAY_ITEMS:
                raise _schema_err(
                    f"array bounds must be in [0, {MAX_ARRAY_ITEMS}]",
                    reason="invalid_items_bounds", path=path, min_items=min_items, max_items=max_items,
                )
            if min_items > max_items:
                raise _schema_err("minItems exceeds maxItems", reason="schema_bounds_conflict", path=path)
            item_raw = raw.get("items")
            item_id: int | None = None
            if item_raw is None:
                if max_items > 0:
                    raise _schema_err("bounded arrays require items schema (or maxItems=0)", reason="missing_items", path=path)
            else:
                item_id = self._compile_node(item_raw, f"{path}.items", depth + 1)
            kwargs.update({"item_id": item_id, "min_items": int(min_items), "max_items": int(max_items)})

        elif kind == "string":
            min_len = raw.get("minLength", 0)
            max_len = raw.get("maxLength", DEFAULT_MAX_STRING_LENGTH)
            if not _is_int(min_len) or not _is_int(max_len):
                raise _schema_err("minLength/maxLength must be integers", reason="invalid_string_bounds", path=path)
            if min_len < 0 or max_len < 0 or max_len > MAX_STRING_LENGTH:
                raise _schema_err(
                    f"string bounds must be in [0, {MAX_STRING_LENGTH}]",
                    reason="invalid_string_bounds", path=path, min_length=min_len, max_length=max_len,
                )
            if min_len > max_len:
                raise _schema_err("minLength exceeds maxLength", reason="schema_bounds_conflict", path=path)
            string_values: tuple[str, ...] | None = None
            if enum_values is not None:
                string_values = tuple(str(v) for v in enum_values)
                for target in string_values:
                    if not (min_len <= len(target) <= max_len):
                        raise _schema_err(
                            f"string enum value length {len(target)} is outside [{min_len}, {max_len}]",
                            reason="enum_violates_bounds", path=path, value=target,
                        )
            kwargs.update({
                "min_len": int(min_len), "max_len": int(max_len),
                "string_values": string_values,
            })

        elif kind in ("integer", "number"):
            lower: Any = None
            upper: Any = None
            lower_excl = False
            upper_excl = False
            if "minimum" in raw:
                if not _is_number(raw["minimum"]):
                    raise _schema_err("minimum must be a finite number", reason="invalid_number_bound", path=path)
                if kind == "integer" and not _is_int(raw["minimum"]):
                    raise _schema_err("integer minimum must be an integer", reason="invalid_number_bound", path=path)
                lower = raw["minimum"]
            if "exclusiveMinimum" in raw:
                if not _is_number(raw["exclusiveMinimum"]):
                    raise _schema_err("exclusiveMinimum must be a finite number", reason="invalid_number_bound", path=path)
                if kind == "integer" and not _is_int(raw["exclusiveMinimum"]):
                    raise _schema_err("integer exclusiveMinimum must be an integer", reason="invalid_number_bound", path=path)
                if lower is not None and float(raw["exclusiveMinimum"]) < float(lower):
                    raise _schema_err("exclusiveMinimum is below minimum", reason="schema_bounds_conflict", path=path)
                if lower is not None and float(raw["exclusiveMinimum"]) == float(lower):
                    lower_excl = True
                elif lower is None or float(raw["exclusiveMinimum"]) > float(lower):
                    lower = raw["exclusiveMinimum"]
                    lower_excl = True
            if "maximum" in raw:
                if not _is_number(raw["maximum"]):
                    raise _schema_err("maximum must be a finite number", reason="invalid_number_bound", path=path)
                if kind == "integer" and not _is_int(raw["maximum"]):
                    raise _schema_err("integer maximum must be an integer", reason="invalid_number_bound", path=path)
                upper = raw["maximum"]
            if "exclusiveMaximum" in raw:
                if not _is_number(raw["exclusiveMaximum"]):
                    raise _schema_err("exclusiveMaximum must be a finite number", reason="invalid_number_bound", path=path)
                if kind == "integer" and not _is_int(raw["exclusiveMaximum"]):
                    raise _schema_err("integer exclusiveMaximum must be an integer", reason="invalid_number_bound", path=path)
                if upper is not None and float(raw["exclusiveMaximum"]) > float(upper):
                    raise _schema_err("exclusiveMaximum is above maximum", reason="schema_bounds_conflict", path=path)
                if upper is not None and float(raw["exclusiveMaximum"]) == float(upper):
                    upper_excl = True
                elif upper is None or float(raw["exclusiveMaximum"]) < float(upper):
                    upper = raw["exclusiveMaximum"]
                    upper_excl = True
            if lower is not None and upper is not None:
                if float(lower) > float(upper) or (float(lower) == float(upper) and (lower_excl or upper_excl)):
                    raise _schema_err("numeric bounds are empty/conflicting", reason="schema_bounds_conflict", path=path)
            kwargs.update({
                "min_value": lower, "max_value": upper,
                "min_exclusive": bool(lower_excl), "max_exclusive": bool(upper_excl),
                "integer": kind == "integer",
            })
            if enum_values is not None:
                probe = SchemaNode(id=-1, path=path, kind=kind, min_value=lower, max_value=upper,
                                   min_exclusive=lower_excl, max_exclusive=upper_excl, integer=(kind == "integer"))
                for v in enum_values:
                    if not _number_in_bounds(probe, v):
                        raise _schema_err(
                            f"numeric enum value {v!r} lies outside schema bounds",
                            reason="enum_violates_bounds", path=path, value=v,
                        )

        node = SchemaNode(**kwargs)
        self.nodes[node_id] = node
        return node_id


def compile_schema(raw: Any) -> CompiledSchema:
    return SchemaCompiler().compile(raw)


def validate_instance(schema: CompiledSchema, value: Any, *, root_object: bool = False) -> dict[str, Any] | None:
    root = schema.node(schema.root_id)
    if root_object and root.kind != "object":
        return {"path": "$", "reason": "root_not_object", "message": "tool parameters schema root must be an object"}
    return _validate_instance_node(schema, schema.root_id, value, "$")


def _validate_instance_node(schema: CompiledSchema, node_id: int, value: Any, path: str) -> dict[str, Any] | None:
    node = schema.node(node_id)
    if node.enum_values is not None:
        if not any(_json_scalar_equal(value, ev) for ev in node.enum_values):
            return {
                "path": path, "reason": "enum_mismatch",
                "message": f"value must be one of {list(node.enum_values)!r}",
                "expected": list(node.enum_values),
            }
    if node.kind == "object":
        if not isinstance(value, dict):
            return {"path": path, "reason": "type_mismatch", "message": "expected an object", "expected": "object"}
        for key in value.keys():
            if not isinstance(key, str) or key not in node.prop_names:
                return {
                    "path": f"{path}.{key}", "reason": "unknown_property",
                    "message": f"property {key!r} is not allowed (additionalProperties=false)",
                    "property": key if isinstance(key, str) else str(key),
                }
        for i, name in enumerate(node.prop_names):
            if node.required_mask & (1 << i) and name not in value:
                return {
                    "path": _schema_path_prop(path, name), "reason": "missing_required_property",
                    "message": f"missing required property {name!r}", "property": name,
                }
        for i, name in enumerate(node.prop_names):
            if name in value:
                err = _validate_instance_node(schema, node.prop_ids[i], value[name], _schema_path_prop(path, name))
                if err:
                    return err
        return None
    if node.kind == "array":
        if not isinstance(value, list):
            return {"path": path, "reason": "type_mismatch", "message": "expected an array", "expected": "array"}
        if len(value) < node.min_items:
            return {"path": path, "reason": "array_too_short", "message": f"array has {len(value)} item(s), minimum is {node.min_items}"}
        if len(value) > node.max_items:
            return {"path": path, "reason": "array_too_long", "message": f"array has {len(value)} item(s), maximum is {node.max_items}"}
        for i, item in enumerate(value):
            if node.item_id is None:
                return {"path": f"{path}[{i}]", "reason": "array_items_not_allowed", "message": "array items are not allowed"}
            err = _validate_instance_node(schema, node.item_id, item, f"{path}[{i}]")
            if err:
                return err
        return None
    if node.kind == "string":
        if not isinstance(value, str):
            return {"path": path, "reason": "type_mismatch", "message": "expected a string", "expected": "string"}
        if len(value) < node.min_len:
            return {"path": path, "reason": "string_too_short", "message": f"string length {len(value)} is below minLength {node.min_len}"}
        if len(value) > node.max_len:
            return {"path": path, "reason": "string_too_long", "message": f"string length {len(value)} exceeds maxLength {node.max_len}"}
        return None
    if node.kind in ("integer", "number"):
        if not _value_matches_type(node.kind, value):
            return {"path": path, "reason": "type_mismatch", "message": f"expected {node.kind}", "expected": node.kind}
        if not _number_in_bounds(node, value):
            return {
                "path": path, "reason": "number_out_of_bounds",
                "message": f"value {value!r} is outside allowed numeric bounds",
                "min": node.min_value, "max": node.max_value,
                "exclusive_min": node.min_exclusive, "exclusive_max": node.max_exclusive,
            }
        return None
    if node.kind == "boolean":
        if not isinstance(value, bool):
            return {"path": path, "reason": "type_mismatch", "message": "expected a boolean", "expected": "boolean"}
        return None
    if node.kind == "null":
        if value is not None:
            return {"path": path, "reason": "type_mismatch", "message": "expected null", "expected": "null"}
        return None
    return {"path": path, "reason": "unsupported_type", "message": f"unsupported schema type {node.kind!r}"}


# ================================================================== constraints
@dataclass(frozen=True, slots=True)
class LiteralState:
    node: int = 0
    consumed: int = 0


@dataclass(frozen=True, slots=True)
class JsonState:
    stack: tuple = ()
    expect: str = "value"       # value|done|key_or_end|key|colon|comma_or_end|value_or_end
    active: str = ""            # ""|string|number|literal
    consumed: int = 0
    # active string state
    str_kind: str = ""          # ""|free|targets
    str_targets: tuple[str, ...] = ()
    str_cands: tuple[int, ...] = ()
    str_is_key: bool = False
    str_pos: int = 0
    str_count: int = 0
    str_min: int = 0
    str_max: int = 0
    str_esc: str = ""           # ""|esc|u|sur_bs|sur_u
    str_hex: str = ""
    str_high: int = -1
    utf_need: int = 0
    utf_cp: int = 0
    utf_min: int = 0
    utf_max: int = 0
    utf_opts: tuple[bytes, ...] = ()
    # active number state
    num_text: str = ""
    num_node: int = -1
    # active literal state
    lit_target: str = ""
    lit_pos: int = 0


_WS_BYTES = frozenset({0x20, 0x09, 0x0A, 0x0D})
_DIGITS = "0123456789"
_HEX = "0123456789abcdefABCDEF"
_NUM_CHARS = "-+.eE0123456789"
_BASIC_ESCAPES = {
    ord('"'): '"', ord("\\"): "\\", ord("/"): "/", ord("b"): "\b",
    ord("f"): "\f", ord("n"): "\n", ord("r"): "\r", ord("t"): "\t",
}


def _num_prefix_state(text: str, is_int: bool) -> str:
    """Return start|after_minus|after_dot|after_exp_sign|complete|invalid."""
    if text == "":
        return "start"
    i = 0
    if text[0] == "-":
        i = 1
        if i >= len(text):
            return "after_minus"
    if i >= len(text):
        return "invalid"
    ch = text[i]
    if ch == "0":
        i += 1
        if i < len(text) and text[i] in _DIGITS:
            return "invalid"
    elif ch in "123456789":
        i += 1
        while i < len(text) and text[i] in _DIGITS:
            i += 1
    else:
        return "invalid"
    if i < len(text) and text[i] == ".":
        if is_int:
            return "invalid"
        i += 1
        if i >= len(text):
            return "after_dot"
        if text[i] not in _DIGITS:
            return "invalid"
        while i < len(text) and text[i] in _DIGITS:
            i += 1
    if i < len(text) and text[i] in "eE":
        if is_int:
            return "invalid"
        i += 1
        if i < len(text) and text[i] in "+-":
            i += 1
            if i >= len(text):
                return "after_exp_sign"
        if i >= len(text):
            return "after_exp_sign"
        if text[i] not in _DIGITS:
            return "invalid"
        while i < len(text) and text[i] in _DIGITS:
            i += 1
    if i != len(text):
        return "invalid"
    return "complete"


class Constraint:
    """Base interface for bounded byte-level constraints."""

    mode: str = ""
    max_bytes: int = DEFAULT_MAX_OUTPUT_BYTES

    def initial_state(self) -> Any:
        raise NotImplementedError

    def step_byte(self, state: Any, byte: int) -> tuple[Any | None, dict[str, Any] | None]:
        raise NotImplementedError

    def step_bytes(self, state: Any, raw: bytes) -> tuple[Any | None, dict[str, Any] | None]:
        cur = state
        for i, b in enumerate(raw):
            cur, err = self.step_byte(cur, int(b))
            if err is not None:
                return None, {**err, "at_byte": int(i), "byte_hex": f"{int(b):02x}", "token_bytes_hex": raw.hex()}
        return cur, None

    def accepting(self, state: Any) -> bool:
        raise NotImplementedError

    def describe(self, state: Any) -> dict[str, Any]:
        raise NotImplementedError

    def allowed_bytes(self, state: Any) -> list[int]:
        out: list[int] = []
        for b in range(256):
            nxt, err = self.step_byte(state, b)
            if err is None and nxt is not None:
                out.append(b)
        return out

    def decode_output(self, raw: bytes) -> dict[str, Any]:
        raise NotImplementedError

    def compile_summary(self) -> dict[str, Any]:
        return {}


class LiteralConstraint(Constraint):
    mode = "literal"

    def __init__(self, choices: Any, *, max_bytes: int = DEFAULT_MAX_OUTPUT_BYTES):
        if not isinstance(choices, (list, tuple)) or not choices:
            raise _err("invalid_constraint", "literal choices must be a non-empty list of strings",
                       reason="invalid_literal_choices", field="choices")
        if len(choices) > MAX_LITERAL_CHOICES:
            raise _err("invalid_constraint", f"at most {MAX_LITERAL_CHOICES} literal choices are supported",
                       reason="too_many_literal_choices", count=len(choices), max=MAX_LITERAL_CHOICES)
        seen: list[str] = []
        total = 0
        for i, item in enumerate(choices):
            if not isinstance(item, str) or item == "":
                raise _err("invalid_constraint", f"choices[{i}] must be a non-empty string",
                           reason="invalid_literal_choice", index=i)
            if len(item) > MAX_LITERAL_CHARS:
                raise _err("invalid_constraint", f"choices[{i}] is longer than {MAX_LITERAL_CHARS} chars",
                           reason="literal_choice_too_long", index=i, max_chars=MAX_LITERAL_CHARS)
            raw = item.encode("utf-8")
            total += len(raw)
            if total > MAX_LITERAL_TOTAL_BYTES:
                raise _err("invalid_constraint", f"literal choices exceed {MAX_LITERAL_TOTAL_BYTES} UTF-8 bytes",
                           reason="literal_choices_too_large", max_bytes=MAX_LITERAL_TOTAL_BYTES)
            if item not in seen:
                seen.append(item)
        longest = max(len(c.encode("utf-8")) for c in seen)
        if longest > max_bytes:
            raise _err(
                "invalid_constraint",
                f"longest literal choice ({longest} bytes) cannot fit within max_output_bytes={max_bytes}",
                reason="literal_exceeds_budget", max_output_bytes=int(max_bytes),
            )
        self.choices = tuple(seen)
        self.max_bytes = int(max_bytes)
        children: list[dict[int, int]] = [{}]
        terminal: list[bool] = [False]
        choice_node: list[int] = []
        node_prefix: list[bytes] = [b""]
        for choice in self.choices:
            raw = choice.encode("utf-8")
            node = 0
            for b in raw:
                nxt = children[node].get(b)
                if nxt is None:
                    nxt = len(children)
                    children[node][b] = nxt
                    children.append({})
                    terminal.append(False)
                    node_prefix.append(node_prefix[node] + bytes([b]))
                node = nxt
            terminal[node] = True
            choice_node.append(node)
        self.children = children
        self.terminal = terminal
        self.node_prefix = node_prefix
        self.choice_node = choice_node

    def initial_state(self) -> LiteralState:
        return LiteralState(node=0, consumed=0)

    def step_byte(self, state: LiteralState, byte: int) -> tuple[LiteralState | None, dict[str, Any] | None]:
        if state.consumed >= self.max_bytes:
            return None, {"reason": "budget_exhausted", "detail": "output_byte_budget",
                          "consumed": int(state.consumed), "max_output_bytes": int(self.max_bytes)}
        nxt = self.children[state.node].get(int(byte))
        if nxt is None:
            return None, {
                "reason": "unexpected_byte", "expected_bytes": sorted(self.children[state.node].keys()),
                "byte": int(byte), "byte_hex": f"{int(byte):02x}",
            }
        return LiteralState(node=nxt, consumed=state.consumed + 1), None

    def accepting(self, state: LiteralState) -> bool:
        return bool(self.terminal[state.node])

    def describe(self, state: LiteralState) -> dict[str, Any]:
        prefix = self.node_prefix[state.node]
        allowed = sorted(self.children[state.node].keys())
        candidates = [
            {"choice": c, "matched_prefix_bytes": len(prefix),
             "remaining_bytes": len(c.encode("utf-8")) - len(prefix), "complete": c.encode("utf-8") == prefix}
            for c in self.choices if c.encode("utf-8").startswith(prefix)
        ]
        tail = _utf8_tail_info(prefix, complete=self.terminal[state.node])
        return {
            "mode": "literal",
            "state": "literal_complete" if self.terminal[state.node] else "literal_prefix",
            "parser_state": "literal complete (accepting)" if self.terminal[state.node] else "literal prefix in progress",
            "accepting": bool(self.terminal[state.node]),
            "node": int(state.node),
            "prefix_bytes_hex": prefix.hex(),
            "prefix_text_preview": prefix.decode("utf-8", "replace"),
            "prefix_complete_utf8": bool(tail["complete"]),
            "partial_utf8": tail,
            "consumed_bytes": int(state.consumed),
            "max_output_bytes": int(self.max_bytes),
            "allowed_bytes": allowed,
            "candidate_choices": candidates,
            "expected": "EOS (termination) or continue an extension of a complete choice" if self.terminal[state.node] and allowed else (
                "EOS (termination)" if self.terminal[state.node] else "continue a matching literal"
            ),
        }

    def decode_output(self, raw: bytes) -> dict[str, Any]:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            return {
                "complete": False, "error": "invalid_utf8_final", "message": str(exc),
                "normalized": None, "normalized_json": None, "preview": raw.decode("utf-8", "replace"),
            }
        choice = text if text in self.choices else None
        return {
            "complete": choice is not None,
            "choice": choice,
            "normalized": text,
            "normalized_json": choice,
            "matched_choice": choice,
            "preview": text,
            "escape_normalization": "literal choices are exact UTF-8 byte strings",
        }

    def compile_summary(self) -> dict[str, Any]:
        return {
            "mode": "literal",
            "choices": list(self.choices),
            "choice_bytes": [{"choice": c, "bytes_hex": c.encode("utf-8").hex(), "bytes": len(c.encode("utf-8"))} for c in self.choices],
            "finals": [{"text": c, "node": int(n)} for c, n in zip(self.choices, self.choice_node)],
            "state_count": len(self.children),
            "max_output_bytes": int(self.max_bytes),
        }


def _utf8_tail_info(raw: bytes, *, complete: bool) -> dict[str, Any]:
    """Inspect whether raw bytes end in an incomplete but valid UTF-8 sequence."""
    if not raw:
        return {"complete": True, "pending_continuation_bytes": 0, "tail_hex": "", "valid": True}
    try:
        raw.decode("utf-8")
        return {"complete": True, "pending_continuation_bytes": 0, "tail_hex": "", "valid": True}
    except UnicodeDecodeError as exc:
        reason = str(exc.reason)
        if "unexpected end of data" in reason:
            # Determine how many continuation bytes the trailing lead byte expects.
            tail = raw[exc.start:]
            need = 0
            if tail and 0xC2 <= tail[0] <= 0xDF:
                need = 2
            elif tail and 0xE0 <= tail[0] <= 0xEF:
                need = 3
            elif tail and 0xF0 <= tail[0] <= 0xF4:
                need = 4
            expected = max(0, need - len(tail))
            return {
                "complete": False, "pending_continuation_bytes": int(expected),
                "tail_hex": tail.hex(), "valid": True,
                "preview": raw.decode("utf-8", "replace"),
                "note": "token bytes may end inside a multi-byte UTF-8 code point; continuation bytes remain constrained",
            }
        return {
            "complete": False, "pending_continuation_bytes": 0, "tail_hex": raw[exc.start:].hex(),
            "valid": False, "preview": raw.decode("utf-8", "replace"),
        }
    except Exception:
        return {"complete": bool(complete), "pending_continuation_bytes": 0, "tail_hex": "", "valid": True}


class JsonConstraint(Constraint):
    mode = "json_schema"

    def __init__(self, schema: CompiledSchema, *, max_bytes: int = DEFAULT_MAX_OUTPUT_BYTES):
        self.schema = schema
        self.nodes = schema.nodes
        self.root_id = int(schema.root_id)
        self.max_bytes = int(max_bytes)
        root = self.nodes[self.root_id]
        if root.kind in ("object", "array") and max_bytes < 2:
            raise _err(
                "invalid_constraint", f"max_output_bytes={max_bytes} cannot hold even an empty {root.kind}",
                reason="schema_exceeds_budget", max_output_bytes=int(max_bytes),
            )

    def initial_state(self) -> JsonState:
        return JsonState()

    # ------------------------------------------------------------ helpers
    def _value_node(self, state: JsonState) -> SchemaNode:
        if not state.stack:
            return self.nodes[self.root_id]
        top = state.stack[-1]
        if top[0] == "o":
            node = self.nodes[top[1]]
            return self.nodes[node.prop_ids[top[4]]]
        node = self.nodes[top[1]]
        if node.item_id is None:
            raise RuntimeError("array value requested without items schema")
        return self.nodes[node.item_id]

    def _expect_from_stack(self, stack: tuple) -> str:
        if not stack:
            return "value"
        top = stack[-1]
        if top[0] == "o":
            phase = top[3]
            return {0: "key_or_end", 1: "key", 2: "colon", 3: "value", 4: "comma_or_end"}[phase]
        phase = top[2]
        return {0: "value_or_end", 1: "value", 2: "comma_or_end"}[phase]

    def _start_value(self, state: JsonState, byte: int) -> tuple[JsonState | None, dict[str, Any] | None]:
        node = self._value_node(state)
        b = int(byte)
        enum_vals = node.enum_values
        if b == ord("{"):
            if node.kind != "object":
                return None, {"reason": "type_mismatch", "expected": node.kind, "got": "object", "path": node.path, "byte": b}
            stack = state.stack + (("o", node.id, 0, 0, -1),)
            return replace(state, stack=stack, expect="key_or_end", active="", consumed=state.consumed + 1), None
        if b == ord("["):
            if node.kind != "array":
                return None, {"reason": "type_mismatch", "expected": node.kind, "got": "array", "path": node.path, "byte": b}
            stack = state.stack + (("a", node.id, 0, 0),)
            return replace(state, stack=stack, expect="value_or_end", active="", consumed=state.consumed + 1), None
        if b == ord('"'):
            if node.kind != "string":
                return None, {"reason": "type_mismatch", "expected": node.kind, "got": "string", "path": node.path, "byte": b}
            if node.string_values is not None:
                targets = node.string_values
                if not targets:
                    return None, {"reason": "enum_mismatch", "path": node.path, "message": "no allowed string values"}
                return replace(
                    state, active="string", str_kind="targets", str_targets=targets,
                    str_cands=tuple(range(len(targets))), str_is_key=False,
                    str_pos=0, str_count=0, str_min=node.min_len, str_max=node.max_len,
                    str_esc="", str_hex="", str_high=-1, utf_need=0, utf_cp=0, utf_opts=(),
                    consumed=state.consumed + 1,
                ), None
            return replace(
                state, active="string", str_kind="free", str_targets=(), str_cands=(),
                str_is_key=False, str_pos=0, str_count=0, str_min=node.min_len, str_max=node.max_len,
                str_esc="", str_hex="", str_high=-1, utf_need=0, utf_cp=0, utf_opts=(),
                consumed=state.consumed + 1,
            ), None
        if b in (ord("t"), ord("f"), ord("n")):
            if node.kind == "boolean":
                targets = ("true", "false")
            elif node.kind == "null":
                targets = ("null",)
            else:
                return None, {"reason": "type_mismatch", "expected": node.kind, "got": "literal", "path": node.path, "byte": b}
            if enum_vals is not None:
                allowed_vals = [v for v in enum_vals]
                if node.kind == "boolean":
                    targets = tuple(t for t in targets if any(isinstance(v, bool) and (t == "true") == v for v in allowed_vals))
                elif node.kind == "null":
                    targets = tuple(t for t in targets if any(v is None for v in allowed_vals))
            matching = [t for t in targets if t.encode()[0] == b]
            if not matching:
                return None, {"reason": "enum_mismatch" if enum_vals is not None else "unexpected_byte",
                              "path": node.path, "byte": b, "byte_hex": f"{b:02x}",
                              "expected_literals": list(targets)}
            target = matching[0]
            return replace(state, active="literal", lit_target=target, lit_pos=1,
                           consumed=state.consumed + 1), None
        if b == ord("-") or b in _DIGITS.encode():
            if node.kind not in ("integer", "number"):
                return None, {"reason": "type_mismatch", "expected": node.kind, "got": "number", "path": node.path, "byte": b}
            ch = chr(b)
            if _num_prefix_state(ch, node.integer) == "invalid":
                return None, {"reason": "invalid_number", "path": node.path, "byte_hex": f"{b:02x}",
                              "detail": "number cannot start with this byte"}
            if not self._num_candidate_feasible(ch, node):
                return None, {"reason": "number_out_of_bounds", "path": node.path,
                              "byte_hex": f"{b:02x}", "detail": "no completion of this numeric prefix satisfies the schema bounds/enum"}
            return replace(state, active="number", num_text=ch, num_node=node.id,
                           consumed=state.consumed + 1), None
        return None, {
            "reason": "unexpected_byte", "path": node.path, "expected_type": node.kind,
            "byte": b, "byte_hex": f"{b:02x}",
            "expected_start_bytes": sorted(set([ord('"'), ord('{'), ord('['), ord('t'), ord('f'), ord('n'), ord('-'), *[ord(c) for c in _DIGITS]])),
        }

    def _complete_value(self, state: JsonState, *, node: SchemaNode | None = None,
                        instance: Any = None, consumed: int | None = None) -> tuple[JsonState | None, dict[str, Any] | None]:
        s = replace(state, active="", str_kind="", str_targets=(), str_cands=(), str_is_key=False,
                    str_pos=0, str_count=0, str_esc="", str_hex="", str_high=-1,
                    utf_need=0, utf_cp=0, utf_opts=(), num_text="", num_node=-1, lit_target="", lit_pos=0)
        if consumed is not None:
            s = replace(s, consumed=int(consumed))
        if not s.stack:
            return replace(s, expect="done"), None
        top = s.stack[-1]
        rest = s.stack[:-1]
        if top[0] == "o":
            node_o = self.nodes[top[1]]
            seen = top[2] | (1 << int(top[4]))
            new_top = ("o", top[1], seen, 4, -1)
            new_stack = rest + (new_top,)
            return replace(s, stack=new_stack, expect="comma_or_end"), None
        node_a = self.nodes[top[1]]
        count = int(top[2]) + 1
        new_top = ("a", top[1], count, 2)
        new_stack = rest + (new_top,)
        return replace(s, stack=new_stack, expect="comma_or_end"), None

    def _accept_char(self, state: JsonState, ch: str) -> tuple[JsonState | None, dict[str, Any] | None]:
        if state.str_kind == "targets":
            pos = state.str_pos
            new_cands = tuple(
                i for i in state.str_cands
                if pos < len(state.str_targets[i]) and state.str_targets[i][pos] == ch
            )
            if not new_cands:
                if state.str_is_key:
                    return None, {"reason": "unknown_property", "char": ch, "position": int(pos),
                                  "expected_properties": [state.str_targets[i] for i in state.str_cands]}
                return None, {"reason": "enum_mismatch", "char": ch, "position": int(pos),
                              "expected_strings": [state.str_targets[i] for i in state.str_cands]}
            return replace(state, str_cands=new_cands, str_pos=pos + 1, str_count=state.str_count + 1), None
        count = state.str_count + 1
        if count > state.str_max:
            return None, {"reason": "string_too_long", "length": int(count), "max_length": int(state.str_max)}
        return replace(state, str_count=count), None

    def _target_first_units(self, state: JsonState) -> list[int]:
        out: list[int] = []
        pos = state.str_pos
        for ci in state.str_cands:
            target = state.str_targets[ci]
            if pos >= len(target):
                continue
            cp = ord(target[pos])
            unit = cp if cp <= 0xFFFF else 0xD800 + ((cp - 0x10000) >> 10)
            if unit not in out:
                out.append(unit)
        return out

    def _target_low_units(self, state: JsonState) -> list[int]:
        out: list[int] = []
        pos = state.str_pos
        for ci in state.str_cands:
            target = state.str_targets[ci]
            if pos >= len(target):
                continue
            cp = ord(target[pos])
            if cp > 0xFFFF:
                high = 0xD800 + ((cp - 0x10000) >> 10)
                if high != state.str_high:
                    continue
                low = 0xDC00 + ((cp - 0x10000) & 0x3FF)
                if low not in out:
                    out.append(low)
        return out

    def _string_byte(self, state: JsonState, byte: int) -> tuple[JsonState | None, dict[str, Any] | None]:
        b = int(byte)
        # Pending escaped high surrogate requires \uXXXX low surrogate.
        if state.str_esc == "sur_bs":
            if b != ord("\\"):
                return None, {"reason": "invalid_unicode_escape", "detail": "high surrogate must be followed by \\uXXXX low surrogate", "byte_hex": f"{b:02x}"}
            return replace(state, str_esc="sur_u", str_hex=""), None
        if state.str_esc == "sur_u":
            if b != ord("u"):
                return None, {"reason": "invalid_unicode_escape", "detail": "high surrogate must be followed by a literal \\u escape", "byte_hex": f"{b:02x}"}
            return replace(state, str_esc="sur_hex", str_hex=""), None
        if state.str_esc == "sur_hex":
            if chr(b) not in _HEX:
                return None, {"reason": "invalid_unicode_escape", "detail": "expected hex digit in low surrogate escape", "byte_hex": f"{b:02x}"}
            if state.str_kind == "targets":
                digit = chr(b).upper()
                options = [f"{u:04X}" for u in self._target_low_units(state)]
                prefix = state.str_hex.upper() + digit
                if not any(o.startswith(prefix) for o in options):
                    return None, {
                        "reason": "unknown_property" if state.str_is_key else "enum_mismatch",
                        "detail": "low surrogate escape does not match any allowed target",
                        "hex_prefix": prefix,
                    }
                hx = prefix
            else:
                hx = state.str_hex + chr(b)
            if len(hx) < 4:
                return replace(state, str_hex=hx), None
            low = int(hx, 16)
            if not (0xDC00 <= low <= 0xDFFF):
                return None, {"reason": "invalid_unicode_escape", "detail": "second escape is not a low surrogate", "code_unit": int(low)}
            if state.str_kind == "targets":
                allowed_lows = self._target_low_units(state)
                if low not in allowed_lows:
                    return None, {
                        "reason": "unknown_property" if state.str_is_key else "enum_mismatch",
                        "detail": "low surrogate escape does not match any allowed target",
                        "code_unit": int(low),
                    }
            cp = 0x10000 + ((int(state.str_high) - 0xD800) << 10) + (low - 0xDC00)
            s, err = self._accept_char(replace(state, str_esc="", str_hex="", str_high=-1), chr(cp))
            return s, err
        if state.str_esc == "u":
            if chr(b) not in _HEX:
                return None, {"reason": "invalid_unicode_escape", "detail": "expected hex digit", "byte_hex": f"{b:02x}"}
            if state.str_kind == "targets":
                digit = chr(b).upper()
                options = [f"{u:04X}" for u in self._target_first_units(state)]
                prefix = state.str_hex.upper() + digit
                if not any(o.startswith(prefix) for o in options):
                    return None, {
                        "reason": "unknown_property" if state.str_is_key else "enum_mismatch",
                        "detail": "unicode escape does not match any allowed target",
                        "hex_prefix": prefix,
                        "allowed_units": options[:8],
                    }
                hx = prefix
            else:
                hx = state.str_hex + chr(b)
            if len(hx) < 4:
                return replace(state, str_hex=hx), None
            cp = int(hx, 16)
            if state.str_kind == "targets":
                units = self._target_first_units(state)
                if cp not in units:
                    return None, {
                        "reason": "unknown_property" if state.str_is_key else "enum_mismatch",
                        "detail": "unicode escape does not match any allowed target",
                        "code_unit": int(cp),
                    }
                if 0xD800 <= cp <= 0xDBFF:
                    new_cands = tuple(
                        ci for ci in state.str_cands
                        if state.str_pos < len(state.str_targets[ci])
                        and ord(state.str_targets[ci][state.str_pos]) > 0xFFFF
                        and (0xD800 + ((ord(state.str_targets[ci][state.str_pos]) - 0x10000) >> 10)) == cp
                    )
                    if not new_cands:
                        return None, {
                            "reason": "unknown_property" if state.str_is_key else "enum_mismatch",
                            "detail": "high surrogate escape does not match any allowed target",
                        }
                    return replace(state, str_cands=new_cands, str_esc="sur_bs", str_hex="", str_high=int(cp)), None
                ch = chr(cp)
                return self._accept_char(replace(state, str_esc="", str_hex="", str_high=-1), ch)
            if 0xD800 <= cp <= 0xDBFF:
                return replace(state, str_esc="sur_bs", str_hex="", str_high=int(cp)), None
            if 0xDC00 <= cp <= 0xDFFF:
                return None, {"reason": "invalid_unicode_escape", "detail": "unpaired low surrogate", "code_unit": int(cp)}
            return self._accept_char(replace(state, str_esc="", str_hex="", str_high=-1), chr(cp))
        if state.str_esc == "esc":
            if b in _BASIC_ESCAPES:
                return self._accept_char(replace(state, str_esc=""), _BASIC_ESCAPES[b])
            if b == ord("u"):
                return replace(state, str_esc="u", str_hex=""), None
            return None, {"reason": "invalid_escape", "byte_hex": f"{b:02x}", "allowed": ['"', "\\", "/", "b", "f", "n", "r", "t", "u"]}
        # Raw UTF-8 continuation state.
        if state.utf_need > 0:
            if not (0x80 <= b <= 0xBF):
                return None, {
                    "reason": "invalid_utf8_continuation", "expected": "80..bf", "byte_hex": f"{b:02x}",
                    "pending_continuation_bytes": int(state.utf_need),
                }
            if state.str_kind == "targets":
                opts = tuple(seq[1:] for seq in state.utf_opts if seq and seq[0] == b)
                if not opts:
                    expected_bytes = sorted({seq[0] for seq in state.utf_opts if seq})
                    return None, {
                        "reason": "unknown_property" if state.str_is_key else "enum_mismatch",
                        "detail": "UTF-8 continuation byte does not match any allowed target",
                        "expected_continuation_bytes": expected_bytes,
                        "byte_hex": f"{b:02x}",
                    }
            else:
                opts = ()
            need = state.utf_need - 1
            cp = (state.utf_cp << 6) | (b & 0x3F)
            low_possible = cp << (6 * need)
            high_possible = ((cp + 1) << (6 * need)) - 1
            if high_possible < state.utf_min or low_possible > state.utf_max:
                return None, {"reason": "invalid_utf8", "detail": "sequence would decode outside the valid scalar range or is overlong", "byte_hex": f"{b:02x}"}
            if need > 0:
                return replace(state, utf_need=need, utf_cp=cp, utf_opts=opts), None
            s, err = self._accept_char(replace(state, utf_need=0, utf_cp=0, utf_opts=()), chr(cp))
            return s, err
        if b == 0x22:  # closing quote
            if state.str_kind == "targets":
                complete_cands = tuple(i for i in state.str_cands if len(state.str_targets[i]) == state.str_pos)
                if not complete_cands:
                    if state.str_is_key:
                        return None, {"reason": "key_incomplete_or_unknown",
                                      "expected_properties": [state.str_targets[i] for i in state.str_cands]}
                    return None, {"reason": "string_incomplete_or_mismatch",
                                  "expected_strings": [state.str_targets[i] for i in state.str_cands]}
                if state.str_is_key:
                    if not state.stack or state.stack[-1][0] != "o":
                        return None, {"reason": "internal_state", "detail": "key string outside object"}
                    top = state.stack[-1]
                    target_name = state.str_targets[int(complete_cands[0])]
                    node_o = self.nodes[top[1]]
                    prop_idx = node_o.prop_names.index(target_name)
                    seen = top[2]
                    if seen & (1 << prop_idx):
                        return None, {"reason": "duplicate_property", "property": node_o.prop_names[prop_idx]}
                    new_top = ("o", top[1], seen, 2, prop_idx)
                    new_stack = state.stack[:-1] + (new_top,)
                    return replace(state, stack=new_stack, expect="colon", active="",
                                   str_kind="", str_targets=(), str_cands=(), str_is_key=False,
                                   str_pos=0, str_count=0, str_esc="", str_hex="", str_high=-1,
                                   utf_need=0, utf_cp=0, utf_opts=()), None
                # value string closing
                node = self._value_node(state)
                # Reconstruct decoded string for exact enum/const check: not
                # needed because candidate matching tracked decoded chars; use
                # schema validation at completion for non-string enum only.
                return self._complete_value(state, node=node)
            if state.str_count < state.str_min:
                return None, {"reason": "string_too_short", "length": int(state.str_count), "min_length": int(state.str_min)}
            node = self._value_node(state)
            return self._complete_value(state, node=node)
        if b == 0x5C:  # backslash
            if state.str_kind == "free" and state.str_count >= state.str_max:
                return None, {"reason": "string_too_long", "length": int(state.str_count),
                              "max_length": int(state.str_max),
                              "detail": "string has reached maxLength; only the closing quote is allowed"}
            if state.str_kind == "targets":
                if not any(state.str_pos < len(state.str_targets[ci]) for ci in state.str_cands):
                    return None, {
                        "reason": "unknown_property" if state.str_is_key else "enum_mismatch",
                        "detail": "no remaining target characters; only the closing quote is allowed",
                    }
            return replace(state, str_esc="esc"), None
        if b < 0x20:
            return None, {"reason": "invalid_control_char", "byte_hex": f"{b:02x}", "detail": "unescaped control characters are not valid JSON strings"}
        if 0x20 <= b <= 0x7F:
            return self._accept_char(state, chr(b))
        if state.str_kind == "free" and state.str_count >= state.str_max:
            return None, {"reason": "string_too_long", "length": int(state.str_count),
                          "max_length": int(state.str_max),
                          "detail": "string has reached maxLength; only the closing quote is allowed"}
        if 0xC2 <= b <= 0xDF:
            need, cp, lo, hi = 1, b & 0x1F, 0x80, 0x7FF
        elif 0xE0 <= b <= 0xEF:
            need, cp, lo, hi = 2, b & 0x0F, 0x800, (0xD7FF if b == 0xED else 0xFFFF)
        elif 0xF0 <= b <= 0xF4:
            need, cp, lo, hi = 3, b & 0x07, 0x10000, 0x10FFFF
        else:
            return None, {"reason": "invalid_utf8", "byte_hex": f"{b:02x}", "detail": "invalid UTF-8 lead/continuation byte"}
        opts: tuple[bytes, ...] = ()
        if state.str_kind == "targets":
            viable: list[bytes] = []
            pos = state.str_pos
            for ci in state.str_cands:
                target = state.str_targets[ci]
                if pos >= len(target):
                    continue
                ch_bytes = target[pos].encode("utf-8")
                if len(ch_bytes) > 1 and ch_bytes[0] == b and ch_bytes[1:] not in viable:
                    viable.append(ch_bytes[1:])
            if not viable:
                return None, {
                    "reason": "unknown_property" if state.str_is_key else "enum_mismatch",
                    "detail": "UTF-8 lead byte does not match any allowed target",
                    "byte_hex": f"{b:02x}",
                }
            opts = tuple(viable)
        return replace(state, utf_need=need, utf_cp=cp, utf_min=lo, utf_max=hi, utf_opts=opts), None

    def _int_bounds(self, node: SchemaNode) -> tuple[int | None, int | None]:
        lo = hi = None
        if node.min_value is not None:
            lo = int(node.min_value) + (1 if node.min_exclusive else 0)
        if node.max_value is not None:
            hi = int(node.max_value) - (1 if node.max_exclusive else 0)
        return lo, hi

    def _int_achievable_intervals(self, text: str, max_len: int) -> list[tuple[int, int]]:
        state = _num_prefix_state(text, True)
        if state == "invalid" or state not in ("complete", "after_minus"):
            return []
        rem = max(0, int(max_len) - len(text))
        intervals: list[tuple[int, int]] = []

        def within(v: int) -> bool:
            return True

        if state == "after_minus":
            for k in range(1, rem + 1):
                p10 = 10 ** k
                low_mag = 10 ** (k - 1)
                intervals.append((-(p10 - 1), -low_mag))
            return intervals
        val = int(text)
        intervals.append((val, val))
        can_extend = text not in ("0", "-0")
        if not can_extend:
            return intervals
        for k in range(1, rem + 1):
            p10 = 10 ** k
            base = val * p10
            if val >= 0:
                intervals.append((base, base + p10 - 1))
            else:
                intervals.append((base - (p10 - 1), base))
        return intervals

    def _int_feasible(self, text: str, node: SchemaNode) -> bool:
        lo, hi = self._int_bounds(node)
        if lo is not None and hi is not None and lo > hi:
            return False
        intervals = self._int_achievable_intervals(text, MAX_NUMBER_CHARS)
        if not intervals:
            return False
        enum_vals = [int(v) for v in node.enum_values] if node.enum_values is not None else None
        for a, b in intervals:
            if lo is not None:
                a = max(a, lo)
            if hi is not None:
                b = min(b, hi)
            if a > b:
                continue
            if enum_vals is None:
                return True
            if any(a <= ev <= b for ev in enum_vals):
                return True
        return False

    def _num_candidate_feasible(self, text: str, node: SchemaNode) -> bool:
        if node.integer:
            return self._int_feasible(text, node)
        # Bounded numeric syntax; bounds for decimal numbers are validated at completion.
        return True

    def _num_complete_ok(self, text: str, node: SchemaNode) -> bool:
        if _num_prefix_state(text, node.integer) != "complete":
            return False
        try:
            value: Any = int(text) if node.integer else float(text)
        except Exception:
            return False
        if not node.integer and not math.isfinite(float(value)):
            return False
        if not _number_in_bounds(node, value):
            return False
        if node.enum_values is not None:
            if not any(_number_ok(value, ev) for ev in node.enum_values):
                return False
        return True

    def step_byte(self, state: JsonState, byte: int) -> tuple[JsonState | None, dict[str, Any] | None]:
        b = int(byte)
        if state.consumed >= self.max_bytes:
            return None, {
                "reason": "budget_exhausted", "detail": "output_byte_budget",
                "consumed": int(state.consumed), "max_output_bytes": int(self.max_bytes),
                "byte_hex": f"{b:02x}",
            }
        if state.active == "string":
            nxt, err = self._string_byte(state, b)
            if err is not None or nxt is None:
                return None, err
            return replace(nxt, consumed=state.consumed + 1), err
        if state.active == "literal":
            want = state.lit_target[state.lit_pos]
            if chr(b) != want:
                return None, {
                    "reason": "unexpected_byte", "expected_literal": state.lit_target,
                    "expected_char": want, "byte_hex": f"{b:02x}",
                }
            pos = state.lit_pos + 1
            if pos >= len(state.lit_target):
                return self._complete_value(replace(state, consumed=state.consumed + 1), node=self._value_node(replace(state, active="")))
            return replace(state, consumed=state.consumed + 1, lit_pos=pos), None
        if state.active == "number":
            node = self.nodes[state.num_node] if state.num_node >= 0 else self._value_node(state)
            ch = chr(b)
            if ch in _NUM_CHARS:
                candidate = state.num_text + ch
                if len(candidate) <= MAX_NUMBER_CHARS and _num_prefix_state(candidate, node.integer) != "invalid":
                    if not self._num_candidate_feasible(candidate, node):
                        return None, {
                            "reason": "number_out_of_bounds", "path": node.path,
                            "byte_hex": f"{b:02x}", "text": candidate,
                            "detail": "appending this byte cannot complete to a number satisfying schema bounds/enum",
                        }
                    return replace(state, num_text=candidate, consumed=state.consumed + 1), None
                if len(candidate) > MAX_NUMBER_CHARS:
                    return None, {"reason": "number_too_long", "max_chars": MAX_NUMBER_CHARS, "text": state.num_text}
                # invalid extension -> fall through to delimiter/completion check
            if self._num_complete_ok(state.num_text, node):
                # finalize number, then replay this byte in the parent/root state
                s2, err = self._complete_value(replace(state, active="", num_text="", num_node=-1), node=node)
                if err is not None:
                    return None, err
                return self.step_byte(s2, b)
            return None, {
                "reason": "number_incomplete_or_invalid", "text": state.num_text,
                "byte_hex": f"{b:02x}", "detail": "number ended before completion or violates schema bounds/enum",
            }

        expect = state.expect
        if expect == "done":
            return None, {
                "reason": "trailing_content", "byte": b, "byte_hex": f"{b:02x}",
                "detail": "the JSON value is complete; no content bytes are allowed after it",
            }
        if expect == "value":
            return self._start_value(replace(state, consumed=state.consumed), b)
        if expect == "value_or_end":
            if not state.stack or state.stack[-1][0] != "a":
                return None, {"reason": "internal_state", "detail": "value_or_end outside array"}
            top = state.stack[-1]
            node = self.nodes[top[1]]
            if b == ord("]"):
                if node.min_items > 0:
                    return None, {"reason": "array_too_short", "min_items": int(node.min_items), "count": int(top[2])}
                s2, err = self._close_container(replace(state, consumed=state.consumed + 1), b)
                return s2, err
            return self._start_value(state, b)
        if expect in ("key_or_end", "key"):
            if not state.stack or state.stack[-1][0] != "o":
                return None, {"reason": "internal_state", "detail": "key expectation outside object"}
            top = state.stack[-1]
            node = self.nodes[top[1]]
            seen = int(top[2])
            if b == ord("}"):
                if expect == "key" or (seen & node.required_mask) != node.required_mask:
                    missing = [name for i, name in enumerate(node.prop_names)
                               if (node.required_mask & (1 << i)) and not (seen & (1 << i))]
                    return None, {
                        "reason": "missing_required_property" if missing else "unexpected_byte",
                        "missing_required": missing, "byte_hex": f"{b:02x}",
                    }
                return self._close_container(replace(state, consumed=state.consumed + 1), b)
            if b != ord('"'):
                return None, {"reason": "unexpected_byte", "expected": 'key string or "}"', "byte_hex": f"{b:02x}"}
            remaining = [i for i in range(len(node.prop_names)) if not (seen & (1 << i))]
            if not remaining:
                return None, {"reason": "unknown_property", "detail": "all declared properties already present", "byte_hex": f"{b:02x}"}
            targets = tuple(node.prop_names[i] for i in remaining)
            return replace(
                state, active="string", str_kind="targets", str_targets=targets,
                str_cands=tuple(range(len(targets))), str_is_key=True,
                str_pos=0, str_count=0, str_min=1, str_max=MAX_STRING_LENGTH,
                str_esc="", str_hex="", str_high=-1, utf_need=0, utf_cp=0, utf_opts=(),
                consumed=state.consumed + 1,
            ), None
        if expect == "colon":
            if b != ord(":"):
                return None, {"reason": "unexpected_byte", "expected": ":", "byte_hex": f"{b:02x}"}
            top = state.stack[-1]
            node = self.nodes[top[1]]
            new_top = ("o", top[1], top[2], 3, top[4])
            return replace(state, stack=state.stack[:-1] + (new_top,), expect="value",
                           consumed=state.consumed + 1), None
        if expect == "comma_or_end":
            if not state.stack:
                return None, {"reason": "internal_state", "detail": "comma_or_end without container"}
            top = state.stack[-1]
            node = self.nodes[top[1]]
            if top[0] == "a":
                count = int(top[2])
                if b == ord(","):
                    if count >= node.max_items:
                        return None, {"reason": "array_too_long", "max_items": int(node.max_items), "count": count}
                    new_top = ("a", top[1], count, 1)
                    return replace(state, stack=state.stack[:-1] + (new_top,), expect="value",
                                   consumed=state.consumed + 1), None
                if b == ord("]"):
                    if count < node.min_items:
                        return None, {"reason": "array_too_short", "min_items": int(node.min_items), "count": count}
                    return self._close_container(replace(state, consumed=state.consumed + 1), b)
                return None, {"reason": "unexpected_byte", "expected": "',' or ']'", "byte_hex": f"{b:02x}"}
            seen = int(top[2])
            if b == ord(","):
                remaining = [i for i in range(len(node.prop_names)) if not (seen & (1 << i))]
                if not remaining:
                    return None, {"reason": "trailing_comma_or_no_remaining_properties", "byte_hex": f"{b:02x}"}
                new_top = ("o", top[1], seen, 1, -1)
                return replace(state, stack=state.stack[:-1] + (new_top,), expect="key",
                               consumed=state.consumed + 1), None
            if b == ord("}"):
                if (seen & node.required_mask) != node.required_mask:
                    missing = [name for i, name in enumerate(node.prop_names)
                               if (node.required_mask & (1 << i)) and not (seen & (1 << i))]
                    return None, {"reason": "missing_required_property", "missing_required": missing}
                return self._close_container(replace(state, consumed=state.consumed + 1), b)
            return None, {"reason": "unexpected_byte", "expected": "',' or '}'", "byte_hex": f"{b:02x}"}
        return None, {"reason": "internal_state", "expect": expect, "byte_hex": f"{b:02x}"}

    def _close_container(self, state: JsonState, byte: int) -> tuple[JsonState | None, dict[str, Any] | None]:
        if not state.stack:
            return None, {"reason": "internal_state", "detail": "closing container without stack"}
        top = state.stack[-1]
        rest = state.stack[:-1]
        s = replace(state, stack=rest, expect=self._expect_from_stack(rest))
        # Complete the container as a value in its parent (or root).
        return self._complete_value(s)

    def accepting(self, state: JsonState) -> bool:
        if state.active == "number":
            if state.stack:
                return False
            node = self.nodes[state.num_node] if state.num_node >= 0 else self.nodes[self.root_id]
            return self._num_complete_ok(state.num_text, node)
        if state.active:
            return False
        return state.expect == "done" and not state.stack

    def _next_value_schema_desc(self, state: JsonState) -> dict[str, Any] | None:
        if state.active != "" or state.expect not in ("value", "value_or_end"):
            return None
        if state.expect == "value_or_end":
            if not state.stack or state.stack[-1][0] != "a":
                return None
            if state.stack[-1][2] == 0 and self.nodes[state.stack[-1][1]].min_items == 0:
                pass
        try:
            node = self._value_node(state)
        except Exception:
            return None
        return {"path": node.path, "type": node.kind}

    def describe(self, state: JsonState) -> dict[str, Any]:
        allowed = self.allowed_bytes(state)
        accepting = self.accepting(state)
        stack_desc: list[dict[str, Any]] = []
        for frame in state.stack:
            node = self.nodes[frame[1]]
            if frame[0] == "o":
                stack_desc.append({
                    "kind": "object", "path": node.path, "phase": ["key_or_end", "key", "colon", "value", "comma_or_end"][frame[3]],
                    "seen_properties": [name for i, name in enumerate(node.prop_names) if frame[2] & (1 << i)],
                    "remaining_properties": [name for i, name in enumerate(node.prop_names) if not (frame[2] & (1 << i))],
                    "required_remaining": [
                        name for i, name in enumerate(node.prop_names)
                        if (node.required_mask & (1 << i)) and not (frame[2] & (1 << i))
                    ],
                    "current_property": node.prop_names[frame[4]] if frame[4] >= 0 else None,
                })
            else:
                stack_desc.append({
                    "kind": "array", "path": node.path,
                    "phase": ["value_or_end", "value", "comma_or_end"][frame[2]],
                    "items_seen": int(frame[2]),
                    "min_items": int(node.min_items), "max_items": int(node.max_items),
                })
        active_desc: dict[str, Any] | None = None
        if state.active == "string":
            matching = [state.str_targets[i] for i in state.str_cands]
            if state.str_kind == "targets":
                matching = [t for i, t in zip(state.str_cands, matching) if len(t) >= state.str_pos]
            active_desc = {
                "kind": "string",
                "is_key": bool(state.str_is_key),
                "mode": state.str_kind,
                "decoded_length": int(state.str_count),
                "decoded_position": int(state.str_pos),
                "min_length": int(state.str_min), "max_length": int(state.str_max),
                "escape_state": state.str_esc or None,
                "hex_digits_collected": state.str_hex or None,
                "pending_high_surrogate": (hex(state.str_high) if state.str_high >= 0 else None),
                "matching_targets": matching[:8] if state.str_kind == "targets" else None,
                "utf8_pending_continuation_bytes": int(state.utf_need),
                "utf8_partial_codepoint": (hex(state.utf_cp) if state.utf_need else None),
            }
        elif state.active == "number":
            node = self.nodes[state.num_node] if state.num_node >= 0 else self.nodes[self.root_id]
            active_desc = {
                "kind": "number", "num_text": state.num_text,
                "complete_now": bool(self._num_complete_ok(state.num_text, node)),
                "integer": bool(node.integer),
                "path": node.path,
            }
        elif state.active == "literal":
            active_desc = {
                "kind": "literal", "target": state.lit_target,
                "matched_chars": int(state.lit_pos), "remaining": state.lit_target[state.lit_pos:],
            }
        if state.active == "number" and not state.stack:
            expect_desc = "root: number complete (accepting)" if accepting else "root: number in progress"
        elif state.active == "string" and not state.stack:
            expect_desc = "root: inside string" + (" (key)" if state.str_is_key else "")
        elif state.active == "literal" and not state.stack:
            expect_desc = f"root: matching literal {state.lit_target!r}"
        elif not state.stack:
            expect_desc = "complete JSON value (accepting)" if state.expect == "done" else "root: expecting a JSON value"
        elif state.expect == "value":
            node = self._value_node(state)
            expect_desc = f"expecting value for {node.path} ({node.kind})"
        elif state.expect == "value_or_end":
            node = self.nodes[state.stack[-1][1]]
            expect_desc = "expecting array item or ']'" + (" (empty close allowed)" if node.min_items == 0 else "")
        elif state.expect in ("key_or_end", "key"):
            node = self.nodes[state.stack[-1][1]]
            expect_desc = "expecting object key" + (" or '}'" if state.expect == "key_or_end" else "") + f" from {node.path}"
        elif state.expect == "colon":
            expect_desc = "expecting ':' after object key"
        elif state.expect == "comma_or_end":
            expect_desc = "expecting ',' or container close"
        else:
            expect_desc = state.expect
        utf_pending = 0
        if state.active == "string" and state.utf_need:
            utf_pending = int(state.utf_need)
        # ASCII display of allowed bytes
        ranges: list[str] = []
        if allowed:
            start = prev = allowed[0]
            for b in allowed[1:]:
                if b == prev + 1:
                    prev = b
                    continue
                ranges.append(_byte_range_str(start, prev))
                start = prev = b
            ranges.append(_byte_range_str(start, prev))
        return {
            "mode": "json_schema",
            "state": "accepting" if accepting else ("dead_end" if not allowed else "parsing"),
            "parser_state": expect_desc,
            "expect": state.expect,
            "active": active_desc,
            "stack": stack_desc,
            "accepting": bool(accepting),
            "consumed_bytes": int(state.consumed),
            "max_output_bytes": int(self.max_bytes),
            "allowed_bytes": allowed,
            "allowed_bytes_hex": [f"{b:02x}" for b in allowed],
            "allowed_bytes_display": [" ".join(ranges[i:i + 16]) for i in range(0, len(ranges), 16)],
            "partial_utf8": {
                "pending_continuation_bytes": utf_pending,
                "partial_codepoint": (hex(state.utf_cp) if utf_pending else None),
                "note": "UTF-8 continuation bytes are the only allowed string bytes until the code point completes" if utf_pending else "no partial UTF-8 code point pending",
            },
            "next_value_schema": self._next_value_schema_desc(state),
        }

    def decode_output(self, raw: bytes) -> dict[str, Any]:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            return {
                "complete": False, "error": "invalid_utf8_final", "message": str(exc),
                "normalized": None, "normalized_json": None,
                "preview": raw.decode("utf-8", "replace"),
            }
        try:
            value = json.loads(text)
        except Exception as exc:
            return {
                "complete": False, "error": "invalid_json_final", "message": str(exc),
                "preview": text, "normalized": None, "normalized_json": None,
            }
        err = validate_instance(self.schema, value)
        if err:
            return {
                "complete": False, "error": "schema_validation_failed", "validation_error": err,
                "preview": text, "normalized": value,
                "normalized_json": json.dumps(value, ensure_ascii=True, separators=(",", ":")),
            }
        canonical = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
        return {
            "complete": True,
            "preview": text,
            "value": value,
            "normalized": value,
            "normalized_json": canonical,
            "escape_normalization": "JSON escapes (\\n, \\uXXXX, surrogate pairs) are decoded by json.loads into Unicode characters; normalized_json is the compact ASCII JSON re-serialization",
        }

    def compile_summary(self) -> dict[str, Any]:
        return {
            "mode": "json_schema",
            "max_output_bytes": int(self.max_bytes),
            "max_depth": MAX_SCHEMA_DEPTH,
            "schema": self.schema.summary(),
        }


def validate_constraint_payload(body: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a literal/schema constraint without touching any engine state."""
    if not isinstance(body, Mapping):
        raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
    raw = body.get("constraint")
    if raw is None:
        if "schema" in body:
            raw = {"mode": "json_schema", "schema": body.get("schema")}
        elif "choices" in body:
            raw = {"mode": "literal", "choices": body.get("choices")}
        else:
            raise _err("invalid_constraint", "provide constraint, schema or choices", reason="missing_constraint")
    max_output_bytes = body.get("max_output_bytes", DEFAULT_MAX_OUTPUT_BYTES)
    constraint = build_constraint(raw, max_output_bytes=max_output_bytes if _is_int(max_output_bytes) else DEFAULT_MAX_OUTPUT_BYTES)
    return {
        "ok": True, "valid": True,
        "mode": constraint.mode if constraint is not None else "none",
        "constraint": constraint.compile_summary() if constraint is not None else {"mode": "none"},
        "max_output_bytes": int(constraint.max_bytes) if constraint is not None else int(body.get("max_output_bytes", DEFAULT_MAX_OUTPUT_BYTES)),
    }


def _byte_range_str(a: int, b: int) -> str:
    def label(x: int) -> str:
        if 0x20 <= x <= 0x7E and x != 0x5C:
            return chr(x)
        return f"\\x{x:02x}"
    return label(a) if a == b else f"{label(a)}..{label(b)}"


def _number_ok(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    try:
        return float(a) == float(b)
    except Exception:
        return False


def build_constraint(spec: Any, *, max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES) -> Constraint | None:
    """Validate a constraint spec; returns None for mode='none' (unconstrained)."""
    if not isinstance(max_output_bytes, int) or isinstance(max_output_bytes, bool):
        raise _err("invalid_request", "max_output_bytes must be an integer", reason="invalid_integer", field="max_output_bytes")
    if max_output_bytes < MIN_OUTPUT_BYTES or max_output_bytes > MAX_OUTPUT_BYTES:
        raise _err(
            "invalid_request",
            f"max_output_bytes must be in [{MIN_OUTPUT_BYTES}, {MAX_OUTPUT_BYTES}]",
            reason="out_of_range", field="max_output_bytes", value=max_output_bytes,
            min=MIN_OUTPUT_BYTES, max=MAX_OUTPUT_BYTES,
        )
    if spec is None:
        return None
    if isinstance(spec, str):
        spec = {"mode": spec}
    if not isinstance(spec, Mapping):
        raise _err("invalid_constraint", "constraint must be an object or mode string", reason="invalid_constraint", field="constraint")
    mode = str(spec.get("mode") or "").strip().lower()
    if not mode:
        if "schema" in spec or any(k in spec for k in ("type", "properties", "enum", "const")):
            mode = "json_schema"
        elif "choices" in spec:
            mode = "literal"
    if mode == "none":
        return None
    if mode in ("literal", "literals", "literal_choices"):
        return LiteralConstraint(spec.get("choices"), max_bytes=max_output_bytes)
    if mode in ("json_schema", "json-schema", "schema", "json", "json_schema_subset"):
        schema_raw = spec.get("schema")
        if schema_raw is None:
            # allow inline schema body if mode=json_schema
            inline = {k: v for k, v in spec.items() if k not in ("mode",)}
            if inline:
                schema_raw = inline
        if schema_raw is None:
            raise _err("invalid_constraint", "json_schema constraint requires schema", reason="missing_schema", field="schema")
        compiled = compile_schema(schema_raw)
        return JsonConstraint(compiled, max_bytes=max_output_bytes)
    raise _err("invalid_constraint", f"unknown constraint mode {mode!r}; allowed: literal, json_schema, none",
               reason="unknown_constraint_mode", mode=mode)


# ==================================================================== vocab
class VocabTable:
    """Exact token byte pieces and a trie for mask simulation."""

    def __init__(self, tok: Any, V: int):
        self.V = int(V)
        self.tok = tok
        self.eos_id = getattr(tok, "eos_id", None)
        try:
            self.stop_ids = sorted(int(x) for x in tokenizer_stop_ids(tok) if 0 <= int(x) < self.V)
        except Exception:
            self.stop_ids = [int(self.eos_id)] if _is_int(self.eos_id) and 0 <= int(self.eos_id) < self.V else []
        self.stop_set = set(self.stop_ids)
        self.special_ids: list[int] = []
        self.special_set: set[int] = set()
        self.texts: list[str] = []
        self.pieces: list[str] = []
        self.bytes_by_id: list[bytes | None] = []
        self.byte_fallback: list[bool] = []
        self.is_special: list[bool] = []
        self.display_bytes: list[bytes] = []
        for tid in range(self.V):
            info: dict[str, Any] = {}
            try:
                raw_info = tok.info(tid) if hasattr(tok, "info") else {}
                if isinstance(raw_info, Mapping):
                    info = dict(raw_info)
            except Exception:
                info = {}
            text = info.get("text")
            if text is None:
                text = _tok_text(tok, tid)
            piece = info.get("piece")
            if piece is None:
                try:
                    piece = tok.piece(tid)
                except Exception:
                    piece = text
            piece_s = str(piece if piece is not None else text)
            text_s = str(text if text is not None else piece_s)
            special = bool(info.get("special", False))
            if not special:
                try:
                    sp = getattr(tok, "special", {}) or {}
                    if piece_s in sp or tid in set(int(v) for v in sp.values()):
                        special = True
                except Exception:
                    pass
            raw: bytes | None = None
            fb = False
            display_raw = b""
            try:
                display_raw, fb = TEXTMOD.piece_bytes(tok, piece_s, special=special)
            except Exception:
                display_raw = str(text_s).encode("utf-8")
                fb = True
            if special:
                self.special_ids.append(tid)
                self.special_set.add(tid)
            else:
                raw = bytes(display_raw)
            self.texts.append(text_s)
            self.pieces.append(piece_s)
            self.bytes_by_id.append(raw)
            self.byte_fallback.append(bool(fb))
            self.is_special.append(bool(special))
            self.display_bytes.append(bytes(display_raw))
        children: list[dict[int, int]] = [{}]
        terminals: list[list[int]] = [[]]
        for tid, raw in enumerate(self.bytes_by_id):
            if raw is None:
                continue
            node = 0
            for b in raw:
                nxt = children[node].get(b)
                if nxt is None:
                    nxt = len(children)
                    children[node][b] = nxt
                    children.append({})
                    terminals.append([])
                node = nxt
            terminals[node].append(tid)
        self.children = children
        self.terminals = terminals
        self.special_nonstop_set = set(self.special_ids) - self.stop_set

    def token_bytes(self, tid: int) -> bytes | None:
        return self.bytes_by_id[int(tid)]

    def token_row(self, tid: int) -> dict[str, Any]:
        tid = int(tid)
        raw = self.bytes_by_id[tid] if 0 <= tid < self.V else None
        disp = self.display_bytes[tid] if 0 <= tid < self.V else b""
        return {
            "id": tid,
            "text": self.texts[tid] if 0 <= tid < self.V else str(tid),
            "piece": self.pieces[tid] if 0 <= tid < self.V else str(tid),
            "bytes_hex": (raw.hex() if raw is not None else disp.hex()),
            "bytes_len": (len(raw) if raw is not None else len(disp)),
            "is_stop": bool(tid in self.stop_set),
            "is_special": bool(tid in self.special_set),
            "byte_fallback": bool(self.byte_fallback[tid]) if 0 <= tid < self.V else False,
        }

    def simulate(self, constraint: Constraint, state: Any) -> list[int]:
        """All ordinary token ids whose exact bytes leave a valid parser state."""
        allowed: list[int] = []
        children = self.children
        terminals = self.terminals
        stack: list[tuple[int, Any]] = [(0, state)]
        while stack:
            node, st = stack.pop()
            terms = terminals[node]
            if terms:
                allowed.extend(terms)
            for b, child in children[node].items():
                nxt, err = constraint.step_byte(st, b)
                if err is None and nxt is not None:
                    stack.append((child, nxt))
        return allowed

    def first_byte_mask(self) -> dict[str, Any]:
        return {
            "vocab_size": self.V,
            "ordinary_tokens": int(sum(1 for x in self.bytes_by_id if x is not None)),
            "special_tokens": len(self.special_ids),
            "stop_ids": list(self.stop_ids),
            "stop_tokens": [self.token_row(t) for t in self.stop_ids],
            "special_nonstop_ids": sorted(self.special_nonstop_set),
            "eos_id": self.eos_id,
            "token_zero": self.token_row(0) if self.V > 0 else None,
            "token_zero_is_stop": bool(0 in self.stop_set),
            "token_zero_is_ordinary": bool(self.bytes_by_id[0] is not None) if self.V > 0 else False,
            "trie_nodes": len(self.children),
            "trie_terminal_tokens": int(sum(len(x) for x in self.terminals)),
        }


# ====================================================================== cache
class _StructuredCache:
    """Independent K/V cache with explicit truncation for undo."""

    def __init__(self, model: Any, name: str = "structured"):
        self.name = str(name)
        self.L = int(getattr(model, "L", 0) or 0)
        self.Hkv = int(getattr(model, "Hkv", 1) or 1)
        self.dh = int(getattr(model, "dh", 1) or 1)
        self.K = [torch.zeros(self.Hkv, 0, self.dh, dtype=torch.float32) for _ in range(self.L)]
        self.V = [torch.zeros(self.Hkv, 0, self.dh, dtype=torch.float32) for _ in range(self.L)]
        self.ids: list[int] = []
        self.positions: list[float] = []
        self.version = 0

    def slots(self) -> int:
        return len(self.ids)

    def append(self, new_k: Sequence[torch.Tensor], new_v: Sequence[torch.Tensor],
               ids: Sequence[int], positions: Sequence[float]) -> None:
        if len(new_k) != self.L or len(new_v) != self.L:
            raise RuntimeError(f"{self.name} forward returned {len(new_k)} layer caches, expected {self.L}")
        for s in range(self.L):
            k = new_k[s][0].detach().to("cpu", torch.float32).permute(1, 0, 2).contiguous()
            v = new_v[s][0].detach().to("cpu", torch.float32).permute(1, 0, 2).contiguous()
            if int(k.shape[1]) != len(ids):
                raise RuntimeError(f"{self.name} cache append length mismatch")
            self.K[s] = torch.cat([self.K[s], k], dim=1)
            self.V[s] = torch.cat([self.V[s], v], dim=1)
        self.ids.extend(int(x) for x in ids)
        self.positions.extend(float(x) for x in positions)
        self.version += 1

    def truncate(self, n_keep: int) -> int:
        n = max(0, int(n_keep))
        if n >= len(self.ids):
            return 0
        removed = len(self.ids) - n
        self.ids = self.ids[:n]
        self.positions = self.positions[:n]
        for s in range(self.L):
            self.K[s] = self.K[s][:, :n, :].contiguous()
            self.V[s] = self.V[s][:, :n, :].contiguous()
        self.version += 1
        return int(removed)

    def clone(self) -> "_StructuredCache":
        c = _StructuredCache.__new__(_StructuredCache)
        c.name = self.name
        c.L = self.L
        c.Hkv = self.Hkv
        c.dh = self.dh
        c.K = [t.clone() for t in self.K]
        c.V = [t.clone() for t in self.V]
        c.ids = list(self.ids)
        c.positions = list(self.positions)
        c.version = int(self.version)
        return c

    def nbytes(self) -> int:
        return int(sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in zip(self.K, self.V)))

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps(self.ids, separators=(",", ":")).encode("utf-8"))
        h.update(json.dumps([float(x) for x in self.positions], separators=(",", ":")).encode("utf-8"))
        for k in self.K:
            h.update(k.detach().to("cpu").contiguous().numpy().tobytes())
        for v in self.V:
            h.update(v.detach().to("cpu").contiguous().numpy().tobytes())
        return "scache-" + h.hexdigest()[:20]

    def summary(self, committed_tokens: int | None = None) -> dict[str, Any]:
        return {
            "slots": int(self.slots()),
            "committed_tokens": int(self.slots() if committed_tokens is None else committed_tokens),
            "bytes": int(self.nbytes()),
            "version": int(self.version),
            "digest": self.digest(),
            "ids": list(self.ids[-16:]),
            "label": "isolated constrained-decoding KV cache; undo truncates committed suffix",
        }


def _cache_forward(model: Any, cache: _StructuredCache, ids: Sequence[int], *, logits: str = "last") -> torch.Tensor:
    ids = [int(x) for x in ids]
    if not ids:
        raise RuntimeError("empty forward input")
    slots = cache.slots()
    if slots > 0:
        past_k = cache.K
        past_v = cache.V
        past_visible = torch.ones(slots, dtype=torch.bool)
        past_positions = torch.tensor([float(x) for x in cache.positions], dtype=torch.float32)
    else:
        past_k = past_v = past_visible = past_positions = None
    positions = [float(slots + i) for i in range(len(ids))]
    id_t = torch.tensor([ids], dtype=torch.long)
    pos_t = torch.tensor(positions, dtype=torch.float32)
    key_visible = torch.ones(len(ids), dtype=torch.bool)
    with torch.no_grad():
        out = model.forward(
            id_t, pos_t,
            past_k=past_k, past_v=past_v, past_visible=past_visible,
            past_positions=past_positions, key_visible=key_visible, logits=logits,
        )
        logits_t = out.logits.detach().to("cpu", torch.float32)
        if logits == "all":
            if logits_t.dim() == 2:
                logits_t = logits_t.unsqueeze(1)
            if logits_t.dim() != 3 or int(logits_t.shape[0]) != 1 or int(logits_t.shape[1]) != len(ids):
                raise RuntimeError(f"unexpected logits shape {tuple(logits_t.shape)}")
            result = logits_t[0].clone()
        else:
            if logits_t.dim() == 3:
                logits_t = logits_t[:, -1, :]
            if logits_t.dim() == 1:
                logits_t = logits_t.unsqueeze(0)
            if logits_t.dim() != 2 or int(logits_t.shape[0]) != 1:
                raise RuntimeError(f"unexpected logits shape {tuple(logits_t.shape)}")
            result = logits_t[0].clone()
        cache.append(out.new_k, out.new_v, ids, positions)
        return result


# =================================================================== config
_SAMPLER_FIELDS = set(DEFAULT_SAMPLER.keys()) | {"logit_bias"}
_SAMPLER_TOP_FIELDS = {"constraint", "mask_stage", "prompt", "prompt_ids", "max_tokens",
                       "max_output_bytes", "sampler", "ignore_eos", "stop_strings"}


def _parse_sampler_cfg(body: Mapping[str, Any], *, V: int) -> tuple[dict[str, Any], dict[int, float], dict[str, Any]]:
    nested = body.get("sampler")
    if nested is not None and not isinstance(nested, Mapping):
        raise _err("invalid_request", "sampler must be an object", reason="invalid_sampler")
    patch: dict[str, Any] = {}
    if isinstance(nested, Mapping):
        for k, v in nested.items():
            if str(k) not in _SAMPLER_FIELDS:
                raise _err("invalid_request", f"unknown sampler field {k!r}", reason="unknown_sampler_field", field=str(k))
            patch[str(k)] = v
    for k, v in body.items():
        if k in _SAMPLER_FIELDS:
            if k in patch:
                raise _err("invalid_request", f"sampler field {k!r} supplied twice", reason="duplicate_sampler_field", field=str(k))
            patch[str(k)] = v
    if body.get("ignore_eos") not in (None, False):
        raise _err("invalid_request", "ignore_eos=true is not supported by constrained decoding (EOS is required to terminate accepting states)",
                   reason="ignore_eos_unsupported", field="ignore_eos")
    stop_strings = body.get("stop_strings")
    if stop_strings not in (None, [], ""):
        raise _err("invalid_request", "text stop_strings are not supported; the finite-state parser and EOS control termination",
                   reason="stop_strings_unsupported", field="stop_strings")
    cfg = copy.deepcopy(DEFAULT_SAMPLER)
    cfg["ignore_eos"] = False
    cfg["stop_strings"] = []
    bias: dict[int, float] = {}
    if "logit_bias" in patch:
        raw_bias = patch.pop("logit_bias")
        if raw_bias is not None:
            if not isinstance(raw_bias, Mapping) or len(raw_bias) > 64:
                raise _err("invalid_request", "logit_bias must be an object with at most 64 token entries",
                           reason="invalid_logit_bias", field="logit_bias")
            for k, v in raw_bias.items():
                try:
                    tid = int(k)
                except Exception:
                    raise _err("invalid_request", f"logit_bias key {k!r} is not an integer token id",
                               reason="invalid_logit_bias", field="logit_bias")
                if tid < 0 or tid >= V:
                    raise _err("invalid_request", f"logit_bias token {tid} is outside vocabulary [0, {V})",
                               reason="token_out_of_vocab", field="logit_bias", token_id=tid)
                if isinstance(v, bool) or not _is_number(v):
                    raise _err("invalid_request", f"logit_bias[{k}] must be a finite number",
                               reason="invalid_logit_bias", field="logit_bias", token_id=tid)
                bias[int(tid)] = float(v)

    def num(key: str, default: Any = None, *, minimum: float | None = None, maximum: float | None = None,
            exclusive_min: bool = False, integer: bool = False) -> Any:
        if key not in patch:
            return default
        raw = patch[key]
        if isinstance(raw, bool) or not _is_number(raw):
            raise _err("invalid_request", f"sampler field {key!r} must be a finite number", reason="invalid_sampler_field", field=key)
        if integer and (not float(raw).is_integer()):
            raise _err("invalid_request", f"sampler field {key!r} must be an integer", reason="invalid_sampler_field", field=key)
        val = int(raw) if integer else float(raw)
        if minimum is not None and (val < minimum or (exclusive_min and val == minimum)):
            raise _err("invalid_request", f"sampler field {key!r} is below its minimum", reason="out_of_range", field=key)
        if maximum is not None and val > maximum:
            raise _err("invalid_request", f"sampler field {key!r} is above its maximum", reason="out_of_range", field=key)
        return val

    mode = str(patch.get("mode", cfg["mode"])).strip().lower()
    if mode not in ("sample", "greedy", "mirostat"):
        raise _err("invalid_request", "sampler mode must be sample, greedy or mirostat",
                   reason="invalid_sampler_field", field="mode", value=mode)
    cfg["mode"] = mode
    cfg["temperature"] = num("temperature", cfg["temperature"], minimum=0.0, maximum=10.0)
    cfg["top_k"] = int(num("top_k", cfg["top_k"], minimum=0, maximum=10_000_000, integer=True))
    cfg["top_p"] = float(num("top_p", cfg["top_p"], minimum=0.0, maximum=1.0))
    cfg["min_p"] = float(num("min_p", cfg["min_p"], minimum=0.0, maximum=1.0))
    cfg["typical_p"] = float(num("typical_p", cfg["typical_p"], minimum=0.0, maximum=1.0, exclusive_min=True))
    cfg["repetition_penalty"] = float(num("repetition_penalty", cfg["repetition_penalty"], minimum=0.0, exclusive_min=True))
    cfg["frequency_penalty"] = float(num("frequency_penalty", cfg["frequency_penalty"]))
    cfg["presence_penalty"] = float(num("presence_penalty", cfg["presence_penalty"]))
    cfg["penalty_window"] = int(num("penalty_window", cfg["penalty_window"], minimum=0, maximum=10_000_000, integer=True))
    cfg["no_repeat_ngram"] = int(num("no_repeat_ngram", cfg["no_repeat_ngram"], minimum=0, maximum=1024, integer=True))
    cfg["xtc_threshold"] = float(num("xtc_threshold", cfg["xtc_threshold"], minimum=0.0, maximum=1.0))
    cfg["xtc_probability"] = float(num("xtc_probability", cfg["xtc_probability"], minimum=0.0, maximum=1.0))
    cfg["mirostat_tau"] = float(num("mirostat_tau", cfg["mirostat_tau"], minimum=0.0, maximum=1000.0, exclusive_min=True))
    cfg["mirostat_eta"] = float(num("mirostat_eta", cfg["mirostat_eta"], minimum=0.0, maximum=10.0))
    if "seed" in patch:
        raw_seed = patch["seed"]
        if raw_seed is None:
            cfg["seed"] = None
        elif isinstance(raw_seed, bool) or not _is_int(raw_seed) or not (-(2 ** 63) <= int(raw_seed) <= 2 ** 63 - 1):
            raise _err("invalid_request", "sampler seed must be a 64-bit integer or null",
                       reason="invalid_sampler_field", field="seed")
        else:
            cfg["seed"] = int(raw_seed)
    if "order" in patch:
        raw_order = patch["order"]
        if not isinstance(raw_order, (list, tuple)) or not raw_order:
            raise _err("invalid_request", "sampler order must be a non-empty list of stage names",
                       reason="invalid_order", field="order")
        order: list[str] = []
        for item in raw_order:
            if not isinstance(item, str) or item.strip() not in STAGES:
                raise _err("invalid_request", f"unknown sampler stage {item!r} in order",
                           reason="invalid_order_stage", field="order", allowed=list(STAGES))
            name = item.strip()
            if name in order:
                raise _err("invalid_request", f"duplicate sampler stage {name!r} in order",
                           reason="duplicate_order_stage", field="order", stage=name)
            order.append(name)
        cfg["order"] = order
    cfg["logit_bias"] = {str(k): v for k, v in bias.items()}
    summary = {
        "order": list(cfg["order"]),
        "base_mode": cfg["mode"],
        "temperature": cfg["temperature"],
        "top_k": cfg["top_k"], "top_p": cfg["top_p"], "min_p": cfg["min_p"],
        "typical_p": cfg["typical_p"],
        "repetition_penalty": cfg["repetition_penalty"],
        "frequency_penalty": cfg["frequency_penalty"], "presence_penalty": cfg["presence_penalty"],
        "penalty_window": cfg["penalty_window"], "no_repeat_ngram": cfg["no_repeat_ngram"],
        "xtc_threshold": cfg["xtc_threshold"], "xtc_probability": cfg["xtc_probability"],
        "mirostat_tau": cfg["mirostat_tau"], "mirostat_eta": cfg["mirostat_eta"],
        "seed": cfg["seed"],
        "logit_bias": copy.deepcopy(cfg["logit_bias"]),
    }
    return cfg, bias, summary


def _parse_prompt(body: Mapping[str, Any], tok: Any, V: int, *, field: str = "prompt") -> dict[str, Any]:
    has_text = body.get(field) is not None
    has_ids = body.get(f"{field}_ids") is not None
    if has_text and has_ids:
        raise _err("invalid_request", f"provide either {field} or {field}_ids, not both", reason="ambiguous_prompt")
    if has_ids:
        raw_ids = body.get(f"{field}_ids")
        if not isinstance(raw_ids, (list, tuple)) or not raw_ids:
            raise _err("invalid_request", f"{field}_ids must be a non-empty list of token ids", reason="empty_prompt")
        if len(raw_ids) > MAX_PROMPT_TOKENS:
            raise _err("oversized", f"{field}_ids has {len(raw_ids)} tokens; maximum is {MAX_PROMPT_TOKENS}",
                       status=413, reason="prompt_too_long", max_tokens=MAX_PROMPT_TOKENS)
        ids: list[int] = []
        for i, x in enumerate(raw_ids):
            if not _is_int(x):
                raise _err("invalid_request", f"{field}_ids[{i}] must be an integer", reason="invalid_prompt_ids", index=i)
            tid = int(x)
            if tid < 0 or tid >= V:
                raise _err("invalid_request", f"{field}_ids[{i}]={tid} is outside vocabulary [0, {V})",
                           reason="token_out_of_vocab", token_id=tid, vocab_size=V)
            ids.append(tid)
        try:
            text = tok.decode(ids)
        except Exception:
            text = "".join(_tok_text(tok, i) for i in ids)
        return {"source": f"{field}_ids", "ids": ids, "text": str(text), "chars": None}
    if not has_text:
        raise _err("invalid_request", f"a non-empty {field} or {field}_ids is required", reason="missing_prompt")
    text = body.get(field)
    if not isinstance(text, str) or not text.strip():
        raise _err("invalid_request", f"{field} must be a non-empty string", reason="empty_prompt")
    if len(text) > MAX_PROMPT_CHARS:
        raise _err("oversized", f"{field} is too long ({len(text)} > {MAX_PROMPT_CHARS} chars)",
                   status=413, reason="prompt_too_long", max_chars=MAX_PROMPT_CHARS)
    try:
        ids = [int(x) for x in tok.encode(text)]
    except Exception as exc:
        raise _err("invalid_request", f"{field} could not be tokenized: {type(exc).__name__}: {exc}",
                   reason="tokenizer_failed")
    if not ids:
        raise _err("invalid_request", f"{field} tokenized to zero tokens", reason="empty_tokenization")
    if len(ids) > MAX_PROMPT_TOKENS:
        raise _err("oversized", f"{field} tokenizes to {len(ids)} tokens; maximum is {MAX_PROMPT_TOKENS}",
                   status=413, reason="prompt_too_long", max_tokens=MAX_PROMPT_TOKENS)
    for tid in ids:
        if tid < 0 or tid >= V:
            raise _err("invalid_request", f"prompt token id {tid} outside vocabulary [0, {V})",
                       reason="token_out_of_vocab", token_id=tid, vocab_size=V)
    return {"source": field, "ids": ids, "text": text, "chars": len(text)}


def _validate_model_tokenizer(model: Any, tok: Any) -> int:
    V = int(getattr(model, "V", 0) or 0)
    size = int(getattr(tok, "size", 0) or 0)
    if V <= 0 or size <= 0 or V != size:
        raise _err(
            "incompatible_model", f"model vocab_size {V} does not match tokenizer size {size}",
            status=409, reason="vocab_mismatch", model_vocab_size=V, tokenizer_size=size,
        )
    return V


def _empty_results_mask(V: int) -> bytes:
    out = bytearray((V + 7) // 8)
    for i in range(V):
        out[i >> 3] |= (1 << (i & 7))
    return bytes(out)


def _mask_bytes_for_ids(V: int, ids: Sequence[int]) -> bytes:
    out = bytearray((V + 7) // 8)
    for tid in ids:
        if 0 <= int(tid) < V:
            out[int(tid) >> 3] |= (1 << (int(tid) & 7))
    return bytes(out)


def _mask_summary(V: int, allowed_ids: Sequence[int], mask_bytes: bytes, *,
                  stop_ids: Sequence[int], special_nonstop_ids: Sequence[int],
                  accepting: bool) -> dict[str, Any]:
    allowed_set = set(int(x) for x in allowed_ids)
    stop_ids_s = [int(x) for x in stop_ids]
    special_nonstop = set(int(x) for x in special_nonstop_ids)
    stop_allowed = [t for t in stop_ids_s if t in allowed_set]
    stop_masked = [t for t in stop_ids_s if t not in allowed_set]
    special_masked = [t for t in special_nonstop]
    ordinary_count = V - len(stop_ids_s) - len(special_nonstop)
    ordinary_allowed = len([t for t in allowed_ids if t not in set(stop_ids_s) and t not in special_nonstop])
    return {
        "vocab_size": int(V),
        "allowed_count": len(allowed_set),
        "masked_count": int(V - len(allowed_set)),
        "allowed_bits_b64": base64.b64encode(mask_bytes).decode("ascii"),
        "allowed_bits_len": len(mask_bytes),
        "mask_sha256": _sha256_bytes(mask_bytes),
        "accepting": bool(accepting),
        "stop_ids": stop_ids_s,
        "stop_tokens_allowed": stop_allowed,
        "stop_tokens_masked": stop_masked,
        "stop_masked_reason": "early_eos_not_accepting" if stop_masked and not accepting else ("none" if not stop_masked else "masked"),
        "special_nonstop_masked": special_masked,
        "ordinary_tokens_total": int(ordinary_count),
        "ordinary_tokens_allowed": int(ordinary_allowed),
        "ordinary_tokens_masked": int(ordinary_count - ordinary_allowed),
        "rule": "bit i is 1 iff token id i is allowed at the current parser state; ordinary ids follow exact byte transitions through the token trie, stop ids are allowed only in accepting states, other special tokens are always masked",
    }


# ==================================================================== engine
class StructuredEngine:
    """One isolated, manually stepped constrained-decoding engine."""

    def __init__(
        self,
        model: Any,
        tok: Any,
        vocab: VocabTable,
        *,
        prompt: Mapping[str, Any],
        config: Mapping[str, Any],
        constraint: Constraint | None,
        constraint_spec: Mapping[str, Any] | None,
        binding: Mapping[str, Any] | None = None,
        engine_id: str | None = None,
    ):
        self.lock = threading.RLock()
        self.engine_id = engine_id or f"structured-{uuid.uuid4().hex[:12]}"
        self.model = model
        self.tok = tok
        self.vocab = vocab
        self.V = int(vocab.V)
        self.prompt = copy.deepcopy(dict(prompt))
        self.prompt_ids = [int(x) for x in self.prompt["ids"]]
        self.prompt_text = str(self.prompt.get("text", ""))
        self.prompt_source = str(self.prompt.get("source", "prompt"))
        self.config = copy.deepcopy(dict(config))
        self.constraint_spec = copy.deepcopy(dict(constraint_spec or {"mode": "none"}))
        self.constraint = constraint
        self.binding = copy.deepcopy(dict(binding or {}))
        self.max_tokens = int(self.config["max_tokens"])
        self.max_output_bytes = int(self.config["max_output_bytes"])
        self.mask_stage = str(self.config["mask_stage"])
        self.cfg = copy.deepcopy(dict(self.config["sampler_cfg"]))
        self.bias = {int(k): float(v) for k, v in (self.config.get("bias") or {}).items()}
        self.sampler_summary = copy.deepcopy(dict(self.config.get("sampler_summary") or {}))
        self.sampler = Sampler(tok)
        self.sampler.cfg = copy.deepcopy(self.cfg)
        if self.cfg.get("seed") is None:
            self.sampler.gen.seed()
        else:
            self.sampler.gen.manual_seed(int(self.cfg["seed"]))
        self.sampler.mu = 2.0 * float(self.cfg.get("mirostat_tau", 5.0))
        self.max_positions = _model_context_limit(model)
        if self.max_positions is not None and len(self.prompt_ids) >= self.max_positions:
            raise _err(
                "context_limit_exceeded",
                f"prompt has {len(self.prompt_ids)} token(s) but the model context limit is {self.max_positions}; at least one position is needed for generation",
                status=409, reason="prompt_exceeds_context", prompt_tokens=len(self.prompt_ids),
                max_positions=None if self.max_positions is None else int(self.max_positions),
            )
        self.cache = _StructuredCache(model, "structured")
        self.last_logits: torch.Tensor | None = None
        t0 = time.perf_counter()
        try:
            self.last_logits = _cache_forward(model, self.cache, self.prompt_ids, logits="last")
        except Exception as exc:
            raise _err("forward_failed", f"prompt prefill failed: {type(exc).__name__}: {exc}",
                       status=409, reason="forward_failed") from None
        self.prefill_ms = (time.perf_counter() - t0) * 1000.0
        self.state = constraint.initial_state() if constraint is not None else None
        self.output_bytes = b""
        self.output_ids: list[int] = []
        self.output_tokens: list[dict[str, Any]] = []
        self.status = "active"
        self.phase = "ready"
        self.stop: dict[str, Any] | None = None
        self.dead_end: dict[str, Any] | None = None
        self.last_step: dict[str, Any] | None = None
        self.last_action: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.event_seq = 0
        self.steps = 0
        self.revision = 1
        self.undo_stack: list[dict[str, Any]] = []
        self.preview: dict[str, Any] = {}
        self._mask_internal: dict[str, Any] = {}
        self.metrics = {
            "steps_committed": 0, "manual_steps": 0, "sampled_steps": 0,
            "eos_stops": 0, "length_stops": 0, "dead_ends": 0, "conflicts": 0,
            "undos": 0, "tokens_generated": 0, "content_bytes": 0,
            "prefill_ms": _jnum(self.prefill_ms), "step_ms_total": 0.0,
            "mask_ms_total": 0.0, "sampler_ms_total": 0.0,
        }
        self.preview = self._compute_preview()
        self.event("info", "engine_ready", "isolated constrained decoding engine prefilled and paused before the first token",
                   details={"prompt_tokens": len(self.prompt_ids), "constraint_mode": self.constraint.mode if self.constraint else "none"})

    # -------------------------------------------------------------- utilities
    def _add_event(self, kind: str, code: str, message: str, *, step: int | None = None,
                   details: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self.event_seq += 1
        ev = {
            "seq": int(self.event_seq), "kind": str(kind), "code": str(code),
            "message": str(message), "step": self.steps if step is None else int(step),
            "at": time.time(), "details": copy.deepcopy(dict(details or {})),
            "undo_available": bool(self.undo_stack),
        }
        self.events.append(ev)
        if len(self.events) > MAX_EVENTS:
            self.events = self.events[-MAX_EVENTS:]
        return ev

    def event(self, kind: str, code: str, message: str, *, step: int | None = None,
              details: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._add_event(kind, code, message, step=step, details=details)

    def _history_ids(self) -> list[int]:
        return list(self.prompt_ids) + list(self.output_ids)

    def _next_position(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    def _decoded(self) -> dict[str, Any]:
        if self.constraint is not None:
            decoded = self.constraint.decode_output(self.output_bytes)
        else:
            try:
                text = self.tok.decode(self.output_ids) if self.output_ids else ""
            except Exception:
                text = self.output_bytes.decode("utf-8", "replace")
            decoded = {
                "complete": self.status == "complete",
                "preview": str(text),
                "normalized": str(text) if self.status == "complete" else None,
                "normalized_json": None,
                "escape_normalization": None,
                "unconstrained": True,
            }
        tail = _utf8_tail_info(self.output_bytes, complete=bool(decoded.get("complete")))
        decoded["bytes_len"] = len(self.output_bytes)
        decoded["bytes_hex"] = self.output_bytes.hex()
        decoded["partial_utf8"] = tail
        decoded["text_preview"] = str(decoded.get("normalized_json") or decoded.get("normalized") or decoded.get("preview") or self.output_bytes.decode("utf-8", "replace"))
        return decoded

    def _state_key(self) -> str:
        if self.constraint is None:
            return "none"
        if isinstance(self.state, LiteralState):
            return _sha256_json({"node": int(self.state.node), "consumed": int(self.state.consumed)})[:16]
        st = self.state
        return _sha256_json({
            "stack": [list(f) for f in st.stack], "expect": st.expect, "active": st.active,
            "consumed": int(st.consumed), "str_kind": st.str_kind, "str_pos": int(st.str_pos),
            "str_count": int(st.str_count), "str_esc": st.str_esc, "str_hex": st.str_hex,
            "str_high": int(st.str_high), "utf_need": int(st.utf_need), "utf_cp": int(st.utf_cp),
            "num_text": st.num_text, "lit_target": st.lit_target, "lit_pos": int(st.lit_pos),
        })[:16]

    def _current_mask(self) -> dict[str, Any]:
        V = self.V
        if self.constraint is None:
            mask_bytes = _empty_results_mask(V)
            allowed_ids = list(range(V))
            accepting: bool | None = None
            summary = {
                "vocab_size": V, "allowed_count": V, "masked_count": 0,
                "allowed_bits_b64": base64.b64encode(mask_bytes).decode("ascii"),
                "allowed_bits_len": len(mask_bytes), "mask_sha256": _sha256_bytes(mask_bytes),
                "accepting": None, "stop_ids": list(self.vocab.stop_ids),
                "stop_tokens_allowed": list(self.vocab.stop_ids), "stop_tokens_masked": [],
                "stop_masked_reason": "none",
                "special_nonstop_masked": [], "ordinary_tokens_total": V,
                "ordinary_tokens_allowed": V, "ordinary_tokens_masked": 0,
                "rule": "constraint inactive: all token ids are allowed (unconstrained baseline)",
            }
            return {
                "allowed_ids": allowed_ids, "allowed_set": set(allowed_ids), "mask_bytes": mask_bytes,
                "accepting": None, "summary": summary, "mask_bool": torch.ones(V, dtype=torch.bool),
            }
        t0 = time.perf_counter()
        accepting = bool(self.constraint.accepting(self.state))
        ordinary = self.vocab.simulate(self.constraint, self.state)
        allowed_ids = sorted(set(int(x) for x in ordinary) | (set(self.vocab.stop_ids) if accepting else set()))
        mask_bytes = _mask_bytes_for_ids(V, allowed_ids)
        summary = _mask_summary(
            V, allowed_ids, mask_bytes, stop_ids=self.vocab.stop_ids,
            special_nonstop_ids=sorted(self.vocab.special_nonstop_set), accepting=accepting,
        )
        mask_bool = torch.zeros(V, dtype=torch.bool)
        if allowed_ids:
            mask_bool[torch.tensor(allowed_ids, dtype=torch.long)] = True
        self.metrics["mask_ms_total"] += (time.perf_counter() - t0) * 1000.0
        return {
            "allowed_ids": allowed_ids, "allowed_set": set(allowed_ids), "mask_bytes": mask_bytes,
            "accepting": accepting, "summary": summary, "mask_bool": mask_bool,
        }

    def _masked_logits(self, allowed_ids: Sequence[int]) -> torch.Tensor:
        logits = self.last_logits.detach().to("cpu", torch.float32).clone()
        mask_bool = torch.zeros(self.V, dtype=torch.bool)
        if allowed_ids:
            mask_bool[torch.tensor(list(allowed_ids), dtype=torch.long)] = True
        logits[~mask_bool] = NEG
        return logits

    def _run_chain(self, logits_input: torch.Tensor) -> tuple[SamplerContinuation, torch.Tensor]:
        cont = SamplerContinuation(self.sampler, logits_input, self._history_ids(), self.bias)
        while not cont.done:
            cont.step_stage()
        final = cont.final_distribution().detach().to("cpu", torch.float32).clone()
        return cont, final

    def _stage_summary(self, cont: SamplerContinuation) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for t in cont.trace:
            out.append({
                "index": int(t.get("index", 0)),
                "stage": str(t.get("stage")),
                "label": t.get("label"),
                "applied": bool(t.get("applied")),
                "changed": bool(t.get("changed")),
                "status": t.get("status"),
                "skip_reason": t.get("skip_reason"),
                "survivors_before": int(t.get("survivors_before") or 0),
                "survivors_after": int(t.get("survivors_after") or 0),
                "mass_before": _jnum(t.get("mass_before")),
                "mass_after": _jnum(t.get("mass_after")),
                "excluded_count": int(t.get("excluded_count") or 0),
                "params": copy.deepcopy(t.get("params") or {}),
                "note": t.get("note"),
            })
        return out

    def _token_next_summary(self, tid: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
        if self.constraint is None:
            return {"mode": "none", "state": "unconstrained", "accepting": None}, None
        if tid in self.vocab.stop_set:
            return {"mode": self.constraint.mode, "state": "eos_stop", "accepting": True,
                    "parser_state": "termination token in accepting state (no grammar bytes consumed)"}, None
        raw = self.vocab.token_bytes(tid)
        if raw is None:
            return {"mode": self.constraint.mode, "state": "special_blocked", "accepting": False}, {
                "reason": "special_token_blocked"}
        nxt, err = self.constraint.step_bytes(self.state, raw)
        if err is not None or nxt is None:
            return {"mode": self.constraint.mode, "state": "invalid", "accepting": False}, err
        accepting = bool(self.constraint.accepting(nxt))
        if isinstance(nxt, LiteralState):
            desc = {
                "mode": "literal",
                "state": "literal_complete" if accepting else "literal_prefix",
                "accepting": accepting,
                "consumed_bytes": int(nxt.consumed),
                "node": int(nxt.node),
                "parser_state": "literal complete (accepting)" if accepting else "literal prefix in progress",
            }
        else:
            desc = {
                "mode": "json_schema", "state": "accepting" if accepting else "parsing",
                "accepting": accepting, "consumed_bytes": int(nxt.consumed),
                "expect": nxt.expect, "active": nxt.active or None,
                "parser_state": (
                    "complete JSON value (accepting)" if (nxt.expect == "done" and not nxt.stack)
                    else (f"inside {nxt.active}" if nxt.active else f"expecting {nxt.expect}")
                ),
                "stack_depth": len(nxt.stack),
            }
        return desc, None

    def _compute_preview(self) -> dict[str, Any]:
        if self.last_logits is None:
            raise RuntimeError("preview requires prefilled logits")
        V = self.V
        logits = self.last_logits.detach().to("cpu", torch.float32)
        raw_probs = safe_probs(logits)
        mask_info = self._current_mask()
        self._mask_internal = mask_info
        allowed_ids: list[int] = mask_info["allowed_ids"]
        allowed_set: set[int] = mask_info["allowed_set"]
        mask_bool: torch.Tensor = mask_info["mask_bool"]
        accepting = mask_info["accepting"]
        raw_allowed_mass = float(raw_probs[torch.tensor(allowed_ids, dtype=torch.long)].sum().item()) if allowed_ids else 0.0
        constraint_active = self.constraint is not None
        no_survivors = False
        dead_reason: str | None = None
        dead_details: dict[str, Any] = {}
        final_probs = torch.zeros(V, dtype=torch.float32)
        stages_summary: list[dict[str, Any]] = []
        plan: list[str] = []
        cont_mode = self.cfg["mode"]
        fallback: dict[str, Any] | None = None
        if not constraint_active or self.mask_stage == "pre_chain":
            logits_input = logits.clone()
            if constraint_active:
                logits_input[~mask_bool] = NEG
            cont, final = self._run_chain(logits_input)
            plan = list(cont.plan)
            stages_summary = self._stage_summary(cont)
            cont_mode = cont.mode
            fallback = copy.deepcopy(cont.fallback)
            final_probs = final
            if constraint_active and allowed_ids:
                mass = float(final_probs.sum().item())
                if mass <= 0.0 or int((final_probs > 0).sum().item()) == 0:
                    no_survivors = True
                    dead_reason = "sampler_no_allowed_survivors"
            norm = {
                "mask_timing": "pre_chain" if constraint_active else "none",
                "raw_allowed_mass": _jnum(raw_allowed_mass),
                "masked_out_raw_mass": _jnum(max(0.0, 1.0 - raw_allowed_mass)) if constraint_active else 0.0,
                "renormalization_factor": _jnum((1.0 / raw_allowed_mass) if (constraint_active and raw_allowed_mass > 0.0) else 1.0),
                "final_mass": _jnum(float(final_probs.sum().item())),
                "final_survivors": int((final_probs > 0).sum().item()),
                "entropy_bits": _jnum(entropy_bits(final_probs)) if float(final_probs.sum().item()) > 0 else None,
                "formula": (
                    "mask sets disallowed logits to -inf before the sampler chain; softmax(logits/temperature) over the masked support renormalizes to sum 1 over allowed tokens; filters only see allowed tokens"
                    if constraint_active else "constraint inactive: raw logits pass through the configured sampler chain unchanged"
                ),
                "label": "derived from authoritative masked logits and sampler stage arithmetic",
            }
            stages_summary = stages_summary
            plan = plan
        else:
            # post_chain: sampler stages run on raw logits; mask intersects final distribution and renormalizes.
            cont, raw_final = self._run_chain(logits.clone())
            plan = list(cont.plan)
            stages_summary = self._stage_summary(cont)
            cont_mode = cont.mode
            fallback = copy.deepcopy(cont.fallback)
            masked = raw_final * mask_bool.float()
            mass = float(masked.sum().item())
            sampler_survivors_before = int((raw_final > 0).sum().item())
            allowed_after = int(((raw_final > 0) & mask_bool).sum().item())
            if mass <= 1e-30 or allowed_after == 0:
                no_survivors = True
                dead_reason = "sampler_no_allowed_survivors"
                dead_details = {
                    "sampler_survivors_before_mask": sampler_survivors_before,
                    "allowed_tokens_after_sampler": allowed_after,
                    "allowed_tokens_before_sampler": len(allowed_ids),
                    "raw_allowed_mass": raw_allowed_mass,
                }
                final_probs = torch.zeros(V, dtype=torch.float32)
                factor = None
            else:
                final_probs = masked / mass
                factor = 1.0 / mass
            norm = {
                "mask_timing": "post_chain",
                "raw_allowed_mass": _jnum(raw_allowed_mass),
                "sampler_stage_survivors_before_mask": sampler_survivors_before,
                "allowed_tokens_before_sampler": len(allowed_ids),
                "allowed_tokens_surviving_sampler": allowed_after,
                "allowed_tokens_dropped_by_sampler": int(max(0, len(allowed_ids) - allowed_after)),
                "sampler_allowed_mass_before_renormalization": _jnum(mass),
                "renormalization_factor": _jnum(factor),
                "final_mass": _jnum(float(final_probs.sum().item())),
                "final_survivors": int((final_probs > 0).sum().item()),
                "entropy_bits": _jnum(entropy_bits(final_probs)) if float(final_probs.sum().item()) > 0 else None,
                "formula": "sampler stage order runs on raw logits first; the constraint mask intersects the final support and surviving mass is divided by sum(masked final) to renormalize to 1; if the sampler removed every allowed token no survivors remain",
                "label": "derived from authoritative raw sampler distribution + constraint mask",
            }
        mask_summary = copy.deepcopy(mask_info["summary"])

        # Dead-end detection from the token mask itself.
        if constraint_active and len(allowed_ids) == 0 and not accepting:
            no_survivors = True
            if self.state is not None and self.state.consumed >= self.max_output_bytes:
                dead_reason = "budget_exhausted"
                dead_details = {"detail": "output_byte_budget", "consumed": int(self.state.consumed),
                                "max_output_bytes": int(self.max_output_bytes)}
            else:
                dead_reason = dead_reason or "no_allowed_survivors"
        elif constraint_active and len(allowed_ids) == 0 and accepting and not self.vocab.stop_ids:
            dead_reason = "no_eos_token"
            no_survivors = True

        # Top allowed continuations ordered by the effective constrained probability.
        top_allowed: list[dict[str, Any]] = []
        if not no_survivors and allowed_ids:
            if len(allowed_ids) <= 256:
                ordered_allowed = sorted(allowed_ids, key=lambda i: (-float(final_probs[i].item()), int(i)))
            else:
                k = min(V, max(64, 12))
                vals, idxs = torch.topk(final_probs, k=k)
                ordered_allowed = []
                for tid in idxs.tolist():
                    if int(tid) in allowed_set and float(final_probs[int(tid)]) > 0:
                        ordered_allowed.append(int(tid))
                if len(ordered_allowed) < 12:
                    seen = set(ordered_allowed)
                    rest = [i for i in allowed_ids if i not in seen]
                    rest.sort(key=lambda i: (-float(final_probs[i].item()), int(i)))
                    ordered_allowed.extend(rest[:12 - len(ordered_allowed)])
            for tid in ordered_allowed[:12]:
                tid = int(tid)
                row = self.vocab.token_row(tid)
                nxt, err = self._token_next_summary(tid)
                row.update({
                    "role": "stop" if tid in self.vocab.stop_set else "ordinary",
                    "raw_prob": _jnum(float(raw_probs[tid].item())),
                    "constrained_prob": _jnum(float(final_probs[tid].item())),
                    "allowed": True,
                    "mask_reason": "allowed_stop_accepting" if tid in self.vocab.stop_set else "allowed_byte_transition",
                    "next_state": nxt,
                })
                top_allowed.append(row)

        # Top masked tokens by raw model probability.
        top_masked: list[dict[str, Any]] = []
        if constraint_active:
            order = torch.argsort(raw_probs, descending=True).tolist()
            for tid in order:
                tid = int(tid)
                if tid in allowed_set:
                    continue
                row = self.vocab.token_row(tid)
                if tid in self.vocab.stop_set:
                    reason = "early_eos_not_accepting" if not accepting else "masked_stop"
                    err = {"reason": reason}
                    nxt = None
                elif tid in self.vocab.special_nonstop_set:
                    reason = "special_token_blocked"
                    err = {"reason": reason}
                    nxt = None
                else:
                    raw = self.vocab.token_bytes(tid)
                    if raw is None:
                        reason = "special_token_blocked"
                        err = {"reason": reason}
                    else:
                        _nxt, err = self.constraint.step_bytes(self.state, raw)
                        if err is None:
                            reason = "masked"
                            err = {"reason": "masked"}
                        else:
                            reason = str(err.get("reason") or "masked")
                row.update({
                    "role": "stop" if tid in self.vocab.stop_set else ("special" if tid in self.vocab.special_nonstop_set else "ordinary"),
                    "raw_prob": _jnum(float(raw_probs[tid].item())),
                    "constrained_prob": 0.0,
                    "allowed": False,
                    "mask_reason": reason,
                    "byte_error": copy.deepcopy(err) if err else None,
                })
                top_masked.append(row)
                if len(top_masked) >= 8:
                    break

        if isinstance(self.state, LiteralState):
            parser_desc = self.constraint.describe(self.state)
        elif self.state is not None:
            parser_desc = self.constraint.describe(self.state)
        else:
            parser_desc = {
                "mode": "none", "state": "unconstrained", "accepting": None,
                "parser_state": "constraint inactive (unconstrained baseline)",
                "allowed_bytes": None, "allowed_bytes_hex": None,
                "consumed_bytes": int(self.state.consumed) if self.state is not None else 0,
                "max_output_bytes": int(self.max_output_bytes),
                "partial_utf8": {"pending_continuation_bytes": 0, "valid": True},
            }
        interaction = {
            "mask_stage": self.mask_stage if constraint_active else "none",
            "sampler_order": list(self.cfg.get("order", STAGES)),
            "plan": plan,
            "mask_timing": "pre_chain" if constraint_active and self.mask_stage == "pre_chain" else ("post_chain" if constraint_active else "none"),
            "note": (
                "pre_chain: mask applied as -inf logits before raw softmax and every later stage; the configured order only narrows within allowed tokens; all-filtered fallback restores the already-masked raw logits so disallowed tokens never reappear"
                if constraint_active and self.mask_stage == "pre_chain"
                else (
                    "post_chain: sampler stages (including top-k/top-p/min-p/typical/xtc) run first on the raw distribution; the mask then intersects the final support and renormalizes; if filters remove all allowed tokens the draw is refused as a dead end"
                    if constraint_active else
                    "constraint inactive: no mask is applied; the configured sampler order alone determines the distribution"
                )
            ),
            "masked_support_before_chain": len(allowed_ids) if constraint_active else V,
            "final_survivors": int((final_probs > 0).sum().item()),
            "no_allowed_survivors": bool(no_survivors),
        }
        self._preview_final_probs = final_probs.clone()
        self._preview_allowed_set = set(allowed_ids)
        return {
            "mask_stage": self.mask_stage if constraint_active else "none",
            "finished": self.status != "active",
            "status": self.status,
            "parser": parser_desc,
            "state_key": self._state_key(),
            "mask": mask_summary,
            "sampler": {
                "config": copy.deepcopy(self.sampler_summary),
                "order": list(self.cfg.get("order", STAGES)),
                "plan": plan,
                "mode": cont_mode,
                "stages": stages_summary,
                "fallback": fallback,
                "interaction": interaction,
            },
            "normalization": norm,
            "top_allowed_continuations": top_allowed,
            "top_masked_tokens": top_masked,
            "dead_end": bool(no_survivors),
            "dead_end_reason": dead_reason,
            "dead_end_details": dead_details,
            "labels": {
                "parser": "authoritative finite-state parser state and allowed bytes",
                "mask": "authoritative token mask over the full vocabulary (bit i = token id i)",
                "sampler": "authoritative sampler stage order and per-stage support/mass summary; preview runs on a cloned RNG and never consumes live randomness",
                "normalization": "derived renormalization arithmetic after constraint masking",
                "continuations": "derived rows; each allowed row records the parser state reached by appending that token's exact bytes",
            },
        }

    # --------------------------------------------------------------- stepping
    def _snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "output_bytes": bytes(self.output_bytes),
            "output_ids": list(self.output_ids),
            "output_tokens": copy.deepcopy(self.output_tokens),
            "status": self.status,
            "phase": self.phase,
            "stop": copy.deepcopy(self.stop),
            "dead_end": copy.deepcopy(self.dead_end),
            "last_step": copy.deepcopy(self.last_step),
            "history": copy.deepcopy(self.history),
            "events": copy.deepcopy(self.events),
            "event_seq": int(self.event_seq),
            "steps": int(self.steps),
            "cache_len": int(self.cache.slots()),
            "logits": self.last_logits.detach().to("cpu").clone() if self.last_logits is not None else None,
            "rng_state": self.sampler.gen.get_state().clone(),
            "mu": float(self.sampler.mu),
            "metrics": copy.deepcopy(self.metrics),
        }

    def _push_snapshot(self, snap: dict[str, Any]) -> None:
        self.undo_stack.append(snap)
        if len(self.undo_stack) > MAX_UNDO_HISTORY:
            self.undo_stack = self.undo_stack[-MAX_UNDO_HISTORY:]

    def _restore_snapshot(self, snap: dict[str, Any], *, bump_revision: bool = True) -> None:
        cache_len = int(snap["cache_len"])
        self.cache.truncate(cache_len)
        self.state = snap["state"]
        self.output_bytes = bytes(snap["output_bytes"])
        self.output_ids = list(snap["output_ids"])
        self.output_tokens = copy.deepcopy(snap["output_tokens"])
        self.status = str(snap["status"])
        self.phase = str(snap["phase"])
        self.stop = copy.deepcopy(snap["stop"])
        self.dead_end = copy.deepcopy(snap["dead_end"])
        self.last_step = copy.deepcopy(snap["last_step"])
        self.history = copy.deepcopy(snap["history"])
        self.events = copy.deepcopy(snap["events"])
        self.event_seq = int(snap["event_seq"])
        self.steps = int(snap["steps"])
        self.last_logits = snap["logits"].detach().to("cpu").clone() if snap.get("logits") is not None else None
        self.sampler.gen.set_state(snap["rng_state"].clone())
        self.sampler.mu = float(snap["mu"])
        self.metrics = copy.deepcopy(snap["metrics"])
        if bump_revision:
            self.revision += 1
        self.preview = self._compute_preview()

    def _commit_sampler_result(self, res: Mapping[str, Any]) -> None:
        self.sampler.gen.set_state(res["gen_state"].clone())
        self.sampler.mu = float(res["mu"])

    def _auto_draw(self, mask_info: Mapping[str, Any]) -> dict[str, Any]:
        hist = self._history_ids()
        if self.constraint is None:
            cont = SamplerContinuation(self.sampler, self.last_logits.detach().to("cpu").float().clone(), hist, self.bias)
            while not cont.done:
                cont.step_stage()
            res = cont.draw()
            return {
                "res": res, "chosen": int(res["chosen_id"]), "dead_end": False,
                "stages": self._stage_summary(cont), "plan": list(cont.plan),
                "post_chain": None, "raw_fallback": copy.deepcopy(cont.fallback),
            }
        if self.mask_stage == "pre_chain":
            logits_input = self._masked_logits(mask_info["allowed_ids"])
            cont = SamplerContinuation(self.sampler, logits_input, hist, self.bias)
            while not cont.done:
                cont.step_stage()
            res = cont.draw()
            chosen = int(res["chosen_id"])
            if chosen not in mask_info["allowed_set"]:
                raise _err("internal_error", "constrained pre_chain sampler selected a masked token",
                           status=500, reason="mask_violation", chosen_id=chosen)
            return {
                "res": res, "chosen": chosen, "dead_end": False,
                "stages": self._stage_summary(cont), "plan": list(cont.plan),
                "post_chain": None, "raw_fallback": copy.deepcopy(cont.fallback),
            }
        # post_chain
        cont = SamplerContinuation(self.sampler, self.last_logits.detach().to("cpu").float().clone(), hist, self.bias)
        while not cont.done:
            cont.step_stage()
        raw_final = cont.final_distribution().detach().to("cpu", torch.float32).clone()
        mask_bool = mask_info["mask_bool"]
        masked = raw_final * mask_bool.float()
        mass = float(masked.sum().item())
        allowed_after = int(((raw_final > 0) & mask_bool).sum().item())
        if mass <= 1e-30 or allowed_after == 0:
            return {
                "dead_end": True, "reason": "sampler_no_allowed_survivors",
                "details": {
                    "sampler_survivors_before_mask": int((raw_final > 0).sum().item()),
                    "allowed_tokens_after_sampler": allowed_after,
                    "allowed_tokens_before_sampler": len(mask_info["allowed_ids"]),
                    "raw_allowed_mass": _jnum(float(safe_probs(self.last_logits)[torch.tensor(mask_info["allowed_ids"], dtype=torch.long)].sum().item())) if mask_info["allowed_ids"] else 0.0,
                },
                "stages": self._stage_summary(cont), "plan": list(cont.plan),
                "raw_fallback": copy.deepcopy(cont.fallback),
            }
        normalized = masked / mass
        raw_fallback = copy.deepcopy(cont.fallback)
        cont._final_probs = normalized
        cont._fallback_checked = True
        cont.fallback = {
            "applied": False,
            "reason": "constraint_post_chain_mask",
            "source": "post_chain_masked_distribution",
            "masked_mass_before_renormalization": float(mass),
            "raw_sampler_fallback": copy.deepcopy(raw_fallback),
            "note": "final sampler distribution intersected with the constraint mask and renormalized over surviving allowed tokens",
        }
        res = cont.draw()
        chosen = int(res["chosen_id"])
        return {
            "res": res, "chosen": chosen, "dead_end": False,
            "stages": self._stage_summary(cont), "plan": list(cont.plan),
            "post_chain": {
                "masked_mass_before_renormalization": _jnum(mass),
                "renormalization_factor": _jnum(1.0 / mass),
                "sampler_survivors_before_mask": int((raw_final > 0).sum().item()),
                "allowed_tokens_after_sampler": allowed_after,
                "raw_chain_fallback": copy.deepcopy(raw_fallback),
            },
            "raw_fallback": raw_fallback,
        }

    def _draw_record_compact(self, res: Mapping[str, Any], stages: Sequence[Mapping[str, Any]],
                             post_chain: Any = None) -> dict[str, Any]:
        rec = copy.deepcopy(dict(res.get("record") or {}))
        return {
            "chosen_id": rec.get("chosen_id"),
            "chosen": copy.deepcopy(rec.get("chosen")),
            "final_alive": rec.get("final_alive"),
            "final_survivors": rec.get("final_survivors"),
            "final_mass": rec.get("final_mass"),
            "final_entropy": rec.get("final_entropy"),
            "draw": copy.deepcopy(res.get("draw_info")),
            "fallback": copy.deepcopy(rec.get("fallback")),
            "uniform_draws": copy.deepcopy(rec.get("uniform_draws") or []),
            "order": rec.get("order"),
            "plan": rec.get("plan"),
            "mode": rec.get("mode"),
            "adaptive": copy.deepcopy(rec.get("adaptive")),
            "stages": copy.deepcopy(list(stages)),
            "post_chain": copy.deepcopy(post_chain),
            "seed": copy.deepcopy(rec.get("seed")),
        }

    def _finish_eos(self, chosen: int, draw_info: Mapping[str, Any], *,
                    auto_res: Mapping[str, Any] | None, stages: Sequence[Mapping[str, Any]],
                    post_chain: Any, mask_info: Mapping[str, Any], source: str) -> dict[str, Any]:
        snapshot = self._snapshot()
        self._push_snapshot(snapshot)
        try:
            if auto_res is not None:
                self._commit_sampler_result(auto_res)
            decoded = self._decoded()
            reason, checks = evaluate_stop_decision(
                self.tok, int(chosen),
                {"ignore_eos": False, "stop_strings": []},
                output_tokens=[{"text": t.get("text", "")} for t in self.output_tokens],
                output_text=str(decoded.get("text_preview") or ""),
                generated_count=len(self.output_ids),
                max_tokens=int(self.max_tokens),
                position=float(max(0, self._next_position() - 1)),
                max_positions=self.max_positions,
                strict_tokenizer_eos=True,
            )
            stop_reason = reason or "eos"
            row = self.vocab.token_row(chosen)
            self.status = "complete"
            self.phase = "complete"
            self.stop = {
                "reason": stop_reason,
                "token_id": int(chosen),
                "token": row,
                "eos_stop": True,
                "accepting_before_stop": True if self.constraint is not None else None,
                "grammar_bytes_unchanged": True,
                "unconstrained": self.constraint is None,
                "checks": checks,
                "label": "authoritative stop decision via runner.evaluate_stop_decision(strict_tokenizer_eos=True); stop token terminates without adding grammar bytes",
            }
            self.metrics["eos_stops"] += 1
            self.steps += 1
            step_index = int(self.steps)
            record = {
                "step": step_index,
                "at": time.time(),
                "committed": True,
                "token_id": int(chosen),
                "token": row,
                "is_stop": True,
                "stop_reason": stop_reason,
                "source": source,
                "manual": bool(source == "manual"),
                "before_parser_state": self.preview.get("parser", {}).get("parser_state"),
                "once_accepting": True if self.constraint is not None else None,
                "mask_summary": {
                    "allowed_count": mask_info["summary"]["allowed_count"],
                    "masked_count": mask_info["summary"]["masked_count"],
                    "mask_sha256": mask_info["summary"]["mask_sha256"],
                    "accepting": mask_info["summary"]["accepting"],
                },
                "draw": copy.deepcopy(dict(draw_info)),
                "sampler_stages": copy.deepcopy(list(stages)),
                "post_chain": copy.deepcopy(post_chain),
                "sampler_record": None,
                "parser_after": self.preview.get("parser", {}).get("parser_state"),
                "status_after": "complete",
            }
            if self.constraint is not None:
                record["parser_after"] = self.constraint.describe(self.state).get("parser_state")
                record["accepting_after"] = True
            self.history.append(record)
            if len(self.history) > MAX_STEP_HISTORY:
                self.history = self.history[-MAX_STEP_HISTORY:]
            self.revision += 1
            self.last_step = {
                "no_op": False, "committed": True, "is_stop": True, "token_id": int(chosen),
                "stop_reason": stop_reason, "stop": copy.deepcopy(self.stop),
                "step": copy.deepcopy(record), "dead_end": None,
                "revision": int(self.revision), "status": self.status,
            }
            self.last_action = {"kind": "eos_stop", "token_id": int(chosen), "revision": int(self.revision)}
            self.preview = self._compute_preview()
            return self.last_step
        except Exception:
            self.undo_stack.pop() if self.undo_stack and self.undo_stack[-1] is snapshot else None
            self._restore_snapshot(snapshot, bump_revision=False)
            raise

    def _commit_ordinary(self, chosen: int, *, draw_info: Mapping[str, Any], source: str,
                         auto_res: Mapping[str, Any] | None, stages: Sequence[Mapping[str, Any]],
                         post_chain: Any, mask_info: Mapping[str, Any]) -> dict[str, Any]:
        before_state_key = self._state_key()
        before_parser_state = self.preview.get("parser", {}).get("parser_state") if self.preview else None
        snapshot = self._snapshot()
        self._push_snapshot(snapshot)
        try:
            if self.constraint is not None:
                raw = self.vocab.token_bytes(chosen)
                if raw is None:
                    raise _err("internal_error", f"token {chosen} has no ordinary bytes for constrained transition",
                               status=500, reason="special_token_in_mask")
                new_state, err = self.constraint.step_bytes(self.state, raw)
                if err is not None or new_state is None:
                    raise _err("constraint_transition_failed",
                               f"masked token {chosen} could not be appended to the parser state",
                               status=500, reason=str((err or {}).get("reason") or "transition_failed"),
                               token_id=int(chosen), byte_error=err)
            else:
                raw = bytes(self.vocab.display_bytes[chosen])
                new_state = None
            next_logits = _cache_forward(self.model, self.cache, [int(chosen)], logits="last")
            if self.constraint is not None:
                self.state = new_state
            self.output_bytes = self.output_bytes + bytes(raw)
            self.output_ids.append(int(chosen))
            row = self.vocab.token_row(chosen)
            max_final_prob = None
            try:
                max_final_prob = float(self._preview_final_probs[int(chosen)].item())
            except Exception:
                max_final_prob = None
            raw_prob = None
            try:
                raw_prob = float(safe_probs(self.last_logits)[int(chosen)].item())
            except Exception:
                raw_prob = None
            tok_record = {
                "index": int(len(self.output_ids) - 1),
                "id": int(chosen),
                "text": row["text"],
                "piece": row["piece"],
                "bytes_hex": bytes(raw).hex(),
                "bytes_len": len(raw),
                "role": "stop" if int(chosen) in self.vocab.stop_set else "content",
                "special": bool(row["is_special"]),
                "manual": bool(source == "manual"),
                "source": source,
                "step": int(self.steps) + 1,
                "constrained_prob": _jnum(max_final_prob),
                "raw_prob": _jnum(raw_prob),
                "ordinary_id_zero": bool(int(chosen) == 0 and 0 not in self.vocab.stop_set),
            }
            self.output_tokens.append(tok_record)
            self.last_logits = next_logits
            if auto_res is not None:
                self._commit_sampler_result(auto_res)
            self.steps += 1
            self.metrics["steps_committed"] += 1
            self.metrics["tokens_generated"] = len(self.output_ids)
            self.metrics["content_bytes"] = len(self.output_bytes)
            if source == "manual":
                self.metrics["manual_steps"] += 1
            else:
                self.metrics["sampled_steps"] += 1
            pos = float(self._next_position() - 1)
            context_limit_hit = bool(self.max_positions is not None and pos >= self.max_positions)
            accept_after = bool(self.constraint.accepting(self.state)) if self.constraint is not None else True
            stop_reason: str | None = None
            stop_details: dict[str, Any] | None = None
            dead_reason: str | None = None
            dead_code: str | None = None
            dead_details: dict[str, Any] = {}
            if self.constraint is None:
                reason, checks = evaluate_stop_decision(
                    self.tok, int(chosen), {"ignore_eos": False, "stop_strings": []},
                    output_tokens=[{"text": t.get("text", "")} for t in self.output_tokens],
                    output_text=self._decoded().get("text_preview", ""),
                    generated_count=len(self.output_ids), max_tokens=int(self.max_tokens),
                    position=pos, max_positions=self.max_positions,
                    strict_tokenizer_eos=True,
                )
                if reason is not None:
                    stop_reason = reason
                    stop_details = {"reason": reason, "checks": checks, "token_id": int(chosen),
                                    "unconstrained": True,
                                    "label": "unconstrained baseline stop decision via shared runner policy"}
            else:
                if accept_after and len(self.output_ids) >= self.max_tokens:
                    stop_reason = "length"
                    stop_details = {
                        "reason": "length", "max_tokens": int(self.max_tokens),
                        "token_id": int(chosen), "accepting": True,
                        "checks": {"length": True, "max_tokens": int(self.max_tokens),
                                   "accepting": True, "eos_ids": list(self.vocab.stop_ids)},
                        "label": "content budget reached in an accepting state",
                    }
                elif accept_after and context_limit_hit:
                    stop_reason = "context_limit"
                    stop_details = {
                        "reason": "context_limit", "max_positions": self.max_positions,
                        "token_id": int(chosen), "accepting": True,
                        "label": "context limit reached in an accepting state",
                    }
                elif (not accept_after) and len(self.output_ids) >= self.max_tokens:
                    dead_reason = "budget_exhausted"
                    dead_code = "token_budget"
                    dead_details = {
                        "detail": "token_budget", "tokens_generated": len(self.output_ids),
                        "max_tokens": int(self.max_tokens), "accepting": False,
                        "parser_state": self.constraint.describe(self.state).get("parser_state"),
                        "undo_available": True,
                    }
                elif (not accept_after) and context_limit_hit:
                    dead_reason = "budget_exhausted"
                    dead_code = "context_limit"
                    dead_details = {
                        "detail": "context_limit", "position": pos,
                        "max_positions": self.max_positions, "accepting": False,
                        "parser_state": self.constraint.describe(self.state).get("parser_state"),
                        "undo_available": True,
                    }
            # Common record for this committed token.
            step_index = int(self.steps)
            record = {
                "step": step_index,
                "at": time.time(),
                "committed": True,
                "token_id": int(chosen),
                "token": row,
                "bytes_hex": bytes(raw).hex(),
                "bytes_len": len(raw),
                "is_stop": False,
                "stop_reason": stop_reason,
                "dead_end_reason": dead_reason,
                "dead_end_code": dead_code,
                "source": source,
                "manual": bool(source == "manual"),
                "before_parser": copy.deepcopy({
                    "state_key": before_state_key,
                    "parser_state": before_parser_state,
                    "allowed_count": mask_info["summary"]["allowed_count"],
                    "mask_sha256": mask_info["summary"]["mask_sha256"],
                    "accepting": mask_info["summary"]["accepting"],
                }),
                "mask_summary": {
                    "allowed_count": mask_info["summary"]["allowed_count"],
                    "masked_count": mask_info["summary"]["masked_count"],
                    "mask_sha256": mask_info["summary"]["mask_sha256"],
                    "accepting": mask_info["summary"]["accepting"],
                },
                "draw": copy.deepcopy(dict(draw_info)),
                "sampler_stages": copy.deepcopy(list(stages)),
                "post_chain": copy.deepcopy(post_chain),
                "sampler_record": self._draw_record_compact(auto_res, stages, post_chain) if auto_res is not None else None,
                "token_record": copy.deepcopy(tok_record),
                "accepting_after": bool(accept_after),
                "status_after": None,
                "revision_after": None,
            }
            # Persist token state before evaluating post-commit dead ends / preview.
            if stop_reason is not None:
                self.status = "complete"
                self.phase = "complete"
                self.stop = copy.deepcopy(stop_details)
                if stop_reason == "length":
                    self.metrics["length_stops"] += 1
                record["status_after"] = "complete"
            elif dead_reason is not None:
                self.status = "dead_end"
                self.phase = "dead_end"
                self.dead_end = {
                    "code": dead_code, "reason": dead_reason, "message": "generation stopped because a budget was exhausted before an accepting end",
                    "details": copy.deepcopy(dead_details),
                }
                self.metrics["dead_ends"] += 1
                self._add_event("budget_exhausted", str(dead_code), str(self.dead_end["message"]),
                                details=dead_details)
                record["status_after"] = "dead_end"
            else:
                self.status = "active"
                self.phase = "paused"
            self.revision += 1
            record["revision_after"] = int(self.revision)
            # Recompute preview after committing state/logits; no mutation below.
            self.preview = self._compute_preview()
            record["parser_after"] = self.preview.get("parser", {}).get("parser_state")
            if self.status == "active" and self.constraint is not None:
                next_mask = self.preview.get("mask") or {}
                allowed_next = int(next_mask.get("allowed_count") or 0)
                accepting_next = bool(next_mask.get("accepting"))
                if allowed_next == 0 and not accepting_next:
                    if self.state is not None and self.state.consumed >= self.max_output_bytes:
                        code, reason = "output_byte_budget", "budget_exhausted"
                        details = {"detail": "output_byte_budget", "consumed": int(self.state.consumed),
                                   "max_output_bytes": int(self.max_output_bytes),
                                   "undo_available": True}
                    else:
                        code, reason = "no_allowed_survivors", "dead_end"
                        details = {"detail": "no token continuation exists from the parser state",
                                   "parser_state": self.preview.get("parser", {}).get("parser_state"),
                                   "undo_available": True}
                    self.status = "dead_end"
                    self.phase = "dead_end"
                    self.dead_end = {
                        "code": code, "reason": reason,
                        "message": ("output byte budget exhausted before an accepting end"
                                    if code == "output_byte_budget" else "no allowed token survivors from the current parser state"),
                        "details": copy.deepcopy(details),
                    }
                    self.metrics["dead_ends"] += 1
                    self._add_event("budget_exhausted" if reason == "budget_exhausted" else "dead_end",
                                    code, str(self.dead_end["message"]), details=details)
                    record["status_after"] = "dead_end"
                    record["dead_end_reason"] = reason
                    record["dead_end_code"] = code
                    record["revision_after"] = int(self.revision)
                    self.last_logits = self.last_logits
                    self.preview = self._compute_preview()
                    self.preview["finished"] = True
                    self.preview["status"] = self.status
            self.history.append(copy.deepcopy(record))
            if len(self.history) > MAX_STEP_HISTORY:
                self.history = self.history[-MAX_STEP_HISTORY:]
            self.last_action = {
                "kind": "token", "token_id": int(chosen), "source": source,
                "step": step_index, "revision": int(self.revision),
            }
            self.last_step = {
                "no_op": False, "committed": True, "is_stop": False, "token_id": int(chosen),
                "stop_reason": stop_reason, "dead_end": copy.deepcopy(self.dead_end),
                "step": copy.deepcopy(record), "revision": int(self.revision), "status": self.status,
            }
            return self.last_step
        except StructuredError:
            if self.undo_stack and self.undo_stack[-1] is snapshot:
                self.undo_stack.pop()
            self._restore_snapshot(snapshot, bump_revision=False)
            raise
        except Exception as exc:
            if self.undo_stack and self.undo_stack[-1] is snapshot:
                self.undo_stack.pop()
            self._restore_snapshot(snapshot, bump_revision=False)
            raise _err("forward_failed", f"constrained step failed: {type(exc).__name__}: {exc}",
                       status=500, reason="forward_failed") from None

    def _manual_draw_info(self, chosen: int, mask_info: Mapping[str, Any]) -> dict[str, Any]:
        fprobs = getattr(self, "_preview_final_probs", None)
        cprob = None
        if fprobs is not None:
            try:
                cprob = float(fprobs[int(chosen)].item())
            except Exception:
                cprob = None
        rprob = None
        try:
            rprob = float(safe_probs(self.last_logits)[int(chosen)].item())
        except Exception:
            rprob = None
        return {
            "manual": True, "mode": "manual", "greedy": False, "id": int(chosen),
            "requested_id": int(chosen), "u": None, "rank": None, "lo": None, "hi": None,
            "threshold": None, "normalizer": None,
            "chosen_id": int(chosen), "chosen_prob": _jnum(cprob),
            "raw_prob": _jnum(rprob), "final_draw_consumed": False,
            "reason": "manual_token_pick", "constraint_allowed": True,
            "uniform_draws": [],
            "label": "manual pick; no sampler draw and no RNG state change",
        }

    def _record_conflict(self, code: str, message: str, *, chosen: int, details: Mapping[str, Any]) -> None:
        self.metrics["conflicts"] += 1
        self._add_event("conflict", code, message, details={**dict(details), "token_id": int(chosen)})
        self.revision += 1
        self.last_action = {"kind": "conflict", "code": code, "token_id": int(chosen), "revision": int(self.revision)}

    def step(self, manual_token: int | None = None) -> dict[str, Any]:
        with self.lock:
            if self.status in ("complete", "dead_end"):
                no_op = {
                    "no_op": True, "committed": False, "reason": self.status,
                    "status": self.status, "revision": int(self.revision),
                    "message": f"generation is {self.status}; undo or reset to continue",
                    "undo_available": bool(self.undo_stack),
                    "dead_end": copy.deepcopy(self.dead_end), "stop": copy.deepcopy(self.stop),
                }
                self.last_step = no_op
                return no_op
            mask_info = self._current_mask()
            allowed_ids = mask_info["allowed_ids"]
            allowed_set = mask_info["allowed_set"]
            if self.constraint is not None and len(allowed_ids) == 0:
                accepting = bool(mask_info["accepting"])
                if not accepting:
                    if self.state is not None and self.state.consumed >= self.max_output_bytes:
                        code, reason = "output_byte_budget", "budget_exhausted"
                    else:
                        code, reason = "no_allowed_survivors", "dead_end"
                    details = {
                        "parser_state": self.constraint.describe(self.state).get("parser_state"),
                        "accepting": False, "allowed_count": 0,
                        "consumed_bytes": int(self.state.consumed) if self.state is not None else 0,
                        "max_output_bytes": int(self.max_output_bytes),
                        "undo_available": bool(self.undo_stack),
                    }
                    self.status = "dead_end"
                    self.phase = "dead_end"
                    self.dead_end = {
                        "code": code, "reason": reason,
                        "message": ("output byte budget exhausted before an accepting end"
                                    if reason == "budget_exhausted" else "no allowed token survivors from the current parser state"),
                        "details": copy.deepcopy(details),
                    }
                    self.metrics["dead_ends"] += 1
                    self._add_event("budget_exhausted" if reason == "budget_exhausted" else "dead_end",
                                    code, str(self.dead_end["message"]), details=details)
                    self.revision += 1
                    self.preview = self._compute_preview()
                    res = {
                        "no_op": False, "committed": False, "dead_end": copy.deepcopy(self.dead_end),
                        "status": self.status, "revision": int(self.revision),
                        "message": self.dead_end["message"], "undo_available": bool(self.undo_stack),
                    }
                    self.last_step = res
                    return res
                # accepting with no allowed ids (tokenizer has no stop tokens)
                self.status = "complete"
                self.phase = "complete"
                self.stop = {"reason": "accepting_no_eos", "accepting": True,
                             "message": "parser is accepting but the tokenizer exposes no stop/EOS token"}
                self.revision += 1
                self.preview = self._compute_preview()
                res = {"no_op": False, "committed": False, "stop": copy.deepcopy(self.stop),
                       "status": self.status, "revision": int(self.revision), "undo_available": bool(self.undo_stack)}
                self.last_step = res
                return res
            if manual_token is not None:
                if isinstance(manual_token, bool) or not _is_int(manual_token):
                    raise _err("invalid_request", "token_id must be an integer", reason="invalid_token_id", field="token_id")
                manual_token = int(manual_token)
                if manual_token < 0 or manual_token >= self.V:
                    raise _err("invalid_request", f"token_id {manual_token} is outside vocabulary [0, {self.V})",
                               reason="token_out_of_vocab", field="token_id", token_id=manual_token, vocab_size=self.V)
                if manual_token not in allowed_set:
                    accepting = bool(mask_info["accepting"]) if self.constraint is not None else True
                    byte_err = None
                    if manual_token in self.vocab.stop_set:
                        if self.constraint is not None and not accepting:
                            code = "early_eos"
                            message = f"EOS/stop token {manual_token} is masked: early EOS is only permitted in an accepting state"
                        else:
                            code = "masked_stop"
                            message = f"stop token {manual_token} is masked"
                    elif manual_token in self.vocab.special_nonstop_set or self.vocab.token_bytes(manual_token) is None:
                        code = "special_token_blocked"
                        message = f"special token {manual_token} is masked; only grammar bytes and accepting-state stop tokens are allowed"
                    else:
                        raw = self.vocab.token_bytes(manual_token)
                        _nxt, byte_err = self.constraint.step_bytes(self.state, raw) if self.constraint is not None else (None, None)
                        code = str((byte_err or {}).get("reason") or "masked_token")
                        message = f"token {manual_token} is masked by the constraint ({code})"
                    details = {
                        "token_id": manual_token, "token": self.vocab.token_row(manual_token),
                        "reason": code, "allowed_count": int(mask_info["summary"]["allowed_count"]),
                        "accepting": bool(mask_info["summary"]["accepting"]) if self.constraint is not None else None,
                        "parser_state": self.preview.get("parser", {}).get("parser_state"),
                        "byte_error": copy.deepcopy(byte_err),
                        "undo_available": bool(self.undo_stack),
                        "revision": int(self.revision) + 1,
                        "note": "manual token rejected as a constraint conflict; no cache, parser, output or RNG state was mutated",
                    }
                    self._record_conflict(code, message, chosen=manual_token, details=details)
                    raise StructuredError("constraint_conflict", message, status=409, details=details)
                draw_info = self._manual_draw_info(manual_token, mask_info)
                if manual_token in self.vocab.stop_set:
                    return self._finish_eos(
                        manual_token, draw_info, auto_res=None, stages=[],
                        post_chain=None, mask_info=mask_info, source="manual",
                    )
                return self._commit_ordinary(
                    manual_token, draw_info=draw_info, source="manual", auto_res=None,
                    stages=[], post_chain=None, mask_info=mask_info,
                )
            # Auto draw through sampler chain.
            t0 = time.perf_counter()
            try:
                draw = self._auto_draw(mask_info)
            except StructuredError:
                raise
            except Exception as exc:
                raise _err("forward_failed", f"sampler draw failed: {type(exc).__name__}: {exc}",
                           status=500, reason="sampler_failed") from None
            self.metrics["sampler_ms_total"] += (time.perf_counter() - t0) * 1000.0
            if draw.get("dead_end"):
                reason = str(draw.get("reason") or "sampler_no_allowed_survivors")
                details = {
                    **copy.deepcopy(dict(draw.get("details") or {})),
                    "parser_state": self.preview.get("parser", {}).get("parser_state"),
                    "mask_stage": self.mask_stage,
                    "undo_available": bool(self.undo_stack),
                    "note": "sampler filters removed every allowed token after the mask; generation stopped without committing a token or consuming live RNG",
                }
                self.status = "dead_end"
                self.phase = "dead_end"
                self.dead_end = {
                    "code": "sampler_no_allowed_survivors", "reason": reason,
                    "message": "no allowed token survived the configured sampler order",
                    "details": copy.deepcopy(details),
                }
                self.metrics["dead_ends"] += 1
                self._add_event("dead_end", "sampler_no_allowed_survivors", str(self.dead_end["message"]), details=details)
                self.revision += 1
                self.preview = self._compute_preview()
                res = {
                    "no_op": False, "committed": False, "dead_end": copy.deepcopy(self.dead_end),
                    "status": self.status, "revision": int(self.revision),
                    "message": self.dead_end["message"], "undo_available": bool(self.undo_stack),
                    "sampler_stages": copy.deepcopy(list(draw.get("stages") or [])),
                }
                self.last_step = res
                return res
            chosen = int(draw["chosen"])
            res = draw["res"]
            source = "greedy" if bool((res.get("draw_info") or {}).get("greedy")) else "sampled"
            if chosen in self.vocab.stop_set:
                return self._finish_eos(
                    chosen, copy.deepcopy(res["draw_info"]), auto_res=res, stages=draw.get("stages") or [],
                    post_chain=draw.get("post_chain"), mask_info=mask_info, source=source,
                )
            return self._commit_ordinary(
                chosen, draw_info=copy.deepcopy(res["draw_info"]), source=source,
                auto_res=res, stages=draw.get("stages") or [], post_chain=draw.get("post_chain"),
                mask_info=mask_info,
            )

    def run(self, *, max_steps: int = 128) -> dict[str, Any]:
        with self.lock:
            max_steps = int(max_steps)
            if max_steps < 1 or max_steps > 256:
                raise _err("invalid_request", "max_steps must be in [1, 256]", reason="out_of_range", field="max_steps")
            executed = 0
            last: dict[str, Any] | None = None
            t0 = time.perf_counter()
            while executed < max_steps and self.status == "active":
                last = self.step()
                executed += 1
                if last.get("no_op") or not last.get("committed"):
                    if self.status != "active":
                        break
            ms = (time.perf_counter() - t0) * 1000.0
            out = {
                "steps_executed": int(executed),
                "max_steps": int(max_steps),
                "completed": bool(self.status in ("complete", "dead_end")),
                "status": self.status,
                "stop_reason": (self.stop or {}).get("reason") if self.status == "complete" else None,
                "dead_end": copy.deepcopy(self.dead_end),
                "measured_ms": _jnum(ms),
                "last_step": copy.deepcopy(last),
                "revision": int(self.revision),
            }
            return out

    def undo(self) -> dict[str, Any]:
        with self.lock:
            if not self.undo_stack:
                self.last_action = {"kind": "undo_noop", "revision": int(self.revision),
                                    "message": "no committed step to undo"}
                return {"undone": False, "undo_available": False, "revision": int(self.revision),
                        "message": "no committed step is available to undo"}
            snap = self.undo_stack.pop()
            self._restore_snapshot(snap, bump_revision=True)
            self.metrics["undos"] += 1
            self.last_action = {"kind": "undo", "revision": int(self.revision),
                                "message": "restored previous parser state, output, KV cache, sampler RNG state and history"}
            out = {
                "undone": True, "undo_available": bool(self.undo_stack),
                "revision": int(self.revision), "status": self.status,
                "restored_output_count": len(self.output_ids),
                "restored_parser_state": self.preview.get("parser", {}).get("parser_state"),
                "message": "restored previous committed state; later steps and diagnostics were discarded",
            }
            self.last_step = None
            return out

    # ------------------------------------------------------------- checkpoint
    def export_checkpoint(self) -> dict[str, Any]:
        with self.lock:
            def clone_snap(snap: Mapping[str, Any]) -> dict[str, Any]:
                out = copy.deepcopy({k: v for k, v in snap.items() if k not in ("logits", "rng_state")})
                out["logits"] = snap["logits"].detach().to("cpu").clone() if snap.get("logits") is not None else None
                out["rng_state"] = snap["rng_state"].clone()
                return out
            return {
                "state": self.state,
                "output_bytes": bytes(self.output_bytes),
                "output_ids": list(self.output_ids),
                "output_tokens": copy.deepcopy(self.output_tokens),
                "status": self.status, "phase": self.phase,
                "stop": copy.deepcopy(self.stop), "dead_end": copy.deepcopy(self.dead_end),
                "last_step": copy.deepcopy(self.last_step),
                "last_action": copy.deepcopy(self.last_action),
                "history": copy.deepcopy(self.history), "events": copy.deepcopy(self.events),
                "event_seq": int(self.event_seq), "steps": int(self.steps),
                "revision": int(self.revision),
                "undo_stack": [clone_snap(s) for s in self.undo_stack],
                "cache": self.cache.clone(),
                "logits": self.last_logits.detach().to("cpu").clone() if self.last_logits is not None else None,
                "sampler_state": self.sampler.gen.get_state().clone(),
                "sampler_mu": float(self.sampler.mu),
                "metrics": copy.deepcopy(self.metrics),
                "prefill_ms": float(self.prefill_ms),
            }

    @classmethod
    def restore_from_checkpoint(
        cls, model: Any, tok: Any, vocab: VocabTable, *, prompt: Mapping[str, Any],
        config: Mapping[str, Any], constraint: Constraint | None, constraint_spec: Mapping[str, Any] | None,
        binding: Mapping[str, Any] | None, checkpoint: Mapping[str, Any],
        engine_id: str | None = None,
    ) -> "StructuredEngine":
        eng = cls.__new__(cls)
        eng.lock = threading.RLock()
        eng.engine_id = engine_id or f"structured-{uuid.uuid4().hex[:12]}"
        eng.model = model
        eng.tok = tok
        eng.vocab = vocab
        eng.V = int(vocab.V)
        eng.prompt = copy.deepcopy(dict(prompt))
        eng.prompt_ids = [int(x) for x in eng.prompt["ids"]]
        eng.prompt_text = str(eng.prompt.get("text", ""))
        eng.prompt_source = str(eng.prompt.get("source", "prompt"))
        eng.config = copy.deepcopy(dict(config))
        eng.constraint_spec = copy.deepcopy(dict(constraint_spec or {"mode": "none"}))
        eng.constraint = constraint
        eng.binding = copy.deepcopy(dict(binding or {}))
        eng.max_tokens = int(eng.config["max_tokens"])
        eng.max_output_bytes = int(eng.config["max_output_bytes"])
        eng.mask_stage = str(eng.config["mask_stage"])
        eng.cfg = copy.deepcopy(dict(eng.config["sampler_cfg"]))
        eng.bias = {int(k): float(v) for k, v in (eng.config.get("bias") or {}).items()}
        eng.sampler_summary = copy.deepcopy(dict(eng.config.get("sampler_summary") or {}))
        eng.sampler = Sampler(tok)
        eng.sampler.cfg = copy.deepcopy(eng.cfg)
        eng.sampler.gen.set_state(checkpoint["sampler_state"].clone())
        eng.sampler.mu = float(checkpoint["sampler_mu"])
        eng.max_positions = _model_context_limit(model)
        eng.state = checkpoint["state"]
        eng.output_bytes = bytes(checkpoint["output_bytes"])
        eng.output_ids = list(checkpoint["output_ids"])
        eng.output_tokens = copy.deepcopy(checkpoint["output_tokens"])
        eng.status = str(checkpoint["status"])
        eng.phase = str(checkpoint["phase"])
        eng.stop = copy.deepcopy(checkpoint["stop"])
        eng.dead_end = copy.deepcopy(checkpoint["dead_end"])
        eng.last_step = copy.deepcopy(checkpoint.get("last_step"))
        eng.last_action = copy.deepcopy(checkpoint.get("last_action"))
        eng.history = copy.deepcopy(checkpoint["history"])
        eng.events = copy.deepcopy(checkpoint["events"])
        eng.event_seq = int(checkpoint["event_seq"])
        eng.steps = int(checkpoint["steps"])
        eng.revision = int(checkpoint["revision"])
        eng.undo_stack = copy.deepcopy(checkpoint.get("undo_stack") or [])
        eng.cache = checkpoint["cache"].clone()
        eng.last_logits = checkpoint["logits"].detach().to("cpu").clone() if checkpoint.get("logits") is not None else None
        eng.metrics = copy.deepcopy(checkpoint["metrics"])
        eng.prefill_ms = float(checkpoint.get("prefill_ms", 0.0))
        eng.preview = {}
        eng._mask_internal = {}
        eng._preview_final_probs = None
        eng._preview_allowed_set = set()
        eng.preview = eng._compute_preview()
        return eng

    # ------------------------------------------------------------- public API
    def public_state(self) -> dict[str, Any]:
        with self.lock:
            cfg_summary = copy.deepcopy(self.config)
            cfg_summary["sampler_cfg"] = copy.deepcopy(cfg_summary.get("sampler_cfg") or {})
            cfg_summary["bias"] = {str(k): v for k, v in (cfg_summary.get("bias") or {}).items()}
            out_summary = {
                "token_ids": list(self.output_ids),
                "tokens": copy.deepcopy(self.output_tokens),
                "count": len(self.output_ids),
                "bytes_len": len(self.output_bytes),
                "bytes_hex": self.output_bytes.hex(),
            }
            out_summary.update({k: v for k, v in self._decoded().items() if k not in ("bytes_hex", "bytes_len")})
            return {
                "ok": True,
                "schema": STRUCTURED_SCHEMA,
                "version": STRUCTURED_VERSION,
                "engine_id": self.engine_id,
                "binding": copy.deepcopy(self.binding),
                "revision": int(self.revision),
                "status": self.status,
                "phase": self.phase,
                "prompt": {
                    "source": self.prompt_source,
                    "ids": list(self.prompt_ids),
                    "token_count": len(self.prompt_ids),
                    "text": self.prompt_text,
                    "chars": len(self.prompt_text),
                },
                "config": cfg_summary,
                "constraint_spec": copy.deepcopy(self.constraint_spec),
                "constraint": self.constraint.compile_summary() if self.constraint is not None else {"mode": "none"},
                "context_limit": self.max_positions,
                "output": out_summary,
                "stop": copy.deepcopy(self.stop),
                "dead_end": copy.deepcopy(self.dead_end),
                "parser": copy.deepcopy(self.preview.get("parser")),
                "preview": copy.deepcopy(self.preview),
                "last_step": copy.deepcopy(self.last_step),
                "last_action": copy.deepcopy(self.last_action),
                "history": copy.deepcopy(self.history),
                "events": copy.deepcopy(self.events),
                "undo": {
                    "available": bool(self.undo_stack), "count": len(self.undo_stack),
                    "max_history": MAX_UNDO_HISTORY,
                    "note": "undo pops the last committed decision and restores parser state, output, KV cache prefix, sampler RNG state and history",
                },
                "cache": self.cache.summary(),
                "metrics": copy.deepcopy(self.metrics),
                "vocab": {
                    "vocab_size": self.V,
                    "eos_id": self.vocab.eos_id,
                    "stop_ids": list(self.vocab.stop_ids),
                    "token_zero": self.vocab.token_row(0),
                    "special_nonstop_count": len(self.vocab.special_nonstop_set),
                },
                "labels": copy.deepcopy(LABELS),
            }


# =============================================================== tool exchange
_DEFAULT_TOOL_SYSTEM = (
    "Local mock tool sandbox: return only JSON arguments; nothing is executed."
)


def _escape_json_for_template(raw_json: str, special_tokens: Sequence[str]) -> tuple[str, list[dict[str, Any]]]:
    """Turn markup characters in a JSON string into JSON \\uXXXX escapes.

    The result is still valid JSON that decodes to the identical value, but
    tokenizer special markers such as <|im_end|>, <script> and </tool_call>
    no longer appear literally in the template text.  Returns the escaped text
    and a bounded list of escaped sequences for inspection.
    """
    out = raw_json.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    escapes: list[dict[str, Any]] = []

    def add_seq(raw_seq: str, escaped_seq: str) -> None:
        if len(escapes) < 24 and all(e["raw"] != raw_seq for e in escapes):
            escapes.append({"raw": raw_seq, "escaped": escaped_seq})

    for ch, esc in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e")):
        if ch in raw_json:
            add_seq(ch, esc)
    # Defend against any other tokenizer special token (e.g. [INST]).
    for s in sorted((str(x) for x in special_tokens if x), key=len, reverse=True):
        if s and s in out:
            escaped_seq = "".join(f"\\u{unit:04x}" for unit in _utf16_units(s))
            candidate = out.replace(s, escaped_seq)
            try:
                if json.loads(candidate) == json.loads(raw_json):
                    add_seq(s, escaped_seq)
                    out = candidate
            except Exception:
                pass
    return out, escapes


def _utf16_units(s: str) -> list[int]:
    raw = s.encode("utf-16-be")
    return [int.from_bytes(raw[i:i + 2], "big") for i in range(0, len(raw), 2)]


def _markup_safe_json(obj: Any, tok: Any) -> dict[str, Any]:
    raw_json = json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False, sort_keys=False)
    special_tokens = sorted((str(k) for k in (getattr(tok, "special", {}) or {}).keys()))
    escaped_json, escapes = _escape_json_for_template(raw_json, special_tokens)
    decodes_same = False
    try:
        decodes_same = json.loads(escaped_json) == obj
    except Exception:
        decodes_same = False
    if not decodes_same:
        raise _err("serialization_failed", "markup escaping changed the JSON value; refusing to build template data",
                   status=409, reason="escape_verification_failed")
    dangerous = re.findall(r"<\|[^>]{0,48}\|>|</?[A-Za-z][^>]{0,48}>|[<>&]", raw_json)
    seen_danger: list[str] = []
    for item in dangerous:
        if item not in seen_danger:
            seen_danger.append(item)
        if len(seen_danger) >= 12:
            break
    return {
        "value": copy.deepcopy(obj),
        "raw_json": raw_json,
        "escaped_json": escaped_json,
        "changed": bool(escaped_json != raw_json),
        "escaping": {
            "map": {"<": "\\u003c", ">": "\\u003e", "&": "\\u0026"},
            "rule": "characters that can open markup or tokenizer special markers are written as JSON \\uXXXX escapes; the escaped text decodes back to the identical JSON data",
            "escaped_sequences": escapes[:24],
            "dangerous_sequences_raw": seen_danger,
            "raw_change_count": int(sum(1 for a, b in zip(raw_json, escaped_json) if a != b)) if len(raw_json) == len(escaped_json) else None,
            "decodes_to_same_value": bool(decodes_same),
        },
    }


class ToolExchange:
    """Local, offline mock tool exchange over the loaded model and tokenizer."""

    def __init__(
        self,
        model: Any,
        tok: Any,
        vocab: VocabTable,
        *,
        tool: Mapping[str, Any],
        compiled: CompiledSchema,
        prompt: Mapping[str, Any],
        messages: list[dict[str, Any]],
        config: Mapping[str, Any],
        binding: Mapping[str, Any] | None = None,
        exchange_id: str | None = None,
    ):
        self.lock = threading.RLock()
        self.exchange_id = exchange_id or f"exchange-{uuid.uuid4().hex[:12]}"
        self.model = model
        self.tok = tok
        self.vocab = vocab
        self.V = int(vocab.V)
        self.tool_name = str(tool["name"])
        self.tool_description = str(tool.get("description") or "")
        self.tool_parameters = copy.deepcopy(tool["parameters"])
        self.compiled = compiled
        self.binding = copy.deepcopy(dict(binding or {}))
        self.prompt_spec = copy.deepcopy(dict(prompt))
        self.system_text = str(prompt.get("system") or _DEFAULT_TOOL_SYSTEM)
        self.user_text = str(prompt["user"])
        self.messages: list[dict[str, Any]] = copy.deepcopy(messages)
        self.stage = "collect_arguments"
        self.arguments: dict[str, Any] | None = None
        self.arguments_source: str | None = None
        self.arguments_text: str | None = None
        self.arguments_valid: bool | None = None
        self.arguments_error: dict[str, Any] | None = None
        self.result_text: str | None = None
        self.result_committed = False
        self.conflict: dict[str, Any] | None = None
        self.call_record: dict[str, Any] | None = None
        self.result_record: dict[str, Any] | None = None
        self.argument_engine_summary: dict[str, Any] | None = None
        self.followup_summary: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []
        self.event_seq = 0
        self.revision = 1
        self.undo_stack: list[dict[str, Any]] = []
        self.last_action: dict[str, Any] | None = None
        self.settings = copy.deepcopy(dict(config))
        self.engine: StructuredEngine | None = None
        self.engine_meta: dict[str, Any] | None = None
        self._last_engine_dead_marker: str | None = None
        self.initial_context = self._build_context_record(self.messages)
        self.context = copy.deepcopy(self.initial_context)
        self._add_event("info", "exchange_ready",
                        "local mock tool exchange initialized; arguments are constrained to the editable tool schema; no external tool is contacted",
                        details={"tool_name": self.tool_name, "context_tokens": self.context["token_count"]})
        self.engine, self.engine_meta = self._make_engine(self.initial_context["ids"], {"mode": "json_schema", "schema": self.tool_parameters}, max_tokens=int(self.settings["max_tokens"]))
        self.last_action = {"kind": "start", "revision": int(self.revision)}

    # -------------------------------------------------------------- utilities
    def _add_event(self, kind: str, code: str, message: str, *,
                   details: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self.event_seq += 1
        ev = {
            "seq": int(self.event_seq), "kind": str(kind), "code": str(code),
            "message": str(message), "at": time.time(),
            "details": copy.deepcopy(dict(details or {})),
            "undo_available": bool(self.undo_stack) or bool(self.engine and self.engine.undo_stack),
        }
        self.events.append(ev)
        if len(self.events) > MAX_EVENTS:
            self.events = self.events[-MAX_EVENTS:]
        return ev

    def _bump(self, action: Mapping[str, Any]) -> None:
        self.revision += 1
        self.last_action = {**copy.deepcopy(dict(action)), "revision": int(self.revision)}

    def _snapshot(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "tool_description": self.tool_description,
            "tool_parameters": copy.deepcopy(self.tool_parameters),
            "compiled": self.compiled,
            "messages": copy.deepcopy(self.messages),
            "stage": self.stage,
            "arguments": copy.deepcopy(self.arguments),
            "arguments_source": self.arguments_source,
            "arguments_text": self.arguments_text,
            "arguments_valid": self.arguments_valid,
            "arguments_error": copy.deepcopy(self.arguments_error),
            "result_text": self.result_text,
            "result_committed": bool(self.result_committed),
            "conflict": copy.deepcopy(self.conflict),
            "call_record": copy.deepcopy(self.call_record),
            "result_record": copy.deepcopy(self.result_record),
            "argument_engine_summary": copy.deepcopy(self.argument_engine_summary),
            "followup_summary": copy.deepcopy(self.followup_summary),
            "events": copy.deepcopy(self.events),
            "event_seq": int(self.event_seq),
            "initial_context": copy.deepcopy(self.initial_context),
            "context": copy.deepcopy(self.context),
            "engine": self.engine.export_checkpoint() if self.engine is not None else None,
            "engine_meta_binding": copy.deepcopy(self.engine_meta),
        }

    def _push_snapshot(self, snap: dict[str, Any]) -> None:
        self.undo_stack.append(snap)
        if len(self.undo_stack) > MAX_UNDO_HISTORY:
            self.undo_stack = self.undo_stack[-MAX_UNDO_HISTORY:]

    def _restore_engine(self, ckpt: Mapping[str, Any] | None, meta: Mapping[str, Any] | None) -> None:
        if ckpt is None or meta is None:
            self.engine = None
            self.engine_meta = None
            return
        self.engine = StructuredEngine.restore_from_checkpoint(
            self.model, self.tok, self.vocab,
            prompt=meta["prompt"], config=meta["config"], constraint=meta["constraint"],
            constraint_spec=meta["constraint_spec"], binding=meta["binding"],
            checkpoint=ckpt, engine_id=meta.get("engine_id"),
        )
        self.engine_meta = copy.deepcopy(dict(meta))

    def _restore_snapshot(self, snap: Mapping[str, Any]) -> None:
        self.tool_name = snap["tool_name"]
        self.tool_description = snap["tool_description"]
        self.tool_parameters = copy.deepcopy(snap["tool_parameters"])
        self.compiled = snap["compiled"]
        self.messages = copy.deepcopy(snap["messages"])
        self.stage = str(snap["stage"])
        self.arguments = copy.deepcopy(snap["arguments"])
        self.arguments_source = snap["arguments_source"]
        self.arguments_text = snap["arguments_text"]
        self.arguments_valid = snap["arguments_valid"]
        self.arguments_error = copy.deepcopy(snap["arguments_error"])
        self.result_text = snap["result_text"]
        self.result_committed = bool(snap["result_committed"])
        self.conflict = copy.deepcopy(snap["conflict"])
        self.call_record = copy.deepcopy(snap["call_record"])
        self.result_record = copy.deepcopy(snap["result_record"])
        self.argument_engine_summary = copy.deepcopy(snap["argument_engine_summary"])
        self.followup_summary = copy.deepcopy(snap["followup_summary"])
        self.events = copy.deepcopy(snap["events"])
        self.event_seq = int(snap["event_seq"])
        self.initial_context = copy.deepcopy(snap["initial_context"])
        self.context = copy.deepcopy(snap["context"])
        self._restore_engine(snap.get("engine"), snap.get("engine_meta_binding"))

    def _engine_config(self, *, max_tokens: int) -> dict[str, Any]:
        sampler_cfg, bias, sampler_summary = _parse_sampler_cfg(
            {"sampler": copy.deepcopy(self.settings.get("sampler") or {})}, V=self.V,
        )
        max_output_bytes = int(self.settings.get("max_output_bytes", DEFAULT_MAX_OUTPUT_BYTES))
        return {
            "max_tokens": int(max_tokens), "max_output_bytes": int(max_output_bytes),
            "mask_stage": str(self.settings.get("mask_stage", "pre_chain")),
            "sampler_cfg": sampler_cfg, "bias": bias, "sampler_summary": sampler_summary,
        }

    def _make_engine(self, prompt_ids: Sequence[int], constraint_spec: Mapping[str, Any], *,
                     max_tokens: int | None = None) -> tuple[StructuredEngine, dict[str, Any]]:
        mt = int(max_tokens if max_tokens is not None else self.settings["max_tokens"])
        cfg = self._engine_config(max_tokens=mt)
        max_output_bytes = int(cfg["max_output_bytes"])
        constraint = build_constraint(copy.deepcopy(dict(constraint_spec)), max_output_bytes=max_output_bytes)
        ids = [int(x) for x in prompt_ids]
        try:
            ptext = self.tok.decode(ids)
        except Exception:
            ptext = "".join(_tok_text(self.tok, i) for i in ids)
        prompt = {"source": "tool_context_ids", "ids": ids, "text": str(ptext), "chars": None}
        meta = {
            "prompt": copy.deepcopy(prompt), "config": copy.deepcopy(cfg),
            "constraint": constraint, "constraint_spec": copy.deepcopy(dict(constraint_spec)),
            "binding": copy.deepcopy(self.binding),
        }
        eng = StructuredEngine(
            self.model, self.tok, self.vocab,
            prompt=prompt, config=cfg, constraint=constraint,
            constraint_spec=meta["constraint_spec"], binding=self.binding,
        )
        meta["engine_id"] = eng.engine_id
        return eng, meta

    def _tokenize_rendered(self, messages: list[dict[str, Any]], *, tool_turn_from: int | None = None) -> dict[str, Any]:
        rendered = render_prompt_spec(self.tok, {"mode": "chat", "messages": messages})
        encoding = build_prompt_encoding(self.tok, rendered)
        special_ids = set(int(v) for v in (getattr(self.tok, "special", {}) or {}).values())
        tokens_out: list[dict[str, Any]] = []
        content_special: list[dict[str, Any]] = []
        template_special_ids: list[int] = []
        for raw_tok in encoding.get("tokens", []):
            tid = int(raw_tok["id"])
            piece = str(raw_tok.get("piece", ""))
            is_special = bool(raw_tok.get("special")) or tid in special_ids or piece in (getattr(self.tok, "special", {}) or {})
            template = bool(raw_tok.get("template"))
            row = {
                "index": int(raw_tok.get("index", len(tokens_out))),
                "id": tid, "piece": piece, "text": str(raw_tok.get("text", piece)),
                "special": bool(is_special), "special_source": raw_tok.get("special_source"),
                "template": bool(template), "source": raw_tok.get("source"),
                "message_index": raw_tok.get("message_index"),
                "rendered_span": copy.deepcopy(raw_tok.get("rendered_span")),
                "source_span": copy.deepcopy(raw_tok.get("source_span")),
                "offsets": copy.deepcopy(raw_tok.get("offsets")),
                "bytes_hex": (self.vocab.token_bytes(tid).hex() if self.vocab.token_bytes(tid) is not None
                              else (self.vocab.display_bytes[tid].hex() if tid < self.V else "")),
                "ambiguous": bool(raw_tok.get("ambiguous")),
                "ambiguous_reasons": list(raw_tok.get("ambiguous_reasons") or []),
            }
            tokens_out.append(row)
            if is_special:
                if template:
                    template_special_ids.append(tid)
                else:
                    content_special.append(row)
        ids = [int(x) for x in encoding.get("ids", [])]
        segments = [
            {
                "kind": seg.get("kind"), "text": str(seg.get("text", "")),
                "start": int(seg.get("start", 0)), "end": int(seg.get("end", 0)),
                "template": bool(seg.get("template")),
                "role": seg.get("role"), "message_index": seg.get("message_index"),
                "source": seg.get("source"),
            }
            for seg in rendered.get("segments", [])
        ]
        return {
            "mode": "chat",
            "messages": copy.deepcopy(messages),
            "rendered_text": str(rendered.get("rendered_text", "")),
            "segments": segments,
            "used_template": copy.deepcopy(rendered.get("used_template")),
            "template_spans": copy.deepcopy(rendered.get("template_spans") or []),
            "default_system_applied": bool(rendered.get("default_system_applied")),
            "template_kind": getattr(self.tok, "template_kind", None),
            "ids": ids,
            "token_count": len(ids),
            "tokens": tokens_out,
            "template_token_count": int(sum(1 for t in tokens_out if t["template"])),
            "content_token_count": int(sum(1 for t in tokens_out if not t["template"])),
            "content_special_tokens": content_special,
            "template_special_ids": sorted(set(template_special_ids)),
            "encoder": encoding.get("encoder"),
        }

    def _build_context_record(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        rec = self._tokenize_rendered(messages)
        rec["limit_tokens"] = MAX_TOOL_CONTEXT_TOKENS
        rec["over_budget"] = bool(len(rec["ids"]) > MAX_TOOL_CONTEXT_TOKENS)
        if rec["over_budget"]:
            rec["budget_error"] = {
                "reason": "context_token_budget", "tokens": len(rec["ids"]),
                "max_context_tokens": MAX_TOOL_CONTEXT_TOKENS,
            }
        return rec

    def _context_update_info(self, previous_ids: Sequence[int], new_record: Mapping[str, Any],
                             *, previous_text: str | None = None) -> dict[str, Any]:
        new_ids = [int(x) for x in new_record["ids"]]
        prev = [int(x) for x in previous_ids]
        common = 0
        for a, b in zip(prev, new_ids):
            if a != b:
                break
            common += 1
        appended_ids = new_ids[common:]
        tokens = list(new_record["tokens"])
        return {
            "previous_token_count": len(prev),
            "previous_context_ids": prev,
            "new_token_count": len(new_ids),
            "new_context_ids": new_ids,
            "common_prefix_tokens": int(common),
            "prefix_preserved": bool(common == len(prev)),
            "reused_prefix_tokens": int(common),
            "replaced_suffix_tokens": int(len(prev) - common),
            "appended_tokens": tokens[common:],
            "appended_token_count": int(len(appended_ids)),
            "previous_tail_tokens": tokens[:common][-8:],
            "next_context_text": str(new_record.get("rendered_text", "")),
            "next_context_ids": new_ids,
            "note": (
                "previous context ids are a prefix of the new template rendering; the cache/context can reuse the prefix and append"
                if common == len(prev) else
                f"{len(prev) - common} trailing token(s) of the previous rendering were replaced (for example a synthetic generation prompt); the common prefix of {common} token(s) is reported exactly"
            ),
        }

    def _encode_counterfactual(self, content: str) -> dict[str, Any]:
        """Encode an unescaped counterfactual snippet to show what injection would have done."""
        try:
            ids = [int(x) for x in self.tok.encode(content)]
        except Exception:
            ids = []
        special_map = getattr(self.tok, "special", {}) or {}
        special_ids = set(int(v) for v in special_map.values())
        special_rows = [{"id": int(i), "piece": self.vocab.token_row(int(i))["piece"] if 0 <= int(i) < self.V else str(i)}
                        for i in ids if int(i) in special_ids]
        return {"ids": ids, "special_tokens": special_rows, "special_count": len(special_rows)}

    # --------------------------------------------------------------- actions
    def sync_from_engine(self) -> None:
        if self.engine is None:
            return
        eng = self.engine
        if self.stage in ("collect_arguments", "arguments_ready"):
            if eng.status == "complete":
                decoded = eng._decoded()
                val = decoded.get("value")
                err = validate_instance(self.compiled, val) if decoded.get("complete") else {"path": "$", "reason": "incomplete_arguments", "message": "generated arguments do not form a complete JSON value"}
                if err is None and isinstance(val, dict):
                    if self.arguments_source != "user":
                        self.arguments = copy.deepcopy(val)
                        self.arguments_source = "model"
                        self.arguments_text = decoded.get("normalized_json")
                    self.arguments_valid = True
                    self.arguments_error = None
                    if self.stage == "collect_arguments":
                        self.stage = "arguments_ready"
                    self.argument_engine_summary = {
                        "engine_id": eng.engine_id, "revision": int(eng.revision),
                        "token_ids": list(eng.output_ids), "tokens": copy.deepcopy(eng.output_tokens),
                        "output_text": decoded.get("text_preview"),
                        "normalized_json": decoded.get("normalized_json"),
                        "stop": copy.deepcopy(eng.stop), "status": eng.status,
                    }
                else:
                    self.arguments_valid = False
                    self.arguments_error = err
            elif eng.status == "dead_end":
                if self.arguments_source != "user":
                    self.arguments_valid = False
                    self.arguments_error = {
                        "path": "$", "reason": "argument_generation_dead_end",
                        "message": (eng.dead_end or {}).get("message", "argument generation reached a dead end"),
                    }
                marker = f"{eng.engine_id}:{eng.revision}:dead_end"
                if getattr(self, "_last_engine_dead_marker", None) != marker:
                    self._last_engine_dead_marker = marker
                    de = eng.dead_end or {}
                    reason = str(de.get("reason") or "dead_end")
                    kind = "budget_exhausted" if reason == "budget_exhausted" else "dead_end"
                    self._add_event(kind, str(de.get("code") or "argument_generation_dead_end"),
                                    str(de.get("message") or "argument generation reached a dead end"),
                                    details={"engine_revision": int(eng.revision),
                                             "reason": reason,
                                             **(de.get("details") or {})})
            elif eng.status == "active":
                if self.arguments_source == "model" or self.stage == "arguments_ready":
                    self.arguments = None
                    self.arguments_source = None
                    self.arguments_text = None
                    self.arguments_valid = None
                    self.arguments_error = None
                    self.stage = "collect_arguments"
        elif self.stage == "followup":
            self.followup_summary = {
                "engine_id": eng.engine_id, "revision": int(eng.revision),
                "status": eng.status, "stop": copy.deepcopy(eng.stop),
                "dead_end": copy.deepcopy(eng.dead_end),
                "token_ids": list(eng.output_ids), "tokens": copy.deepcopy(eng.output_tokens),
                "output_text": eng._decoded().get("text_preview"),
            }

    def step_engine(self, manual_token: int | None = None) -> dict[str, Any]:
        with self.lock:
            if self.conflict is not None:
                raise StructuredError("tool_exchange_conflict", "resolve the tool exchange conflict or undo before stepping generation",
                                      status=409, details={"reason": "conflict_active", "conflict": copy.deepcopy(self.conflict),
                                                           "undo_available": bool(self.undo_stack)})
            if self.engine is None:
                raise _err("no_engine", "no active generation engine in this tool exchange; start, continue or reset",
                           status=409, reason="no_engine")
            if self.stage not in ("collect_arguments", "arguments_ready", "followup"):
                raise _err("stage_conflict", f"cannot step generation in stage {self.stage!r}",
                           status=409, reason="stage_conflict", stage=self.stage)
            result = self.engine.step(manual_token=manual_token)
            self.sync_from_engine()
            self._bump({"kind": "engine_step", "token_id": result.get("token_id"), "status": result.get("status")})
            return result

    def run_engine(self, max_steps: int = 128) -> dict[str, Any]:
        with self.lock:
            if self.conflict is not None:
                raise StructuredError("tool_exchange_conflict", "resolve the tool exchange conflict or undo before running generation",
                                      status=409, details={"reason": "conflict_active", "conflict": copy.deepcopy(self.conflict),
                                                           "undo_available": bool(self.undo_stack)})
            if self.engine is None:
                raise _err("no_engine", "no active generation engine in this tool exchange; start, continue or reset",
                           status=409, reason="no_engine")
            if self.stage not in ("collect_arguments", "arguments_ready", "followup"):
                raise _err("stage_conflict", f"cannot run generation in stage {self.stage!r}",
                           status=409, reason="stage_conflict", stage=self.stage)
            res = self.engine.run(max_steps=int(max_steps))
            self.sync_from_engine()
            self._bump({"kind": "engine_run", "status": res.get("status"), "steps_executed": res.get("steps_executed")})
            return res

    def define_tool(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            snapshot = self._snapshot()
            name = body.get("name", self.tool_name)
            desc = body.get("description", self.tool_description)
            params = body.get("parameters", self.tool_parameters)
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,47}", name):
                raise _err("invalid_tool", "tool name must start with a letter/underscore and use at most 48 identifier characters",
                           status=400, reason="invalid_tool_name", field="name")
            if not isinstance(desc, str) or len(desc) > MAX_TOOL_DESCRIPTION_CHARS:
                raise _err("invalid_tool", f"tool description must be a string of at most {MAX_TOOL_DESCRIPTION_CHARS} chars",
                           status=400, reason="invalid_tool_description", field="description")
            if not isinstance(params, Mapping):
                raise _err("invalid_tool", "tool parameters must be a JSON schema object",
                           status=400, reason="invalid_tool_parameters", field="parameters")
            compiled = compile_schema(copy.deepcopy(dict(params)))
            if compiled.node(compiled.root_id).kind != "object":
                raise _err("invalid_schema", "tool parameters schema root must be an object", status=400,
                           reason="root_not_object", path="$")
            old_stage = self.stage
            self.tool_name = name
            self.tool_description = desc
            self.tool_parameters = copy.deepcopy(dict(params))
            self.compiled = compiled
            conflict_info: dict[str, Any] | None = None
            if self.call_record is not None:
                conflict_info = {
                    "reason": "schema_changed_after_serialization",
                    "message": "editing the tool schema after a tool call was serialized makes the saved call stale; undo to restore the previous schema and call",
                    "stage_before": old_stage,
                }
            elif self.arguments is not None:
                err = validate_instance(self.compiled, self.arguments)
                if err is not None:
                    self.arguments_valid = False
                    self.arguments_error = err
                    conflict_info = {
                        "reason": "arguments_schema_conflict",
                        "message": "existing arguments no longer satisfy the edited schema",
                        "validation_error": copy.deepcopy(err),
                        "stage_before": old_stage,
                    }
                else:
                    self.arguments_valid = True
                    self.arguments_error = None
                    self._write_args_text()
            if conflict_info is not None:
                self.conflict = {"code": "schema_conflict", **copy.deepcopy(conflict_info)}
                self.stage = "conflict"
                self._push_snapshot(snapshot)
                self._add_event("conflict", "schema_conflict", str(conflict_info["message"]),
                                details=conflict_info)
                self._bump({"kind": "define_conflict", "reason": conflict_info["reason"]})
                return {"conflict": copy.deepcopy(self.conflict), "undo_available": True}
            self.conflict = None
            self.arguments_error = None
            if self.arguments is None and old_stage in ("collect_arguments", "arguments_ready") and self.call_record is None:
                # Recreate argument generation under the edited schema.
                self.engine, self.engine_meta = self._make_engine(
                    self.initial_context["ids"], {"mode": "json_schema", "schema": self.tool_parameters},
                    max_tokens=int(self.settings["max_tokens"]),
                )
                self.stage = "collect_arguments"
                self.arguments_source = None
                self.arguments_text = None
                self.arguments_valid = None
                self.context = copy.deepcopy(self.initial_context)
            self._push_snapshot(snapshot)
            self._add_event("info", "tool_defined",
                            "editable local mock tool schema updated; no external tool was called",
                            details={"tool_name": self.tool_name, "schema_node_count": len(self.compiled.nodes)})
            self._bump({"kind": "define_tool", "tool_name": self.tool_name})
            return {"conflict": None, "undo_available": True}

    def _write_args_text(self) -> None:
        if self.arguments is not None:
            self.arguments_text = json.dumps(self.arguments, ensure_ascii=True, separators=(",", ":"), allow_nan=False)

    def set_arguments(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.stage in ("awaiting_result", "context_ready", "followup") or self.call_record is not None:
                details = {
                    "reason": "arguments_locked_after_serialization",
                    "message": "arguments are already serialized into the tool call; undo the serialization or reset the exchange to edit them",
                    "stage": self.stage, "undo_available": bool(self.undo_stack),
                }
                self._add_event("conflict", "arguments_locked_after_serialization", details["message"], details=details)
                self._bump({"kind": "conflict", "reason": "arguments_locked_after_serialization"})
                raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
            raw = body.get("arguments")
            if raw is None:
                raise _err("invalid_request", "arguments is required (JSON object or JSON string)",
                           reason="missing_field", field="arguments")
            if isinstance(raw, str):
                try:
                    parsed = json.loads(raw)
                except Exception as exc:
                    details = {
                        "reason": "invalid_arguments_json",
                        "message": f"arguments string is not valid JSON: {exc}",
                        "undo_available": bool(self.undo_stack),
                    }
                    self._add_event("conflict", "invalid_arguments_json", details["message"], details=details)
                    self._bump({"kind": "conflict", "reason": "invalid_arguments_json"})
                    raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
            else:
                parsed = raw
            err = validate_instance(self.compiled, parsed)
            if err is not None:
                details = {
                    "reason": err.get("reason") or "arguments_schema_conflict",
                    "message": err.get("message") or "arguments do not satisfy the tool schema",
                    "validation_error": copy.deepcopy(err),
                    "undo_available": bool(self.undo_stack),
                }
                self._add_event("conflict", "arguments_schema_conflict", details["message"], details=details)
                self._bump({"kind": "conflict", "reason": "arguments_schema_conflict"})
                raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
            snapshot = self._snapshot()
            self._push_snapshot(snapshot)
            self.arguments = copy.deepcopy(parsed)
            self.arguments_source = "user"
            self._write_args_text()
            self.arguments_valid = True
            self.arguments_error = None
            self.conflict = None
            self.stage = "arguments_ready"
            self.engine = None
            self.engine_meta = None
            self._add_event("info", "arguments_set",
                            "arguments supplied by the user were validated against the local schema and never executed",
                            details={"source": "user", "validation": "passed"})
            self._bump({"kind": "set_arguments", "source": "user"})
            return {"updated": True, "undo_available": True}

    def preview_call_content(self) -> dict[str, Any]:
        if self.arguments is None:
            return {
                "available": False, "reason": "no_arguments",
                "message": "arguments are not available yet; generate them under the schema or enter valid arguments manually",
            }
        raw_obj = {"name": self.tool_name, "arguments": self.arguments}
        safe = _markup_safe_json(raw_obj, self.tok)
        content = f"<tool_call>{safe['escaped_json']}</tool_call>"
        raw_content = f"<tool_call>{safe['raw_json']}</tool_call>"
        return {
            "available": True, "format": "assistant content = <tool_call>{markup-escaped JSON {\"name\": tool, \"arguments\": args}}</tool_call>",
            "raw_object": copy.deepcopy(raw_obj), "safe": safe, "content": content,
            "counterfactual_unescaped": self._encode_counterfactual(raw_content),
        }

    def serialize_call(self) -> dict[str, Any]:
        with self.lock:
            if self.conflict is not None:
                details = {"reason": "conflict_active", "message": "resolve the active conflict or undo before serializing the tool call",
                           "conflict": copy.deepcopy(self.conflict), "undo_available": bool(self.undo_stack)}
                raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
            if self.stage != "arguments_ready":
                details = {"reason": "stage_conflict", "message": f"serialize_call requires arguments_ready stage (current stage: {self.stage})",
                           "stage": self.stage, "undo_available": bool(self.undo_stack)}
                self._add_event("conflict", "stage_conflict", details["message"], details=details)
                self._bump({"kind": "conflict", "reason": "stage_conflict"})
                raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
            if self.arguments is None:
                return {"serialized": False, "why": "no_arguments"}
            err = validate_instance(self.compiled, self.arguments)
            if err is not None:
                details = {"reason": "arguments_schema_conflict", "message": "arguments do not validate against the current tool schema",
                           "validation_error": err, "undo_available": bool(self.undo_stack)}
                self._add_event("conflict", "arguments_schema_conflict", details["message"], details=details)
                self._bump({"kind": "conflict", "reason": "arguments_schema_conflict"})
                raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
            preview = self.preview_call_content()
            safe = preview["safe"]
            raw_content = f"<tool_call>{safe['raw_json']}</tool_call>"
            content = preview["content"]
            counterfactual = self._encode_counterfactual(raw_content)
            assistant_msg = {"role": "assistant", "content": content}
            new_messages = copy.deepcopy(self.messages) + [assistant_msg]
            if len(new_messages) > MAX_TOOL_MESSAGES:
                details = {"reason": "message_budget", "messages": len(new_messages), "max_messages": MAX_TOOL_MESSAGES,
                           "undo_available": bool(self.undo_stack)}
                self._add_event("budget_exhausted", "message_budget",
                                "serializing the tool call would exceed the bounded message budget", details=details)
                self._bump({"kind": "budget_exhausted", "reason": "message_budget"})
                raise StructuredError("budget_exhausted", "message budget exhausted before serializing the tool call",
                                      status=409, details=details)
            new_context = self._build_context_record(new_messages)
            max_positions = _model_context_limit(self.model)
            if new_context["over_budget"] or (max_positions is not None and len(new_context["ids"]) >= max_positions):
                details = {
                    "reason": "context_token_budget" if new_context["over_budget"] else "context_limit",
                    "message": "serializing the tool call would exceed the bounded next-context budget",
                    "token_count": len(new_context["ids"]),
                    "max_context_tokens": MAX_TOOL_CONTEXT_TOKENS,
                    "model_context_limit": max_positions,
                    "undo_available": bool(self.undo_stack),
                }
                self._add_event("budget_exhausted", "context_token_budget",
                                "context token budget exhausted before serializing the tool call", details=details)
                self._bump({"kind": "budget_exhausted", "reason": "context_token_budget"})
                raise StructuredError("budget_exhausted", details["message"], status=409, details=details)
            if new_context["content_special_tokens"]:
                details = {
                    "reason": "template_injection",
                    "message": "content tokenization produced special token ids from message data; refusing to build the next context",
                    "content_special_tokens": copy.deepcopy(new_context["content_special_tokens"]),
                    "undo_available": bool(self.undo_stack),
                }
                self._add_event("conflict", "template_injection", details["message"], details=details)
                self._bump({"kind": "conflict", "reason": "template_injection"})
                raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
            snapshot = self._snapshot()
            prev_ids = list(self.context["ids"])
            prev_text = str(self.context.get("rendered_text", ""))
            engine_summary = copy.deepcopy(self.argument_engine_summary)
            if self.engine is not None:
                try:
                    engine_summary = engine_summary or {
                        "engine_id": self.engine.engine_id, "revision": int(self.engine.revision),
                        "token_ids": list(self.engine.output_ids), "tokens": copy.deepcopy(self.engine.output_tokens),
                        "output_text": self.engine._decoded().get("text_preview"),
                        "normalized_json": self.engine._decoded().get("normalized_json"),
                        "stop": copy.deepcopy(self.engine.stop), "status": self.engine.status,
                    }
                except Exception:
                    pass
            update_info = self._context_update_info(prev_ids, new_context)
            call_record = {
                "format": preview["format"],
                "tool_name": self.tool_name,
                "arguments": copy.deepcopy(self.arguments),
                "arguments_source": self.arguments_source,
                "arguments_text": self.arguments_text,
                "raw_object": preview["raw_object"],
                "markup_safe_json": safe,
                "assistant_content": content,
                "assistant_message": copy.deepcopy(assistant_msg),
                "model_argument_tokens": engine_summary,
                "counterfactual_unescaped_encoding": counterfactual,
                "serialization_trace": {
                    "step_1_object": "local dict {name: tool_name, arguments: validated arguments}; never executed",
                    "step_2_markup_safe_json": "json.dumps ensure_ascii=True then < > & (and tokenizer special strings) written as JSON \\uXXXX escapes",
                    "step_3_assistant_content": preview["format"],
                    "step_4_message": "assistant message appended to the local chat message list",
                    "step_5_template": "chat template rendered by the loaded tokenizer; segments tagged template/content",
                    "step_6_tokenize": "installed tokenizer encodes the rendered template; content special token ids are checked",
                },
                "template": {
                    "rendered_text": new_context["rendered_text"],
                    "segments": new_context["segments"],
                    "used_template": new_context["used_template"],
                    "template_kind": new_context["template_kind"],
                },
                "encoding": {
                    "ids": new_context["ids"], "token_count": new_context["token_count"],
                    "tokens": new_context["tokens"],
                    "content_token_count": new_context["content_token_count"],
                    "template_token_count": new_context["template_token_count"],
                    "content_special_tokens": new_context["content_special_tokens"],
                    "template_special_ids": new_context["template_special_ids"],
                },
                "context_update": update_info,
                "injected_markup_as_data": {
                    "safe_content_special_tokens": 0 if not new_context["content_special_tokens"] else len(new_context["content_special_tokens"]),
                    "counterfactual_unescaped_special_count": counterfactual["special_count"],
                    "escaped_markup_present": bool(safe["changed"]),
                    "decodes_to_same_value": bool(safe["escaping"]["decodes_to_same_value"]),
                    "executed": False,
                },
            }
            self._push_snapshot(snapshot)
            self.messages = new_messages
            self.context = new_context
            self.call_record = call_record
            self.argument_engine_summary = engine_summary
            self.stage = "awaiting_result"
            self.result_text = None
            self.result_committed = False
            self.result_record = None
            self.engine = None
            self.engine_meta = None
            self._add_event("info", "tool_call_serialized",
                            "tool call arguments were serialized into a template-safe assistant message and tokenized into the next context; nothing was executed",
                            details={"content_tokens": new_context["content_token_count"],
                                     "context_tokens": new_context["token_count"],
                                     "escaped_markup": bool(safe["changed"]),
                                     "content_special_tokens": len(new_context["content_special_tokens"])})
            self._bump({"kind": "serialize_call", "context_tokens": new_context["token_count"]})
            return {"serialized": True, "undo_available": True}

    def commit_result(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.conflict is not None:
                details = {"reason": "conflict_active", "message": "resolve the active conflict or undo before committing a tool result",
                           "conflict": copy.deepcopy(self.conflict), "undo_available": bool(self.undo_stack)}
                raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
            if self.stage not in ("awaiting_result", "context_ready"):
                details = {"reason": "stage_conflict",
                           "message": f"result commit requires awaiting_result or context_ready stage (current stage: {self.stage})",
                           "stage": self.stage, "undo_available": bool(self.undo_stack)}
                self._add_event("conflict", "stage_conflict", details["message"], details=details)
                self._bump({"kind": "conflict", "reason": "stage_conflict"})
                raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
            if "result" not in body:
                raise _err("invalid_request", "result is required (user-supplied deterministic string)",
                           reason="missing_field", field="result")
            raw_result = body.get("result")
            if not isinstance(raw_result, str):
                raise _err("invalid_request", "result must be a string (user-supplied deterministic data, never code executed)",
                           reason="invalid_result_type", field="result")
            if len(raw_result) > MAX_TOOL_RESULT_CHARS:
                details = {
                    "reason": "result_char_budget", "chars": len(raw_result),
                    "max_result_chars": MAX_TOOL_RESULT_CHARS,
                    "message": f"user-supplied tool result ({len(raw_result)} chars) exceeds the maximum {MAX_TOOL_RESULT_CHARS} chars",
                    "undo_available": bool(self.undo_stack),
                    "note": "the result was rejected before serialization; existing context is unchanged",
                }
                self._add_event("budget_exhausted", "result_char_budget",
                                "user-supplied tool result exceeds the bounded character budget", details=details)
                self._bump({"kind": "budget_exhausted", "reason": "result_char_budget"})
                raise StructuredError("budget_exhausted", details["message"], status=409, details=details)
            result_obj = {"tool": self.tool_name, "result": raw_result}
            safe = _markup_safe_json(result_obj, self.tok)
            content = safe["escaped_json"]
            raw_content = safe["raw_json"]
            counterfactual = self._encode_counterfactual(raw_content)
            editing = self.stage == "context_ready" and bool(self.result_committed)
            new_messages = copy.deepcopy(self.messages)
            if editing:
                if not new_messages or new_messages[-1].get("role") != "tool":
                    # Replace the last tool message if present, else conflict.
                    idx = next((i for i in range(len(new_messages) - 1, -1, -1) if new_messages[i].get("role") == "tool"), None)
                    if idx is None:
                        details = {"reason": "stage_conflict", "message": "no committed tool message to edit",
                                   "undo_available": bool(self.undo_stack)}
                        raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
                    new_messages[idx] = {"role": "tool", "content": content}
                else:
                    new_messages[-1] = {"role": "tool", "content": content}
            else:
                new_messages.append({"role": "tool", "content": content})
            if len(new_messages) > MAX_TOOL_MESSAGES:
                details = {"reason": "message_budget", "messages": len(new_messages),
                           "max_messages": MAX_TOOL_MESSAGES, "undo_available": bool(self.undo_stack),
                           "message": "committing the tool result would exceed the bounded message budget"}
                self._add_event("budget_exhausted", "message_budget",
                                "committing the tool result would exceed the bounded message budget", details=details)
                self._bump({"kind": "budget_exhausted", "reason": "message_budget"})
                raise StructuredError("budget_exhausted", details["message"], status=409, details=details)
            new_context = self._build_context_record(new_messages)
            max_positions = _model_context_limit(self.model)
            if new_context["over_budget"] or (max_positions is not None and len(new_context["ids"]) >= max_positions):
                details = {
                    "reason": "context_token_budget" if new_context["over_budget"] else "context_limit",
                    "message": "committing the tool result would exceed the bounded next-context budget",
                    "token_count": len(new_context["ids"]),
                    "max_context_tokens": MAX_TOOL_CONTEXT_TOKENS,
                    "model_context_limit": max_positions,
                    "undo_available": bool(self.undo_stack),
                    "note": "the result was rejected before serialization; existing context is unchanged",
                }
                self._add_event("budget_exhausted", "context_token_budget",
                                "context token budget exhausted before committing the tool result", details=details)
                self._bump({"kind": "budget_exhausted", "reason": "context_token_budget"})
                raise StructuredError("budget_exhausted", details["message"], status=409, details=details)
            if new_context["content_special_tokens"]:
                details = {
                    "reason": "template_injection",
                    "message": "tool result content tokenization produced special token ids; markup escaping failed",
                    "content_special_tokens": copy.deepcopy(new_context["content_special_tokens"]),
                    "undo_available": bool(self.undo_stack),
                }
                self._add_event("conflict", "template_injection", details["message"], details=details)
                self._bump({"kind": "conflict", "reason": "template_injection"})
                raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
            snapshot = self._snapshot()
            prev_ids = list(self.context["ids"])
            prev_text = str(self.context.get("rendered_text", ""))
            update_info = self._context_update_info(prev_ids, new_context)
            result_record = {
                "format": "tool message content = markup-escaped JSON {\"tool\": tool_name, \"result\": user-supplied string}",
                "tool_name": self.tool_name,
                "result": raw_result,
                "result_chars": len(raw_result),
                "result_source": "user_supplied_deterministic",
                "result_edited": bool(editing),
                "data_only": True,
                "executed": False,
                "external_tool_contacted": False,
                "markup_safe_json": safe,
                "tool_content": content,
                "tool_message": {"role": "tool", "content": content},
                "counterfactual_unescaped_encoding": counterfactual,
                "serialization_trace": {
                    "step_1_data": "user-supplied result string stored as data only; never evaluated or executed",
                    "step_2_markup_safe_json": "result wrapped in {\"tool\": name, \"result\": text}; < > & and tokenizer special strings escaped as JSON \\uXXXX",
                    "step_3_tool_message": "tool message appended (or last tool message replaced on edit)",
                    "step_4_template": "chat template rendered by loaded tokenizer; injected markup cannot become template delimiters or special token ids",
                    "step_5_tokenize": "installed tokenizer encodes the rendered template; content special token ids are checked",
                    "step_6_next_context": "result tokens follow the assistant tool call and end with the next assistant generation prompt",
                },
                "template": {
                    "rendered_text": new_context["rendered_text"],
                    "segments": new_context["segments"],
                    "used_template": new_context["used_template"],
                    "template_kind": new_context["template_kind"],
                },
                "encoding": {
                    "ids": new_context["ids"], "token_count": new_context["token_count"],
                    "tokens": new_context["tokens"],
                    "content_token_count": new_context["content_token_count"],
                    "template_token_count": new_context["template_token_count"],
                    "content_special_tokens": new_context["content_special_tokens"],
                    "template_special_ids": new_context["template_special_ids"],
                },
                "context_update": update_info,
                "injected_markup_as_data": {
                    "raw_contains_markup": bool(safe["changed"]),
                    "dangerous_sequences_raw": copy.deepcopy(safe["escaping"]["dangerous_sequences_raw"]),
                    "escaped_sequences": copy.deepcopy(safe["escaping"]["escaped_sequences"]),
                    "safe_content_special_tokens": 0 if not new_context["content_special_tokens"] else len(new_context["content_special_tokens"]),
                    "counterfactual_unescaped_special_count": counterfactual["special_count"],
                    "counterfactual_unescaped_special_tokens": counterfactual["special_tokens"],
                    "decodes_to_same_value": bool(safe["escaping"]["decodes_to_same_value"]),
                    "rendered_as_data": True,
                    "executed": False,
                },
            }
            self._push_snapshot(snapshot)
            self.messages = new_messages
            self.context = new_context
            self.result_text = raw_result
            self.result_committed = True
            self.result_record = result_record
            self.stage = "context_ready"
            self._add_event("info", "result_committed",
                            "user-supplied deterministic tool result was inserted as escaped JSON data into the template and tokenized into the next context; nothing was executed",
                            details={"result_chars": len(raw_result), "tokens": new_context["token_count"],
                                     "escaped_markup": bool(safe["changed"]),
                                     "content_special_tokens": len(new_context["content_special_tokens"]),
                                     "result_edited": bool(editing)})
            self._bump({"kind": "edit_result" if editing else "commit_result",
                        "result_chars": len(raw_result), "context_tokens": new_context["token_count"]})
            return {"committed": True, "edited": bool(editing), "undo_available": True}

    def continue_generation(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.conflict is not None:
                details = {"reason": "conflict_active", "message": "resolve the active conflict or undo before continuing generation",
                           "conflict": copy.deepcopy(self.conflict), "undo_available": bool(self.undo_stack)}
                raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
            if self.stage != "context_ready":
                details = {"reason": "stage_conflict",
                           "message": f"continue requires context_ready stage (current stage: {self.stage})",
                           "stage": self.stage, "undo_available": bool(self.undo_stack)}
                self._add_event("conflict", "stage_conflict", details["message"], details=details)
                self._bump({"kind": "conflict", "reason": "stage_conflict"})
                raise StructuredError("tool_exchange_conflict", details["message"], status=409, details=details)
            constraint_spec = body.get("constraint") if isinstance(body, Mapping) and "constraint" in body else {"mode": "none"}
            max_tokens = body.get("max_tokens", self.settings.get("max_tokens", DEFAULT_MAX_TOKENS)) if isinstance(body, Mapping) else self.settings.get("max_tokens", DEFAULT_MAX_TOKENS)
            if isinstance(max_tokens, bool) or not _is_int(max_tokens) or not (1 <= int(max_tokens) <= MAX_TOKENS):
                raise _err("invalid_request", f"max_tokens must be an integer in [1, {MAX_TOKENS}]",
                           reason="out_of_range", field="max_tokens")
            try:
                constraint = build_constraint(constraint_spec, max_output_bytes=int(self.settings.get("max_output_bytes", DEFAULT_MAX_OUTPUT_BYTES)))
            except StructuredError:
                raise
            snapshot = self._snapshot()
            ids = list(self.context["ids"])
            if len(ids) >= MAX_TOOL_CONTEXT_TOKENS:
                details = {"reason": "context_token_budget", "tokens": len(ids),
                           "max_context_tokens": MAX_TOOL_CONTEXT_TOKENS, "undo_available": bool(self.undo_stack),
                           "message": "next context is already at the bounded token budget"}
                self._add_event("budget_exhausted", "context_token_budget",
                                "next context is already at the bounded token budget", details=details)
                self._bump({"kind": "budget_exhausted", "reason": "context_token_budget"})
                raise StructuredError("budget_exhausted", details["message"], status=409, details=details)
            eng, meta = self._make_engine(ids, copy.deepcopy(constraint_spec if isinstance(constraint_spec, Mapping) else {"mode": str(constraint_spec)}), max_tokens=int(max_tokens))
            self._push_snapshot(snapshot)
            self.engine = eng
            self.engine_meta = meta
            self.stage = "followup"
            self.followup_summary = None
            self._add_event("info", "followup_started",
                            "next-context generation engine created from the serialized tool call and result context; nothing external is contacted",
                            details={"context_tokens": len(ids), "constraint_mode": constraint.mode if constraint else "none"})
            self._bump({"kind": "continue", "context_tokens": len(ids)})
            return {"started": True, "undo_available": True}

    def undo(self) -> dict[str, Any]:
        with self.lock:
            if self.engine is not None and self.stage in ("collect_arguments", "arguments_ready", "followup") and self.engine.undo_stack:
                res = self.engine.undo()
                self.sync_from_engine()
                self._bump({"kind": "engine_undo", "revision": int(self.engine.revision)})
                return {
                    "undone": bool(res.get("undone")), "scope": "generation_engine",
                    "undo_available": bool(self.engine.undo_stack) or bool(self.undo_stack),
                    "revision": int(self.revision), "engine_undo": res, "stage": self.stage,
                    "message": "undid the last generation step in the active tool generation engine",
                }
            if not self.undo_stack:
                self.last_action = {"kind": "undo_noop", "revision": int(self.revision)}
                return {"undone": False, "undo_available": False, "revision": int(self.revision),
                        "message": "no committed tool exchange action is available to undo"}
            snap = self.undo_stack.pop()
            self._restore_snapshot(snap)
            self._bump({"kind": "undo", "restored_stage": self.stage})
            return {
                "undone": True, "scope": "tool_exchange",
                "undo_available": bool(self.undo_stack) or bool(self.engine and self.engine.undo_stack),
                "revision": int(self.revision), "stage": self.stage,
                "message": "restored the previous tool exchange schema/arguments/context/result state",
            }

    def public_state(self) -> dict[str, Any]:
        with self.lock:
            return {
                "exchange_id": self.exchange_id,
                "binding": copy.deepcopy(self.binding),
                "revision": int(self.revision),
                "stage": self.stage,
                "conflict": copy.deepcopy(self.conflict),
                "tool": {
                    "name": self.tool_name,
                    "description": self.tool_description,
                    "parameters": copy.deepcopy(self.tool_parameters),
                    "schema": self.compiled.summary(),
                    "editable": True,
                    "execution": "none: local mock only; user-supplied result is data",
                },
                "prompt": {
                    "system": self.system_text,
                    "user": self.user_text,
                    "source_messages": copy.deepcopy(self.initial_context["messages"]),
                },
                "messages": copy.deepcopy(self.messages),
                "arguments": copy.deepcopy(self.arguments),
                "arguments_text": self.arguments_text,
                "arguments_source": self.arguments_source,
                "arguments_valid": self.arguments_valid,
                "arguments_error": copy.deepcopy(self.arguments_error),
                "result_text": self.result_text,
                "result_committed": bool(self.result_committed),
                "call_record": copy.deepcopy(self.call_record),
                "result_record": copy.deepcopy(self.result_record),
                "argument_engine_summary": copy.deepcopy(self.argument_engine_summary),
                "followup_summary": copy.deepcopy(self.followup_summary),
                "initial_context": copy.deepcopy(self.initial_context),
                "context": copy.deepcopy(self.context),
                "engine": self.engine.public_state() if self.engine is not None else None,
                "events": copy.deepcopy(self.events),
                "undo": {
                    "available": bool(self.undo_stack) or bool(self.engine and self.engine.undo_stack),
                    "exchange_actions": len(self.undo_stack),
                    "engine_steps": len(self.engine.undo_stack) if self.engine is not None else 0,
                    "max_history": MAX_UNDO_HISTORY,
                    "note": "undo first reverts token steps in an active argument/follow-up engine, then reverts exchange actions (schema edit, manual arguments, call serialization, result commit, continue)",
                },
                "last_action": copy.deepcopy(self.last_action),
                "settings": copy.deepcopy(self.settings),
                "limits": {
                    "max_tool_result_chars": MAX_TOOL_RESULT_CHARS,
                    "max_context_tokens": MAX_TOOL_CONTEXT_TOKENS,
                    "max_messages": MAX_TOOL_MESSAGES,
                    "max_undo_history": MAX_UNDO_HISTORY,
                },
                "labels": {
                    "data_only": LABELS["data_only"],
                    "authoritative": LABELS["authoritative"],
                    "derived": LABELS["derived"],
                },
            }


# =================================================================== definitions
def definitions_payload() -> dict[str, Any]:
    return {
        "ok": True,
        "schema": STRUCTURED_SCHEMA,
        "version": STRUCTURED_VERSION,
        "definitions": {
            "literal_choices": {
                "grammar": "exactly one UTF-8 byte string from a bounded list of 1..16 non-empty literal choices (max 128 chars each, 512 total bytes, longest must fit max_output_bytes)",
                "states": "byte trie nodes; a node is accepting iff its prefix equals a complete choice; allowed bytes are the trie children of the current node",
                "token_boundaries": "token pieces may begin or end anywhere in a choice, including inside a multi-byte UTF-8 code point; a token is allowed iff every byte follows trie edges",
                "utf8": "prefixes are exact UTF-8 bytes; a non-ASCII choice split across tokens keeps only matching continuation bytes allowed; EOS is allowed only at complete choices",
            },
            "json_schema_subset": {
                "supported_keywords": [
                    "type (object, array, string, integer, number, boolean, null)",
                    "enum and const (primitive scalar values only, matched by JSON value)",
                    "properties, required, additionalProperties=false (closed objects; properties may appear in any order, no duplicates)",
                    "items, minItems, maxItems for arrays",
                    "minLength, maxLength for strings (Unicode code points, counted after JSON escape decoding)",
                    "minimum, maximum, exclusiveMinimum, exclusiveMaximum for integer/number",
                    "description, title (metadata only; ignored by the grammar)",
                ],
                "defaults_and_bounds": {
                    "max_schema_json_chars": MAX_SCHEMA_JSON_CHARS,
                    "max_schema_depth": MAX_SCHEMA_DEPTH,
                    "max_schema_nodes": MAX_SCHEMA_NODES,
                    "max_object_properties": MAX_OBJECT_PROPERTIES,
                    "max_array_items": MAX_ARRAY_ITEMS,
                    "default_array_max_items": DEFAULT_MAX_ITEMS,
                    "max_string_length": MAX_STRING_LENGTH,
                    "default_string_max_length": DEFAULT_MAX_STRING_LENGTH,
                    "max_number_chars": MAX_NUMBER_CHARS,
                    "string_length_unit": "Unicode code points after decoding JSON escapes and surrogate pairs",
                    "integer_syntax": "JSON integer syntax only (no fraction or exponent); numeric bounds and enum are enforced",
                    "number_syntax": "JSON number syntax optional fraction/exponent; finite float bounds and enum enforced",
                },
                "unsupported_keywords": list(PROHIBITED_SCHEMA_KEYWORDS),
                "unsupported_explanation": "References, unions/intersections/negation, conditionals, regex patterns, uniqueItems/multipleOf, open objects (additionalProperties=true or schema) and unbounded strings/arrays/numbers are rejected with invalid_schema and a field path. Compact JSON only: insignificant whitespace outside strings is not permitted.",
                "json_strings": {
                    "raw_utf8": "strict UTF-8 scalar values only (no overlong sequences, surrogates or values above U+10FFFF); control bytes below 0x20 must be escaped",
                    "escapes": "\\\" \\\\ \\/ \\b \\f \\n \\r \\t \\uXXXX with surrogate-pair handling for non-BMP characters",
                    "target_matching": "enum/const strings and property keys match decoded characters; both raw UTF-8 and escaped forms (including surrogate pairs) are constrained byte-by-byte to the target",
                    "normalization": "decoded escapes are normalized by json.loads when the value completes; normalized_json is the compact ASCII JSON re-serialization",
                },
                "state_machine": "bounded parser state = container stack (object/array frames with seen property mask/count), expectation, active string/number/literal state and consumed byte budget; finite because all strings, arrays, numbers, schema depth and output bytes are bounded",
            },
            "finite_state_and_budget": {
                "max_output_bytes": f"configurable {MIN_OUTPUT_BYTES}..{MAX_OUTPUT_BYTES} (default {DEFAULT_MAX_OUTPUT_BYTES}); every byte transition consumes one unit and transitions past the budget fail with budget_exhausted",
                "accepting": "only a complete literal choice or a complete schema-valid JSON value is accepting; a root number counts as accepting only when its current text is a complete in-bounds number",
                "dead_end": "a parser state with zero allowed token continuations (or zero output budget) is reported as dead_end/budget_exhausted without a token commit; a token leading to it is still committed and can be undone",
                "validation": "schema compilation validates keyword types, ranges, conflicts, enum/const bounds, required subset and finite bounds before any model call",
            },
            "partial_utf8": {
                "rule": "outside strings only ASCII JSON syntax is valid; inside free strings allowed continuation bytes are 0x80..0xBF restricted by strict UTF-8 scalar ranges; inside enum/const/key strings only the exact next UTF-8 bytes and matching \\uXXXX escape digits of allowed targets survive",
                "token_split": "a token may end in the middle of a multi-byte UTF-8 sequence; the parser state reports pending continuation bytes and masks every token whose bytes cannot legally continue; EOS stays masked until a complete accepting value",
                "decoding": "raw output bytes are previewed with UTF-8 replacement while partial; normalized decoding happens only on complete bytes",
            },
            "token_mask": {
                "trie": "vocab tokens are indexed by exact piece bytes (GPT-2 byte-to-unicode reversal, special/default fallback marked); mask simulation walks the token-byte trie from the current parser state and prunes failed byte transitions",
                "ordinary_tokens": "allowed iff all token bytes transition legally (or the token is a valid accepting-state stop token); a token may span arbitrary syntax boundaries such as quote+colon or closing brace+quote",
                "special_tokens": "non-stop special tokens are always masked; stop/EOS tokens are masked until the parser accepting state",
                "report": "allowed_bits_b64 is a complete little-endian bitmask over token ids 0..V-1 with sha256; top allowed/masked rows are previews linked to model probabilities",
            },
            "stop_policy": {
                "rule": "structured EOS uses actual tokenizer stop ids: eos_id plus token id 0 only when 0 is the tokenizer eos_id or tokenizer metadata marks token 0 special; an ordinary token id 0 is decoded by its bytes like any other token",
                "accepting_only": "stop/EOS tokens are masked in every non-accepting state; a manual early EOS attempt is rejected as a constraint conflict without mutating state, and automatic draws can never select it",
                "legacy": "v1 runner.evaluate_stop_decision default behavior is unchanged; strict_tokenizer_eos=True is used by structured decoding and ticket 52 speculative stopping",
            },
            "sampler_order": {
                "stages": list(STAGES),
                "pre_chain": "apply mask as -inf logits before raw softmax and the configured stage order; filters/penalties/temperature operate only on allowed tokens; all-filtered fallback restores already-masked raw logits so disallowed tokens cannot reappear",
                "post_chain": "run the configured sampler stage order on raw logits, then intersect the final distribution with the allowed mask and divide by surviving mass; if filters removed every allowed token, auto-draw refuses as dead_end sampler_no_allowed_survivors",
                "renormalization": "reported per preview: raw_allowed_mass before masking, surviving mass after sampler stages, factor 1/mass and final normalized entropy; preview runs on a cloned RNG and never consumes live randomness",
                "manual": "manual picks validate mask membership, consume no RNG and do not run adaptive mu updates; prohibited: ignore_eos=true and non-empty text stop_strings",
            },
            "tool_exchange": {
                "offline_mock": "a local mock tool exchange with editable name/description/parameters schema, editable arguments (model-generated under the parameters schema or user-entered JSON) and a user-supplied deterministic string result",
                "no_execution": "arguments and results are data only; no model-generated code, parser or command is executed and no external tool or network is contacted",
                "serialization": "assistant content = <tool_call>{compact JSON {name, arguments}}</tool_call>; tool content = compact JSON {tool, result}; each message is rendered through the loaded chat template and tokenized by the installed tokenizer; segments/tokens show template vs content provenance",
                "injected_markup": "characters < > & (and any tokenizer special-token strings) inside JSON data are written as JSON \\uXXXX escapes, keeping the JSON value identical while preventing template delimiters or special token ids from appearing; content tokenization is checked to contain zero special ids and a counterfactual unescaped encoding is shown",
                "next_context": "each serialization records previous/new context ids, reused common prefix, replaced trailing tokens and appended tokens ending in the next assistant generation prompt; follow-up generation can use that context",
                "conflicts_and_budgets": "schema/argument mismatches, stage violations, stale schema changes, result/message/context-token budgets and argument-generation dead ends/budget exhaustion are reported explicitly without silent mutation; undo restores previous committed state",
            },
            "undo": {
                "scope": "engine undo pops the last committed decision and restores parser state, output bytes/tokens, KV cache prefix, stored logits, sampler RNG/mu, history and diagnostics; tool exchange undo reverts active engine token steps first, then schema/arguments/call/result/continue snapshots",
                "budget_exhaustion": "token, output-byte, result-character, message and context-token budgets are bounded and checked before mutation or reported as dead_end with undo available",
            },
            "labels": copy.deepcopy(LABELS),
        },
        "limits": {
            "max_prompt_tokens": MAX_PROMPT_TOKENS, "max_prompt_chars": MAX_PROMPT_CHARS,
            "max_literal_choices": MAX_LITERAL_CHOICES, "max_literal_chars": MAX_LITERAL_CHARS,
            "max_literal_total_bytes": MAX_LITERAL_TOTAL_BYTES,
            "max_schema_json_chars": MAX_SCHEMA_JSON_CHARS, "max_schema_depth": MAX_SCHEMA_DEPTH,
            "max_object_properties": MAX_OBJECT_PROPERTIES, "max_array_items": MAX_ARRAY_ITEMS,
            "max_string_length": MAX_STRING_LENGTH, "max_number_chars": MAX_NUMBER_CHARS,
            "min_output_bytes": MIN_OUTPUT_BYTES, "max_output_bytes": MAX_OUTPUT_BYTES,
            "default_output_bytes": DEFAULT_MAX_OUTPUT_BYTES,
            "max_tokens": MAX_TOKENS, "default_max_tokens": DEFAULT_MAX_TOKENS,
            "max_tool_name_chars": MAX_TOOL_NAME_CHARS,
            "max_tool_description_chars": MAX_TOOL_DESCRIPTION_CHARS,
            "max_tool_result_chars": MAX_TOOL_RESULT_CHARS,
            "max_tool_context_tokens": MAX_TOOL_CONTEXT_TOKENS,
            "max_tool_messages": MAX_TOOL_MESSAGES,
            "max_undo_history": MAX_UNDO_HISTORY,
            "max_step_history": MAX_STEP_HISTORY,
        },
        "labels": copy.deepcopy(LABELS),
    }


# ===================================================================== manager
class StructuredManager:
    """Workspace-scoped constrained decoding and mock tool exchange state."""

    def __init__(self, ws: Any):
        self.ws = ws
        self.lock = threading.RLock()
        self.bind_runtime: Any = None
        self.model_revision: int | None = None
        self.model_id: str | None = None
        self.model_version: int | None = None
        self.weights_fp: str | None = None
        self.tok_fp: str | None = None
        self.tokenizer_sha: str | None = None
        self.vocab: VocabTable | None = None
        self.engine: StructuredEngine | None = None
        self.exchange: ToolExchange | None = None
        self.last_spec: dict[str, Any] | None = None
        self.last_constrained_summary: dict[str, Any] | None = None
        self.last_comparison: dict[str, Any] | None = None
        self.last_discarded: dict[str, Any] | None = None

    # --------------------------------------------------------------- binding
    def _target_signature(self, ws: Any) -> dict[str, Any] | None:
        rt = getattr(ws, "runtime", None)
        if rt is None or getattr(rt, "model_state", "unloaded") != "loaded":
            return None
        model = getattr(rt, "model", None)
        tok = getattr(rt, "tok", None)
        if model is None or tok is None:
            return None
        try:
            info = getattr(rt, "model_info", {}) or {}
            tok_sha = ((info.get("tokenizer") or {}).get("sha256") if isinstance(info.get("tokenizer"), Mapping) else None)
            return {
                "runtime": rt, "model_revision": int(getattr(rt, "model_revision", 0) or 0),
                "model_id": getattr(rt, "model_id", None),
                "model_version": int(getattr(model, "version", 0) or 0),
                "weights_fp": _model_fingerprint(model),
                "tok_fp": _tokenizer_fingerprint(tok),
                "tokenizer_sha": tok_sha,
                "model": model, "tok": tok,
            }
        except Exception:
            return None

    def _release_objects(self) -> None:
        self.engine = None
        self.exchange = None
        self.vocab = None
        self.last_spec = None
        self.last_constrained_summary = None

    def bind(self, ws: Any) -> bool:
        with self.lock:
            sig = self._target_signature(ws)
            if sig is None:
                changed = any(x is not None for x in (self.engine, self.exchange, self.bind_runtime, self.model_revision))
                if changed:
                    self.last_discarded = {
                        "reason": "model_unloaded", "at": time.time(),
                        "engine_discarded": self.engine is not None,
                        "exchange_discarded": self.exchange is not None,
                        "previous_model_revision": self.model_revision,
                        "previous_model_id": self.model_id,
                    }
                self._release_objects()
                self.bind_runtime = None
                self.model_revision = None
                self.model_id = None
                self.model_version = None
                self.weights_fp = None
                self.tok_fp = None
                self.tokenizer_sha = None
                return False
            same = (
                self.bind_runtime is sig["runtime"]
                and self.model_revision == sig["model_revision"]
                and self.model_id == sig["model_id"]
                and self.model_version == sig["model_version"]
                and self.weights_fp == sig["weights_fp"]
                and self.tok_fp == sig["tok_fp"]
            )
            if not same:
                if self.engine is not None or self.exchange is not None:
                    self.last_discarded = {
                        "reason": "target_revision_or_weights_changed", "at": time.time(),
                        "engine_discarded": self.engine is not None,
                        "exchange_discarded": self.exchange is not None,
                        "previous_model_revision": self.model_revision,
                        "previous_model_id": self.model_id,
                        "previous_model_version": self.model_version,
                        "current_model_revision": sig["model_revision"],
                        "current_model_id": sig["model_id"],
                        "current_model_version": sig["model_version"],
                        "note": "constrained engine, tool exchange and cached tokenizer trie were released; results bind to the current revision",
                    }
                self._release_objects()
                self.bind_runtime = sig["runtime"]
                self.model_revision = sig["model_revision"]
                self.model_id = sig["model_id"]
                self.model_version = sig["model_version"]
                self.weights_fp = sig["weights_fp"]
                self.tok_fp = sig["tok_fp"]
                self.tokenizer_sha = sig["tokenizer_sha"]
            return True

    def release_workspace(self, reason: str = "workspace_closed") -> None:
        with self.lock:
            self._release_objects()
            self.bind_runtime = None
            self.model_revision = None
            self.last_discarded = {
                "reason": str(reason), "at": time.time(),
                "engine_discarded": True, "exchange_discarded": True,
                "note": "workspace runtime released volatile constrained-decoding engine, exchange state and tokenizer trie",
            }

    def _require_loaded(self, ws: Any) -> tuple[Any, Any]:
        rt = getattr(ws, "runtime", None)
        if rt is None or getattr(rt, "model_state", "unloaded") != "loaded" or getattr(rt, "model", None) is None:
            raise _err("model_unloaded", "load a compatible local model first", status=409, reason="model_unloaded")
        return rt.model, rt.tok

    def _vocab_for(self, ws: Any, tok: Any, model: Any) -> VocabTable:
        if self.vocab is not None and self.vocab.V == int(getattr(model, "V", 0) or 0):
            return self.vocab
        V = _validate_model_tokenizer(model, tok)
        self.vocab = VocabTable(tok, V)
        return self.vocab

    def _binding(self, ws: Any, model: Any) -> dict[str, Any]:
        return {
            "workspace_id": getattr(ws, "id", None),
            "model_revision": int(getattr(getattr(ws, "runtime", None), "model_revision", 0) or 0),
            "model_id": getattr(getattr(ws, "runtime", None), "model_id", None),
            "model_version": int(getattr(model, "version", 0) or 0),
            "weights_fingerprint": self.weights_fp,
            "tokenizer_fingerprint": self.tok_fp,
            "tokenizer_sha256": self.tokenizer_sha,
        }

    def _target_summary(self, ws: Any, vocab: VocabTable) -> dict[str, Any]:
        model, tok = self._require_loaded(ws)
        rt = ws.runtime
        info = getattr(rt, "model_info", {}) or {}
        return {
            "model_id": getattr(rt, "model_id", None),
            "model_revision": int(getattr(rt, "model_revision", 0) or 0),
            "model_version": int(getattr(model, "version", 0) or 0),
            "family": getattr(model, "family", None),
            "model_class": type(model).__name__,
            "vocab_size": int(vocab.V),
            "context_limit": _model_context_limit(model),
            "tokenizer_fingerprint": self.tok_fp,
            "tokenizer": {
                "sha256": ((info.get("tokenizer") or {}).get("sha256") if isinstance(info.get("tokenizer"), Mapping) else None),
                "size": int(getattr(tok, "size", 0) or 0),
                "eos_id": int(getattr(tok, "eos_id", -1) if getattr(tok, "eos_id", None) is not None else -1),
                "special": copy.deepcopy(getattr(tok, "special", {}) or {}),
                "template_kind": getattr(tok, "template_kind", None),
                "template": copy.deepcopy(getattr(tok, "template", {}) or {}),
            },
            "weights_fingerprint": self.weights_fp,
            "vocab": vocab.first_byte_mask(),
        }

    # ------------------------------------------------------------- main engine
    def _parse_engine_start(self, body: Mapping[str, Any], model: Any, tok: Any, V: int) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
        allowed = set(_SAMPLER_FIELDS) | set(_SAMPLER_TOP_FIELDS)
        unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
        if unknown:
            raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}",
                       reason="unknown_field", fields=unknown)
        max_tokens = body.get("max_tokens", DEFAULT_MAX_TOKENS)
        if isinstance(max_tokens, bool) or not _is_int(max_tokens) or not (1 <= int(max_tokens) <= MAX_TOKENS):
            raise _err("invalid_request", f"max_tokens must be an integer in [1, {MAX_TOKENS}]",
                       reason="out_of_range", field="max_tokens")
        max_output_bytes = body.get("max_output_bytes", DEFAULT_MAX_OUTPUT_BYTES)
        if isinstance(max_output_bytes, bool) or not _is_int(max_output_bytes) or not (MIN_OUTPUT_BYTES <= int(max_output_bytes) <= MAX_OUTPUT_BYTES):
            raise _err("invalid_request", f"max_output_bytes must be an integer in [{MIN_OUTPUT_BYTES}, {MAX_OUTPUT_BYTES}]",
                       reason="out_of_range", field="max_output_bytes")
        mask_stage = str(body.get("mask_stage", "pre_chain")).strip().lower()
        if mask_stage not in ("pre_chain", "post_chain"):
            raise _err("invalid_request", "mask_stage must be 'pre_chain' or 'post_chain'",
                       reason="invalid_mask_stage", field="mask_stage")
        sampler_cfg, bias, sampler_summary = _parse_sampler_cfg(body, V=V)
        prompt = _parse_prompt(body, tok, V)
        raw_constraint = body.get("constraint")
        if raw_constraint is None:
            constraint_spec: dict[str, Any] = {"mode": "none"}
        elif isinstance(raw_constraint, str):
            constraint_spec = {"mode": raw_constraint}
        elif isinstance(raw_constraint, Mapping):
            constraint_spec = copy.deepcopy(dict(raw_constraint))
        else:
            raise _err("invalid_constraint", "constraint must be an object or mode string",
                       reason="invalid_constraint", field="constraint")
        constraint = build_constraint(constraint_spec, max_output_bytes=int(max_output_bytes))
        if constraint is not None and constraint.mode == "json_schema":
            constraint_spec = {"mode": "json_schema", "schema": copy.deepcopy(constraint.schema.source)}
        elif constraint is not None and constraint.mode == "literal":
            constraint_spec = {"mode": "literal", "choices": list(constraint.choices)}
        else:
            constraint_spec = {"mode": "none"}
        config = {
            "max_tokens": int(max_tokens), "max_output_bytes": int(max_output_bytes),
            "mask_stage": mask_stage, "sampler_cfg": sampler_cfg, "bias": bias,
            "sampler_summary": sampler_summary,
        }
        return {
            "prompt": prompt, "config": config, "constraint": constraint,
            "constraint_spec": constraint_spec, "prompt_tokens": len(prompt["ids"]),
        }

    def start(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                model, tok = self._require_loaded(ws)
                vocab = self._vocab_for(ws, tok, model)
                parsed = self._parse_engine_start(body, model, tok, vocab.V)
                binding = self._binding(ws, model)
                engine = StructuredEngine(
                    model, tok, vocab,
                    prompt=parsed["prompt"], config=parsed["config"],
                    constraint=parsed["constraint"], constraint_spec=parsed["constraint_spec"],
                    binding=binding,
                )
                self.engine = engine
                self.last_spec = {
                    "prompt": copy.deepcopy(parsed["prompt"]),
                    "config": copy.deepcopy(parsed["config"]),
                    "constraint_spec": copy.deepcopy(parsed["constraint_spec"]),
                    "binding": copy.deepcopy(binding),
                }
                if parsed["constraint"] is not None:
                    self.last_constrained_summary = None
                self.last_comparison = None
                self.last_discarded = None
                return engine.public_state()

    def _require_engine(self) -> StructuredEngine:
        if self.engine is None:
            raise _err("no_engine", "start a constrained decoding run first", status=409, reason="no_engine")
        return self.engine

    def _manual_token_from_body(self, body: Any) -> int | None:
        if body is None:
            return None
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
        has_a = "token_id" in body and body.get("token_id") is not None
        has_b = "manual_token_id" in body and body.get("manual_token_id") is not None
        if has_a and has_b:
            raise _err("invalid_request", "provide only one of token_id or manual_token_id", reason="ambiguous_token")
        raw = body.get("token_id") if has_a else (body.get("manual_token_id") if has_b else None)
        if raw is None:
            return None
        if isinstance(raw, bool) or not _is_int(raw):
            raise _err("invalid_request", "token_id must be an integer", reason="invalid_token_id", field="token_id")
        return int(raw)

    def step(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                eng = self._require_engine()
                manual = self._manual_token_from_body(body)
                res = eng.step(manual_token=manual)
                st = eng.public_state()
                st["step_result"] = copy.deepcopy(res)
                return st

    def run(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = body if isinstance(body, Mapping) else {}
        max_steps = body.get("max_steps", 256)
        if isinstance(max_steps, bool) or not _is_int(max_steps) or not (1 <= int(max_steps) <= 256):
            raise _err("invalid_request", "max_steps must be an integer in [1, 256]", reason="out_of_range", field="max_steps")
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                eng = self._require_engine()
                res = eng.run(max_steps=int(max_steps))
                st = eng.public_state()
                st["run"] = copy.deepcopy(res)
                return st

    def undo(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                eng = self._require_engine()
                res = eng.undo()
                st = eng.public_state()
                st["undo_result"] = copy.deepcopy(res)
                return st

    def reset(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                was = self.engine is not None
                if self.engine is not None:
                    if self.engine.constraint is not None:
                        self.last_constrained_summary = _summarize_engine_state(self.engine.public_state())
                        if self.last_spec is None:
                            self.last_spec = {
                                "prompt": copy.deepcopy(self.engine.prompt),
                                "config": copy.deepcopy(self.engine.config),
                                "constraint_spec": copy.deepcopy(self.engine.constraint_spec),
                                "binding": copy.deepcopy(self.engine.binding),
                            }
                    self.engine = None
                return {
                    "reset": True, "engine_cleared": bool(was),
                    "comparison_still_available": self.last_comparison is not None,
                    "last_constrained_summary_available": self.last_constrained_summary is not None,
                    "note": "constrained engine and its KV cache/output were cleared; last constrained summary is retained so compare can run an unconstrained baseline after reset",
                }

    def compare_unconstrained(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                model, tok = self._require_loaded(ws)
                vocab = self._vocab_for(ws, tok, model)
                constrained_summary: dict[str, Any] | None = None
                spec: dict[str, Any] | None = None
                if self.engine is not None and self.engine.constraint is not None:
                    eng = self.engine
                    constrained_summary = _summarize_engine_state(eng.public_state())
                    spec = spec or {
                        "prompt": copy.deepcopy(eng.prompt),
                        "config": copy.deepcopy(eng.config),
                        "constraint_spec": copy.deepcopy(eng.constraint_spec),
                        "binding": copy.deepcopy(eng.binding),
                    }
                    self.last_constrained_summary = copy.deepcopy(constrained_summary)
                    self.last_spec = copy.deepcopy(spec)
                    self.engine = None
                elif self.engine is None and self.last_constrained_summary is not None and self.last_spec is not None:
                    constrained_summary = copy.deepcopy(self.last_constrained_summary)
                    spec = copy.deepcopy(self.last_spec)
                elif self.last_constrained_summary is not None and self.last_spec is not None:
                    constrained_summary = copy.deepcopy(self.last_constrained_summary)
                    spec = copy.deepcopy(self.last_spec)
                    self.engine = None
                if constrained_summary is None or spec is None:
                    raise _err("no_constrained_run", "there is no constrained run available to compare; start and run a constrained generation first",
                               status=409, reason="no_constrained_run")
                # Reset the constrained engine/cache and build a fresh unconstrained baseline on the same prompt/sampler config.
                cfg = copy.deepcopy(spec["config"])
                constraint_spec = {"mode": "none"}
                binding = self._binding(ws, model)
                baseline = StructuredEngine(
                    model, tok, vocab,
                    prompt=copy.deepcopy(spec["prompt"]), config=cfg,
                    constraint=None, constraint_spec=constraint_spec, binding=binding,
                )
                run_res = baseline.run(max_steps=min(256, int(cfg["max_tokens"]) + 4))
                self.engine = baseline
                self.last_spec = {
                    "prompt": copy.deepcopy(spec["prompt"]), "config": copy.deepcopy(cfg),
                    "constraint_spec": constraint_spec, "binding": copy.deepcopy(binding),
                }
                baseline_summary = _summarize_engine_state(baseline.public_state())
                comparison = {
                    "constrained": copy.deepcopy(constrained_summary),
                    "unconstrained": copy.deepcopy(baseline_summary),
                    "same_prompt": True,
                    "same_sampler_config": True,
                    "reset_performed": True,
                    "active_engine_is_baseline": True,
                    "unconstrained_run": copy.deepcopy(run_res),
                    "comparison": {
                        "same_prompt_tokens": bool(constrained_summary["prompt_ids"] == baseline_summary["prompt_ids"]),
                        "same_sampler": bool(constrained_summary["sampler_summary"] == baseline_summary["sampler_summary"]),
                        "constrained_status": constrained_summary["status"],
                        "unconstrained_status": baseline_summary["status"],
                        "constrained_valid": constrained_summary.get("normalized") is not None,
                        "unconstrained_valid": baseline_summary.get("normalized") is not None,
                        "same_text": bool(constrained_summary.get("text_preview") == baseline_summary.get("text_preview")),
                    },
                    "note": "the constrained engine and cache were reset, then an unconstrained baseline ran with the same prompt and sampler configuration; the active engine is now the unconstrained baseline until a new constrained run starts",
                    "labels": {
                        "constrained": "previous constrained run (retained summary, not active)",
                        "unconstrained": "fresh unconstrained baseline run after reset (active engine)",
                    },
                }
                self.last_comparison = comparison
                return comparison

    # -------------------------------------------------------------- tool routes
    def _require_exchange(self) -> ToolExchange:
        if self.exchange is None:
            raise _err("no_exchange", "start a local mock tool exchange first", status=409, reason="no_exchange")
        return self.exchange

    def _parse_tool_definition(self, tool: Any) -> tuple[dict[str, Any], CompiledSchema]:
        if not isinstance(tool, Mapping):
            raise _err("invalid_tool", "tool must be an object with name, description and parameters schema",
                       reason="invalid_tool", field="tool")
        name = tool.get("name")
        desc = tool.get("description", "")
        params = tool.get("parameters")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,47}", name):
            raise _err("invalid_tool", "tool name must start with a letter/underscore and use at most 48 identifier characters",
                       status=400, reason="invalid_tool_name", field="tool.name")
        if not isinstance(desc, str) or len(desc) > MAX_TOOL_DESCRIPTION_CHARS:
            raise _err("invalid_tool", f"tool description must be a string of at most {MAX_TOOL_DESCRIPTION_CHARS} chars",
                       status=400, reason="invalid_tool_description", field="tool.description")
        if not isinstance(params, Mapping):
            raise _err("invalid_tool", "tool parameters must be a JSON schema object",
                       status=400, reason="invalid_tool_parameters", field="tool.parameters")
        compiled = compile_schema(copy.deepcopy(dict(params)))
        if compiled.node(compiled.root_id).kind != "object":
            raise _err("invalid_schema", "tool parameters schema root must be an object", status=400,
                       reason="root_not_object", path="$")
        return {"name": name, "description": desc, "parameters": copy.deepcopy(dict(params))}, compiled

    def tool_start(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                model, tok = self._require_loaded(ws)
                vocab = self._vocab_for(ws, tok, model)
                if not isinstance(body, Mapping):
                    raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
                allowed = set(_SAMPLER_FIELDS) | {"tool", "prompt", "system", "max_tokens", "max_output_bytes",
                                                  "mask_stage", "sampler", "prompt_messages"}
                unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
                if unknown:
                    raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}",
                               reason="unknown_field", fields=unknown)
                if "tool" not in body:
                    raise _err("invalid_request", "tool is required", reason="missing_field", field="tool")
                tool, compiled = self._parse_tool_definition(body.get("tool"))
                prompt_raw = body.get("prompt")
                if not isinstance(prompt_raw, str) or not prompt_raw.strip():
                    raise _err("invalid_request", "prompt must be a non-empty string", reason="empty_prompt")
                if len(prompt_raw) > MAX_PROMPT_CHARS:
                    raise _err("oversized", f"prompt is too long ({len(prompt_raw)} > {MAX_PROMPT_CHARS} chars)",
                               status=413, reason="prompt_too_long", max_chars=MAX_PROMPT_CHARS)
                system_raw = body.get("system", _DEFAULT_TOOL_SYSTEM)
                if not isinstance(system_raw, str) or len(system_raw) > 1200:
                    raise _err("invalid_request", "system must be a string of at most 1200 chars",
                               reason="invalid_system", field="system")
                max_tokens = body.get("max_tokens", 32)
                if isinstance(max_tokens, bool) or not _is_int(max_tokens) or not (1 <= int(max_tokens) <= MAX_TOKENS):
                    raise _err("invalid_request", f"max_tokens must be an integer in [1, {MAX_TOKENS}]",
                               reason="out_of_range", field="max_tokens")
                max_output_bytes = body.get("max_output_bytes", DEFAULT_MAX_OUTPUT_BYTES)
                if isinstance(max_output_bytes, bool) or not _is_int(max_output_bytes) or not (MIN_OUTPUT_BYTES <= int(max_output_bytes) <= MAX_OUTPUT_BYTES):
                    raise _err("invalid_request", f"max_output_bytes must be an integer in [{MIN_OUTPUT_BYTES}, {MAX_OUTPUT_BYTES}]",
                               reason="out_of_range", field="max_output_bytes")
                mask_stage = str(body.get("mask_stage", "pre_chain")).strip().lower()
                if mask_stage not in ("pre_chain", "post_chain"):
                    raise _err("invalid_request", "mask_stage must be 'pre_chain' or 'post_chain'",
                               reason="invalid_mask_stage", field="mask_stage")
                sampler_cfg, _bias, _s = _parse_sampler_cfg(body, V=vocab.V)
                settings = {
                    "max_tokens": int(max_tokens), "max_output_bytes": int(max_output_bytes),
                    "mask_stage": mask_stage, "sampler": copy.deepcopy(sampler_cfg),
                }
                messages = [
                    {"role": "system", "content": system_raw},
                    {"role": "user", "content": prompt_raw},
                ]
                binding = self._binding(ws, model)
                prompt_meta = {
                    "user": prompt_raw, "system": system_raw,
                    "messages": copy.deepcopy(messages),
                }
                ex = ToolExchange(
                    model, tok, vocab, tool=tool, compiled=compiled,
                    prompt=prompt_meta, messages=messages, config=settings, binding=binding,
                )
                if ex.context["over_budget"] or (getattr(ex.engine, "max_positions", None) is not None and len(ex.context["ids"]) >= int(ex.engine.max_positions)):
                    raise _err("budget_exhausted", "initial prompt context exceeds the bounded token budget",
                               status=409, reason="context_token_budget", token_count=len(ex.context["ids"]),
                               max_context_tokens=MAX_TOOL_CONTEXT_TOKENS,
                               model_context_limit=getattr(ex.engine, "max_positions", None))
                self.exchange = ex
                self.last_discarded = None
                return ex.public_state()

    def exchange_public(self, ws: Any) -> dict[str, Any] | None:
        with self.lock:
            self.bind(ws)
            return self.exchange.public_state() if self.exchange is not None else None

    def tool_step(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                ex = self._require_exchange()
                manual = self._manual_token_from_body(body)
                res = ex.step_engine(manual_token=manual)
                return {"step_result": copy.deepcopy(res)}

    def tool_run(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = body if isinstance(body, Mapping) else {}
        max_steps = body.get("max_steps", 128)
        if isinstance(max_steps, bool) or not _is_int(max_steps) or not (1 <= int(max_steps) <= 256):
            raise _err("invalid_request", "max_steps must be an integer in [1, 256]", reason="out_of_range", field="max_steps")
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                ex = self._require_exchange()
                res = ex.run_engine(max_steps=int(max_steps))
                return {"run": copy.deepcopy(res)}

    def tool_define(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                ex = self._require_exchange()
                res = ex.define_tool(body)
                return res

    def tool_arguments(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                ex = self._require_exchange()
                return ex.set_arguments(body)

    def tool_serialize_call(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                ex = self._require_exchange()
                return ex.serialize_call()

    def tool_result(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                ex = self._require_exchange()
                return ex.commit_result(body)

    def tool_continue(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                ex = self._require_exchange()
                return ex.continue_generation(body if isinstance(body, Mapping) else {})

    def tool_undo(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                ex = self._require_exchange()
                return ex.undo()

    def tool_reset(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                was = self.exchange is not None
                self.exchange = None
                return {"reset": True, "exchange_cleared": bool(was),
                        "note": "local mock tool exchange cleared; no persistent data or external action existed"}

    # ------------------------------------------------------------------ state
    def state(self, ws: Any) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                limits = {
                    "max_prompt_tokens": MAX_PROMPT_TOKENS, "max_prompt_chars": MAX_PROMPT_CHARS,
                    "max_literal_choices": MAX_LITERAL_CHOICES, "max_literal_chars": MAX_LITERAL_CHARS,
                    "max_schema_json_chars": MAX_SCHEMA_JSON_CHARS, "max_schema_depth": MAX_SCHEMA_DEPTH,
                    "max_object_properties": MAX_OBJECT_PROPERTIES, "max_array_items": MAX_ARRAY_ITEMS,
                    "max_string_length": MAX_STRING_LENGTH, "max_number_chars": MAX_NUMBER_CHARS,
                    "min_output_bytes": MIN_OUTPUT_BYTES, "max_output_bytes": MAX_OUTPUT_BYTES,
                    "default_output_bytes": DEFAULT_MAX_OUTPUT_BYTES,
                    "max_tokens": MAX_TOKENS, "default_max_tokens": DEFAULT_MAX_TOKENS,
                    "max_tool_result_chars": MAX_TOOL_RESULT_CHARS,
                    "max_tool_context_tokens": MAX_TOOL_CONTEXT_TOKENS,
                    "max_tool_messages": MAX_TOOL_MESSAGES,
                    "max_undo_history": MAX_UNDO_HISTORY,
                }
                base: dict[str, Any] = {
                    "ok": True,
                    "schema": STRUCTURED_SCHEMA,
                    "version": STRUCTURED_VERSION,
                    "workspace_id": getattr(ws, "id", None),
                    "model_revision": int(getattr(getattr(ws, "runtime", None), "model_revision", 0) or 0),
                    "limits": copy.deepcopy(limits),
                    "definitions_url": "/api/structured/definitions",
                    "labels": copy.deepcopy(LABELS),
                    "last_discarded": copy.deepcopy(self.last_discarded),
                    "last_comparison": copy.deepcopy(self.last_comparison),
                }
                rt = getattr(ws, "runtime", None)
                if rt is None or getattr(rt, "model_state", "unloaded") != "loaded" or getattr(rt, "model", None) is None:
                    base.update({
                        "available": False, "reason": "model_unloaded", "target": None,
                        "engine": None, "exchange": None,
                    })
                    return base
                try:
                    model, tok = self._require_loaded(ws)
                    vocab = self._vocab_for(ws, tok, model)
                    target = self._target_summary(ws, vocab)
                except StructuredError as exc:
                    base.update({
                        "available": False, "reason": exc.details.get("reason") or exc.code,
                        "message": exc.message, "target": None, "engine": None, "exchange": None,
                    })
                    return base
                base.update({
                    "available": True, "reason": None, "target": target,
                    "engine": self.engine.public_state() if self.engine is not None else None,
                    "exchange": self.exchange.public_state() if self.exchange is not None else None,
                    "last_constrained_summary": copy.deepcopy(self.last_constrained_summary),
                })
                return base


def _summarize_engine_state(st: Mapping[str, Any]) -> dict[str, Any]:
    out = st.get("output") or {}
    return {
        "engine_id": st.get("engine_id"),
        "revision": st.get("revision"),
        "status": st.get("status"),
        "phase": st.get("phase"),
        "constraint_mode": (st.get("constraint") or {}).get("mode"),
        "prompt_ids": list((st.get("prompt") or {}).get("ids") or []),
        "prompt_text": (st.get("prompt") or {}).get("text"),
        "token_ids": list(out.get("token_ids") or []),
        "tokens": copy.deepcopy(out.get("tokens") or []),
        "count": out.get("count"),
        "bytes_hex": out.get("bytes_hex"),
        "bytes_len": out.get("bytes_len"),
        "text_preview": out.get("text_preview"),
        "preview": out.get("preview"),
        "normalized": out.get("normalized"),
        "normalized_json": out.get("normalized_json"),
        "value": copy.deepcopy(out.get("value")),
        "complete": out.get("complete"),
        "stop": copy.deepcopy(st.get("stop")),
        "stop_reason": (st.get("stop") or {}).get("reason") if isinstance(st.get("stop"), Mapping) else None,
        "dead_end": copy.deepcopy(st.get("dead_end")),
        "parser_final": copy.deepcopy(st.get("parser")),
        "metrics": copy.deepcopy(st.get("metrics")),
        "sampler_summary": copy.deepcopy((st.get("config") or {}).get("sampler_summary")),
        "mask_stage": (st.get("config") or {}).get("mask_stage"),
        "max_tokens": (st.get("config") or {}).get("max_tokens"),
        "max_output_bytes": (st.get("config") or {}).get("max_output_bytes"),
        "events": copy.deepcopy(st.get("events") or []),
    }


def get_manager(ws: Any) -> StructuredManager:
    mgr = getattr(ws, "structured_manager", None)
    if mgr is None or not isinstance(mgr, StructuredManager):
        mgr = StructuredManager(ws)
        ws.structured_manager = mgr
    return mgr
