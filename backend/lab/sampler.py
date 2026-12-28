"""Turning logits into one token, with every stage recorded so it can be shown.

The authoritative chain lives in :class:`SamplerContinuation`: the fast
``Sampler.process`` path drains the same continuation on a cloned generator and
commits the resulting RNG/adaptive state at the end, while the staged debugger
steps it one stage at a time and commits only when the drawn token is appended.
Both paths therefore consume the exact same uniforms for XTC and the final CDF
draw, and expose one rich trace: before/after logits and probabilities,
exclusions with reasons, survivor counts, mass, cumulative intervals, uniform
draws, adaptive state and seed progress.
"""
from __future__ import annotations

import copy
import hashlib
import math

import torch

STAGES = ["bias", "repetition", "frequency", "no_repeat_ngram", "temperature", "top_k", "top_p", "min_p", "typical", "xtc"]
REGISTERED_STAGES = [*STAGES, "mirostat"]
STAGE_LABELS = {
    "raw": "Raw logits → softmax",
    "bias": "Logit bias",
    "repetition": "Repetition penalty",
    "frequency": "Frequency / presence",
    "no_repeat_ngram": "No-repeat n-gram",
    "temperature": "Temperature",
    "top_k": "Top-k",
    "top_p": "Top-p (nucleus)",
    "min_p": "Min-p",
    "typical": "Typical-p",
    "xtc": "XTC",
    "mirostat": "Mirostat",
    "fallback": "All-filtered fallback",
}

DEFAULT_SAMPLER = dict(
    mode="sample",  # sample | greedy | mirostat
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    min_p=0.0,
    typical_p=1.0,
    repetition_penalty=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    penalty_window=64,
    no_repeat_ngram=0,
    xtc_threshold=0.1,
    xtc_probability=0.0,
    mirostat_tau=5.0,
    mirostat_eta=0.1,
    order=list(STAGES),
    seed=42,
    ignore_eos=False,
    stop_strings=[],
)

NEG = float("-inf")
EXCLUSION_DISPLAY_LIMIT = 24
DEFAULT_TRACE_TOP_N = 12


def rng_state_digest(state: torch.Tensor | None) -> str | None:
    """Derived digest of a torch generator state (metadata only, never the state itself)."""
    if state is None:
        return None
    try:
        raw = state.detach().to("cpu").contiguous().numpy().tobytes()
    except Exception:
        raw = state.detach().to("cpu").contiguous().float().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def rng_digest(gen: torch.Generator | None) -> str | None:
    if gen is None:
        return None
    try:
        return rng_state_digest(gen.get_state())
    except Exception:
        return None


def entropy_bits(p: torch.Tensor) -> float:
    nz = p[p > 0]
    return float(-(nz * nz.log2()).sum())


def safe_probs(logits: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(logits, -1)
    return torch.nan_to_num(p, 0.0)


def select_from_cdf(final: torch.Tensor, u: float) -> tuple[int, dict]:
    """Select one token from a probability vector with a uniform u in [0, 1).

    Mirrors the authoritative draw: descending stable-free torch.sort (same as
    the historical implementation), cumulative sum, then searchsorted on
    u * total_mass.  All intervals and boundary comparisons are in that same
    unnormalised cumulative scale.
    """
    sp, si = torch.sort(final, descending=True)
    cum = torch.cumsum(sp, 0)
    threshold = float(u) * float(cum[-1])
    j = int(torch.searchsorted(cum, torch.tensor([threshold])).clamp(max=len(si) - 1))
    chosen = int(si[j])
    lo = float(cum[j] - sp[j])
    hi = float(cum[j])
    info = {
        "u": float(u),
        "rank": j,
        "rank_one_based": j + 1,
        "lo": lo,
        "hi": hi,
        "threshold": float(threshold),
        "normalizer": float(cum[-1]),
        "chosen_id": chosen,
        "chosen_prob": float(sp[j]),
        "interval": [lo, hi],
        "cdf_size": int(final.numel()),
        "selection_rule": "sorted descending probability, cumulative sum, searchsorted(u * total_mass), clamp to last index",
    }
    return chosen, info


class Sampler:
    def __init__(self, tok):
        self.tok = tok
        self.cfg = copy.deepcopy(DEFAULT_SAMPLER)
        self.gen = torch.Generator().manual_seed(self.cfg["seed"])
        self.mu = 2 * self.cfg["mirostat_tau"]

    def reseed(self):
        s = self.cfg.get("seed")
        if s is None:
            self.gen.seed()
        else:
            self.gen.manual_seed(int(s))
        self.mu = 2 * self.cfg["mirostat_tau"]

    def _distribution(self, logits: torch.Tensor, n: int = DEFAULT_TRACE_TOP_N, *, stage: str = "", note: str = "", extra=None):
        p = safe_probs(logits)
        alive = int(torch.isfinite(logits).sum())
        mass = float(p.sum())
        # Intervals follow the same descending sort order used by the CDF draw.
        sp, si = torch.sort(p, descending=True)
        cum = torch.cumsum(sp, 0)
        rows = []
        limit = min(max(1, int(n)), int(p.numel())) if mass > 0 else 0
        for rank in range(limit):
            prob = float(sp[rank])
            if prob <= 0 and rows:
                break
            i = int(si[rank])
            logit = float(logits[i])
            lo = float(cum[rank] - sp[rank])
            hi = float(cum[rank])
            rows.append({
                "id": i,
                "text": self.tok.text(i),
                "p": prob,
                "logit": logit if math.isfinite(logit) else None,
                "rank": rank + 1,
                "rank_zero_based": rank,
                "cumulative_lo": lo,
                "cumulative_hi": hi,
                "interval": [lo, hi],
            })
        st = {
            "stage": stage,
            "alive": alive,
            "survivor_count": alive,
            "mass": mass,
            "entropy": entropy_bits(p),
            "top": rows,
            "note": note,
        }
        if extra:
            st.update(extra)
        return st, p

    def _snap(self, name, logits, note="", extra=None, n=DEFAULT_TRACE_TOP_N):
        st, p = self._distribution(logits, n, stage=name, note=note, extra=extra)
        return st, p

    def process(self, logits: torch.Tensor, history: list[int], bias: dict[int, float], draw=True, manual_token: int | None = None):
        """Run the sampler chain. Returns (token_id or None, record).

        Runs on a cloned generator and commits its resulting state before
        returning, so fast generation and stepped execution share one exact
        arithmetic and RNG implementation.
        """
        cont = SamplerContinuation(self, logits, history, bias)
        while not cont.done:
            cont.step_stage()
        if draw:
            res = cont.draw(manual_token=manual_token)
            chosen = res["chosen_id"]
            record = res["record"]
        else:
            cont.finalize_distribution()
            chosen = None
            record = cont.build_record(chosen=None, draw_info=None, manual=False)
        SamplerContinuation.commit_state(self, cont.gen.get_state(), cont.mu)
        return chosen, record


class SamplerContinuation:
    """Step one sampler stage at a time on a private copy of sampler state.

    The continuation never mutates the live ``Sampler`` while it is paused:
    adaptive ``mu`` and the generator state live on a cloned generator and are
    committed by the caller only when the chosen token is appended.  Every
    stage mirrors the fast path exactly because ``Sampler.process`` drains this
    same object and commits the same cloned state.
    """

    def __init__(self, sampler: Sampler, logits: torch.Tensor, history: list[int], bias: dict[int, float]):
        self.sampler = sampler
        self.tok = sampler.tok
        self.cfg = copy.deepcopy(sampler.cfg)
        self.order = list(self.cfg.get("order", STAGES))
        self.base_mode = self.cfg["mode"]
        self.temp = float(self.cfg["temperature"])
        self.mode = "greedy" if self.base_mode == "sample" and self.temp <= 0 else self.base_mode
        self.plan = ["raw"] + self.order + (["mirostat"] if self.mode == "mirostat" else [])
        self.index = 0
        self._drawn = False
        self._fallback_checked = False
        self._final_probs: torch.Tensor | None = None
        self._fallback_snapped = False
        self._mirostat_applied = False
        self.draw_result: dict | None = None
        self.raw_logits = logits.detach().float().clone()
        self.l = logits.detach().float().clone()
        self.history = list(history)
        self.bias = dict(bias)
        self._last_distribution: tuple | None = None
        self.stages: list[dict] = []
        self.probs: list[torch.Tensor] = []
        self.trace: list[dict] = []
        self.uniform_draws: list[dict] = []
        self.fallback: dict | None = None
        self.adaptive: dict = {"kind": None}
        self.window = self.history[-int(self.cfg["penalty_window"]):] if self.cfg["penalty_window"] else self.history
        device = getattr(sampler.gen, "device", "cpu")
        self.gen = torch.Generator(device=device)
        self.gen.set_state(sampler.gen.get_state().clone())
        self.mu = float(sampler.mu)
        self.mu_initial = float(self.mu)
        self.mu_before_draw = float(self.mu)
        self.gen_state_before_digest = rng_digest(self.gen)
        self.mirostat_stage_info: dict | None = None
        self._stage_notes: list[str] = []

    @property
    def done(self) -> bool:
        return self.index >= len(self.plan)

    @property
    def stages_done(self) -> int:
        return min(self.index, len(self.plan))

    def _seed_progress(self, chain_index: int | None = None) -> dict:
        return {
            "seed": self.cfg.get("seed"),
            "engine": f"torch.Generator({getattr(self.gen, 'device', 'cpu')})",
            "state_digest": rng_digest(self.gen),
            "initial_state_digest": self.gen_state_before_digest,
            "chain_index": int(self.index if chain_index is None else chain_index),
            "plan_length": int(len(self.plan)),
            "uniform_draws_consumed": int(len(self.uniform_draws)),
        }

    def _adaptive_snapshot(self) -> dict:
        c = self.cfg
        if self.base_mode != "mirostat" and self.mode != "mirostat":
            return {"kind": None}
        return {
            "kind": "mirostat",
            "tau": float(c.get("mirostat_tau", 0.0)),
            "eta": float(c.get("mirostat_eta", 0.0)),
            "mu_initial": float(self.mu_initial),
            "mu_before_draw": float(self.mu_before_draw),
            "mu_current": float(self.mu),
            "mu_stage": float(self.mirostat_stage_info["mu"]) if self.mirostat_stage_info else None,
        }

    def _distribution(self, stage: str = "", note: str = "", extra=None):
        """Chances for the current scores.

        Most stages are switched off and leave the scores as they were. Sorting the
        whole vocabulary again would give the same list, so it is reused.
        """
        last = self._last_distribution
        if last is None or not torch.equal(last[0], self.l):
            st, p = self.sampler._distribution(self.l)
            last = self._last_distribution = (self.l.clone(), st, p)
        st = copy.deepcopy(last[1])
        st.update(stage=stage, note=note, **(extra or {}))
        return st, last[2].clone()

    def _snap(self, name: str, note: str = "", extra=None):
        st, p = self._distribution(name, note, extra)
        self.stages.append(st)
        self.probs.append(p)
        return st

    def _dist_for(self, logits: torch.Tensor) -> dict:
        if logits is self.l:
            return self._distribution()[0]
        st, _p = self.sampler._distribution(logits)
        return st

    @staticmethod
    def _stage_exclusion_reason(name: str) -> str:
        return {
            "bias": "logit_bias_ban",
            "no_repeat_ngram": "no_repeat_ngram_ban",
            "top_k": "below_top_k_cutoff",
            "top_p": "outside_top_p_nucleus",
            "min_p": "below_min_p_threshold",
            "typical": "outside_typical_surprise",
            "xtc": "xtc_excluded_choice",
            "mirostat": "above_mirostat_surprise",
            "fallback": "all_filtered_fallback",
        }.get(name, "excluded_by_stage")

    def _exclusions(self, before_logits: torch.Tensor, before_probs: torch.Tensor, before_finite: torch.Tensor, name: str) -> tuple[int, list[dict]]:
        now_finite = torch.isfinite(self.l)
        removed = before_finite & ~now_finite
        total = int(removed.sum().item())
        if total == 0:
            return 0, []
        idx = torch.nonzero(removed, as_tuple=False).flatten()
        if idx.numel() > 1:
            order = torch.argsort(before_probs[idx], descending=True)
            idx = idx[order]
        reason = self._stage_exclusion_reason(name)
        rows = []
        for t in idx[:EXCLUSION_DISPLAY_LIMIT].tolist():
            raw_logit = float(before_logits[t])
            rows.append({
                "id": int(t),
                "text": self.tok.text(int(t)),
                "stage": name,
                "reason": reason,
                "logit_before": raw_logit if math.isfinite(raw_logit) else None,
                "prob_before": float(before_probs[t]),
            })
        return total, rows

    def _trace_entry(
        self,
        idx: int,
        name: str,
        *,
        applied: bool,
        changed: bool,
        skip_reason: str | None,
        params: dict,
        before_dist: dict,
        before_logits: torch.Tensor,
        before_probs: torch.Tensor,
        before_finite: torch.Tensor,
        stage_draws: list[dict],
        note: str,
    ) -> dict:
        excluded_count, exclusions = self._exclusions(before_logits, before_probs, before_finite, name)
        after_dist = self._dist_for(self.l)
        if stage_draws:
            # XTC draws are appended to the shared seed-progress ledger as they happen.
            pass
        entry = {
            "index": int(idx),
            "stage": name,
            "label": STAGE_LABELS.get(name, name),
            "registered": name in REGISTERED_STAGES or name == "raw",
            "applied": bool(applied),
            "changed": bool(changed),
            "status": "applied" if applied and changed else "evaluated_no_change" if applied else "skipped",
            "skip_reason": skip_reason,
            "params": copy.deepcopy(params),
            "note": note,
            "before": before_dist,
            "after": after_dist,
            "survivors_before": int(before_dist["survivor_count"]),
            "survivors_after": int(after_dist["survivor_count"]),
            "mass_before": float(before_dist["mass"]),
            "mass_after": float(after_dist["mass"]),
            "excluded_count": int(excluded_count),
            "exclusions": exclusions,
            "exclusions_truncated": bool(excluded_count > len(exclusions)),
            "uniform_draws": copy.deepcopy(stage_draws),
            "adaptive": self._adaptive_snapshot(),
            "seed_progress": self._seed_progress(idx),
        }
        return entry

    def step_stage(self) -> dict:
        if self.done:
            raise RuntimeError("sampler stages are already complete")
        idx = self.index
        name = self.plan[idx]
        self.index = idx + 1
        applied = False
        changed = False
        skip_reason: str | None = None
        params: dict = {}
        stage_draws: list[dict] = []
        before_count = len(self.stages)
        before_dist = self._dist_for(self.l)
        before_logits = self.l.detach().clone()
        before_probs = safe_probs(before_logits)
        before_finite = torch.isfinite(before_logits)
        c = self.cfg
        snap = self._snap
        note = ""
        snap_extra: dict | None = None

        if name == "raw":
            snap("raw", "Softmax of the raw logits")
            applied = True
            changed = True
            note = "Softmax of the raw logits"
            params = {"vocabulary_size": int(self.l.numel())}
        elif name == "bias":
            if self.bias:
                for t, b in self.bias.items():
                    self.l[t] = NEG if b == NEG or b <= -1e9 else self.l[t] + b
                note = f"{len(self.bias)} token bias(es)"
                snap("bias", note)
                applied = True
                changed = True
                params = {
                    "bias_count": int(len(self.bias)),
                    "bans": [int(t) for t, b in self.bias.items() if b == NEG or b <= -1e9][:EXCLUSION_DISPLAY_LIMIT],
                    "additive_count": int(sum(1 for b in self.bias.values() if not (b == NEG or b <= -1e9))),
                }
            else:
                skip_reason = "no_bias"
        elif name == "repetition":
            if c["repetition_penalty"] != 1.0 and self.window:
                r = float(c["repetition_penalty"])
                idxs = torch.tensor(sorted(set(self.window)))
                v = self.l[idxs]
                self.l[idxs] = torch.where(v > 0, v / r, v * r)
                note = f"÷{r} on {len(idxs)} seen tokens"
                snap("repetition", note)
                applied = True
                changed = True
                params = {"repetition_penalty": r, "window_tokens": int(len(self.window)), "affected_tokens": int(len(idxs))}
            elif c["repetition_penalty"] == 1.0:
                skip_reason = "penalty_inactive"
            else:
                skip_reason = "empty_penalty_window"
        elif name == "frequency":
            if (c["frequency_penalty"] or c["presence_penalty"]) and self.window:
                counts = torch.bincount(torch.tensor(self.window), minlength=self.l.numel()).float()
                self.l -= c["frequency_penalty"] * counts + c["presence_penalty"] * (counts > 0).float()
                note = "frequency/presence penalty"
                snap("frequency", note)
                applied = True
                changed = True
                params = {
                    "frequency_penalty": float(c["frequency_penalty"]),
                    "presence_penalty": float(c["presence_penalty"]),
                    "window_tokens": int(len(self.window)),
                    "nonzero_count_tokens": int((counts > 0).sum()),
                }
            elif not (c["frequency_penalty"] or c["presence_penalty"]):
                skip_reason = "penalty_inactive"
            else:
                skip_reason = "empty_penalty_window"
        elif name == "no_repeat_ngram":
            if c["no_repeat_ngram"] and len(self.history) >= c["no_repeat_ngram"]:
                n = int(c["no_repeat_ngram"])
                prefix = tuple(self.history[-(n - 1):]) if n > 1 else ()
                banned = set()
                for i in range(len(self.history) - n + 1):
                    if tuple(self.history[i:i + n - 1]) == prefix:
                        banned.add(self.history[i + n - 1])
                for t in banned:
                    self.l[t] = NEG
                note = f"banned {len(banned)} tokens"
                snap("no_repeat_ngram", note)
                applied = True
                changed = True
                params = {"ngram_size": n, "prefix": list(prefix), "banned_count": int(len(banned)), "banned_ids": sorted(int(x) for x in banned)[:EXCLUSION_DISPLAY_LIMIT]}
            elif not c["no_repeat_ngram"]:
                skip_reason = "ngram_disabled"
            else:
                skip_reason = "insufficient_history"
        elif name == "temperature":
            if self.mode != "greedy" and self.temp != 1.0:
                div = self.temp
                self.l = self.l / div
                note = f"logits ÷ {div}"
                snap("temperature", note)
                applied = True
                changed = True
                params = {"temperature": float(div), "effective_temperature": float(div)}
            elif self.mode == "greedy":
                skip_reason = "greedy_no_temperature"
            else:
                skip_reason = "temperature_one"
        elif name == "mirostat":
            if self.mode == "mirostat" and not self._mirostat_applied:
                tau, eta = c["mirostat_tau"], c["mirostat_eta"]
                mu_before = float(self.mu)
                p = safe_probs(self.l)
                surprise = -torch.log2(p.clamp_min(1e-30))
                mask = surprise > self.mu
                if mask.all():
                    mask[torch.argmax(p)] = False
                self.l[mask] = NEG
                self.mirostat_stage_info = {"mu": mu_before, "tau": float(tau), "eta": float(eta), "mu_after": float(self.mu), "surprise_threshold_bits": mu_before}
                note = f"keep tokens with surprise ≤ μ={self.mu:.2f} bits"
                snap_extra = {
                    "mu": mu_before,
                    "tau": float(tau),
                    "eta": float(eta),
                    "surprise_threshold_bits": mu_before,
                    "adaptive_kind": "mirostat",
                }
                snap("mirostat", note, extra=snap_extra)
                self._mirostat_applied = True
                applied = True
                changed = True
                params = {"mirostat_tau": float(tau), "mirostat_eta": float(eta), "mu": mu_before, "mu_after": float(self.mu), "threshold_bits": mu_before}
            elif self.mode != "mirostat":
                skip_reason = "mirostat_mode_inactive"
            else:
                skip_reason = "mirostat_already_applied"
        elif name == "fallback":
            skip_reason = "mode_stage_not_in_order"
        elif self.mode == "mirostat":
            skip_reason = "mirostat_mode_disables_filter"
        elif self.mode == "greedy":
            skip_reason = "greedy_zero_temperature" if self.base_mode == "sample" and self.temp <= 0 else "greedy_mode"
        elif name == "top_k":
            if c["top_k"] and c["top_k"] < self.l.numel():
                k = int(c["top_k"])
                kth = torch.topk(self.l, k).values[-1]
                self.l[self.l < kth] = NEG
                note = f"keep the {k} highest"
                snap("top_k", note)
                applied = True
                changed = True
                params = {"top_k": k, "threshold_logit": float(kth)}
            elif not c["top_k"]:
                skip_reason = "top_k_disabled"
            else:
                skip_reason = "top_k_covers_vocabulary"
        elif name == "top_p":
            if c["top_p"] < 1.0:
                p = safe_probs(self.l)
                sp, si = torch.sort(p, descending=True)
                cum = torch.cumsum(sp, 0)
                remove = (cum - sp) > c["top_p"]
                self.l[si[remove]] = NEG
                note = f"keep the smallest set with mass ≥ {c['top_p']}"
                snap("top_p", note)
                applied = True
                changed = True
                params = {"top_p": float(c["top_p"]), "removed_mass": float(sp[remove].sum())}
            else:
                skip_reason = "top_p_disabled"
        elif name == "min_p":
            if c["min_p"] > 0:
                p = safe_probs(self.l)
                threshold = float(c["min_p"]) * float(p.max())
                self.l[p < threshold] = NEG
                note = f"drop tokens below {c['min_p']}× the top probability"
                snap("min_p", note)
                applied = True
                changed = True
                params = {"min_p": float(c["min_p"]), "prob_floor": threshold}
            else:
                skip_reason = "min_p_disabled"
        elif name == "typical":
            if c["typical_p"] < 1.0:
                p = safe_probs(self.l)
                logp = torch.log(p.clamp_min(1e-30))
                ent = -(p * logp).nansum()
                dev = (-logp - ent).abs()
                order = torch.argsort(dev)
                cum = torch.cumsum(p[order], 0)
                cut = int((cum < c["typical_p"]).sum()) + 1
                keep = order[:cut]
                mask = torch.ones_like(self.l, dtype=torch.bool)
                mask[keep] = False
                self.l[mask] = NEG
                note = f"keep tokens with near-average surprise, mass {c['typical_p']}"
                snap("typical", note)
                applied = True
                changed = True
                params = {"typical_p": float(c["typical_p"]), "kept_count": int(cut), "entropy_bits": float(ent) / math.log(2.0)}
            else:
                skip_reason = "typical_disabled"
        elif name == "xtc":
            if c["xtc_probability"] > 0:
                applied = True
                u_xtc = float(torch.rand(1, generator=self.gen))
                draw_entry = {
                    "index": int(len(self.uniform_draws)),
                    "kind": "xtc",
                    "stage": "xtc",
                    "u": u_xtc,
                    "threshold": float(c["xtc_probability"]),
                    "triggered": bool(u_xtc < c["xtc_probability"]),
                    "consumes_rng": True,
                }
                stage_draws.append(draw_entry)
                self.uniform_draws.append(copy.deepcopy(draw_entry))
                triggered = bool(draw_entry["triggered"])
                kept_one = None
                dropped_count = 0
                above_count = 0
                if triggered:
                    p = safe_probs(self.l)
                    above = torch.nonzero(p >= c["xtc_threshold"]).flatten()
                    above_count = int(above.numel())
                    if len(above) > 1:
                        keep = above[torch.argmin(p[above])]
                        kept_one = int(keep)
                        drop = above[above != keep]
                        self.l[drop] = NEG
                        dropped_count = int(drop.numel())
                        note = f"excluded {len(drop)} top choices"
                        snap_extra = {"xtc_uniform_u": u_xtc, "xtc_probability": float(c["xtc_probability"]), "xtc_threshold": float(c["xtc_threshold"]), "xtc_triggered": True, "xtc_kept_id": kept_one}
                        snap("xtc", note, extra=snap_extra)
                        changed = True
                    else:
                        note = "XTC triggered but fewer than two tokens are above threshold"
                else:
                    note = "XTC uniform draw did not trigger exclusion"
                params = {
                    "xtc_probability": float(c["xtc_probability"]),
                    "xtc_threshold": float(c["xtc_threshold"]),
                    "uniform_u": u_xtc,
                    "triggered": triggered,
                    "above_threshold_count": above_count,
                    "kept_id": kept_one,
                    "dropped_count": dropped_count,
                }
            else:
                skip_reason = "xtc_disabled"
        else:
            skip_reason = "unknown_stage"

        if len(self.stages) > before_count:
            st = self.stages[-1]
            changed = True
        snapshot = self.stages[-1] if len(self.stages) > before_count else None
        trace_entry = self._trace_entry(
            idx, name, applied=applied, changed=changed, skip_reason=skip_reason,
            params=params, before_dist=before_dist, before_logits=before_logits,
            before_probs=before_probs, before_finite=before_finite,
            stage_draws=stage_draws, note=note,
        )
        self.trace.append(trace_entry)
        if snapshot is not None:
            snapshot.update({
                "stage_index": int(idx),
                "plan_index": int(idx),
                "label": STAGE_LABELS.get(name, name),
                "applied": bool(applied),
                "changed": bool(changed),
                "skip_reason": skip_reason,
                "params": copy.deepcopy(params),
                "before": copy.deepcopy(trace_entry["before"]),
                "after": copy.deepcopy(trace_entry["after"]),
                "excluded_count": int(trace_entry["excluded_count"]),
                "exclusions": copy.deepcopy(trace_entry["exclusions"]),
                "exclusions_truncated": bool(trace_entry["exclusions_truncated"]),
                "uniform_draws": copy.deepcopy(stage_draws),
                "adaptive": copy.deepcopy(trace_entry["adaptive"]),
                "seed_progress": copy.deepcopy(trace_entry["seed_progress"]),
            })
        return {
            "stage": name,
            "label": STAGE_LABELS.get(name, name),
            "index": idx,
            "total": len(self.plan),
            "applied": bool(applied),
            "changed": bool(changed),
            "skip_reason": skip_reason,
            "snapshot": snapshot,
            "trace": copy.deepcopy(trace_entry),
        }

    def _append_fallback_trace(self, before_dist: dict, after_dist: dict, applied: bool, skip_reason: str | None, params: dict, note: str) -> dict:
        idx = len(self.trace)
        initials = {
            "seed": self.cfg.get("seed"),
            "engine": f"torch.Generator({getattr(self.gen, 'device', 'cpu')})",
            "state_digest": rng_digest(self.gen),
            "initial_state_digest": self.gen_state_before_digest,
            "chain_index": int(self.index),
            "plan_length": int(len(self.plan) + 1),
            "uniform_draws_consumed": int(len(self.uniform_draws)),
        }
        entry = {
            "index": idx,
            "stage": "fallback",
            "label": STAGE_LABELS["fallback"],
            "registered": False,
            "applied": bool(applied),
            "changed": bool(applied),
            "status": "applied" if applied else "skipped",
            "skip_reason": skip_reason,
            "params": copy.deepcopy(params),
            "note": note,
            "before": before_dist,
            "after": after_dist,
            "survivors_before": int(before_dist["survivor_count"]),
            "survivors_after": int(after_dist["survivor_count"]),
            "mass_before": float(before_dist["mass"]),
            "mass_after": float(after_dist["mass"]),
            "excluded_count": 0,
            "exclusions": [],
            "exclusions_truncated": False,
            "uniform_draws": [],
            "adaptive": self._adaptive_snapshot(),
            "seed_progress": initials,
        }
        self.trace.append(entry)
        return entry

    def _finalize_fallback(self) -> torch.Tensor:
        if self._fallback_checked and self._final_probs is not None:
            return self._final_probs
        before_l = self.l.detach().clone()
        final = safe_probs(self.l)
        mass = float(final.sum())
        survivors = int((final > 0).sum().item())
        if mass > 0.0 and survivors > 0:
            self.fallback = {
                "applied": False,
                "reason": "survivors_available",
                "source": "filtered_distribution",
                "survivors": survivors,
                "mass": mass,
            }
            before_dist = self._dist_for(before_l)
            after_dist = before_dist
            self._append_fallback_trace(
                before_dist, after_dist, False, "survivors_available", {},
                "at least one token survives all filters; no fallback needed",
            )
            self._final_probs = final
            self._fallback_checked = True
            return final
        raw_final = safe_probs(self.raw_logits)
        if float(raw_final.sum()) > 0.0 and int((raw_final > 0).sum().item()) > 0:
            source = "raw_logits"
            self.l = self.raw_logits.detach().clone()
            final = raw_final
        else:
            source = "uniform_vocabulary"
            vocab = int(self.l.numel())
            self.l = torch.zeros_like(self.l)
            final = torch.full_like(self.l, 1.0 / max(vocab, 1))
        note = "all tokens were filtered out; restored the unbounded raw-logit distribution"
        self.fallback = {
            "applied": True,
            "reason": "all_tokens_filtered",
            "source": source,
            "survivors_before": survivors,
            "mass_before": mass,
            "survivors_after": int((final > 0).sum().item()),
            "mass_after": float(final.sum()),
            "note": note,
        }
        if not self._fallback_snapped:
            old_adaptive = self._adaptive_snapshot()
            before_dist = self._dist_for(before_l)
            snap_extra = {
                "fallback": copy.deepcopy(self.fallback),
                "params": {"source": source},
                "survivors_before": survivors,
                "mass_before": mass,
            }
            st = self._snap("fallback", note, extra=snap_extra)
            after_dist, _p = self.sampler._distribution(self.l, stage="after")
            fallback_trace = self._append_fallback_trace(
                before_dist, after_dist, True, None, {"source": source}, note,
            )
            st.update({
                "stage_index": int(fallback_trace["index"]),
                "plan_index": int(fallback_trace["index"]),
                "label": STAGE_LABELS["fallback"],
                "applied": True,
                "changed": True,
                "skip_reason": None,
                "params": {"source": source},
                "before": copy.deepcopy(before_dist),
                "after": copy.deepcopy(after_dist),
                "excluded_count": 0,
                "exclusions": [],
                "exclusions_truncated": False,
                "uniform_draws": [],
                "adaptive": copy.deepcopy(old_adaptive),
                "seed_progress": copy.deepcopy(fallback_trace["seed_progress"]),
            })
            self._fallback_snapped = True
        self._final_probs = final
        self._fallback_checked = True
        return final

    def final_distribution(self) -> torch.Tensor:
        if not self.done:
            raise RuntimeError("finish all sampler stages before reading the final distribution")
        return self._finalize_fallback()

    def _registered_stage_table(self) -> list[dict]:
        return [
            {
                "name": name,
                "label": STAGE_LABELS.get(name, name),
                "kind": "mode_stage" if name == "mirostat" else "chain_stage",
                "in_order": name in self.order,
                "order_position": (self.order.index(name) if name in self.order else None),
                "scheduled": name in self.plan,
                "mode": self.mode,
                "enabled_hint": (
                    name == "mirostat" and self.mode == "mirostat"
                    or name == "bias" and bool(self.bias)
                    or name == "repetition" and self.cfg["repetition_penalty"] != 1.0
                    or name == "frequency" and bool(self.cfg["frequency_penalty"] or self.cfg["presence_penalty"])
                    or name == "no_repeat_ngram" and bool(self.cfg["no_repeat_ngram"])
                    or name == "temperature" and self.mode != "greedy" and self.temp != 1.0
                    or name == "top_k" and self.mode == "sample" and bool(self.cfg["top_k"]) and self.cfg["top_k"] < self.l.numel()
                    or name == "top_p" and self.mode == "sample" and self.cfg["top_p"] < 1.0
                    or name == "min_p" and self.mode == "sample" and self.cfg["min_p"] > 0
                    or name == "typical" and self.mode == "sample" and self.cfg["typical_p"] < 1.0
                    or name == "xtc" and self.mode == "sample" and self.cfg["xtc_probability"] > 0
                ),
            }
            for name in REGISTERED_STAGES
        ]

    def build_record(self, *, chosen: int | None, draw_info: dict | None, manual: bool) -> dict:
        final = self._final_probs if self._final_probs is not None else safe_probs(self.l)
        record: dict = {
            "stages": self.stages,
            "stage_trace": self.trace,
            "registered_stages": self._registered_stage_table(),
            "order": list(self.order),
            "plan": list(self.plan),
            "plan_entries": [
                {"index": i, "stage": name, "label": STAGE_LABELS.get(name, name)}
                for i, name in enumerate(self.plan)
            ],
            "final_alive": int((final > 0).sum()),
            "final_survivors": int((final > 0).sum()),
            "final_mass": float(final.sum()),
            "final_entropy": entropy_bits(final),
            "draw": copy.deepcopy(draw_info),
            "mode": self.mode,
            "base_mode": self.base_mode,
            "fallback": copy.deepcopy(self.fallback),
            "uniform_draws": copy.deepcopy(self.uniform_draws),
            "adaptive": copy.deepcopy(self.adaptive),
            "seed": {
                "configured": self.cfg.get("seed"),
                "state_digest_before": self.gen_state_before_digest,
                "state_digest_after": rng_digest(self.gen),
                "uniform_draws_consumed": int(len(self.uniform_draws)),
                "final_draw_consumed": bool(draw_info is not None and draw_info.get("u") is not None),
                "manual_no_draw": bool(manual),
                "greedy_no_final_draw": bool(self.mode == "greedy" and not manual),
            },
        }
        if chosen is not None:
            record["chosen"] = self.tok.info(chosen)
            record["chosen_id"] = int(chosen)
            record["chosen_path"] = [float(p[chosen]) for p in self.probs]
            record["chosen_final_p"] = float(final[chosen]) if 0 <= chosen < final.numel() else 0.0
            record["raw_rank"] = int((self.raw_logits > self.raw_logits[chosen]).sum()) if 0 <= chosen < self.raw_logits.numel() else None
        return record

    def draw(self, manual_token: int | None = None) -> dict:
        if not self.done:
            raise RuntimeError("finish all sampler stages before drawing")
        if self._drawn:
            raise RuntimeError("sampler continuation already drew a token")
        final = self._finalize_fallback()
        c = self.cfg
        self.mu_before_draw = float(self.mu)
        chosen: int | None = None
        draw_info: dict | None = None
        adaptive_updated = False
        chosen_surprise: float | None = None
        manual = manual_token is not None
        if manual_token is not None:
            chosen = int(manual_token)
            if chosen < 0 or chosen >= final.numel():
                raise ValueError(f"manual token id {chosen} outside vocabulary 0..{final.numel() - 1}")
            chosen_prob = float(final[chosen])
            chosen_rank = int((final > final[chosen]).sum().item())
            draw_info = {
                "manual": True,
                "id": chosen,
                "requested_id": chosen,
                "mode": "manual",
                "greedy": False,
                "u": None,
                "rank": chosen_rank,
                "lo": None,
                "hi": None,
                "threshold": None,
                "normalizer": float(final.sum()),
                "chosen_id": chosen,
                "chosen_prob": chosen_prob,
                "chosen_rank_zero_based": chosen_rank,
                "final_draw_consumed": False,
                "reason": "manual_next_id",
                "uniform_draws": copy.deepcopy(self.uniform_draws),
            }
        elif self.mode == "greedy":
            chosen = int(torch.argmax(final))
            reason = "temperature_zero_greedy" if self.base_mode == "sample" and self.temp <= 0 else "mode_greedy"
            draw_info = {
                "greedy": True,
                "mode": "greedy",
                "greedy_reason": reason,
                "u": None,
                "rank": 0,
                "rank_one_based": 1,
                "lo": 0.0,
                "hi": 1.0,
                "threshold": None,
                "normalizer": float(final.sum()),
                "chosen_id": chosen,
                "chosen_prob": float(final[chosen]),
                "interval": [0.0, 1.0],
                "final_draw_consumed": False,
                "reason": reason,
                "uniform_draws": copy.deepcopy(self.uniform_draws),
            }
        else:
            sp, si = torch.sort(final, descending=True)
            cum = torch.cumsum(sp, 0)
            u = float(torch.rand(1, generator=self.gen))
            threshold = u * float(cum[-1])
            j = int(torch.searchsorted(cum, torch.tensor([threshold])).clamp(max=len(si) - 1))
            chosen = int(si[j])
            lo = float(cum[j] - sp[j])
            hi = float(cum[j])
            draw_draw = {
                "index": int(len(self.uniform_draws)),
                "kind": "draw",
                "stage": "draw",
                "u": u,
                "threshold": float(threshold),
                "triggered": True,
                "consumes_rng": True,
                "selected_rank": j,
                "selected_id": int(chosen),
            }
            self.uniform_draws.append(copy.deepcopy(draw_draw))
            draw_info = {
                "greedy": False,
                "mode": self.mode,
                "u": u,
                "rank": j,
                "rank_one_based": j + 1,
                "lo": lo,
                "hi": hi,
                "threshold": float(threshold),
                "normalizer": float(cum[-1]),
                "cdf_size": int(final.numel()),
                "chosen_id": int(chosen),
                "chosen_prob": float(sp[j]),
                "interval": [lo, hi],
                "selection_rule": "sorted descending probability, cumulative sum, searchsorted(u * total_mass), clamp to last index",
                "at_boundary": bool(threshold == lo or threshold == hi),
                "final_draw_consumed": True,
                "uniform_draws": copy.deepcopy(self.uniform_draws),
            }
            if self.mode == "mirostat":
                s = -math.log2(max(float(final[chosen]), 1e-30))
                self.mu -= c["mirostat_eta"] * (s - c["mirostat_tau"])
                adaptive_updated = True
                chosen_surprise = float(s)
                draw_info["mu"] = float(self.mu)
                draw_info["chosen_surprise_bits"] = chosen_surprise
        if self.mode == "mirostat":
            self.adaptive = {
                "kind": "mirostat",
                "tau": float(c["mirostat_tau"]),
                "eta": float(c["mirostat_eta"]),
                "mu_before": float(self.mu_before_draw),
                "mu_after": float(self.mu),
                "mu_initial": float(self.mu_initial),
                "updated": bool(adaptive_updated),
                "chosen_surprise_bits": chosen_surprise,
                "target_bits": float(c["mirostat_tau"]),
                "rule": "mu -= eta * (chosen_surprise_bits - tau) after a sampled draw; manual, greedy and fallback decisions never update mu",
            }
        else:
            self.adaptive = {"kind": None}
        record = self.build_record(chosen=chosen, draw_info=draw_info, manual=manual)
        self._drawn = True
        self.draw_result = {
            "chosen_id": chosen,
            "record": record,
            "draw_info": copy.deepcopy(draw_info),
            "gen_state": self.gen.get_state().clone(),
            "mu": float(self.mu),
            "manual": manual,
        }
        return self.draw_result

    @staticmethod
    def commit_state(sampler: Sampler, gen_state: torch.Tensor, mu: float) -> None:
        sampler.gen.set_state(gen_state.clone())
        sampler.mu = float(mu)
