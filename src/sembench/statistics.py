"""Paired group statistics and conservative claim checks.

A claim holds only if every one of its comparisons passes. By the intersection-union
principle (Berger 1982) that needs no correction across comparisons: each is tested
at the preregistered alpha. Only "significantly better in at least one condition" is
a union, so it is corrected across the conditions it may pick from.
"""

import json
import math
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import norm

from .core import MODALITIES, seed
from .metrics import binomial_lower


# Fields the statistics and reports read. Final runs can hold millions of
# observations, so only these stay in memory; the full records stay on disk.
OBSERVATION_FIELDS = (
    "profile",
    "family",
    "role",
    "modality",
    "condition",
    "group",
    "sample_id",
    "seed",
    "phase",
    "success",
    "silent_error",
    "clean_broken",
    "state_bits",
    "raw_state_bytes",
    "provenance",
    "exact",
    "model_state_bits",
    "negotiation_bits",
    "state_sha256",
    "state_path",
    "uses",
    "energy",
    "latency_ms",
    "encode_ms",
    "decode_ms",
    "restore_ms",
    "fit_ms",
    "deadline_met",
    "contract_success",
)
# Overall chance that sampling noise alone fails a "not bigger" check on a profile
# calibration considered safe. Split across the claim's comparisons.
SIZE_GUARD_RISK = 0.05
INTERNED = {"profile", "family", "role", "modality", "condition", "group", "sample_id"}
INTERNED |= {"phase", "provenance", "state_sha256", "state_path"}


class Observation:
    """Compact read-only observation with the dict access the statistics use."""

    __slots__ = OBSERVATION_FIELDS

    def __getitem__(self, key):
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)


def load_observations(path, partial=False):
    """Stream an observations file into compact records.

    With `partial`, a last line cut off by a run still writing it is ignored.
    """
    rows = []
    with open(path, encoding="utf8") as f:
        for line in f:
            if partial and not line.endswith("\n"):
                break
            record = json.loads(line)
            record["exact"] = record["fidelity"]["exact"]
            record["contract_success"] = record["fidelity"]["success"]
            row = Observation()
            for key in OBSERVATION_FIELDS:
                if key in record:
                    value = record[key]
                    setattr(row, key, sys.intern(value) if key in INTERNED else value)
            rows.append(row)
    return rows


def cells(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["profile"], r["modality"], r["condition"])].append(r)
    return grouped


def summarize(rows, alpha=0.05):
    out = []
    for (profile, modality, condition), rr in sorted(cells(rows).items()):
        groups = defaultdict(list)
        for r in rr:
            groups[r["group"]].append(r)
        # Exactly one preselected observation per independent group gives binary CI.
        sentinels = [
            min(g, key=lambda r: seed("sentinel", r["sample_id"], r["seed"]))
            for g in groups.values()
        ]
        successes = sum(r["success"] for r in sentinels)
        item = {
            "profile": profile,
            "family": rr[0]["family"],
            "role": rr[0]["role"],
            "modality": modality,
            "condition": condition,
            "trials": len(rr),
            "independent_groups": len(groups),
            "success": sum(r["success"] for r in rr) / len(rr),
            "sentinel_success": successes / len(groups),
            "success_lower": binomial_lower(successes, len(groups), alpha),
            "silent_errors": sum(r["silent_error"] for r in rr),
            "clean_failures": sum(r["clean_broken"] for r in rr),
            "state_bits": max(r["state_bits"] for r in rr),
            "raw_state_bytes": max(r["raw_state_bytes"] for r in rr),
            "real_data": all(r["provenance"] == "real" for r in rr),
            "all_exact": all(r["exact"] for r in rr),
        }
        item.update(
            model_state_bits=max(r.get("model_state_bits", r["state_bits"]) for r in rr),
            negotiation_bits=max(r.get("negotiation_bits", 0) for r in rr),
            state_sha256=rr[0]["state_sha256"],
        )
        for k in (
            "uses",
            "energy",
            "latency_ms",
            "encode_ms",
            "decode_ms",
            "restore_ms",
        ):
            item[k + "_mean"] = float(np.mean([r[k] for r in rr]))
            item[k + "_p95"] = float(np.percentile([r[k] for r in rr], 95))
        out.append(item)
    return out


def discordance_lower(favorable, unfavorable, groups, alpha):
    """Lower confidence bound on P(candidate only) - P(baseline only)."""
    unfavorable_upper = 1 - binomial_lower(groups - unfavorable, groups, alpha / 2)
    return binomial_lower(favorable, groups, alpha / 2) - unfavorable_upper


def paired_bound(candidate, baseline, session, alpha, bootstrap=20000, better_alpha=None):
    def index(rows):
        return {(r["sample_id"], r["seed"]): r for r in rows}

    ca, ba = index(candidate), index(baseline)
    if ca.keys() != ba.keys():
        raise ValueError("unpaired comparisons are not allowed")
    groups = defaultdict(list)
    paired_groups = defaultdict(list)
    for key, c in ca.items():
        b = ba[key]
        if c["group"] != b["group"]:
            raise ValueError("group identity mismatch")
        cu = c["uses"] + c["state_bits"] / session
        bu = b["uses"] + b["state_bits"] / session
        groups[c["group"]].append((float(c["success"]) - float(b["success"]), bu - cu, bu))
        paired_groups[c["group"]].append((c, b))
    vals = np.asarray([np.mean(g, axis=0) for g in groups.values()])
    g = len(vals)
    rng = np.random.default_rng(seed("paired-statistics", session))
    # Bounded chunks keep memory stable for large deployment corpora.
    draws = []
    for _ in range((bootstrap + 255) // 256):
        draws.append(
            vals[rng.integers(0, g, (min(256, bootstrap - len(draws) * 256), g))].mean(axis=1)
        )
    estimates = np.concatenate(draws)[:bootstrap]
    bootstrap_delta = float(np.quantile(estimates[:, 0], alpha))
    # A bootstrap degenerates to zero for zero observed discordances. That is
    # not evidence of exact equality. Bound the two discordance probabilities
    # using simultaneous exact binomial limits on paired group sentinels.
    sentinels = [
        min(pairs, key=lambda pair: seed("sentinel", pair[0]["sample_id"], pair[0]["seed"]))
        for pairs in paired_groups.values()
    ]
    favorable = sum(c["success"] and not b["success"] for c, b in sentinels)
    unfavorable = sum(b["success"] and not c["success"] for c, b in sentinels)
    delta = discordance_lower(favorable, unfavorable, g, alpha)
    saving = float(np.quantile(estimates[:, 1] / np.maximum(estimates[:, 2], 1e-12), alpha))
    return {
        "groups": g,
        "success_difference_lower": delta,
        # Stricter bound for the "better somewhere" union across conditions.
        "better_difference_lower": discordance_lower(
            favorable, unfavorable, g, better_alpha or alpha
        ),
        "success_difference_bootstrap_lower_diagnostic": bootstrap_delta,
        "paired_sentinel_favorable": favorable,
        "paired_sentinel_unfavorable": unfavorable,
        "recovery_bound": "Exact binomial discordance limits on independent paired group sentinels",
        "fractional_cost_saving_lower": saving,
        "fractional_cost_saving": float(vals[:, 1].mean() / max(vals[:, 2].mean(), 1e-12)),
        "alpha_per_comparison": alpha,
        "bootstrap_replicates": bootstrap,
        "warning": "Empirical group bootstrap cannot establish an unobserved rare-event floor; separate sentinel confidence bound is required.",
    }


def frozen_profiles(lock):
    """Every profile a calibration lock may run in the final test."""
    return {p["profile"] for p in lock["selection"] + lock.get("matched", [])}


def frozen_cells(lock):
    """{profile: {modality: conditions}}: the only cells any claim or table reads."""
    cells = defaultdict(lambda: defaultdict(set))
    for p in lock["selection"] + lock.get("matched", []):
        cells[p["profile"]][p["modality"]].add(p["condition"])
    return {k: {m: sorted(c) for m, c in v.items()} for k, v in cells.items()}


def silent_counts(candidate, baseline):
    """Paired trials where only the candidate, or only the baseline, accepted a wrong message."""
    other = {(r["sample_id"], r["seed"]): r for r in baseline}
    counts = {"candidate_only": 0, "baseline_only": 0, "trials": 0}
    for r in candidate:
        b = other.get((r["sample_id"], r["seed"]))
        if b is None:
            continue
        counts["trials"] += 1
        c_silent, b_silent = bool(r.get("silent_error")), bool(b.get("silent_error"))
        counts["candidate_only"] += c_silent and not b_silent
        counts["baseline_only"] += b_silent and not c_silent
    return counts


def unseen_rate(n, risk):
    """Upper confidence bound on the rate of an event never seen in n independent groups."""
    return 1 - risk ** (1 / n)


def size_guard(candidate, baseline, final_groups, comparisons, cl, allowance=None, step=None):
    """Would the final "not bigger" check pass, judged from calibration costs?

    The final check needs its one-sided bound on the saving at or above -allowance:
    S_final - z(alpha) sd / sqrt(N) >= -allowance. S_final differs from the calibration
    estimate by sd * sqrt(1/n + 1/N). Every comparison must pass, so the chance of an
    accidental miss is split across them. This only narrows what selection may pick;
    the final check itself is unchanged.

    `candidate` and `baseline` are per-group costs in the same group order.

    A candidate whose calibration cost never varied gives no spread to measure, but no
    variation in n groups does not show that none of the final groups costs more: costs in
    whole frames jump by a frame at a time. Its unseen jumps are then bounded: up to
    unseen_rate(n, risk) of the final groups may each cost one `step` more (by default its
    whole calibration cost, one more message's worth), which lowers the final saving by
    that fraction times step and widens its bound by the spread such jumps would add.
    """
    candidate, baseline = np.asarray(candidate, float), np.asarray(baseline, float)
    if len(candidate) != len(baseline) or not len(candidate):
        raise ValueError("size guard needs paired per-group costs")
    n = len(candidate)
    alpha = cl.get("alpha", 0.05)
    risk = cl.get("size_guard_risk", SIZE_GUARD_RISK) / max(1, comparisons)
    if allowance is None:
        allowance = cl.get("max_size_increase", 0.0)
    mean = max(float(baseline.mean()), 1e-12)
    difference = baseline - candidate
    saving = float(difference.mean()) / mean
    spread = float(np.std((difference - saving * baseline) / mean, ddof=1)) if n > 1 else 0.0
    needed = spread * (
        norm.ppf(1 - alpha) / math.sqrt(final_groups)
        + norm.ppf(1 - risk) * math.sqrt(1 / n + 1 / final_groups)
    )
    unseen = None
    if np.ptp(candidate) <= 1e-9 * max(float(np.abs(candidate).mean()), 1e-12):
        rate = unseen_rate(n, risk)
        jump = (float(candidate.mean()) if step is None else float(step)) / mean
        unseen = {"rate": float(rate), "step": jump * mean}
        needed += rate * jump + norm.ppf(1 - alpha) * math.sqrt(
            rate * (1 - rate)
        ) * jump / math.sqrt(final_groups)
    # Plain Python numbers: this goes straight into selection.json.
    needed = float(needed) - allowance
    result = {
        "saving": saving,
        "needed": needed,
        "spread": spread,
        "met": bool(saving >= needed),
        "assumed_final_groups": final_groups,
    }
    if unseen is not None:
        result["unseen_jumps"] = unseen
    return result


def budget_margin(costs, final_groups, comparisons, cl, step=None):
    """Mean cost plus the same allowance for drift, for checks against a budget.

    A cost that never varied gets the allowance for unseen jumps of `size_guard`."""
    costs = np.asarray(costs, float)
    n = len(costs)
    risk = cl.get("size_guard_risk", SIZE_GUARD_RISK) / max(1, comparisons)
    if np.ptp(costs) <= 1e-9 * max(float(np.abs(costs).mean()), 1e-12):
        jump = float(costs.mean()) if step is None else float(step)
        return float(costs.mean() + unseen_rate(n, risk) * jump)
    drift = norm.ppf(1 - risk) * math.sqrt(1 / n + 1 / final_groups)
    return float(costs.mean() + np.std(costs, ddof=1) * drift)


def assumed_final_groups(cfg, track, groups):
    """Final groups each modality is planned for: declared, or at least what the claim needs."""
    cl = cfg["claims"]
    planned = cl.get("planned_final_groups")
    need = power(cfg, track)["groups_needed"][cl.get("primary", "robustness")] or 0
    return {m: planned or max(n, need) for m, n in groups.items()}


def claim_scope(cfg):
    """Channels, budgets and session lengths that enter the preregistered claim.

    Cells outside the scope are still measured and reported, but are not part
    of the claim.
    """
    scope = cfg["claims"].get("scope", {})
    channels = [c for c in cfg["channels"] if c["id"] in scope.get("channels", [c["id"]])]
    budgets = [b for b in cfg["budgets"] if b in scope.get("budgets", [b])]
    sessions = [s for s in cfg["session_lengths"] if s in scope.get("session_lengths", [s])]
    return channels, budgets, sessions


def competitors(cfg, modality):
    # Coverage requirements are a floor, not a whitelist. Every registered
    # competitor must be compared, including additional learned systems.
    required = set(
        cfg["claims"].get("required_families", ("ldpc5g", "polar5g", "conv", "turbo", "rs"))
    )
    return required | {
        p["family"]
        for p in cfg["profiles"]
        if p["role"] == "baseline" and modality in p.get("modalities", MODALITIES)
    }


def comparison_count(cfg, track):
    channels, budgets, sessions = claim_scope(cfg)
    candidates = {p["family"] for p in cfg["profiles"] if p["role"] == "candidate"}
    modalities = MODALITIES if track == "mixed" else (track,)
    per_cell = len(channels) * len(budgets) * len(sessions)
    return sum(max(1, len(candidates)) * len(competitors(cfg, m)) * per_cell for m in modalities)


def power(cfg, track, groups=None):
    """Independent final groups needed for a positive result, before spending a holdout.

    Mirrors the claim checks with zero observed failures and zero unfavorable
    discordances: the most optimistic outcome. Real data need at least this many.
    """
    from .protocol import CLAIM_DEFAULTS

    cl = cfg["claims"]
    a = cl.get("alpha", 0.05)  # per comparison, exactly as in the final assessment
    margin = cl.get("noninferiority_margin", CLAIM_DEFAULTS["noninferiority_margin"])
    target = cl["target_success"]
    floor = cl.get("min_groups", 200)
    primary = cl.get("primary", CLAIM_DEFAULTS["primary"])
    conditions = len(claim_scope(cfg)[0])
    better = a / max(1, conditions)
    # Noninferiority with no unfavorable pair: 1 - (a/2)^(1/n) <= margin.
    tie = math.ceil(math.log(a / 2) / math.log1p(-margin)) if margin > 0 else math.inf
    # Reliability target with no failure: a^(1/n) >= target.
    reach = math.ceil(math.log(a) / math.log(target)) if target < 1 else math.inf
    need = {"robustness": max(floor, tie), "cost": max(floor, tie, reach)}

    def at_target():
        # Calibration tunes every system to the target, so two equally good systems
        # each fail at about 1 - target and disagree by chance on some messages.
        # Smallest n whose expected discordances, equal each way, still pass.
        rate = target * (1 - target)
        if margin <= 0 or rate <= 0:
            return None
        low, high = floor, 10**7
        if discordance_lower(round(high * rate), round(high * rate), high, a) < -margin:
            return None
        while low < high:
            mid = (low + high) // 2
            d = round(mid * rate)
            low, high = (mid + 1, high) if discordance_lower(d, d, mid, a) < -margin else (low, mid)
        return low

    def favorable_needed(n):
        # Robustness also needs a significant improvement in some condition.
        if discordance_lower(n, 0, n, better) <= 0:
            return None
        low, high = 1, n  # the lower bound increases with favorable pairs
        while low < high:
            mid = (low + high) // 2
            low, high = (mid + 1, high) if discordance_lower(mid, 0, n, better) <= 0 else (low, mid)
        return low

    modalities = MODALITIES if track == "mixed" else (track,)
    result = {
        "primary": primary,
        "comparisons": comparison_count(cfg, track),
        "alpha_per_comparison": a,
        "alpha_better_somewhere": better,
        "groups_needed": {k: (v if math.isfinite(v) else None) for k, v in need.items()},
        "groups_needed_when_both_at_target": at_target(),
        "modalities": {},
        "assumption": (
            "groups_needed is the best case: no failures and no unfavorable pairs. "
            "groups_needed_when_both_at_target assumes two equally good systems that each "
            "fail independently at 1 - target_success, as calibration makes them; plan for it."
        ),
    }
    if not math.isfinite(need[primary]):
        result["problem"] = (
            "noninferiority_margin 0 (or target_success 1) cannot be shown from tied perfect results"
        )
    for modality in modalities:
        have = (groups or {}).get(modality)
        entry = {"groups_available": have}
        if have is not None:
            entry["feasible"] = have >= need[primary]
            realistic = result["groups_needed_when_both_at_target"]
            entry["feasible_when_both_at_target"] = realistic is not None and have >= realistic
            if have > 0:
                entry["favorable_pairs_needed_for_robustness"] = favorable_needed(have)
        result["modalities"][modality] = entry
    return result
