"""Stop early when the claim can no longer hold, using the final assessment's own rules.

Stopping for failure cannot create a false positive: a stopped run can never support a
claim. Only unfavorable results stop a run, so nothing is optional-stopped toward a win.
"""

from collections import defaultdict

from .core import MODALITIES
from .metrics import binomial_lower
from .protocol import CLAIM_DEFAULTS
from .report import attestation_gaps, frozen_tests, judge, judge_blocks, protocol_gaps
from .statistics import claim_scope, competitors, discordance_lower, summarize


def modalities_of(track):
    return MODALITIES if track == "mixed" else (track,)


def pending_evidence(cfg):
    """Independent evidence still missing; report --attestation can supply it after the run,
    so it never stops a fail-fast run."""
    return attestation_gaps(cfg)


def preflight(cfg, track):
    """What already blocks any established status and no later evidence can fix."""
    problems = protocol_gaps(cfg, modalities_of(track))
    registered = defaultdict(set)
    for p in cfg["profiles"]:
        if p["role"] == "baseline":
            for m in p.get("modalities", MODALITIES):
                registered[m].add(p["family"])
    for m in modalities_of(track):
        missing = sorted(competitors(cfg, m) - registered[m])
        if missing:
            problems.append(f"{m}: required baseline families are not registered: {missing}")
    if cfg["claims"].get("bootstrap_replicates", 20000) * cfg["claims"].get("alpha", 0.05) < 10:
        problems.append("bootstrap tail resolution insufficient for alpha")
    return problems


def label(comparison):
    cp, bp = comparison["candidate"], comparison["baseline"]
    return (
        f"{cp['family']} vs {bp['family']}, {cp['modality']}/{cp['condition']}, "
        f"session {cp['session']}, budget {cp['budget']:g}"
    )


def describe(comparison, primary, margin):
    """Why one comparison fails, in terms a person can act on."""
    name = label(comparison)
    bounds = comparison["robustness_bounds"]
    if primary == "cost":
        return (
            f"{name}: cost claim fails (target bound "
            f"{comparison['candidate_success_lower']:.4f}, saving bound "
            f"{comparison['fractional_cost_saving_lower']:+.2%}, delivery bound "
            f"{comparison['success_difference_lower']:+.4f})"
        )
    if comparison.get("no_size_fit"):
        return f"{name}: size: every candidate profile is bigger than this competitor's choice"
    guard = comparison.get("robustness_size_guard")
    if guard and not guard["met"]:
        return (
            f"{name}: size: no candidate profile is safely under this competitor's size "
            f"(best saving {guard['saving']:+.2%}, needs at least {guard['needed']:+.2%}; "
            f"profile {comparison['robustness_candidate_profile']})"
        )
    if bounds["success_difference_lower"] < -margin:
        return (
            f"{name}: delivery: bound {bounds['success_difference_lower']:+.4f} is below "
            f"-{margin} (profile {comparison['robustness_candidate_profile']}, "
            f"{bounds.get('paired_sentinel_favorable')} favorable, "
            f"{bounds.get('paired_sentinel_unfavorable')} unfavorable of {bounds.get('groups')})"
        )
    return (
        f"{name}: size: saving bound {bounds['fractional_cost_saving_lower']:+.2%} is below "
        f"the allowed increase (profile {comparison['robustness_candidate_profile']})"
    )


def problems_from(comparisons, cfg):
    """Failures that already decide the primary claim."""
    cl = cfg["claims"]
    primary = cl.get("primary", CLAIM_DEFAULTS["primary"])
    margin = cl.get("noninferiority_margin", CLAIM_DEFAULTS["noninferiority_margin"])
    conditions = len(claim_scope(cfg)[0])
    problems = []
    if primary == "cost":
        problems += [describe(c, primary, margin) for c in comparisons if not c["supported"]]
    else:
        problems += [
            describe(c, primary, margin) for c in comparisons if not c["robustness_noninferior"]
        ]
    blocks, cost_silent_ok = judge_blocks(comparisons, cl)
    for block in blocks:
        name = (
            f"{block['candidate']} vs {block['baseline']}, {block['modality']}, "
            f"session {block['session']}, budget {block['budget']:g}"
        )
        silent = block["silent_errors"]
        if primary == "robustness" and silent["worse"]:
            problems.append(
                f"{name}: silent errors: {silent['candidate_only']} wrong messages accepted only "
                f"by the candidate, {silent['baseline_only']} only by the competitor, in "
                f"{silent['trials']} trials"
            )
        # "Better somewhere" can only fail once every condition of the block is judged.
        if (
            primary == "robustness"
            and block["conditions_judged"] == conditions
            and block["noninferior_in_every_condition"]
            and not block["significantly_better_in"]
        ):
            problems.append(f"{name}: significantly better in no condition")
    if primary == "cost" and not cost_silent_ok:
        problems.append("silent errors: the candidate accepts more wrong messages than a competitor")
    return problems


def project(comparison, final_groups, cfg):
    """What the final test would conclude if it looked just like this smaller sample."""
    cl = cfg["claims"]
    alpha = cl.get("alpha", 0.05)
    margin = cl.get("noninferiority_margin", CLAIM_DEFAULTS["noninferiority_margin"])
    better_alpha = alpha / max(1, len(claim_scope(cfg)[0]))
    allowance = cl.get("max_size_increase", 0.0)
    bounds = comparison["robustness_bounds"]
    scale = final_groups / max(1, bounds["groups"])
    favorable = round(bounds["paired_sentinel_favorable"] * scale)
    unfavorable = round(bounds["paired_sentinel_unfavorable"] * scale)
    delivery = discordance_lower(favorable, unfavorable, final_groups, alpha)
    guard = comparison["robustness_size_guard"]
    if comparison["robustness_selection"] == "size_matched":
        size_ok = bool(guard and guard["met"])
    else:
        # Nothing fit under the competitor; its fallback pick is judged on its point saving.
        size_ok = bounds["fractional_cost_saving"] >= -allowance
        comparison["no_size_fit"] = not size_ok
    size_ok = size_ok and comparison["robustness_within_budget"]
    comparison["robustness_noninferior"] = delivery >= -margin and size_ok
    comparison["robustness_better"] = (
        discordance_lower(favorable, unfavorable, final_groups, better_alpha) > 0 and size_ok
    )
    bounds["success_difference_lower"] = delivery
    bounds["better_difference_lower"] = discordance_lower(
        favorable, unfavorable, final_groups, better_alpha
    )
    success = round(comparison["candidate_sentinel_success"] * final_groups)
    comparison["candidate_success_lower"] = binomial_lower(success, final_groups, alpha)
    cost_favorable = round(comparison["paired_sentinel_favorable"] * scale)
    cost_unfavorable = round(comparison["paired_sentinel_unfavorable"] * scale)
    comparison["success_difference_lower"] = discordance_lower(
        cost_favorable, cost_unfavorable, final_groups, alpha
    )
    comparison["fractional_cost_saving_lower"] = comparison["fractional_cost_saving"]
    comparison["supported"] = (
        comparison["candidate_success_lower"] >= cl["target_success"]
        and comparison["success_difference_lower"] >= -margin
        and comparison["fractional_cost_saving_lower"] >= cl.get("min_saving", 0.01)
        and comparison["budget_met"]
    )
    # Silent counts scale with the final run's trials.
    ratio = scale * len(cfg["test_seeds"]) / max(1, len(cfg["calibration_seeds"]))
    for key in ("silent_errors", "robustness_silent_errors"):
        comparison[key] = {k: round(v * ratio) for k, v in comparison[key].items()}
    return comparison


def projected_problems(lock, rows, final_groups, summary):
    """Would a final run that looks like these results fail? Used before any holdout is spent."""
    cfg = lock["config"]
    lookup = defaultdict(list)
    for r in rows:
        lookup[(r["profile"], r["modality"], r["condition"])].append(r)
    summary = {(r["profile"], r["modality"], r["condition"]): r for r in summary}
    comparisons, problems = [], []
    tests, _ = frozen_tests(lock)
    for cp, bp, rp in tests:
        cells = [(p["profile"], p["modality"], p["condition"]) for p in (cp, bp, rp)]
        if not all(cell in lookup for cell in cells):
            continue
        # Enough replicates for the point estimates; bounds are projected below.
        comparison, why = judge(cp, bp, rp, lookup, summary, cfg, bootstrap=256)
        problems += [w for w in why if "lost" in w]
        if comparison is not None:
            comparisons.append(project(comparison, final_groups[cp["modality"]], cfg))
    return problems + problems_from(comparisons, cfg)


class FinalChecker:
    """Judge final comparisons as their cells complete, by the assessment's exact rules."""

    def __init__(self, lock):
        self.lock = lock
        self.cfg = lock["config"]
        self.tests = frozen_tests(lock)[0]
        self.lookup = defaultdict(list)
        self.summary = {}
        self.comparisons = []
        self.judged = set()
        self.reasons = []

    def add(self, rows):
        if not rows:
            return
        for r in rows:
            self.lookup[(r["profile"], r["modality"], r["condition"])].append(r)
        for s in summarize(rows, self.cfg["claims"].get("alpha", 0.05)):
            self.summary[(s["profile"], s["modality"], s["condition"])] = s

    def problems(self):
        for i, (cp, bp, rp) in enumerate(self.tests):
            cells = [(p["profile"], p["modality"], p["condition"]) for p in (cp, bp, rp)]
            if i in self.judged or not all(cell in self.lookup for cell in cells):
                continue
            comparison, why = judge(cp, bp, rp, self.lookup, self.summary, self.cfg)
            self.judged.add(i)
            self.reasons += [w for w in why if "lost" in w]
            if comparison is not None:
                self.comparisons.append(comparison)
        return sorted(set(self.reasons)) + problems_from(self.comparisons, self.cfg)
