"""Transparent result tables, paired scoped claims, and an offline interactive plot."""

import json
from collections import defaultdict
from pathlib import Path

from .core import MODALITIES, canonical, digest, filehash, load_json, seed, write_json
from .links import resolve as resolve_link
from .metrics import binomial_lower
from .protocol import CLAIM_DEFAULTS
from .statistics import (
    claim_scope,
    competitors,
    discordance_lower,
    frozen_cells,
    load_observations,
    paired_bound,
    power,
    silent_counts,
    summarize,
)

STATUS = {
    "cost": "SCOPED_HELDOUT_ADVANTAGE_SUPPORTED",
    "robustness": "SCOPED_HELDOUT_ROBUSTNESS_SUPPORTED",
}
# Channel parameter that sets the noise level, its default, and +1 if larger is noisier.
SEVERITY = {
    "awgn": ("esn0_db", 6, -1),
    "rayleigh": ("esn0_db", 6, -1),
    "bsc": ("p", 0, 1),
    "erasure": ("p", 0, 1),
    "fading": ("esn0_db", 6, -1),
    "ofdm": ("esn0_db", 6, -1),
}


def ladders(channels):
    """Group channels that differ only in noise level, least noisy first."""
    out = {}
    for c in channels:
        c = resolve_link(c)
        param = SEVERITY.get(c["name"], (None,))[0]
        rest = {k: v for k, v in c.items() if k not in ("id", param)}
        out.setdefault(canonical(rest), []).append(c)
    for group in out.values():
        if severity := SEVERITY.get(group[0]["name"]):
            param, default, sign = severity
            group.sort(key=lambda c: sign * c.get(param, default))
    return list(out.values())


def tolerance(cells, channels, target):
    """Noisiest level reached on each ladder before the first miss of the target.

    `tolerated` uses the observed success rate. `tolerated_confident` uses the
    unadjusted one-sided group lower bound, a diagnostic rather than a claim.
    """
    out = []
    for ladder in ladders(channels):
        point = confident = None
        point_open = confident_open = True
        levels = []
        for c in ladder:
            r = cells.get(c["id"])
            if r is None:
                point_open = confident_open = False
                levels.append({"channel": c["id"], "missing": True})
                continue
            point_open = point_open and r["success"] >= target
            confident_open = confident_open and r["success_lower"] >= target
            point = c["id"] if point_open else point
            confident = c["id"] if confident_open else confident
            levels.append(
                {
                    "channel": c["id"],
                    "profile": r["profile"],
                    "success": r["success"],
                    "success_lower": r["success_lower"],
                    "uses_mean": r["uses_mean"],
                }
            )
        out.append(
            {
                "ladder": [c["id"] for c in ladder],
                "tolerated": point,
                "tolerated_confident": confident,
                "levels": levels,
            }
        )
    return out


def noise_tolerance(summary, cfg, policies=None):
    """Per frozen family/budget/session with a plan, otherwise per development profile."""
    target = cfg["claims"]["target_success"]
    index = {(r["profile"], r["modality"], r["condition"]): r for r in summary}
    out = []
    if policies is None:
        systems = {(r["profile"], r["modality"]): r["role"] for r in summary}
        for (profile, modality), role in sorted(systems.items()):
            cells = {
                c["id"]: index[(profile, modality, c["id"])]
                for c in cfg["channels"]
                if (profile, modality, c["id"]) in index
            }
            out.append(
                {
                    "system": profile,
                    "role": role,
                    "modality": modality,
                    "ladders": tolerance(cells, cfg["channels"], target),
                }
            )
        return out
    slots = defaultdict(dict)
    for p in policies:
        key = (p["family"], p["role"], p["modality"], p["session"], p["budget"])
        if (p["profile"], p["modality"], p["condition"]) in index:
            slots[key][p["condition"]] = index[(p["profile"], p["modality"], p["condition"])]
    for (family, role, modality, session, budget), cells in sorted(
        slots.items(), key=lambda item: tuple(map(str, item[0]))
    ):
        out.append(
            {
                "system": family,
                "role": role,
                "modality": modality,
                "session": session,
                "budget": budget,
                "ladders": tolerance(cells, cfg["channels"], target),
            }
        )
    return out


ATTESTATION_FIELDS = (
    "independent_test_custody_reference",
    "population_definition",
    "independence_review_reference",
    "baseline_review_reference",
)


def attestation_gaps(cfg, attestation=None):
    """Missing independent evidence; it may also be supplied later with report --attestation."""
    evidence = {**{k: cfg.get(k) for k in ATTESTATION_FIELDS}, **(attestation or {})}
    reasons = []
    if not evidence["independent_test_custody_reference"]:
        reasons.append("independent final-test custody is not attested")
    if not evidence["population_definition"] or not evidence["independence_review_reference"]:
        reasons.append(
            "target population or group-independence justification is not independently reviewed"
        )
    if not evidence["baseline_review_reference"]:
        reasons.append("baseline coverage/currentness has no independent review reference")
    return reasons


def protocol_gaps(cfg, modalities):
    """Gaps frozen into the protocol itself; no later attestation can fill them."""
    reasons = []
    if not {p["family"] for p in cfg["profiles"] if p["role"] == "candidate"}:
        reasons.append("no candidate system registered")
    for m in modalities:
        if cfg["contracts"][m].get("objective") == "task" and not any(
            p["role"] == "baseline"
            and p.get("task_output_baseline", False)
            and m in p.get("modalities", [])
            for p in cfg["profiles"]
        ):
            reasons.append(f"{m}: missing compute-at-sender/task-output transmission baseline")
        if m in cfg["claims"].get("require_learned_baselines", []) and not any(
            p["role"] == "baseline"
            and (p.get("learned_codec", False) or p["family"].startswith("learned_"))
            and m in p.get("modalities", [])
            for p in cfg["profiles"]
        ):
            reasons.append(f"{m}: learned source-codec baseline coverage is missing")
        if cfg["contracts"][m].get("objective") == "task" and not cfg["contracts"][m].get(
            "task_scorer"
        ):
            reasons.append(f"{m}: missing frozen semantic task evaluator")
        if cfg["contracts"][m].get("objective") == "task" and not cfg["contracts"][m].get(
            "metric_validation_reference"
        ):
            reasons.append(f"{m}: task evaluator lacks independent metric-validation evidence")
    return reasons


def evidence_gaps(cfg, modalities, attestation=None):
    """Everything that blocks a status before anything runs."""
    return attestation_gaps(cfg, attestation) + protocol_gaps(cfg, modalities)


def frozen_tests(lock):
    """Every comparison of the claim as (cost pick, baseline, robustness pick)."""
    cfg = lock["config"]
    modalities = MODALITIES if lock["track"] == "mixed" else (lock["track"],)
    candidates = {p["family"] for p in cfg["profiles"] if p["role"] == "candidate"}
    # Size-matched candidate choices for robustness; plans without them keep the
    # cheapest-at-target choice for both claims.
    matched = {
        (p["family"], p["competitor"], p["modality"], p["condition"], p["session"], p["budget"]): p
        for p in lock.get("matched", [])
    }
    slots = {}
    for p in lock["selection"]:
        slots[(p["family"], p["modality"], p["condition"], p["session"], p["budget"])] = p
    tests, missing = [], []
    channels, budgets, sessions = claim_scope(cfg)
    for candidate in sorted(candidates):
        for m in modalities:
            for c in channels:
                for session in sessions:
                    for budget in budgets:
                        cp = slots.get((candidate, m, c["id"], session, budget))
                        for family in sorted(competitors(cfg, m)):
                            bp = slots.get((family, m, c["id"], session, budget))
                            if cp is None or bp is None:
                                missing.append(
                                    f"missing frozen candidate/baseline cell: {candidate}/{family}/{m}/{c['id']}"
                                )
                                continue
                            key = (candidate, family, m, c["id"], session, budget)
                            tests.append((cp, bp, matched.get(key, cp)))
    return tests, missing


def processing_deadline_losses(rows, deadline):
    """Correct messages lost to the deadline only because of CPU time on this machine."""
    return sum(
        r.get("deadline_met", True) is False
        and r.get("contract_success", False)
        and r["latency_ms"] - r["encode_ms"] - r["decode_ms"] <= deadline
        for r in rows
    )


def judge(cp, bp, rp, lookup, summary, cfg, bootstrap=None):
    """One comparison, final or early. Returns (comparison or None, reasons)."""
    cl = cfg["claims"]
    reasons = []
    alpha = cl.get("alpha", 0.05)
    better_alpha = alpha / max(1, len(claim_scope(cfg)[0]))
    bootstrap = bootstrap or cl.get("bootstrap_replicates", 20000)
    margin = cl.get("noninferiority_margin", CLAIM_DEFAULTS["noninferiority_margin"])
    ck = (cp["profile"], cp["modality"], cp["condition"])
    bk = (bp["profile"], bp["modality"], bp["condition"])
    ca, ba = lookup.get(ck, []), lookup.get(bk, [])
    if not ca or not ba:
        return None, ["incomplete final test cells"]
    cs = summary[ck]
    n = cs["independent_groups"]
    if n < cl.get("min_groups", 200):
        reasons.append(f"{ck}: insufficient independent groups")
    # Familywise confidence target on independent group sentinels, not repeated trials.
    gs = defaultdict(list)
    for r in ca:
        gs[r["group"]].append(r)
    chosen = [
        min(g, key=lambda r: seed("sentinel", r["sample_id"], r["seed"])) for g in gs.values()
    ]
    lower = binomial_lower(sum(r["success"] for r in chosen), len(chosen), alpha)
    result = paired_bound(ca, ba, cp["session"], alpha, bootstrap, better_alpha)
    within = cs["uses_mean"] + cs["state_bits"] / cp["session"] <= cp["budget"]
    noninferior = result["success_difference_lower"] >= -margin
    passed = (
        lower >= cl["target_success"]
        and noninferior
        and result["fractional_cost_saving_lower"] >= cl.get("min_saving", 0.01)
        and within
    )
    # Robustness compares the size-matched candidate choice when there is one.
    robust, rwithin, ra = result, within, ca
    if rp is not cp:
        rk = (rp["profile"], rp["modality"], rp["condition"])
        ra = lookup.get(rk, [])
        if not ra:
            return None, reasons + ["incomplete final test cells"]
        rs = summary[rk]
        robust = paired_bound(ra, ba, rp["session"], alpha, bootstrap, better_alpha)
        rwithin = rs["uses_mean"] + rs["state_bits"] / rp["session"] <= rp["budget"]
    # Not bigger: the paired cost increase stays within the declared allowance.
    allowance = cl.get("max_size_increase", 0.0)
    size_ok = rwithin and robust["fractional_cost_saving_lower"] >= -allowance
    size_rule = "paired"
    if (
        rwithin
        and not size_ok
        and bp.get("calibration_target_met") is False
        and bp.get("largest_feasible_cost") is not None
        and rp.get("selected_cost") is not None
    ):
        # A family that misses the target at every size fell back to its most
        # reliable in-budget option, whose size is arbitrary. Measure "bigger"
        # against the largest size it was offered: it could have spent that much.
        size_rule = "largest_offered"
        size_ok = rp["selected_cost"] <= bp["largest_feasible_cost"] * (1 + allowance)
    rnoninferior = robust["success_difference_lower"] >= -margin
    # Slow code on a slow machine must not count as the competitor's lost messages.
    deadline = cfg["contracts"][bp["modality"]].get("deadline_ms", float("inf"))
    losses = processing_deadline_losses(ba, deadline)
    if losses:
        reasons.append(
            f"{bp['modality']}/{bp['condition']}: competitor {bp['profile']} lost {losses} correct "
            "messages to the deadline through CPU time alone, which favors the candidate; "
            "raise deadline_ms or use a faster machine"
        )
    return {
        "candidate": cp,
        "baseline": bp,
        "candidate_success_lower": lower,
        "candidate_sentinel_success": sum(r["success"] for r in chosen) / len(chosen),
        "budget_met": within,
        "supported": passed,
        "robustness_noninferior": rnoninferior and size_ok,
        "robustness_better": robust["better_difference_lower"] > 0 and size_ok,
        "size_rule": size_rule,
        "robustness_selection": "size_matched" if rp is not cp else "cheapest_at_target",
        "robustness_candidate_profile": rp["profile"],
        "robustness_size_guard": rp.get("size_guard"),
        "robustness_within_budget": rwithin,
        "robustness_bounds": {
            **{
                k: robust[k]
                for k in (
                    "success_difference_lower",
                    "better_difference_lower",
                    "fractional_cost_saving_lower",
                )
            },
            **{
                k: robust.get(k)
                for k in (
                    "fractional_cost_saving",
                    "groups",
                    "paired_sentinel_favorable",
                    "paired_sentinel_unfavorable",
                )
            },
        },
        "silent_errors": silent_counts(ca, ba),
        "robustness_silent_errors": silent_counts(ra, ba),
        "baseline_deadline_losses": losses,
        **result,
    }, reasons


def silent_worse(comparisons, key, cl, blocks):
    """Pooled across a block's conditions: is the candidate proven to accept more wrong messages?

    Noise is independent across trials and conditions, and such errors are too rare for
    one bound per condition to see, so this one pools trials. Each block must pass.
    """
    counts = {"candidate_only": 0, "baseline_only": 0, "trials": 0}
    for r in comparisons:
        for k in counts:
            counts[k] += r[key][k]
    bound = discordance_lower(
        counts["candidate_only"],
        counts["baseline_only"],
        max(1, counts["trials"]),
        cl.get("alpha", 0.05) / max(1, blocks),
    )
    allowed = cl.get("max_silent_error_increase", 0.0)
    return {**counts, "increase_lower": bound, "allowed": allowed, "worse": bound > allowed}


def judge_blocks(comparisons, cl):
    """Robustness per budget across the noise conditions, and the cost claim's silent check.

    Never worse or bigger in any condition, significantly more successful in at
    least one, and not proven to accept more wrong messages.
    """
    by_budget = defaultdict(list)
    for r in comparisons:
        cp, bp = r["candidate"], r["baseline"]
        by_budget[(cp["family"], cp["modality"], cp["session"], cp["budget"], bp["family"])].append(
            r
        )
    robustness = []
    cost_silent = []
    for (candidate, modality, session, budget, baseline), rr in sorted(
        by_budget.items(), key=lambda item: tuple(map(str, item[0]))
    ):
        everywhere = all(r["robustness_noninferior"] for r in rr)
        better = sorted(r["candidate"]["condition"] for r in rr if r["robustness_better"])
        silent = silent_worse(rr, "robustness_silent_errors", cl, len(by_budget))
        cost_silent.append(silent_worse(rr, "silent_errors", cl, len(by_budget)))
        robustness.append(
            {
                "candidate": candidate,
                "baseline": baseline,
                "modality": modality,
                "session": session,
                "budget": budget,
                "noninferior_in_every_condition": everywhere,
                "worse_or_bigger_in": sorted(
                    r["candidate"]["condition"] for r in rr if not r["robustness_noninferior"]
                ),
                "significantly_better_in": better,
                "conditions_judged": len(rr),
                "silent_errors": silent,
                "supported": everywhere and bool(better) and not silent["worse"],
            }
        )
    return robustness, not any(s["worse"] for s in cost_silent)


def assess(rows, plan, doctor=None, attestation=None):
    lock = plan["selection"]
    cfg = lock["config"]
    cl = cfg["claims"]
    modalities = MODALITIES if lock["track"] == "mixed" else (lock["track"],)
    reasons = evidence_gaps(cfg, modalities, attestation)
    comparisons = []
    if any(r["clean_broken"] for r in rows):
        reasons.append("clean-channel adapter or reconstruction failures")
    if any(r["provenance"] != "real" for r in rows):
        reasons.append("synthetic or unspecified data provenance")
    if not doctor or doctor.get("environment") != lock["snapshot"]["environment"]:
        reasons.append("missing qualification report for this exact environment")
    required = set(cl.get("required_families", ("ldpc5g", "polar5g", "conv", "turbo", "rs")))
    for m in modalities:
        present = {r["family"] for r in rows if r["modality"] == m and r["role"] == "baseline"}
        if not required <= present:
            reasons.append(f"{m}: missing required baseline families {sorted(required - present)}")
    lookup = {(r["profile"], r["modality"], r["condition"]): [] for r in rows}
    for r in rows:
        lookup[(r["profile"], r["modality"], r["condition"])].append(r)
    summary = {(r["profile"], r["modality"], r["condition"]): r for r in summarize(rows)}
    # A system that ignores the channel must not satisfy the contract.
    for r in summary.values():
        if r["role"] == "control" and r["success"] >= cl["target_success"]:
            reasons.append(
                f"{r['modality']}/{r['condition']}: control {r['profile']} meets the reliability "
                "target without using the channel; the quality contract is too permissive"
            )
    tests, missing = frozen_tests(lock)
    reasons.extend(missing)
    final_groups = defaultdict(set)
    for r in rows:
        final_groups[r["modality"]].add(r["group"])
    sizing = power(cfg, lock["track"], {m: len(g) for m, g in final_groups.items()})
    for m, entry in sizing["modalities"].items():
        if entry.get("feasible") is False:
            reasons.append(
                f"{m}: {entry['groups_available']} independent final groups; the primary claim "
                f"needs at least {sizing['groups_needed'][sizing['primary']]} for "
                f"{sizing['comparisons']} comparisons"
            )
    # Every comparison must pass, so each is tested at alpha (intersection-union).
    # "Better in at least one condition" is a union across the scoped conditions.
    alpha = cl.get("alpha", 0.05)
    bootstrap = cl.get("bootstrap_replicates", 20000)
    if tests and bootstrap * alpha < 10:
        reasons.append(
            "bootstrap tail resolution insufficient for alpha; increase bootstrap_replicates"
        )
    for cp, bp, rp in tests:
        comparison, why = judge(cp, bp, rp, lookup, summary, cfg, bootstrap)
        reasons.extend(why)
        if comparison is not None:
            comparisons.append(comparison)
    robustness, cost_silent_ok = judge_blocks(comparisons, cl)
    decided = {
        "cost": bool(comparisons) and cost_silent_ok and all(r["supported"] for r in comparisons),
        "robustness": bool(robustness) and all(r["supported"] for r in robustness),
    }
    primary = cl.get("primary", CLAIM_DEFAULTS["primary"])
    decisions = {
        kind: {
            "status": STATUS[kind] if ok and not reasons else "NOT_ESTABLISHED",
            "primary": kind == primary,
        }
        for kind, ok in decided.items()
    }
    decisions["cost"]["question"] = (
        "At each noise condition and budget, does the candidate reach the reliability "
        "target at a meaningfully lower cost than every competitor?"
    )
    decisions["robustness"]["question"] = (
        "At each size budget, is the candidate never worse or bigger than a competitor "
        "in any noise condition, and significantly more successful in at least one?"
    )
    return {
        "status": decisions[primary]["status"],
        "primary": primary,
        "decisions": decisions,
        "reasons": sorted(set(reasons)),
        "comparisons": comparisons,
        "robustness": robustness,
        "sample_size": sizing,
        "familywise_alpha": cl.get("alpha", 0.05),
        "comparison_count": len(tests),
        "claim_scope": "Only registered implementations, declared workload population, quality contracts, channel assumptions, session lengths and resource budgets. Never every existing or future method.",
        "deployment_validation": "NOT_CERTIFIED: simulated channel success is not proof of real deployment equivalence. Requires measured channel/traffic validation and independent replication.",
    }


def portfolio(summary, policies, weights, session, budget, condition):
    """Mixed traffic weights cannot hide a failed modality or amortize state incorrectly."""
    families = sorted({p["family"] for p in policies})
    out = []
    index = {(r["profile"], r["modality"], r["condition"]): r for r in summary}
    for family in families:
        selected = [
            p
            for p in policies
            if p["family"] == family
            and p["session"] == session
            and p["budget"] == budget
            and p["condition"] == condition
        ]
        if {p["modality"] for p in selected} != set(weights):
            continue
        rr = [(p["modality"], index[(p["profile"], p["modality"], condition)]) for p in selected]
        # Each modality dictionary is needed once per mixed session, not multiplied by its frequency.
        unique_states = {
            r.get("state_sha256", str(i)): r.get("model_state_bits", r["state_bits"])
            for i, (_, r) in enumerate(rr)
        }
        state = sum(unique_states.values()) + sum(r.get("negotiation_bits", 0) for _, r in rr)
        out.append(
            {
                "family": family,
                "condition": condition,
                "session": session,
                "budget": budget,
                "success_weighted": sum(weights[m] * r["success"] for m, r in rr),
                "uses_per_message": sum(weights[m] * r["uses_mean"] for m, r in rr)
                + state / session,
                "worst_modality_success": min(r["success"] for _, r in rr),
                "portfolio_state_bits": state,
                "members": selected,
                "interpretation": "Heterogeneous independent-message workload. No cross-modal fusion score, concurrent-queue contention,  is claimed.",
            }
        )
    return out


def load_attestation(path):
    """Independent review evidence supplied after sealing, kept visible in claims.json."""
    doc = load_json(path)
    unknown = set(doc) - set(ATTESTATION_FIELDS)
    if unknown:
        raise ValueError(f"unknown attestation fields {sorted(unknown)}")
    if any(not isinstance(v, str) or not v.strip() for v in doc.values()):
        raise ValueError("attestation fields must be nonempty text naming the evidence")
    return doc


def report(run_dir, plan_path=None, doctor_path=None, config=None, attestation_path=None):
    out = Path(run_dir)
    if (out / "STOPPED_EARLY.json").exists():
        raise ValueError(
            f"{out} stopped early and is incomplete: no claim can be made from it; "
            f"see {out / 'STOPPED_EARLY.json'}"
        )
    rows = load_observations(out / "observations.jsonl")
    source = load_json(plan_path)["selection"]["config"] if plan_path else config
    summary = summarize(rows, (source or {}).get("claims", {}).get("alpha", 0.05))
    claims = None
    portfolios = []
    tolerance_rows = None
    if plan_path:
        plan = load_json(plan_path)
        core_plan = {k: v for k, v in plan.items() if k != "sha256"}
        if digest(core_plan) != plan["sha256"]:
            raise ValueError("plan checksum mismatch")
        provenance = load_json(out / "provenance.json")
        if provenance["plan_sha256"] != plan["sha256"] or provenance[
            "observations_sha256"
        ] != filehash(out / "observations.jsonl"):
            raise ValueError("final observations/provenance mismatch")
        if any(row["phase"] != "final" for row in rows):
            raise ValueError("development/calibration rows cannot be certified as a final test")
        from .data import read_manifest

        track = plan["selection"]["track"]
        modalities = MODALITIES if track == "mixed" else (track,)
        final_samples = read_manifest(plan["final_path"], modalities, load=False)
        cfg0 = plan["selection"]["config"]
        # Every frozen cell × final sample × seed exactly once. Checked as "all in the
        # expected domain, no duplicates, right count" to keep memory low.
        samples = defaultdict(set)
        for sample in final_samples:
            samples[sample["modality"]].add(sample["id"])
        seeds = set(cfg0["test_seeds"])
        frozen = {
            profile: {m: set(conditions) for m, conditions in cells.items() if m in modalities}
            for profile, cells in frozen_cells(plan["selection"]).items()
        }
        expected = sum(
            len(samples[m]) * len(conditions) * len(seeds)
            for cells in frozen.values()
            for m, conditions in cells.items()
        )
        seen = defaultdict(set)
        for r in rows:
            cell = seen[(r["profile"], r["modality"], r["condition"], r["seed"])]
            if (
                r["condition"] not in frozen.get(r["profile"], {}).get(r["modality"], ())
                or r["sample_id"] not in samples[r["modality"]]
                or r["seed"] not in seeds
                or r["sample_id"] in cell
            ):
                raise ValueError("missing, duplicated, or unexpected final observations")
            cell.add(r["sample_id"])
        del seen
        if len(rows) != expected:
            raise ValueError("missing, duplicated, or unexpected final observations")
        attestation = load_attestation(attestation_path) if attestation_path else None
        claims = assess(rows, plan, load_json(doctor_path) if doctor_path else None, attestation)
        if attestation:
            claims["attestation"] = {
                "supplied_after_sealing": attestation,
                "sha256": filehash(attestation_path),
            }
        cfg = plan["selection"]["config"]
        tolerance_rows = noise_tolerance(summary, cfg, plan["selection"]["selection"])
        if plan["selection"]["track"] == "mixed":
            for session in cfg["session_lengths"]:
                for budget in cfg["budgets"]:
                    for channel in cfg["channels"]:
                        portfolios.extend(
                            portfolio(
                                summary,
                                plan["selection"]["selection"],
                                cfg["mixed_weights"],
                                session,
                                budget,
                                channel["id"],
                            )
                        )
    write_json(
        out / "claims.json",
        claims or {"status": "DEVELOPMENT_ONLY; no sealed test plan supplied"},
    )
    write_json(out / "mixed_portfolios.json", portfolios)
    if tolerance_rows is None and config is not None:
        tolerance_rows = noise_tolerance(summary, config)
    write_json(out / "noise_tolerance.json", tolerance_rows or [])
    table = "| Profile | Track | Channel | Trials / groups | Task/fidelity pass | Mean real channel uses | Silent errors |\n|---|---|---|---:|---:|---:|---:|\n"
    for r in summary:
        table += f"| {r['profile']} | {r['modality']} | {r['condition']} | {r['trials']} / {r['independent_groups']} | {r['success']:.2%} | {r['uses_mean']:.1f} | {r['silent_errors']} |\n"
    text = (
        "# Evaluation report\n\n"
        + table
        + "\nCosts include full encoded framing, padding, protection, pilots, retries and declared reliable feedback. Shared state is separately recorded and included in budget/claim comparisons for each preregistered session length. State bootstrap transfer is modeled with shortened RS overhead; its actual successful delivery has not been measured.\n\n"
    )
    text += "These results are reconstruction-fidelity results unless a frozen task evaluator is configured. SSIM, PSNR, character error and waveform SNR do not establish preserved application meaning.\n\n"
    text += "Conditional channel assumptions: BSC/AWGN parameters are known at the receiver; burst state is hidden; Rayleigh uses charged pilot-based amplitude estimates; packet boundaries are known. Burst evolution persists within a message and retries, not across unrelated messages. ACK feedback, when enabled, is ideal reliable control with explicitly charged coded bits.\n\n"
    if tolerance_rows:
        text += "## Noise tolerance\n\nOn each set of channels that differ only in noise level, the noisiest level a system reached before first missing the reliability target. Final runs use each family's frozen per-condition choice at that budget and session length.\n\n"
        text += "| System | Track | Budget / session | Noise levels, least to most noisy | Survives up to | Mean uses there | Confidently |\n|---|---|---|---|---|---:|---|\n"
        for t in tolerance_rows:
            scope = f"{t['budget']:g} / {t['session']}" if "budget" in t else "development"
            for ladder in t["ladders"]:
                if len(ladder["ladder"]) > 1:
                    uses = next(
                        (
                            f"{lv['uses_mean']:.1f}"
                            for lv in ladder["levels"]
                            if lv["channel"] == ladder["tolerated"]
                        ),
                        "-",
                    )
                    text += f"| {t['system']} | {t['modality']} | {scope} | {', '.join(ladder['ladder'])} | {ladder['tolerated'] or 'none'} | {uses} | {ladder['tolerated_confident'] or 'none'} |\n"
        text += "\n"
    if claims:
        text += "Claim status: **" + claims["status"] + "** (primary claim: " + claims["primary"] + ")\n\n"
        for kind, decision in claims["decisions"].items():
            text += f"- {kind}: {decision['status']}. {decision['question']}\n"
        text += "\n"
        text += (
            "\n".join("- " + r for r in claims["reasons"])
            + "\n\n"
            + claims["claim_scope"]
            + "\n\n"
            + claims["deployment_validation"]
            + "\n"
        )
    else:
        text += "Development data only. No final-test or superiority claim is supported.\n"
    text += "\nMixed mode uses a fixed, declared traffic mix of independent messages with per-modality baseline routing. It is not a benchmark of cross-modal fusion, joint semantic context or simultaneous link contention. Every modality remains visible.\n"
    (out / "report.md").write_text(text)
    # Offline interactive scatter/table with selector. No web server required.
    doc = """<!doctype html><html><head><meta charset="utf-8"><style>:root{font-family:var(--font-sans,system-ui)}body{color:var(--foreground,#ddd)}select{padding:6px;margin:4px}svg{width:100%;height:330px}table{border-collapse:collapse;width:100%;font-size:12px}td,th{padding:7px;text-align:left;border-bottom:1px solid var(--border,#555)}p{font-size:13px}text{fill:var(--foreground,#ddd);font-size:11px}</style></head><body><h3>Measured recovery and transmission cost</h3><p>Per-message real channel uses, including data framing, FEC, padding, pilots and retries. Provisioning is separate on this plot and included in the claim checks. Results only apply to the declared workload and channel assumptions.</p><select id="mod"></select><select id="chan"></select><svg id="plot" viewBox="0 0 720 330"></svg><table id="table"></table><p>Hover points for profile names. A good fidelity score does not certify semantic task success. Inspect claims.json for missing evidence and report.md for costs and assumptions.</p><script>const rows=DATA;const a=document.getElementById('mod'),b=document.getElementById('chan');for(const [node,key] of [[a,'modality'],[b,'condition']])for(const v of [...new Set(rows.map(r=>r[key]))]){const o=document.createElement('option');o.value=o.textContent=v;node.append(o)}function draw(){const rr=rows.filter(r=>r.modality===a.value&&r.condition===b.value);const max=Math.max(1,...rr.map(r=>r.uses_mean))*1.1;let svg='';for(const y of [0,.5,1])svg+=`<line x1="55" x2="690" y1="${270-y*220}" y2="${270-y*220}" stroke="gray"/><text x="5" y="${274-y*220}">${y*100}%</text>`;for(const r of rr)svg+=`<circle cx="${55+r.uses_mean/max*620}" cy="${270-r.success*220}" r="6" fill="${r.role==='candidate'?'var(--chart-2,#fa7)':'var(--chart-1,#6bc)'}"><title>${r.profile.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}: ${r.uses_mean.toFixed(1)} uses, ${(r.success*100).toFixed(2)}% pass</title></circle>`;svg+='<text x="220" y="320">Real channel uses per message</text>';document.getElementById('plot').innerHTML=svg;const table=document.getElementById('table');table.replaceChildren();for(const row of [['Profile','Pass','Uses','p95 latency ms'],...rr.map(r=>[r.profile,(100*r.success).toFixed(2)+'%',r.uses_mean.toFixed(1),r.latency_ms_p95.toFixed(1)])]){const tr=document.createElement('tr');for(const x of row){const td=document.createElement('td');td.textContent=x;tr.append(td)}table.append(tr)}}a.onchange=b.onchange=draw;draw();</script></body></html>"""
    # Escape script terminators supplied by adapter/profile ids.
    doc = doc.replace("DATA", json.dumps(summary).replace("<", "\\u003c"))
    (out / "report.html").write_text(doc)
    return summary, claims
