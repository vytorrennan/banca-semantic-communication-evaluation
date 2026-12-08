"""The size safety gap: picks from calibration must survive the final 'not bigger' check."""

import numpy as np
import pytest

from sembench.runner import size_matched
from sembench.statistics import paired_bound, size_guard


def bound(candidate, baseline):
    rows = ([], [])
    for i, costs in enumerate(zip(candidate, baseline)):
        for side, uses in zip(rows, costs):
            side.append(
                {
                    "sample_id": str(i),
                    "seed": 1,
                    "group": str(i),
                    "success": True,
                    "uses": float(uses),
                    "state_bits": 0,
                }
            )
    return paired_bound(*rows, 100, 0.05, 1000)["fractional_cost_saving_lower"]


def draw(rng, n, saving, shape):
    """Skewed message sizes in whole code blocks, with candidate blocks of another size."""
    length = rng.lognormal(5, shape, n)
    baseline = np.ceil(length / 64) * 128
    candidate = np.ceil(length / 48) * 96 * (1 + rng.normal(0, 0.03, n))
    return candidate * baseline.mean() * (1 - saving) / candidate.mean(), baseline


@pytest.mark.parametrize("shape", [0.4, 0.7, 1.1])
def test_only_edge_profiles_fail_and_the_guard_keeps_them_out(shape):
    rng = np.random.default_rng(int(shape * 10))
    cl = {"alpha": 0.05, "size_guard_risk": 0.05}
    # Attempt 3 of the text track: true size equal to the competitor's.
    edge = [bound(*draw(rng, 999, 0.0, shape)) >= 0 for _ in range(6)]
    assert sum(edge) <= 1
    passes = chosen = 0
    for saving in np.linspace(0.0, 0.2, 9):
        for _ in range(4):
            c_cal, b_cal = draw(rng, 400, saving, shape)
            if size_guard(c_cal, b_cal, 999, 100, cl)["met"]:
                chosen += 1
                passes += bound(*draw(rng, 999, saving, shape)) >= 0
    assert chosen >= 8  # a real saving does qualify
    assert passes == chosen  # and nothing it qualified failed on fresh data


def test_identical_sizes_need_no_gap():
    costs = np.array([100.0, 200.0, 300.0])
    guard = size_guard(costs, costs, 999, 10, {})
    assert guard["spread"] == 0 and guard["met"]


def test_preregistered_allowance_narrows_the_gap_only_by_itself():
    rng = np.random.default_rng(1)
    c, b = draw(rng, 400, 0.0, 0.7)
    strict = size_guard(c, b, 999, 100, {})
    allowed = size_guard(c, b, 999, 100, {"max_size_increase": 0.5})
    assert not strict["met"] and allowed["met"]
    assert allowed["needed"] == pytest.approx(strict["needed"] - 0.5)


def rows_for(profile, costs, condition="awgn-0"):
    return [
        {
            "profile": profile,
            "modality": "text",
            "condition": condition,
            "group": f"g{i:04d}",
            "uses": float(c),
        }
        for i, c in enumerate(costs)
    ]


def summary_row(profile, family, role, costs, success):
    return {
        "profile": profile,
        "family": family,
        "role": role,
        "modality": "text",
        "condition": "awgn-0",
        "uses_mean": float(np.mean(costs)),
        "state_bits": 0,
        "success": success,
        "clean_failures": 0,
    }


def policy(cost):
    return {
        "family": "ldpc5g",
        "role": "baseline",
        "profile": "ldpc",
        "modality": "text",
        "condition": "awgn-0",
        "session": 100,
        "budget": 1e9,
        "calibration_target_met": True,
        "selected_cost": cost,
        "largest_feasible_cost": cost,
    }


def candidate_policy():
    return {**policy(1), "family": "mine", "role": "candidate", "profile": "edge"}


def test_selection_skips_the_edge_profile_and_records_the_guard():
    rng = np.random.default_rng(3)
    b = np.ceil(rng.lognormal(5, 0.7, 400) / 64) * 128
    edge = b * 0.999 + rng.normal(0, 30, 400)  # more reliable, but no real saving
    safe = b * 0.7 + rng.normal(0, 3, 400)
    summary = [
        summary_row("edge", "mine", "candidate", edge, 1.0),
        summary_row("safe", "mine", "candidate", safe, 0.995),
        summary_row("ldpc", "ldpc5g", "baseline", b, 0.99),
    ]
    rows = rows_for("edge", edge) + rows_for("safe", safe) + rows_for("ldpc", b)
    policies = [candidate_policy(), policy(float(b.mean()))]
    [m] = size_matched(policies, summary, {"claims": {}}, rows, {"text": 999})
    assert m["profile"] == "safe"
    assert m["size_guard"]["met"] and m["size_guard"]["assumed_final_groups"] == 999


def test_nothing_safe_keeps_the_likeliest_and_says_so():
    rng = np.random.default_rng(4)
    b = np.ceil(rng.lognormal(5, 0.7, 400) / 64) * 128
    near = b * 0.998 + rng.normal(0, 30, 400)
    summary = [
        summary_row("near", "mine", "candidate", near, 1.0),
        summary_row("ldpc", "ldpc5g", "baseline", b, 0.99),
    ]
    rows = rows_for("near", near) + rows_for("ldpc", b)
    [m] = size_matched(
        [candidate_policy(), policy(float(b.mean()))], summary, {"claims": {}}, rows, {"text": 999}
    )
    assert m["profile"] == "near" and not m["size_guard"]["met"]


def test_competitor_missing_target_needs_no_gap():
    # It is measured against the largest size it was offered, by calibration costs.
    rng = np.random.default_rng(5)
    b = np.ceil(rng.lognormal(5, 0.7, 400) / 64) * 128
    c = b * 1.2
    summary = [
        summary_row("mine-big", "mine", "candidate", c, 1.0),
        summary_row("ldpc", "ldpc5g", "baseline", b, 0.5),
    ]
    rows = rows_for("mine-big", c) + rows_for("ldpc", b)
    fallback = {**policy(float(b.mean())), "calibration_target_met": False}
    fallback["largest_feasible_cost"] = float(c.mean()) * 1.5
    [m] = size_matched([candidate_policy(), fallback], summary, {"claims": {}}, rows, {"text": 999})
    assert m["profile"] == "mine-big" and m["size_guard"]["met"]


def test_a_cost_that_never_varied_must_cover_jumps_calibration_did_not_see():
    # The GHCN final: every calibration record fit one 1280-use frame, the saving was 6 uses.
    edge = size_guard(np.full(758, 1633.76), np.full(758, 1639.76), 1000, 420, {})
    assert not edge["met"]
    assert edge["unseen_jumps"]["rate"] == pytest.approx(1 - (0.05 / 420) ** (1 / 758))
    assert 0.015 < edge["needed"] < 0.02
    roomy = size_guard(np.full(758, 1590.0), np.full(758, 1639.76), 1000, 420, {})
    assert roomy["met"]
    # A cost that varied is measured by its spread, as before.
    rng = np.random.default_rng(6)
    c, b = draw(rng, 400, 0.1, 0.7)
    assert "unseen_jumps" not in size_guard(c, b, 999, 100, {})


def test_guard_picks_from_a_constant_calibration_survive_rare_frame_jumps():
    # Whole frames: almost every message fits one, a few need a second. Calibration may see
    # none of them; whatever the guard then lets through must pass on fresh final data.
    rng = np.random.default_rng(7)
    baseline = np.full(1264, 1600.0)
    chosen = passes = 0
    for saving in (0.002, 0.004, 0.01, 0.02, 0.03, 0.05) * 3:
        for rate in (0.0005, 0.001, 0.003):
            frame = 1600.0 * (1 - saving) / (1 + rate)
            calibration = frame * (1 + (rng.random(758) < rate))
            if np.ptp(calibration):
                continue
            if size_guard(calibration, baseline[:758], 1264, 420, {})["met"]:
                chosen += 1
                final = frame * (1 + (rng.random(1264) < rate))
                passes += bound(final, baseline) >= 0
    assert chosen >= 8 and passes == chosen


def test_selection_records_unseen_jumps_and_skips_the_edge_profile():
    b = np.full(400, 1600.0)
    edge = np.full(400, 1594.0)
    safe = np.full(400, 1500.0)
    summary = [
        summary_row("edge", "mine", "candidate", edge, 1.0),
        summary_row("safe", "mine", "candidate", safe, 0.995),
        summary_row("ldpc", "ldpc5g", "baseline", b, 0.99),
    ]
    rows = rows_for("edge", edge) + rows_for("safe", safe) + rows_for("ldpc", b)
    [m] = size_matched(
        [candidate_policy(), policy(1600.0)], summary, {"claims": {}}, rows, {"text": 999}
    )
    assert m["profile"] == "safe" and m["size_guard"]["unseen_jumps"]["step"] == 1500.0


def test_a_budget_check_on_a_cost_that_never_varied_allows_for_a_jump():
    from sembench.statistics import budget_margin

    assert budget_margin(np.full(400, 1000.0), 999, 10, {}) > 1000.0
