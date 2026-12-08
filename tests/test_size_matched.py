"""Robustness compares the candidate at no more size than each competitor's choice."""

from sembench.runner import size_matched
from sembench.statistics import frozen_profiles


def row(profile, family, role, uses, success, condition="awgn-0"):
    return {
        "profile": profile,
        "family": family,
        "role": role,
        "modality": "text",
        "condition": condition,
        "uses_mean": uses,
        "state_bits": 0,
        "success": success,
        "clean_failures": 0,
    }


def policy(family, role, profile, cost, met=True, largest=None):
    return {
        "family": family,
        "role": role,
        "profile": profile,
        "modality": "text",
        "condition": "awgn-0",
        "session": 100,
        "budget": 10000,
        "calibration_target_met": met,
        "selected_cost": cost,
        "largest_feasible_cost": largest if largest is not None else cost,
    }


SUMMARY = [
    # A fine candidate grid: the cheapest at 99% sits on the edge of the target.
    row("mine-r9", "mine", "candidate", 100, 0.990),
    row("mine-r7", "mine", "candidate", 300, 0.998),
    row("mine-r5", "mine", "candidate", 600, 1.000),
    row("ldpc", "ldpc5g", "baseline", 500, 1.000),
]


def test_candidate_takes_most_reliable_profile_within_competitor_size():
    policies = [
        policy("mine", "candidate", "mine-r9", 100),
        policy("ldpc5g", "baseline", "ldpc", 500),
    ]
    [m] = size_matched(policies, SUMMARY, {})
    # mine-r5 is more reliable but bigger than the competitor; mine-r7 is the pick.
    assert (m["profile"], m["competitor"], m["size_cap"]) == ("mine-r7", "ldpc5g", 500)
    assert m["selected_cost"] == 300
    lock = {"selection": policies, "matched": [m]}
    assert frozen_profiles(lock) == {"mine-r9", "ldpc", "mine-r7"}


def test_cap_is_largest_offered_when_competitor_misses_target():
    policies = [
        policy("mine", "candidate", "mine-r9", 100),
        policy("ldpc5g", "baseline", "ldpc", 200, met=False, largest=700),
    ]
    [m] = size_matched(policies, SUMMARY, {})
    assert (m["profile"], m["size_cap"]) == ("mine-r5", 700)


def test_no_match_when_every_candidate_profile_is_bigger():
    policies = [
        policy("mine", "candidate", "mine-r9", 100),
        policy("ldpc5g", "baseline", "ldpc", 50),
    ]
    assert size_matched(policies, SUMMARY, {}) == []


def test_plans_without_matched_choices_still_list_their_profiles():
    assert frozen_profiles({"selection": [{"profile": "a"}]}) == {"a"}


def test_ties_at_best_success_go_to_the_largest_profile_within_the_cap():
    # Saturated calibration (100%) cannot tell these apart; robustness gives no
    # credit for being smaller, so the most redundant one within the cap is taken.
    summary = [
        row("mine-r9", "mine", "candidate", 100, 1.0),
        row("mine-r7", "mine", "candidate", 300, 1.0),
        row("mine-r5", "mine", "candidate", 600, 1.0),
        row("ldpc", "ldpc5g", "baseline", 500, 1.0),
    ]
    policies = [
        policy("mine", "candidate", "mine-r9", 100),
        policy("ldpc5g", "baseline", "ldpc", 500),
    ]
    [m] = size_matched(policies, summary, {})
    assert m["profile"] == "mine-r7"
