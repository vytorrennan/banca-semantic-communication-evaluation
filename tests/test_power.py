"""Sample-size feasibility and claim scope, checked before a holdout is spent."""

import math

import pytest

from sembench.metrics import binomial_lower
from sembench.presets import make
from sembench.protocol import validate
from sembench.statistics import claim_scope, comparison_count, discordance_lower, power


def config():
    cfg = make("balanced")
    cfg["profiles"].append(
        {"id": "c", "family": "mine", "role": "candidate", "factory": "x:y", "modalities": ["image"]}
    )
    return cfg


def test_needed_groups_match_the_claim_bounds():
    cfg = config()
    cfg["claims"]["min_groups"] = 1  # isolate the bound from the group floor
    result = power(cfg, "image", {"image": 10**6})
    n = result["groups_needed"]["robustness"]
    a = result["alpha_per_comparison"]
    margin = cfg["claims"]["noninferiority_margin"]
    # n perfect pairs just establish noninferiority; n - 1 do not.
    assert 1 - binomial_lower(n, n, a / 2) <= margin < 1 - binomial_lower(n - 1, n - 1, a / 2)
    assert result["groups_needed"]["cost"] >= n
    assert result["modalities"]["image"]["feasible"]


def test_scope_reduces_comparisons_and_favorable_pairs_needed():
    cfg = config()
    full = power(cfg, "image", {"image": 800})
    cfg["claims"]["scope"] = {"channels": ["awgn-8", "awgn-0"], "budgets": [65536]}
    validate(cfg)
    scoped = power(cfg, "image", {"image": 800})
    assert scoped["comparisons"] < full["comparisons"]
    # Fewer conditions to pick a win from: a weaker correction for "better somewhere".
    assert scoped["alpha_better_somewhere"] == cfg["claims"]["alpha"] / 2
    pairs = "favorable_pairs_needed_for_robustness"
    assert scoped["modalities"]["image"][pairs] < full["modalities"]["image"][pairs]
    assert [c["id"] for c in claim_scope(cfg)[0]] == ["awgn-8", "awgn-0"]
    assert comparison_count(cfg, "image") == 5 * 2 * 1 * len(cfg["session_lengths"])


def test_zero_margin_is_reported_as_impossible():
    cfg = config()
    cfg["claims"]["noninferiority_margin"] = 0
    result = power(cfg, "image", {"image": 5000})
    assert result["groups_needed"]["robustness"] is None
    assert "problem" in result and not result["modalities"]["image"]["feasible"]


def test_comparison_count_does_not_change_noninferiority_need():
    # Every comparison must pass, so each is tested at alpha whatever their number.
    cfg = config()
    cfg["claims"]["min_groups"] = 1
    full = power(cfg, "image")
    cfg["claims"]["scope"] = {"channels": ["awgn-0"], "budgets": [65536]}
    single = power(cfg, "image")
    assert full["groups_needed"]["robustness"] == single["groups_needed"]["robustness"]
    margin, alpha = cfg["claims"]["noninferiority_margin"], cfg["claims"]["alpha"]
    assert full["groups_needed"]["robustness"] == math.ceil(
        math.log(alpha / 2) / math.log1p(-margin)
    )


def test_realistic_need_when_both_systems_sit_at_the_target():
    cfg = config()
    result = power(cfg, "image", {"image": 1100})
    n = result["groups_needed_when_both_at_target"]
    alpha, margin = cfg["claims"]["alpha"], cfg["claims"]["noninferiority_margin"]
    rate = cfg["claims"]["target_success"] * (1 - cfg["claims"]["target_success"])
    d = round(n * rate)
    assert discordance_lower(d, d, n, alpha) >= -margin
    assert n > result["groups_needed"]["robustness"]
    assert result["modalities"]["image"]["feasible_when_both_at_target"]
    cfg["claims"]["noninferiority_margin"] = 0.01
    assert power(cfg, "image")["groups_needed_when_both_at_target"] > 1100


@pytest.mark.parametrize(
    "scope",
    [{"channels": ["not-a-channel"]}, {"budgets": []}, {"rates": [1]}],
)
def test_invalid_scope_is_rejected(scope):
    cfg = config()
    cfg["claims"]["scope"] = scope
    with pytest.raises(ValueError):
        validate(cfg)
