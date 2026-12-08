"""Robustness claim: same size budget, never worse, significantly better somewhere."""

import importlib

import pytest

from sembench.presets import make


def run(monkeypatch, bounds, primary="robustness", policy=None, matched=None):
    report = importlib.import_module("sembench.report")
    cfg = make()
    cfg["claims"].update(required_families=["rs"], min_groups=1, primary=primary)
    if primary is None:
        del cfg["claims"]["primary"]
    cfg["channels"] = [{"id": c, "name": "awgn", "esn0_db": i} for i, c in enumerate(bounds)]
    cfg["session_lengths"] = [100]
    cfg["budgets"] = [10000]
    cfg["profiles"] = [
        {"id": "candidate", "family": "new", "role": "candidate", "modalities": ["text"]},
        {"id": "rs", "family": "rs", "role": "baseline", "modalities": ["text"]},
    ]
    extra = [{"id": "candidate-big", "family": "new", "role": "candidate"}] if matched else []
    rows = [
        dict(
            profile=p["id"],
            family=p["family"],
            role=p["role"],
            modality="text",
            condition=c,
            clean_broken=False,
            provenance="real",
            sample_id="s",
            seed=1,
            group="g",
            success=True,
        )
        for p in cfg["profiles"] + extra
        for c in bounds
    ]
    summaries = [dict(r, independent_groups=1, uses_mean=100, state_bits=0) for r in rows]
    monkeypatch.setattr(report, "summarize", lambda _: summaries)
    calls = []

    def paired_bound(ca, ba, session, alpha, bootstrap, better_alpha):
        calls.append((alpha, better_alpha))
        delta, saving = (matched or {}).get(
            (ca[0]["profile"], ca[0]["condition"]), bounds[ca[0]["condition"]]
        )
        return {
            "success_difference_lower": delta,
            "better_difference_lower": delta,
            "fractional_cost_saving_lower": saving,
        }

    monkeypatch.setattr(report, "paired_bound", paired_bound)
    policies = [
        dict(profile=p["id"], family=p["family"], modality="text", condition=c, session=100)
        | {"budget": 10000}
        | (policy or {}).get(p["family"], {})
        for p in cfg["profiles"]
        for c in bounds
    ]
    plan = {
        "selection": {
            "config": cfg,
            "track": "text",
            "selection": policies,
            "matched": [
                dict(family="new", competitor="rs", modality="text", condition=c, session=100)
                | {"budget": 10000, "profile": profile, "role": "candidate", "selected_cost": 100}
                for profile, c in (matched or {})
            ],
            "snapshot": {"environment": {}},
        }
    }
    result = report.assess(rows, plan, {"environment": {}})
    result["_alphas"] = calls
    return result


@pytest.mark.parametrize(
    "bounds, supported",
    [
        # Equal at low noise, significantly better at high noise, never bigger.
        ({"awgn-8": (0.0, 0.0), "awgn-0": (0.2, 0.0)}, True),
        # Better under noise but 5% bigger: not a robustness win.
        ({"awgn-8": (0.0, 0.0), "awgn-0": (0.2, -0.05)}, False),
        # Never significantly better anywhere.
        ({"awgn-8": (0.0, 0.0), "awgn-0": (0.0, 0.0)}, False),
        # Better somewhere but worse elsewhere.
        ({"awgn-8": (-0.1, 0.0), "awgn-0": (0.2, 0.0)}, False),
    ],
)
def test_robustness_decision(monkeypatch, bounds, supported):
    result = run(monkeypatch, bounds)
    [cell] = result["robustness"]
    assert cell["supported"] is supported
    assert result["primary"] == "robustness"
    assert set(result["decisions"]) == {"cost", "robustness"}
    # Evidence gaps (custody, reviews) still block any positive status.
    assert result["status"] == "NOT_ESTABLISHED"


def test_robustness_win_is_not_a_cost_win(monkeypatch):
    result = run(monkeypatch, {"awgn-8": (0.0, 0.0), "awgn-0": (0.2, 0.0)}, primary="cost")
    assert result["robustness"][0]["supported"]
    assert not any(c["supported"] for c in result["comparisons"])


@pytest.mark.parametrize(
    "candidate_cost, supported",
    [
        # Bigger than the baseline's fallback pick, but no bigger than the largest
        # option the baseline was offered and still could not reach the target with.
        (120, True),
        # Bigger than anything the baseline was offered: still bigger.
        (200, False),
    ],
)
def test_size_against_largest_offered_when_baseline_misses_target(
    monkeypatch, candidate_cost, supported
):
    bounds = {"awgn-8": (0.0, 0.0), "awgn-0": (0.3, -0.2)}
    policy = {
        "new": {"calibration_target_met": True, "selected_cost": candidate_cost},
        "rs": {"calibration_target_met": False, "selected_cost": 100, "largest_feasible_cost": 150},
    }
    result = run(monkeypatch, bounds, policy=policy)
    [cell] = result["robustness"]
    assert cell["supported"] is supported
    rules = {c["candidate"]["condition"]: c["size_rule"] for c in result["comparisons"]}
    assert rules == {"awgn-8": "paired", "awgn-0": "largest_offered"}


def test_size_stays_paired_when_baseline_meets_target(monkeypatch):
    bounds = {"awgn-8": (0.0, 0.0), "awgn-0": (0.3, -0.2)}
    policy = {
        "new": {"calibration_target_met": True, "selected_cost": 120},
        "rs": {"calibration_target_met": True, "selected_cost": 100, "largest_feasible_cost": 150},
    }
    [cell] = run(monkeypatch, bounds, policy=policy)["robustness"]
    assert not cell["supported"]
    assert cell["worse_or_bigger_in"] == ["awgn-0"]


def test_robustness_uses_size_matched_choice_and_cost_keeps_cheapest(monkeypatch):
    # The cheapest-at-target pick loses noninferiority at awgn-0; the larger
    # size-matched pick, still within the competitor's size, does not.
    bounds = {"awgn-8": (0.0, 0.0), "awgn-0": (-0.03, 0.6)}
    matched = {("candidate-big", "awgn-0"): (0.05, 0.1)}
    result = run(monkeypatch, bounds, matched=matched)
    [cell] = result["robustness"]
    assert cell["supported"]
    by = {c["candidate"]["condition"]: c for c in result["comparisons"]}
    assert by["awgn-0"]["robustness_selection"] == "size_matched"
    assert by["awgn-0"]["robustness_candidate_profile"] == "candidate-big"
    assert by["awgn-8"]["robustness_selection"] == "cheapest_at_target"
    # The cost claim still judges the cheapest-at-target choice.
    assert by["awgn-0"]["success_difference_lower"] == -0.03


def test_every_comparison_uses_alpha_and_better_is_corrected_across_conditions(monkeypatch):
    # All comparisons must pass (intersection-union): no division by their count.
    # "Better somewhere" picks one of the conditions, so it is corrected for them.
    bounds = {"awgn-8": (0.0, 0.0), "awgn-4": (0.0, 0.0), "awgn-0": (0.2, 0.0)}
    result = run(monkeypatch, bounds)
    assert set(result["_alphas"]) == {(0.05, 0.05 / 3)}


def test_noise_tolerance_orders_levels_and_stops_at_first_miss():
    from sembench.report import noise_tolerance

    cfg = make()
    cfg["channels"] = [
        {"id": "clean", "name": "clean"},
        {"id": "awgn-0", "name": "awgn", "esn0_db": 0},
        {"id": "awgn-8", "name": "awgn", "esn0_db": 8},
        {"id": "awgn-4", "name": "awgn", "esn0_db": 4},
        {"id": "lossy-8", "name": "awgn", "esn0_db": 8, "packet_loss": 0.02},
        {"id": "bsc-05", "name": "bsc", "p": 0.05},
        {"id": "bsc-005", "name": "bsc", "p": 0.005},
    ]
    success = {"clean": 1, "awgn-8": 1, "awgn-4": 0.5, "awgn-0": 1, "lossy-8": 1}
    success |= {"bsc-005": 1, "bsc-05": 1}
    summary = [
        dict(
            profile="p",
            role="baseline",
            modality="text",
            condition=c,
            success=s,
            success_lower=s,
            uses_mean=10,
        )
        for c, s in success.items()
    ]
    [entry] = noise_tolerance(summary, cfg)
    ladders = {tuple(x["ladder"]): x for x in entry["ladders"]}
    # awgn-0 passing after awgn-4 failed does not count: the first miss ends the run.
    assert ladders[("awgn-8", "awgn-4", "awgn-0")]["tolerated"] == "awgn-8"
    assert ladders[("bsc-005", "bsc-05")]["tolerated"] == "bsc-05"
    assert ("lossy-8",) in ladders and ("clean",) in ladders


def test_unknown_primary_claim_is_rejected():
    from sembench.protocol import validate

    cfg = make()
    cfg["claims"]["primary"] = "fastest"
    with pytest.raises(ValueError):
        validate(cfg)


@pytest.mark.parametrize("preset", ["smoke", "balanced", "research"])
def test_presets_default_to_robustness_with_noise_ladder(preset):
    from sembench.report import ladders

    cfg = make(preset)
    assert cfg["claims"]["primary"] == "robustness"
    assert cfg["claims"]["noninferiority_margin"] == 0.02
    assert any(len(ladder) >= 3 and ladder[0]["name"] == "awgn" for ladder in ladders(cfg["channels"]))


def test_omitted_primary_defaults_to_robustness(monkeypatch):
    result = run(monkeypatch, {"awgn-8": (0.0, 0.0), "awgn-0": (0.2, 0.0)}, primary=None)
    assert result["primary"] == "robustness"


def judged_block(c_silent, b_silent, trials, increase=None):
    from sembench.report import judge_blocks

    claims = {"alpha": 0.05}
    if increase is not None:
        claims["max_silent_error_increase"] = increase
    comparison = {
        "candidate": {"family": "new", "modality": "text", "session": 100, "budget": 1, "condition": "a"},
        "baseline": {"family": "rs"},
        "robustness_noninferior": True,
        "robustness_better": True,
        "silent_errors": {"candidate_only": c_silent, "baseline_only": b_silent, "trials": trials},
        "robustness_silent_errors": {
            "candidate_only": c_silent,
            "baseline_only": b_silent,
            "trials": trials,
        },
    }
    [block], cost_ok = judge_blocks([comparison], claims)
    return block, cost_ok


@pytest.mark.parametrize(
    "silent, trials, increase, supported",
    [
        ((0, 0), 30000, None, True),  # none at all
        ((5, 3), 30000, None, True),  # a few each way proves nothing
        ((3, 0), 30000, None, True),  # too rare to prove worse
        ((40, 0), 30000, None, False),  # the 16-bit CRC pattern against a clean competitor
        ((40, 0), 30000, 0.01, True),  # within a preregistered tolerance
    ],
)
def test_silent_errors_fail_a_block_only_when_proven_worse(silent, trials, increase, supported):
    block, cost_ok = judged_block(*silent, trials, increase)
    assert block["supported"] is supported
    assert cost_ok is supported


def test_control_meeting_the_target_blocks_the_claim(monkeypatch):
    report = importlib.import_module("sembench.report")
    cfg = make()
    cfg["claims"].update(required_families=["rs"], min_groups=1)
    cfg["channels"] = [{"id": "a", "name": "awgn", "esn0_db": 1}]
    cfg["session_lengths"], cfg["budgets"] = [100], [10000]
    cfg["profiles"] = [
        {"id": "ctl", "family": "prior_only", "role": "control", "modalities": ["text"]}
    ]
    row = dict(
        profile="ctl",
        family="prior_only",
        role="control",
        modality="text",
        condition="a",
        clean_broken=False,
        provenance="real",
        sample_id="s",
        seed=1,
        group="g",
        success=True,
    )
    monkeypatch.setattr(report, "summarize", lambda _: [row])
    plan = {
        "selection": {
            "config": cfg,
            "track": "text",
            "selection": [],
            "snapshot": {"environment": {}},
        }
    }
    result = report.assess([row], plan, {"environment": {}})
    assert any("too permissive" in r for r in result["reasons"])


def test_cpu_deadline_losses_count_only_for_processing_time():
    from sembench.report import processing_deadline_losses

    late = dict(deadline_met=False, contract_success=True, encode_ms=1, decode_ms=2000, latency_ms=2011)
    airtime = dict(deadline_met=False, contract_success=True, encode_ms=1, decode_ms=2, latency_ms=2003)
    wrong = dict(deadline_met=False, contract_success=False, encode_ms=1, decode_ms=2000, latency_ms=2011)
    on_time = dict(deadline_met=True, contract_success=True, encode_ms=1, decode_ms=2, latency_ms=13)
    assert processing_deadline_losses([late, airtime, wrong, on_time], 1000) == 1
