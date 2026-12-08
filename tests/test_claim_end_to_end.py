"""Whole decision path on synthetic measurements: a better system must be able to win.

Runs the real selection, safety gap, early checks and final assessment. Only the
codecs are replaced, by measurements drawn with known true sizes and delivery rates.
"""

import numpy as np
import pytest

from sembench.gate import FinalChecker
from sembench.presets import make
from sembench.report import ATTESTATION_FIELDS, assess
from sembench.runner import select_policies, selection_problems
from sembench.statistics import summarize

# profile: (family, role, size relative to the competitor, success per condition)
BETTER = {
    # Most reliable, and just under the competitor: the pick that sank text attempt 3.
    "edge": ("mine", "candidate", 0.999, {"easy": 1.0, "hard": 0.999}),
    # A real saving and nearly as reliable.
    "safe": ("mine", "candidate", 0.8, {"easy": 0.999, "hard": 0.995}),
    # Cheap, but not reliable enough.
    "thin": ("mine", "candidate", 0.5, {"easy": 0.97, "hard": 0.6}),
    "ldpc": ("ldpc5g", "baseline", 1.0, {"easy": 0.995, "hard": 0.75}),
    "ldpc-big": ("ldpc5g", "baseline", 1.5, {"easy": 1.0, "hard": 0.8}),
}


def config(primary="robustness"):
    cfg = make("smoke")
    cfg["profiles"] = [
        {"id": k, "family": v[0], "role": v[1], "factory": "x:y", "modalities": ["text"]}
        for k, v in BETTER.items()
    ]
    cfg["channels"] = [{"id": c, "name": "awgn", "esn0_db": 1} for c in ("easy", "hard")]
    cfg["session_lengths"], cfg["budgets"] = [100], [1e9]
    cfg["calibration_seeds"], cfg["test_seeds"] = [1], [2]
    cfg["claims"].update(required_families=["ldpc5g"], primary=primary, bootstrap_replicates=2000)
    cfg.update({field: "reviewed" for field in ATTESTATION_FIELDS})
    return cfg


def measure(profiles, groups, seed, prefix, silent=()):
    rng = np.random.default_rng(seed)
    lengths = np.ceil(rng.lognormal(5, 0.7, groups) / 64) * 128
    rows = []
    for name, (family, role, size, success) in profiles.items():
        wobble = 1 + np.random.default_rng(sum(map(ord, name))).normal(0, 0.02, groups)
        for condition, rate in success.items():
            for i in range(groups):
                ok = bool(rng.random() < rate)
                rows.append(
                    {
                        "profile": name,
                        "family": family,
                        "role": role,
                        "modality": "text",
                        "condition": condition,
                        "group": f"{prefix}{i}",
                        "sample_id": f"{prefix}{i}",
                        "seed": seed,
                        "phase": "x",
                        "success": ok,
                        "silent_error": (not ok) and name in silent,
                        "clean_broken": False,
                        "state_bits": 0,
                        "raw_state_bytes": 0,
                        "provenance": "real",
                        "exact": ok,
                        "model_state_bits": 0,
                        "negotiation_bits": 0,
                        "state_sha256": name,
                        "state_path": name,
                        "uses": float(lengths[i] * size * wobble[i]),
                        "energy": 1.0,
                        "latency_ms": 1.0,
                        "encode_ms": 0.0,
                        "decode_ms": 0.0,
                        "restore_ms": 0.0,
                    }
                )
    return rows


def run_claim(cfg, profiles=BETTER, silent=()):
    cal = measure(profiles, 500, 11, "c", silent)
    (policies, matched, _), precheck = selection_problems(cfg, "text", summarize(cal), cal)
    lock = {
        "config": cfg,
        "track": "text",
        "selection": policies,
        "matched": matched,
        "snapshot": {"environment": {}},
    }
    final = measure(profiles, 1000, 22, "f", silent)
    result = assess(final, {"selection": lock}, {"environment": {}})
    checker = FinalChecker(lock)
    checker.add(final)
    return lock, precheck, result, checker.problems()


def test_better_system_is_established_at_the_safe_size():
    lock, precheck, result, early = run_claim(config())
    assert not precheck
    assert not early
    picks = {m["condition"]: m["profile"] for m in lock["matched"]}
    # Where the competitor met its target, the edge profile is too close to its size.
    # Where it missed, it could have spent more and still lost, so no gap is needed.
    assert picks == {"easy": "safe", "hard": "edge"}
    assert all(m["size_guard"]["met"] for m in lock["matched"])
    assert result["reasons"] == []
    assert result["status"] == "SCOPED_HELDOUT_ROBUSTNESS_SUPPORTED"


def test_only_the_edge_profile_on_offer_is_caught_before_the_final():
    profiles = {k: v for k, v in BETTER.items() if k not in ("safe", "thin")}
    lock, precheck, result, early = run_claim(config(), profiles)
    assert any("no candidate profile is safely under" in p for p in precheck)
    # And calibration was right: the final fails the size check there.
    assert result["status"] == "NOT_ESTABLISHED"
    assert early


@pytest.mark.parametrize(
    "profiles, silent",
    [
        # Worse delivery than the competitor.
        ({**BETTER, "safe": ("mine", "candidate", 0.8, {"easy": 0.9, "hard": 0.7})}, ()),
        # Good delivery, but every failure of the pick is accepted as correct.
        ({**BETTER, "safe": ("mine", "candidate", 0.8, {"easy": 0.99, "hard": 0.95})}, ("safe",)),
    ],
)
def test_early_check_and_final_assessment_agree_on_failure(profiles, silent):
    profiles = {k: v for k, v in profiles.items() if k != "edge"}
    _, precheck, result, early = run_claim(config(), profiles, silent)
    assert result["status"] == "NOT_ESTABLISHED"
    assert early, "the final assessment failed but the early check saw nothing"
    assert precheck, "calibration should have warned before any holdout was spent"


def test_cost_pick_prefers_a_profile_that_can_prove_the_target():
    cfg = config("cost")
    cfg["channels"] = [{"id": "easy", "name": "awgn", "esn0_db": 1}]

    def row(profile, family, role, uses, success):
        return {
            "profile": profile,
            "family": family,
            "role": role,
            "modality": "text",
            "condition": "easy",
            "uses_mean": uses,
            "state_bits": 0,
            "success": success,
            "clean_failures": 0,
        }

    cfg["profiles"] = [
        {"id": "at-target", "family": "mine", "role": "candidate", "factory": "x:y"},
        {"id": "above-target", "family": "mine", "role": "candidate", "factory": "x:y"},
        {"id": "ldpc", "family": "ldpc5g", "role": "baseline", "factory": "x:y"},
        {"id": "ldpc-tight", "family": "ldpc5g", "role": "baseline", "factory": "x:y"},
    ]
    summary = [
        # 99.0% passes a point check but cannot prove 99% from 1000 groups.
        row("at-target", "mine", "candidate", 50, 0.990),
        row("above-target", "mine", "candidate", 60, 0.999),
        row("ldpc", "ldpc5g", "baseline", 200, 1.0),
        row("ldpc-tight", "ldpc5g", "baseline", 100, 0.990),
    ]
    picks = {
        p["family"]: p["profile"] for p in select_policies(cfg, summary, ("text",), {"text": 1000})
    }
    # The candidate moves up. The competitor stays at its cheapest point at the target.
    assert picks == {"mine": "above-target", "ldpc5g": "ldpc-tight"}
    # With nothing provable the point check still decides, so a choice always exists.
    only = [r for r in summary if r["profile"] != "above-target"]
    picks = {p["family"]: p["profile"] for p in select_policies(cfg, only, ("text",), {"text": 1000})}
    assert picks["mine"] == "at-target"
