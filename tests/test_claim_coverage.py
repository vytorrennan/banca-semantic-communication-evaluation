"""A required roster must never exclude stronger optional competitors."""

import importlib

import pytest

from sembench.presets import make


@pytest.mark.parametrize("freeze_extra", [True, False])
def test_all_registered_competitors_enter_claims(monkeypatch, freeze_extra):
    report = importlib.import_module("sembench.report")
    cfg = make()
    cfg["claims"].update(required_families=["rs"], min_groups=1, target_success=0.001)
    cfg["channels"] = [{"id": "clean", "name": "clean"}]
    cfg["session_lengths"] = [100]
    cfg["budgets"] = [10000]
    cfg["profiles"] = [
        {"id": "candidate", "family": "new", "role": "candidate", "modalities": ["text"]},
        {"id": "rs", "family": "rs", "role": "baseline", "modalities": ["text"]},
        {
            "id": "extra",
            "family": "learned_text",
            "role": "baseline",
            "modalities": ["text"],
        },
    ]
    rows = [
        dict(
            profile=p["id"],
            family=p["family"],
            role=p["role"],
            modality="text",
            condition="clean",
            clean_broken=False,
            provenance="real",
            sample_id="s",
            seed=1,
            group="g",
            success=True,
        )
        for p in cfg["profiles"]
    ]
    summaries = [dict(r, independent_groups=1, uses_mean=100, state_bits=0) for r in rows]
    monkeypatch.setattr(report, "summarize", lambda _: summaries)
    monkeypatch.setattr(
        report,
        "paired_bound",
        lambda *args: {
            "success_difference_lower": 0,
            "better_difference_lower": 0,
            "fractional_cost_saving_lower": 0.5,
        },
    )
    policies = [
        dict(
            profile=p["id"],
            family=p["family"],
            modality="text",
            condition="clean",
            session=100,
            budget=10000,
        )
        for p in cfg["profiles"]
        if freeze_extra or p["id"] != "extra"
    ]
    plan = {
        "selection": {
            "config": cfg,
            "track": "text",
            "selection": policies,
            "snapshot": {"environment": {}},
        }
    }
    result = report.assess(rows, plan, {"environment": {}})
    if freeze_extra:
        assert {c["baseline"]["family"] for c in result["comparisons"]} == {"rs", "learned_text"}
        assert result["comparison_count"] == 2
    else:
        assert any("learned_text" in reason for reason in result["reasons"])
        assert result["status"] == "NOT_ESTABLISHED"
