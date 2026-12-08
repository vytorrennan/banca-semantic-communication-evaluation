import copy

import pytest
from sembench.core import canonical
from sembench.data import audit, read_manifest, split_manifest
from sembench.presets import make
from sembench.protocol import consume_final, validate
from sembench.report import portfolio
from sembench.statistics import paired_bound


def manifest(path, rows):
    path.write_bytes(b"".join(canonical(r) + b"\n" for r in rows))
    return path


def test_leakage_rejects_different_ids_with_same_payload(tmp_path):
    a = manifest(
        tmp_path / "a.jsonl",
        [{"id": "a", "modality": "text", "group": "g1", "value": "same"}],
    )
    b = manifest(
        tmp_path / "b.jsonl",
        [{"id": "b", "modality": "text", "group": "g2", "value": "same"}],
    )
    with pytest.raises(ValueError, match="leakage"):
        audit({"train": a, "test": b})


def test_coupled_modalities_stay_in_same_split(tmp_path):
    rows = []
    for i in range(40):
        rows.extend(
            [
                {
                    "id": f"t{i}",
                    "modality": "text",
                    "group": str(i),
                    "value": f"text {i}",
                },
                {
                    "id": f"s{i}",
                    "modality": "structured",
                    "group": str(i),
                    "value": {"id": i},
                },
            ]
        )
    p = manifest(tmp_path / "all.jsonl", rows)
    paths = split_manifest(p, tmp_path / "split")
    audit(paths)
    for path in paths.values():
        rr = read_manifest(path, load=False)
        for g in {r["group"] for r in rr}:
            assert sum(r["group"] == g for r in rr) == 2


def test_protocol_rejects_seed_leakage_and_duplicate_profiles():
    c = make()
    c["test_seeds"] = c["calibration_seeds"]
    with pytest.raises(ValueError, match="leakage"):
        validate(c)
    c = make()
    c["profiles"].append(copy.deepcopy(c["profiles"][0]))
    with pytest.raises(ValueError, match="unique"):
        validate(c)


def test_final_test_is_consumed_before_work_and_cannot_be_reset_by_output(tmp_path):
    consume_final(tmp_path, "plan", "data")
    with pytest.raises(FileExistsError):
        consume_final(tmp_path, "plan", "data")


def test_bootstrap_requires_paired_samples():
    r = {
        "sample_id": "x",
        "seed": 1,
        "group": "g",
        "success": True,
        "uses": 1,
        "state_bits": 0,
    }
    with pytest.raises(ValueError, match="unpaired"):
        paired_bound([r], [dict(r, sample_id="y")], 100, 0.05, 100)


def test_no_failures_do_not_prove_equal_reliability():
    candidate = [
        dict(sample_id=str(i), seed=1, group=str(i), success=True, uses=10, state_bits=0)
        for i in range(100)
    ]
    baseline = [dict(r, uses=20) for r in candidate]
    result = paired_bound(candidate, baseline, 100, 0.05, 100)
    assert result["success_difference_bootstrap_lower_diagnostic"] == 0
    assert -0.04 < result["success_difference_lower"] < 0
    assert result["paired_sentinel_unfavorable"] == 0
    improved = paired_bound(candidate, [dict(r, success=False) for r in baseline], 100, 0.05, 100)
    assert improved["success_difference_lower"] > 0.9


def test_mixed_state_is_not_discounted_twice():
    summary = [
        {
            "profile": "a",
            "modality": "text",
            "condition": "c",
            "success": 1,
            "uses_mean": 10,
            "state_bits": 100,
        },
        {
            "profile": "b",
            "modality": "image",
            "condition": "c",
            "success": 0.5,
            "uses_mean": 20,
            "state_bits": 200,
        },
    ]
    policies = [
        {
            "profile": "a",
            "modality": "text",
            "condition": "c",
            "session": 10,
            "budget": 100,
            "family": "f",
        },
        {
            "profile": "b",
            "modality": "image",
            "condition": "c",
            "session": 10,
            "budget": 100,
            "family": "f",
        },
    ]
    p = portfolio(summary, policies, {"text": 0.5, "image": 0.5}, 10, 100, "c")[0]
    assert p["uses_per_message"] == 45  # 15 data + (100+200)/10, not 15 shared-state
    assert p["worst_modality_success"] == 0.5


def test_identical_mixed_model_weights_are_counted_once():
    summary = [
        {
            "profile": "a",
            "modality": "text",
            "condition": "c",
            "success": 1,
            "uses_mean": 10,
            "state_bits": 110,
            "model_state_bits": 100,
            "negotiation_bits": 10,
            "state_sha256": "same",
        },
        {
            "profile": "b",
            "modality": "image",
            "condition": "c",
            "success": 1,
            "uses_mean": 20,
            "state_bits": 110,
            "model_state_bits": 100,
            "negotiation_bits": 10,
            "state_sha256": "same",
        },
    ]
    policies = [
        {
            "profile": "a",
            "modality": "text",
            "condition": "c",
            "session": 10,
            "budget": 100,
            "family": "f",
        },
        {
            "profile": "b",
            "modality": "image",
            "condition": "c",
            "session": 10,
            "budget": 100,
            "family": "f",
        },
    ]
    result = portfolio(summary, policies, {"text": 0.5, "image": 0.5}, 10, 100, "c")[0]
    assert result["portfolio_state_bits"] == 120
