"""Early stops, frozen cells, evidence, and everything a holdout must not be spent on."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from sembench.core import EarlyStop, canonical
from sembench.gate import pending_evidence, preflight
from sembench.presets import make
from sembench.report import ATTESTATION_FIELDS, load_attestation, report
from sembench.runner import (
    calibrate,
    check_runs,
    develop,
    run_rank,
    seal,
    test as run_final,
)
from sembench.statistics import frozen_cells, silent_counts
from tests.test_lifecycle import make_data


def text_baseline(config):
    return next(
        p
        for p in config["profiles"]
        if p["role"] == "baseline" and p["modalities"] == ["text"] and p["family"] == "rs"
    )


def protocol(tmp_path, weak_candidate=False, attested=False, unfixable=False):
    config = make("smoke")
    baseline = text_baseline(config)
    candidate = copy.deepcopy(baseline)
    candidate.update(id="candidate", family="candidate", role="candidate")
    if weak_candidate:
        # No protection at all: fails on any noise, where the competitor does not.
        candidate["settings"]["fec"] = {"name": "none", "k": 512}
    config["profiles"] = [baseline, candidate]
    config["channels"] = [{"id": "noisy", "name": "bsc", "p": 0.02}]
    config["claims"]["required_families"] = ["rs"]
    if unfixable:
        # A gap frozen into the protocol: no later attestation can fill it.
        config["claims"]["require_learned_baselines"] = ["text"]
    if attested:
        config.update({field: "reviewed by someone" for field in ATTESTATION_FIELDS})
    path = tmp_path / "config.json"
    path.write_bytes(canonical(config))
    return path, config


def splits(tmp_path):
    return (
        make_data(tmp_path / "train.jsonl", "train"),
        make_data(tmp_path / "cal.jsonl", "cal"),
        make_data(tmp_path / "final.jsonl", "final"),
    )


def test_order_is_candidates_first_and_turbo_last_among_competitors():
    profiles = [
        {"role": "baseline", "family": "turbo"},
        {"role": "control", "family": "prior_only"},
        {"role": "baseline", "family": "learned_text"},
        {"role": "candidate", "family": "mine"},
        {"role": "baseline", "family": "rs"},
    ]
    order = [p["family"] for p in sorted(profiles, key=run_rank)]
    assert order == ["mine", "rs", "learned_text", "turbo", "prior_only"]


def test_calibrate_stops_early_and_leaves_nothing_to_seal(tmp_path):
    path, _ = protocol(tmp_path, weak_candidate=True)
    train, cal, _ = splits(tmp_path)
    out = tmp_path / "calibration"
    with pytest.raises(EarlyStop) as stop:
        calibrate(path, train, cal, out, "text", fail_fast=True)
    assert stop.value.stage == "calibration"
    assert any("delivery" in p or "size" in p for p in stop.value.problems)
    assert json.loads((out / "STOPPED_EARLY.json").read_text())["problems"]
    assert not (out / "selection.json").exists()


def test_develop_stops_early_without_spending_anything(tmp_path):
    path, config = protocol(tmp_path, weak_candidate=True)
    train, cal, _ = splits(tmp_path)
    with pytest.raises(EarlyStop):
        develop(config, train, cal, tmp_path / "dev", "text", fail_fast=True)
    assert not list(tmp_path.glob("**/FINAL_TEST_SPENT*"))


def test_good_candidate_is_not_stopped(tmp_path):
    path, _ = protocol(tmp_path)
    train, _, _ = splits(tmp_path)
    # Messages of different lengths, so the sizes vary and are seen to move together. A
    # size that never varied in calibration would need room for jumps nobody saw.
    cal = tmp_path / "cal-varied.jsonl"
    cal.write_bytes(
        b"".join(
            canonical(
                {
                    "id": f"cal{i}",
                    "group": f"cal{i}",
                    "modality": "text",
                    "value": "cal payload " * (1 + 40 * i),
                    "provenance": "synthetic",
                }
            )
            + b"\n"
            for i in range(3)
        )
    )
    # An identical candidate ties everywhere: it is judged, and fails only "better".
    lock = calibrate(path, train, cal, tmp_path / "cal-run", "text")
    assert "unseen_jumps" not in lock["matched"][0]["size_guard"]
    assert lock["matched"][0]["size_guard"]["met"]
    assert all("delivery" not in p and "size" not in p for p in lock["precheck"]["problems"])


def test_seal_fail_fast_refuses_a_plan_that_cannot_establish(tmp_path):
    path, _ = protocol(tmp_path)
    train, cal, final = splits(tmp_path)
    calibrate(path, train, cal, tmp_path / "cal-run", "text")
    selection = tmp_path / "cal-run" / "selection.json"
    with pytest.raises(EarlyStop) as stop:
        seal(selection, final, tmp_path / "sealed", fail_fast=True)
    assert not (tmp_path / "sealed" / "plan.json").exists()
    # Reviews can still arrive through report --attestation, so they never stop a run.
    assert not set(stop.value.problems) & set(pending_evidence(json.loads(path.read_text())))
    plan = json.loads(Path(seal(selection, final, tmp_path / "sealed")).read_text())
    assert plan["warnings"]
    assert any("custody" in p for p in plan["pending_evidence"])


def test_missing_reviews_alone_do_not_stop_seal_fail_fast(tmp_path, monkeypatch):
    import sembench.statistics

    path, _ = protocol(tmp_path)
    train, cal, final = splits(tmp_path)
    calibrate(path, train, cal, tmp_path / "cal-run", "text")
    # The tiny fixture is too small to be powered; isolate the evidence check.
    monkeypatch.setattr(sembench.statistics, "power", lambda *a: {"modalities": {}})
    selection = tmp_path / "cal-run" / "selection.json"
    lock = json.loads(selection.read_text())
    # Isolate the evidence check from the claim and sizing checks.
    lock["precheck"] = {"problems": [], "assumed_final_groups": {}}
    selection.write_bytes(canonical(lock))
    plan = json.loads(Path(seal(selection, final, tmp_path / "sealed", True)).read_text())
    assert not plan["warnings"]
    assert len(plan["pending_evidence"]) == 3


def sealed(tmp_path, **kwargs):
    path, _ = protocol(tmp_path, **kwargs)
    train, cal, final = splits(tmp_path)
    calibrate(path, train, cal, tmp_path / "cal-run", "text")
    return seal(tmp_path / "cal-run" / "selection.json", final, tmp_path / "sealed")


def test_final_fail_fast_refuses_before_spending_the_holdout(tmp_path):
    plan = sealed(tmp_path, unfixable=True)
    with pytest.raises(EarlyStop):
        run_final(plan, tmp_path / "final", fail_fast=True)
    assert not (tmp_path / "sealed" / "FINAL_TEST_SPENT.json").exists()


def test_final_fail_fast_stops_and_cannot_report(tmp_path):
    plan = sealed(tmp_path, attested=True, weak_candidate=True)
    with pytest.raises(EarlyStop):
        run_final(plan, tmp_path / "final", fail_fast=True)
    assert (tmp_path / "sealed" / "FINAL_TEST_SPENT.json").exists()
    with pytest.raises(ValueError, match="stopped early"):
        report(tmp_path / "final", plan)


def test_existing_output_does_not_burn_the_holdout(tmp_path):
    plan = sealed(tmp_path)
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "observations.jsonl").write_text("")
    with pytest.raises(FileExistsError, match="overwrite"):
        run_final(plan, tmp_path / "taken")
    assert not (tmp_path / "sealed" / "FINAL_TEST_SPENT.json").exists()
    run_final(plan, tmp_path / "final")


def test_final_runs_only_frozen_cells_and_report_accepts_that(tmp_path):
    plan = sealed(tmp_path)
    rows = run_final(plan, tmp_path / "final")
    lock = json.loads(Path(plan).read_text())["selection"]
    cells = frozen_cells(lock)
    assert {(r["profile"], r["condition"]) for r in rows} == {
        (profile, condition) for profile, by in cells.items() for condition in by["text"]
    }
    report(tmp_path / "final", plan)


def test_frozen_cells_unions_both_selections():
    lock = {
        "selection": [{"profile": "a", "modality": "text", "condition": "x"}],
        "matched": [{"profile": "a", "modality": "text", "condition": "y"}],
    }
    assert frozen_cells(lock) == {"a": {"text": ["x", "y"]}}


def test_check_reads_running_shards_and_ignores_unfinished_cells(tmp_path):
    plan = sealed(tmp_path, weak_candidate=True)
    run_final(plan, tmp_path / "final")
    verdict = check_runs(plan, [tmp_path / "final"])
    assert verdict["comparisons_judged"] == verdict["comparisons_total"] == 1
    assert verdict["problems"]
    # A cut-off line and an unfinished cell are ignored instead of crashing.
    raw = tmp_path / "final" / "observations.jsonl"
    lines = raw.read_text().splitlines(keepends=True)
    raw.write_text(lines[0] + lines[1][:20])
    partial = check_runs(plan, [tmp_path / "final"])
    assert partial["comparisons_judged"] == 0 and not partial["problems"]


def test_attestation_can_be_supplied_after_sealing_and_stays_visible(tmp_path):
    plan = sealed(tmp_path)
    run_final(plan, tmp_path / "final")
    _, before = report(tmp_path / "final", plan)
    assert any("custody" in r for r in before["reasons"])
    evidence = tmp_path / "attestation.json"
    evidence.write_text(json.dumps({field: "reviewed by someone" for field in ATTESTATION_FIELDS}))
    _, after = report(tmp_path / "final", plan, attestation_path=evidence)
    assert not any("custody" in r or "reviewed" in r or "baseline coverage" in r for r in after["reasons"])
    assert after["attestation"]["supplied_after_sealing"]
    evidence.write_text(json.dumps({"made_up": "x"}))
    with pytest.raises(ValueError, match="unknown"):
        load_attestation(evidence)
    evidence.write_text(json.dumps({ATTESTATION_FIELDS[0]: " "}))
    with pytest.raises(ValueError, match="nonempty"):
        load_attestation(evidence)


def test_preflight_names_what_blocks_a_status():
    config = make("smoke")
    config["profiles"].append({"id": "mine", "family": "mine", "role": "candidate"})
    config["claims"]["required_families"] = ["rs", "ldpc5g"]
    assert not preflight(config, "text")
    assert any("custody" in p for p in pending_evidence(config))
    config.update({field: "x" for field in ATTESTATION_FIELDS})
    assert not pending_evidence(config)
    config["claims"]["require_learned_baselines"] = ["text"]
    assert any("learned" in p for p in preflight(config, "text"))
    del config["claims"]["require_learned_baselines"]
    config["claims"]["required_families"] = ["rs", "not-registered"]
    assert any("not-registered" in p for p in preflight(config, "text"))


def test_silent_counts_pair_trials():
    make_row = lambda i, silent: {"sample_id": str(i), "seed": 1, "silent_error": silent}  # noqa: E731
    candidate = [make_row(0, True), make_row(1, True), make_row(2, False), make_row(3, False)]
    baseline = [make_row(0, True), make_row(1, False), make_row(2, True), make_row(3, False)]
    assert silent_counts(candidate, baseline) == {
        "candidate_only": 1,
        "baseline_only": 1,
        "trials": 4,
    }


def test_shortlist_keeps_size_matched_profiles(tmp_path):
    import subprocess
    import sys

    lock = {
        "config": {
            "profiles": [
                {"id": "cheap", "role": "candidate"},
                {"id": "matched", "role": "candidate"},
                {"id": "dropped", "role": "candidate"},
            ]
        },
        "selection": [{"profile": "cheap"}],
        "matched": [{"profile": "matched"}],
    }
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps(lock))
    out = tmp_path / "short.json"
    subprocess.run(
        [sys.executable, "-m", "sembench", "shortlist", "--selection", str(selection), "--output", str(out)],
        check=True,
        capture_output=True,
    )
    kept = {p["id"] for p in json.loads(out.read_text())["profiles"]}
    assert kept == {"cheap", "matched"}
