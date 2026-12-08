"""Actual subprocess lifecycle: frozen state, one-use final test and tamper rejection."""

import copy
import json
from pathlib import Path
import pytest
from sembench.core import canonical
from sembench.presets import make
from sembench.runner import calibrate, merge_shards, seal, test as run_final
from sembench.report import report


def make_data(path, prefix):
    records = [
        {
            "id": prefix + str(i),
            "group": prefix + str(i),
            "modality": "text",
            "value": prefix + " payload " + str(i),
            "provenance": "synthetic",
        }
        for i in range(2)
    ]
    path.write_bytes(b"".join(canonical(r) + b"\n" for r in records))
    return path


def test_frozen_artifacts_one_use_and_output_integrity(tmp_path):
    config = make("smoke")
    baseline = next(
        p
        for p in config["profiles"]
        if p["role"] == "baseline" and p["modalities"] == ["text"] and p["family"] == "rs"
    )
    candidate = copy.deepcopy(baseline)
    candidate.update(id="candidate-control", family="candidate", role="candidate")
    config["profiles"] = [baseline, candidate]
    config["channels"] = [{"id": "clean", "name": "clean"}]
    cfg = tmp_path / "config.json"
    cfg.write_bytes(canonical(config))
    train = make_data(tmp_path / "train.jsonl", "train")
    cal = make_data(tmp_path / "cal.jsonl", "cal")
    final = make_data(tmp_path / "final.jsonl", "final")
    lock = calibrate(cfg, train, cal, tmp_path / "calibration", "text")
    state = Path(lock["states"][baseline["id"]]["text"]["path"])
    original = state.read_bytes()
    state.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="state changed"):
        seal(tmp_path / "calibration" / "selection.json", final, tmp_path / "bad-seal")
    state.write_bytes(original)
    plan = seal(tmp_path / "calibration" / "selection.json", final, tmp_path / "sealed")
    result = run_final(plan, tmp_path / "final-run")
    assert all(r["fit_ms"] == 0 for r in result)
    assert all(r["success"] for r in result)
    with pytest.raises(FileExistsError):
        run_final(plan, tmp_path / "another-output")
    _, claim = report(tmp_path / "final-run", plan)
    assert claim["status"] == "NOT_ESTABLISHED"
    raw = tmp_path / "final-run" / "observations.jsonl"
    lines = raw.read_text().splitlines()
    row = json.loads(lines[0])
    row["success"] = False
    lines[0] = json.dumps(row)
    raw.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="provenance mismatch"):
        report(tmp_path / "final-run", plan)


def sealed_plan(tmp_path):
    config = make("smoke")
    baseline = next(
        p
        for p in config["profiles"]
        if p["role"] == "baseline" and p["modalities"] == ["text"] and p["family"] == "rs"
    )
    candidate = copy.deepcopy(baseline)
    candidate.update(id="candidate-control", family="candidate", role="candidate")
    config["profiles"] = [baseline, candidate]
    config["channels"] = [{"id": "clean", "name": "clean"}]
    cfg = tmp_path / "config.json"
    cfg.write_bytes(canonical(config))
    train = make_data(tmp_path / "train.jsonl", "train")
    cal = make_data(tmp_path / "cal.jsonl", "cal")
    final = make_data(tmp_path / "final.jsonl", "final")
    calibrate(cfg, train, cal, tmp_path / "calibration", "text")
    return seal(tmp_path / "calibration" / "selection.json", final, tmp_path / "sealed")


def test_sharded_final_merges_into_the_same_verified_run(tmp_path):
    plan = sealed_plan(tmp_path)
    with pytest.raises(ValueError, match="shard"):
        run_final(plan, tmp_path / "too-many", (0, 3))
    shards = [tmp_path / f"shard-{i}" for i in range(2)]
    for i, d in enumerate(shards):
        run_final(plan, d, (i, 2))
    # Each shard runs once; the merge needs every shard exactly once.
    with pytest.raises(FileExistsError):
        run_final(plan, tmp_path / "again", (0, 2))
    with pytest.raises(ValueError, match="exactly one shard"):
        merge_shards(plan, shards[:1], tmp_path / "partial")
    # A shard edited after its run is rejected.
    raw = shards[1] / "observations.jsonl"
    original = raw.read_bytes()
    raw.write_bytes(original.replace(b'"success":true', b'"success":false', 1))
    with pytest.raises(ValueError, match="changed after the run"):
        merge_shards(plan, shards, tmp_path / "tampered")
    raw.write_bytes(original)
    merge_shards(plan, shards, tmp_path / "merged")
    _, claim = report(tmp_path / "merged", plan)
    assert claim["status"] == "NOT_ESTABLISHED"
    assert len(claim["comparisons"]) == 1
    provenance = json.loads((tmp_path / "merged" / "provenance.json").read_text())
    assert [s["index"] for s in provenance["shards"]] == [0, 1]
    # The merged run is the plan's single use: no second merge, no unsharded run.
    with pytest.raises(FileExistsError):
        merge_shards(plan, shards, tmp_path / "merged-again")
    with pytest.raises(FileExistsError):
        run_final(plan, tmp_path / "whole")
