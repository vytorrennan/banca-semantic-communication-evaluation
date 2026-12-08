"""Splitting profiles by record, sharding every phase, and resuming cut-off runs.

A split or resumed run must measure exactly what one uninterrupted run measures.
"""

import copy
import json

import pytest

from sembench.core import canonical
from sembench.presets import make
from sembench.report import report
from sembench.runner import (
    calibrate,
    check_runs,
    develop,
    merge_shards,
    seal,
    split_spec,
    test as run_final,
    unit_plan,
)
from tests.flaky import CRASH_FLAG

# Measured wall-clock times differ between any two runs; everything else must not.
TIMING = {"fit_ms", "restore_ms", "encode_ms", "decode_ms", "latency_ms", "state_path"}


def records(path, prefix, count):
    rows = [
        {
            "id": f"{prefix}{i}",
            "group": f"{prefix}{i}",
            "modality": "text",
            "value": f"{prefix} payload {i}",
            "provenance": "synthetic",
        }
        for i in range(count)
    ]
    path.write_bytes(b"".join(canonical(r) + b"\n" for r in rows))
    return path


def protocol(tmp_path, name="config.json", esn0_db=8):
    config = make("smoke")
    whole = next(
        p
        for p in config["profiles"]
        if p["role"] == "baseline" and p["modalities"] == ["text"] and p["family"] == "rs"
    )
    # Segmented framing numbers each message, so its sender has state between messages.
    numbered = copy.deepcopy(whole)
    numbered.update(id="rs-numbered", family="rs-numbered")
    numbered["factory"] = "tests.flaky:Factory"
    numbered["settings"].update(framing="segmented", modulation="16qam")
    candidate = copy.deepcopy(whole)
    candidate.update(id="candidate", family="candidate", role="candidate")
    config["profiles"] = [numbered, whole, candidate]
    config["channels"] = [
        {"id": "clean", "name": "clean"},
        {"id": "noisy", "name": "awgn", "esn0_db": esn0_db},
    ]
    path = tmp_path / name
    path.write_bytes(canonical(config))
    return path, json.loads(path.read_text())


def data(tmp_path, count=7):
    return (
        records(tmp_path / "train.jsonl", "train", 2),
        records(tmp_path / "data.jsonl", "data", count),
    )


def measured(run_dir):
    rows = [json.loads(line) for line in (run_dir / "observations.jsonl").read_text().splitlines()]
    keyed = sorted(
        ({k: v for k, v in r.items() if k not in TIMING} for r in rows),
        key=lambda r: (r["profile"], r["modality"], r["condition"], r["sample_id"], r["seed"]),
    )
    return keyed


def test_split_profiles_and_shards_measure_exactly_what_one_run_measures(tmp_path):
    path, config = protocol(tmp_path)
    train, dev = data(tmp_path)
    develop(config, train, dev, tmp_path / "whole", "text")
    shards = [tmp_path / f"shard-{i}" for i in range(3)]
    for i, d in enumerate(shards):
        assert develop(config, train, dev, d, "text", shard=(i, 3), split={"count": 3}) is None
    develop(config, train, dev, tmp_path / "merged", "text", merge=shards)
    whole = measured(tmp_path / "whole")
    assert measured(tmp_path / "merged") == whole
    # The comparison is not vacuous: the numbered sender's results depend on the noise.
    noisy = [r["success"] for r in whole if r["condition"] == "noisy"]
    assert True in noisy and False in noisy
    assert json.loads((tmp_path / "merged" / "provenance.json").read_text())["status"] == (
        "MERGED DEVELOPMENT RUN"
    )


def test_merge_refuses_incomplete_edited_or_mismatched_shards(tmp_path):
    path, config = protocol(tmp_path)
    train, dev = data(tmp_path, count=3)
    shards = [tmp_path / f"shard-{i}" for i in range(2)]
    for i, d in enumerate(shards):
        develop(config, train, dev, d, "text", shard=(i, 2), split={"count": 2, "match": "rs-*"})
    with pytest.raises(ValueError, match="exactly one shard"):
        develop(config, train, dev, tmp_path / "m1", "text", merge=shards[:1])
    raw = shards[1] / "observations.jsonl"
    original = raw.read_bytes()
    raw.write_bytes(original.replace(b'"success":true', b'"success":false', 1))
    with pytest.raises(ValueError, match="changed after the run"):
        develop(config, train, dev, tmp_path / "m2", "text", merge=shards)
    raw.write_bytes(original)
    provenance = shards[1] / "provenance.json"
    original = provenance.read_bytes()
    doc = json.loads(original)
    doc["snapshot"]["environment"]["platform"] = "another machine"
    provenance.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="same environment"):
        develop(config, train, dev, tmp_path / "m3", "text", merge=shards)
    provenance.write_bytes(original)
    other = dict(config, campaign="another")
    with pytest.raises(ValueError, match="another configuration"):
        develop(other, train, dev, tmp_path / "m4", "text", merge=shards)
    other_data = records(tmp_path / "other.jsonl", "other", 3)
    with pytest.raises(ValueError, match="different data"):
        develop(config, train, other_data, tmp_path / "m5", "text", merge=shards)
    with pytest.raises(ValueError, match="not a calibration shard"):
        calibrate(path, train, dev, tmp_path / "m6", "text", merge=shards)
    develop(config, train, dev, tmp_path / "merged", "text", merge=shards)


def test_a_cut_off_run_resumes_after_its_last_saved_record(tmp_path, monkeypatch):
    path, config = protocol(tmp_path)
    train, dev = data(tmp_path)
    develop(config, train, dev, tmp_path / "whole", "text")
    flag = tmp_path / "crash"
    flag.touch()
    monkeypatch.setenv(CRASH_FLAG, str(flag))
    out = tmp_path / "cut"
    with pytest.raises(RuntimeError, match="profile failed"):
        develop(config, train, dev, out, "text")
    # Records 0-3 of the crashing profile were saved before it stopped.
    progress = list((out / "units").glob("rs-numbered-*.progress"))[0]
    assert len(progress.read_text().splitlines()) == 4
    assert (out / "FAILED.json").exists()
    with pytest.raises(FileExistsError, match="--resume"):
        develop(config, train, dev, out, "text")
    changed = dict(config, campaign="another")
    with pytest.raises(ValueError, match="config_sha256"):
        develop(changed, train, dev, out, "text", resume=True)
    # A cut-off line is discarded and its record measured again.
    rows_file = progress.with_suffix(".jsonl")
    with rows_file.open("ab") as f:
        f.write(b'{"half a row')
    flag.unlink()
    develop(config, train, dev, out, "text", resume=True)
    assert measured(out) == measured(tmp_path / "whole")
    assert not (out / "FAILED.json").exists()
    log = [json.loads(line) for line in (out / "interruptions.jsonl").read_text().splitlines()]
    assert len(log) == 1 and "injected crash" in json.dumps(log[0]["failure"])
    with pytest.raises(FileExistsError):
        develop(config, train, dev, out, "text", resume=True)


def test_split_calibration_merges_into_a_lock_that_seals(tmp_path):
    path, config = protocol(tmp_path)
    train, cal = data(tmp_path, count=4)
    final = records(tmp_path / "final.jsonl", "final", 4)
    shards = [tmp_path / f"cal-{i}" for i in range(2)]
    for i, d in enumerate(shards):
        assert calibrate(path, train, cal, d, "text", shard=(i, 2), split={"count": 2}) is None
    lock = calibrate(path, train, cal, tmp_path / "calibration", "text", merge=shards)
    # The lock points at the merged run's own copies of the trained states.
    for per_modality in lock["states"].values():
        for state in per_modality.values():
            assert state["path"].startswith(str((tmp_path / "calibration").resolve()))
    whole = calibrate(path, train, cal, tmp_path / "whole", "text")
    assert lock["selection"] == whole["selection"] and lock["matched"] == whole["matched"]
    assert seal(tmp_path / "calibration" / "selection.json", final, tmp_path / "sealed")


def sealed(tmp_path):
    path, config = protocol(tmp_path)
    train, cal = data(tmp_path, count=4)
    final = records(tmp_path / "final.jsonl", "final", 6)
    calibrate(path, train, cal, tmp_path / "calibration", "text")
    return seal(tmp_path / "calibration" / "selection.json", final, tmp_path / "sealed")


def test_final_shards_with_split_profiles_merge_into_one_final_run(tmp_path):
    plan = sealed(tmp_path)
    shards = [tmp_path / f"final-{i}" for i in range(2)]
    for i, d in enumerate(shards):
        run_final(plan, d, (i, 2), split=split_spec(3, parts_profiles=["rs-numbered"]))
    merge_shards(plan, shards, tmp_path / "merged")
    _, claim = report(tmp_path / "merged", plan)
    assert claim["status"] == "NOT_ESTABLISHED"


def test_a_cut_off_final_run_resumes_without_spending_the_holdout_again(tmp_path, monkeypatch):
    plan = sealed(tmp_path)
    flag = tmp_path / "crash"
    flag.touch()
    monkeypatch.setenv(CRASH_FLAG, str(flag))
    out = tmp_path / "final"
    with pytest.raises(RuntimeError, match="profile failed"):
        run_final(plan, out)
    # A monitor reads the saved records of a run that has not finished.
    assert check_runs(plan, [out])["status"] == "no failure so far; not a result"
    flag.unlink()
    # A new directory is a second use of the holdout, not a continuation.
    with pytest.raises(FileExistsError):
        run_final(plan, tmp_path / "elsewhere", resume=True)
    with pytest.raises(ValueError, match="another plan, shard or split"):
        run_final(plan, out, split={"count": 2}, resume=True)
    run_final(plan, out, resume=True)
    _, claim = report(out, plan)
    assert claim["status"] == "NOT_ESTABLISHED"


def test_a_profile_list_splits_exactly_those_profiles_and_refuses_unknown_ids(tmp_path):
    _, config = protocol(tmp_path)
    units = unit_plan(config, "text", split=split_spec(4, parts_profiles=["rs-numbered"]))
    assert {u["profile"]: u["parts"] for u in units} == {
        "rs-numbered": 4,
        next(p["id"] for p in config["profiles"] if p["family"] == "rs"): 1,
        "candidate": 1,
    }
    with pytest.raises(ValueError, match="not in the configuration"):
        unit_plan(config, "text", split=split_spec(4, parts_profiles=["rs-numberd"]))
    with pytest.raises(ValueError, match="empty"):
        split_spec(4, parts_profiles=[])
