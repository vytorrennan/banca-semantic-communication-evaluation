"""Development, calibration, preregistration, and one-use final evaluation."""

import datetime
import fnmatch
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .core import MODALITIES, EarlyStop, canonical, digest, filehash, load_json, write_json
from .data import audit, read_manifest
from .gate import FinalChecker, pending_evidence, preflight, projected_problems
from .metrics import binomial_lower
from .protocol import consume_final, snapshot, validate
from .statistics import (
    assumed_final_groups,
    budget_margin,
    cells,
    comparison_count,
    frozen_cells,
    frozen_profiles,
    load_observations,
    size_guard,
    summarize,
)

# Fail-fast order: candidates first, then the competitors, slowest code last.
FAMILY_ORDER = ("rs", "conv", "ldpc5g", "polar5g", "turbo")


def run_rank(profile):
    if profile["role"] == "candidate":
        return (0, 0, "")
    if profile["role"] == "control":
        return (3, 0, "")
    family = profile["family"]
    # Unknown families go before turbo, the known slowest.
    position = FAMILY_ORDER.index(family) if family in FAMILY_ORDER else len(FAMILY_ORDER) - 1.5
    return (1, position, family)


NO_SPLIT = {"count": 1, "match": "*", "profiles": None}


def split_spec(parts=1, parts_match="*", parts_profiles=None):
    """How a run splits its profiles; recorded, and equal across every shard."""
    if int(parts) != parts or parts < 1:
        raise ValueError("parts must be a positive integer")
    names = None if parts_profiles is None else sorted(set(parts_profiles))
    if names is not None and not names:
        raise ValueError("the list of profiles to split is empty")
    return {"count": int(parts), "match": parts_match, "profiles": names}


def unit_plan(config, track, allowed=None, split=None):
    """Work units of a run: each profile whole, or split into record ranges.

    A profile is split into split["count"] parts when its id matches split["match"]
    and, if split["profiles"] lists ids, is one of them. A split profile measures
    exactly the rows an unsplit one would (see experiment.run_profile).
    """
    split = {**NO_SPLIT, **(split or {})}
    listed = split["profiles"]
    if listed is not None:
        unknown = sorted(set(listed) - {p["id"] for p in config["profiles"]})
        if unknown:
            raise ValueError(
                f"{len(unknown)} profile(s) to split are not in the configuration, for "
                f"example {unknown[0]!r}; give exact profile ids"
            )
    modalities = set(MODALITIES if track == "mixed" else (track,))
    units = []
    for p in config["profiles"]:
        if allowed is not None and p["id"] not in allowed:
            continue
        if not set(p.get("modalities", MODALITIES)) & modalities:
            continue
        chosen = fnmatch.fnmatchcase(p["id"], split["match"]) and (
            listed is None or p["id"] in listed
        )
        k = split["count"] if chosen else 1
        units += [{"profile": p["id"], "part": i, "parts": k} for i in range(k)]
    return units


def shard_units(units, index, count):
    """Units of one shard: every count-th unit, sorted by profile id and part."""
    ordered = sorted(units, key=unit_key)
    if not 0 <= index < count <= len(ordered):
        raise ValueError(f"shard {index} of {count}: need 0 <= index < count <= {len(ordered)}")
    return ordered[index::count]


def unit_key(unit):
    return (unit["profile"], unit["part"], unit["parts"])


def unit_name(unit):
    readable = re.sub(r"[^A-Za-z0-9._-]+", "_", unit["profile"])[:80]
    return f"{readable}-{digest(unit['profile'])[:10]}-part{unit['part'] + 1}of{unit['parts']}"


def recover(rows_path, progress_path):
    """Records already measured by an interrupted unit; cut anything after them."""
    done, end, kept = [], 0, b""
    if progress_path.exists():
        data = progress_path.read_bytes()
        # The last line is complete only if the newline after it was written.
        for line in data.split(b"\n")[:-1]:
            entry = json.loads(line)
            done.append([entry["modality"], entry["sample"]])
            end = entry["end"]
            kept += line + b"\n"
    size = rows_path.stat().st_size if rows_path.exists() else 0
    if size < end:
        raise ValueError(f"{rows_path} is shorter than its progress record; discard this run")
    with rows_path.open("ab") as f:
        f.truncate(end)
    progress_path.write_bytes(kept)
    return done


def begin_run(out, run, resume):
    """Record what this run measures, or check that a resumed run measures the same."""
    meta = out / "run.json"
    if not meta.exists():
        write_json(meta, run)
        return
    if not resume:
        raise FileExistsError(
            f"{out} holds an interrupted run; continue it with --resume, or use a new "
            "output directory"
        )
    old = load_json(meta)
    differ = [
        key
        for key in run
        if (sorted(map(unit_key, old.get(key, ()))) if key == "units" else old.get(key))
        != (sorted(map(unit_key, run[key])) if key == "units" else run[key])
    ]
    if differ:
        raise ValueError(
            f"cannot resume {out}: {', '.join(differ)} differ from the interrupted run "
            "(code, environment, configuration, data and units must all be unchanged)"
        )
    failed = out / "FAILED.json"
    entry = {
        "resumed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "failure": load_json(failed) if failed.exists() else None,
    }
    with (out / "interruptions.jsonl").open("ab") as log:
        log.write(canonical(entry) + b"\n")
    failed.unlink(missing_ok=True)


def execute(
    config,
    train,
    data,
    out,
    track,
    phase,
    allowed=None,
    states=None,
    conditions=None,
    checkpoint=None,
    units=None,
    resume=False,
    identity=None,
):
    """Run every unit, saving each record's rows as soon as they exist.

    An interrupted run continues with `resume`: finished units are kept, a cut-off
    unit continues after its last saved record, and nothing is measured twice.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "observations.jsonl"
    if raw.exists():
        raise FileExistsError(f"refusing to overwrite {raw}")
    initial_snapshot = snapshot(config)
    input_paths = {"train": Path(train), "data": Path(data)}
    input_hashes = {k: filehash(p) for k, p in input_paths.items()}
    profiles = {p["id"]: p for p in config["profiles"]}
    if units is None:
        units = unit_plan(config, track, allowed)
    if checkpoint:
        units = sorted(units, key=lambda u: run_rank(profiles[u["profile"]]))
    begin_run(
        out,
        {
            "phase": phase,
            "track": track,
            "config_sha256": digest(config),
            "inputs": input_hashes,
            "snapshot_sha256": digest(initial_snapshot),
            "units": units,
            "identity": identity or {},
        },
        resume,
    )
    print(f"environment snapshot {digest(initial_snapshot)[:16]}", flush=True)
    unit_dir = out / "units"
    unit_dir.mkdir(exist_ok=True)
    # A profile is judged only once every one of its parts is in this run.
    parts_left = {u["profile"]: u["parts"] for u in units}
    pending = defaultdict(list)
    finished = []
    failures = []
    with tempfile.TemporaryDirectory(prefix="sembench-worker-") as td:
        for i, unit in enumerate(units):
            profile = profiles[unit["profile"]]
            name = unit_name(unit)
            rows_path = unit_dir / f"{name}.jsonl"
            progress = unit_dir / f"{name}.progress"
            marker = unit_dir / f"{name}.done"
            label = profile["id"] + (
                f" part {unit['part'] + 1}/{unit['parts']}" if unit["parts"] > 1 else ""
            )
            if marker.exists():
                if filehash(rows_path) != load_json(marker)["sha256"]:
                    raise ValueError(f"{rows_path} changed after it finished")
                print(f"[{i + 1}/{len(units)}] {phase} {label}: already finished", flush=True)
            else:
                done = recover(rows_path, progress)
                note = f", continuing after {len(done)} finished records" if done else ""
                print(f"[{i + 1}/{len(units)}] {phase} {label}{note}", flush=True)
                req = {
                    "config": config,
                    "profile": profile,
                    "train": str(Path(train).resolve()),
                    "data": str(Path(data).resolve()),
                    "phase": phase,
                    "track": track,
                    "artifact_dir": str((out / "states").resolve()),
                    "states": states,
                    "conditions": (conditions or {}).get(profile["id"]) if conditions else None,
                    "part": unit["part"],
                    "parts": unit["parts"],
                    "done": done,
                    "progress": str(progress.resolve()),
                }
                request = Path(td) / "request.json"
                write_json(request, req)
                try:
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "sembench.worker",
                            str(request),
                            str(rows_path.resolve()),
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        start_new_session=True,
                    )
                    try:
                        stdout, stderr = proc.communicate(
                            timeout=config.get("profile_timeout_seconds", 3600)
                        )
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.communicate()
                        raise TimeoutError("profile and child processes exceeded wall-clock limit")
                    if proc.returncode != 0:
                        if proc.returncode < 0:
                            # Killed by a signal, often the out-of-memory killer: no traceback.
                            name = signal.Signals(-proc.returncode).name
                            raise RuntimeError(
                                f"profile process killed by {name}; on SIGKILL check whether "
                                f"the machine ran out of memory. {stderr[-8000:]}"
                            )
                        raise RuntimeError(stderr[-8000:])
                    if any(filehash(input_paths[k]) != h for k, h in input_hashes.items()):
                        raise RuntimeError("input manifests changed DURING run")
                    if snapshot(config) != initial_snapshot:
                        raise RuntimeError(
                            "implementation/environment changed DURING run; discard and rerun"
                        )
                except Exception as e:
                    failures.append(
                        {"profile": profile["id"], "unit": unit, "exception": f"{type(e).__name__}: {e}"}
                    )
                    write_json(
                        out / "FAILED.json",
                        {
                            "failures": failures,
                            "status": "INCOMPLETE; no winners may be claimed. A run cut off by "
                            "a timeout or a lost machine can continue with --resume; a code "
                            "or data change needs a new run",
                        },
                    )
                    raise RuntimeError(
                        f"profile failed; run incomplete, see {out / 'FAILED.json'}"
                    ) from e
                write_json(marker, {"sha256": filehash(rows_path), "unit": unit})
            if checkpoint:
                pending[profile["id"]].extend(load_observations(rows_path))
                parts_left[profile["id"]] -= 1
                if parts_left[profile["id"]]:
                    continue
                new = pending.pop(profile["id"])
                finished.extend(new)
                problems = checkpoint(profile, new, finished)
                if problems:
                    alpha = config["claims"].get("alpha", 0.05)
                    write_json(out / "summary.json", summarize(finished, alpha))
                    write_json(
                        out / "STOPPED_EARLY.json",
                        {
                            "phase": phase,
                            "after_profile": profile["id"],
                            "problems": problems,
                            "status": "INCOMPLETE; the claim cannot hold, and no claim may be made from this run",
                        },
                    )
                    raise EarlyStop(phase, problems)
    joined = out / "observations.jsonl.partial"
    with joined.open("wb") as sink:
        for unit in units:
            with (unit_dir / f"{unit_name(unit)}.jsonl").open("rb") as source:
                shutil.copyfileobj(source, sink)
        sink.flush()
        os.fsync(sink.fileno())
    joined.replace(raw)
    # The joined file holds every row; the .done markers keep each unit's hash.
    for unit in units:
        for suffix in (".jsonl", ".progress"):
            (unit_dir / f"{unit_name(unit)}{suffix}").unlink(missing_ok=True)
    rows = load_observations(raw)
    if not rows:
        raise ValueError("no observations produced")
    write_json(out / "summary.json", summarize(rows, config["claims"].get("alpha", 0.05)))
    return rows


def select_policies(cfg, summary, modalities, final_groups):
    """Freeze contenders at each budget and session length, per family and modality.

    Final data never influences selection. Unmet target settings remain visible.
    """
    cl = cfg["claims"]
    target = cl["target_success"]
    alpha = cl.get("alpha", 0.05)
    profiles = {p["id"]: p for p in cfg["profiles"]}

    def provable(r, modality):
        # The cost claim needs a lower bound at the target, not a point estimate at it:
        # would a final run with this success rate clear the bound?
        n = final_groups[modality]
        return binomial_lower(round(r["success"] * n), n, alpha) >= target

    policies = []
    for modality in modalities:
        for condition in cfg["channels"]:
            rows = [
                r
                for r in summary
                if r["modality"] == modality and r["condition"] == condition["id"]
            ]
            for family in sorted({r["family"] for r in rows}):
                candidates = [r for r in rows if r["family"] == family and r["clean_failures"] == 0]
                if not candidates:
                    continue
                for session in cfg["session_lengths"]:
                    for budget in cfg["budgets"]:
                        feasible = [
                            r
                            for r in candidates
                            if r["uses_mean"] + r["state_bits"] / session <= budget
                        ]
                        pool = feasible or candidates
                        qualifying = [r for r in feasible if r["success"] >= target]
                        # Competitors stay at the cheapest point at the target. A candidate's
                        # cost pick prefers profiles that can prove the target on fresh data.
                        safe = [
                            r
                            for r in qualifying
                            if profiles[r["profile"]]["role"] == "candidate"
                            and provable(r, modality)
                        ]
                        if qualifying:
                            winner = min(
                                safe or qualifying,
                                key=lambda r: (
                                    r["uses_mean"] + r["state_bits"] / session,
                                    -r["success"],
                                    r["profile"],
                                ),
                            )
                        else:
                            winner = min(
                                pool,
                                key=lambda r: (
                                    -r["success"],
                                    r["uses_mean"] + r["state_bits"] / session,
                                    r["profile"],
                                ),
                            )
                        costs = [r["uses_mean"] + r["state_bits"] / session for r in feasible]
                        policies.append(
                            {
                                "family": family,
                                "modality": modality,
                                "condition": condition["id"],
                                "session": session,
                                "budget": budget,
                                "profile": winner["profile"],
                                "calibration_target_met": bool(qualifying),
                                # Calibration costs, for the robustness size rule when a
                                # family cannot reach the target at any size it was offered.
                                "selected_cost": winner["uses_mean"]
                                + winner["state_bits"] / session,
                                "largest_feasible_cost": max(costs, default=None),
                                "role": profiles[winner["profile"]]["role"],
                            }
                        )
    return policies


def group_counts(rows):
    groups = defaultdict(set)
    for r in rows:
        groups[r["modality"]].add(r["group"])
    return {m: len(g) for m, g in groups.items()}


def selection_checkpoint(cfg, track, allowed_modalities):
    """Early check for develop and calibrate: after the candidates and each competitor family."""
    remaining = defaultdict(int)
    for p in cfg["profiles"]:
        if set(p.get("modalities", MODALITIES)) & set(allowed_modalities):
            remaining[run_rank(p)] += 1

    def check(profile, new, rows):
        remaining[run_rank(profile)] -= 1
        if remaining[run_rank(profile)] or profile["role"] == "control":
            return []
        summary = summarize(rows, cfg["claims"].get("alpha", 0.05))
        if profile["role"] == "candidate":
            usable = {
                (r["modality"], r["condition"]) for r in summary if r["clean_failures"] == 0
            }
            return [
                f"{m}/{c['id']}: every candidate profile failed on the clean channel"
                for m in allowed_modalities
                for c in cfg["channels"]
                if (m, c["id"]) not in usable
            ]
        return selection_problems(cfg, track, summary, rows)[1]

    return check


def selection_problems(cfg, track, summary, rows):
    modalities = MODALITIES if track == "mixed" else (track,)
    final_groups = assumed_final_groups(cfg, track, group_counts(rows))
    policies = select_policies(cfg, summary, modalities, final_groups)
    matched = size_matched(policies, summary, cfg, rows, final_groups, track)
    lock = {"config": cfg, "track": track, "selection": policies, "matched": matched}
    return (policies, matched, final_groups), projected_problems(lock, rows, final_groups, summary)


def run_shard(cfg, train, data, out, track, phase, shard, split, resume):
    """One shard of a split development or calibration run. Judged only once merged."""
    split = {**NO_SPLIT, **(split or {})}
    units = shard_units(unit_plan(cfg, track, None, split), *shard)
    identity = {"shard": list(shard), "parts": split}
    execute(cfg, train, data, out, track, phase, units=units, resume=resume, identity=identity)
    out = Path(out)
    write_json(
        out / "provenance.json",
        {
            "phase": phase,
            "track": track,
            "config_sha256": digest(cfg),
            "inputs": {"train": filehash(train), "data": filehash(data)},
            "snapshot": snapshot(cfg),
            "shard": {"index": shard[0], "count": shard[1], "units": sorted(units, key=unit_key)},
            "parts": split,
            "observations_sha256": filehash(out / "observations.jsonl"),
            "status": f"ONE {phase.upper()} SHARD; merge every shard to judge it",
        },
    )


def check_shard_set(shards, expected_units, label):
    """Every shard index exactly once, each with exactly its assigned units."""
    shards.sort(key=lambda item: item[0]["shard"]["index"])
    count = shards[0][0]["shard"]["count"] if shards else 0
    if [p["shard"]["index"] for p, _ in shards] != list(range(count)) or any(
        p["shard"]["count"] != count for p, _ in shards
    ):
        raise ValueError(f"need exactly one shard for each index 0..{count - 1}")
    specs = {canonical({**NO_SPLIT, **p.get("parts", {})}) for p, _ in shards}
    if len(specs) != 1:
        raise ValueError(f"{label}: shards split their profiles differently (--parts)")
    spec = json.loads(specs.pop())
    for p, d in shards:
        units = expected_units(spec)
        assigned = sorted(map(unit_key, shard_units(units, p["shard"]["index"], count)))
        recorded = p["shard"].get("units")
        if recorded is None:  # a final shard written before profiles could be split
            recorded = [{"profile": q, "part": 0, "parts": 1} for q in p["shard"]["profiles"]]
        if sorted(map(unit_key, recorded)) != assigned:
            raise ValueError(f"{d}: shard ran other profiles than its assignment")
    return spec


def join_observations(dirs, out):
    merged = Path(out) / "observations.jsonl"
    if merged.exists():
        raise FileExistsError(f"refusing to overwrite {merged}")
    Path(out).mkdir(parents=True, exist_ok=True)
    partial = merged.with_name("observations.jsonl.partial")
    with partial.open("wb") as sink:
        for d in dirs:
            with (Path(d) / "observations.jsonl").open("rb") as source:
                shutil.copyfileobj(source, sink)
    partial.replace(merged)
    return merged


def merge_runs(cfg, train, data, track, phase, shard_dirs, out):
    """Verify every shard of a split development or calibration run and join them.

    Returns the joined rows and the code/environment snapshot every shard ran under.
    """
    hashes = {"train": filehash(train), "data": filehash(data)}
    shards = []
    for d in map(Path, shard_dirs):
        if not (d / "provenance.json").exists():
            raise ValueError(f"{d}: not a finished shard (no provenance.json)")
        prov = load_json(d / "provenance.json")
        if prov.get("phase") != phase or "shard" not in prov:
            raise ValueError(f"{d}: not a {phase} shard")
        if prov["track"] != track:
            raise ValueError(f"{d}: shard ran the {prov['track']} track")
        if prov["config_sha256"] != digest(cfg):
            raise ValueError(f"{d}: shard ran another configuration")
        if prov["inputs"] != hashes:
            raise ValueError(f"{d}: shard ran on different data")
        if filehash(d / "observations.jsonl") != prov["observations_sha256"]:
            raise ValueError(f"{d}: shard observations changed after the run")
        shards.append((prov, d))
    check_shard_set(
        shards, lambda split: unit_plan(cfg, track, None, split), phase
    )
    if len({digest(p["snapshot"]) for p, _ in shards}) != 1:
        raise ValueError(
            "shards ran under different code, packages or platforms (the snapshot in each "
            "provenance.json); every shard must run in the same environment"
        )
    out = Path(out)
    merged = join_observations([d for _, d in shards], out)
    # Each shard trained its own copy of a profile's state; they must agree.
    for _, d in shards:
        for state in sorted((d / "states").glob("*")) if (d / "states").exists() else ():
            target = out / "states" / state.name
            if target.exists():
                if target.read_bytes() != state.read_bytes():
                    raise ValueError(
                        f"{state.name}: shards trained different states for one profile; "
                        "training is not reproducible, so this run cannot be split"
                    )
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(state, target)
    rows = load_observations(merged)
    if any(r["phase"] != phase for r in rows):
        raise ValueError(f"shards contain non-{phase} observations")
    write_json(out / "summary.json", summarize(rows, cfg["claims"].get("alpha", 0.05)))
    write_json(
        out / "provenance.json",
        {
            "phase": phase,
            "track": track,
            "config_sha256": digest(cfg),
            "inputs": hashes,
            "observations_sha256": filehash(merged),
            "status": f"MERGED {phase.upper()} RUN",
            "shards": [
                {
                    "index": p["shard"]["index"],
                    "directory": str(d.resolve()),
                    "observations_sha256": p["observations_sha256"],
                    "units": len(p["shard"]["units"]),
                }
                for p, d in shards
            ],
        },
    )
    return rows, shards[0][0]["snapshot"]


def stop_if(fail_fast, problems, out, phase):
    """A merged run judged with --fail-fast stops the way an unsplit one would."""
    if not (fail_fast and problems):
        return
    write_json(
        Path(out) / "STOPPED_EARLY.json",
        {
            "phase": phase,
            "after_profile": "merge",
            "problems": problems,
            "status": "INCOMPLETE; the claim cannot hold, and no claim may be made from this run",
        },
    )
    raise EarlyStop(phase, problems)


def develop(
    cfg,
    train,
    data,
    out,
    track,
    fail_fast=False,
    shard=None,
    split=None,
    resume=False,
    merge=None,
):
    """Development run, whole, as one shard (returns None), or merged from shards."""
    modalities = MODALITIES if track == "mixed" else (track,)
    if merge:
        rows, _ = merge_runs(cfg, train, data, track, "development", merge, out)
        problems = selection_problems(cfg, track, summarize(rows), rows)[1]
        stop_if(fail_fast, problems, out, "development")
    elif shard:
        run_shard(cfg, train, data, out, track, "development", shard, split, resume)
        return None
    else:
        checkpoint = selection_checkpoint(cfg, track, modalities) if fail_fast else None
        units = unit_plan(cfg, track, None, split)
        rows = execute(
            cfg, train, data, out, track, "development",
            checkpoint=checkpoint, units=units, resume=resume,
        )
        problems = selection_problems(cfg, track, summarize(rows), rows)[1]
    write_json(Path(out) / "precheck.json", {"problems": problems})
    return problems


def calibrate(
    config_path,
    train,
    calibration,
    out,
    track,
    fail_fast=False,
    shard=None,
    split=None,
    resume=False,
    merge=None,
):
    """Calibration run and selection lock, whole, as one shard (returns None), or merged."""
    cfg = validate(load_json(config_path))
    split_audit = audit({"train": train, "calibration": calibration})
    modalities = MODALITIES if track == "mixed" else (track,)
    if merge:
        rows, ran_under = merge_runs(cfg, train, calibration, track, "calibration", merge, out)
    elif shard:
        run_shard(
            cfg, train, calibration, out, track, "calibration", shard, split, resume
        )
        return None
    else:
        checkpoint = selection_checkpoint(cfg, track, modalities) if fail_fast else None
        units = unit_plan(cfg, track, None, split)
        rows = execute(
            cfg, train, calibration, out, track, "calibration",
            checkpoint=checkpoint, units=units, resume=resume,
        )
        ran_under = snapshot(cfg)
    summary = summarize(rows)
    (policies, matched, final_groups), problems = selection_problems(cfg, track, summary, rows)
    if merge:
        stop_if(fail_fast, problems, out, "calibration")
    states = {}
    for row in rows:
        if row["modality"] in states.get(row["profile"], {}):
            continue
        # The run's own copy: a merged run's shard directories may later be removed.
        path = (Path(out) / "states" / Path(row["state_path"]).name).resolve()
        if filehash(path) != row["state_sha256"]:
            raise ValueError(f"{path}: trained state does not match its observations")
        states.setdefault(row["profile"], {})[row["modality"]] = {
            "path": str(path),
            "sha256": row["state_sha256"],
            "bytes": row["raw_state_bytes"],
        }
    lock = {
        "states": states,
        "schema": 1,
        "track": track,
        "config": cfg,
        "selection": policies,
        "matched": matched,
        # Would a final run that looks like this calibration support the primary claim?
        "precheck": {"problems": problems, "assumed_final_groups": final_groups},
        "split_audit": split_audit,
        "train_path": str(Path(train).resolve()),
        "calibration_path": str(Path(calibration).resolve()),
        "snapshot": ran_under,
        "raw_calibration_sha256": filehash(Path(out) / "observations.jsonl"),
    }
    write_json(Path(out) / "selection.json", lock)
    return lock


def size_matched(policies, summary, cfg, rows=None, final_groups=None, track=None):
    """Candidate choices for the robustness claim, one per competitor cell.

    Robustness asks whether the candidate is as reliable using no more size than
    the competitor. Cheapest-at-target selection answers the cost question instead:
    it parks a fine-grained candidate at the edge of the target while a coarse
    competitor overshoots. Here the candidate takes its most reliable calibrated
    profile costing no more than the competitor's choice, or than the largest size
    the competitor was offered when it could not reach the target.

    A profile just under the competitor's size cannot pass the final "not bigger"
    check: that check needs a confidence bound at zero, and sampling noise alone
    puts the bound below it. So when the competitor's size is a paired measurement,
    only profiles with a big enough calibration saving qualify (see `size_guard`).
    """
    cl = cfg.get("claims", {})
    comparisons = comparison_count(cfg, track) if track else 1
    by_cell = cells(rows) if rows is not None else {}
    state = {(r["profile"], r["modality"], r["condition"]): r["state_bits"] for r in summary}
    costs = {}

    def cost(r, session):
        return r["uses_mean"] + r["state_bits"] / session

    def group_uses(key):
        # Mean channel uses per independent group, in group order, computed on demand.
        if key not in costs:
            groups = defaultdict(list)
            for row in by_cell.get(key, ()):
                groups[row["group"]].append(row["uses"])
            names = sorted(groups)
            costs[key] = names, np.array([np.mean(groups[g]) for g in names], float)
        return costs[key]

    def guard(r, bp, paired):
        session = bp["session"]
        ck = (r["profile"], r["modality"], r["condition"])
        bk = (bp["profile"], bp["modality"], bp["condition"])
        c_names, c_uses = group_uses(ck)
        b_names, b_uses = group_uses(bk)
        if c_names != b_names or not c_names:
            # No paired groups to measure spread on: the point saving is all there is.
            saving = (bp["selected_cost"] - cost(r, session)) / max(bp["selected_cost"], 1e-12)
            allowed = cl.get("max_size_increase", 0.0)
            met = saving >= -allowed or not paired
            return {"saving": saving, "needed": -allowed, "spread": None, "met": met}
        c_cost = c_uses + state[ck] / session
        b_cost = b_uses + state[bk] / session
        n_final = (final_groups or {}).get(bp["modality"], len(c_names))
        # An unseen jump is one more message's channel uses; provisioning does not repeat.
        step = float(c_uses.mean())
        result = size_guard(c_cost, b_cost, n_final, comparisons, cl, step=step)
        # Budgets are checked on the final mean, so they get the same allowance for drift.
        if budget_margin(c_cost, n_final, comparisons, cl, step=step) > bp["budget"]:
            result = {**result, "met": False, "over_budget_risk": True}
        elif not paired:
            # A competitor at its fallback is measured by calibration costs alone.
            result = {**result, "met": True}
        return result

    clean = defaultdict(list)
    for r in summary:
        if r["role"] == "candidate" and r["clean_failures"] == 0:
            clean[(r["family"], r["modality"], r["condition"])].append(r)
    baselines = [p for p in policies if p["role"] == "baseline"]
    matched = []
    for family in sorted({p["family"] for p in policies if p["role"] == "candidate"}):
        for bp in baselines:
            paired = bp.get("calibration_target_met") is not False
            cap = bp["selected_cost"] if paired else bp["largest_feasible_cost"]
            if cap is None:
                continue
            session = bp["session"]
            options = [
                r
                for r in clean[(family, bp["modality"], bp["condition"])]
                if cost(r, session) <= min(cap, bp["budget"])
            ]
            if not options:
                continue
            guards = {r["profile"]: guard(r, bp, paired) for r in options}
            safe = [r for r in options if guards[r["profile"]]["met"]]
            if safe:
                # Ties go to the largest safe profile: robustness gives no credit for
                # being smaller, and a tie at saturated calibration success cannot tell
                # the tied profiles apart, so take the most redundancy that still fits.
                winner = min(safe, key=lambda r: (-r["success"], -cost(r, session), r["profile"]))
            else:
                # Nothing is safe. Keep the likeliest to pass and record that it is not.
                winner = max(
                    options,
                    key=lambda r: (
                        guards[r["profile"]]["saving"] - guards[r["profile"]]["needed"],
                        r["profile"],
                    ),
                )
            matched.append(
                {
                    "family": family,
                    "competitor": bp["family"],
                    "modality": bp["modality"],
                    "condition": bp["condition"],
                    "session": session,
                    "budget": bp["budget"],
                    "profile": winner["profile"],
                    "role": "candidate",
                    "selected_cost": cost(winner, session),
                    "size_cap": cap,
                    "size_guard": guards[winner["profile"]],
                    "calibration_success": winner["success"],
                }
            )
    return matched


def seal(selection, final_manifest, out, fail_fast=False):
    selection = Path(selection)
    lock = load_json(selection)
    cfg = validate(lock["config"])
    # A new code/environment snapshot invalidates calibration instead of quietly retesting.
    if snapshot(cfg) != lock["snapshot"]:
        raise ValueError(
            "code, adapter, dependencies or environment changed after calibration; recalibrate"
        )
    split_audit = audit(
        {
            "train": lock["train_path"],
            "calibration": lock["calibration_path"],
            "final": final_manifest,
        }
    )
    for split in ("train", "calibration"):
        if split_audit[split] != lock["split_audit"][split]:
            raise ValueError("training/calibration data changed since model selection")
    for per_modality in lock["states"].values():
        for state in per_modality.values():
            if filehash(state["path"]) != state["sha256"]:
                raise ValueError("trained model state changed since calibration")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plan.json"
    if path.exists():
        raise FileExistsError("sealed plan already exists")
    from .statistics import power

    modalities = MODALITIES if lock["track"] == "mixed" else (lock["track"],)
    final_groups = {}
    for r in read_manifest(final_manifest, modalities, load=False, verify=False):
        final_groups.setdefault(r["modality"], set()).add(r["group"])
    counts = {m: len(g) for m, g in final_groups.items()}
    sizing = power(cfg, lock["track"], counts)
    warnings = preflight(cfg, lock["track"]) + list(lock.get("precheck", {}).get("problems", []))
    for modality, entry in sizing["modalities"].items():
        if entry.get("feasible") is False:
            warnings.append(
                f"{modality}: too few independent final groups for the primary claim "
                f"({entry['groups_available']})"
            )
        elif entry.get("feasible_when_both_at_target") is False:
            warnings.append(
                f"{modality}: feasible only in the best case; systems that fail at about "
                "1 - target_success need more independent final groups"
            )
    assumed = lock.get("precheck", {}).get("assumed_final_groups", {})
    for modality, n in counts.items():
        if n < assumed.get(modality, 0):
            warnings.append(
                f"{modality}: calibration chose safe sizes assuming {assumed[modality]} final "
                f"groups, but this final set has {n}; set claims.planned_final_groups and "
                "recalibrate"
            )
    if fail_fast and warnings:
        raise EarlyStop("seal", warnings)
    plan = {
        "selection": lock,
        "final_path": str(Path(final_manifest).resolve()),
        "final_sha256": filehash(final_manifest),
        "split_audit": split_audit,
        # Recorded before the holdout is spent, so an infeasible test is visible.
        "power": sizing,
        "warnings": warnings,
        # Not a reason to stop: report --attestation can still supply these.
        "pending_evidence": pending_evidence(cfg),
    }
    plan["sha256"] = digest(plan)
    write_json(path, plan)
    return path


def verify_plan(plan_path):
    """Check that a sealed plan, its data, states and environment are unchanged."""
    plan = load_json(plan_path)
    recorded = plan.pop("sha256")
    if digest(plan) != recorded:
        raise ValueError("sealed plan was edited")
    lock = plan["selection"]
    cfg = validate(lock["config"])
    if snapshot(cfg) != lock["snapshot"]:
        raise ValueError("implementation or environment changed after sealing")
    if filehash(plan["final_path"]) != plan["final_sha256"]:
        raise ValueError("final manifest changed")
    audit_now = audit(
        {
            "train": lock["train_path"],
            "calibration": lock["calibration_path"],
            "final": plan["final_path"],
        }
    )
    if audit_now != plan["split_audit"]:
        raise ValueError("data changed since sealing")
    for per_modality in lock["states"].values():
        for state in per_modality.values():
            if filehash(state["path"]) != state["sha256"]:
                raise ValueError("frozen state artifact changed")
    return plan, recorded, audit_now


def final_units(lock, split=None):
    return unit_plan(lock["config"], lock["track"], frozen_profiles(lock), split)


def test(plan_path, out, shard=None, fail_fast=False, split=None, resume=False):
    """Run the final test, whole or as shard (index, count) of a split run.

    With `resume`, a run cut off in `out` continues there without spending the
    holdout again; it must be the same plan, shard and split.
    """
    plan, recorded, audit_now = verify_plan(plan_path)
    lock = plan["selection"]
    cfg = validate(lock["config"])
    out = Path(out)
    # Everything knowable now is checked before the holdout is spent.
    if (out / "observations.jsonl").exists():
        raise FileExistsError(f"refusing to overwrite {out / 'observations.jsonl'}")
    checkpoint = None
    if fail_fast:
        problems = preflight(cfg, lock["track"])
        if problems:
            raise EarlyStop("test", problems)
        checker = FinalChecker(lock)

        def checkpoint(profile, new, rows):
            checker.add(new)
            return checker.problems()
    split = {**NO_SPLIT, **(split or {})}
    units = final_units(lock, split)
    # Ledger is adjacent to the plan, not the output directory; choosing another output
    # directory does not reset final-test use. File owners can still delete it: not a vault.
    if shard is None:
        ledger = "FINAL_TEST_SPENT.json"
    else:
        units = shard_units(units, *shard)
        ledger = f"FINAL_TEST_SPENT.shard-{shard[0]}-of-{shard[1]}.json"
    identity = {
        "plan_sha256": recorded,
        "shard": list(shard) if shard else None,
        "parts": split,
    }
    if resume and (out / "run.json").exists():
        # Continuing the run that already spent this ledger entry, not a new use.
        if not (Path(plan_path).parent / ledger).exists():
            raise ValueError(f"{out}: no final-test ledger entry for this run to continue")
        if load_json(out / "run.json").get("identity") != identity:
            raise ValueError(f"cannot resume {out}: it ran another plan, shard or split")
    else:
        consume_final(Path(plan_path).parent, recorded, plan["final_sha256"], ledger)
    rows = execute(
        cfg,
        lock["train_path"],
        plan["final_path"],
        out,
        lock["track"],
        "final",
        states=lock["states"],
        conditions=frozen_cells(lock),
        checkpoint=checkpoint,
        units=units,
        resume=resume,
        identity=identity,
    )
    provenance = {
        "plan_sha256": recorded,
        "plan": str(Path(plan_path).resolve()),
        "data_audit": audit_now,
        "snapshot": lock["snapshot"],
        "track": lock["track"],
        "observations_sha256": filehash(out / "observations.jsonl"),
        "status": "FINAL HOLDOUT SPENT",
    }
    if shard is not None:
        provenance["shard"] = {
            "index": shard[0],
            "count": shard[1],
            "profiles": sorted({u["profile"] for u in units}),
            "units": sorted(units, key=unit_key),
        }
        provenance["parts"] = split
        provenance["status"] = "FINAL HOLDOUT SPENT; one shard, merge all shards to report"
    write_json(out / "provenance.json", provenance)
    return rows


def check_runs(plan_path, run_dirs):
    """Judge whatever final results exist so far. A monitor, never a result.

    Reads directories of running or finished shards, and ignores any cell still
    being written. Other machines' results can be copied here between shards.
    """
    plan = load_json(plan_path)
    lock = plan["selection"]
    cfg = validate(lock["config"])
    modalities = MODALITIES if lock["track"] == "mixed" else (lock["track"],)
    samples = defaultdict(int)
    for r in read_manifest(plan["final_path"], modalities, load=False, verify=False):
        samples[r["modality"]] += 1
    checker = FinalChecker(lock)
    rows = {}
    for d in map(Path, run_dirs):
        finished = d / "observations.jsonl"
        # A running run keeps its rows per unit until it finishes.
        files = [finished] if finished.exists() else sorted((d / "units").glob("*.jsonl"))
        for path in files:
            for r in load_observations(path, partial=True):
                # The same unit copied from two machines counts once.
                key = (r["profile"], r["modality"], r["condition"], r["sample_id"], r["seed"])
                rows[key] = r
    per_cell = cells(rows.values())
    seeds = len(cfg["test_seeds"])
    complete = [
        r for (_, m, _c), rr in per_cell.items() if len(rr) == samples[m] * seeds for r in rr
    ]
    checker.add(complete)
    problems = checker.problems()
    return {
        "comparisons_judged": len(checker.judged),
        "comparisons_total": len(checker.tests),
        "status": "CLAIM CANNOT HOLD" if problems else "no failure so far; not a result",
        "problems": problems,
    }


def merge_shards(plan_path, shard_dirs, out):
    """Verify every shard of a split final run and join them into one final run."""
    plan, recorded, audit_now = verify_plan(plan_path)
    lock = plan["selection"]
    shards = []
    for d in map(Path, shard_dirs):
        prov = load_json(d / "provenance.json")
        if prov.get("plan_sha256") != recorded or "shard" not in prov:
            raise ValueError(f"{d}: not a shard of this sealed plan")
        if prov["data_audit"] != plan["split_audit"]:
            raise ValueError(f"{d}: shard ran on different data")
        if filehash(d / "observations.jsonl") != prov["observations_sha256"]:
            raise ValueError(f"{d}: shard observations changed after the run")
        shards.append((prov, d))
    check_shard_set(shards, lambda split: final_units(lock, split), "final")
    out = Path(out)
    if (out / "observations.jsonl").exists():
        raise FileExistsError(f"refusing to overwrite {out / 'observations.jsonl'}")
    # The merged run is the plan's one use of the final holdout.
    consume_final(Path(plan_path).parent, recorded, plan["final_sha256"])
    merged = join_observations([d for _, d in shards], out)
    rows = load_observations(merged)
    if any(r["phase"] != "final" for r in rows):
        raise ValueError("shards contain non-final observations")
    write_json(out / "summary.json", summarize(rows, lock["config"]["claims"].get("alpha", 0.05)))
    write_json(
        out / "provenance.json",
        {
            "plan_sha256": recorded,
            "plan": str(Path(plan_path).resolve()),
            "data_audit": audit_now,
            "snapshot": lock["snapshot"],
            "track": lock["track"],
            "observations_sha256": filehash(merged),
            "status": "FINAL HOLDOUT SPENT",
            "shards": [
                {
                    "index": p["shard"]["index"],
                    "directory": str(d.resolve()),
                    "observations_sha256": filehash(d / "observations.jsonl"),
                    "profiles": len(p["shard"]["profiles"]),
                }
                for p, d in shards
            ],
        },
    )
    return merged
