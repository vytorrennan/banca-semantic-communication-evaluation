"""Fail-closed protocol validation, locked plans, and final-test use ledger."""

import datetime
import os
from pathlib import Path

from .core import (
    MODALITIES,
    canonical,
    digest,
    environment,
    filehash,
    implementation,
)

ROOT = Path(__file__).parent
# cost: same reliability at a meaningfully lower cost.
# robustness: at the same size budget, never worse and significantly better somewhere.
CLAIM_TYPES = ("cost", "robustness")
# Used when a protocol omits the key. A zero margin cannot show "not worse" when
# both systems are perfect at low noise, so the default allows two percentage points.
CLAIM_DEFAULTS = {"primary": "robustness", "noninferiority_margin": 0.02}


def framework_hash():
    return digest({p.name: filehash(p) for p in sorted(ROOT.glob("*.py"))})


def validate(config):
    needed = (
        "campaign",
        "contracts",
        "channels",
        "profiles",
        "calibration_seeds",
        "test_seeds",
        "budgets",
        "session_lengths",
        "claims",
        "mixed_weights",
    )
    for k in needed:
        if k not in config:
            raise ValueError(f"missing protocol field {k}")
    if set(config["contracts"]) != set(MODALITIES):
        raise ValueError("define separate contracts for all four modalities")
    if (
        set(config["mixed_weights"]) != set(MODALITIES)
        or any(v <= 0 for v in config["mixed_weights"].values())
        or abs(sum(config["mixed_weights"].values()) - 1) > 1e-9
    ):
        raise ValueError("mixed weights must be positive and sum to one")
    if set(config["calibration_seeds"]) & set(config["test_seeds"]):
        raise ValueError("calibration/test noise seed leakage")
    if (
        len(set(config["test_seeds"])) != len(config["test_seeds"])
        or len(set(config["calibration_seeds"])) != len(config["calibration_seeds"])
        or not config["test_seeds"]
        or not config["calibration_seeds"]
    ):
        raise ValueError("independent seed lists required")
    if config.get("symbol_rate", 1e6) <= 0 or config.get("max_average_symbol_energy", 1) <= 0:
        raise ValueError("positive symbol rate and energy limit required")
    ids = [p["id"] for p in config["profiles"]]
    if len(ids) != len(set(ids)):
        raise ValueError("profile ids must be unique")
    for p in config["profiles"]:
        if p["role"] not in ("baseline", "candidate", "control"):
            raise ValueError("unknown role")
        if not p.get("family") or ":" not in p["factory"]:
            raise ValueError("family and factory required")
        if (
            p["factory"] == "sembench.external:Factory"
            or p.get("settings", {}).get("source", {}).get("name") == "external"
        ) and not p.get("code_artifacts"):
            raise ValueError(
                "external adapters require code_artifacts, including server script and its environment lock"
            )
        if p.get("modalities") and not set(p["modalities"]) <= set(MODALITIES):
            raise ValueError("unknown profile modality")
        if (
            p["role"] == "baseline"
            and p["factory"] != "sembench.baseline:Factory"
            and not p.get("upstream_reference")
        ):
            raise ValueError("external baselines need upstream_reference")
        if (
            p["role"] == "baseline"
            and p["factory"] == "sembench.baseline:Factory"
            and p["family"] != p["settings"]["fec"]["name"]
        ):
            raise ValueError("baseline family label differs from actual FEC implementation")
    cid = [c["id"] for c in config["channels"]]
    if len(cid) != len(set(cid)) or not cid:
        raise ValueError("unique, nonempty channel ids required")
    from .links import resolve

    for c in map(resolve, config["channels"]):
        if c.get("name") not in (
            "clean",
            "bsc",
            "awgn",
            "burst",
            "erasure",
            "rayleigh",
            "trace",
            "fading",
            "ofdm",
        ):
            raise ValueError("unknown channel; give a known name or link profile")
        if c["name"] == "ofdm" and (
            c["fft_size"] < 2
            or not 1 <= c["pilot_symbol_every"]
            or not 1 <= c["pilot_subcarrier_every"] <= c["fft_size"] // 2
            or c["cp_ratio"] < 0
        ):
            raise ValueError("invalid OFDM grid")
        if c["name"] == "fading" and (c["pilot_spacing"] < 1 or c["symbol_rate_hz"] <= 0):
            raise ValueError("invalid fading pilots or symbol rate")
        if c.get("speed_mps", 0) < 0:
            raise ValueError("negative speed")
        if c["name"] in ("bsc", "erasure") and not 0 <= c["p"] < 0.5:
            raise ValueError("p must be in [0,.5)")
        if not 0 <= c.get("packet_loss", 0) < 1:
            raise ValueError("invalid packet loss")
        if c.get("pilots", 0) < 0:
            raise ValueError("negative pilot count")
        if c["name"] == "rayleigh" and c.get("pilots", 0) <= 0:
            raise ValueError("Rayleigh requires charged pilots")
        if c["name"] == "trace" and filehash(c["path"]) != c["sha256"]:
            raise ValueError("trace changed")
    if any(b <= 0 for b in config["budgets"] + config["session_lengths"]):
        raise ValueError("positive budgets/session lengths required")
    transport = config.get("transport", {})
    if transport.get("max_attempts", 1) < 1 or transport.get("rtt_ms", 0) < 0:
        raise ValueError("invalid transport")
    if transport.get("max_attempts", 1) > 1 and transport.get("feedback_coded_bits", 192) < 64:
        raise ValueError("feedback cannot be free")
    cl = config["claims"]
    if "target_success" not in cl:
        raise ValueError("claims.target_success is required")
    if not 0 < cl.get("alpha", 0.05) < 0.5 or not 0 < cl["target_success"] <= 1:
        raise ValueError("invalid confidence or target")
    if not 0 < cl.get("size_guard_risk", 0.05) < 0.5:
        raise ValueError("claims.size_guard_risk must be between 0 and 0.5")
    if cl.get("max_silent_error_increase", 0) < 0:
        raise ValueError("negative claims.max_silent_error_increase")
    planned = cl.get("planned_final_groups")
    if planned is not None and (not isinstance(planned, int) or planned < 1):
        raise ValueError("claims.planned_final_groups must be a positive integer")
    if (
        cl.get("noninferiority_margin", CLAIM_DEFAULTS["noninferiority_margin"]) < 0
        or cl.get("min_saving", 0.01) < 0
        or cl.get("max_size_increase", 0) < 0
    ):
        raise ValueError("negative decision margins")
    if cl.get("primary", CLAIM_DEFAULTS["primary"]) not in CLAIM_TYPES:
        raise ValueError(f"claims.primary must be one of {CLAIM_TYPES}")
    scope = cl.get("scope", {})
    declared = {
        "channels": [c["id"] for c in config["channels"]],
        "budgets": config["budgets"],
        "session_lengths": config["session_lengths"],
    }
    if set(scope) - set(declared):
        raise ValueError(f"claims.scope keys must be among {sorted(declared)}")
    for key, values in scope.items():
        if not values or not set(values) <= set(declared[key]):
            raise ValueError(f"claims.scope.{key} must be a nonempty subset of {key}")
    for modality, contract in config["contracts"].items():
        if contract.get("deadline_ms", 1) <= 0:
            raise ValueError("deadline must be positive")
        if any(t < 0 for t in contract.get("absolute_tolerances", {}).values()):
            raise ValueError("negative tolerance")
        if contract.get("objective", "fidelity") not in ("fidelity", "task"):
            raise ValueError("unknown objective")
        if contract.get("objective") == "task" and not contract.get("task_scorer"):
            raise ValueError("task objective requires a frozen task scorer")
    return config


def snapshot(config):
    entries = {p["factory"] for p in config["profiles"]}
    entries.update(c["task_scorer"] for c in config["contracts"].values() if c.get("task_scorer"))
    artifacts = {}
    for profile in config["profiles"]:
        for path in profile.get("code_artifacts", []):
            p = Path(path).resolve()
            for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
                if f.is_file() and "__pycache__" not in str(f):
                    artifacts[str(f)] = filehash(f)
    return {
        "external_artifact_sha256": artifacts,
        "framework_sha256": framework_hash(),
        "implementations": [implementation(e) for e in sorted(entries)],
        "environment": environment(),
    }


def consume_final(directory, plan_hash, data_hash, name="FINAL_TEST_SPENT.json"):
    p = Path(directory)
    p.mkdir(parents=True, exist_ok=True)
    path = p / name
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(
            canonical(
                {
                    "plan_sha256": plan_hash,
                    "data_sha256": data_hash,
                    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "notice": "This final holdout is now spent, even if the run fails. Do not tune on it and reuse it.",
                }
            )
        )
        f.flush()
        os.fsync(f.fileno())
    return path
