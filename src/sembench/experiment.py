"""One isolated profile experiment; no sample labels reach a system adapter."""

import copy
import random
import time
from pathlib import Path

import numpy as np

from .channel import Channel
from .core import Decoded, TxBlock, canonical, digest, resolve, seed
from .data import read_manifest, PayloadView, sample_from_record
from .metrics import evaluate


def sync():
    import sys

    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def protected_state_cost(state, parity=64):
    # Actual shortened RS framing count for reliable bootstrapping, not raw free bytes.
    k = 255 - parity
    return 8 * (len(state) + parity * max(1, (len(state) + k - 1) // k))


def part_bounds(count, part, parts):
    """Record positions [lo, hi) of one part: contiguous, so later parts replay fewer."""
    return count * part // parts, count * (part + 1) // parts


def seed_sample(config, profile, sample):
    sample_seed = seed(config["campaign"], "source-encoding", profile["id"], sample.id) % 2**32
    random.seed(sample_seed)
    np.random.seed(sample_seed)
    try:
        import torch

        torch.manual_seed(sample_seed)
    except ImportError:
        pass


def run_profile(request, emit=None):
    """Rows of one profile, or of one part of it.

    A part measures only its own records, but its sender first encodes every earlier
    record, unsent, so it reaches each of its records in the same state as an unsplit
    run (a sender may number its messages). Records listed in `done` are replayed the
    same way and not measured again. With `emit`, each record's rows go to
    emit(modality, sample_id, rows) as soon as they exist, instead of being returned.
    """
    config = request["config"]
    profile = request["profile"]
    track = request["track"]
    phase = request["phase"]
    modalities = (track,) if track != "mixed" else tuple(config["contracts"])
    train = (
        []
        if phase == "final"
        else read_manifest(request["train"], modalities, load=False, verify=False)
    )
    data = read_manifest(request["data"], modalities, load=False, verify=False)
    part, parts = int(request.get("part", 0)), int(request.get("parts", 1))
    if not 0 <= part < parts:
        raise ValueError(f"part {part} of {parts}")
    done = {tuple(key) for key in request.get("done", ())}
    out = []
    for modality in modalities:
        if modality not in profile.get("modalities", modalities):
            continue
        subset = [s for s in data if s["modality"] == modality]
        if not subset:
            continue
        contract = config["contracts"][modality]
        settings = copy.deepcopy(profile.get("settings", {}))
        settings["contract"] = contract
        if modality in settings.get("by_modality", {}):
            settings.update(settings["by_modality"][modality])
        settings.pop("by_modality", None)
        factory = resolve(profile["factory"])()
        sync()
        t = time.perf_counter()
        state_path = Path(request["artifact_dir"]) / (digest([profile["id"], modality]) + ".bin")
        if phase == "final":
            frozen = request["states"][profile["id"]][modality]
            state = Path(frozen["path"]).read_bytes()
            if digest(state) != frozen["sha256"]:
                raise ValueError("frozen trained state changed")
            sender = factory.sender_from_state(state, settings, modality)
            state_path = Path(frozen["path"])
            fit_ms = 0.0
        else:
            training_seed = seed(config["campaign"], "training", profile["id"], modality) % 2**32
            random.seed(training_seed)
            np.random.seed(training_seed)
            try:
                import torch

                torch.manual_seed(training_seed)
            except ImportError:
                pass
            sender, state = factory.fit(
                PayloadView(
                    [s for s in train if s["modality"] == modality], Path(request["train"]).parent
                ),
                settings,
                modality,
            )
            sync()
            fit_ms = (time.perf_counter() - t) * 1000
            if not isinstance(state, bytes):
                raise TypeError("fit must export bytes for independent receiver reconstruction")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            if state_path.exists():
                # An earlier part or attempt of this run trained the same profile.
                if state_path.read_bytes() != state:
                    raise ValueError(
                        f"{profile['id']}/{modality}: training gave a different state than "
                        "an earlier part or attempt of this run, so this profile cannot be "
                        "split or resumed"
                    )
            else:
                with state_path.open("xb") as state_file:
                    state_file.write(state)
        model_state_bits = protected_state_cost(state)
        state_bits = model_state_bits
        # Negotiation config, thresholds and profile identity are part of exported state.
        state_bits += protected_state_cost(
            canonical(
                {
                    "settings": settings,
                    "factory": profile["factory"],
                    "modality": modality,
                }
            )
        )
        lo, hi = part_bounds(len(subset), part, parts)
        for position, record in enumerate(subset[:hi]):
            sample = sample_from_record(record, Path(request["data"]).parent)
            seed_sample(config, profile, sample)
            if position < lo or (modality, sample.id) in done:
                sender.encode(copy.deepcopy(sample.value))
                continue
            rows = []
            sync()
            start = time.perf_counter()
            blocks = sender.encode(copy.deepcopy(sample.value))
            sync()
            encode_ms = (time.perf_counter() - start) * 1000
            if not isinstance(blocks, list) or not blocks:
                raise ValueError("sender must return a nonempty list of complete channel blocks")
            blocks = [b if isinstance(b, TxBlock) else TxBlock(np.asarray(b)) for b in blocks]
            # Independent receiver, no training objects, sender state, source lengths or labels.
            clean_receiver = factory.restore(bytes(state), copy.deepcopy(settings), modality)
            clean_channel = Channel({"name": "clean"}, np.random.default_rng(0))
            clean_obs = [o for b in blocks if (o := clean_channel.transmit(b)[0]) is not None]
            clean_decoded = clean_receiver.decode(clean_obs)
            if not isinstance(clean_decoded, Decoded):
                raise TypeError("decode must return Decoded")
            clean_metric = evaluate(sample, clean_decoded, contract)
            clean_broken = not clean_decoded.accepted or "metric_error" in clean_metric
            conditions = request.get("conditions")
            for condition in config["channels"]:
                name = condition["id"]
                # A final run measures only the cells frozen for this profile.
                if conditions is not None and name not in conditions.get(modality, ()):
                    continue
                if phase == "calibration":
                    trials = config["calibration_seeds"]
                else:
                    trials = config["test_seeds"]
                for trial_seed in trials:
                    sync()
                    restore_start = time.perf_counter()
                    receiver = factory.restore(bytes(state), copy.deepcopy(settings), modality)
                    sync()
                    restore_ms = (time.perf_counter() - restore_start) * 1000
                    channel = Channel(
                        condition,
                        np.random.default_rng(
                            seed(config["campaign"], trial_seed, sample.id, name)
                        ),
                    )
                    uses = energy = feedback = 0
                    wire_bits = 0
                    arrived = []
                    dec = Decoded()
                    total_decode_ms = 0.0
                    delivery = None
                    attempts = 0
                    first_payload = None
                    transport = config.get("transport", {})
                    max_attempts = int(transport.get("max_attempts", 1))
                    for attempt in range(max_attempts):
                        attempts += 1
                        for b in blocks:
                            obs, cost = channel.transmit(b)
                            if (
                                cost.get("cap_energy", cost["energy"])
                                > cost["uses"] * config.get("max_average_symbol_energy", 1.0) + 1e-8
                            ):
                                raise ValueError(
                                    "transmitter exceeds preregistered average symbol energy"
                                )
                            uses += cost["uses"]
                            energy += cost["energy"]
                            if cost["wire_bits"] is None:
                                wire_bits = None
                            elif wire_bits is not None:
                                wire_bits += cost["wire_bits"]
                            if obs is not None:
                                arrived.append(obs)
                        sync()
                        t = time.perf_counter()
                        try:
                            dec = receiver.decode(arrived)
                        except Exception as e:
                            dec = Decoded(diagnostics={"exception": f"{type(e).__name__}: {e}"})
                        sync()
                        total_decode_ms += (time.perf_counter() - t) * 1000
                        elapsed_ms = (
                            encode_ms
                            + total_decode_ms
                            + uses / config.get("symbol_rate", 1e6) * 1000
                            + attempt * transport.get("rtt_ms", 0)
                        )
                        if dec.accepted and delivery is None:
                            delivery = elapsed_ms
                            first_payload = dec
                        if max_attempts > 1:
                            # Explicit ideal reliable control link, charged including its FEC.
                            # No ground-truth/task correctness controls ACKs.
                            fb = int(transport.get("feedback_coded_bits", 192))
                            feedback += fb
                            uses += fb
                            energy += fb
                            if wire_bits is not None:
                                wire_bits += fb
                        if dec.accepted:
                            break
                    if first_payload is not None:
                        dec = first_payload
                    metric = evaluate(sample, dec, contract)
                    latency = (
                        delivery
                        if delivery is not None
                        else encode_ms
                        + total_decode_ms
                        + uses / config.get("symbol_rate", 1e6) * 1000
                        + max(0, attempts - 1) * transport.get("rtt_ms", 0)
                    )
                    timely = latency <= contract.get("deadline_ms", float("inf"))
                    success = (
                        metric["success"]
                        and timely
                        and (dec.accepted or not contract.get("require_accepted", True))
                    )
                    row = {
                        "phase": phase,
                        "profile": profile["id"],
                        "role": profile["role"],
                        "family": profile["family"],
                        "modality": modality,
                        "condition": name,
                        "sample_id": sample.id,
                        "group": sample.group,
                        "seed": trial_seed,
                        "success": bool(success),
                        "fidelity": metric,
                        "accepted": dec.accepted,
                        "silent_error": bool(dec.accepted and not metric["success"]),
                        "clean_broken": clean_broken,
                        "clean_contract_success": clean_metric["success"],
                        "uses": uses,
                        "wire_bits": wire_bits,
                        "energy": energy,
                        "state_bits": state_bits,
                        "model_state_bits": model_state_bits,
                        "negotiation_bits": state_bits - model_state_bits,
                        "state_sha256": digest(state),
                        "state_path": str(state_path.resolve()),
                        "raw_state_bytes": len(state),
                        "fit_ms": fit_ms,
                        "restore_ms": restore_ms,
                        "encode_ms": encode_ms,
                        "decode_ms": total_decode_ms,
                        "latency_ms": latency,
                        "deadline_met": timely,
                        "attempts": attempts,
                        "feedback_bits": feedback,
                        "provenance": sample.metadata.get("provenance", "unspecified"),
                        "stratum": sample.metadata.get("stratum", "unspecified"),
                        "diagnostics": dec.diagnostics,
                    }
                    rows.append(row)
            if emit is None:
                out.extend(rows)
            else:
                emit(modality, sample.id, rows)
    return out
