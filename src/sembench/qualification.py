"""Executable channel/code sanity checks. No unsupported 'best in the world' badge."""

import datetime
import math
import os
import subprocess

import numpy as np
from scipy.special import erfc

from .channel import Channel
from .core import TxBlock, environment, write_json
from .fec import FEC

REFERENCES = {
    "ldpc5g": "https://nvlabs.github.io/sionna/phy/api/fec/ldpc/sionna.phy.fec.ldpc.LDPC5GEncoder.html",
    "polar5g": "https://nvlabs.github.io/sionna/phy/api/fec/polar/sionna.phy.fec.polar.Polar5GEncoder.html",
    "turbo": "https://nvlabs.github.io/sionna/phy/api/fec/turbo/sionna.phy.fec.turbo.TurboEncoder.html",
    "conv": "https://nvlabs.github.io/sionna/phy/api/fec/conv/sionna.phy.fec.conv.ConvEncoder.html",
    "rs": "https://github.com/tomerfiliba-org/reedsolomon",
    "zstd": "https://github.com/facebook/zstd",
    "jxl": "https://github.com/libjxl/libjxl",
    "opus": "https://opus-codec.org/",
}


def doctor(out):
    rng = np.random.default_rng(761)
    checks = []
    for name in ("none", "rs", "ldpc5g", "polar5g", "conv", "turbo"):
        fec = FEC({"name": name, "k": 256, "list_size": 8, "iterations": 20})
        frames = [rng.bytes(min(fec.k // 8, 31)), rng.bytes(min(fec.k // 8, 24))]
        bits = fec.encode(frames)
        got = fec.decode([np.where(b, 20.0, -20.0) for b in bits])
        clean = all(g is not None and g[: len(f)] == f for f, g in zip(frames, got))
        # The adapter must actually repair deterministic damage, not just pass clean bits.
        damaged = []
        for b in bits:
            llr = np.where(b, 20.0, -20.0)
            llr[len(llr) // 2] *= -1
            damaged.append(llr)
        repaired = fec.decode(damaged)
        correction = all(g is not None and g[: len(f)] == f for f, g in zip(frames, repaired))
        if not clean or (name != "none" and not correction):
            raise AssertionError(
                f"{name} qualification failed: clean={clean}, correction={correction}"
            )
        checks.append(
            {
                "family": name,
                "clean_roundtrip": clean,
                "single_error_repair": correction,
                "k": fec.k,
                "n": fec.n,
                "reference": REFERENCES.get(name),
            }
        )
    n = 200000
    bits = rng.integers(0, 2, n, np.uint8)
    for config in ({"name": "bsc", "p": 0.05}, {"name": "awgn", "esn0_db": 2}):
        obs, _ = Channel(config, rng).transmit(TxBlock(bits))
        ber = float(np.mean((obs.values > 0) != bits))
        expected = 0.05 if config["name"] == "bsc" else 0.5 * erfc(math.sqrt(10 ** (0.2)))
        if abs(ber - expected) > 6 * math.sqrt(expected * (1 - expected) / n):
            raise AssertionError("channel BER differs from analytic expectation")
        checks.append(
            {
                "channel": config,
                "measured_uncoded_ber": ber,
                "analytic_ber": float(expected),
            }
        )
    # Gray 16-QAM, unit energy per real dimension: exact per-bit error probability.
    x = math.sqrt(2 * 10 ** (10 / 10) / 5)
    q = lambda a: 0.5 * erfc(a / math.sqrt(2))  # noqa: E731
    expected = (3 * q(x) + 2 * q(3 * x) - q(5 * x)) / 4
    config = {"name": "awgn", "esn0_db": 10}
    obs, _ = Channel(config, rng).transmit(TxBlock(bits, bits_per_symbol=4))
    ber = float(np.mean((obs.values > 0) != bits))
    if abs(ber - expected) > 6 * math.sqrt(expected * (1 - expected) / n):
        raise AssertionError("16-QAM BER differs from analytic expectation")
    checks.append(
        {
            "channel": config,
            "modulation": "16qam",
            "measured_uncoded_ber": ber,
            "analytic_ber": float(expected),
        }
    )
    encoders = subprocess.check_output(
        [os.environ.get("SEMBENCH_FFMPEG", "ffmpeg"), "-hide_banner", "-encoders"],
        stderr=subprocess.STDOUT,
        text=True,
    )
    for name in ("libopus", "flac"):
        if name not in encoders:
            raise RuntimeError(f"ffmpeg is missing required encoder {name}")
    from PIL import features

    for name in ("webp", "avif"):
        if not features.check(name):
            raise RuntimeError(f"Pillow is missing {name}")
    import imagecodecs

    native = {
        "imagecodecs": imagecodecs.version(),
        "jpegxl": imagecodecs.jpegxl_version(),
    }
    result = {
        "native_versions": native,
        "checked_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": environment(),
        "checks": checks,
        "references": REFERENCES,
        "qualification": "UPSTREAM IMPLEMENTATIONS + LOCAL CANARIES; not independent standards conformance certification or a global optimality claim",
    }
    write_json(out, result)
    return result
