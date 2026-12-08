"""Versioned, inspectable starting grids. These are not universal optimality claims."""

from .core import MODALITIES

# Noise ladders (Es/N0 in dB per real dimension) for each selectable link profile.
LADDERS = {
    "cellular": ((15, 10, 5), (20, 15, 10, 5, 0)),
    "wifi": ((20, 15, 10), (25, 20, 15, 10, 5)),
    "iot": ((5, 0, -5), (10, 5, 0, -5, -10)),
}


def link_channels(link, smoke):
    from .links import LINKS

    if link not in LINKS:
        raise ValueError(f"unknown link {link!r}; choose generic or one of {sorted(LINKS)}")
    return [
        # Negative levels read as "m5" (minus 5) so ids stay unambiguous.
        {"id": f"{link}-{'m' if db < 0 else ''}{abs(db)}", "link": link, "esn0_db": db}
        for db in LADDERS[link][0 if smoke else 1]
    ]


def make(preset="smoke", links=("generic",)):
    smoke = preset == "smoke"
    contracts = {
        "structured": {
            "objective": "fidelity",
            "absolute_tolerances": {},
            "deadline_ms": 30000,
            "require_accepted": True,
        },
        "text": {
            "objective": "fidelity",
            "max_cer": 0,
            "deadline_ms": 30000,
            "require_accepted": True,
        },
        "image": {
            "objective": "fidelity",
            "lossless": smoke,
            "min_psnr_db": 30,
            "min_ssim": 0.95,
            "deadline_ms": 30000,
            "require_accepted": True,
        },
        "audio": {
            "objective": "fidelity",
            "lossless": smoke,
            "min_snr_db": 20,
            "deadline_ms": 30000,
            "require_accepted": True,
        },
    }
    channels = [
        {"id": "clean", "name": "clean"},
        {"id": "bsc-005", "name": "bsc", "p": 0.005},
    ]
    # Every preset has an AWGN noise ladder so noise tolerance is visible.
    channels += [
        {"id": f"awgn-{db}", "name": "awgn", "esn0_db": db}
        for db in ((8, 4, 0) if smoke else (16, 12, 8, 4, 0))
    ]
    if not smoke and "generic" in links:
        channels += [
            {"id": "bsc-05", "name": "bsc", "p": 0.05},
            {
                "id": "burst",
                "name": "burst",
                "enter": 0.01,
                "leave": 0.1,
                "p_bad": 0.4,
                "p_good": 0.001,
            },
            {"id": "packet-loss", "name": "awgn", "esn0_db": 8, "packet_loss": 0.02},
            {"id": "fading", "name": "rayleigh", "esn0_db": 8, "pilots": 32},
        ]
    for link in links:
        if link != "generic":
            channels += link_channels(link, smoke)
    fecs = [
        {"name": "rs", "parity": 64},
        {"name": "ldpc5g", "k": 256, "rate": 0.5, "iterations": 20},
    ]
    if not smoke:
        fecs = [{"name": "rs", "parity": p} for p in (32, 64, 128)]
        fecs += [
            {"name": "ldpc5g", "k": k, "rate": rate, "iterations": it}
            for k in (256, 1024, 4096)
            for rate in (1 / 3, 0.5, 0.75)
            for it in (20, 50)
        ]
        fecs += [
            {"name": "polar5g", "k": k, "rate": rate, "list_size": lst}
            for k in (256, 512)
            for rate in (0.5, 0.75)
            for lst in (8, 32)
        ]
        fecs += [{"name": "conv", "k": k} for k in (256, 1024)]
        fecs += [
            {"name": "turbo", "k": k, "rate": rate, "iterations": it}
            for k in (256, 1024)
            for rate in (1 / 3, 0.5)
            for it in (8, 16)
        ]
    sources = {
        "structured": [{"name": "cbor"}]
        if smoke
        else [{"name": "json"}, {"name": "cbor"}, {"name": "gzip", "level": 9}]
        + [{"name": "cbor_zstd", "level": level} for level in (3, 9, 19)]
        + [
            {"name": "cbor_zstd_dict", "level": level, "dictionary_bytes": d}
            for level in (3, 9, 19)
            for d in (4096, 16384, 65536)
        ],
        "text": [{"name": "zstd", "level": 3}]
        if smoke
        else [{"name": "utf8"}, {"name": "gzip", "level": 9}]
        + [{"name": "zstd", "level": level} for level in (3, 9, 19)]
        + [
            {"name": "zstd_dict", "level": level, "dictionary_bytes": d}
            for level in (3, 9, 19)
            for d in (4096, 16384, 65536)
        ],
        "image": [{"name": "png"}]
        if smoke
        else [{"name": "png"}, {"name": "webp_lossless"}]
        + [{"name": n, "quality": q} for n in ("jpeg", "webp", "avif") for q in (60, 80, 95)]
        + [{"name": "jxl", "distance": d} for d in (0, 1, 2)]
        # Per image, the smallest level that meets the contract, as rate control would.
        + [{"name": n, "target": "contract"} for n in ("jpeg", "webp", "avif", "jxl")],
        "audio": [{"name": "flac"}]
        if smoke
        else [{"name": "wav"}, {"name": "flac"}]
        + [
            {"name": "opus", "bitrate": r, "sample_rate": 16000}
            for r in (16000, 32000, 64000, 128000)
        ],
    }
    if preset == "balanced":
        fecs = [
            {"name": "rs", "parity": 64},
            {"name": "ldpc5g", "k": 1024, "rate": 0.5, "iterations": 30},
            {"name": "polar5g", "k": 512, "rate": 0.5, "list_size": 32},
            {"name": "conv", "k": 1024},
            {"name": "turbo", "k": 1024, "rate": 1 / 3, "iterations": 8},
        ]
        sources = {
            "structured": [
                {"name": "cbor"},
                {"name": "cbor_zstd", "level": 9},
                {"name": "cbor_zstd_dict", "dictionary_bytes": 4096, "level": 9},
            ],
            "text": [
                {"name": "zstd", "level": 9},
                {"name": "zstd_dict", "dictionary_bytes": 4096, "level": 9},
            ],
            "image": [
                {"name": "png"},
                {"name": "webp_lossless"},
                {"name": "avif", "quality": 80},
                {"name": "jxl", "distance": 1},
                {"name": "webp", "target": "contract"},
                {"name": "jxl", "target": "contract"},
            ],
            "audio": [
                {"name": "flac"},
                {"name": "opus", "bitrate": 32000},
                {"name": "opus", "bitrate": 64000},
            ],
        }
    if not smoke:
        sources["structured"] += [dict(s, quantize=True) for s in list(sources["structured"])]
    profiles = []
    from .core import digest

    # Calibration picks the cheapest modulation/code per channel: oracle-SNR link
    # adaptation. Repetition is only paired with BPSK; with QAM it is dominated.
    transmissions = [("bpsk", 1)] if smoke else [("bpsk", 1), ("bpsk", 3)]
    if not smoke:
        transmissions += [(mod, 1) for mod in ("16qam", "64qam", "256qam")]
    for m in MODALITIES:
        for source in sources[m]:
            for fec in fecs:
                for mod, rep in transmissions:
                    for framing in ("whole",) if smoke else ("whole", "segmented"):
                        cfg = {"source": source, "fec": fec, "repetitions": rep, "framing": framing}
                        if mod != "bpsk":
                            # BPSK profiles keep their existing identities.
                            cfg["modulation"] = mod
                        profiles.append(
                            {
                                "id": f"{m}-{source['name']}-{fec['name']}-" + digest(cfg)[:10],
                                "family": fec["name"],
                                "role": "baseline",
                                "factory": "sembench.baseline:Factory",
                                "modalities": [m],
                                "settings": cfg,
                                "upstream_reference": "https://nvlabs.github.io/sionna/phy/index.html",
                            }
                        )
    profiles.append(
        {
            "id": "prior-only-control",
            "family": "prior_only",
            "role": "control",
            "factory": "sembench.controls:Factory",
            "modalities": list(MODALITIES),
            "settings": {},
        }
    )
    return {
        "schema": 1,
        "campaign": "replace-with-your-campaign-id",
        "description": "Diagnostic only"
        if smoke
        else "Starting research grid; budget this explicitly, review coverage and application contracts before freezing.",
        "contracts": contracts,
        "channels": channels,
        "profiles": profiles,
        "calibration_seeds": [101],
        "test_seeds": [201] if smoke else [201, 301, 401],
        "budgets": [1e9] if smoke else [1024, 4096, 16384, 65536, 1048576],
        "session_lengths": [100] if smoke else [1, 10, 100, 10000],
        "symbol_rate": 1e6,
        "transport": {"max_attempts": 1, "rtt_ms": 20, "feedback_coded_bits": 192},
        "mixed_weights": {m: 0.25 for m in MODALITIES},
        "profile_timeout_seconds": 180 if smoke else 86400,
        "claims": {
            "target_success": 0.99,
            # "robustness" or "cost"; both are reported, this one sets the status.
            "primary": "robustness",
            "max_size_increase": 0.0,
            "alpha": 0.05,
            "min_groups": 200,
            "noninferiority_margin": 0.02,
            "min_saving": 0.01,
            "bootstrap_replicates": 20000,
            "required_families": ["rs", "ldpc5g", "polar5g", "conv", "turbo"],
            "require_learned_baselines": [] if smoke else ["image", "audio"],
        },
        # Independent review evidence. Without all four no status can be established.
        # Set them here, or supply them later with `sembench report --attestation`.
        "population_definition": None,
        "independence_review_reference": None,
        "baseline_review_reference": None,
        "independent_test_custody_reference": None,
        # Informational: which link profiles generated the channels above.
        "links": list(links),
    }
