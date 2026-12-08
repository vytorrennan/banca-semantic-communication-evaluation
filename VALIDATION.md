# Standalone validation

The reusable evaluator is independent of any particular communication implementation. Its source, tests, generic examples and protocols are self-contained. Project-specific adapters/results, downloaded corpora, model exports, run ledgers, machine qualification snapshots and old environment metadata are excluded.

Standalone verification on 2026-10-30 passed all 47 automated tests at that time (183 after the following days' QAM, turbo, robustness-claim, default-setting, sample-size, COCO, link-profile, robustness size-rule, intersection–union, size-matched selection, Beijing recipe, split-fraction, tie-break, sharded-final, size safety gap, silent-error, fail-fast, end-to-end claim, deferred-evidence and Speech Commands recipe, contract-targeted image codec and COCO scaling, JPEG buffer, split-profile, sharded-phase and resume, GHCN-Daily recipe and fetch pinning, and unseen-jump size guard, and GHCN-Daily period additions) and lint checks, built the wheel/source distribution, and exercised each of the four individual tracks plus a sealed mixed final run using synthetic data. The tests used a fresh virtual environment. Isolation checks from outside the repository confirmed that the original implementation packages were unavailable. Local installation evidence is in the git-ignored `runs/standalone-validation.json`; qualification must be regenerated for another environment.

## Verify this installation

From the project root:

```sh
.venv/bin/python -m pytest tests -q
.venv/bin/sembench doctor --output runs/qualification.json
```

Tests cover source codecs, all five FEC families, QAM modulation and its energy accounting, the cost and robustness claims, noise-tolerance ordering, sample-size feasibility and claim scope, the COCO recipe on a local archive, fading/OFDM link accounting and pilot estimation, noise/accounting behavior, fidelity contracts, paired confidence bounds, data leakage checks, frozen-state restoration, one-use final evaluation, output tampering and inclusion of every registered competitor in claims. Qualification records the current environment and performs local coding/channel checks, including uncoded BPSK and 16-QAM error rates against analytic values. It is not independent standards conformance or deployment certification.

## Optional real-source integration

```sh
.venv/bin/python examples/prepare_validation.py
.venv/bin/python examples/validate_real_tracks.py --output runs/real-check-001
```

Preparation downloads approximately 630 MB of public archives and creates a small group-disjoint diagnostic subset. DIV2K retains its academic-research-only terms. Diagnostic images are explicitly resized to 64 × 64; they are not a full-resolution image benchmark. The runner generates a fresh qualification report, executes four individual development tracks, then calibrates, seals and tests the mixed track. Use a fresh output directory each time.

This tiny integration suite has no candidate and only two final groups per type. Its expected claim status is `NOT_ESTABLISHED`. It validates operation, not superiority, rare-failure reliability or deployment behavior. No optional CompressAI or EnCodec model environment/checkpoint is qualified merely because its example is bundled.

The COCO recipe was also run against the real 2017 archives (5000 images, 1000 final groups after splitting). The Beijing recipe was run against the real UCI archive (1461 day groups covering all 12 stations and 24 hours; a 0.25/0.2/0.15/0.4 chronological split gives 584 final days). Link-profile error rates were checked against Rayleigh theory: flat-fading QPSK fell between the perfect-channel-knowledge curve and a 3 dB estimation-loss curve, as expected for least-squares pilots.

## Baseline runtime on the link profiles

An end-to-end check on 2026-10-30 sent one structured message (CBOR, about 320 bytes, whole framing) through every link × FEC × modulation combination. Each combination used one fixed code setting, without calibration, and sent 10 messages at each of Es/N0 25, 15 and 8 dB, so 30 messages per combination. Total wall time was **3805 s (63.4 min)**. The machine was an Intel Core i5-3230M (2 cores, 4 threads, 2.6 GHz) with 7 GB RAM, running on CPU only with sionna-no-rt 2.2.0, torch 2.9.1+cpu and numpy 2.5.4. Times include encoding, modulation, the channel and decoding. They scale with message size and hardware, so use them as proportions, not absolute figures.

Code settings: LDPC 5G k=1024 rate 1/2 with 20 iterations; polar 5G k=512 rate 1/2 with list 8; turbo k=1024 rate 1/3 with 8 iterations; RS with 64 parity bytes; convolutional k=1024.

By code (6 combinations, 180 messages each):

| Code | Time | Share of total | Per message |
|---|---:|---:|---:|
| Turbo | 3417.5 s | 89.8% | 19.0 s |
| Convolutional | 198.1 s | 5.2% | 1.10 s |
| Polar (5G) | 114.9 s | 3.0% | 0.64 s |
| LDPC (5G) | 62.8 s | 1.7% | 0.35 s |
| RS | 12.2 s | 0.3% | 0.07 s |

Per combination (seconds, then share of the total):

| Code | Modulation | cellular | wifi | iot |
|---|---|---:|---:|---:|
| Turbo | BPSK | 584.4 (15.36%) | 563.4 (14.80%) | 567.0 (14.90%) |
| Turbo | 16-QAM | 568.6 (14.94%) | 562.4 (14.78%) | 571.7 (15.02%) |
| Convolutional | BPSK | 33.1 (0.87%) | 32.6 (0.86%) | 32.3 (0.85%) |
| Convolutional | 16-QAM | 32.9 (0.86%) | 33.0 (0.87%) | 34.2 (0.90%) |
| Polar (5G) | BPSK | 19.4 (0.51%) | 19.2 (0.50%) | 18.6 (0.49%) |
| Polar (5G) | 16-QAM | 19.6 (0.52%) | 19.1 (0.50%) | 19.0 (0.50%) |
| LDPC (5G) | BPSK | 19.6 (0.52%)¹ | 8.7 (0.23%) | 8.4 (0.22%) |
| LDPC (5G) | 16-QAM | 8.9 (0.23%) | 8.8 (0.23%) | 8.4 (0.22%) |
| RS | BPSK | 2.0 (0.05%) | 1.8 (0.05%) | 1.7 (0.04%) |
| RS | 16-QAM | 2.2 (0.06%) | 2.1 (0.06%) | 2.4 (0.06%) |

¹ This was the first combination run, so it includes one-time library start-up and graph construction (about 11 s).

The link itself costs little. Each code takes almost the same time on cellular, wifi and iot, and on BPSK or 16-QAM, so decoding dominates. The upstream turbo decoder alone takes about nine tenths of a baseline run. During development you can leave turbo out of `claims.required_families` for faster iterations. Keep it for calibration and the final test, because a claim must cover every registered competitor.

Delivered messages (of 10, at 25 / 15 / 8 dB):

| Code | cellular BPSK / 16-QAM | wifi BPSK / 16-QAM | iot BPSK / 16-QAM |
|---|---|---|---|
| LDPC (5G) | 10·9·7 / 10·9·5 | 10·10·10 / 10·10·9 | 9·8·7 / 9·8·5 |
| Polar (5G) | 10·9·7 / 10·8·5 | 10·10·10 / 10·10·9 | 9·8·6 / 9·8·4 |
| Turbo | 10·10·8 / 10·9·6 | 10·10·10 / 10·10·10 | 9·7·7 / 9·8·6 |
| RS | 9·8·5 / 9·5·1 | 10·10·9 / 10·10·0 | 9·8·5 / 8·5·0 |
| Convolutional | 10·7·5 / 9·6·3 | 10·10·10 / 10·10·5 | 9·8·6 / 9·7·2 |

This is an operational check with 10 messages per level, not a benchmark result. The real benchmark calibrates the cheapest setting per condition. The pattern is physically plausible:
- Wi-Fi is easiest.
- Mobility hurts cellular.
- On iot, a static deep fade can lose a whole message even at 25 dB.
- 16-QAM halves channel uses but fails earlier as noise rises.
- RS, which decodes hard decisions only, is the most fragile.

See [PROTOCOL.md](docs/PROTOCOL.md) for statistical assumptions and material limits, [COVERAGE.md](docs/COVERAGE.md) for baseline qualification, and [USING_WITH_PROJECTS.md](docs/USING_WITH_PROJECTS.md) for connecting a separate implementation.
