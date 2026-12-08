# Semantic communication evaluation

A standalone evaluation project for communication systems. Install it once, then connect systems from other repositories through the adapter interface. No candidate implementation or project-specific dataset is bundled.

See [Using with another project](docs/USING_WITH_PROJECTS.md) for installation and candidate registration. The command-line program is `sembench`; the Python package is `sembench`.

Run **structured data, text, images and audio independently**, or run **mixed** for a declared heterogeneous traffic mix. The mixed report preserves every modality's result and counts the whole baseline portfolio's shared state. It does not claim to measure cross-modal fusion or simultaneous queue contention.

This is an evidence framework, not a universal winner detector. Beating its registered competitors supports a claim about the declared population, task, channel, budgets and implementations. No finite benchmark can establish superiority over every possible method or certify reality without deployment measurements. The framework reports missing evidence instead of generating that claim.

## What is implemented

- Production source codecs: canonical JSON/CBOR, gzip, Zstandard and trained dictionaries; PNG, JPEG, WebP, AVIF, JPEG XL; PCM/WAV, FLAC and Opus.
- Upstream Sionna **2.2.0** 5G LDPC, 5G uplink CRC-aided polar SCL, turbo MAP/BCJR and terminated convolutional/Viterbi. Shortened RS uses `reedsolo`. No local toy LDPC or polar implementation is used.
- Pluggable complete systems and pluggable source codecs. External JSONL adapters can use another virtual environment, including learned codecs with incompatible dependencies. Image CompressAI and audio EnCodec reference server examples are included, but are **not** asserted to be the latest learned SOTA or qualified in the main environment.
- Binary streams over BPSK or Gray QAM up to 256-QAM (Sionna mapper/APP demapper), and direct real/complex channel symbols. Analog methods pay actual energy; no hidden normalization or free side information.
- Clean, BSC, AWGN, hidden-state burst, erasure, pilot-estimated amplitude fading, packet loss and recorded additive-noise traces.
- Selectable realistic links: `cellular` (5G-like OFDM over 3GPP TDL multipath with Doppler), `wifi` (indoor OFDM) and `iot` (narrowband slow flat fading), with pilot-based channel estimation. Choose with `sembench init --link` or a channel's `link` field; see [CONFIGURATION.md](docs/CONFIGURATION.md#link-profiles).
- Whole-message or segmented protected framing, lengths, CRC, FEC padding, parity, termination, repetitions, retries and feedback costs. No original payload length reaches the receiver.
- Independent receiver reconstruction from exported state. Final evaluation reloads the exact frozen model/codebook bytes, rather than retraining on the test run.
- Content/group split audits, calibration-only selection, frozen protocol/model/environment hashes, an exclusive final-test-use ledger, raw observations, confidence bounds, paired group comparisons and offline interactive reports.
- Separate shared-state costs and session lengths, latency deadlines, energy limits and checks for silent errors.

## Install

Python **3.12+**, a CPU or supported PyTorch device, and FFmpeg with `libopus` and FLAC are needed. The implementation tested here uses Linux CPU. From this folder:

```sh
python -m venv .venv
.venv/bin/pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e '.[test]'
.venv/bin/sembench doctor --output runs/qualification.json
.venv/bin/python -m pytest tests -q
```

`requirements-cpu.lock` records the tested Python environment. `doctor` records actual upstream versions, native codec versions and executable fingerprints. `SEMBENCH_FFMPEG=/absolute/path/to/ffmpeg` selects another build; changing it invalidates a frozen plan. An old media backend must not be described as the newest one. Review `BASELINES.json` and upstream releases before a publication campaign.

For the pinned CPU snapshot, install `pip install -r requirements-cpu.lock`, then `pip install --no-deps -e .` inside the virtual environment. The lock targets the tested Linux/Python combination; other devices/platforms need their own qualified environment.

## First run

The synthetic diagnostic data are deliberately unable to establish real-world superiority:

```sh
.venv/bin/sembench demo-data --output data/demo
.venv/bin/sembench split data/demo/manifest.jsonl --output data/demo/splits
.venv/bin/sembench develop --config configs/smoke.json \
  --train data/demo/splits/train.jsonl --data data/demo/splits/development.jsonl \
  --track structured --output runs/structured-dev-001
```

Use `--track text`, `image` or `audio` independently. Use `--track mixed` to evaluate all four with the protocol's declared traffic weights. Every run needs a fresh output directory; results are not silently overwritten. Open `report.html` directly, without a server.

`configs/smoke.json` has a small diagnostic grid. Generate the explicit, much larger research starting grid with:

```sh
.venv/bin/sembench init --preset research --output configs/my-research.json
```

Add `--link cellular` (or `wifi`, `iot`, or a comma-separated list) to include noise ladders for a realistic link; the default `generic` channels are simplified abstractions.

The research grid is computationally expensive, especially full-resolution media with FEC. Inspect it, set the application contracts, choose a documented tuning budget, and budget the run before freezing it. Small training sets cannot train every requested dictionary size. Such errors invalidate the run rather than silently substituting a weaker codec. Set feasible sizes explicitly; preserve that choice in the protocol.

## Before your first real result

1. **Connect your system.** Write an adapter that plugs your encoder and decoder into the benchmark ([USING_WITH_PROJECTS.md](docs/USING_WITH_PROJECTS.md), [ADAPTERS.md](docs/ADAPTERS.md)). Until then nothing measures your system; the benchmark only compares conventional systems with each other.
2. **Run `sembench power` before `seal`.** It tells you whether your dataset is big enough for the claim you chose. Plan with `groups_needed_when_both_at_target`: with the default 0.02 margin and 99% target, about 500 independent final groups per data type (about 1720 at a 0.01 margin). COCO's final split has about 1000. See [Sample size](docs/CONFIGURATION.md#sample-size).
3. **Plan for runtime.** On a laptop CPU the turbo decoder takes about 19 s per message, about 90% of a baseline run ([measurements](VALIDATION.md#baseline-runtime-on-the-link-profiles)). A `balanced` calibration over all channels and links could take days. Use `smoke` or a shortlist while developing, and save the full calibration for when your system is stable.

4. **Develop with `--fail-fast`.** Each stage then stops at the first result that already decides the claim failed, so you fix it now instead of after the whole evaluation. See [Fail fast](#fail-fast).
5. **Line up independent reviewers early.** No status can be established without four pieces of independent evidence ([Evidence](docs/CONFIGURATION.md#independent-evidence)). `calibrate` and `seal` list what is still missing, but missing evidence never stops `--fail-fast`, because it can still be supplied after the run with `report --attestation`. Final-test custody in particular must really happen before the final run: someone else must hold the final data.

Results are a rough real-world proxy: reliable for the comparison, approximate in absolute dB. [How closely results reflect the real world](docs/PROTOCOL.md#how-closely-results-reflect-the-real-world) explains what is and is not modeled and how to read the size of a win.

## Real data

Executable recipes preserve source URLs, archive hashes, asset hashes, attribution, population labels and transformations:

```sh
.venv/bin/sembench fetch power --limit 3000 --output data/power
.venv/bin/sembench fetch sms --limit 6000 --output data/sms
.venv/bin/sembench fetch speech --limit 8000 --output data/speech
.venv/bin/sembench fetch div2k --limit 100 --output data/div2k
.venv/bin/sembench fetch coco --limit 5000 --output data/coco
.venv/bin/sembench fetch beijing --limit 1461 --output data/beijing
.venv/bin/sembench fetch ghcnd --limit 100000 --output data/ghcnd
```

These download public archives of roughly 20 MB, 0.2 MB, 182 MB, 450 MB, 1.07 GB, 8 MB and 1.5 GB respectively; upstream sizes can change. The power recipe samples every thousandth observation across the archive. The power data have about 1440 day groups in total, so they support only a couple of final holdouts. `beijing` is a second structured corpus: hourly air-quality and weather telemetry from 12 Beijing stations, one reading per calendar day (1461 independent day groups). The stations share one city's weather and pollution episodes, so a whole day is one group, not each station-day. `ghcnd` is a third structured corpus: NOAA GHCN-Daily weather-station summaries, 2000 to 2024, one station-day per 1° latitude-longitude cell (about 5680 eligible cells, about 5120 after the separation rule), described under "GHCN-Daily" below. The speech recipe samples deterministically and groups by speaker. `speech-v1` and `speech-v2` take the full Speech Commands releases (about 1.4 GB and 2.3 GB), restricted to mini Speech Commands' 8 words. Mini Speech Commands is byte-identical to a subset of v0.01; v0.02 re-processed many v0.01 clips and adds new speakers, so it is a different population, not only a larger one. Recipes before this fix saved speech clips under bare file names, so clips of the same speaker and take under different words overwrote each other; the clips now keep their word folder. Images retain full source resolution. The DIV2K recipe has only 100 images, about 20 in a final split: enough for diagnostics, far too few for a positive image claim. Use `coco` (5000 independent photographs, about 1000 in a final split) for image claims. The DIV2K provider limits use to academic research; COCO images carry individual Flickr Creative Commons licenses, mostly non-commercial. Dataset provenance and upstream terms are in [DATASETS.md](docs/DATASETS.md).

GHCN-Daily, unlike the UCI archives, changes every day: NOAA adds days and revises old values. Keep the downloaded files, and pass the first fetch's `provenance.json` to any later fetch, which then stops, naming each file, unless every file and the manifest hash match: `sembench fetch ghcnd --limit 100000 --output DIR --expect first/provenance.json`. `--expect` works for every recipe.

**GHCN-Daily.** The recipe's rules were fixed from NOAA's documentation and the station inventory (metadata only) before any value was read. A station is eligible if the inventory shows TMAX, TMIN and PRCP over part of the period: 2000 to 2024 by default, or another fixed with `--period FIRST:LAST` (for example `--period 1975-01-01:1999-12-31`). Groups are named by cell in every period, so a split of a later period can keep earlier rounds' cells out of its final with `--used-groups`. In each 1° cell the station and then the day are chosen by content-independent hashes; a day is retried, up to 100 hashed days, only when none of the station's TMAX, TMIN and PRCP on it has a usable (non-null) value; the values themselves are never looked at. Cells then go in hashed order, and a cell is dropped if a kept cell whose centre is within 1000 km (great-circle, across 180° too) has a day within 7 days of its own. Synoptic weather systems, such as fronts and cyclones, are about 1000 km across and last a few days to a week, so two records close enough in space and time to share one are not both kept. Records can still share larger patterns (blocking highs, monsoons, El Niño), climate and season. Each record is `{station, date, TMAX, TMIN, TAVG, PRCP, SNOW, SNWD}` in NOAA's units (tenths of °C, tenths of mm, mm), integers as published. A value that is missing, `-9999`, or has any quality flag (it failed a NOAA check) is `null`; measurement flags (such as trace precipitation, reported as 0 with `T`), source flags and observation times are not kept. One cell is one group, so split with `--one-per-group` or the default group-random split. `provenance.json` records every file's hash and how many cells had no data or were dropped near a neighbour. `--limit` takes the first cells of the hashed order, so a small limit is a preview, not the population.

These populations are deliberately specific: one household, one city's air-quality stations, the GHCN-Daily station network, SMS, short spoken English commands and natural photographs. They do **not** represent arbitrary telemetry, multilingual conversation, music, medical images or every real deployment. Import your actual target data too. Do not turn a win on these corpora into a claim about those other populations.

Split each dataset by independent groups. For chronological records, put an ISO timestamp on each record and use:

```sh
.venv/bin/sembench split data/power/manifest.jsonl \
  --strategy chronological --output data/power/splits
```

The default shares of groups are 50% train, 15% calibration, 15% development and 20% final. `--fractions train,calibration,development,final` changes them. A smaller corpus may need a larger final share to reach the groups `sembench power` asks for. For example, `beijing` with `--fractions 0.25,0.2,0.15,0.4` gives 366/292/219/584 days, with the final covering July 2015 to February 2017. Choose the fractions before looking at any results.

To run a fresh final on a corpus that earlier campaigns already used, list every group they touched (training included) in a file, one group name per line exactly as the manifest writes it, and pass `--used-groups used.txt`. Those groups never enter the final split, but can still fill train, calibration and development. The final still takes its fraction of all groups, drawn only from unused ones, and the split refuses if there are too few or if no listed name matches the manifest. `split_audit.json` records the list's hash, how many listed groups were found, and how many fresh groups there were.

Claims are measured per independent group, so extra records of one group (several clips of one speaker, for example) add run time but little statistical strength. `--one-per-group` keeps one record per group in calibration, development and final, chosen by a seeded hash of the record id, never by content or results; training keeps every record. `split_audit.json` records how many were dropped per split.

For a mixed suite, merge the matching split from each modality, not independently shuffled records across splits:

```sh
.venv/bin/sembench merge data/power/splits/train.jsonl data/sms/splits/train.jsonl \
  data/speech/splits/train.jsonl data/div2k/splits/train.jsonl --output data/mixed/train.jsonl
```

Do the same for calibration, development and final. The mixed weights and per-modality contracts must be declared before testing.

## Develop, calibrate, seal, test

1. Train using only `train`. Optimize freely against `development`. Refresh development data as it becomes overfit.
2. Register your system with the [adapter interface](docs/ADAPTERS.md). Include its complete wire framing and exported learned state. No candidate is registered by default.
3. Independently review the competitor roster, tuning effort, task metrics, dataset population and independence assumptions. For semantic image/audio research, register suitable learned-codec baselines as well as the built-ins. The research claim checker flags missing learned-codec coverage.
4. Before calibrating, check that a final test could succeed at all:

```sh
.venv/bin/sembench power --config configs/my-research.json --track image \
  --final data/coco/splits/final.jsonl
```

It reports how many independent final groups the primary claim needs in the best case and whether the final manifest has them. If not, narrow `claims.scope` (see [CONFIGURATION.md](docs/CONFIGURATION.md#claim-scope)) before calibrating, or collect more independent data. `seal` records the same check in `plan.json` and warns when it fails.

5. Calibrate the declared grid and freeze the selected profile for each family, modality, channel, session length and budget:

```sh
.venv/bin/sembench calibrate --config configs/my-research.json \
  --train data/mixed/train.jsonl --data data/mixed/calibration.jsonl \
  --track mixed --output runs/calibration-001
```

6. Seal against a final manifest held by an independent evaluator:

```sh
.venv/bin/sembench seal --selection runs/calibration-001/selection.json \
  --final data/mixed/final.jsonl --output runs/sealed-001
.venv/bin/sembench test --plan runs/sealed-001/plan.json --output runs/final-001
.venv/bin/sembench report runs/final-001 --plan runs/sealed-001/plan.json \
  --doctor runs/qualification.json
```

A long final test can be split across machines. Run every shard, each with the same sealed plan, installation and data paths, then merge them on one machine:

```sh
.venv/bin/sembench test --plan runs/sealed-001/plan.json --shard 0/3 --output runs/final-001-shard0
.venv/bin/sembench test --plan runs/sealed-001/plan.json --shard 1/3 --output runs/final-001-shard1
.venv/bin/sembench test --plan runs/sealed-001/plan.json --shard 2/3 --output runs/final-001-shard2
.venv/bin/sembench merge-shards runs/final-001-shard0 runs/final-001-shard1 runs/final-001-shard2 \
  --plan runs/sealed-001/plan.json --output runs/final-001
```

Shard `i/n` runs every n-th unit of work, sorted by profile id; without `--parts` (below) a unit is one frozen profile. Each shard records its own ledger entry next to the plan, so it cannot be rerun there. `merge-shards` checks that every shard belongs to this plan, ran on the same data, ran exactly its assigned units and was not edited afterwards. It then spends the plan's main ledger, joins the observations and writes the report. A merged run is checked exactly like an unsharded one, and an unsharded run cannot follow it. Do not merge shards with your own scripts: only the evaluator's merge carries the plan's integrity checks. Reports load only the fields the statistics need, about 0.5 KB per observation, so a run of several million observations needs a few GB of memory.

### Long runs: split profiles, shard every phase, resume

One profile can take longer than a machine lasts. Three options handle that, in `develop`, `calibrate` and `test` alike:

- `--parts K` splits each profile into K contiguous ranges of records, each its own unit of work. `--parts-match GLOB` splits only the profiles whose id matches, for example `--parts 6 --parts-match '*ldpc5g*'`. `--parts-profiles FILE` splits only the profiles listed in the file, one exact id per line; an id the configuration does not have is refused. Every other profile stays whole. Splitting has a cost: each part first re-encodes every earlier record of its profile (see below), so split only the profiles that need it.
- `--shard i/n` runs every n-th unit, so the parts of one slow profile spread over n machines.
- `--resume` continues a run that was cut off, in its own output directory. Every record's rows are written to disk as soon as they exist, so a lost machine or a timeout loses at most the record in progress. Finished units are kept, and nothing is measured twice. A resumed run must use the same code, environment, configuration, data and split, or it is refused. `FAILED.json` moves to `interruptions.jsonl`, so every interruption stays on record.

Splitting does not change what is measured. Every channel draw is seeded by sample, condition and trial, never by position in the run. A part also first encodes every earlier record of its profile, without sending it, so a sender that numbers its messages reaches each record in the same state as in one long run. Apart from measured times, a split run's observations equal an unsplit run's. Each part trains its profile again, and the evaluator refuses a profile whose training does not give the same state every time.

Merge the shards of `develop` and `calibrate` with the same command and inputs plus `--merge`. Copy every shard directory to one machine first:

```sh
.venv/bin/sembench calibrate --config configs/my-research.json \
  --train data/coco/splits/train.jsonl --data data/coco/splits/calibration.jsonl \
  --track image --output runs/cal-001-shard0 --shard 0/8 --parts 6 --parts-match '*ldpc5g*'
# ... shards 1/8 to 7/8 on other machines, same options ...
.venv/bin/sembench calibrate --config configs/my-research.json \
  --train data/coco/splits/train.jsonl --data data/coco/splits/calibration.jsonl \
  --track image --output runs/calibration-001 \
  --merge runs/cal-001-shard0 runs/cal-001-shard1 ... runs/cal-001-shard7
```

The merge checks that every shard ran this configuration on these files, ran exactly its units, was not edited afterwards and trained the same states, and that all shards ran under one code and environment snapshot. Each run prints its snapshot's digest when it starts, so compare that line across machines before a long run. A merged calibration writes `selection.json` with its own copies of the trained states, just as an unsplit one does. `--fail-fast` cannot judge one shard alone; give it to the merge, which then stops the way an unsplit run would.

A final test takes `--parts`, `--parts-match` and `--resume` as well, and `merge-shards` checks that every shard used the same split. `test --resume` continues the run that already spent the holdout, in its own directory only. Started anywhere else, it is a second use and is refused.

A final run measures each frozen profile only on the conditions it was frozen for, which is what claims and tables read. Calibration still measures everything.

The test ledger is consumed **before** execution. A timeout or crash still spends that holdout; `test --resume` can only finish that same run. Source, environment, protocol or state changes require new calibration; adapting after seeing final results requires a genuinely new final holdout. Copying files or deleting the ledger can bypass local controls. This is workflow protection, not a secure vault. Independent custody and isolation of untrusted candidate services are necessary for externally credible blind testing.

A mixed final run already produces all individual modality results. Do not repeatedly expose the same final holdout through separate runs to tune those tracks.

## Fail fast

Add `--fail-fast` to `develop`, `calibrate`, `seal` or `test`. A stopped command exits with status 3 and lists the failing comparisons; `STOPPED_EARLY.json` in the output directory holds them too. Status 3 means the claim cannot hold. Any other nonzero status is an ordinary error.

| Stage | Costs you | What stops it |
|---|---|---|
| `develop --fail-fast` | Nothing: the development split can be reused | Results that would fail a final run that looks the same |
| `calibrate --fail-fast` | The calibration run; no `selection.json` is written | The same check |
| `seal --fail-fast` | Nothing | A protocol gap no later evidence can fix, too few final groups, or a calibration precheck that failed. No plan is written. Missing reviews or custody statements are listed as `pending_evidence` in the plan instead |
| `test --fail-fast` | Refused before the holdout is spent if the protocol has a gap no later evidence can fix. Otherwise the holdout is spent | A final comparison that has already failed the primary claim |

**Use it in this order, because most of the saving comes before the final run.** Fix everything `develop` reports, then calibrate, then seal, and only then spend a final set. Once a final run has started, its holdout is gone whether it stops early or not, so `test --fail-fast` saves machine time but not data.

To go fast, these commands run the candidate first and the slowest competitor (turbo) last. The checks run after the candidates, after each finished competitor family during `develop` and `calibrate`, and after each profile during `test`. Without the flag, `calibrate` runs everything and still records the same check in `selection.json` as `precheck`; `seal` prints it as a warning.

The early final check uses the final assessment's own code, so the two cannot disagree. The `develop` and `calibrate` check projects the results to the final set's size: it asks what a final run would conclude if it looked just like this smaller sample. It is a good guide, not a guarantee. A pass can still fail on fresh data, and rare silent errors may not appear at all in a small sample.

Each shard only sees its own profiles, so a sharded final run needs a look across shards. Run this between shards, on directories copied from the other machines, finished or still running. It only reads results, and never replaces `merge-shards`:

```sh
.venv/bin/sembench check runs/final-001-shard0 runs/final-001-shard1 --plan runs/sealed-001/plan.json
```

It ignores cells still being written, and exits with status 3 once the primary claim cannot hold. Stopping early only ever ends a run as not established: a stopped run cannot be reported or merged, so it can never produce a false win.

## Read the outcome

`observations.jsonl` contains every trial. `summary.json` contains per-track/channel metrics. `selection.json` records calibration and state artifacts. `plan.json` freezes the test. `claims.json` contains per-comparison results and missing-evidence reasons. `mixed_portfolios.json` gives weighted traffic results and the worst modality. `report.html` is interactive and offline; `report.md` explains assumptions.

`claims.json` reports two claims: **cost** (same reliability, meaningfully cheaper) and **robustness** (at the same size budget, never worse or bigger in any noise condition and significantly more successful in at least one). Robustness is the default primary claim, with `noninferiority_margin: 0.02`. The 0.02 margin means "not worse" allows up to two percentage points less success than a competitor, about the chance disagreement between two systems that each deliver 99%. Before your final test, check that your application can tolerate that, or set your own value. Every preset includes an AWGN noise ladder (8/4/0 dB in `smoke`, 16 to 0 dB otherwise). Set `claims.primary` to `cost` to make the other claim primary; decide before calibrating, since it is frozen with the plan and sets `status`. `noise_tolerance.json` and `report.md` show how far down each noise ladder every system survives, and at what size, for development runs too. See the [configuration reference](docs/CONFIGURATION.md) for these settings, including why `noninferiority_margin` defaults to a small positive value, and the [protocol](docs/PROTOCOL.md#two-claims) for the statistics.

`NOT_ESTABLISHED` is a valid result. A loss, insufficient independent data, a missing competitor or an incomplete review must not become a win through averaging. Calibration target failures remain explicit; selecting a fallback is not evidence that it met the target. `SCOPED_HELDOUT_ADVANTAGE_SUPPORTED` means only the preregistered heldout comparisons passed. It is not a deployment certificate and never means every existing or future method.

The [configuration reference](docs/CONFIGURATION.md) lists every claim, channel and baseline setting. The [protocol](docs/PROTOCOL.md) defines the claims, statistical assumptions, side information and material limits. The [coverage guide](docs/COVERAGE.md) explains what must be updated for a serious campaign. [VALIDATION.md](VALIDATION.md) records what was actually tested during construction.

## Practical optimization loop

`balanced` is a smaller starting grid (about 750 profiles) covering all five FEC families, BPSK and 16/64/256-QAM, and AWGN from 0 to 16 dB. `research` is about 25,000 profiles. `research` is the broader Cartesian grid. Neither is an automatic assertion of exhaustive optimal tuning. Inspect the generated profile count before running full-resolution media.

Once conventional calibration is complete, keep the union of its frozen operating-point winners for repeated development comparisons:

```sh
.venv/bin/sembench shortlist --selection runs/calibration-001/selection.json \
  --output configs/development-frontier.json
```

Add candidate variants to that development protocol and use the development split. Preserve the original broad-grid calibration as evidence of competitor tuning. Do not use a final holdout to decide which baseline settings to retain. Source codec training is lazy for large media; custom Python trainers can consume the payload sequence in batches. External pretrained source examples can set `training_samples: 0`; external trainers that use examples should set an explicit feasible training budget or implement streaming in their service.

The prior-only control ignores the received data. High success from that control is a reason to inspect the task/quality contract and population, rather than evidence of a strong communication method.
