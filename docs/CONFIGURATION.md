# Configuration reference

A protocol is the JSON file passed to `develop` and `calibrate`. Generate one with `sembench init --preset smoke|balanced|research [--link cellular,wifi,iot]`, then edit it. Everything in it is frozen when you `seal`: changing a setting afterwards requires new calibration and, after a final result has been seen, a new final holdout.

**Defaults:** generated protocols and protocols that omit the keys use the robustness claim (`primary: "robustness"`) with `noninferiority_margin: 0.02`, and every preset includes an AWGN noise ladder. The 0.02 margin means "not worse" allows up to two percentage points less success than a competitor, about the chance disagreement between two systems that each deliver 99%. Before your final test, check that your application can tolerate that, or set your own value. Switch to the cost claim by setting `primary: "cost"`.

This page covers the settings that decide what counts as a win and how strong the conventional competitors are. [PROTOCOL.md](PROTOCOL.md) explains the statistics behind them.

## Claims

```json
"claims": {
  "primary": "robustness",
  "target_success": 0.99,
  "noninferiority_margin": 0.02,
  "max_size_increase": 0.0,
  "min_saving": 0.01,
  "alpha": 0.05,
  "min_groups": 200,
  "bootstrap_replicates": 20000,
  "required_families": ["rs", "ldpc5g", "polar5g", "conv", "turbo"],
  "require_learned_baselines": []
}
```

| Setting | Default | Used by | Meaning |
|---|---|---|---|
| `primary` | `"robustness"` | both | Which claim sets `status`: `"robustness"` or `"cost"`. Both are always reported. Choose before calibrating. |
| `target_success` | `0.99` | cost, calibration, noise tolerance | Reliability a configuration must reach. Calibration picks the cheapest profile that meets it (for the cost claim and the noise-tolerance table); the noise-tolerance table reports where each system first misses it. |
| `noninferiority_margin` | `0.02` | both | How much lower the candidate's success rate may be than a competitor's and still count as "not worse" (0.02 = two percentage points). |
| `max_size_increase` | `0` | robustness | Allowed paired cost increase as a fraction, e.g. `0.02` is 2% bigger. `0` means never bigger. |
| `size_guard_risk` | `0.05` | robustness | Overall chance that sampling noise alone fails a "not bigger" check on a profile calibration considered safe. Split across the comparisons. Sets the size [safety gap](#the-size-safety-gap). |
| `planned_final_groups` | calibration groups, or what the claim needs if more | robustness, cost picks | Independent final groups calibration should plan for. `seal` warns if the final set has fewer. |
| `max_silent_error_increase` | `0` | both | How much higher, as a rate per trial, the candidate's rate of accepted wrong messages may be proven to be than a competitor's. |
| `min_saving` | `0.01` | cost | Minimum confident cost saving, as a fraction, for the cost claim. |
| `alpha` | `0.05` | both | Error level of the claim. Each comparison is tested at `alpha`, because all must pass; "better in at least one condition" uses `alpha` divided by the number of scoped conditions. |
| `min_groups` | `200` | both | Minimum independent groups per final cell. |
| `bootstrap_replicates` | `20000` | both | Cost bootstrap resamples. Increase it when there are many comparisons; the report flags insufficient resolution. |
| `scope` | all | both | Optional subset of `channels` (ids), `budgets` and `session_lengths` that the claim is tested on. See [Claim scope](#claim-scope). |
| `required_families` | all five FEC families | both | Baseline families that must be present. Any extra registered baseline also enters the comparison. |
| `require_learned_baselines` | `[]` (smoke) | both | Modalities that need a learned source-codec baseline. |

### Independent evidence

No status can be established until all four of these top-level protocol fields name real evidence from someone independent:

| Field | What it must point to |
|---|---|
| `independent_test_custody_reference` | Who held the final data, so that it could not be seen or used during development |
| `population_definition` | The workload population the claim is about |
| `independence_review_reference` | A review of why the groups are independent |
| `baseline_review_reference` | A review that the competitors are complete, current and well tuned |

You can set them in the protocol before calibrating, but the protocol then freezes with the plan. Evidence that is still missing does not stop `--fail-fast` at any stage; `seal` records it as `pending_evidence` in the plan. Give it to the report later, without touching the sealed plan:

```sh
sembench report runs/final-001 --plan runs/sealed-001/plan.json --doctor runs/qualification.json \
  --attestation attestation.json
```

`attestation.json` is a JSON object holding any of those four fields. `claims.json` lists what was supplied after sealing, with the file's hash, so readers can see it. Reviews can honestly come after a run. Custody cannot be arranged afterwards: if nobody else held the final data during the run, no later statement makes that true, and that run stays not established.

### Choosing between the two claims

- **cost**: "at the same reliability, mine is meaningfully cheaper". In every noise condition, budget and session length, the candidate must reach `target_success` and save at least `min_saving` against every competitor.
- **robustness**: "at the same size, mine survives more noise". For each budget, session length, modality and competitor, the candidate must be not worse (within `noninferiority_margin`) and not bigger (within `max_size_increase`, and inside the budget) in **every** noise condition, and significantly more successful in **at least one**. No absolute reliability target is required. Where a competitor cannot reach the target at any size it was offered, "bigger" is measured against the largest in-budget option it had, not its arbitrary fallback pick ([details](PROTOCOL.md#two-claims)).

A robustness win is not automatically a cost win, and the reverse.

Both claims also require that the candidate is not proven to accept more wrong messages than a competitor. These silent errors are counted per trial and pooled across each block's conditions, and `max_silent_error_increase` sets the tolerance. Silent errors already count as delivery failures, but a wrong message accepted as correct does more harm than a rejected one, and a shorter integrity check also saves size. The comparison needs the check.

### The size safety gap

A profile just under a competitor's size cannot pass "not bigger". That check needs a confidence bound on the saving at or above zero, and sampling noise alone puts the bound of a near-zero saving below it. So where the competitor met its target, a robustness pick must have a calibration saving of at least:

`sd × ( z(alpha) / √N + z(risk) × √(1/n + 1/N) ) − max_size_increase`

Here `sd` is the spread of the saving across calibration groups, `n` is the number of calibration groups, `N` is the planned number of final groups, and `risk` is `size_guard_risk` divided by the number of comparisons. Each pick records this in `size_guard` in `selection.json`. The formula is fixed in advance and depends on no final result; it only limits what selection may choose, so the final check itself is exactly as strict as before.

A candidate whose cost never varied across calibration groups has `sd` 0, which would ask for no gap. That is not evidence of no risk: costs in whole frames stay constant until one message needs another frame, and then jump by a whole frame. No such jump in `n` groups only bounds its rate, at `p = 1 − risk^(1/n)`. So for such a candidate the gap adds

`p × s + z(alpha) × √(p(1 − p)) × s / √N`

where `s` is one more message's channel uses (the candidate's whole calibration cost per message, a conservative step for any frame size) divided by the competitor's mean cost. With 758 calibration groups and 420 comparisons, `p` is about 1.2% and the gap about 1.7%. `selection.json` records `p` and the step under `size_guard.unseen_jumps`, and the budget check adds `p × step` the same way. This rule was added after the GHCN-Daily final of the semcom project failed "not bigger" in one comparison. Every calibration record had fit one frame, the saving was 6 channel uses (0.37%), and 3 of 1264 final records needed a second frame. It applies to finals sealed after it, not to that one.

If no profile clears the gap, selection keeps the likeliest one, marks it `"met": false`, and the precheck reports it. A competitor that missed its target needs no gap, because it is compared by calibration costs against the largest size it was offered. Budgets get the same allowance for drift. A gap can also be too much for a coarse grid: if the cheapest profile that clears it loses on delivery, that is a real result about the system.

### Setting `noninferiority_margin`

At low noise, both systems typically succeed every time. Two perfect scores can never prove "not worse" with a zero margin, because a finite sample cannot exclude a tiny failure rate. With `noninferiority_margin: 0`, the robustness claim (and often the cost claim) therefore cannot pass. The default is `0.02`, two percentage points. Calibration tunes every system to `target_success` (99%), so two equally good systems each drop about 1 message in 100 and disagree by chance on about 1% of messages each way. A margin smaller than that random disagreement needs very large samples: with identical systems at 99%, a 0.01 margin needs about 1720 independent final groups, 0.02 about 500 and 0.03 about 230. Keep 0.02 only if the application can tolerate two points less delivery than a competitor (for example 97% against 99%); otherwise set and justify your own value, and fix it before the final test. A larger margin needs fewer groups but makes a weaker claim.

### Sample size

Every candidate × competitor family × modality × channel × budget × session cell is one comparison. A claim holds only if every comparison passes, and by the intersection–union principle (as for co-primary endpoints or bioequivalence) that needs no correction across them: each is tested at `alpha`. Adding comparisons therefore makes the claim harder to pass, never easier. Only "significantly better in at least one condition" picks from several conditions, so it uses `alpha` divided by the number of scoped conditions. Check before spending a final holdout:

```sh
sembench power --config my-protocol.json --track image --final data/coco/splits/final.jsonl
```

It reports:

- `groups_needed`: the best case, with no failures and no unfavorable pairs. Usually this is just the `min_groups` floor.
- `groups_needed_when_both_at_target`: the realistic figure. Two equally good systems that each fail independently at `1 - target_success`, as calibration makes them, still have to pass the margin. **Plan with this one.**
- Per modality: the groups the final manifest has, `feasible` (best case), `feasible_when_both_at_target`, and how many favorable pairs robustness needs somewhere.

`seal` stores the same result in `plan.json` and warns if either is infeasible; the final report lists a best-case shortfall as a reason.

Example, research preset, one candidate, image track, target 99%. The need is the same for the full grid (1100 comparisons) and for a scoped claim:

| Margin | Best case | Both systems at the target |
|---:|---:|---:|
| 0.01 | 200 | 1722 |
| 0.02 (default) | 200 | 499 |
| 0.03 | 200 | 231 |

COCO's final split has about 1000 groups, enough at the default margin.

### Claim scope

`claims.scope` declares which cells the claim is about. All configured channels, budgets and session lengths are still calibrated, measured and reported (including noise tolerance); only the scoped ones enter the claim. Scope does not reduce the groups needed for noninferiority; it keeps the claim to the deployment you mean and slightly eases the "better somewhere" correction.

```json
"scope": {
  "channels": ["awgn-16", "awgn-12", "awgn-8", "awgn-4", "awgn-0"],
  "budgets": [65536],
  "session_lengths": [10000]
}
```

Each key is optional; an omitted key means all. Values must be a nonempty subset of the configured lists. Set the scope before calibrating, from the deployment you are claiming for. Choosing it after seeing results, to keep only cells you won, invalidates the claim.

## Channels

Each entry has an `id` and either a `name` or a `link` profile (see [Link profiles](#link-profiles)); other fields depend on the channel.

| `name` | Fields | Notes |
|---|---|---|
| `clean` | | No noise. |
| `awgn` | `esn0_db` (default 6), optional `packet_loss` | Energy per real dimension over N0. For QAM, the per-complex-symbol Es/N0 is 3.01 dB higher. |
| `rayleigh` | `esn0_db`, `pilots` (required, charged) | Simplified: real amplitude fading per packet, pilot-estimated. No phase, multipath or Doppler. Prefer `fading` or `ofdm` for realism. |
| `fading` | `esn0_db`, `speed_mps`, `carrier_hz`, `symbol_rate_hz`, `rician_k`, `pilot_spacing` | Flat complex fading with phase and a Jakes Doppler spectrum, continuous across a message's blocks. A pilot every `pilot_spacing` data symbols. |
| `ofdm` | `esn0_db`, `tdl_model`, `delay_spread_ns`, `speed_mps`, `carrier_hz`, `subcarrier_hz`, `fft_size`, `cp_ratio`, `pilot_symbol_every`, `pilot_subcarrier_every` | OFDM over 3GPP TR 38.901 TDL multipath (tap tables from Sionna), Doppler, comb pilots. Cyclic prefix and pilots are charged. |
| `bsc` | `p` | Bit-level abstraction; modulation has no effect. |
| `erasure` | `p` | Bit-level; erased bits get zero LLR. |
| `burst` | `enter`, `leave`, `p_bad`, `p_good` | Hidden two-state Markov bit errors. |
| `trace` | `path`, `sha256`, `esn0_db` | Recorded additive noise residuals. |

**Noise ladders.** Channels that differ only in their noise parameter (`esn0_db` for `awgn`/`rayleigh`/`fading`/`ofdm`, `p` for `bsc`/`erasure`) form a ladder, ordered from least to most noisy. The noise-tolerance table in `report.md` and `noise_tolerance.json` reports the noisiest step each system reached before it first missed `target_success`, plus its mean channel uses there. Every preset includes an AWGN ladder: 8, 4 and 0 dB in `smoke`; 16, 12, 8, 4 and 0 dB in `balanced` and `research`. To add your own, give each step identical other fields. A channel with an extra field such as `packet_loss` forms its own ladder.

### Link profiles

A link profile chooses the physical model for a realistic scenario. Name it in a channel entry and the profile fills in every other field; any field you write explicitly overrides it:

```json
{"id": "cellular-10", "link": "cellular", "esn0_db": 10}
{"id": "cellular-fast-10", "link": "cellular", "esn0_db": 10, "speed_mps": 33.3}
```

| `link` | Model | Defaults | Preset ladder (Es/N0 dB) |
|---|---|---|---|
| `cellular` | `ofdm` | 5G NR-like: TDL-C urban NLoS, 300 ns delay spread, 30 km/h, 3.5 GHz, 30 kHz subcarriers, 72 subcarriers, 7% cyclic prefix, pilots on every 2nd subcarrier of every 7th symbol | 20, 15, 10, 5, 0 |
| `wifi` | `ofdm` | Wi-Fi-like: TDL-D indoor LoS, 50 ns, 1 m/s, 5.5 GHz, 312.5 kHz subcarriers, 64-point FFT, 25% guard interval, a full training symbol every 10 symbols | 25, 20, 15, 10, 5 |
| `iot` | `fading` | Low-power IoT-like: narrowband flat Rayleigh fading at 868 MHz, 1 m/s (nearly static, so a whole message can sit in one fade), 125 kHz symbol rate, a pilot every 24 symbols | 10, 5, 0, −5, −10 |

Generate channels for one or more links with `sembench init --preset balanced --link cellular` or `--link generic,cellular,wifi,iot`. `generic` is the default: clean, BSC, AWGN, burst, packet loss and simplified fading. The AWGN ladder is always included as a reference. Preset smoke ladders use three steps. Negative levels appear as `m` in ids, e.g. `iot-m5` is −5 dB. Use `claims.scope` to make the link you are claiming for the scope of the claim.

How the links behave:

- Fading is a sum-of-sinusoids (Clarke/Jakes) process for each tap, with unit average power, so `esn0_db` is the average received SNR. It stays continuous across the blocks of one message; each message and noise seed draws a new fading realization.
- Receivers know the channel only from pilots: least-squares estimates at pilot positions, linearly interpolated in time (and frequency for OFDM), with no MMSE smoothing. That costs roughly 2 dB against perfect channel knowledge, equally for every system.
- Pilots, cyclic prefix and the unused remainder of the last OFDM symbol are all charged as channel uses.
- On these complex links, BPSK bits are sent as QPSK: the same per-bit performance, about one use per bit. Candidates must send `bits` or `complex` blocks; `real` blocks are rejected. A `complex` block's observation has the received samples and, in `csi`, the per-symbol channel estimates.
- OFDM assumes the cyclic prefix covers the delay spread and ignores inter-carrier leakage from Doppler. There is no multi-antenna, interference or synchronization error model.
- Average SNR only: calibration chooses each system's settings per channel entry, i.e. per average SNR, not per instantaneous fade.

## Baseline profiles

Conventional baselines use `"factory": "sembench.baseline:Factory"` with these `settings`:

| Setting | Values | Meaning |
|---|---|---|
| `source` | `{"name": ...}` plus codec options | Source codec, e.g. `cbor_zstd_dict`, `jxl`, `opus`. |
| `fec` | `{"name": "rs" \| "ldpc5g" \| "polar5g" \| "conv" \| "turbo" \| "none", ...}` | Channel code and its parameters (`k`, `rate`, `iterations`, `list_size`, `parity`). |
| `modulation` | `"bpsk"` (default), `"qpsk"`, `"16qam"`, `"64qam"`, `"256qam"` | Digital modulation. QAM carries 2–8 bits per complex symbol and needs fewer channel uses but more SNR. QPSK equals BPSK per real dimension. |
| `repetitions` | integer, default 1 | Repeated copies within one physical frame, combined at the receiver. |
| `framing` | `"whole"` (default) or `"segmented"` | One CRC-protected message, or independently checked packets. |

Calibration selects, separately for each channel, budget and session length, the cheapest profile of each family that meets `target_success`. With several modulations in the grid, that is ideal link adaptation: the conventional system picks its modulation and code for the exact test SNR. Remove the higher-order modulations only with a stated reason; without them the conventional competitor is artificially weak at high SNR.

The candidate's cost pick also prefers profiles that could prove the target on fresh data: with 1000 final groups a 99% target needs at least about 99.6% measured success, so a profile sitting at exactly 99% cannot pass. Competitors stay at their cheapest profile at the target.

For the robustness claim, calibration additionally freezes, for each competitor cell, the candidate's most reliable profile that clears the [size safety gap](#the-size-safety-gap) and costs no more than that competitor's choice (`matched` in `selection.json`); among profiles tied at the best success it takes the largest. The candidate is therefore compared at the size the competitor actually used, not at the edge of the target. A finer candidate grid cannot hurt it, and the final run includes these extra candidate profiles. See [Two claims](PROTOCOL.md#two-claims).

Presets:

| Preset | Modulations | Channels | Approximate profiles |
|---|---|---|---:|
| `smoke` | BPSK | 5: clean, BSC, AWGN 8/4/0 dB | 9 |
| `balanced` | BPSK (1 or 3 repetitions), 16/64/256-QAM | 11, including AWGN 0–16 dB | 750 |
| `research` | as balanced | as balanced | 25,000 |

The research grid is too large to run routinely. Calibrate it once as evidence of competitor tuning, then use `sembench shortlist` for repeated development comparisons.

Runtime is dominated by the turbo decoder: about 90% of a baseline run, roughly 19 s per message against 0.07–1.1 s for the other codes on a laptop CPU. [VALIDATION.md](../VALIDATION.md#baseline-runtime-on-the-link-profiles) has the measured time and share for every link, code and modulation.

## Candidate profiles

A candidate uses `"role": "candidate"` and its own factory; see [ADAPTERS.md](ADAPTERS.md). It may send `bits` blocks with any `bits_per_symbol` (the same QAM as the baselines) or `real`/`complex` symbols. The energy limit is `max_average_symbol_energy` (default 1 per real dimension). For QAM bits it is checked against the fixed constellation average; for real/complex blocks it applies to each block's actual energy.

## Other top-level settings

| Setting | Meaning |
|---|---|
| `contracts` | Per-modality definition of success: exact or tolerance-based fidelity, or a frozen task scorer. See [PROTOCOL.md](PROTOCOL.md) and [USING_WITH_PROJECTS.md](USING_WITH_PROJECTS.md#task-scorers). |
| `budgets` | Maximum mean channel uses per message, including amortized shared state. |
| `session_lengths` | Messages over which shared state (dictionaries, models) is amortized. |
| `calibration_seeds`, `test_seeds` | Noise realizations per sample. Extra seeds do not add independent groups. |
| `transport` | `max_attempts` (default 1), `rtt_ms`, `feedback_coded_bits` for ideal ARQ. See [Retransmissions](#retransmissions). |
| `symbol_rate` | Channel uses per second, for latency. |
| `mixed_weights` | Traffic shares for the mixed track. |

## Retransmissions

The default is one-shot delivery (`transport.max_attempts: 1`). A robustness claim asks which system survives more noise at the same size. With retransmissions, any system survives more noise by retrying, so the comparison becomes a latency and cost trade-off rather than a robustness measurement. Keep one-shot delivery for robustness claims.

`max_attempts > 1` enables whole-message ARQ with ideal, charged feedback. It is not HARQ: retransmitted copies are not soft-combined. If you later claim for a deployment that uses HARQ, add a HARQ-capable baseline first; otherwise the conventional competitor is weaker than the real link.
