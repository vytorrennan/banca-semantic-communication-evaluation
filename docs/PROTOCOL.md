# Evaluation protocol

## Define the question

A defensible primary question is: for a declared workload population, task-quality threshold, deadline, channel and energy constraint, what complete transmission cost is required to achieve the specified delivery reliability?

Report success at equal resource budgets and cost at equal quality targets. Keep every noise condition, session length and modality visible. A scalar leaderboard across unrelated tasks is not a universal answer.

Choose whether the task is exact reconstruction, bounded reconstruction or an application decision. Structured numeric tolerances use absolute physical units and JSON Pointer paths; integers and identity fields remain exact. If approximation is permitted, give conventional encoders the same quantization allowance. Image PSNR/SSIM, audio SNR and text character error are fidelity diagnostics. They do not prove object retention, intelligibility, correct negation or downstream semantic correctness. Freeze and validate a task evaluator with independent labels for such claims. Include local inference plus transmission of the decision as a baseline when that is allowed by the task.

## Information and resource parity

All methods receive the same permitted training examples and channel information. Factories get payloads without targets. Receivers receive observations and counted exported state, not sent messages, original lengths, task labels or noise seeds. Final evaluation reloads frozen state. Baselines are restored independently from exported bytes.

Binary systems emit complete encoded bit blocks, sent as real BPSK or Gray square QAM (QPSK to 256-QAM) through the upstream Sionna mapper and exact APP demapper with known noise variance. A public fixed scrambler makes the data look uniform. The constellation is fixed by the evaluator and has unit average energy per real dimension, so the energy cap checks that average rather than one short block's data-dependent fluctuation; the reported energy is still the realized energy. Real and complex blocks, whose amplitudes the sender chooses, keep the strict per-block cap. Calibration choosing the cheapest modulation and code per channel corresponds to ideal link adaptation. `esn0_db` is energy per real dimension over N0, so for QAM the per-complex-symbol Es/N0 is 3.01 dB higher. BSC, burst and erasure remain bit-level abstractions where modulation has no effect. Continuous systems may emit real or complex blocks. A complex symbol counts as two real dimensions. Report channel uses and actual energy, not fictional bytes for analog systems. The average-symbol-energy cap prevents a candidate from winning by increasing amplitude without paying for it. Noise variance is referenced to unit symbol energy. No hidden normalization is performed.

The default whole-message framing adds 12 bytes once: magic, payload length and CRC32. The segmented alternative adds 21 bytes per packet: magic, message identity, segment index/count, payload length, modality and CRC32. Both protect those bytes with FEC. Both choices appear in the research grid so a per-packet overhead cannot artificially weaken the conventional competitor. Every data-dependent length is transmitted. Codeword boundaries and configured FEC profiles are available as physical-link assumptions. Inter-message synchronization and link negotiation are not measured as a real modem. Public profile/config negotiation is charged with shared state.

Source containers include image dimensions and audio rate/length. Images are evaluated as decoded RGB8 pixels; alpha, color-profile preservation and original container metadata are outside this default contract. Audio is evaluated as decoded PCM16 at the recorded rate/channels. Original asset hashes remain in the manifest. These normalization choices must match the application or be replaced by its own loader/contract.

Counts include actual coded frames, padding, parity, termination, repetitions, pilots, packet losses, retries and configured coded ACK/NACK bits. Retransmissions depend on receiver acceptance, never comparison with the original. The built-in ARQ model uses explicitly ideal reliable feedback; it is not a HARQ implementation. Suitable HARQ/transport competitors must be supplied for deployments using those features.

Shared-state transfer uses a declared shortened-RS bootstrap size model. Its delivery, synchronization and cold-start latency are not physically simulated. The default latency deadline is post-provisioning encode/decode plus simulated data airtime and configured RTT. Initial model fitting, restoration and provisioning are separate setup costs. Do not call these measurements cold-start end-to-end delivery. Compare actual setup traces for that claim.

Mixed mode routes each modality through its frozen per-modality source/FEC choice. Data costs are weighted by declared traffic frequencies; all required dictionaries/configuration state are charged once per mixed session. Byte-identical exported state is counted once, with each profile's negotiation still charged. Similar but different models receive no speculative deduplication discount. It reports the worst modality as well as the weighted result. It does not simulate coupled semantic fusion, concurrent queue congestion or batching across modalities. Those require an application-specific streaming system and workload extension.

## Channel assumptions

- BSC: independent flips, known flip probability, exact marginal LLRs.
- AWGN: real BPSK or direct symbols, Es/N0 explicitly defined, known variance.
- Burst: two-state Markov channel, stationary initialization, hidden state, marginal decoder LLRs. State persists across packets/retries of a message, not arbitrary separate messages.
- Erasure: symbol erasures become zero LLR. Detection is an explicit idealized assumption.
- Rayleigh (simplified): real amplitude per packet with charged noisy pilots; no phase, multipath or Doppler.
- Fading and OFDM link profiles (`cellular`, `wifi`, `iot`): complex fading with phase and Jakes Doppler, continuous within a message; OFDM uses 3GPP TR 38.901 TDL tap tables from Sionna. Channel knowledge comes only from charged pilots via least-squares estimation and linear interpolation. The cyclic prefix is assumed to cover the delay spread, inter-carrier leakage is ignored, and there is no multi-antenna, interference or synchronization model. See [CONFIGURATION.md](CONFIGURATION.md#link-profiles).
- Packet loss: a transmitted frame may be discarded; its full cost is paid.
- Trace: measured real additive residuals and declared variance, with hashes and no periodic replay on exhaustion. It is not automatically a calibrated radio model just because an array is called a trace.

BSC/erasure abstractions cannot fairly represent continuous-symbol analog methods; use the common AWGN/fading/recorded-sample track for those comparisons. Test the channel distribution against measurements from the intended link. Compare observed error bursts, losses, SNR and latency, not only average bit error rate. Validation of traffic and channel reality requires new evidence; a simulator cannot certify its own external validity.

## Data and test discipline

Split train, calibration, reusable development and final data by independent recording/device/speaker/conversation groups. Chronological generalization needs chronological splits and separation between time windows. Exact duplicate content, IDs and groups across splits are rejected. Near-duplicate crops, adjacent recordings, shared speakers and pretrained-model contamination still need dataset-level review. Dataset hashes make the exact campaign reproducible; they do not prove population representativeness.

The same repeated noise realization cannot inflate independence. All observations remain in the report, but reliability confidence uses one deterministic preselected observation per independent group. Paired recovery inference uses the same group sentinels for both methods. Cost bootstrap comparisons resample group means, giving every independent group equal weight. Define the population and sampling design accordingly; a deployment that weights groups differently needs a preregistered weighted estimator. The grouping and population assumption must be justified independently.

Hyperparameters are selected only on calibration data. One rule selects the cheapest configuration meeting the target within the declared budget, otherwise records the highest-recovery fallback as having missed the target. It does not hide that failure. For the robustness claim, calibration also freezes a size-matched candidate choice for each competitor cell, described under [Two claims](#two-claims). Final successes are reported regardless of whether calibration generalized. Use a large enough calibration set; the smoke grid is not sufficient.

Keep the final holdout with an independent operator. Local final-use markers prevent accidental repeats but cannot stop a filesystem owner or malicious adapter. Run external untrusted systems without access to labels, heldout files, the evaluator's process or network resources that reveal answers. One observed final result is not a reusable tuning signal.

## Statistical decision

The familywise error level is preregistered. Comparison count includes candidate families, every registered baseline family, modality, channel, budget and session length. Required families are a coverage floor; additional registered competitors also enter the decision. A claim holds only if every comparison passes. By the intersection–union principle (Berger 1982; the same logic as co-primary endpoints and bioequivalence) that requires no correction across comparisons, so each is tested at the preregistered alpha, and adding comparisons can only make the claim harder. The robustness requirement "significantly better in at least one condition" is a union, so that bound uses alpha divided by the number of scoped conditions. Earlier versions applied a Bonferroni correction across all comparisons, which was valid but far more conservative than this claim structure requires. For each cell, the candidate must meet:

1. The reliability target using a one-sided exact binomial lower bound on independent group sentinels.
2. The declared paired recovery noninferiority margin, using exact binomial limits on favorable and unfavorable discordances among group sentinels, each at alpha/2.
3. A paired lower confidence bound on cost saving above the minimum meaningful effect.
4. The declared budget, clean-adapter checks, data and coverage requirements.

Recovery does not rely on a degenerate bootstrap when both methods have zero observed failures. That observation cannot establish exact reliability equality. A zero noninferiority margin may therefore remain inconclusive even when both methods look perfect. A justified positive margin needs enough independent data, or a candidate must demonstrate enough favorable discordances to support a strict improvement.

Cost inference uses an empirical group bootstrap, an approximate sampling procedure rather than an exact finite-sample guarantee. It needs representative independent groups and sufficient coverage of payload-cost tails. Its tail resolution is checked against alpha. Exact binomial confidence is not valid for arbitrary correlated groups; neither bootstrap nor more noise seeds repairs a bad sampling design.

`claims.scope` may preregister a subset of channels, budgets and session lengths as the claim; the rest are reported descriptively and do not count as comparisons. `sembench power` computes, from the protocol and the final manifest, the best-case number of independent groups the primary claim needs, the realistic number when both systems sit at the reliability target, and whether they are available. `seal` records this in the plan before the holdout is spent, and the final assessment lists an insufficient sample as a reason.

Zero observed failures do not imply a zero failure probability. `sembench sample-size` calculates the independent zero-failure count required for a specified one-sided bound and comparison count. `--fail-fast` stops only when a result has already decided the primary claim failed. A stopped run cannot be reported, so stopping cannot create a false win. Do not repeatedly stop when a favorable confidence result appears. Preregister a fixed sample size or implement a valid sequential confidence procedure.

### Two claims

Every final report evaluates two claims over the same paired comparisons. `claims.primary` (`robustness` by default, or `cost`) is preregistered and frozen with the plan; it alone sets `status`. Reporting the other is fine; choosing the primary after seeing results is not.

- **cost** (`SCOPED_HELDOUT_ADVANTAGE_SUPPORTED`): in every condition, budget and session cell, the four criteria above hold against every competitor: the same reliability at a meaningfully lower cost.
- **robustness** (`SCOPED_HELDOUT_ROBUSTNESS_SUPPORTED`): for each budget, session, modality and competitor, the candidate is never worse (criterion 2) and never bigger in any noise condition, and its paired recovery lower bound, at alpha divided by the number of scoped conditions, is above zero in at least one condition. "Not bigger" means the paired lower bound on cost saving is at least `-max_size_increase` (default 0) and the candidate stays within the budget. When a competitor family reached the reliability target at no size it was offered in calibration, it falls back to its most reliable in-budget profile, whose size is arbitrary. In that case "not bigger" is measured against the largest in-budget profile the family was offered: if the candidate costs no more than that (plus `max_size_increase`, using calibration costs), the competitor could have spent as much and still lost. Each comparison records which rule applied in `size_rule` (`paired` or `largest_offered`). Robustness judges the candidate at **size-matched** selection: for each competitor cell, calibration freezes the candidate's most reliable profile costing no more than the competitor's choice (or, if the competitor missed the target, than the largest size it was offered). Where the competitor met its target, the profile must also clear a [safety gap](CONFIGURATION.md#the-size-safety-gap) computed from the calibration spread, the planned final groups and the number of comparisons. A profile just under the competitor's size cannot pass the final paired "not bigger" check, because sampling noise alone puts its confidence bound below zero: an earlier text run lost every cell this way, including clean channels. The gap limits only selection; the final check is unchanged. Profiles tied at the best calibration success go to the **largest** of those clearing the gap. Robustness gives no credit for being smaller than the competitor, and a tie at saturated success (for example 100% on a few hundred groups) cannot tell the tied profiles apart, so the most redundant safe one is the better choice; the cheapest of them can fail on fresh data. Cheapest-at-target selection answers the cost question, not this one: with a fine grid it parks the candidate on the edge of the target, where selection luck (the winner's curse) leaves it slightly below on fresh data, while a coarse competitor grid overshoots at a much larger size. The cost claim keeps cheapest-at-target selection. Each comparison records `robustness_selection` (`size_matched`, or `cheapest_at_target` when no candidate profile fits under the competitor's size), `robustness_candidate_profile` and `robustness_bounds`. The final run includes the size-matched profiles. Calibrations made before this rule have no `matched` list and use cheapest-at-target for both claims. Plans sealed before this rule existed keep the paired rule. Each block must also not be proven to accept more wrong messages than the competitor: trials are pooled across the block's conditions and `max_silent_error_increase` sets the tolerance (default 0). The cost claim applies the same check to its own picks. No absolute reliability target is required: surviving more noise than the competitors at the same size is the claim. As with cost, a zero noninferiority margin is often unachievable when both systems are perfect at low noise, so the default is 0.02: about the chance disagreement between two systems that each deliver 99%. Preregister a margin justified for the application.

`noise_tolerance.json` and the report's noise-tolerance table list, for each set of channels differing only in noise level (`esn0_db` for AWGN, Rayleigh, fading and OFDM, `p` for BSC/erasure), the noisiest level each system reached before it first missed the reliability target, with its mean channel uses. Development runs list it for every profile, so it is usable while optimizing; final runs use each family's frozen choice per budget and session. The confident column uses an unadjusted group lower bound and is a diagnostic, not a claim.

Two more checks stop a result from depending on something other than the systems. A competitor that loses correct messages to the deadline through CPU time alone blocks the status, because that measures the machine and favors the candidate; raise `deadline_ms` or use a faster machine. The candidate's own late messages simply count against it. A control that ignores the channel and still meets the reliability target also blocks the status, because the quality contract is then too permissive.

A final run measures each frozen profile only on the cells it was frozen for, and the completeness check expects exactly those. No claim or table reads any other cell.

The result can support scoped heldout evidence, contradict an advantage, or remain inconclusive. A missing required implementation, a crash, stale environment, incomplete cell, synthetic-only corpus, insufficient groups or unreviewed baseline roster prevents a broad scoped-win status.

## Reality and optimality

For deployment claims, require independently checked measured traffic/channel agreement, an independently reproduced run, appropriately current competitors, and the application task evaluator. No automatic result here grants a deployment certificate. Validate physical measurements on hardware or a separately calibrated testbed; include startup, retransmissions and real deadlines.

### How closely results reflect the real world

Roughly, yes, mainly for the comparison, not the absolute numbers. A clear win here very likely survives in the real world. The exact success rates and dB values do not transfer directly.

Why it is a fair rough proxy:

- The channels use the standard 3GPP TR 38.901 TDL tables that industry uses for link-level studies, with realistic mobility, multipath and pilot-based channel estimation.
- The conventional competitor is strong. It uses real 5G codes, and calibration picks the best modulation and code for the exact noise level. Deployed systems choose from delayed, noisy feedback, so the competitor here is somewhat better than in practice. That makes a win more trustworthy, not less.
- The simplifications are small at the profile settings:
  - Doppler is about 97 Hz (cellular) and 18 Hz (Wi-Fi) against 30 kHz and 312.5 kHz subcarriers, so leakage between subcarriers is negligible.
  - In the cellular profile, multipath extends to 2.6 µs against a 2.33 µs cyclic prefix, but only 0.09% of the channel power arrives after the prefix.
  - In the Wi-Fi profile, all multipath falls inside the prefix.

What real links have that the benchmark does not model:

- **Hardware impairments:** amplifier distortion, phase noise, carrier frequency offset and timing errors.
  - A system that sends bits through the same QAM is affected about as much as the baselines, so the comparison holds.
  - A system that sends its own complex (analog-like) symbols can look better here than it would on hardware. Such signals often have a high peak-to-average power ratio, which real amplifiers clip and distort.
- **Interference** from other users, which is burstier than Gaussian noise.
- **Retransmission (HARQ).** Deployed cellular and Wi-Fi retry failed packets, so a real conventional link is more reliable than the one-shot link here, at the cost of extra channel uses. One-shot delivery is equal for both sides, but it is not how deployed links behave. See [CONFIGURATION.md](CONFIGURATION.md#retransmissions).
- **Protocol overhead** (headers, MAC) and **multiple antennas** (MIMO).

How to read a result:

| Advantage in the benchmark | Real-world meaning |
|---|---|
| Several dB more noise tolerance at the same size, on every link profile | Very likely real |
| About 1 dB, or on only one link | Could disappear under real impairments |
| Wins only on the generic channels, not on `cellular`/`wifi`/`iot` | Do not trust it |

Use the benchmark as a research metric: to decide whether an approach is worth pursuing and to steer optimization. Treat dB gains as approximate, and confirm a final result with over-the-air or hardware-in-the-loop tests. A system that transmits its own complex symbols needs an amplifier-clipping and peak-power check, so that it cannot win through a physically unrealistic signal. This check is not implemented yet.

Useful theoretical context includes finite-blocklength channel coding bounds for the specified channel and packet size, plus rate-distortion/task limits for lossy systems. An asymptotic capacity line is not a finite-message guarantee and cannot directly establish optimality of a semantic system with shared side information.

References:

- Sionna reference library: https://nvlabs.github.io/sionna/phy/index.html
- Finite-blocklength coding: https://people.lids.mit.edu/yp/homepage/data/finite_block.pdf
- Exact binomial confidence limits: https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm
