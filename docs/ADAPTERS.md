# Adapter integration

## Complete system interface

A profile registers `factory: "your_package.adapter:Factory"`, `role: "candidate"`, a family name, supported modalities and public settings. The adapter must implement:

```python
class Factory:
    def fit(self, train_values, config, modality):
        # Training payloads only. No test values, labels, noise seeds or lengths.
        return sender, exported_state_bytes

    def restore(self, state, config, modality):
        # Construct an independent receiver using only these bytes/public settings.
        return receiver

    def sender_from_state(self, state, config, modality):
        # Final testing loads frozen parameters. It never calls fit again.
        return sender
```

A sender implements `encode(value) -> list[TxBlock]`. A receiver implements `decode(list[Observation]) -> Decoded`. Import these dataclasses from `sembench.core`. All metadata needed for reconstruction must be in the transmitted blocks or exported public state. Do not infer sizes from evaluator globals or sample metadata.

Payloads are ordinary Python JSON values for structured data, Python strings for text, RGB8 H×W×3 NumPy arrays for images, and `{"pcm": int16_samples_N_by_C, "sample_rate": integer}` for audio. Arrays are copies at the send boundary, so mutating them cannot alter the evaluator's reference.

`TxBlock(values, kind="bits", bits_per_symbol=1)` holds binary coded symbols. `bits_per_symbol=1` is real BPSK; 2, 4, 6 or 8 sends Gray square QAM (QPSK to 256-QAM) through the upstream Sionna mapper and exact APP demapper, so the receiver still gets per-bit LLRs. The block length must be a whole number of symbols. External servers may add the same `bits_per_symbol` field to an encoded block. `kind="real"` and `kind="complex"` support direct-symbol systems. Arrays must be finite and one-dimensional. Observations contain positive-for-one LLRs for bits, received real/complex samples for analog blocks, and a pilot-estimated amplitude when configured. On the `fading`/`ofdm` links, `csi` is an array of per-symbol complex channel estimates for a `complex` block, `real` blocks are rejected, and BPSK bits are sent as QPSK. A missing packet is absent from the received list. It does not carry a free segment index or sender length.

`Decoded(value, accepted, diagnostics)` separates receiver acceptance from evaluator correctness. The receiver chooses acceptance without ground truth. ACKs use that acceptance; a confident wrong result becomes a silent error. The default contract requires accepted delivery. A preregistered partial-delivery contract may set `require_accepted: false`, but such acceptance policy must match what the application actually consumes.

The existing `examples/candidate.py` demonstrates integration using a conventional control. It is not a proposed semantic algorithm. Add its directory to `PYTHONPATH` and use its factory while testing the interface.

## External processes and incompatible environments

`sembench.external:Factory` runs a complete system through a JSONL subprocess. The commands are `hello`, `fit`, `restore`, `encode` and `decode`. Arrays and bytes use explicit dtype/shape/base64 fields, never pickle. No shell command interpolation is used. A worker deadline kills its process group, including child codec processes. This is not a malicious-code security sandbox.

An external source codec can instead retain the benchmark's common framing/FEC:

```json
{
  "id": "my-learned-image-ldpc",
  "role": "baseline",
  "family": "ldpc5g",
  "modalities": ["image"],
  "factory": "sembench.baseline:Factory",
  "learned_codec": true,
  "upstream_reference": "URL of the exact implementation/model",
  "code_artifacts": ["/absolute/server.py", "/absolute/codec-environment.lock"],
  "settings": {
    "source": {
      "name": "external",
      "command": ["/absolute/codec-venv/bin/python", "/absolute/server.py"],
      "timeout_seconds": 90,
      "quality": 3
    },
    "fec": {"name": "ldpc5g", "k": 1024, "rate": 0.5, "iterations": 50},
    "repetitions": 1
  }
}
```

The source server uses `sembench.rpc_server.serve(SourceClass)`. Its source class has `train(values) -> bytes`, `encode(value) -> bytes`, `decode(body) -> value`, and construction from `(modality, config, state_bytes)`. It must load all shared learned parameters from the exported state. `hello` records server code and installed versions; receiver restoration rejects a changed external environment. Include helper code, model code and environment locks in `code_artifacts`, not just the wrapper filename.

`examples/zstd_server.py` is exercised by the test suite. `examples/compressai_server.py` and `examples/encodec_server.py` provide learned reference integrations. Their model weights are exported and charged. These are representative reference models, not assertions that Cheng2020 or EnCodec is the best contemporary model. Choose and review stronger task-appropriate checkpoints before an external claim.

CompressAI 1.2.8 requires NumPy below 2 while Sionna 2.2 requires NumPy 2. Run them in separate environments. To use `sembench.rpc_server` there, expose this folder's `src` on `PYTHONPATH`; import only the RPC helpers, not the main Sionna runner. Install that external codec's compatible PyTorch, torchvision/torchaudio, NumPy, cbor2 and any upstream dependencies. Freeze its exact environment. Do not install conflicting dependency sets into the main environment.

The learned server examples were syntax-checked here; their optional model environments and pretrained downloads were not executed during the main framework validation. A configured learned profile is not qualified merely because an example file exists. It must pass its own frozen-state round trips, fidelity/task checks and noisy calibration before being considered.

## Task scorers

Register a callable as `contract.task_scorer`, with fixed parameters. It receives `(sample, reconstructed_value, parameters)` and returns a dictionary containing a Boolean `success`. Only this evaluator receives heldout labels. It must operate on reconstruction, not sender activations or the sent answer. Freeze its code and model files in the protocol's review artifacts.

For `objective: "task"`, that success determines task delivery. For fidelity contracts with a scorer, both requirements must pass. Validate the evaluator separately against independent human/task ground truth and provide `contract.metric_validation_reference` to that evidence. Similarity alone is not sufficient for critical negation, quantities, small objects or speech intent.

Always include a compute-at-sender-and-transmit-the-decision baseline when the task permits it. Mark its baseline profile `task_output_baseline: true`. A classifier task should not be claimed as a communication breakthrough merely by comparing a small decision against baselines forced to transmit the entire original object.
