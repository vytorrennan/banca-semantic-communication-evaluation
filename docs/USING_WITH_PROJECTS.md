# Using with another project

Keep this evaluator and your communication system in separate repositories. The evaluator supplies workloads, channels, accounting, baselines and statistical reporting. Your repository supplies an adapter and its model artifacts.

## Install

From this evaluator's project root, with Python 3.12 and FFmpeg installed:

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-cpu.lock
.venv/bin/pip install --no-deps -e .
.venv/bin/sembench doctor --output runs/qualification.json
.venv/bin/python -m pytest tests -q
```

`requirements-cpu.lock` targets Linux CPU. Other platforms/devices need their own qualified environment. Optional learned-codec servers can use separate environments as described in [ADAPTERS.md](ADAPTERS.md).

For a convenient command from any directory:

```sh
export PATH="/absolute/path/to/semantic-communication-evaluation/.venv/bin:$PATH"
sembench --help
```

The CLI resolves config and manifest arguments relative to your current directory. Python factory names must be importable in the evaluator environment. Asset paths in a manifest resolve relative to that manifest. Keep absolute artifact paths and frozen run folders stable during a campaign.

## Connect your implementation

Implement the `Factory` interface in your own package, for example `my_system.benchmark_adapter:Factory`. See [ADAPTERS.md](ADAPTERS.md) for the complete sender/receiver interfaces and exported state requirements. The adapter receives training payloads, public configuration and channel observations. It must not read heldout files or labels.

If your implementation has compatible dependencies, install it into the evaluator environment without changing the locked dependency set:

```sh
/absolute/path/to/semantic-communication-evaluation/.venv/bin/pip install --no-deps -e /absolute/path/to/my-system
```

Check its runtime dependencies separately. If they conflict with the evaluator, use the external JSONL process interface and its own environment instead. Do not override pinned dependencies to make incompatible systems share an environment.

Generate a fresh protocol, then add your candidate profile to its `profiles` list:

```sh
sembench init --preset smoke --output my-protocol.json
```

```json
{
  "id": "my-system-v1",
  "family": "my-system",
  "role": "candidate",
  "factory": "my_system.benchmark_adapter:Factory",
  "modalities": ["structured", "text"],
  "settings": {},
  "code_artifacts": [
    "/absolute/path/to/my-system/src",
    "/absolute/path/to/my-system/requirements.lock"
  ]
}
```

Generated protocols already make the robustness claim ("survives more noise without being bigger") and include an AWGN noise ladder:

```json
"claims": { "primary": "robustness", "noninferiority_margin": 0.02, "max_size_increase": 0.0 }
```

The 0.02 margin means "not worse" allows up to two percentage points less success than a competitor, about the chance disagreement between two systems that each deliver 99%. Before your final test, check that your application can tolerate that, or set your own value. Review these values before calibrating; they are frozen with the plan. Set `"primary": "cost"` to claim lower cost at equal reliability instead. See [CONFIGURATION.md](CONFIGURATION.md).

Set `claims.planned_final_groups` to the size of your final set before calibrating, because calibration uses it to choose profiles that can pass the final size check. Use `--fail-fast` during development and calibration, so a failing comparison stops the run right away ([Fail fast](../README.md#fail-fast)).

Register only the types your system supports. This example enables structured data and text. The protocol still defines all four contracts, but individual runs use `--track structured`, `text`, `image` or `audio`. The default mixed track includes all four and requires coverage for each; use it once all four are implemented. A successful subset must not stand in for a complete mixed result.

Include helper/model implementation files and dependency locks in `code_artifacts`. Frozen learned weights/codebooks must be exported by `fit`, then independently restored by the receiver. A pretrained model is still shared state that must be declared and accounted for.

## Start with development data

```sh
sembench demo-data --output data/demo
sembench split data/demo/manifest.jsonl --output data/demo/splits
sembench develop --config my-protocol.json \
  --train data/demo/splits/train.jsonl \
  --data data/demo/splits/development.jsonl \
  --track structured --output runs/my-system-dev-001
```

These paths can live in this evaluator or your own project. Synthetic data only test integration. Import representative real workloads before drawing research conclusions. Use a new output directory for each run.

The bundled `examples/candidate.py` is a conventional control for checking registration, not a semantic implementation. Do not report it as your system. All actual candidate adapters remain in their own repositories.

## Freeze a research campaign

Once the adapter works, use the calibration/seal/test workflow in [README.md](../README.md). Review the broader baseline grid, quality contracts, population, tuning effort and current implementations before freezing. Keep development and final holdouts separate. Installing/changing candidates or dependencies changes the environment fingerprint, so regenerate qualification and recalibrate after such changes.

Frozen manifests, model paths and plans record their actual locations and hashes. Moving a project is a new setup, not a way to resume or reset a previously spent final test. Generate fresh campaigns after relocation. No historical candidate results or final-use ledgers are supplied with this project.
