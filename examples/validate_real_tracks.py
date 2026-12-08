"""Small real-source integration check, not a population/performance experiment.

Run from the project root after fetching the recipes and preparing the
explicit diagnostic subset described in VALIDATION.md. No candidate is evaluated.
"""

import argparse
from pathlib import Path
from sembench.core import load_json
from sembench.runner import execute, calibrate, seal, test
from sembench.protocol import validate
from sembench.report import report
from sembench.qualification import doctor

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=root / "runs" / "validated-real")
parser.add_argument("--mixed-only", action="store_true")
args = parser.parse_args()
config = root / "configs" / "integration-real.json"
data = root / "data" / "validation-real"
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
qualification = out / "qualification.json"
doctor(qualification)
for track in () if args.mixed_only else ("structured", "text", "image", "audio"):
    target = out / track
    execute(
        validate(load_json(config)),
        data / "train.jsonl",
        data / "development.jsonl",
        target,
        track,
        "development",
    )
    report(target)
cal = out / "mixed-calibration"
calibrate(config, data / "train.jsonl", data / "calibration.jsonl", cal, "mixed")
plan = seal(cal / "selection.json", data / "final.jsonl", out / "mixed-sealed")
test(plan, out / "mixed-final")
report(out / "mixed-final", plan, qualification)
print("REAL-SOURCE INTEGRATION COMPLETED")
