import argparse
import json
import sys
from pathlib import Path

from .core import EarlyStop, load_json, write_json

# Kept here so the parser loads without the data module's heavy imports; a test keeps it
# equal to sembench.data.RECIPES.
RECIPES = ("power", "sms", "speech", "speech-v1", "speech-v2", "div2k", "coco", "beijing", "ghcnd")


FAIL_FAST = "stop at the first result that already decides the primary claim failed"
# Exit status of a run that stopped because the claim cannot hold.
EXIT_CLAIM_FAILED = 3


def shard_arg(text):
    try:
        index, count = map(int, text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError("use INDEX/COUNT, for example 0/4") from None
    return index, count


def split_of(a):
    from .runner import split_spec

    listed = None
    if a.parts_profiles:
        with open(a.parts_profiles, encoding="utf8") as f:
            listed = [line.strip() for line in f if line.strip()]
    return split_spec(a.parts, a.parts_match, listed)


def add_split_options(q, phase):
    q.add_argument(
        "--parts",
        type=int,
        default=1,
        help="split each profile into this many parts by record, each its own unit of work; "
        "results are the same as unsplit",
    )
    q.add_argument(
        "--parts-match",
        default="*",
        help="split only profiles whose id matches this glob (default: every profile)",
    )
    q.add_argument(
        "--parts-profiles",
        metavar="FILE",
        help="split only the profiles listed in this file, one exact id per line",
    )
    q.add_argument(
        "--resume",
        action="store_true",
        help=f"continue an interrupted {phase} in its output directory after its last saved record",
    )


def print_problems(title, problems, stream=sys.stderr):
    print(f"{title}: {len(problems)} problem(s)", file=stream)
    for problem in problems[:25]:
        print(f"  - {problem}", file=stream)
    if len(problems) > 25:
        print(f"  ... and {len(problems) - 25} more", file=stream)


def main():
    try:
        run()
    except EarlyStop as stop:
        print_problems(f"STOPPED EARLY at {stop.stage}", stop.problems)
        sys.exit(EXIT_CLAIM_FAILED)


def run():
    p = argparse.ArgumentParser(
        description="Independent multimodal communication evaluation. No universal winner certificates."
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("init")
    q.add_argument("--preset", choices=["smoke", "balanced", "research"], default="smoke")
    q.add_argument(
        "--link",
        default="generic",
        help="comma-separated link profiles: generic, cellular, wifi, iot",
    )
    q.add_argument("--output", required=True)
    q = sub.add_parser("demo-data")
    q.add_argument("--output", required=True)
    q = sub.add_parser("fetch")
    q.add_argument("recipe", choices=RECIPES)
    q.add_argument("--output", required=True)
    q.add_argument("--limit", type=int, default=400)
    q.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="coco only: shrink each photograph by this factor, keeping its aspect ratio",
    )
    q.add_argument(
        "--period",
        metavar="FIRST:LAST",
        help="ghcnd only: the days to draw from, YYYY-MM-DD:YYYY-MM-DD (default 2000-01-01:2024-12-31)",
    )
    q.add_argument(
        "--expect",
        metavar="PROVENANCE",
        help="an earlier provenance.json: stop unless every file and the manifest match it",
    )
    q = sub.add_parser("split")
    q.add_argument("manifest")
    q.add_argument("--output", required=True)
    q.add_argument("--seed", type=int, default=739)
    q.add_argument("--strategy", choices=["group-random", "chronological"], default="group-random")
    q.add_argument(
        "--fractions",
        default="0.5,0.15,0.15,0.2",
        help="train,calibration,development,final shares of independent groups",
    )
    q.add_argument(
        "--used-groups",
        help="file of group names (one per line) that must never enter the final split",
    )
    q.add_argument(
        "--one-per-group",
        action="store_true",
        help="keep one seeded record per group in calibration, development and final",
    )
    q = sub.add_parser("audit")
    q.add_argument("--train", required=True)
    q.add_argument("--calibration", required=True)
    q.add_argument("--final", required=True)
    q = sub.add_parser("merge")
    q.add_argument("manifests", nargs="+")
    q.add_argument("--output", required=True)
    q = sub.add_parser("doctor")
    q.add_argument("--output", required=True)
    for cmd in ("develop", "calibrate"):
        q = sub.add_parser(cmd)
        q.add_argument("--config", required=True)
        q.add_argument("--train", required=True)
        q.add_argument("--data", required=True)
        q.add_argument(
            "--track",
            choices=["structured", "text", "image", "audio", "mixed"],
            required=True,
        )
        q.add_argument("--output", required=True)
        q.add_argument("--fail-fast", action="store_true", help=FAIL_FAST)
        q.add_argument(
            "--shard",
            type=shard_arg,
            help="INDEX/COUNT: run one part of a split run; join them all with --merge",
        )
        add_split_options(q, cmd)
        q.add_argument(
            "--merge",
            nargs="+",
            metavar="SHARD_DIR",
            help="instead of running, verify and join the output directories of every shard",
        )
    q = sub.add_parser("seal")
    q.add_argument("--selection", required=True)
    q.add_argument("--final", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--fail-fast", action="store_true", help=FAIL_FAST)
    q = sub.add_parser("test")
    q.add_argument("--plan", required=True)
    q.add_argument("--output", required=True)
    q.add_argument(
        "--shard", type=shard_arg, help="INDEX/COUNT: run one part of a split final test"
    )
    q.add_argument("--fail-fast", action="store_true", help=FAIL_FAST)
    add_split_options(q, "final test")
    q = sub.add_parser(
        "check", help="judge the comparisons finished so far in running or finished shards"
    )
    q.add_argument("runs", nargs="+", help="output directories of the runs or shards")
    q.add_argument("--plan", required=True)
    q = sub.add_parser("merge-shards")
    q.add_argument("shards", nargs="+", help="output directories of every shard")
    q.add_argument("--plan", required=True)
    q.add_argument("--output", required=True)
    q = sub.add_parser("report")
    q.add_argument("run")
    q.add_argument("--plan")
    q.add_argument("--doctor")
    q.add_argument(
        "--attestation", help="JSON file of independent review evidence supplied after sealing"
    )
    q = sub.add_parser("shortlist")
    q.add_argument("--selection", required=True)
    q.add_argument("--output", required=True)
    q = sub.add_parser("power")
    q.add_argument("--config", required=True)
    q.add_argument(
        "--track", choices=["structured", "text", "image", "audio", "mixed"], required=True
    )
    q.add_argument("--final", help="final manifest whose independent groups are counted")
    q = sub.add_parser("sample-size")
    q.add_argument("--max-failure", type=float, required=True)
    q.add_argument("--alpha", type=float, default=0.05)
    q.add_argument("--comparisons", type=int, default=1)
    a = p.parse_args()
    if a.cmd == "init":
        from .presets import make

        dest = Path(a.output)
        if dest.exists():
            raise FileExistsError(dest)
        write_json(dest, make(a.preset, tuple(a.link.split(","))))
        print(dest)
    elif a.cmd == "demo-data":
        from .data import demo

        print(demo(a.output))
    elif a.cmd == "fetch":
        from .data import fetch

        print(fetch(a.recipe, a.output, a.limit, a.scale, a.expect, a.period))
    elif a.cmd == "split":
        from .data import split_manifest

        fractions = tuple(float(x) for x in a.fractions.split(","))
        paths = split_manifest(
            a.manifest, a.output, a.seed, a.strategy, fractions, a.used_groups, a.one_per_group
        )
        print(json.dumps(paths, indent=2))
    elif a.cmd == "audit":
        from .data import audit

        print(
            json.dumps(
                audit({"train": a.train, "calibration": a.calibration, "final": a.final}),
                indent=2,
            )
        )
    elif a.cmd == "merge":
        from .data import read_manifest

        rows = []
        for path in a.manifests:
            path = Path(path).resolve()
            for r in read_manifest(path, load=False):
                r.pop("contenthash", None)
                if "path" in r:
                    r["path"] = str((path.parent / r["path"]).resolve())
                rows.append(r)
        from .core import canonical

        dst = Path(a.output)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"".join(canonical(r) + b"\n" for r in rows))
        print(dst)
    elif a.cmd == "doctor":
        from .qualification import doctor

        print(json.dumps(doctor(a.output), indent=2))
    elif a.cmd in ("develop", "calibrate"):
        from .data import audit
        from .gate import pending_evidence, preflight
        from .protocol import validate
        from .runner import calibrate, develop

        config = validate(load_json(a.config))
        blocking = preflight(config, a.track)
        if blocking:
            print_problems("No status can be established until the protocol fixes", blocking)
        evidence = pending_evidence(config)
        if evidence:
            print_problems(
                "Evidence still missing for an established status; supply it in the protocol "
                "or later with report --attestation (this does not stop --fail-fast)",
                evidence,
            )
        if a.merge and (
            a.shard or a.resume or a.parts != 1 or a.parts_match != "*" or a.parts_profiles
        ):
            raise SystemExit("--merge takes its split from the shards; give no other split option")
        split = {"shard": a.shard, "split": split_of(a), "resume": a.resume, "merge": a.merge}
        if a.cmd == "calibrate":
            lock = calibrate(a.config, a.train, a.data, a.output, a.track, a.fail_fast, **split)
            problems = None if lock is None else lock["precheck"]["problems"]
        else:
            audit({"train": a.train, "development": a.data})
            problems = develop(config, a.train, a.data, a.output, a.track, a.fail_fast, **split)
        if a.shard:
            print(
                f"shard {a.shard[0]}/{a.shard[1]} done; once every shard has finished, run "
                f"{a.cmd} with the same --config, --train, --data and --track and "
                "--merge DIR... (with --fail-fast, the merge applies the early checks)"
            )
            return
        from .report import report

        report(a.output, config=config)
        if problems:
            print_problems("A final run that looks like this would fail", problems)
    elif a.cmd == "seal":
        from .runner import seal

        path = seal(a.selection, a.final, a.output, a.fail_fast)
        print(path)
        plan = load_json(path)
        if plan["warnings"]:
            print_problems(
                "WARNING: this plan will probably not establish its claim", plan["warnings"]
            )
        if plan.get("pending_evidence"):
            print_problems(
                "Evidence to supply later with report --attestation", plan["pending_evidence"]
            )
    elif a.cmd == "power":
        from .data import read_manifest
        from .protocol import validate
        from .statistics import power

        groups = None
        if a.final:
            groups = {}
            for r in read_manifest(a.final, load=False, verify=False):
                groups.setdefault(r["modality"], set()).add(r["group"])
            groups = {m: len(g) for m, g in groups.items()}
        print(json.dumps(power(validate(load_json(a.config)), a.track, groups), indent=2))
    elif a.cmd == "test":
        from .runner import test

        split = {"split": split_of(a), "resume": a.resume}
        if a.shard:
            test(a.plan, a.output, a.shard, a.fail_fast, **split)
            index, count = a.shard
            print(f"shard {index}/{count} done; run merge-shards once every shard has finished")
        else:
            test(a.plan, a.output, fail_fast=a.fail_fast, **split)
            from .report import report

            report(a.output, a.plan)
    elif a.cmd == "check":
        from .runner import check_runs

        result = check_runs(a.plan, a.runs)
        print(json.dumps({k: v for k, v in result.items() if k != "problems"}, indent=2))
        if result["problems"]:
            print_problems("The primary claim already cannot hold", result["problems"])
            sys.exit(EXIT_CLAIM_FAILED)
    elif a.cmd == "merge-shards":
        from .report import report
        from .runner import merge_shards

        merge_shards(a.plan, a.shards, a.output)
        report(a.output, a.plan)
    elif a.cmd == "report":
        from .report import report

        _, claims = report(a.run, a.plan, a.doctor, attestation_path=a.attestation)
        print(json.dumps(claims, indent=2) if claims else "Development results only")
    elif a.cmd == "shortlist":
        from .core import digest
        from .statistics import frozen_profiles

        lock = load_json(a.selection)
        cfg = lock["config"]
        selected = frozen_profiles(lock)
        cfg["profiles"] = [
            p for p in cfg["profiles"] if p["id"] in selected or p["role"] == "control"
        ]
        cfg["parent_calibration_sha256"] = digest(lock)
        if Path(a.output).exists():
            raise FileExistsError(a.output)
        write_json(a.output, cfg)
        print(
            f"Kept {len(cfg['profiles'])} frozen frontier profiles. This is a development shortlist, not a new final holdout."
        )
    elif a.cmd == "sample-size":
        from .metrics import zero_failure_required

        if a.comparisons < 1:
            raise ValueError("comparisons must be >=1")
        print(
            json.dumps(
                {
                    "independent_zero_failure_trials_required": zero_failure_required(
                        a.max_failure, a.alpha / a.comparisons
                    ),
                    "assumptions": "Independent Bernoulli trials, fixed preregistered sample size, one-sided exact bound, Bonferroni correction. Correlated replays do not count as new independent groups.",
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
