"""Prepare the explicit small real-source integration subset. Not a research suite.

The archives are cached under data/real. This downloads about 630 MB on first use.
DIV2K retains its upstream academic-research-only terms. Source media stay ignored.
"""

from pathlib import Path

from PIL import Image

from sembench.core import canonical, filehash
from sembench.data import audit, fetch, read_manifest


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "data" / "validation-real"
    out.mkdir(parents=True, exist_ok=False)
    splits = {name: [] for name in ("train", "calibration", "development", "final")}
    for recipe, limit in (("power", 400), ("sms", 400), ("speech", 64), ("div2k", 8)):
        manifest = fetch(recipe, root / "data" / "real" / recipe, limit)
        groups = set()
        selected = []
        for record in read_manifest(manifest, load=False):
            if record["group"] in groups:
                continue
            groups.add(record["group"])
            selected.append(record)
            if len(selected) == 8:
                break
        if len(selected) != 8:
            raise ValueError(f"{recipe}: need eight distinct groups")
        for i, record in enumerate(selected):
            record.pop("contenthash", None)
            if record["modality"] == "image":
                original = record["sha256"]
                asset = out / f"image-{i}.png"
                with Image.open(record["path"]) as image:
                    image.convert("RGB").resize((64, 64)).save(asset)
                record.update(
                    path=str(asset),
                    sha256=filehash(asset),
                    stratum="diagnostic-resized-DIV2K-not-full-resolution",
                    transform={
                        "op": "resize",
                        "width": 64,
                        "height": 64,
                        "reason": "integration diagnostic only",
                        "original_sha256": original,
                    },
                )
            splits[list(splits)[i % 4]].append(record)
    paths = {}
    for name, records in splits.items():
        path = out / f"{name}.jsonl"
        path.write_bytes(b"".join(canonical(record) + b"\n" for record in records))
        paths[name] = path
    audit(paths)
    print(out)


if __name__ == "__main__":
    main()
