"""Content-addressed manifests, group-disjoint splits, and explicit real-data recipes."""

import csv
import datetime
import gzip
import hashlib
import io
import json
import shutil
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

from .core import (
    MODALITIES,
    Sample,
    canonical,
    digest,
    filehash,
    seed,
    write_json,
)


def sample_from_record(r, base):
    asset = (Path(base) / r["path"]).resolve() if "path" in r else None
    if asset and filehash(asset) != r["sha256"]:
        raise ValueError(f"asset hash mismatch: {asset}")
    if r["modality"] == "image":
        value = np.asarray(Image.open(asset).convert("RGB"))
    elif r["modality"] == "audio":
        pcm, rate = sf.read(asset, dtype="int16", always_2d=True)
        if rate != r["sample_rate"]:
            raise ValueError("sample rate does not match manifest")
        value = {"pcm": pcm, "sample_rate": rate}
    else:
        value = asset.read_text() if asset else r["value"]
    return Sample(
        r["id"],
        r["modality"],
        r["group"],
        value,
        {k: v for k, v in r.items() if k not in ("value", "path")},
    )


def read_manifest(path, modalities=None, load=True, verify=True):
    p = Path(path)
    rows = []
    ids = set()
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["modality"] not in MODALITIES:
            raise ValueError("unknown modality")
        if modalities and r["modality"] not in modalities:
            continue
        if r["id"] in ids:
            raise ValueError("duplicate sample id")
        ids.add(r["id"])
        if not r.get("group"):
            raise ValueError("every record needs an independent group id")
        if load:
            rows.append(sample_from_record(r, p.parent))
            continue
        contenthash = r.get("sha256") if "path" in r else digest(r["value"])
        if verify and "path" in r:
            sample = sample_from_record(r, p.parent)
            if r["modality"] == "image":
                contenthash = digest(
                    canonical({"shape": sample.value.shape, "dtype": str(sample.value.dtype)})
                    + sample.value.tobytes()
                )
            elif r["modality"] == "audio":
                a = sample.value["pcm"]
                contenthash = digest(
                    canonical({"shape": a.shape, "rate": sample.value["sample_rate"]}) + a.tobytes()
                )
            else:
                contenthash = digest(sample.value)
        rows.append(dict(r, contenthash=contenthash))
    if not rows:
        raise ValueError(f"empty manifest: {p}")
    return rows


class PayloadView:
    """Lazy training payload sequence. Values load on demand; labels are not returned."""

    def __init__(self, records, base):
        self.records = records
        self.base = base

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return PayloadView(self.records[index], self.base)
        return sample_from_record(self.records[index], self.base).value


def audit(paths):
    seen_ids = {}
    seen_content = {}
    seen_groups = {}
    out = {}
    for split, path in paths.items():
        rows = read_manifest(path, load=False)
        out[split] = {
            "samples": len(rows),
            "groups": len({r["group"] for r in rows}),
            "sha256": filehash(path),
            "modalities": {m: sum(r["modality"] == m for r in rows) for m in MODALITIES},
        }
        for r in rows:
            for key, seen in (
                (r["id"], seen_ids),
                (r["contenthash"], seen_content),
                (r["group"], seen_groups),
            ):
                if key in seen and seen[key] != split:
                    raise ValueError(f"{split}/{seen[key]} leakage: {key}")
                seen[key] = split
    return out


SPLITS = ("train", "calibration", "development", "final")
DEFAULT_FRACTIONS = (0.5, 0.15, 0.15, 0.2)


def split_manifest(
    source,
    outdir,
    split_seed=739,
    strategy="group-random",
    fractions=DEFAULT_FRACTIONS,
    used_groups=None,
    one_per_group=False,
):
    """Group-disjoint split. Groups listed in the used_groups file (one group name per line,
    as written in the manifest) never enter the final split; they may go to the others.
    one_per_group keeps one seeded, content-independent record per group in calibration,
    development and final; training keeps every record."""
    if len(fractions) != 4 or min(fractions) <= 0 or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions: four positive values (train, calibration, development, final) summing to 1")
    source = Path(source).resolve()
    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(source, load=False)
    # Deduplicate exact content before assigning groups; no test duplication inflation.
    unique = {}
    for r in rows:
        unique.setdefault((r["modality"], r["contenthash"]), r)
    groups = {}
    for r in unique.values():
        groups.setdefault(r["group"], []).append(r)
    if strategy == "chronological":
        if any("timestamp" not in r for r in unique.values()):
            raise ValueError("chronological split requires ISO timestamp on every record")
        keys = sorted(groups, key=lambda k: min(r["timestamp"] for r in groups[k]))
    else:
        keys = sorted(groups, key=lambda k: seed(split_seed, k))
    if len(keys) < 4:
        raise ValueError("at least four independent groups are required")
    assignment = {}
    exclusion = None
    if used_groups is not None:
        listed = {
            line.strip() for line in Path(used_groups).read_text().splitlines() if line.strip()
        }
        present = listed & set(keys)
        if listed and not present:
            raise ValueError(
                "no listed used group appears in the manifest; list group names exactly as "
                "the manifest writes them (for example speaker-0a7c2a8d)"
            )
        fresh = [k for k in keys if k not in present]
        n_final = int(round(fractions[3] * len(keys)))
        if len(fresh) < n_final:
            raise ValueError(
                f"the final split needs {n_final} groups but only {len(fresh)} were never used"
            )
        # The latest fresh groups, so a chronological final still follows training.
        final_keys = set(fresh[len(fresh) - n_final :])
        rest = [k for k in keys if k not in final_keys]
        edges = np.cumsum(fractions[:3])[:-1] / sum(fractions[:3])
        for i, k in enumerate(rest):
            assignment[k] = SPLITS[int(np.searchsorted(edges, i / len(rest), side="right"))]
        assignment.update({k: "final" for k in final_keys})
        exclusion = {
            "file_sha256": filehash(used_groups),
            "listed": len(listed),
            "present_in_manifest": len(present),
            "fresh_groups": len(fresh),
        }
    else:
        edges = np.cumsum(fractions)[:-1]
        for i, k in enumerate(keys):
            assignment[k] = SPLITS[int(np.searchsorted(edges, i / len(keys), side="right"))]
            if len(keys) < 10:
                assignment[k] = SPLITS[i % 4]
    buckets = {k: [] for k in SPLITS}
    thinned = None
    if one_per_group:
        thinned = {"splits": [sp for sp in SPLITS if sp != "train"], "dropped": {}}
    for k in keys:
        sp = assignment[k]
        members = groups[k]
        if one_per_group and sp != "train":
            # Chosen by a hash of the record id only, never by its content or results.
            members = [min(members, key=lambda r: seed(split_seed, "one-per-group", r["id"]))]
            thinned["dropped"][sp] = thinned["dropped"].get(sp, 0) + len(groups[k]) - 1
        for original in members:
            r = {key: v for key, v in original.items() if key != "contenthash"}
            if "path" in r:
                r["path"] = str((source.parent / r["path"]).resolve())
            buckets[sp].append(r)
    paths = {}
    for sp, rr in buckets.items():
        p = out / f"{sp}.jsonl"
        p.write_bytes(b"".join(canonical(r) + b"\n" for r in rr))
        paths[sp] = str(p)
    report = audit(paths)
    if exclusion is not None:
        final_groups = {r["group"] for r in buckets["final"]}
        if final_groups & present:
            raise AssertionError("a used group reached the final split")
    write_json(
        out / "split_audit.json",
        {
            "seed": split_seed,
            "strategy": strategy,
            "fractions": dict(zip(SPLITS, fractions)),
            "splits": report,
            "deduplicated": len(rows) - len(unique),
            "excluded_from_final": exclusion,
            "one_per_group": thinned,
            "warning": "Local files are not a secure secret holdout. Independent final-test custody is required for external claims.",
        },
    )
    return paths


MINI_WORDS = ("down", "go", "left", "no", "right", "stop", "up", "yes")
SPEECH_COMMANDS = {
    "speech-v1": "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz",
    "speech-v2": "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
}
RECIPES = ("power", "sms", "speech", *SPEECH_COMMANDS, "div2k", "coco", "beijing", "ghcnd")

# NOAA GHCN-Daily. Every choice below was fixed from NOAA's documentation and the station
# inventory (metadata only), before any weather value was read.
GHCND_BASE = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
# The default period; `fetch --period` takes another, fixed before any value is read.
GHCND_FIRST, GHCND_LAST = datetime.date(2000, 1, 1), datetime.date(2024, 12, 31)
# A station is eligible if the inventory shows all three over part of the period.
GHCND_REQUIRED = ("TMAX", "TMIN", "PRCP")
# The fields of every record, in NOAA's units: tenths of degrees C (TMAX, TMIN, TAVG),
# tenths of mm (PRCP) and mm (SNOW, SNWD). Missing or failed-quality-check values are null.
GHCND_ELEMENTS = ("TMAX", "TMIN", "TAVG", "PRCP", "SNOW", "SNWD")
GHCND_CELL_DEGREES = 1
# Two records whose cell centres are within GHCND_SEPARATION_KM (great-circle) must be at
# least GHCND_NEIGHBOUR_DAYS apart: synoptic weather systems are about 1000 km across and
# last a few days to a week, so no two such records share one.
GHCND_SEPARATION_KM = 1000
GHCND_NEIGHBOUR_DAYS = 7
GHCND_DAY_ATTEMPTS = 100


def ghcnd_inventory(path, period=None):
    """Eligible stations per cell, with each station's span inside the period."""
    period_first, period_last = period or (GHCND_FIRST, GHCND_LAST)
    spans = defaultdict(dict)
    where = {}
    for line in Path(path).read_text().splitlines():
        if len(line) < 45:
            continue
        station, element = line[0:11], line[31:35]
        if element in GHCND_REQUIRED:
            spans[station][element] = (int(line[36:40]), int(line[41:45]))
            where[station] = (float(line[12:20]), float(line[21:30]))
    cells = defaultdict(list)
    for station, elements in spans.items():
        if len(elements) < len(GHCND_REQUIRED):
            continue
        first = max(period_first, *(datetime.date(a, 1, 1) for a, _ in elements.values()))
        last = min(period_last, *(datetime.date(b, 12, 31) for _, b in elements.values()))
        if first > last:
            continue
        lat, lon = where[station]
        cell = (
            int(np.floor(lat / GHCND_CELL_DEGREES)),
            int(np.floor(lon / GHCND_CELL_DEGREES)) % (360 // GHCND_CELL_DEGREES),
        )
        cells[cell].append((station, first, last))
    return {cell: sorted(stations) for cell, stations in cells.items()}


def ghcnd_station_days(path, first, last):
    """{date: {element: value or None}} for one by-station file, inside [first, last]."""
    days = defaultdict(dict)
    lo, hi = first.strftime("%Y%m%d"), last.strftime("%Y%m%d")
    with gzip.open(path, "rt", encoding="ascii", newline="") as f:
        for row in csv.reader(f):
            # ID, YYYYMMDD, ELEMENT, VALUE, MFLAG, QFLAG, SFLAG, OBS-TIME
            if len(row) < 6 or not lo <= row[1] <= hi or row[2] not in GHCND_ELEMENTS:
                continue
            # A blank quality flag means the value passed every NOAA check.
            days[row[1]][row[2]] = int(row[3]) if row[5] == "" and row[3] != "-9999" else None
    return days


def ghcnd_period(text):
    """'YYYY-MM-DD:YYYY-MM-DD' to two dates, inclusive."""
    try:
        first, last = (datetime.date.fromisoformat(part) for part in text.split(":"))
    except ValueError:
        raise ValueError("period: FIRST:LAST as YYYY-MM-DD:YYYY-MM-DD") from None
    if first > last:
        raise ValueError("period: FIRST must not be after LAST")
    return first, last


def ghcnd_rows(out, limit, period=None):
    period = period or (GHCND_FIRST, GHCND_LAST)
    inventory = download(GHCND_BASE + "ghcnd-inventory.txt", out / "ghcnd-inventory.txt")
    cells = ghcnd_inventory(inventory, period)
    # Cells in a hashed order; a limited fetch is a preview of the first cells in it.
    order = sorted(cells, key=lambda c: seed("ghcnd-cell-order", c))[:limit]
    chosen = {}
    for cell in order:
        stations = cells[cell]
        chosen[cell] = stations[seed("ghcnd-station", cell) % len(stations)]
    paths = {
        cell: out / "by_station" / f"{station}.csv.gz" for cell, (station, _, _) in chosen.items()
    }
    with ThreadPoolExecutor(8) as pool:
        list(
            pool.map(
                lambda cell: download(
                    GHCND_BASE + f"by_station/{chosen[cell][0]}.csv.gz", paths[cell]
                ),
                order,
            )
        )
    files = {"ghcnd-inventory.txt": filehash(inventory)}
    picked = {}
    no_data = []
    for cell in order:
        station, first, last = chosen[cell]
        files[f"by_station/{station}.csv.gz"] = filehash(paths[cell])
        days = ghcnd_station_days(paths[cell], first, last)
        span = (last - first).days + 1
        for attempt in range(GHCND_DAY_ATTEMPTS):
            # The day is hashed; only whether a required element has a usable value is
            # looked at, never the value itself.
            day = first + datetime.timedelta(seed("ghcnd-day", cell, attempt) % span)
            values = days.get(day.strftime("%Y%m%d"), {})
            if any(values.get(k) is not None for k in GHCND_REQUIRED):
                picked[cell] = (station, day, values)
                break
        else:
            no_data.append(cell)
    # In the hashed order, a cell is kept only if no kept cell within the distance is
    # within the days.
    kept = {}
    too_close = []
    where = np.zeros((0, 2))
    when = np.zeros(0, dtype=np.int64)
    for cell in order:
        if cell not in picked:
            continue
        day = picked[cell][1]
        centre = np.radians(
            [(cell[0] + 0.5) * GHCND_CELL_DEGREES, (cell[1] + 0.5) * GHCND_CELL_DEGREES]
        )
        h = (
            np.sin((where[:, 0] - centre[0]) / 2) ** 2
            + np.cos(centre[0]) * np.cos(where[:, 0]) * np.sin((where[:, 1] - centre[1]) / 2) ** 2
        )
        km = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
        if np.any((km < GHCND_SEPARATION_KM) & (np.abs(when - day.toordinal()) < GHCND_NEIGHBOUR_DAYS)):
            too_close.append(cell)
            continue
        kept[cell] = day
        where = np.vstack([where, centre])
        when = np.append(when, day.toordinal())
    rows = []
    for cell in sorted(kept, key=lambda c: seed("ghcnd-cell-order", c)):
        station, day, values = picked[cell]
        date = day.isoformat()
        lat = cell[0] * GHCND_CELL_DEGREES
        lon = cell[1] * GHCND_CELL_DEGREES
        lon = lon - 360 if lon >= 180 else lon
        value = {"station": station, "date": date}
        value.update({k: values.get(k) for k in GHCND_ELEMENTS})
        rows.append(
            {
                "id": f"ghcnd-{station}-{date}",
                "modality": "structured",
                # Weather is shared across nearby stations, so a geographic cell is one group.
                "group": f"ghcnd-cell{lat:+d}{lon:+d}",
                "value": value,
                "provenance": "real",
                "source_url": GHCND_BASE + f"by_station/{station}.csv.gz",
                "license": "CC0-1.0 (NOAA asks for attribution and no implied endorsement)",
                "attribution": "Menne et al. 2012, NOAA NCEI GHCN-Daily, doi:10.7289/V5D21VHZ",
                "stratum": "weather-station-daily-summaries",
                "timestamp": date + "T00:00:00",
            }
        )
    notes = {
        "period": [period[0].isoformat(), period[1].isoformat()],
        "cell_degrees": GHCND_CELL_DEGREES,
        "eligible_cells": len(cells),
        "cells_considered": len(order),
        "cells_without_data": len(no_data),
        "cells_dropped_near_a_neighbour": len(too_close),
        "separation_km": GHCND_SEPARATION_KM,
        "neighbour_days": GHCND_NEIGHBOUR_DAYS,
        "elements": list(GHCND_ELEMENTS),
        "files": files,
    }
    return rows, inventory, notes


def download(url, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        tmp = p.with_suffix(p.suffix + ".part")
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=90) as response, tmp.open("wb") as f:
                    shutil.copyfileobj(response, f)
                break
            except urllib.error.HTTPError as e:
                # A missing or refused file does not appear by asking again.
                if e.code < 500 or attempt == 3:
                    raise
            except OSError:
                if attempt == 3:
                    raise
            time.sleep(2 ** (attempt + 1))
        tmp.rename(p)
    return p


def fetch(recipe, outdir, limit=400, scale=1.0, expect=None, period=None):
    """Fetch real public observations. Imported assets remain outside source control.

    scale (coco only) shrinks each photograph by one factor, keeping its aspect ratio, and
    stores it losslessly as PNG; every record names the transformation and source hash.
    expect is an earlier provenance.json: every downloaded file and the manifest must have
    the hashes it recorded, or nothing is written. Upstream files can change after a fetch.
    period (ghcnd only) is 'YYYY-MM-DD:YYYY-MM-DD', inclusive; the default is 2000 to 2024."""
    if period is not None and recipe != "ghcnd":
        raise ValueError("period applies only to the ghcnd recipe")
    period = ghcnd_period(period) if period is not None else None
    if scale != 1.0 and recipe != "coco":
        raise ValueError("scale applies only to the coco recipe")
    if not 0 < scale <= 1:
        raise ValueError("scale must be in (0, 1]")
    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    extra_archives = {}
    details = {}
    if recipe == "power":
        url = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
        archive = download(url, out / "power.zip")
        with zipfile.ZipFile(archive) as z:
            text = io.TextIOWrapper(z.open("household_power_consumption.txt"), encoding="utf8")
            # Take deterministic observations from throughout the chronological record.
            for i, r in enumerate(csv.DictReader(text, delimiter=";")):
                if i % 1000:
                    continue
                value = {"timestamp": r["Date"] + " " + r["Time"]}
                for k, v in r.items():
                    if k not in ("Date", "Time"):
                        value[k] = None if v in ("?", "") else float(v)
                rows.append(
                    {
                        "id": f"power-{i}",
                        "modality": "structured",
                        "group": "power-day-" + r["Date"],
                        "value": value,
                        "provenance": "real",
                        "source_url": url,
                        "license": "CC-BY-4.0",
                        "stratum": "household-power",
                        "timestamp": __import__("datetime")
                        .datetime.strptime(r["Date"] + " " + r["Time"], "%d/%m/%Y %H:%M:%S")
                        .isoformat(),
                    }
                )
                if len(rows) >= limit:
                    break
    elif recipe == "sms":
        url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
        archive = download(url, out / "sms.zip")
        with zipfile.ZipFile(archive) as z:
            for i, line in enumerate(z.read("SMSSpamCollection").decode("utf8").splitlines()):
                label, text = line.split("\t", 1)
                rows.append(
                    {
                        "id": f"sms-{i}",
                        "modality": "text",
                        "group": "sms-content-" + digest(text),
                        "value": text,
                        "label": label,
                        "provenance": "real",
                        "source_url": url,
                        "license": "CC-BY-4.0",
                        "stratum": "sms",
                    }
                )
                if len(rows) >= limit:
                    break
    elif recipe == "speech":
        url = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"
        archive = download(url, out / "speech.zip")
        with zipfile.ZipFile(archive) as z:
            members = sorted(
                n for n in z.namelist() if n.endswith(".wav") and not n.startswith("__MACOSX")
            )
            # Sample across commands; speaker grouping prevents speaker leakage.
            rng = np.random.default_rng(1823)
            members = [members[i] for i in rng.permutation(len(members))[:limit]]
            for i, name in enumerate(members):
                # The same speaker and take number exists under several words, so the
                # word folder is kept: a bare file name would overwrite another word's clip.
                p = out / "assets" / Path(name).parent.name / Path(name).name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.read(name))
                info = sf.info(p)
                rows.append(
                    {
                        "id": f"speech-{i}",
                        "modality": "audio",
                        "group": "speaker-" + p.stem.split("_nohash_")[0],
                        "path": str(p),
                        "sha256": filehash(p),
                        "sample_rate": info.samplerate,
                        "label": Path(name).parent.name,
                        "provenance": "real",
                        "source_url": url,
                        "license": "CC-BY",
                        "stratum": "short-spoken-commands",
                    }
                )
    elif recipe in SPEECH_COMMANDS:
        # Full Speech Commands releases, restricted to the words of mini Speech Commands.
        url = SPEECH_COMMANDS[recipe]
        archive = download(url, out / Path(url).name)
        # Two sequential passes: a .tar.gz cannot seek, so reading members out of archive
        # order would decompress from the start again for every clip.
        with tarfile.open(archive, "r:gz") as tar:
            members = {}
            for m in tar.getmembers():
                parts = Path(m.name).parts
                parts = parts[1:] if parts and parts[0] == "." else parts
                if m.isfile() and len(parts) == 2 and parts[0] in MINI_WORDS:
                    if parts[1].endswith(".wav"):
                        members["/".join(parts)] = m.name
        names = sorted(members)
        rng = np.random.default_rng(1823)
        names = sorted(names[i] for i in rng.permutation(len(names))[:limit])
        wanted = {members[name]: name for name in names}
        with tarfile.open(archive, "r|gz") as tar:
            for m in tar:
                if m.name in wanted and m.isfile():
                    word, filename = wanted.pop(m.name).split("/")
                    # Read bytes only: nothing is extracted by the archive's own paths.
                    p = out / "assets" / word / filename
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(tar.extractfile(m).read())
        if wanted:
            raise ValueError(f"{len(wanted)} archive members could not be read")
        for name in names:
            word, filename = name.split("/")
            p = out / "assets" / word / filename
            info = sf.info(p)
            rows.append(
                {
                    "id": f"{recipe}-{word}-{Path(filename).stem}",
                    "modality": "audio",
                    "group": "speaker-" + Path(filename).stem.split("_nohash_")[0],
                    "path": str(p),
                    "sha256": filehash(p),
                    "sample_rate": info.samplerate,
                    "label": word,
                    "provenance": "real",
                    "source_url": url,
                    "license": "CC-BY-4.0",
                    "stratum": "short-spoken-commands",
                }
            )
    elif recipe == "div2k":
        url = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
        archive = download(url, out / "div2k.zip")
        with zipfile.ZipFile(archive) as z:
            for i, name in enumerate(sorted(n for n in z.namelist() if n.endswith(".png"))[:limit]):
                p = out / "assets" / Path(name).name
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(z.read(name))
                rows.append(
                    {
                        "id": f"div2k-{p.stem}",
                        "modality": "image",
                        "group": f"div2k-photo-{p.stem}",
                        "path": str(p),
                        "sha256": filehash(p),
                        "provenance": "real",
                        "source_url": url,
                        "license": "academic-research-only; see upstream DIV2K terms",
                        "stratum": "high-resolution-natural-images",
                    }
                )
    elif recipe == "coco":
        # 5000 independent everyday photographs, about 640x480, already JPEG-compressed
        # upstream. Annotations give per-image licenses, object labels and captions.
        url = "http://images.cocodataset.org/zips/val2017.zip"
        notes_url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
        archive = download(url, out / "coco-val2017.zip")
        notes = download(notes_url, out / "coco-annotations2017.zip")
        extra_archives[notes_url] = filehash(notes)
        with zipfile.ZipFile(notes) as z:
            instances = json.loads(z.read("annotations/instances_val2017.json"))
            captions = json.loads(z.read("annotations/captions_val2017.json"))
        licenses = {item["id"]: item for item in instances["licenses"]}
        categories = {item["id"]: item["name"] for item in instances["categories"]}
        labels, texts = defaultdict(set), defaultdict(list)
        for item in instances["annotations"]:
            labels[item["image_id"]].add(categories[item["category_id"]])
        for item in captions["annotations"]:
            texts[item["image_id"]].append(item["caption"].strip())
        images = {item["file_name"]: item for item in instances["images"]}
        with zipfile.ZipFile(archive) as z:
            for name in sorted(n for n in z.namelist() if n.endswith(".jpg"))[:limit]:
                info = images[Path(name).name]
                p = out / "assets" / Path(name).name
                p.parent.mkdir(exist_ok=True)
                original = z.read(name)
                extra = {}
                if scale == 1.0:
                    p.write_bytes(original)
                else:
                    image = Image.open(io.BytesIO(original)).convert("RGB")
                    size = tuple(max(1, round(side * scale)) for side in image.size)
                    p = p.with_suffix(".png")
                    image.resize(size, Image.LANCZOS).save(p, format="PNG")
                    extra = {
                        "transformation": f"scaled by {scale:g} to {size[0]}x{size[1]} "
                        "(Lanczos, aspect ratio kept), stored as PNG, from COCO val2017 JPEG",
                        "source_sha256": hashlib.sha256(original).hexdigest(),
                    }
                rows.append(
                    {
                        **extra,
                        "id": f"coco-{info['id']}",
                        "modality": "image",
                        "group": f"coco-image-{info['id']}",
                        "path": str(p),
                        "sha256": filehash(p),
                        "provenance": "real",
                        "source_url": url,
                        "license": licenses[info["license"]]["name"],
                        "license_url": licenses[info["license"]]["url"],
                        "attribution_url": info.get("flickr_url"),
                        "labels": sorted(labels[info["id"]]),
                        "captions": texts[info["id"]],
                        "stratum": "everyday-scene-photographs",
                    }
                )
    elif recipe == "beijing":
        url = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
        archive = download(url, out / "beijing.zip")
        with zipfile.ZipFile(archive) as outer:
            inner = next(n for n in outer.namelist() if n.startswith("PRSA") and n.endswith(".zip"))
            with zipfile.ZipFile(io.BytesIO(outer.read(inner))) as z:
                files = sorted(n for n in z.namelist() if n.endswith(".csv"))
                stations = [n.rsplit("/", 1)[-1].split("_")[2] for n in files]
                readings = {}
                for name, station in zip(files, stations):
                    text = io.TextIOWrapper(z.open(name), encoding="utf8")
                    for r in csv.DictReader(text):
                        date = f"{int(r['year']):04d}-{int(r['month']):02d}-{int(r['day']):02d}"
                        # One reading per day: station and hour from a content-independent hash.
                        h = seed("beijing-reading", date)
                        if station == stations[h % len(stations)] and int(r["hour"]) == (
                            h // len(stations)
                        ) % 24:
                            readings[date] = r
        for date in sorted(readings)[:limit]:
            r = readings[date]
            timestamp = f"{date}T{int(r['hour']):02d}:00:00"
            value = {"station": r["station"], "timestamp": timestamp}
            for k in ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN"):
                value[k] = None if r[k] == "NA" else float(r[k])
            value["wd"] = None if r["wd"] == "NA" else r["wd"]
            value["WSPM"] = None if r["WSPM"] == "NA" else float(r["WSPM"])
            rows.append(
                {
                    "id": f"beijing-{date}",
                    "modality": "structured",
                    # The 12 stations share one city's weather and pollution episodes, so
                    # station-days are not independent: one calendar day is one group.
                    "group": "beijing-day-" + date,
                    "value": value,
                    "provenance": "real",
                    "source_url": url,
                    "license": "CC-BY-4.0",
                    "attribution": "Zhang et al. 2017, UCI Beijing Multi-Site Air Quality",
                    "stratum": "urban-air-quality-telemetry",
                    "timestamp": timestamp,
                }
            )
    elif recipe == "ghcnd":
        rows, archive, details = ghcnd_rows(out, limit, period)
        url = GHCND_BASE
    else:
        raise ValueError(f"recipes: {', '.join(RECIPES)}")
    body = b"".join(canonical(r) + b"\n" for r in rows)
    provenance = {
        "recipe": recipe,
        "archive_sha256": filehash(archive),
        "url": url,
        "additional_archive_sha256": extra_archives,
        "scale": scale,
        "limit": limit,
        "samples": len(rows),
        "manifest_sha256": hashlib.sha256(body).hexdigest(),
        **details,
        "note": "These public data represent specific populations, not every deployment. No transformation is hidden.",
    }
    if expect is not None:
        check_expected(provenance, json.loads(Path(expect).read_text()))
    manifest = out / "manifest.jsonl"
    manifest.write_bytes(body)
    write_json(out / "provenance.json", provenance)
    return manifest


def check_expected(provenance, expected):
    """Stop if the data differ from an earlier fetch, naming every difference."""
    if expected.get("recipe") != provenance["recipe"]:
        raise ValueError(f"the expected provenance is for recipe {expected.get('recipe')}")
    problems = []
    for key in (
        "period",
        "archive_sha256",
        "additional_archive_sha256",
        "manifest_sha256",
        "samples",
        "limit",
    ):
        if key in expected and expected[key] != provenance[key]:
            problems.append(f"{key}: expected {expected[key]}, got {provenance[key]}")
    for name in sorted(set(expected.get("files", {})) | set(provenance.get("files", {}))):
        old, new = expected.get("files", {}).get(name), provenance.get("files", {}).get(name)
        if old != new:
            problems.append(f"{name}: expected {old or 'absent'}, got {new or 'absent'}")
    if problems:
        shown = "; ".join(problems[:20]) + (f"; and {len(problems) - 20} more" if len(problems) > 20 else "")
        raise ValueError(f"the data differ from the expected fetch, nothing written: {shown}")


def demo(outdir):
    """Small deterministic diagnostics. Synthetic status prevents publication claims."""
    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(874)
    for i in range(48):
        group = f"demo-independent-{i}"
        rows.append(
            {
                "id": f"s-{i}",
                "group": group + "s",
                "modality": "structured",
                "value": {
                    "id": i,
                    "temperature": float(i) / 3,
                    "name": "測定-" + str(i),
                    "empty": [],
                    "ok": bool(i % 2),
                },
                "provenance": "synthetic",
                "stratum": "diagnostic",
            }
        )
        rows.append(
            {
                "id": f"t-{i}",
                "group": group + "t",
                "modality": "text",
                "value": f"Device {i} did not report 23.5 °C. café. 測定.",
                "provenance": "synthetic",
                "stratum": "diagnostic",
            }
        )
        a = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        p = out / f"image-{i}.png"
        Image.fromarray(a).save(p)
        rows.append(
            {
                "id": f"i-{i}",
                "group": group + "i",
                "modality": "image",
                "path": str(p),
                "sha256": filehash(p),
                "provenance": "synthetic",
                "stratum": "diagnostic",
            }
        )
        x = (np.sin(np.arange(800) / 16000 * 2 * np.pi * (200 + i)) * 20000).astype(np.int16)
        p = out / f"audio-{i}.wav"
        sf.write(p, x, 16000, subtype="PCM_16")
        rows.append(
            {
                "id": f"a-{i}",
                "group": group + "a",
                "modality": "audio",
                "path": str(p),
                "sha256": filehash(p),
                "sample_rate": 16000,
                "provenance": "synthetic",
                "stratum": "diagnostic",
            }
        )
    p = out / "manifest.jsonl"
    p.write_bytes(b"".join(canonical(r) + b"\n" for r in rows))
    return p
