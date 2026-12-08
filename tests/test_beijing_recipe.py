"""Beijing air-quality recipe on a tiny local archive, and configurable split fractions."""

import io
import json
import zipfile

import pytest

from sembench import data

HEADER = '"No","year","month","day","hour","PM2.5","PM10","SO2","NO2","CO","O3","TEMP","PRES","DEWP","RAIN","wd","WSPM","station"\n'


def station_csv(station, days):
    lines = [HEADER]
    for d in days:
        for hour in range(24):
            pm = "NA" if hour == 5 else str(hour)
            lines.append(
                f'1,2013,3,{d},{hour},{pm},4,4,7,300,77,-0.7,1023,-18.8,0,"NNW",4.4,"{station}"\n'
            )
    return "".join(lines)


def test_beijing_recipe_groups_by_calendar_day(tmp_path):
    out = tmp_path / "beijing"
    out.mkdir()
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        for station in ("Aotizhongxin", "Changping"):
            z.writestr(
                f"PRSA_Data_20130301-20170228/PRSA_Data_{station}_20130301-20170228.csv",
                station_csv(station, (1, 2, 3)),
            )
    with zipfile.ZipFile(out / "beijing.zip", "w") as z:
        z.writestr("PRSA2017_Data_20130301-20170228.zip", inner.getvalue())
        z.writestr("data.csv", "unrelated")
    manifest = data.fetch("beijing", out, limit=10)
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    # One reading per day, whichever station: stations share a day's weather.
    assert [r["group"] for r in rows] == [f"beijing-day-2013-03-0{d}" for d in (1, 2, 3)]
    for r in rows:
        v = r["value"]
        assert v["station"] in ("Aotizhongxin", "Changping")
        assert r["timestamp"] == v["timestamp"] and r["timestamp"].startswith(r["group"][12:])
        hour = int(v["timestamp"][11:13])
        assert v["PM2.5"] == (None if hour == 5 else float(hour))
        assert v["wd"] == "NNW" and r["license"] == "CC-BY-4.0"
    # Deterministic: the same reading is chosen again.
    again = data.fetch("beijing", out, limit=10)
    assert again.read_text() == manifest.read_text()


def test_split_fractions(tmp_path):
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"s{i}",
                    "modality": "structured",
                    "group": f"g{i:03d}",
                    "value": {"i": i},
                    "timestamp": f"2020-01-01T00:{i // 60:02d}:{i % 60:02d}",
                }
            )
            + "\n"
            for i in range(100)
        )
    )
    paths = data.split_manifest(
        manifest, tmp_path / "s", strategy="chronological", fractions=(0.25, 0.2, 0.15, 0.4)
    )
    sizes = {k: len(open(p).read().splitlines()) for k, p in paths.items()}
    assert sizes == {"train": 25, "calibration": 20, "development": 15, "final": 40}
    final = [json.loads(line)["value"]["i"] for line in open(paths["final"])]
    assert min(final) == 60
    default = data.split_manifest(manifest, tmp_path / "d", strategy="chronological")
    assert len(open(default["final"]).read().splitlines()) == 20
    with pytest.raises(ValueError):
        data.split_manifest(manifest, tmp_path / "x", fractions=(0.5, 0.5, 0.1, 0.1))
