"""GHCN-Daily recipe on a tiny local copy: cells, hashed station-days, quality flags, pinning."""

import datetime
import gzip
import json

import pytest

from sembench import data

# station, latitude, longitude, elements with (first year, last year)
STATIONS = [
    (
        "AAA00000001",
        40.5,
        -74.5,
        {"TMAX": (1990, 2024), "TMIN": (1990, 2024), "PRCP": (1990, 2024)},
    ),
    (
        "AAA00000002",
        40.2,
        -74.9,
        {"TMAX": (1990, 2024), "TMIN": (1990, 2024), "PRCP": (1990, 2024)},
    ),
    (
        "BBB00000001",
        40.5,
        -72.5,
        {"TMAX": (2000, 2024), "TMIN": (2000, 2024), "PRCP": (2000, 2024)},
    ),
    ("CCC00000001", 10.5, 20.5, {"TMAX": (2000, 2024), "TMIN": (2000, 2024), "PRCP": (2000, 2024)}),
    # Across the antimeridian: neighbours of each other.
    (
        "DDD00000001",
        -30.5,
        179.5,
        {"TMAX": (2000, 2024), "TMIN": (2000, 2024), "PRCP": (2000, 2024)},
    ),
    (
        "EEE00000001",
        -30.5,
        -179.5,
        {"TMAX": (2000, 2024), "TMIN": (2000, 2024), "PRCP": (2000, 2024)},
    ),
    # Inventory says it reported, but its file has nothing inside the period.
    (
        "FFF00000001",
        -60.5,
        60.5,
        {"TMAX": (1995, 2003), "TMIN": (1995, 2003), "PRCP": (1995, 2003)},
    ),
    # Not eligible: no precipitation, or only before the period.
    # Reports every day, but every required value failed a quality check or is missing.
    (
        "III00000001",
        -45.5,
        100.5,
        {"TMAX": (2000, 2024), "TMIN": (2000, 2024), "PRCP": (2000, 2024)},
    ),
    ("GGG00000001", 0.5, 0.5, {"TMAX": (2000, 2024), "TMIN": (2000, 2024)}),
    ("HHH00000001", 5.5, 5.5, {"TMAX": (1950, 1990), "TMIN": (1950, 1990), "PRCP": (1950, 1990)}),
]


def station_file(path, station, empty=False, unusable=False):
    lines = []
    day = datetime.date(1999, 12, 25)
    while day <= datetime.date(2025, 1, 5):
        d = day.strftime("%Y%m%d")
        if empty:
            if day.year == 1999:
                lines.append(f"{station},{d},TMAX,100,,,S,")
        elif unusable:
            lines.append(f"{station},{d},TMAX,300,,X,S,")
            lines.append(f"{station},{d},PRCP,-9999,,,S,")
            lines.append(f"{station},{d},SNWD,10,,,S,")
        else:
            lines.append(f"{station},{d},TMAX,{day.timetuple().tm_yday},,,S,")
            # Failed a quality check: null, whatever the value.
            lines.append(f"{station},{d},TMIN,-55,,I,S,")
            # Trace precipitation is reported as 0 with measurement flag T.
            lines.append(f"{station},{d},PRCP,{-9999 if day.day == 1 else 0},T,,S,0700")
            lines.append(f"{station},{d},WT01,1,,,S,")
        day += datetime.timedelta(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        f.write("\n".join(lines) + "\n")


def local_copy(out):
    inventory = []
    for station, lat, lon, elements in STATIONS:
        for element, (a, b) in elements.items():
            inventory.append(f"{station} {lat:8.4f} {lon:9.4f} {element} {a} {b}")
        station_file(
            out / "by_station" / f"{station}.csv.gz",
            station,
            empty=station == "FFF00000001",
            unusable=station == "III00000001",
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "ghcnd-inventory.txt").write_text("\n".join(inventory) + "\n")


def manifest_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_ghcnd_takes_one_hashed_station_day_per_cell(tmp_path, monkeypatch):
    out = tmp_path / "ghcnd"
    local_copy(out)
    monkeypatch.setattr(data, "GHCND_NEIGHBOUR_DAYS", 0)
    manifest = data.fetch("ghcnd", out, limit=100)
    rows = manifest_rows(manifest)
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["eligible_cells"] == 7 and provenance["cells_without_data"] == 2
    groups = sorted(r["group"] for r in rows)
    assert groups == [
        "ghcnd-cell+10+20",
        "ghcnd-cell+40-73",
        "ghcnd-cell+40-75",
        "ghcnd-cell-31+179",
        "ghcnd-cell-31-180",
    ]
    for r in rows:
        v = r["value"]
        assert set(v) == {"station", "date", *data.GHCND_ELEMENTS}
        day = datetime.date.fromisoformat(v["date"])
        assert data.GHCND_FIRST <= day <= data.GHCND_LAST
        assert v["TMAX"] == day.timetuple().tm_yday
        assert v["TMIN"] is None and v["TAVG"] is None and v["SNOW"] is None
        assert v["PRCP"] == (None if day.day == 1 else 0)
        assert r["id"] == f"ghcnd-{v['station']}-{v['date']}" and r["license"].startswith("CC0")
    assert next(r for r in rows if r["group"] == "ghcnd-cell+40-75")["value"]["station"] in (
        "AAA00000001",
        "AAA00000002",
    )
    # Deterministic, and a limited fetch is the start of the same hashed order.
    assert data.fetch("ghcnd", out, limit=100).read_text() == manifest.read_text()
    local_copy(tmp_path / "copy")
    first = manifest_rows(data.fetch("ghcnd", tmp_path / "copy", limit=2))
    assert len(first) <= 2 and all(r in rows for r in first)


@pytest.mark.parametrize("km, both_40s", [(150, True), (1000, False)])
def test_ghcnd_keeps_nearby_cells_apart_in_time(tmp_path, monkeypatch, km, both_40s):
    out = tmp_path / "ghcnd"
    local_copy(out)
    # Every pair within the distance conflicts, so one of it is dropped, across 180 degrees
    # too. The +40 cells are 169 km apart, the -31 cells 96 km, the rest thousands of km.
    monkeypatch.setattr(data, "GHCND_NEIGHBOUR_DAYS", 10**6)
    monkeypatch.setattr(data, "GHCND_SEPARATION_KM", km)
    rows = manifest_rows(data.fetch("ghcnd", out, limit=100))
    groups = {r["group"] for r in rows}
    assert len(groups & {"ghcnd-cell+40-75", "ghcnd-cell+40-73"}) == (2 if both_40s else 1)
    assert len(groups & {"ghcnd-cell-31+179", "ghcnd-cell-31-180"}) == 1
    assert "ghcnd-cell+10+20" in groups
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["cells_dropped_near_a_neighbour"] == (1 if both_40s else 2)
    assert provenance["separation_km"] == km


def test_fetch_stops_when_files_differ_from_the_expected_fetch(tmp_path):
    out = tmp_path / "ghcnd"
    local_copy(out)
    manifest = data.fetch("ghcnd", out, limit=100)
    pinned = tmp_path / "pinned.json"
    pinned.write_bytes((out / "provenance.json").read_bytes())
    original = manifest.read_bytes()
    assert data.fetch("ghcnd", out, limit=100, expect=pinned).read_bytes() == original
    # NOAA revises a value upstream.
    station = manifest_rows(manifest)[0]["value"]["station"]
    path = out / "by_station" / f"{station}.csv.gz"
    text = gzip.decompress(path.read_bytes()).decode().replace(",T,,S,0700", ",,,S,0700", 1)
    path.write_bytes(gzip.compress(text.encode()))
    manifest.write_bytes(b"left as it was")
    with pytest.raises(ValueError, match=f"by_station/{station}.csv.gz"):
        data.fetch("ghcnd", out, limit=100, expect=pinned)
    assert manifest.read_bytes() == b"left as it was"
    with pytest.raises(ValueError, match="limit"):
        data.fetch("ghcnd", out, limit=3, expect=pinned)


def test_download_retries_a_dropped_connection_but_not_a_missing_file(tmp_path, monkeypatch):
    import io
    import urllib.error

    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        if url.endswith("missing"):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if len(calls) < 3:
            raise ConnectionResetError("dropped")
        return io.BytesIO(b"payload")

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    assert data.download("https://x/ok", tmp_path / "ok").read_bytes() == b"payload"
    assert len(calls) == 3
    with pytest.raises(urllib.error.HTTPError):
        data.download("https://x/missing", tmp_path / "missing")
    assert len(calls) == 4 and not (tmp_path / "missing").exists()


def test_ghcnd_period_draws_days_only_from_it_and_keeps_the_cell_groups(tmp_path):
    out = tmp_path / "ghcnd"
    local_copy(out)
    default = {r["group"] for r in manifest_rows(data.fetch("ghcnd", out, limit=100))}
    pinned = tmp_path / "pinned.json"
    pinned.write_bytes((out / "provenance.json").read_bytes())
    other = tmp_path / "other"
    local_copy(other)
    rows = manifest_rows(data.fetch("ghcnd", other, limit=100, period="2010-01-01:2010-12-31"))
    provenance = json.loads((other / "provenance.json").read_text())
    # The station ending in 2003 is not eligible for 2010.
    assert provenance["period"] == ["2010-01-01", "2010-12-31"]
    assert provenance["eligible_cells"] == 6
    assert rows and all(r["value"]["date"].startswith("2010-") for r in rows)
    # Groups are cells, named as in any other period, so a later split can exclude them.
    assert {r["group"] for r in rows} <= default | {"ghcnd-cell-46+100"}
    with pytest.raises(ValueError, match="period"):
        data.fetch("ghcnd", other, limit=100, period="2010-01-01:2010-12-31", expect=pinned)
    with pytest.raises(ValueError, match="FIRST"):
        data.fetch("ghcnd", other, limit=100, period="2011-01-01:2010-12-31")
    with pytest.raises(ValueError, match="only to the ghcnd"):
        data.fetch("beijing", other, period="2010-01-01:2010-12-31")
