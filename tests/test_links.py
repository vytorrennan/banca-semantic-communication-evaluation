"""Selectable physical links: fading, OFDM multipath, pilots and accounting."""

import numpy as np
import pytest

from sembench.channel import Channel
from sembench.core import TxBlock
from sembench.links import LINKS, Fading, resolve
from sembench.presets import make
from sembench.protocol import validate
from sembench.report import ladders


def send(link, block, seed=0, **extra):
    return Channel({"id": "x", "link": link, **extra}, np.random.default_rng(seed)).transmit(block)


def test_profiles_resolve_and_explicit_fields_win():
    c = resolve({"id": "x", "link": "cellular", "speed_mps": 33.3})
    assert c["name"] == "ofdm" and c["speed_mps"] == 33.3 and c["tdl_model"] == "C"
    with pytest.raises(ValueError):
        resolve({"id": "x", "link": "satellite"})


def test_fading_has_unit_power_and_is_continuous_in_time():
    powers = [
        abs(Fading(np.random.default_rng(s), [1.0], 0.0).gains([0.0])[0, 0]) ** 2
        for s in range(3000)
    ]
    assert np.mean(powers) == pytest.approx(1, abs=0.06)
    f = Fading(np.random.default_rng(1), [1.0], doppler_hz=1.0)
    g = f.gains([0.0, 1e-4, 1.0])[0]
    assert abs(g[1] - g[0]) < 0.01 < abs(g[2] - g[0])


@pytest.mark.parametrize("link", sorted(LINKS))
@pytest.mark.parametrize("m", [1, 2, 4])
def test_links_charge_pilots_and_respect_energy_cap(link, m):
    bits = np.random.default_rng(3).integers(0, 2, 960).astype(np.uint8)
    obs, cost = send(link, TxBlock(bits, "bits", m), esn0_db=40)
    assert len(obs.values) == len(bits)
    # Pilots (and OFDM cyclic prefix) cost extra uses beyond the data symbols.
    assert cost["uses"] > 2 * len(bits) / max(m, 2)
    assert cost["cap_energy"] <= cost["uses"] + 1e-6
    assert np.mean((obs.values > 0) != bits) < 0.01


def test_ofdm_grid_accounting():
    c = LINKS["cellular"]
    data_per_row = c["fft_size"]
    bits = np.zeros(2 * data_per_row * 10, np.uint8)  # QPSK symbols for about 10 rows
    _, cost = send("cellular", TxBlock(bits, "bits", 2))
    rows = round(cost["uses"] / (2 * c["fft_size"] * (1 + c["cp_ratio"])))
    assert cost["uses"] == pytest.approx(2 * rows * c["fft_size"] * (1 + c["cp_ratio"]))
    assert rows >= 11  # the pilot rows need room too


def test_complex_blocks_get_estimates_and_real_blocks_are_rejected():
    x = np.full(200, 1 + 1j)
    obs, _ = send("cellular", TxBlock(x, "complex"), esn0_db=40)
    assert obs.kind == "complex" and np.shape(obs.csi) == x.shape
    assert np.median(np.abs(obs.values / obs.csi - x)) < 0.05
    with pytest.raises(ValueError):
        send("wifi", TxBlock(np.ones(4), "real"))


def test_bpsk_on_a_complex_link_costs_about_one_use_per_bit():
    bits = np.zeros(2000, np.uint8)
    _, bpsk = send("iot", TxBlock(bits, "bits", 1))
    _, qpsk = send("iot", TxBlock(bits, "bits", 2))
    assert bpsk["uses"] == qpsk["uses"]
    assert bpsk["uses"] / len(bits) == pytest.approx(1, rel=0.1)


@pytest.mark.parametrize("preset", ["smoke", "research"])
def test_link_presets_validate_and_form_ladders(preset):
    cfg = make(preset, ("generic", "cellular", "wifi", "iot"))
    validate(cfg)
    ids = {tuple(c["id"] for c in ladder) for ladder in ladders(cfg["channels"])}
    for link in LINKS:
        assert any(len(ladder) >= 3 and ladder[0].startswith(link) for ladder in ids)
    assert all("--" not in c["id"] for c in cfg["channels"])
