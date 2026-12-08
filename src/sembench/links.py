"""Selectable physical links: complex fading with Doppler, and OFDM over 3GPP TDL multipath.

A channel entry may name a link profile, e.g. {"id": "cellular-10", "link": "cellular",
"esn0_db": 10}; the profile supplies every other parameter and any explicit field
overrides it. Fading is a sum-of-sinusoids (Clarke/Jakes) process per tap, continuous
across the blocks of one message. Channel knowledge comes only from charged pilots.
"""

import math
from functools import lru_cache

import numpy as np

LIGHT = 299_792_458.0
LINKS = {
    # 5G NR-like: 30 kHz subcarriers, 6 resource blocks, normal cyclic prefix,
    # urban NLoS multipath (TDL-C, 300 ns), 30 km/h, DMRS-like comb pilots.
    "cellular": {
        "name": "ofdm",
        "tdl_model": "C",
        "delay_spread_ns": 300,
        "speed_mps": 8.33,
        "carrier_hz": 3.5e9,
        "subcarrier_hz": 30e3,
        "fft_size": 72,
        "cp_ratio": 0.07,
        "pilot_symbol_every": 7,
        "pilot_subcarrier_every": 2,
    },
    # Wi-Fi-like: 312.5 kHz subcarriers, 64-point FFT, 0.8 us guard interval,
    # indoor LoS multipath (TDL-D, 50 ns), walking speed, periodic training symbols.
    "wifi": {
        "name": "ofdm",
        "tdl_model": "D",
        "delay_spread_ns": 50,
        "speed_mps": 1.0,
        "carrier_hz": 5.5e9,
        "subcarrier_hz": 312.5e3,
        "fft_size": 64,
        "cp_ratio": 0.25,
        "pilot_symbol_every": 10,
        "pilot_subcarrier_every": 1,
    },
    # Low-power IoT-like: narrowband flat fading at 868 MHz, nearly static, so a
    # whole message can sit in one fade. Pair it with a low-SNR ladder.
    "iot": {
        "name": "fading",
        "speed_mps": 1.0,
        "carrier_hz": 868e6,
        "symbol_rate_hz": 125e3,
        "rician_k": 0.0,
        "pilot_spacing": 24,
    },
}
COMPLEX_LINKS = ("fading", "ofdm")


def resolve(config):
    """Expand a link profile; explicit channel fields win."""
    if "link" not in config:
        return config
    if config["link"] not in LINKS:
        raise ValueError(f"unknown link {config['link']!r}; choose from {sorted(LINKS)}")
    return {**LINKS[config["link"]], **config}


@lru_cache(maxsize=16)
def tdl_taps(model, delay_spread_ns, carrier_hz):
    """3GPP TR 38.901 TDL tap delays/powers and LoS K-factor from upstream Sionna."""
    from sionna.phy.channel.tr38901 import TDL

    tdl = TDL(model, delay_spread_ns * 1e-9, carrier_hz)
    delays = np.asarray(tdl.delays, float)
    powers = np.asarray(tdl.mean_powers, float)
    k = float(tdl.k_factor) if tdl.los else 0.0
    return delays, powers / powers.sum(), k


class Fading:
    """Unit-power complex fading taps with a Jakes Doppler spectrum."""

    def __init__(self, rng, powers, doppler_hz, rician_k=0.0, sinusoids=16):
        self.powers = np.asarray(powers, float)
        self.doppler = doppler_hz
        self.k = rician_k
        taps = len(self.powers)
        self.angles = rng.uniform(0, 2 * np.pi, (taps, sinusoids))
        self.phases = rng.uniform(0, 2 * np.pi, (taps, sinusoids))
        self.los_angle = rng.uniform(0, 2 * np.pi)
        self.los_phase = rng.uniform(0, 2 * np.pi)

    def gains(self, t):
        """Complex tap gains, shape (taps, len(t))."""
        w = 2 * np.pi * self.doppler * np.asarray(t, float)
        # Mean of S unit phasors has power 1/S; rescale to unit power.
        scatter = np.exp(
            1j * (w[None, None, :] * np.cos(self.angles)[..., None] + self.phases[..., None])
        ).mean(axis=1) * math.sqrt(self.angles.shape[1])
        if self.k > 0:
            # First tap is Rician: a specular Doppler-shifted path plus scatter.
            los = np.exp(1j * (w * math.cos(self.los_angle) + self.los_phase))
            scatter[0] = math.sqrt(self.k / (self.k + 1)) * los + scatter[0] / math.sqrt(
                self.k + 1
            )
        return scatter * np.sqrt(self.powers)[:, None]


def interpolate(positions, values, targets):
    """Linear interpolation of complex estimates, flat beyond the outermost pilots."""
    return np.interp(targets, positions, values.real) + 1j * np.interp(
        targets, positions, values.imag
    )


PILOT = math.sqrt(2)  # unit energy per real dimension, like data symbols


class Link:
    """Pilot insertion, fading, noise and least-squares channel estimation."""

    def __init__(self, config, rng):
        self.c = config
        self.rng = rng
        doppler = config.get("speed_mps", 0.0) * config["carrier_hz"] / LIGHT
        if config["name"] == "ofdm":
            delays, powers, k = tdl_taps(
                config["tdl_model"], config["delay_spread_ns"], config["carrier_hz"]
            )
            self.delays = delays
            self.fading = Fading(rng, powers, doppler, k)
            self.period = (1 + config["cp_ratio"]) / config["subcarrier_hz"]
        else:
            self.fading = Fading(rng, [1.0], doppler, config.get("rician_k", 0.0))
            self.period = 1 / config["symbol_rate_hz"]
        self.time = 0  # symbol periods elapsed; fading stays continuous across blocks

    def send(self, symbols, variance):
        """Return received data samples, their channel estimates, uses and energy terms."""
        if self.c["name"] == "ofdm":
            return self._ofdm(symbols, variance)
        return self._flat(symbols, variance)

    def _noise(self, shape, variance):
        sd = math.sqrt(variance)
        return self.rng.normal(0, sd, shape) + 1j * self.rng.normal(0, sd, shape)

    def _flat(self, data, variance):
        spacing = int(self.c["pilot_spacing"])
        n = len(data)
        # A pilot before every `spacing` data symbols and one closing pilot.
        count = n + n // spacing + (1 if n % spacing else 0) + 1
        pilot = np.zeros(count, bool)
        pilot[:: spacing + 1] = True
        pilot[-1] = True
        x = np.zeros(count, complex)
        x[pilot] = PILOT
        x[~pilot] = data[: (~pilot).sum()]
        t = (self.time + np.arange(count)) * self.period
        self.time += count
        h = self.fading.gains(t)[0]
        y = h * x + self._noise(count, variance)
        where = np.flatnonzero(pilot)
        estimate = interpolate(where, y[pilot] / PILOT, np.flatnonzero(~pilot))
        uses = 2 * count
        energy = float(np.sum(np.abs(x) ** 2))
        return y[~pilot], estimate, uses, energy, 2.0 * count

    def _ofdm(self, data, variance):
        size = int(self.c["fft_size"])
        every_t = int(self.c["pilot_symbol_every"])
        every_f = int(self.c["pilot_subcarrier_every"])
        comb = np.arange(size) % every_f == 0
        # Grid of OFDM symbols; pilot symbols carry pilots on the comb, data elsewhere.
        slots, placed = [], 0
        while placed < len(data) or not slots:
            is_pilot_symbol = len(slots) % every_t == 0
            free = (~comb).sum() if is_pilot_symbol else size
            slots.append(is_pilot_symbol)
            placed += free
        rows = len(slots)
        pilot = np.zeros((rows, size), bool)
        pilot[np.asarray(slots)] = comb
        grid = np.zeros((rows, size), complex)
        grid[pilot] = PILOT
        cells = np.flatnonzero(~pilot.ravel())[: len(data)]
        flat = grid.ravel()
        flat[cells] = data
        grid = flat.reshape(rows, size)
        t = (self.time + np.arange(rows)) * self.period
        self.time += rows
        f = (np.arange(size) - size // 2) * self.c["subcarrier_hz"]
        # Frequency response: H[t, f] = sum_l a_l(t) exp(-j 2 pi f tau_l). The cyclic
        # prefix is assumed to cover the delay spread; inter-carrier leakage is ignored.
        taps = self.fading.gains(t)
        response = taps.T @ np.exp(-2j * np.pi * np.outer(self.delays, f))
        y = response * grid + self._noise((rows, size), variance)
        pilot_rows = np.flatnonzero(slots)
        along_f = np.array(
            [
                interpolate(np.flatnonzero(comb), y[r, comb] / PILOT, np.arange(size))
                for r in pilot_rows
            ]
        )
        estimate = np.empty((rows, size), complex)
        for k in range(size):
            estimate[:, k] = interpolate(pilot_rows, along_f[:, k], np.arange(rows))
        overhead = 1 + self.c["cp_ratio"]
        uses = 2 * rows * size * overhead
        energy = float(np.sum(np.abs(grid) ** 2)) * overhead
        nominal = 2.0 * (pilot.sum() + len(data)) * overhead
        return y.ravel()[cells], estimate.ravel()[cells], uses, energy, nominal
