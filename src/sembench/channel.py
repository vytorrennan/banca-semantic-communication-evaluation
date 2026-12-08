"""Explicit idealized channels and recorded additive-noise traces.

Counts real dimensions and actual symbol energy. One complex sample is two real
channel uses. Packet boundaries are assumed available, as in standard FEC studies.
"""

import math
from functools import lru_cache

import numpy as np

from .core import Observation, TxBlock, filehash
from .links import COMPLEX_LINKS, Link, resolve

QAM_ORDERS = (2, 4, 6, 8)
SCRAMBLER_SEED = 0x5EB0


@lru_cache(maxsize=8)
def qam(m):
    """Upstream Sionna 3GPP Gray square QAM mapper and exact APP demapper."""
    from sionna.phy.mapping import Demapper, Mapper

    return Mapper("qam", m), Demapper("app", "qam", m)


def scrambler(n):
    # Public fixed sequence, as in 3GPP scrambling: padding zeros must not pile onto
    # one constellation point. It carries no message information.
    return np.random.default_rng(SCRAMBLER_SEED).integers(0, 2, n, dtype=np.uint8)


def qam_map(bits, m):
    """Unit average energy per real dimension, matching BPSK.

    No per-block rescaling: a short block's realized energy fluctuates around the
    fixed constellation average, and the demapper must see the nominal scale.
    """
    import torch

    mapper, _ = qam(m)
    with torch.inference_mode():
        x = mapper(torch.from_numpy((bits ^ scrambler(len(bits))).astype(np.float32)))
    return x.numpy().astype(complex) * math.sqrt(2)


def qam_llr(received, m, gain, variance):
    """Exact APP LLRs given the receiver's channel estimate (scalar or per symbol)."""
    import torch

    _, demapper = qam(m)
    # An estimate near zero carries no information; avoid dividing by it.
    gain = np.where(np.abs(gain) < 1e-3, 1e-3, gain)
    # Undo the nominal scale; complex noise variance per unit-energy symbol.
    y = received / (math.sqrt(2) * gain)
    no = np.broadcast_to(variance / np.abs(gain) ** 2, y.shape)
    out = []
    with torch.inference_mode():
        for i in range(0, len(y), 1 << 16):
            chunk = torch.from_numpy(y[i : i + (1 << 16)].astype(np.complex64))
            noise = torch.from_numpy(np.ascontiguousarray(no[i : i + (1 << 16)], np.float32))
            out.append(demapper(chunk, noise).numpy().astype(float))
    llr = np.concatenate(out)
    return llr * (1 - 2 * scrambler(len(llr)).astype(float))


class Channel:
    def __init__(self, config, rng):
        config = resolve(config)
        self.config = config
        self.rng = rng
        self.state = None
        self.offset = 0
        self.link = Link(config, rng) if config["name"] in COMPLEX_LINKS else None
        if config["name"] == "trace":
            if filehash(config["path"]) != config["sha256"]:
                raise ValueError("channel trace hash mismatch")
            trace = np.load(config["path"], allow_pickle=False)
            self.noise = np.asarray(trace["noise"], float)
            self.loss = np.asarray(trace["packet_loss"], bool) if "packet_loss" in trace else None
            if self.noise.ndim != 1 or not np.isfinite(self.noise).all():
                raise ValueError("trace noise must be finite one-dimensional real residuals")
            self.offset = int(rng.integers(0, max(1, len(self.noise))))

    def transmit(self, block):
        block = block if isinstance(block, TxBlock) else TxBlock(np.asarray(block))
        v = np.asarray(block.values)
        if v.ndim != 1 or not np.isfinite(v).all():
            raise ValueError("transmit blocks must be finite one-dimensional arrays")
        c = self.config
        name = c["name"]
        m = int(block.bits_per_symbol)
        # BSC/burst/erasure are bit-level abstractions: modulation does not change them.
        modulated = block.kind == "bits" and m > 1 and name not in ("bsc", "burst", "erasure")
        if block.kind == "bits":
            if not np.isin(v, [0, 1]).all():
                raise ValueError("nonbinary bits")
            if m != 1 and (m not in QAM_ORDERS or len(v) % m):
                raise ValueError("QAM needs 2/4/6/8 bits per symbol and a whole symbol count")
            if modulated and len(v):
                symbols = qam_map(v.astype(np.uint8), m)
            else:
                symbols = 1 - 2 * v.astype(float)
        elif block.kind in ("real", "complex"):
            if block.kind == "real" and np.iscomplexobj(v):
                raise ValueError("real block has imaginary components")
            symbols = v
        else:
            raise ValueError("unknown symbol kind")
        if len(v) == 0:
            return None, {
                "uses": 0,
                "energy": 0.0,
                "dropped": False,
                "wire_bits": 0 if block.kind == "bits" else None,
            }
        if self.link is not None:
            return self._link(block, v, m)
        pilots = int(c.get("pilots", 0))
        dims = 2 if np.iscomplexobj(symbols) else 1
        uses = len(symbols) * dims + pilots
        energy = float(np.sum(np.abs(symbols) ** 2)) + pilots
        # The cap stops a sender buying SNR with amplitude. A QAM sender cannot choose
        # amplitudes, so its fixed unit-average constellation is checked, not one
        # block's data-dependent fluctuation. Accounting still pays realized energy.
        cap_energy = len(symbols) * dims + pilots if modulated else energy
        if self.rng.random() < float(c.get("packet_loss", 0)):
            return None, {
                "uses": uses,
                "energy": energy,
                "cap_energy": cap_energy,
                "dropped": True,
                "wire_bits": len(v) if block.kind == "bits" else None,
            }
        h = 1.0
        estimate = 1.0
        if name == "clean":
            llr = np.where(v == 1, 30.0, -30.0) if block.kind == "bits" else symbols.copy()
        elif name in ("bsc", "burst", "erasure"):
            if block.kind != "bits":
                raise ValueError(
                    f"{name} is a digital-only abstraction, not a continuous-symbol channel"
                )
            if name == "bsc":
                p = float(c["p"])
                flips = self.rng.random(len(v)) < p
                mag = 30 if p == 0 else math.log((1 - p) / p)
                llr = np.where(v.astype(bool) ^ flips, mag, -mag)
            elif name == "erasure":
                llr = np.where(v, 30.0, -30.0)
                llr[self.rng.random(len(v)) < c["p"]] = 0
            else:
                enter, leave = c.get("enter", 0.01), c.get("leave", 0.1)
                if self.state is None:
                    self.state = bool(self.rng.random() < enter / (enter + leave))
                llr = []
                for bit in v:
                    p = c.get("p_bad", 0.4) if self.state else c.get("p_good", 0.001)
                    # State is hidden from decoder: marginal LLR, not oracle per-bit state.
                    marginal = (enter * c.get("p_bad", 0.4) + leave * c.get("p_good", 0.001)) / (
                        enter + leave
                    )
                    rx = int(bit) ^ int(self.rng.random() < p)
                    llr.append((1 if rx else -1) * math.log((1 - marginal) / marginal))
                    if self.rng.random() < (leave if self.state else enter):
                        self.state = not self.state
                llr = np.asarray(llr)
        else:
            variance = 1 / (2 * 10 ** (float(c.get("esn0_db", 6)) / 10))
            if name == "rayleigh":
                if pilots <= 0:
                    raise ValueError(
                        "Rayleigh channel requires charged pilots to estimate amplitude"
                    )
                h = float(self.rng.rayleigh(1 / math.sqrt(2)))
                estimate = h + float(self.rng.normal(0, math.sqrt(variance / pilots)))
            elif name not in ("awgn", "trace"):
                raise ValueError(name)
            if name == "trace":
                if self.offset + len(symbols) * dims > len(self.noise):
                    raise ValueError("trace exhausted; no silent periodic wrapping")
                noise = self.noise[self.offset : self.offset + len(symbols) * dims]
                self.offset += len(noise)
                if dims == 2:
                    noise = noise[::2] + 1j * noise[1::2]
            else:
                noise = self.rng.normal(0, math.sqrt(variance), len(symbols))
                if dims == 2:
                    noise = noise + 1j * self.rng.normal(0, math.sqrt(variance), len(symbols))
            received = h * symbols + noise
            if modulated:
                # Amplitude is nonnegative; a receiver clips an impossible negative estimate.
                llr = qam_llr(received, m, max(estimate, 1e-3), variance)
            elif block.kind == "bits":
                llr = -2 * estimate * received / variance
            else:
                llr = received
        return Observation(np.asarray(llr), block.kind, estimate if name == "rayleigh" else None), {
            "uses": uses,
            "energy": energy,
            "cap_energy": cap_energy,
            "dropped": False,
            "wire_bits": len(v) if block.kind == "bits" else None,
        }

    def _link(self, block, v, m):
        """Complex baseband link: pilots, fading, noise and pilot-based estimation."""
        c = self.config
        if block.kind == "real":
            raise ValueError(f"{c['name']} is a complex baseband link; send bits or complex blocks")
        if block.kind == "bits":
            # BPSK goes out as QPSK: the same per-bit performance, without leaving the
            # quadrature dimension of a complex channel unused.
            order = max(m, 2)
            data = qam_map(np.pad(v.astype(np.uint8), (0, -len(v) % order)), order)
        else:
            order, data = None, v.astype(complex)
        variance = 1 / (2 * 10 ** (float(c.get("esn0_db", 6)) / 10))
        # The packet occupies the air (and the fading process advances) even if lost.
        received, estimate, uses, energy, nominal = self.link.send(data, variance)
        cost = {
            "uses": uses,
            "energy": energy,
            "cap_energy": nominal if order else energy,
            "dropped": False,
            "wire_bits": len(v) if order else None,
        }
        if self.rng.random() < float(c.get("packet_loss", 0)):
            return None, dict(cost, dropped=True)
        if order:
            return Observation(qam_llr(received, order, estimate, variance)[: len(v)]), cost
        return Observation(received, "complex", estimate), cost
