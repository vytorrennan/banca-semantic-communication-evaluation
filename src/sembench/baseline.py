"""Conventional source + upstream FEC pipeline, complete segmented packet framing."""

import struct
import zlib

import cbor2
import numpy as np

from .core import Decoded, TxBlock, canonical
from .fec import create_fec
from .sources import Source

HEADER = struct.Struct(">2sIIIHB")
OVERHEAD = HEADER.size + 4
KINDS = {"structured": 0, "text": 1, "image": 2, "audio": 3}
# Bits per symbol. QPSK equals BPSK per real dimension; it is kept as a named option.
MODULATIONS = {"bpsk": 1, "qpsk": 2, "16qam": 4, "64qam": 6, "256qam": 8}


class Baseline:
    def __init__(self, source, fec, repetitions, modality, modulation="bpsk"):
        self.source = source
        self.fec = fec
        self.repetitions = repetitions
        self.modality = modality
        self.bits_per_symbol = MODULATIONS[modulation]
        self.counter = 0
        self.capacity = fec.k // 8 - OVERHEAD
        if self.capacity < 1:
            raise ValueError("FEC info block cannot contain framing")

    def encode(self, value):
        body = self.source.encode(value)
        parts = [body[i : i + self.capacity] for i in range(0, len(body), self.capacity)] or [b""]
        if len(parts) > 2**32 - 1:
            raise ValueError("message exceeds protocol segment count")
        self.counter = (self.counter + 1) % 2**32
        frames = []
        for i, part in enumerate(parts):
            frame = (
                HEADER.pack(b"SB", self.counter, i, len(parts), len(part), KINDS[self.modality])
                + part
            )
            frames.append(frame + struct.pack(">I", zlib.crc32(frame)))
        return self.blocks(self.fec.encode(frames))

    def blocks(self, codewords):
        r, m = self.repetitions, self.bits_per_symbol
        result = []
        for b in codewords:
            # Repetitions stay in one physical frame so loss cannot misalign copies.
            bits = np.concatenate([np.roll(b, j * (len(b) // r)) for j in range(r)])
            # Whole QAM symbols: the pad is transmitted, paid for and discarded.
            result.append(TxBlock(np.pad(bits, (0, -len(bits) % m)), bits_per_symbol=m))
        return result

    def combine(self, observations):
        r = self.repetitions
        # RS codewords are whole bytes; other codes are exactly n bits. Any QAM pad is
        # shorter than one symbol, so it is identified without a transmitted length.
        unit = 8 * r if self.fec.name == "rs" else self.fec.n * r
        combined = []
        for obs in observations:
            size = len(obs.values) // unit * unit
            if (
                obs.kind != "bits"
                or size == 0
                or len(obs.values) - size >= self.bits_per_symbol
                or (self.fec.name != "rs" and size != unit)
            ):
                continue
            llr = obs.values[:size]
            n = size // r
            combined.append(sum(np.roll(llr[j * n : (j + 1) * n], -j * (n // r)) for j in range(r)))
        return combined

    def decode(self, observations):
        combined = self.combine(observations)
        if not combined:
            return Decoded(diagnostics={"error": "no received frames"})
        groups = {}
        for frame in self.fec.decode(combined):
            if frame is None or len(frame) < OVERHEAD:
                continue
            magic, mid, i, count, length, kind = HEADER.unpack(frame[: HEADER.size])
            end = HEADER.size + length
            if (
                magic != b"SB"
                or kind != KINDS[self.modality]
                or count == 0
                or i >= count
                or end + 4 > len(frame)
            ):
                continue
            if zlib.crc32(frame[:end]) != struct.unpack(">I", frame[end : end + 4])[0]:
                continue
            groups.setdefault((mid, count), {})[i] = frame[HEADER.size : end]
        for (mid, count), parts in groups.items():
            if len(parts) == count:
                try:
                    return Decoded(
                        self.source.decode(b"".join(parts[i] for i in range(count))),
                        True,
                    )
                except Exception as e:
                    return Decoded(diagnostics={"error": f"source decode: {e}"})
        return Decoded(diagnostics={"error": "missing or CRC-rejected segments"})


class Factory:
    def fit(self, train, config, modality):
        source = Source(modality, config["source"], contract=config.get("contract", {}))
        raw = source.train(train)
        state = cbor2.dumps({"dictionary": raw}, canonical=True)
        sender = (WholeMessage if config.get("framing", "whole") == "whole" else Baseline)(
            source,
            create_fec(canonical(config["fec"]).decode()),
            int(config.get("repetitions", 1)),
            modality,
            config.get("modulation", "bpsk"),
        )
        return sender, state

    def restore(self, state, config, modality):
        doc = cbor2.loads(state)
        source = Source(
            modality,
            config["source"],
            state=doc["dictionary"],
            contract=config.get("contract", {}),
        )
        return (WholeMessage if config.get("framing", "whole") == "whole" else Baseline)(
            source,
            create_fec(canonical(config["fec"]).decode()),
            int(config.get("repetitions", 1)),
            modality,
            config.get("modulation", "bpsk"),
        )

    def sender_from_state(self, state, config, modality):
        return self.restore(state, config, modality)


class WholeMessage(Baseline):
    """Efficient whole-message framing for a known physical block stream.

    Missing/corrupt blocks reject the complete message. Segmented framing is a
    separately tuned option for loss/retry scenarios, not a tax on every baseline.
    """

    def encode(self, value):
        body = self.source.encode(value)
        header = b"SW01" + struct.pack(">I", len(body))
        framed = header + body + struct.pack(">I", zlib.crc32(header + body))
        size = self.fec.k // 8
        return self.blocks(
            self.fec.encode([framed[i : i + size] for i in range(0, len(framed), size)])
        )

    def decode(self, observations):
        combined = self.combine(observations)
        if not combined:
            return Decoded(diagnostics={"error": "no received blocks"})
        chunks = self.fec.decode(combined)
        for i, chunk in enumerate(chunks):
            if chunk is None or not chunk.startswith(b"SW01") or len(chunk) < 8:
                continue
            length = struct.unpack(">I", chunk[4:8])[0]
            count = (length + 12 + self.fec.k // 8 - 1) // (self.fec.k // 8)
            if (
                count <= 0
                or count > len(chunks) - i
                or any(b is None for b in chunks[i : i + count])
            ):
                continue
            frame = b"".join(chunks[i : i + count])
            if len(frame) < length + 12:
                continue
            frame = frame[: length + 12]
            if zlib.crc32(frame[:-4]) != struct.unpack(">I", frame[-4:])[0]:
                continue
            try:
                return Decoded(self.source.decode(frame[8:-4]), True)
            except Exception as e:
                return Decoded(diagnostics={"error": f"source decode: {e}"})
        return Decoded(diagnostics={"error": "whole-message CRC/reassembly failure"})
