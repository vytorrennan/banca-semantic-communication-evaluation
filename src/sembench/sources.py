"""Production source codecs, with independent reconstruction from exported state."""

import gzip
import io
import json
import os
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

import cbor2
import numpy as np
import soundfile as sf
import zstandard as zstd
from PIL import Image, ImageFile

from .core import canonical
from .metrics import image_fidelity, quantize


# Quality scales from lowest to highest fidelity, for contract-targeted image coding.
TARGETED_PARAMETER = {"jpeg": "quality", "webp": "quality", "avif": "quality", "jxl": "distance"}
TARGETED_LEVELS = {
    "jpeg": tuple(range(1, 101)),
    "webp": tuple(range(1, 101)),
    "avif": tuple(range(1, 101)),
    "jxl": tuple(round(15 - 0.1 * i, 1) for i in range(150)),
}
LOSSLESS_FALLBACK = ("webp", "jxl")


class Source:
    def __init__(self, modality, config, state=b"", contract=None):
        self.modality = modality
        self.config = config
        self.state = state
        self.contract = contract or {}
        self.kind = config["name"]
        self.delegate = None
        if self.kind == "external":
            from .external import Source as ExternalSource

            self.delegate = ExternalSource(modality, config, state, contract)
        target = config.get("target")
        if target is not None and (
            target != "contract" or modality != "image" or self.kind not in TARGETED_LEVELS
        ):
            raise ValueError(
                "target: only 'contract', for image codecs " + ", ".join(TARGETED_LEVELS)
            )

    def train(self, values):
        if self.delegate is not None:
            return self.delegate.train(values)
        kind = self.kind
        if kind in ("zstd_dict", "cbor_zstd_dict"):
            samples = [self.serialize(v) for v in values]
            size = int(self.config.get("dictionary_bytes", 4096))
            if sum(map(len, samples)) < size * 4 or len(samples) < 16:
                raise ValueError(
                    "insufficient TRAINING data for requested Zstd dictionary; no silent fallback"
                )
            self.state = zstd.train_dictionary(size, samples).as_bytes()
        elif kind == "deflate_dict":
            self.state = b"".join(self.serialize(v) for v in values)[-32768:]
        return self.state

    def serialize(self, value):
        if self.modality == "structured":
            if self.config.get("quantize", False):
                value = quantize(value, self.contract)
            return (
                cbor2.dumps(value, canonical=True)
                if self.kind.startswith("cbor")
                else canonical(value)
            )
        if self.modality == "text":
            return value.encode("utf8")
        if self.modality == "image":
            if self.config.get("target") == "contract":
                return self.targeted_image(value)
            image = Image.fromarray(value)
            out = io.BytesIO()
            if self.kind == "png":
                image.save(out, format="PNG", optimize=True)
            elif self.kind == "webp_lossless":
                image.save(out, format="WEBP", lossless=True, method=6)
            elif self.kind == "webp":
                image.save(out, format="WEBP", quality=self.config.get("quality", 80), method=6)
            elif self.kind == "avif":
                image.save(out, format="AVIF", quality=self.config.get("quality", 60), speed=4)
            elif self.kind == "jpeg":
                # With optimize, libjpeg writes the whole file into one buffer that Pillow
                # sizes at 2 bytes per pixel; quality 100 with full chroma can need more
                # ("Suspension not allowed here"). The buffer holds output only, so the
                # bytes written are unchanged. 12 bytes per pixel covers JPEG's worst case.
                previous = ImageFile.MAXBLOCK
                ImageFile.MAXBLOCK = max(previous, 12 * value.shape[0] * value.shape[1] + 65536)
                try:
                    image.save(
                        out,
                        format="JPEG",
                        quality=self.config.get("quality", 85),
                        optimize=True,
                        subsampling=0,
                    )
                finally:
                    ImageFile.MAXBLOCK = previous
            elif self.kind == "jxl":
                import imagecodecs

                return imagecodecs.jpegxl_encode(
                    value,
                    distance=float(self.config.get("distance", 1)),
                    effort=int(self.config.get("effort", 7)),
                    lossless=self.config.get("distance", 1) == 0,
                )
            else:
                raise ValueError(f"unsupported image codec {self.kind}")
            return out.getvalue()
        out = io.BytesIO()
        sf.write(out, value["pcm"], value["sample_rate"], format="WAV", subtype="PCM_16")
        if self.kind == "wav":
            return out.getvalue()
        if self.kind == "flac":
            fl = io.BytesIO()
            sf.write(fl, value["pcm"], value["sample_rate"], format="FLAC", subtype="PCM_16")
            return fl.getvalue()
        if self.kind == "opus":
            return struct.pack(">II", value["sample_rate"], len(value["pcm"])) + self.ffmpeg(
                out.getvalue(),
                ".wav",
                ".ogg",
                [
                    "-c:a",
                    "libopus",
                    "-b:a",
                    str(self.config.get("bitrate", 32000)),
                    "-vbr",
                    "on",
                    "-application",
                    "audio",
                ],
            )
        raise ValueError(f"unsupported audio codec {self.kind}")

    def image_at(self, value, level):
        """One image codec at one level of its quality scale (None: lossless)."""
        if level is None:
            config = {"name": self.kind, "distance": 0}
            kind = "webp_lossless" if self.kind == "webp" else self.kind
        else:
            config = {"name": self.kind, TARGETED_PARAMETER[self.kind]: level}
            kind = self.kind
        return Source("image", dict(config, name=kind), contract=self.contract).serialize(value)

    def targeted_image(self, value):
        """The smallest tested encoding whose own reconstruction meets the contract.

        The sender has the source image and the frozen contract, as any rate control
        does; the check is the evaluator's own image metric on what the receiver
        would decode. Without channel errors the receiver gets these exact bytes.
        """
        levels = TARGETED_LEVELS[self.kind]
        tested = {}

        def passes(index):
            if index not in tested:
                body = self.image_at(value, levels[index])
                ok = image_fidelity(value, self.decode(body), self.contract)["success"]
                tested[index] = (ok, body)
            return tested[index][0]

        if not passes(len(levels) - 1):
            if self.kind in LOSSLESS_FALLBACK:
                return self.image_at(value, None)
            # No lossless mode: send the best lossy level; it misses the contract.
            return tested[len(levels) - 1][1]
        lo, hi = 0, len(levels) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if passes(mid):
                hi = mid
            else:
                lo = mid + 1
        return min((body for ok, body in tested.values() if ok), key=len)

    def encode(self, value):
        if self.delegate is not None:
            return self.delegate.encode(value)
        raw = self.serialize(value)
        if self.kind == "gzip":
            return gzip.compress(raw, compresslevel=self.config.get("level", 6), mtime=0)
        if self.kind in ("zstd", "zstd_dict", "cbor_zstd", "cbor_zstd_dict"):
            dictionary = (
                zstd.ZstdCompressionDict(self.state) if self.kind.endswith("_dict") else None
            )
            return zstd.ZstdCompressor(
                level=self.config.get("level", 9),
                dict_data=dictionary,
                write_checksum=True,
            ).compress(raw)
        if self.kind == "deflate_dict":
            co = zlib.compressobj(self.config.get("level", 9), wbits=-15, zdict=self.state)
            return co.compress(raw) + co.flush()
        return raw

    def decode(self, body):
        if self.delegate is not None:
            return self.delegate.decode(body)
        if self.kind == "gzip":
            body = gzip.decompress(body)
        elif self.kind in ("zstd", "zstd_dict", "cbor_zstd", "cbor_zstd_dict"):
            dictionary = (
                zstd.ZstdCompressionDict(self.state) if self.kind.endswith("_dict") else None
            )
            body = zstd.ZstdDecompressor(dict_data=dictionary).decompress(
                body, max_output_size=256 * 1024 * 1024
            )
        elif self.kind == "deflate_dict":
            co = zlib.decompressobj(wbits=-15, zdict=self.state)
            body = co.decompress(body) + co.flush()
            if not co.eof or co.unused_data:
                raise ValueError("invalid DEFLATE stream")
        if self.modality == "structured":
            return cbor2.loads(body) if self.kind.startswith("cbor") else json.loads(body)
        if self.modality == "text":
            return body.decode("utf8")
        if self.modality == "image":
            if self.kind == "jxl":
                import imagecodecs

                return imagecodecs.jpegxl_decode(body)
            return np.asarray(Image.open(io.BytesIO(body)).convert("RGB"))
        frames = None
        if self.kind == "opus":
            rate, frames = struct.unpack(">II", body[:8])
            if not 8000 <= rate <= 192000:
                raise ValueError("invalid transmitted sampling rate")
            body = self.ffmpeg(body[8:], ".ogg", ".wav", ["-ar", str(rate), "-c:a", "pcm_s16le"])
        pcm, rate = sf.read(io.BytesIO(body), dtype="int16", always_2d=True)
        if frames is not None:
            pcm = pcm[:frames]
            if len(pcm) < frames:
                pcm = np.pad(pcm, ((0, frames - len(pcm)), (0, 0)))
        return {"pcm": pcm, "sample_rate": rate}

    @staticmethod
    def ffmpeg(body, insuffix, outsuffix, args):
        with tempfile.TemporaryDirectory(prefix="sembench-codec-") as d:
            src = Path(d) / ("input" + insuffix)
            dst = Path(d) / ("output" + outsuffix)
            src.write_bytes(body)
            cmd = [
                os.environ.get("SEMBENCH_FFMPEG", "ffmpeg"),
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-threads",
                "1",
                "-i",
                str(src),
                *args,
                "-threads",
                "1",
                "-y",
                str(dst),
            ]
            r = subprocess.run(cmd, capture_output=True, timeout=90)
            if r.returncode:
                raise RuntimeError(r.stderr.decode(errors="replace")[:1000])
            return dst.read_bytes()
