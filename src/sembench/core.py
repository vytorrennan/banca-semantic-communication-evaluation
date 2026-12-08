"""Public extension interfaces and deterministic, portable artifact helpers."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as im
import inspect
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

MODALITIES = ("structured", "text", "image", "audio")


class EarlyStop(Exception):
    """A run stopped because its claim cannot hold. Not an infrastructure failure."""

    def __init__(self, stage, problems):
        super().__init__(f"{stage}: stopped early, {len(problems)} problem(s)")
        self.stage = stage
        self.problems = problems


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else canonical(value)).hexdigest()


def filehash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def seed(*parts):
    return int(digest(parts)[:16], 16)


def write_json(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(canonical(value) + b"\n")


def load_json(path):
    return json.loads(Path(path).read_text())


def resolve(entry):
    module, name = entry.split(":", 1)
    return getattr(importlib.import_module(module), name)


def implementation(entry):
    obj = resolve(entry)
    path = Path(inspect.getfile(obj)).resolve()
    return {"entrypoint": entry, "source_file": str(path), "sha256": filehash(path)}


def environment():
    import platform
    import shutil
    import subprocess

    versions = {}
    for name in (
        "sembench-evaluation",
        "numpy",
        "scipy",
        "sionna-no-rt",
        "torch",
        "cbor2",
        "zstandard",
        "reedsolo",
        "Pillow",
        "scikit-image",
        "soundfile",
    ):
        try:
            versions[name] = im.version(name)
        except im.PackageNotFoundError:
            versions[name] = None
    ffmpeg_path = os.environ.get("SEMBENCH_FFMPEG", "ffmpeg")
    ffmpeg = (
        subprocess.check_output([ffmpeg_path, "-version"], text=True)
        if shutil.which(ffmpeg_path)
        else None
    )
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "ffmpeg": ffmpeg,
        "ffmpeg_sha256": filehash(shutil.which(ffmpeg_path)) if shutil.which(ffmpeg_path) else None,
        "installed_versions": {d.metadata["Name"]: d.version for d in im.distributions()},
    }


@dataclass
class Sample:
    id: str
    modality: str
    group: str
    value: Any
    metadata: dict = field(default_factory=dict)


@dataclass
class Decoded:
    value: Any = None
    accepted: bool = False
    diagnostics: dict = field(default_factory=dict)


class Sender(Protocol):
    def encode(self, value: Any) -> list[np.ndarray]: ...


class Receiver(Protocol):
    def decode(self, observations: list[np.ndarray]) -> Decoded: ...


class SystemFactory(Protocol):
    """No test samples, targets, noise seeds or oracle lengths reach this interface.

    Fit gets only payload values from the training split. `restore` must reconstruct
    an independent receiver using only explicitly exported state and public config.
    Encoded arrays are complete binary channel transmissions, including own headers.
    Observation LLR is log P(bit=1|y)/P(bit=0|y). Positive means bit 1.
    """

    def fit(self, train: list[Any], config: dict, modality: str) -> tuple[Sender, bytes]: ...
    def restore(self, state: bytes, config: dict, modality: str) -> Receiver: ...
    def sender_from_state(self, state: bytes, config: dict, modality: str) -> Sender: ...


@dataclass
class TxBlock:
    values: np.ndarray
    kind: str = "bits"  # 'bits', 'real', or 'complex'. Energy is never normalized secretly.
    # Bits only: 1 is real BPSK; 2/4/6/8 are Gray square QAM, one complex symbol per group.
    bits_per_symbol: int = 1


@dataclass
class Observation:
    values: np.ndarray
    kind: str = "bits"  # bit observations are positive-for-one LLRs
    csi: float | None = None
