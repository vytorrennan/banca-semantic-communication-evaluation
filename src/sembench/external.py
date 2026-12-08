"""JSONL adapter for other environments, including NumPy-1 learned codecs.

This is process isolation and a timeout boundary, not a security sandbox. For blind
external evaluation, run the service with an independent operator and filesystem.
"""

import base64
import json
import os
import selectors
import subprocess
import time

import cbor2
import numpy as np

from .core import Decoded, TxBlock, canonical


def pack(value):
    if isinstance(value, np.ndarray):
        a = np.ascontiguousarray(value)
        if a.dtype.hasobject:
            raise ValueError("object arrays are forbidden")
        return {
            "__array__": base64.b64encode(a.tobytes()).decode(),
            "dtype": a.dtype.str,
            "shape": a.shape,
        }
    if isinstance(value, bytes):
        return {"__bytes__": base64.b64encode(value).decode()}
    if isinstance(value, dict):
        return {k: pack(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [pack(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def unpack(value):
    if isinstance(value, dict) and "__array__" in value:
        dtype = np.dtype(value["dtype"])
        if dtype.hasobject:
            raise ValueError("object arrays are forbidden")
        a = np.frombuffer(base64.b64decode(value["__array__"], validate=True), dtype=dtype)
        return a.reshape(value["shape"]).copy()
    if isinstance(value, dict) and "__bytes__" in value:
        return base64.b64decode(value["__bytes__"], validate=True)
    if isinstance(value, dict):
        return {k: unpack(v) for k, v in value.items()}
    if isinstance(value, list):
        return [unpack(v) for v in value]
    return value


class Client:
    def __init__(self, config):
        self.process = subprocess.Popen(
            config["command"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
        )
        self.timeout = float(config.get("timeout_seconds", 90))
        self.buffer = b""

    def call(self, op, **data):
        payload = canonical(pack({"op": op, **data})) + b"\n"
        # Large requests must not deadlock on short writes to unbuffered pipes.
        view = memoryview(payload)
        while view:
            n = self.process.stdin.write(view)
            if not n:
                raise RuntimeError("external service closed stdin")
            view = view[n:]
        deadline = time.monotonic() + self.timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while b"\n" not in self.buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError(f"external service timed out at {op}")
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError(f"external service exited at {op}")
                self.buffer += chunk
                if len(self.buffer) > 512 * 1024 * 1024:
                    raise ValueError("external response exceeds 512 MiB")
        line, self.buffer = self.buffer.split(b"\n", 1)
        result = unpack(json.loads(line))
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class ExternalSystem:
    def __init__(self, client):
        self.client = client

    def encode(self, value):
        return [
            TxBlock(b["values"], b.get("kind", "bits"), int(b.get("bits_per_symbol", 1)))
            for b in self.client.call("encode", value=value)["blocks"]
        ]

    def decode(self, observations):
        result = self.client.call(
            "decode",
            observations=[{"values": o.values, "kind": o.kind, "csi": o.csi} for o in observations],
        )
        return Decoded(
            result.get("value"),
            bool(result.get("accepted", False)),
            result.get("diagnostics", {}),
        )


class Factory:
    def fit(self, train, config, modality):
        client = Client(config)
        result = client.call(
            "fit",
            train=list(train[: config.get("training_samples", len(train))]),
            config=config,
            modality=modality,
        )
        state = cbor2.dumps(
            {"codec_state": result["state"], "identity": client.call("hello")},
            canonical=True,
        )
        return ExternalSystem(client), state

    def restore(self, state, config, modality):
        client = Client(config)
        doc = cbor2.loads(state)
        if client.call("hello") != doc["identity"]:
            raise ValueError("external implementation/environment changed")
        client.call("restore", state=doc["codec_state"], config=config, modality=modality)
        return ExternalSystem(client)

    def sender_from_state(self, state, config, modality):
        return self.restore(state, config, modality)


class Source:
    """Plugin source codec interface; standard framing/FEC still handled by baseline."""

    def __init__(self, modality, config, state=b"", contract=None):
        self.client = Client(config)
        self.modality = modality
        self.config = config
        if state:
            doc = cbor2.loads(state)
            if self.client.call("hello") != doc["identity"]:
                raise ValueError("external source implementation/environment changed")
            self.client.call(
                "source_restore",
                state=doc["codec_state"],
                config=config,
                modality=modality,
            )

    def train(self, values):
        raw = self.client.call(
            "source_fit",
            train=list(values[: self.config.get("training_samples", len(values))]),
            config=self.config,
            modality=self.modality,
        )["state"]
        return cbor2.dumps(
            {"codec_state": raw, "identity": self.client.call("hello")}, canonical=True
        )

    def encode(self, value):
        return self.client.call("source_encode", value=value)["body"]

    def decode(self, body):
        return self.client.call("source_decode", body=body)["value"]
