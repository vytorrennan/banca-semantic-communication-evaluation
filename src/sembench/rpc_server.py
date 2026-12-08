"""Run a source-codec object in another environment; stdout is protocol only."""

import sys

from .core import canonical
from .external import pack, unpack


def serve(factory):
    source = None
    for line in sys.stdin.buffer:
        try:
            r = unpack(__import__("json").loads(line))
            op = r.pop("op")
            if op == "hello":
                import importlib.metadata as im
                import platform

                from .core import filehash

                result = {
                    "python": platform.python_version(),
                    "packages": {d.metadata["Name"]: d.version for d in im.distributions()},
                    "server_sha256": filehash(sys.argv[0]),
                }
            elif op == "source_fit":
                source = factory(r["modality"], r["config"])
                state = source.train(r["train"])
                result = {"state": state}
            elif op == "source_restore":
                source = factory(r["modality"], r["config"], r["state"])
                result = {"ok": True}
            elif op == "source_encode":
                result = {"body": source.encode(r["value"])}
            elif op == "source_decode":
                result = {"value": source.decode(r["body"])}
            else:
                raise ValueError("unknown source operation")
            response = pack(result)
        except Exception as e:
            response = {"error": f"{type(e).__name__}: {e}"}
        sys.stdout.buffer.write(canonical(response) + b"\n")
        sys.stdout.buffer.flush()
