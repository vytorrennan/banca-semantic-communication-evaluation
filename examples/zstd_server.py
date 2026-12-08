"""Working external-codec canary; not a learned baseline."""

import zstandard as zstd
from sembench.rpc_server import serve


class Source:
    def __init__(self, modality, config, state=b""):
        pass

    def train(self, values):
        return b"no-dictionary"

    def encode(self, value):
        return zstd.ZstdCompressor().compress(value.encode("utf8"))

    def decode(self, body):
        return zstd.ZstdDecompressor().decompress(body).decode("utf8")


if __name__ == "__main__":
    serve(Source)
