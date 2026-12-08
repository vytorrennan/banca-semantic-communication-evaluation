"""Learned audio reference in a separate EnCodec/PyTorch environment.

Uses the pretrained 24 kHz model. Quantizer indices are packed in ten bits;
container metadata and ALL model weights are counted. This representative model
is not asserted to be the newest or best learned audio codec.
"""

import contextlib
import io
import sys

with contextlib.redirect_stdout(sys.stderr):
    import cbor2
    import numpy as np
    import torch
    from encodec import EncodecModel
    from scipy.signal import resample_poly
from sembench.rpc_server import serve


def resample(x, old, new):
    import math

    g = math.gcd(old, new)
    return resample_poly(x, new // g, old // g, axis=0)


class Source:
    def __init__(self, modality, config, state=b""):
        if modality != "audio":
            raise ValueError("audio-only codec")
        self.model = EncodecModel.encodec_model_24khz(pretrained=not bool(state)).eval()
        self.model.set_target_bandwidth(float(config.get("bandwidth_kbps", 6)))
        if state:
            self.model.load_state_dict(
                torch.load(io.BytesIO(state), map_location="cpu", weights_only=True)
            )

    def train(self, values):
        out = io.BytesIO()
        torch.save(self.model.state_dict(), out)
        return out.getvalue()

    def encode(self, value):
        rate = value["sample_rate"]
        pcm = value["pcm"]
        if pcm.shape[1] != 1:
            raise ValueError("reference codec profile is mono; no silent downmixing")
        x = resample(pcm.astype(np.float32) / 32768, rate, 24000)
        with torch.inference_mode():
            frames = self.model.encode(torch.from_numpy(x.T.copy()).unsqueeze(0))
        packed = []
        for codes, scale in frames:
            a = codes.cpu().numpy()
            bits = ((a.reshape(-1, 1) >> np.arange(9, -1, -1)) & 1).astype(np.uint8)
            packed.append(
                {
                    "shape": a.shape,
                    "bytes": np.packbits(bits.reshape(-1)).tobytes(),
                    "scale": None if scale is None else scale.cpu().numpy().tolist(),
                }
            )
        return cbor2.dumps({"rate": rate, "samples": len(pcm), "frames": packed})

    def decode(self, body):
        r = cbor2.loads(body)
        frames = []
        for f in r["frames"]:
            n = int(np.prod(f["shape"]))
            bits = np.unpackbits(np.frombuffer(f["bytes"], np.uint8))[: n * 10].reshape(n, 10)
            codes = (
                (bits * (1 << np.arange(9, -1, -1)))
                .sum(axis=1)
                .reshape(f["shape"])
                .astype(np.int64)
            )
            scale = None if f["scale"] is None else torch.tensor(f["scale"])
            frames.append((torch.from_numpy(codes), scale))
        with torch.inference_mode():
            y = self.model.decode(frames)[0].T.cpu().numpy()
        y = resample(y, 24000, r["rate"])[: r["samples"]]
        if len(y) != r["samples"]:
            raise ValueError("decoded audio shorter than transmitted sample count")
        return {
            "pcm": np.clip(np.round(y * 32768), -32768, 32767).astype(np.int16),
            "sample_rate": r["rate"],
        }


if __name__ == "__main__":
    serve(Source)
