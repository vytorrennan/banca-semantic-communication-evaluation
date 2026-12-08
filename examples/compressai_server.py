"""Learned image reference in an isolated CompressAI environment.

Representative pretrained Cheng2020-attention model, NOT a claim of latest SOTA.
Install that environment's dependencies separately; the main Sionna environment
uses NumPy 2 while CompressAI 1.2.8 requires NumPy 1. All checkpoint bytes are
exported and charged as shared state. stdout is reserved for the RPC protocol.
"""

import contextlib
import io
import sys

with contextlib.redirect_stdout(sys.stderr):
    import cbor2
    import torch
    import torch.nn.functional as F
    from compressai.zoo import cheng2020_attn
from sembench.rpc_server import serve


class Source:
    def __init__(self, modality, config, state=b""):
        if modality != "image":
            raise ValueError("image-only codec")
        self.config = config
        self.quality = int(config.get("quality", 3))
        self.model = None
        if state:
            self.model = cheng2020_attn(quality=self.quality, pretrained=False).eval()
            self.model.load_state_dict(
                torch.load(io.BytesIO(state), map_location="cpu", weights_only=True)
            )
            self.model.update(force=True)

    def train(self, values):
        self.model = cheng2020_attn(quality=self.quality, pretrained=True).eval()
        self.model.update(force=True)
        out = io.BytesIO()
        torch.save(self.model.state_dict(), out)
        return out.getvalue()

    def encode(self, value):
        h, w, _ = value.shape
        x = torch.from_numpy(value.copy()).permute(2, 0, 1).float().unsqueeze(0) / 255
        x = F.pad(x, (0, (-w) % 64, 0, (-h) % 64))
        with torch.inference_mode():
            compressed = self.model.compress(x)
        return cbor2.dumps(
            {
                "size": [h, w],
                "shape": list(compressed["shape"]),
                "strings": compressed["strings"],
            }
        )

    def decode(self, body):
        r = cbor2.loads(body)
        with torch.inference_mode():
            x = self.model.decompress(r["strings"], r["shape"])["x_hat"]
        h, w = r["size"]
        return (x[0, :, :h, :w].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


if __name__ == "__main__":
    serve(Source)
