"""Upstream Sionna 2.2 and reedsolo adapters. No project-local FEC implementations."""

import math
from functools import lru_cache

import numpy as np
import reedsolo

TURBO_LLR_CLIP = 20.0


class FEC:
    def __init__(self, config):
        self.config = config
        self.name = config["name"]
        self.k = int(config.get("k", 512))
        self.batch = int(config.get("batch_size", 32))
        self.encoder = self.decoder = None
        self.device = config.get("device", "cpu")
        if self.k % 8 or self.k < 160:
            raise ValueError("k must be byte-aligned and >=160")
        if self.name == "rs":
            self.parity = int(config.get("parity", 64))
            self.rs = reedsolo.RSCodec(self.parity)
            self.k = (255 - self.parity) * 8
            self.n = 2040
        elif self.name == "none":
            self.n = self.k
        else:
            import torch

            torch.set_num_threads(int(config.get("threads", 1)))
            self.torch = torch
            if self.name == "ldpc5g":
                from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder

                self.n = int(math.ceil(self.k / float(config.get("rate", 0.5))))
                self.encoder = LDPC5GEncoder(self.k, self.n, device=self.device)
                self.decoder = LDPC5GDecoder(
                    self.encoder,
                    num_iter=int(config.get("iterations", 30)),
                    cn_update="boxplus-phi",
                    device=self.device,
                )
            elif self.name == "polar5g":
                from sionna.phy.fec.polar import Polar5GDecoder, Polar5GEncoder

                self.n = int(math.ceil(self.k / float(config.get("rate", 0.5))))
                self.encoder = Polar5GEncoder(
                    self.k, self.n, channel_type="uplink", device=self.device
                )
                self.decoder = Polar5GDecoder(
                    self.encoder,
                    dec_type="SCL",
                    list_size=int(config.get("list_size", 32)),
                    device=self.device,
                )
            elif self.name == "conv":
                from sionna.phy.fec.conv import ConvEncoder, ViterbiDecoder

                self.encoder = ConvEncoder(
                    gen_poly=("1111001", "1011011"), terminate=True, device=self.device
                )
                self.decoder = ViterbiDecoder(encoder=self.encoder, device=self.device)
            elif self.name == "turbo":
                from sionna.phy.fec.turbo import TurboDecoder, TurboEncoder

                self.encoder = TurboEncoder(
                    constraint_length=4,
                    rate=float(config.get("rate", 1 / 3)),
                    terminate=True,
                    interleaver_type="3GPP",
                    device=self.device,
                )
                self.decoder = TurboDecoder(
                    encoder=self.encoder,
                    num_iter=int(config.get("iterations", 8)),
                    algorithm="map",
                    device=self.device,
                )
            else:
                raise ValueError(f"unknown FEC {self.name}")
            with torch.inference_mode():
                self.n = int(self.encoder(torch.zeros((1, self.k), device=self.device)).shape[-1])

    def encode(self, frames):
        if self.name == "rs":
            return [
                np.unpackbits(np.frombuffer(bytes(self.rs.encode(f)), np.uint8)) for f in frames
            ]
        bits = [
            np.pad(np.unpackbits(np.frombuffer(f, np.uint8)), (0, self.k - len(f) * 8))
            for f in frames
        ]
        if self.name == "none":
            return bits
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(bits), self.batch):
                batch = self.torch.from_numpy(
                    np.asarray(bits[i : i + self.batch], dtype=np.float32)
                )
                out.extend(self.encoder(batch.to(self.device)).cpu().numpy().astype(np.uint8))
        return out

    def decode(self, observations):
        if self.name == "rs":
            out = []
            for llr in observations:
                try:
                    out.append(bytes(self.rs.decode(np.packbits(np.asarray(llr) > 0).tobytes())[0]))
                except reedsolo.ReedSolomonError:
                    out.append(None)
            return out
        if self.name == "none":
            return [np.packbits(np.asarray(llr) > 0).tobytes() for llr in observations]
        if self.name == "turbo":
            # Upstream MAP decoding fails above roughly |LLR| 50-80 (high SNR, combined
            # repetitions). Saturation is standard and discards negligible reliability.
            observations = [np.clip(llr, -TURBO_LLR_CLIP, TURBO_LLR_CLIP) for llr in observations]
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(observations), self.batch):
                batch = self.torch.from_numpy(
                    np.asarray(observations[i : i + self.batch], dtype=np.float32)
                )
                bits = self.decoder(batch.to(self.device))
                if isinstance(bits, tuple):
                    bits = bits[0]
                out.extend(
                    np.packbits(bits.cpu().numpy().astype(np.uint8), axis=-1).tobytes()[
                        j * self.k // 8 : (j + 1) * self.k // 8
                    ]
                    for j in range(len(batch))
                )
        return out


@lru_cache(maxsize=32)
def create_fec(config_json):
    import json

    return FEC(json.loads(config_json))
