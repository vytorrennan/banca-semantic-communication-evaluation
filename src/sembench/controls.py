"""A no-data, training-prior control exposes overly permissive task metrics."""

from collections import Counter
import json
import numpy as np
from .core import Decoded, TxBlock, canonical
from .external import pack, unpack


class Prior:
    def __init__(self, value):
        self.value = value

    def encode(self, value):
        return [TxBlock(np.empty(0, dtype=np.uint8))]

    def decode(self, observations):
        return Decoded(self.value, True, {"control": "ignores all received data"})


class Factory:
    def fit(self, train, config, modality):
        if not train:
            raise ValueError("prior control needs training data")
        if modality in ("image", "audio"):
            prior = canonical(pack(train[0]))
            return Prior(unpack(json.loads(prior))), prior
        records = [canonical(pack(v)) for v in train]
        prior = Counter(records).most_common(1)[0][0]
        return Prior(unpack(json.loads(prior))), prior

    def restore(self, state, config, modality):
        return Prior(unpack(json.loads(state)))

    def sender_from_state(self, state, config, modality):
        return self.restore(state, config, modality)
