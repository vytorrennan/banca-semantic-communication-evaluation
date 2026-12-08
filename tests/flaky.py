"""A conventional system that crashes on one message while a flag file exists.

Used to cut a run off partway, the way a lost machine or a timeout would.
"""

import os

from sembench.baseline import Factory as Conventional

CRASH_FLAG = "SEMBENCH_TEST_CRASH_FLAG"
CRASH_ON = "payload 4"


class Sender:
    def __init__(self, inner):
        self.inner = inner

    def encode(self, value):
        flag = os.environ.get(CRASH_FLAG)
        if flag and os.path.exists(flag) and str(value).endswith(CRASH_ON):
            raise RuntimeError("injected crash")
        return self.inner.encode(value)


class Factory(Conventional):
    def fit(self, train, config, modality):
        sender, state = super().fit(train, config, modality)
        return Sender(sender), state

    def sender_from_state(self, state, config, modality):
        return Sender(super().sender_from_state(state, config, modality))
