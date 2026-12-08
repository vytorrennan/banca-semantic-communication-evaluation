import numpy as np
import pytest
from sembench.baseline import Factory
from sembench.channel import Channel
from sembench.core import Observation, TxBlock
from sembench.fec import FEC


@pytest.mark.parametrize("name", ["rs", "ldpc5g", "polar5g", "conv", "turbo"])
def test_upstream_code_roundtrip_and_single_error(name):
    f = FEC({"name": name, "k": 256, "iterations": 20, "list_size": 8})
    b = b"nonzero payload\x00\xff"
    blocks = f.encode([b])
    llr = [np.where(v, 20.0, -20.0) for v in blocks]
    llr[0][len(llr[0]) // 2] *= -1
    got = f.decode(llr)[0]
    assert got[: len(b)] == b


def test_full_framing_no_oracle_length_and_no_partial_acceptance():
    cfg = {
        "source": {"name": "cbor"},
        "fec": {"name": "none", "k": 256},
        "repetitions": 3,
    }
    factory = Factory()
    sender, state = factory.fit([], cfg, "structured")
    receiver = factory.restore(state, cfg, "structured")
    value = {"field": "x" * 90, "unicode": "你好", "empty": []}
    blocks = sender.encode(value)
    observations = [Observation(np.where(b.values, 20.0, -20.0)) for b in blocks]
    assert receiver.decode(observations).value == value
    assert not receiver.decode(observations[:-1]).accepted
    # Destruction of the complete first packet, including every repeated copy.
    observations[0] = Observation(-observations[0].values)
    assert not receiver.decode(observations).accepted


def test_shortened_rs_really_shortens():
    f = FEC({"name": "rs", "parity": 64})
    b = b"abc"
    assert len(f.encode([b])[0]) == 8 * (len(b) + 64)


def test_channel_pays_energy_and_real_dimensions():
    c = Channel({"name": "clean"}, np.random.default_rng(1))
    _, cost = c.transmit(TxBlock(np.array([1.0, 2.0]), "real"))
    assert cost["uses"] == 2 and cost["energy"] == 5
    _, cost = c.transmit(TxBlock(np.array([1 + 1j]), "complex"))
    assert cost["uses"] == 2 and cost["energy"] == pytest.approx(2)


def test_unknown_burst_state_is_not_oracle_side_information():
    c = Channel({"name": "burst", "enter": 0.1, "leave": 0.1}, np.random.default_rng(2))
    obs, _ = c.transmit(TxBlock(np.zeros(1000, np.uint8)))
    assert len(np.unique(np.abs(obs.values))) == 1


def test_perfect_erasures_are_llr_zero():
    c = Channel({"name": "erasure", "p": 0.49}, np.random.default_rng(2))
    obs, _ = c.transmit(TxBlock(np.ones(1000, np.uint8)))
    assert 300 < sum(obs.values == 0) < 700


def test_external_codec_boundary_exports_state_and_preserves_unicode():
    import sys
    from pathlib import Path

    from sembench.sources import Source

    server = Path(__file__).resolve().parents[1] / "examples" / "zstd_server.py"
    cfg = {
        "name": "external",
        "command": [sys.executable, str(server)],
        "timeout_seconds": 10,
    }
    sender = Source("text", cfg)
    state = sender.train(["training only"])
    receiver = Source("text", cfg, state)
    assert receiver.decode(sender.encode("測定 café 123")) == "測定 café 123"
    sender.delegate.client.close()
    receiver.delegate.client.close()


def test_empty_blocks_do_not_transmit_free_information_in_their_count():
    obs, cost = Channel({"name": "clean"}, np.random.default_rng(1)).transmit(
        TxBlock(np.empty(0, np.uint8))
    )
    assert obs is None and cost["uses"] == 0


@pytest.mark.parametrize("framing", ["whole", "segmented"])
def test_both_framing_policies_count_actual_data_and_survive_clean_channel(framing):
    cfg = {
        "source": {"name": "cbor"},
        "fec": {"name": "ldpc5g", "k": 512, "rate": 0.5},
        "repetitions": 1,
        "framing": framing,
    }
    f = Factory()
    sender, state = f.fit([], cfg, "structured")
    receiver = f.restore(state, cfg, "structured")
    original = {"data": "x" * 200}
    blocks = sender.encode(original)
    received = [Observation(np.where(b.values, 20.0, -20.0)) for b in blocks]
    assert receiver.decode(received).value == original
    assert not receiver.decode(received[:-1]).accepted


@pytest.mark.parametrize("m", [2, 4, 6, 8])
def test_qam_saves_channel_uses_and_never_exceeds_energy_cap(m):
    bits = np.zeros(m * 500, np.uint8)  # padding-like zeros must not overload the cap
    for config in ({"name": "awgn", "esn0_db": 30}, {"name": "clean"}):
        obs, cost = Channel(config, np.random.default_rng(4)).transmit(TxBlock(bits, "bits", m))
        assert cost["uses"] == 2 * len(bits) // m
        assert cost["cap_energy"] == cost["uses"]
        assert cost["energy"] == pytest.approx(cost["uses"], rel=0.1)
        assert np.array_equal(obs.values > 0, bits.astype(bool))


def test_qam_needs_whole_symbols():
    with pytest.raises(ValueError):
        Channel({"name": "awgn"}, np.random.default_rng(0)).transmit(
            TxBlock(np.zeros(10, np.uint8), "bits", 4)
        )


@pytest.mark.parametrize("fec", [{"name": "rs", "parity": 32}, {"name": "ldpc5g", "k": 256}])
@pytest.mark.parametrize("framing", ["whole", "segmented"])
def test_qam_baseline_roundtrip_with_padding(fec, framing):
    cfg = {"source": {"name": "cbor"}, "fec": fec, "framing": framing, "modulation": "64qam"}
    factory = Factory()
    sender, state = factory.fit([], cfg, "structured")
    receiver = factory.restore(state, cfg, "structured")
    value = {"field": "y" * 120}
    channel = Channel({"name": "awgn", "esn0_db": 30}, np.random.default_rng(5))
    observations = [channel.transmit(b)[0] for b in sender.encode(value)]
    decoded = receiver.decode(observations)
    assert decoded.accepted and decoded.value == value


def test_short_256qam_blocks_are_not_rescaled_at_high_snr():
    # A data-dependent scale on 64-symbol blocks once caused ~6% errors at 40 dB.
    for s in range(10):
        bits = np.random.default_rng(s).integers(0, 2, 512).astype(np.uint8)
        channel = Channel({"name": "awgn", "esn0_db": 40}, np.random.default_rng(s))
        obs, _ = channel.transmit(TxBlock(bits, "bits", 8))
        assert np.array_equal(obs.values > 0, bits.astype(bool))


def test_turbo_survives_high_snr_llr_magnitudes():
    f = FEC({"name": "turbo", "k": 256, "iterations": 8})
    b = bytes(range(32))
    cw = f.encode([b])[0]
    assert f.decode([np.where(cw, 1000.0, -1000.0)])[0] == b
