import numpy as np
import pytest
from sembench.sources import Source


@pytest.mark.parametrize("name", ["json", "cbor", "gzip", "zstd", "cbor_zstd"])
def test_json_types_survive_source_codecs(name):
    source = Source("structured", {"name": name})
    value = {
        "bool": True,
        "null": None,
        "nested": [[], {"a.b": "你好 café"}],
        "large": 2**60,
        "float": 0.125,
    }
    assert source.decode(source.encode(value)) == value


@pytest.mark.parametrize("name", ["png", "webp_lossless", "jxl"])
def test_lossless_image_codecs(name):
    source = Source("image", {"name": name, "distance": 0})
    image = np.random.default_rng(3).integers(0, 256, (17, 19, 3), np.uint8)
    assert np.array_equal(source.decode(source.encode(image)), image)


@pytest.mark.parametrize("name", ["jpeg", "webp", "avif"])
def test_modern_lossy_images_keep_geometry(name):
    source = Source("image", {"name": name, "quality": 95})
    image = np.random.default_rng(3).integers(0, 256, (17, 19, 3), np.uint8)
    decoded = source.decode(source.encode(image))
    assert decoded.shape == image.shape and decoded.dtype == np.uint8


@pytest.mark.parametrize("name", ["wav", "flac"])
def test_lossless_audio_codecs(name):
    source = Source("audio", {"name": name})
    value = {"sample_rate": 16000, "pcm": np.arange(800, dtype=np.int16)[:, None]}
    decoded = source.decode(source.encode(value))
    assert decoded["sample_rate"] == 16000
    assert np.array_equal(decoded["pcm"], value["pcm"])


def test_opus_sends_original_rate_and_length_in_body():
    source = Source("audio", {"name": "opus", "bitrate": 64000})
    rate = 44100
    value = {
        "sample_rate": rate,
        "pcm": (np.sin(np.arange(rate) / rate * 2 * np.pi * 300) * 20000).astype(np.int16)[:, None],
    }
    body = source.encode(value)
    decoded = source.decode(body)
    assert decoded["sample_rate"] == rate
    assert decoded["pcm"].shape == value["pcm"].shape
