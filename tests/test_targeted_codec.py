"""Contract-targeted image coding: the smallest tested encoding that still meets the contract."""

import numpy as np
import pytest

from sembench.metrics import image_fidelity
from sembench.sources import Source

CONTRACT = {"objective": "fidelity", "min_psnr_db": 30, "min_ssim": 0.95}


def smooth(height=48, width=64):
    y, x = np.mgrid[0:height, 0:width]
    return np.stack([x * 3, y * 4, (x + y) * 2], axis=-1).clip(0, 255).astype(np.uint8)


def noise(height=48, width=64):
    return np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)


@pytest.mark.parametrize("codec", ["jpeg", "webp", "avif", "jxl"])
def test_targeted_output_meets_the_contract_and_is_smaller_than_the_best_level(codec):
    image = smooth()
    source = Source("image", {"name": codec, "target": "contract"}, contract=CONTRACT)
    body = source.encode(image)
    assert image_fidelity(image, source.decode(body), CONTRACT)["success"]
    best = {"jpeg": {"quality": 100}, "webp": {"quality": 100}, "avif": {"quality": 100}}
    fixed = Source("image", {"name": codec, **best.get(codec, {"distance": 0.1})})
    assert len(body) <= len(fixed.encode(image))


@pytest.mark.parametrize("codec", ["webp", "jxl"])
def test_lossless_fallback_when_no_lossy_level_meets_the_contract(codec):
    image = noise()
    contract = dict(CONTRACT, lossless=True)
    source = Source("image", {"name": codec, "target": "contract"}, contract=contract)
    assert image_fidelity(image, source.decode(source.encode(image)), contract)["exact"]


def test_without_a_lossless_mode_the_best_level_is_sent_and_misses_honestly():
    image = noise()
    contract = dict(CONTRACT, lossless=True)
    source = Source("image", {"name": "jpeg", "target": "contract"}, contract=contract)
    body = source.encode(image)
    assert not image_fidelity(image, source.decode(body), contract)["success"]
    assert body == Source("image", {"name": "jpeg", "quality": 100}).encode(image)


def test_receiver_needs_no_level_and_the_choice_is_deterministic():
    image = smooth()
    source = Source("image", {"name": "webp", "target": "contract"}, contract=CONTRACT)
    body = source.encode(image)
    assert body == source.encode(image)
    plain = Source("image", {"name": "webp"})
    assert np.array_equal(plain.decode(body), source.decode(body))


@pytest.mark.parametrize(
    "modality,config",
    [
        ("image", {"name": "webp", "target": "size"}),
        ("image", {"name": "png", "target": "contract"}),
        ("audio", {"name": "opus", "target": "contract"}),
    ],
)
def test_unsupported_targets_are_refused(modality, config):
    with pytest.raises(ValueError, match="target"):
        Source(modality, config, contract=CONTRACT)


@pytest.mark.parametrize("quality", [95, 100])
def test_jpeg_with_full_chroma_does_not_overflow_the_encoder_buffer(quality):
    # Pillow's default buffer is 2 bytes per pixel; noise at high quality needs more.
    image = np.random.default_rng(1).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    body = Source("image", {"name": "jpeg", "quality": quality}).encode(image)
    assert len(body) > 2 * 256 * 256
    targeted = Source("image", {"name": "jpeg", "target": "contract"}, contract=CONTRACT)
    targeted.encode(image)
