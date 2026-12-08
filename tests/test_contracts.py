import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from sembench.core import Decoded, Sample
from sembench.metrics import (
    binomial_lower,
    evaluate,
    quantize,
    structured,
    zero_failure_required,
)


def test_structure_is_part_of_meaning():
    for a, b in [
        ({"a": []}, {}),
        ({"a.b": 1}, {"a": {"b": 1}}),
        ({"a": [1, 2]}, {"a": {}}),
        ({"a": True}, {"a": 1}),
        ({"a": 1}, {"a": 1, "invented": 2}),
    ]:
        assert not structured(a, b, {})["success"]
    assert structured({"a": [], "b": {}}, {"a": [], "b": {}}, {})["success"]


def test_numeric_contract_is_absolute_and_integers_remain_exact():
    c = {"absolute_tolerances": {"/temperature": 0.05, "/id": 100}}
    assert structured({"temperature": 20.0}, {"temperature": 20.04}, c)["success"]
    assert not structured({"temperature": 20.0}, {"temperature": 20.06}, c)["success"]
    assert not structured({"id": 1}, {"id": 2}, c)["success"]


@given(st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False))
def test_quality_matched_baseline_stays_within_allowance(x):
    c = {"absolute_tolerances": {"/x": 0.05}}
    assert abs(quantize({"x": x}, c)["x"] - x) <= 0.025 + 1e-8


def test_text_critical_negation_and_values_survive():
    s = Sample("a", "text", "g", "It is not 23 degrees.")
    assert not evaluate(s, Decoded("It is 24 degrees.", True), {"max_cer": 1})["success"]


def test_image_shape_and_exactness():
    a = np.zeros((8, 8, 3), np.uint8)
    s = Sample("a", "image", "g", a)
    assert evaluate(s, Decoded(a.copy(), True), {"lossless": True})["success"]
    assert not evaluate(s, Decoded(a[:4], True), {})["success"]


def test_audio_no_free_resampling_or_trimming():
    a = {"pcm": np.zeros((160, 1), np.int16), "sample_rate": 16000}
    s = Sample("a", "audio", "g", a)
    assert evaluate(s, Decoded(a, True), {"lossless": True})["success"]
    assert not evaluate(s, Decoded(dict(a, sample_rate=8000), True), {})["success"]
    assert not evaluate(s, Decoded(dict(a, pcm=a["pcm"][:-1]), True), {})["success"]


def test_zero_failures_never_prove_perfect_reliability():
    assert 0 < binomial_lower(100, 100) < 1
    n = zero_failure_required(0.001, 0.05)
    assert n == 2995
    assert binomial_lower(n, n, 0.05) >= 0.999


def test_null_is_a_valid_json_payload_not_a_missing_decode():
    s = Sample("n", "structured", "g", None)
    assert evaluate(s, Decoded(None, True), {})["success"]
    assert not evaluate(s, Decoded(None, False), {})["success"]
