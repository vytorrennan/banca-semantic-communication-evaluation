"""Fixed application contracts. Fidelity is never labelled semantic understanding."""

import math
import re
from decimal import ROUND_HALF_EVEN, Decimal

import numpy as np
from scipy.stats import beta
from skimage.metrics import structural_similarity

from .core import resolve


def walk(x, path=""):
    if isinstance(x, dict):
        yield path, ("dict", tuple(sorted(x)))
        for k, v in sorted(x.items()):
            yield from walk(v, path + "/" + k.replace("~", "~0").replace("/", "~1"))
    elif isinstance(x, list):
        yield path, ("list", len(x))
        for i, v in enumerate(x):
            yield from walk(v, path + "/" + str(i))
    else:
        yield (
            path,
            (
                "bool"
                if isinstance(x, bool)
                else "number"
                if isinstance(x, (float, int))
                else type(x).__name__,
                x,
            ),
        )


def image_fidelity(a, b, contract):
    """The image contract; senders that target it call this same function."""
    b = np.asarray(b)
    a = np.asarray(a)
    if a.shape != b.shape or b.dtype != np.uint8:
        raise ValueError("image shape/dtype changed")
    mse = float(np.mean((a.astype(float) - b.astype(float)) ** 2))
    psnr = 120.0 if mse == 0 else min(120.0, 10 * math.log10(255**2 / mse))
    window = min(7, a.shape[0], a.shape[1])
    window = window if window % 2 else window - 1
    ssim = float(
        structural_similarity(
            a,
            b,
            data_range=255,
            channel_axis=-1,
            win_size=window,
            use_sample_covariance=window > 1,
        )
    )
    exact = bool(np.array_equal(a, b))
    return {
        "exact": exact,
        "psnr_db": psnr,
        "ssim": ssim,
        "success": exact
        if contract.get("lossless", False)
        else psnr >= contract.get("min_psnr_db", 30) and ssim >= contract.get("min_ssim", 0.95),
    }


def structured(a, b, contract):
    aa, bb = dict(walk(a)), dict(walk(b))
    keys = aa.keys() | bb.keys()
    exact = good = 0
    for p in keys:
        if p not in aa or p not in bb or aa[p][0] != bb[p][0]:
            continue
        typ, x = aa[p]
        y = bb[p][1]
        same = x == y
        exact += same
        tol = contract.get("absolute_tolerances", {}).get(p, 0.0)
        # Integers, identity fields and unspecified paths remain exact.
        good += (
            (math.isfinite(y) and abs(x - y) <= tol + 1e-12)
            if typ == "number" and isinstance(x, float)
            else same
        )
    return {
        "exact": exact == len(keys),
        "success": good == len(keys),
        "field_fraction": good / max(1, len(keys)),
    }


def quantize(value, contract, path=""):
    """Offer every source encoder the SAME optional numeric accuracy allowance.

    Grid step equals tolerance, leaving half the absolute-error allowance unused.
    Never modifies ints, unlisted paths, schema, or identity values.
    """
    if isinstance(value, dict):
        return {
            k: quantize(v, contract, path + "/" + k.replace("~", "~0").replace("/", "~1"))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [quantize(v, contract, path + "/" + str(i)) for i, v in enumerate(value)]
    tol = contract.get("absolute_tolerances", {}).get(path, 0)
    if isinstance(value, float) and tol > 0:
        step = Decimal(str(tol))
        return float(
            (Decimal(str(value)) / step).quantize(Decimal(1), rounding=ROUND_HALF_EVEN) * step
        )
    return value


def edit_distance(a, b):
    from rapidfuzz.distance import Levenshtein

    return Levenshtein.distance(a, b)


def evaluate(sample, decoded, contract):
    a, b = sample.value, decoded.value
    if b is None and not decoded.accepted:
        return {"success": False, "exact": False, "rejected": not decoded.accepted}
    try:
        if sample.modality == "structured":
            result = structured(a, b, contract)
        elif sample.modality == "text":
            if not isinstance(b, str):
                raise TypeError("text receiver must return str")
            cer = edit_distance(a, b) / max(1, len(a))
            # Protect identifiers, quantities and negations even in approximate text mode.
            pattern = contract.get(
                "critical_token_pattern", r"\b(?:\d+(?:[.,]\d+)?|not|no|never)\b"
            )
            critical = re.findall(pattern, a, re.IGNORECASE) == re.findall(
                pattern, b, re.IGNORECASE
            )
            result = {
                "exact": a == b,
                "cer": cer,
                "critical_tokens_preserved": critical,
                "success": cer <= contract.get("max_cer", 0) and critical,
            }
        elif sample.modality == "image":
            result = image_fidelity(a, b, contract)
        else:
            # PCM16 at original rate/channels; delay and length must remain correct.
            if a["sample_rate"] != b["sample_rate"]:
                raise ValueError("audio rate changed")
            b = np.asarray(b["pcm"])
            a = np.asarray(a["pcm"])
            if b.shape != a.shape or b.dtype != np.int16:
                raise ValueError("audio shape/dtype changed")
            x, y = a.astype(float), b.astype(float)
            signal = float(np.sum(x * x))
            err = float(np.sum((x - y) ** 2))
            snr = (
                120.0
                if err == 0
                else max(-120.0, min(120.0, 10 * math.log10(max(signal, 1e-12) / err)))
            )
            exact = bool(np.array_equal(a, b))
            result = {
                "exact": exact,
                "snr_db": snr,
                "success": exact
                if contract.get("lossless", False)
                else snr >= contract.get("min_snr_db", 20),
            }
        if contract.get("task_scorer"):
            # Frozen evaluator owns label access; communications adapter never sees labels.
            task = resolve(contract["task_scorer"])(sample, b, contract.get("task_parameters", {}))
            if not isinstance(task, dict) or not isinstance(task.get("success"), bool):
                raise ValueError("task scorer must return {success: bool}")
            result["fidelity_success"] = bool(result["success"])
            result["task"] = task
            result["success"] = (
                task["success"]
                if contract.get("objective") == "task"
                else result["success"] and task["success"]
            )
        elif contract.get("objective") == "task":
            raise ValueError("task objective requires task_scorer")
        result["success"] = bool(result["success"])
        result["exact"] = bool(result["exact"])
        result["rejected"] = not decoded.accepted
        return result
    except Exception as e:
        return {
            "success": False,
            "exact": False,
            "metric_error": f"{type(e).__name__}: {e}",
            "rejected": not decoded.accepted,
        }


def binomial_lower(k, n, alpha=0.05):
    if n <= 0:
        return 0.0
    return 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))


def zero_failure_required(max_failure, alpha=0.05):
    if not 0 < max_failure < 1 or not 0 < alpha < 1:
        raise ValueError("probabilities must be between 0 and 1")
    return math.ceil(math.log(alpha) / math.log1p(-max_failure))
