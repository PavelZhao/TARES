"""Validation for the OGBench success metric."""
import math
from numbers import Real


def ogbench_success_flag(info):
    """Read the official per-step binary success signal without coercing bad values."""
    if not isinstance(info, dict) or "success" not in info:
        raise ValueError("OGBench step info is missing the success flag")
    value = info["success"]
    if not isinstance(value, Real) or value not in (0, 1):
        raise ValueError(f"OGBench success flag must be 0 or 1, got {value!r}")
    return float(value)


def checked_score(value, score_kind):
    """Validate scores in their published units; normalized returns are not rates."""
    if isinstance(value, bool):
        raise ValueError("Evaluation score must be numeric, not a boolean")
    score = float(value)
    if not math.isfinite(score):
        raise ValueError("nonfinite score")
    if score_kind == "success_rate" and not 0.0 <= score <= 100.0:
        raise ValueError(f"OGBench success rate must be within [0, 100], got {score}")
    return score


def checked_aggregate_score(record, score_kind):
    score = checked_score(record["score"], score_kind)
    if score_kind == "success_rate":
        rate = checked_score(record["success_rate"], score_kind)
        if rate != score:
            raise ValueError("OGBench score does not match success_rate")
    return score
