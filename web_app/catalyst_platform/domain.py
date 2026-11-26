"""Observed TRAINING reaction-input ranges only (seven numerical columns).

Composite structural descriptors, metal identity and cocatalyst identity are intentionally
excluded from this user-requested screening indicator. This is NOT a validated model
applicability domain, confidence estimate or guarantee of reliable extrapolation.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from config import TRAINING_REFERENCE_PATH, LITERATURE_FEATURES

REACTION_KEYS = tuple(item["key"] for item in LITERATURE_FEATURES)


@lru_cache(maxsize=1)
def training_reference():
    path = Path(TRAINING_REFERENCE_PATH)
    if not path.exists():
        return None
    reference = pd.read_csv(path)
    if reference.empty:
        return None
    return reference


def numeric_training_ranges():
    """Observed marginal bounds for the seven numerical inputs only."""
    reference = training_reference()
    if reference is None:
        return {}
    ranges = {}
    for item in LITERATURE_FEATURES:
        name = item["key"]
        if name not in reference.columns:
            continue
        values = pd.to_numeric(reference[name], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            ranges[name] = {
                "min": float(values.min()),
                "max": float(values.max()),
                "unit": item.get("unit", ""),
            }
    return ranges


def assess_frame(X, *, external=False):
    """Check only numerical reaction inputs, never structural descriptors or metal.

    The legacy external keyword remains for API compatibility; it does not modify
    assessment and must not emit any structural-extrapolation details.
    """
    n = len(X)
    reference = training_reference()
    if reference is None:
        return ["not_assessed"] * n, ["Training reference unavailable."] * n

    bounds = numeric_training_ranges()
    unassessed = [key for key in REACTION_KEYS if key not in bounds or key not in X.columns]
    if len(unassessed) == len(REACTION_KEYS):
        return ["not_assessed"] * n, ["Numerical training ranges unavailable."] * n

    outside = np.zeros(n, dtype=bool)
    row_notes = [[] for _ in range(n)]
    for key in REACTION_KEYS:
        if key not in bounds or key not in X.columns:
            continue
        lo, hi = bounds[key]["min"], bounds[key]["max"]
        values = pd.to_numeric(X[key], errors="coerce").to_numpy(dtype=float)
        bad = ~np.isfinite(values) | (values < lo) | (values > hi)
        outside |= bad
        for index in np.flatnonzero(bad):
            row_notes[int(index)].append(f"{key} outside training range [{lo:.6g}, {hi:.6g}]")

    statuses, notes = [], []
    for index in range(n):
        statuses.append("outside_checked_support" if outside[index] else
                        "partially_assessed" if unassessed else "within_checked_ranges")
        message = "; ".join(row_notes[index])
        if unassessed:
            message += ("; " if message else "") + "Ranges unavailable: " + ", ".join(unassessed)
        notes.append(message)
    return statuses, notes


def combine_assessments(predictions, external=False):
    """Merge per-target reaction-input assessments; structural features are ignored."""
    checks = [assess_frame(X, external=external) for X in predictions]
    if not checks:
        return [], []
    rank = {"within_checked_ranges": 0, "partially_assessed": 1,
            "not_assessed": 2, "outside_checked_support": 3}
    statuses, messages = [], []
    for index in range(len(checks[0][0])):
        statuses.append(max((status[index] for status, _ in checks), key=rank.__getitem__))
        messages.append(" | ".join(dict.fromkeys(note[index] for _, note in checks if note[index])))
    return statuses, messages


def domain_summary(statuses):
    return {str(key): int(count) for key, count in
            pd.Series(statuses, dtype="string").value_counts(dropna=False).items()}


UNCERTAINTY_DISCLOSURE = (
    "Model estimates; prediction intervals are not calibrated."
)
