"""Stable summaries for paths and effects.

Squaring raw gaps or adding the two central values can overflow even when
the summary is finite. Center before scaling to retain small differences.
"""
from statistics import mean, median_high, median_low

import numpy as np


def _rms(values):
    """Compute RMS without squaring values in their original units."""
    values = np.asarray(values, dtype=float)
    scale = np.max(np.abs(values))
    return float(scale * np.sqrt(np.mean((values / scale) ** 2))) if scale else 0.0


def _median(values):
    """Average the central observations without overflowing their sum."""
    return (
        mean([float(median_low(values)), float(median_high(values))])
        if len(values)
        else np.nan
    )


def _std(values, divisor=1.0):
    """Divide before rescaling so a finite standard error survives SD overflow."""
    if len(values) < 2:
        return np.nan
    values = np.asarray(values, dtype=float)
    # Remove the common level before scaling to preserve small differences.
    with np.errstate(over="ignore"):
        shifted = values - values[0]
    if np.isfinite(shifted).all():
        values = shifted
    scale = float(np.max(np.abs(values)))
    with np.errstate(over="ignore"):
        value = (
            float(np.std(values / scale, ddof=1) / divisor * scale) if scale else 0.0
        )
    return value if np.isfinite(value) else np.nan
