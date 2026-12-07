"""Face and animacy selectivity for isolated object stimuli."""

import numpy as np


def selectivity_index(mu_positive, mu_negative, baseline_positive, baseline_negative):
    """Bounded Issa & DiCarlo (2012) index for signed net responses."""
    mu_positive = np.asarray(mu_positive, dtype=float)
    mu_negative = np.asarray(mu_negative, dtype=float)
    baseline_positive = np.asarray(baseline_positive, dtype=float)
    baseline_negative = np.asarray(baseline_negative, dtype=float)
    numerator = mu_positive - mu_negative
    denominator = np.abs(mu_positive) + np.abs(mu_negative)
    # Net responses may be tiny after subtraction of a large baseline.
    # Scale roundoff tolerance to the raw rates and baselines.
    scale = (
        np.abs(mu_positive + baseline_positive)
        + np.abs(mu_negative + baseline_negative)
        + np.abs(baseline_positive)
        + np.abs(baseline_negative)
    )
    tolerance = 64 * np.finfo(float).eps * scale
    nonzero = np.isfinite(denominator) & (np.abs(denominator) > tolerance)
    index = np.divide(
        numerator, denominator, out=np.full_like(denominator, np.nan), where=nonzero
    )
    near_zero = np.isfinite(denominator) & ~nonzero
    return index, denominator, tolerance, near_zero
