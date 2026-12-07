"""One-millisecond spike densities and baseline-to-peak onset thresholds."""

import numpy as np

TIME = np.arange(-75, 251)
INPUT_TIME = np.arange(-200, 275)
THRESHOLDS = (0.10, 0.50)


def kernel(name):
    if name == "causal":
        # Marino et al. (2015): 1-ms growth and 20-ms decay, positive lags only.
        lag = np.arange(126)
        weight = (1 - np.exp(-lag / 1.0)) * np.exp(-lag / 20.0)
    else:
        lag = np.arange(-24, 25)
        weight = np.exp(-0.5 * (lag / 4.0) ** 2)
    return lag, 1000 * weight / weight.sum()


def smooth(counts, lag, density):
    rate = np.convolve(counts, density, mode="full")
    return rate[TIME - INPUT_TIME[0] - lag[0]]


def spike_density(spikes, lag, density, exposure):
    # Keep silent trials in the mean; repeated stimulus labels remain separate trials.
    values = spikes[np.isfinite(spikes)]
    values = values[(values >= INPUT_TIME[0]) & (values <= INPUT_TIME[-1])]
    # Round up so the causal kernel never moves a spike into an earlier bin.
    index = np.ceil(values).astype(int) - INPUT_TIME[0]
    counts = np.bincount(index, minlength=len(INPUT_TIME)) / spikes.shape[0]
    rate = smooth(counts, lag, density)
    return np.divide(rate, exposure, out=np.full_like(rate, np.nan), where=exposure > 0)


def estimate(rate, fraction):
    baseline = rate[TIME < 0].mean()
    response = np.flatnonzero(TIME >= 0)
    peak_index = response[np.argmax(rate[response])]
    peak = rate[peak_index]
    amplitude = peak - baseline
    level = baseline + fraction * amplitude
    latency = np.nan
    if np.isfinite(rate).all() and amplitude > 0:
        # First rising threshold crossing between stimulus onset and the peak.
        crossing = np.flatnonzero(
            (TIME[1:] >= 0)
            & (TIME[1:] <= TIME[peak_index])
            & (rate[:-1] < level)
            & (rate[1:] >= level)
        )
        if len(crossing):
            latency = float(TIME[crossing[0] + 1])
    return dict(
        baseline_hz=baseline,
        peak_hz=peak,
        amplitude_hz=amplitude,
        peak_time_ms=TIME[peak_index],
        threshold_hz=level,
        latency_ms=latency,
    )
