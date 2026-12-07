"""Estimate and plot neuron onset latencies for a selected kernel and threshold."""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
import xarray as xr

from exp_info import get_roi_map
from .core import INPUT_TIME, TIME, THRESHOLDS, kernel, smooth, spike_density, estimate

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "neural_data/spike_data")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output/latency_analysis"
    )
    parser.add_argument("--kernel", choices=("causal", "gaussian"), default="causal")
    parser.add_argument(
        "--threshold", dest="thresholds", type=float, nargs="+",
        choices=THRESHOLDS, default=[0.5],
        help="Fractions of baseline-to-peak amplitude (default: 0.5)",
    )
    parser.add_argument("--format", choices=("pdf", "svg", "png"), default="pdf")
    args = parser.parse_args()

    paths = sorted(
        path
        for path in args.data_dir.glob("M*_????????_*_spike_timestamps.xr")
        if re.fullmatch(r"M[12]_\d{8}_(V4|TEO)_spike_timestamps\.xr", path.name)
    )
    if not paths:
        parser.error(
            "No raw M1/M2 *_spike_timestamps.xr files found in {}".format(args.data_dir)
        )

    out = args.output_dir / args.kernel
    out.mkdir(parents=True, exist_ok=True)
    lag, density = kernel(args.kernel)
    neurons, curves = [], []
    for path in paths:
        monkey, session, roi = path.stem.split("_")[:3]
        print("Loading {}".format(path), flush=True)
        with xr.open_dataarray(path) as raw:
            neuron_dim = next(dim for dim in raw.dims if "neuron" in dim)
            data = raw.transpose("trials", neuron_dim, "spikes").load()
        meta = dict(
            monkey=monkey,
            session=session,
            roi=roi,
            analysis_roi=get_roi_map(monkey, roi),
            kernel=args.kernel,
        )
        # All retained trials use the common -200..450-ms observation window.
        # The early-response input grid lies entirely within that window.
        observed = np.ones(len(INPUT_TIME))
        exposure = smooth(observed, lag, density) / 1000
        normalized = []
        for n, neuron_id in enumerate(data[neuron_dim].values):
            rate = spike_density(
                data.values[:, n, :], lag, density, exposure
            )
            for fraction in dict.fromkeys(args.thresholds):
                result = estimate(rate, fraction)
                neurons.append(
                    dict(
                        meta,
                        neuron=neuron_id,
                        trials=data.sizes["trials"],
                        threshold=fraction,
                        **result
                    )
                )
            if np.isfinite(rate).all() and result["amplitude_hz"] > 0:
                normalized.append(
                    (rate - result["baseline_hz"]) / result["amplitude_hz"]
                )
        curve = (
            np.mean(normalized, axis=0) if normalized else np.full(len(TIME), np.nan)
        )
        curves.extend(
            dict(meta, time_ms=t, normalized_rate=y, neurons=len(normalized))
            for t, y in zip(TIME, curve)
        )

    neurons = pd.DataFrame(neurons)
    curves = pd.DataFrame(curves)
    keys = ["monkey", "session", "roi", "analysis_roi", "kernel", "threshold"]
    sessions = neurons.groupby(keys, as_index=False).agg(
        latency_ms=("latency_ms", "median"),
        neurons=("neuron", "size"),
        valid_neurons=("latency_ms", "count"),
    )
    deltas = sessions.pivot(
        index=["monkey", "session", "kernel", "threshold"],
        columns="roi",
        values="latency_ms",
    ).reindex(columns=["V4", "TEO"])
    deltas["delta_ms"] = deltas["TEO"] - deltas["V4"]
    deltas = deltas.reset_index()
    for name, table in (
        ("neuron_latencies", neurons),
        ("session_latencies", sessions),
        ("paired_deltas", deltas),
        ("population_curves", curves),
    ):
        table.to_csv(out / (name + ".csv"), index=False)

    from .plots import make_plots

    make_plots(
        curves, sessions, deltas, args.kernel, ROOT / "figures/latency_analysis",
        thresholds=args.thresholds, file_format=args.format,
    )
    print("Saved latency tables to {}".format(out))


if __name__ == "__main__":
    main()
