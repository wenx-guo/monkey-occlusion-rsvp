"""Convert prepared spike timestamps to sampled firing rates."""

import argparse
import re
from functools import partial
from pathlib import Path

import numpy as np
import quantities as pq
import xarray as xr

from decoding._shared import run_jobs
from exp_info import get_roi_map
from utils import generate_xr


def smooth_spike_train(
    spike_train_xr,
    window=(-200, 450),
    sigma=25 * pq.ms,
    sampling_unit=1 * pq.ms,
    unit=pq.s,
    downsample_unit=None,
    reward_signal_ms=None,
):
    """Sum Gaussian densities over spike timestamps; return spikes per unit.

    Sum Gaussian kernels separately for each trial and neuron.
    The output window is independent of the input spike cutoff. When supplied,
    reward_signal_ms gives one exclusive code-34 cutoff per trial, in ms relative
    to stimulus onset. Otherwise the input cutoff remains the window endpoint.
    No boundary correction or trial-dependent output masking is applied.
    """
    scale = 1 * unit.rescale("ms").magnitude
    # Convert kernel width and sampling period to millisecond magnitudes.
    sigma = sigma.rescale("ms").magnitude
    sampling_unit = sampling_unit.rescale("ms").magnitude

    lower, upper = window[0], window[1]
    if reward_signal_ms is None:
        spike_mask = (spike_train_xr >= lower) & (spike_train_xr <= upper)
    else:
        reward_signal_ms = np.asarray(reward_signal_ms, dtype=np.float64)
        if (
            reward_signal_ms.ndim != 1
            or reward_signal_ms.size != spike_train_xr.sizes["trials"]
            or not np.isfinite(reward_signal_ms).all()
            or np.any(reward_signal_ms <= 0)
        ):
            raise ValueError("Expected one finite positive code-34 timestamp per trial")
        # Broadcast by position: trial coordinates are repeated stimulus labels.
        cutoff_shape = [1] * spike_train_xr.ndim
        cutoff_shape[spike_train_xr.get_axis_num("trials")] = reward_signal_ms.size
        cutoffs = reward_signal_ms.reshape(cutoff_shape)
        spike_mask = (spike_train_xr >= lower) & (spike_train_xr < cutoffs)
    spike_train_xr = spike_train_xr.where(spike_mask, np.nan)
    t_range = np.arange(lower, upper + 1, sampling_unit, dtype=np.float32)
    num_timepoints = len(t_range)

    spike_train_xr = spike_train_xr.astype(np.float32)  # trial x neuron x spike
    smoothed_spike_train = np.empty(
        spike_train_xr.shape[:-1] + (num_timepoints,),
        dtype=np.result_type(t_range, 2 * sigma**2, (2 * np.pi) ** 0.5 * sigma),
    )
    # Estimate each trial/neuron rate independently to limit memory use.
    for index in np.ndindex(spike_train_xr.shape[:-1]):
        spikes = spike_train_xr.values[index]
        # NaN-padded timestamps contribute zero to the kernel sum.
        t_delta = t_range[None, :] - spikes[:, None]
        smoothed_spike_train[index] = np.nansum(
            np.exp(-(t_delta**2) / (2 * sigma**2)) / ((2 * np.pi) ** 0.5 * sigma),
            axis=0,
        )
    smoothed_spike_train *= scale

    # turning the resulting smoothed train into xarray
    # cannot use set difference because it would change the order of the dimensions
    dims = spike_train_xr.dims[:-1]
    coords = {}
    for dim in dims:
        coords[dim] = spike_train_xr[dim].values
    coords.update(
        {
            name: coord
            for name, coord in spike_train_xr.coords.items()
            if name not in coords and "spikes" not in coord.dims
        }
    )
    coords["time"] = np.arange(lower, upper + 1, sampling_unit)
    smoothed_spike_train = xr.DataArray(
        smoothed_spike_train, dims=list(dims) + ["time"], coords=coords
    )
    if downsample_unit is not None:
        sampling_step = (downsample_unit.rescale("ms").magnitude / sampling_unit).item()
        if sampling_step < 1 or not np.isclose(sampling_step, round(sampling_step)):
            raise ValueError(
                "Downsampling must be an integer multiple of the sampling period"
            )
        smoothed_spike_train = smoothed_spike_train[..., :: int(round(sampling_step))]
    return smoothed_spike_train


def windowed_spike_count(
    spike_train_xr,
    window,
    sampling_unit,
    window_width,
    window_unit=pq.ms,
    unit=1 * pq.s,
):
    """
    Count spikes in centered half-open windows [t - width/2, t + width/2).

    Clip counting windows to the requested range and divide counts by the
    full requested window width.
    """
    sampling_unit = sampling_unit.rescale(window_unit).magnitude.item()
    window_width = window_width.rescale(window_unit).magnitude.item()
    if unit is not None:
        w_t = (unit.rescale(window_unit) / window_width).magnitude.item()
    lower, upper = window[0], window[1]

    dims = spike_train_xr.dims[:-1]
    coords = {}
    for dim in dims:
        coords[dim] = spike_train_xr[dim].values
    coords["time"] = np.arange(lower, upper + 1, sampling_unit)
    windowed_spike_count = generate_xr(coords, fill_val=0.0)
    windowed_spike_count = windowed_spike_count.assign_coords(
        {
            name: coord
            for name, coord in spike_train_xr.coords.items()
            if name not in coords and "spikes" not in coord.dims
        }
    )

    for i_time, t in enumerate(np.arange(lower, upper + 1, sampling_unit)):
        low_t = np.maximum(t - window_width / 2, lower)
        high_t = np.minimum(t + window_width / 2, upper)
        filtered_spike_train = (spike_train_xr < high_t) & (spike_train_xr >= low_t)
        spike_count = filtered_spike_train.sum(dim="spikes")
        if unit is not None:
            spike_count = spike_count * w_t
        # Position-based assignment preserves repeated stimulus trial labels.
        windowed_spike_count.data[..., i_time] = spike_count.data

    return windowed_spike_count


def process_session(job, report, *, args, output_dir):
    """Load, preprocess, and save one session/ROI in its worker process."""
    monkey, date, roi = job
    report(f"processing {date} {roi}")
    prefix = "{}_{}".format(monkey, date)
    input_path = args.data_dir / "{}_{}_spike_timestamps.xr".format(prefix, roi)
    output_path = output_dir / "{}_{}.xr".format(prefix, roi)
    max_timestamp = 450
    min_timestamp = 0 if args.method == "gaussian_ep" else -200
    with xr.open_dataarray(input_path) as raw:
        neural_data_xr = raw.load()
    neuron_dims = [dim for dim in neural_data_xr.dims if "neuron" in dim]
    if (
        neural_data_xr.ndim != 3
        or "trials" not in neural_data_xr.dims
        or "spikes" not in neural_data_xr.dims
        or len(neuron_dims) != 1
    ):
        raise ValueError("{}: expected trials x neurons x spikes".format(input_path))
    analysis_roi = get_roi_map(monkey, roi)
    neural_data_xr = neural_data_xr.transpose("trials", neuron_dims[0], "spikes")
    if neuron_dims[0] != analysis_roi + "neurons":
        neural_data_xr = neural_data_xr.rename(
            {neuron_dims[0]: analysis_roi + "neurons"}
        )
    neural_data_xr = neural_data_xr.astype(np.float32)
    reward_path = args.reward_dir / f"{prefix}_reward_signal.npy"
    if "gaussian" in args.method:
        reward_signal_ms = np.load(reward_path, allow_pickle=False)
        smoothed = smooth_spike_train(
            neural_data_xr,
            window=(min_timestamp, max_timestamp),
            sigma=args.sigma * pq.ms,
            sampling_unit=1 * pq.ms,
            unit=pq.s,
            downsample_unit=args.downsample_ms * pq.ms,
            reward_signal_ms=reward_signal_ms,
        )
        smoothed = smoothed.assign_coords(
            reward_signal_ms=("trials", reward_signal_ms)
        )
        smoothed.reward_signal_ms.attrs.update(
            units="ms",
            description="Code 34 relative to stimulus onset; exclusive input spike cutoff",
        )
    else:
        spike_mask = (neural_data_xr >= min_timestamp) & (neural_data_xr <= max_timestamp)
        neural_data_xr = neural_data_xr.where(spike_mask, np.nan)
        smoothed = windowed_spike_count(
            neural_data_xr,
            window=(min_timestamp, max_timestamp),
            sampling_unit=args.downsample_ms * pq.ms,
            window_width=args.sigma * pq.ms,
            unit=None if args.method == "raw_window_count" else 1 * pq.s,
        )
    units = "spikes" if args.method == "raw_window_count" else "spikes/s"
    smoothed.name = "spike_count" if units == "spikes" else "firing_rate"
    smoothed.attrs = dict(
        monkey=monkey,
        session_date=date,
        roi=roi,
        analysis_roi=analysis_roi,
        method=args.method,
        sigma_ms=args.sigma,
        sampling_interval_ms=args.downsample_ms,
        spike_window_start_ms=min_timestamp,
        analysis_window_start_ms=min_timestamp,
        analysis_window_end_ms=max_timestamp,
        boundary_correction="none",
        units=units,
    )
    if "gaussian" in args.method:
        smoothed.attrs.update(
            spike_window_end_event="code_34_exclusive",
            reward_timestamp_file=reward_path.name,
        )
    else:
        smoothed.attrs["spike_window_end_ms"] = max_timestamp
    smoothed.time.attrs["units"] = "ms"
    smoothed.to_netcdf(output_path)
    report(f"{date} {roi}: complete", completed=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parent / "neural_data/spike_data"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Default: NEURAL_DATA/{method}_{sigma}ms, alongside spike_data"
    )
    parser.add_argument(
        "--reward-dir", type=Path,
        help="Code-34 arrays for Gaussian methods; default: NEURAL_DATA/behavioral_timestamps",
    )
    parser.add_argument("--monkey", choices=("M1", "M2"), help="Default: both monkeys")
    parser.add_argument(
        "--session-dates", nargs="+", help="DDMMYYYY; requires --monkey"
    )
    parser.add_argument(
        "--roi", nargs="+", choices=("V4", "TEO"), default=["V4", "TEO"]
    )
    parser.add_argument(
        "--method",
        default="gaussian",
        choices=("gaussian", "gaussian_ep", "window_count", "raw_window_count"),
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=25,
        help="Gaussian sigma or full count-window width, ms",
    )
    parser.add_argument(
        "--downsample-ms", type=int, default=1, help="Saved sample spacing, ms"
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Independent session/ROI processes; 1 runs serially",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.sigma) or args.sigma <= 0 or args.downsample_ms <= 0:
        parser.error("Sigma and saved sample spacing must be positive")
    if args.n_jobs < 1:
        parser.error("--n-jobs must be positive")
    if args.session_dates and not args.monkey:
        parser.error("--session-dates requires --monkey")
    sessions = set()
    for path in args.data_dir.glob("M*_????????_*_spike_timestamps.xr"):
        match = re.fullmatch(
            r"(M[12])_(\d{8})_(V4|TEO)_spike_timestamps\.xr", path.name
        )
        if match:
            sessions.add(match.group(1, 2))
    if args.monkey:
        sessions = {
            (monkey, date) for monkey, date in sessions if monkey == args.monkey
        }
    if args.session_dates:
        available_dates = {date for _, date in sessions}
        if not set(args.session_dates) <= available_dates:
            parser.error("Requested session dates are not available in --data-dir")
        sessions = {
            (monkey, date) for monkey, date in sessions if date in args.session_dates
        }
    if not sessions:
        parser.error("No M1/M2 *_spike_timestamps.xr files found in --data-dir")

    data_root = args.data_dir.parent if args.data_dir.name == "spike_data" else args.data_dir
    args.reward_dir = args.reward_dir or data_root / "behavioral_timestamps"
    output_dir = args.output_dir or data_root / "{}_{:g}ms".format(
        args.method, args.sigma
    )
    if output_dir.resolve() == args.data_dir.resolve():
        parser.error("Output directory must differ from the raw-data directory")
    output_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for monkey, date in sorted(sessions):
        prefix = "{}_{}".format(monkey, date)
        if "gaussian" in args.method:
            reward_path = args.reward_dir / f"{prefix}_reward_signal.npy"
            if not reward_path.is_file():
                raise FileNotFoundError(reward_path)
        paths = {
            roi: args.data_dir / "{}_{}_spike_timestamps.xr".format(prefix, roi)
            for roi in ("V4", "TEO")
        }
        if all(path.is_file() for path in paths.values()):
            with xr.open_dataarray(paths["V4"]) as v4, xr.open_dataarray(
                paths["TEO"]
            ) as teo:
                if not np.array_equal(v4.trials.values, teo.trials.values):
                    raise ValueError(
                        "{}: V4 and TEO ordered trial labels disagree".format(prefix)
                    )

        for roi in dict.fromkeys(args.roi):
            if not paths[roi].is_file():
                raise FileNotFoundError(paths[roi])
            output_path = output_dir / "{}_{}.xr".format(prefix, roi)
            if output_path.exists() and not args.overwrite:
                raise FileExistsError(
                    "{} already exists; use --overwrite".format(output_path)
                )
            jobs.append((monkey, date, roi))

    process = partial(process_session, args=args, output_dir=output_dir)
    run_jobs(
        process,
        jobs,
        args.n_jobs,
        report_status=True,
        progress_label="overall preprocessing",
        total_subsamples={
            monkey: sum(job[0] == monkey for job in jobs)
            for monkey in sorted({job[0] for job in jobs})
        },
    )
    print(f"Saved preprocessed sessions to {output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
