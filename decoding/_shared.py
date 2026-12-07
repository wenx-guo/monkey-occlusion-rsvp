"""Shared file handling and session/ROI execution for the decoding scripts."""

import argparse
import itertools
import multiprocessing as mp
import os
import signal
from pathlib import Path
from queue import Empty
from threading import Lock
from time import monotonic
import re
import sys
import numpy as np
import xarray as xr
from threadpoolctl import threadpool_limits
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
IO_LOCK = (
    Lock()
)  # netCDF/HDF5 libraries need serialized access, even to separate files.
_process_status = None


def stimulus_pairs(category):
    """List front-only and back-only pairs directly from the category.nc grid.

    Exclude isolated objects on the diagonal and pairs where both objects differ.
    Preserve category order, with each unordered stimulus pair counted once.
    """
    pairs = {}
    for component, fixed_dimension in (
        ("front_dif_only", "back"),
        ("back_dif_only", "front"),
    ):
        ordered = []
        for obj in category[fixed_dimension].values:
            group = category.sel({fixed_dimension: obj})
            # A diagonal entry is an isolated object, not an occlusion condition.
            varying_dimension = "front" if fixed_dimension == "back" else "back"
            ids = group.where(group[varying_dimension] != obj, drop=True).values
            ordered.extend(itertools.combinations(ids, 2))
        seen, unique = set(), []
        for pair in ordered:
            key = tuple(sorted(pair))
            if key not in seen:
                seen.add(key)
                unique.append(pair)
        if len(unique) != 168:
            raise ValueError(
                f"{component}: expected 168 pairs from the 8 x 8 category.nc grid"
            )
        pairs[component] = unique
    return pairs


def add_analysis_arguments(parser):
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "neural_data/gaussian_25ms"
    )
    parser.add_argument(
        "--category-path", type=Path, default=ROOT / "neural_data/metadata/category.nc"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--monkey", choices=("M1", "M2"))
    parser.add_argument(
        "--session-dates", nargs="+", help="DDMMYYYY; requires --monkey"
    )
    parser.add_argument(
        "--roi", nargs="+", choices=("V4", "TEO"), default=["V4", "TEO"]
    )
    parser.add_argument("--match-neurons", action=argparse.BooleanOptionalAction)
    parser.add_argument("--num-subsamples", type=int, default=100)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Neuron-subsampling seed; CV/classifier seed is 42",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Independent session/ROI processes; 1 runs serially",
    )
    parser.add_argument(
        "--t-min", type=int, default=-200, help="Start time in milliseconds"
    )
    parser.add_argument(
        "--t-max", type=int, default=450, help="End time in milliseconds"
    )
    parser.add_argument("--overwrite", action="store_true")


def session_jobs(args, *, times=None):
    if args.session_dates and not args.monkey:
        raise ValueError("--session-dates requires --monkey")
    if args.n_jobs < 1 or args.num_subsamples < 1:
        raise ValueError("--n-jobs and --num-subsamples must be positive")
    if args.t_min > args.t_max or (
        times is None and (args.t_min % 10 or args.t_max % 10)
    ):
        raise ValueError("Time bounds must be ordered multiples of 10 ms")
    sessions = set()
    for path in args.data_dir.glob("M*_????????_*.xr"):
        match = re.fullmatch(r"(M[12])_(\d{8})_(V4|TEO)\.xr", path.name)
        if match:
            sessions.add(match.group(1, 2))
    if args.monkey:
        sessions = {(m, d) for m, d in sessions if m == args.monkey}
    if args.session_dates:
        missing = set(args.session_dates) - {d for _, d in sessions}
        if missing:
            raise ValueError("Unavailable sessions: " + ", ".join(sorted(missing)))
        sessions = {(m, d) for m, d in sessions if d in args.session_dates}
    if not sessions:
        raise ValueError(f"No processed M1/M2 firing-rate files in {args.data_dir}")
    jobs, total_subsamples = [], {}
    for monkey, date in sorted(sessions):
        counts, labels = {}, {}
        rois = ("V4", "TEO") if args.match_neurons else tuple(dict.fromkeys(args.roi))
        with IO_LOCK:
            for roi in rois:
                path = args.data_dir / f"{monkey}_{date}_{roi}.xr"
                with xr.open_dataarray(path, decode_timedelta=False) as data:
                    counts[roi] = data.shape[1]
                    labels[roi] = data.trials.values.copy()
                    if times is not None and roi in args.roi:
                        select_rate_times(data, times, path)
        if len(labels) == 2 and not np.array_equal(labels["V4"], labels["TEO"]):
            raise ValueError(f"{monkey} {date}: V4/TEO trial labels disagree")
        for roi in dict.fromkeys(args.roi):
            target_n = min(counts.values()) if args.match_neurons else counts[roi]
            jobs.append((monkey, date, roi, target_n))
            n_samples = args.num_subsamples if counts[roi] > target_n else 1
            total_subsamples[monkey] = total_subsamples.get(monkey, 0) + n_samples
    return jobs, total_subsamples


def select_rate_times(data, times, path):
    """Preprocessing supplies regularly sampled time coordinates in milliseconds."""
    native_ms = float(np.diff(data.time.values)[0])
    if len(times) > 1 and times[1] - times[0] < native_ms:
        raise ValueError(
            f"{path}: requested {times[1] - times[0]:g} ms sampling is finer than "
            f"the preprocessed {native_ms:g} ms sampling"
        )
    selected = data.sel(time=times)
    selected.attrs["preprocessed_sampling_interval_ms"] = native_ms
    return selected


def load_rates(path, times, stimuli=None):
    with IO_LOCK:
        with xr.open_dataarray(path, decode_timedelta=False) as data:
            if stimuli is not None:
                data = data.isel(
                    trials=np.flatnonzero(data.trials.isin(stimuli).values)
                )
            data = select_rate_times(data, times, path).load()
    neuron_dim = next(d for d in data.dims if "neuron" in d)
    data = data.transpose("trials", neuron_dim, "time")
    if not np.isfinite(data.values).all():
        raise ValueError(
            f"{path}: nonfinite firing rates in {times[0]}..{times[-1]} ms; "
            "recording coverage is insufficient. Adjust the interval; no trials are dropped."
        )
    return data


def neuron_subsets(data, target_n, args, date, roi, analysis):
    current_n = data.shape[1]
    if current_n == target_n:
        yield data
        return
    if analysis == "ctd":
        rng = np.random.default_rng(args.seed)
        indices = [
            np.sort(rng.choice(current_n, target_n, replace=False))
            for _ in range(args.num_subsamples)
        ]
    else:
        # Derive a reproducible subsampling seed from the session date and ROI.
        key = date + "_" + roi
        base_seed = args.seed + sum((i + 1) * ord(ch) for i, ch in enumerate(key))
        indices = [
            np.sort(
                np.random.default_rng(base_seed + i).choice(
                    current_n, target_n, replace=False
                )
            )
            for i in range(args.num_subsamples)
        ]
    for index in indices:
        yield data.isel({data.dims[1]: index})


def _initialize_process(status):
    global _process_status
    _process_status = status
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threadpool_limits(limits=1)


def _run_process_job(task):
    function, job, report_status = task
    key = tuple(job[:3])
    completed_steps = 0
    last_report = 0.0
    last_message = ""

    def report(message, completed=0):
        nonlocal completed_steps, last_report, last_message
        completed_steps += completed
        last_message = message
        now = monotonic()
        if now - last_report >= 1:
            _process_status.put((key, message, completed_steps))
            last_report = now

    if report_status:
        function(job, report)
    else:
        function(job)
    return key, last_message, completed_steps


def run_jobs(
    function,
    jobs,
    n_jobs,
    *,
    total_subsamples,
    report_status=False,
    progress_label="overall decoding",
):
    monkeys = sorted({job[0] for job in jobs})
    progress = {
        monkey: tqdm(
            total=sum(job[0] == monkey for job in jobs),
            desc=monkey if report_status else f"{monkey} sessions/ROIs",
            unit="job",
            position=i,
            dynamic_ncols=True,
            disable=not sys.stderr.isatty(),
            bar_format=(
                "{desc}: {n_fmt}/{total_fmt} saved [{elapsed}]{postfix}"
                if report_status
                else None
            ),
        )
        for i, monkey in enumerate(monkeys)
    }
    completed_steps = {monkey: 0 for monkey in monkeys}
    last_report = {monkey: 0.0 for monkey in monkeys}

    def update_status(monkey, message, completed=0):
        completed_steps[monkey] += completed
        percent = 100 * completed_steps[monkey] / total_subsamples[monkey]
        progress[monkey].set_postfix_str(
            f"{progress_label}: {percent:.1f}% | {message}",
            refresh=False,
        )
        now = monotonic()
        if now - last_report[monkey] >= 1:
            progress[monkey].refresh()
            last_report[monkey] = now

    def execute(job):
        if report_status:

            def report(message, completed=0):
                update_status(job[0], message, completed)

            result = function(job, report)
        else:
            result = function(job)
        progress[job[0]].update(1)
        return result

    try:
        with threadpool_limits(limits=1):
            if n_jobs == 1:
                for job in jobs:
                    execute(job)
            elif jobs:
                steps_by_job = {}
                finished = set()
                latest_messages = {}

                def read_status(event):
                    key, message, total = event
                    if key not in finished:
                        latest_messages[key] = message
                        previous = steps_by_job.get(key, 0)
                        update_status(key[0], message, total - previous)
                        steps_by_job[key] = total

                # Limit numerical threads before spawn imports NumPy/SciPy.
                thread_vars = (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "BLIS_NUM_THREADS",
                )
                previous = {name: os.environ.get(name) for name in thread_vars}
                context = mp.get_context("spawn")
                status = context.Queue()
                try:
                    os.environ.update(dict.fromkeys(thread_vars, "1"))
                    with context.Pool(
                        min(n_jobs, len(jobs)),
                        initializer=_initialize_process,
                        initargs=(status,),
                    ) as pool:
                        tasks = [(function, job, report_status) for job in jobs]
                        results = pool.imap_unordered(_run_process_job, tasks)
                        while True:
                            try:
                                event = results.next(timeout=0.1)
                            except mp.TimeoutError:
                                pass
                            except StopIteration:
                                break
                            else:
                                if report_status:
                                    read_status(event)
                                finished.add(event[0])
                                progress[event[0][0]].update(1)
                                for key, message in latest_messages.items():
                                    if key[0] == event[0][0] and key not in finished:
                                        update_status(key[0], message)
                                        break
                            while True:
                                try:
                                    event = status.get_nowait()
                                except Empty:
                                    break
                                if report_status:
                                    read_status(event)
                            now = monotonic()
                            for monkey, bar in progress.items():
                                if now - last_report[monkey] >= 1:
                                    bar.refresh()
                                    last_report[monkey] = now
                finally:
                    status.close()
                    status.join_thread()
                    for name, value in previous.items():
                        if value is None:
                            os.environ.pop(name, None)
                        else:
                            os.environ[name] = value
    finally:
        for bar in progress.values():
            bar.close()


def check_output(path, overwrite):
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; use --overwrite to replace")
    path.parent.mkdir(parents=True, exist_ok=True)


def save_array(data, path):
    with IO_LOCK:
        data.to_netcdf(path)
