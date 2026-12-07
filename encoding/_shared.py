"""Data loading, cross-validation, scoring, and file I/O for tensor models."""

import json
import multiprocessing as mp
import os
import re
import signal
from pathlib import Path
from queue import Empty

import numpy as np
import pandas as pd
import xarray as xr
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from exp_info import ROI_ORDER, get_roi_map

ROOT = Path(__file__).resolve().parents[1]
N_OBJECTS = 8
N_POSITIONS = 2
N_STIMULI = N_OBJECTS * (
    N_OBJECTS - 1
)  # 56 ordered pairs, excluding identical objects.
METRICS = ("R2_full_tensor", "R2_stim_tensor")
MIN_REPETITIONS, MAX_FOLDS = 2, 3
VARIANTS = ("full", "baseline-subtracted")
DEFAULT_VARIANT = "baseline-subtracted"
_progress_update = None
DATA_KEYS = (
    "data_dir",
    "category_path",
    "analysis_start",
    "analysis_end",
    "downsample_ms",
    "window_start",
    "window_end",
)


def add_data_arguments(parser):
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        default=DEFAULT_VARIANT,
        help="Response variant (default: %(default)s; use full for raw rates)",
    )
    parser.add_argument(
        "--baseline-window",
        nargs=2,
        type=int,
        default=[-200, -50],
        metavar=("START", "END"),
        help="Inclusive training-only baseline window in ms (default: -200 -50; baseline-subtracted only)",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "neural_data/gaussian_25ms"
    )
    parser.add_argument(
        "--category-path", type=Path, default=ROOT / "neural_data/metadata/category.nc"
    )
    parser.add_argument("--monkey", choices=("M1", "M2"))
    parser.add_argument(
        "--session-dates", nargs="+", help="DDMMYYYY; requires --monkey"
    )
    parser.add_argument(
        "--roi", nargs="+", choices=("V4", "TEO"), default=["V4", "TEO"]
    )
    parser.add_argument("--analysis-start", type=int, default=-200)
    parser.add_argument("--analysis-end", type=int, default=450)
    parser.add_argument(
        "--downsample-ms",
        type=int,
        default=10,
        help="Select saved rate samples at this spacing in ms; no averaging/interpolation",
    )
    parser.add_argument("--window-start", type=int, default=0)
    parser.add_argument("--window-end", type=int, default=450)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output/factorized_encoding"
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Independent session/ROI processes; 1 runs serially",
    )
    parser.add_argument("--overwrite", action="store_true")


def validate_data_arguments(args):
    if args.n_jobs < 1:
        raise ValueError("--n-jobs must be positive")
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated and args.n_jobs > int(allocated):
        raise ValueError(
            f"--n-jobs {args.n_jobs} exceeds SLURM_CPUS_PER_TASK={allocated}; "
            "reduce --n-jobs or request a larger Slurm CPU allocation"
        )
    if args.session_dates and not args.monkey:
        raise ValueError("--session-dates requires --monkey")
    if args.downsample_ms < 1 or args.analysis_start >= args.analysis_end:
        raise ValueError(
            "Require positive --downsample-ms and analysis-start < analysis-end"
        )
    if (args.analysis_end - args.analysis_start) % args.downsample_ms:
        raise ValueError("Analysis interval must be divisible by --downsample-ms")
    if (
        not args.analysis_start
        <= args.window_start
        < args.window_end
        <= args.analysis_end
    ):
        raise ValueError("Scoring window must lie within the fitting interval")
    times = np.arange(args.analysis_start, args.analysis_end + 1, args.downsample_ms)
    if args.window_start not in times or args.window_end not in times:
        raise ValueError("Scoring window endpoints must be on the selected time grid")
    if args.variant == "baseline-subtracted":
        start, end = args.baseline_window
        if not (
            args.analysis_start <= start < end < 0
            and end <= args.analysis_end
            and ((times >= start) & (times <= end)).any()
        ):
            raise ValueError(
                "Baseline window must be pre-stimulus and covered by loaded samples"
            )


def variant_name(value):
    """Validate the variant name from an argument or saved configuration."""
    if isinstance(value, dict):
        value = value.get("variant")
    if value not in VARIANTS:
        raise ValueError(f"Unknown variant: {value}; expected one of {VARIANTS}")
    return str(value)


def fold_baseline(data, conditions, fold, window):
    """One scalar/neuron: trial-weighted mean of training pre-stimulus rates."""
    start, end = window
    time = data.time.values
    pre = (time >= start) & (time <= end)
    assert (
        start < end < 0 and time.min() <= start and time.max() >= end and pre.any()
    ), "Missing pre-stimulus baseline window"
    training = np.ones(data.sizes["trials"], dtype=bool)
    targets = []
    for label in conditions.values:
        indices = np.flatnonzero(data.trials.values == label)
        assert fold < len(indices), "Missing heldout repetition"
        targets.append(indices[fold])
    training[targets] = False
    assert not training[targets].any() and training.sum() == len(training) - len(
        conditions
    )
    baseline = data.values[training][:, :, pre].mean(axis=(0, 2))
    assert baseline.shape == (data.sizes["neuron"],) and np.isfinite(baseline).all()
    return baseline


def prepare_fold_data(data, conditions, fold, configuration):
    """Display/evaluate baseline-subtracted rates using the same training scalar."""
    if variant_name(configuration) != "baseline-subtracted":
        return data, None
    baseline = fold_baseline(data, conditions, fold, configuration["baseline_window"])
    return data - baseline[None, :, None], baseline


def session_jobs(args):
    validate_data_arguments(args)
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
    jobs = [(m, d, r) for m, d in sorted(sessions) for r in dict.fromkeys(args.roi)]
    missing = [
        args.data_dir / f"{m}_{d}_{r}.xr"
        for m, d, r in jobs
        if not (args.data_dir / f"{m}_{d}_{r}.xr").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing requested ROI file(s): {missing}")
    return jobs


def load_conditions(path):
    with xr.open_dataarray(path) as category:
        category = category.load()
    if set(category.dims) != {"front", "back"}:
        raise ValueError("category.nc must have front/back dimensions")
    category = category.transpose("front", "back")
    if category.shape != (N_OBJECTS, N_OBJECTS):
        raise ValueError(f"category.nc must be {N_OBJECTS} x {N_OBJECTS}")
    if not np.array_equal(category.front.values, category.back.values):
        raise ValueError("Front/back coordinates must contain the same ordered objects")
    if pd.isna(category.values).any() or len(pd.unique(category.values.ravel())) != 64:
        raise ValueError("All 64 category labels must be nonmissing and unique")
    front, back = np.nonzero(~np.eye(N_OBJECTS, dtype=bool))
    labels = category.values[front, back]
    return xr.DataArray(
        labels,
        dims="condition",
        coords={
            "condition": labels,
            "front_index": ("condition", front),
            "back_index": ("condition", back),
        },
    )


def load_session_data(args, job, conditions):
    """Select physical time coordinates after opening the prepared rate file."""
    monkey, session, roi = job
    path = args.data_dir / f"{monkey}_{session}_{roi}.xr"
    times = np.arange(args.analysis_start, args.analysis_end + 1, args.downsample_ms)
    with xr.open_dataarray(path) as source:
        neuron_dims = [d for d in source.dims if "neuron" in d]
        if len(neuron_dims) != 1 or set(source.dims) != {
            "trials",
            neuron_dims[0],
            "time",
        }:
            raise ValueError(
                f"{path}: expected processed trials x neurons x time rates"
            )
        if not source.sizes[neuron_dims[0]]:
            raise ValueError(f"{path}: no neurons")
        if (
            not source.get_index("time").is_unique
            or not source.get_index("time").is_monotonic_increasing
        ):
            raise ValueError(f"{path}: time coordinates must be unique and increasing")
        data = source.isel(
            trials=np.flatnonzero(source.trials.isin(conditions.values).values)
        )
        try:
            data = (
                data.sel(time=times).transpose("trials", neuron_dims[0], "time").load()
            )
        except KeyError as exc:
            raise ValueError(
                f"{path}: missing requested {times[0]}..{times[-1]} ms samples; "
                "no interpolation or silent interval cropping"
            ) from exc
    if neuron_dims[0] != "neuron":
        data = data.rename({neuron_dims[0]: "neuron"})
    data = data.astype(np.float64)
    if not np.isfinite(data.values).all() or (data.values < 0).any():
        raise ValueError(
            f"{path}: nonfinite or negative rates in retained occlusion trials"
        )
    counts = repetition_counts(data, conditions)
    if counts.min() < MIN_REPETITIONS:
        raise ValueError(
            f"{path}: all {N_STIMULI} stimuli need at least two repetitions; "
            f"minimum is {counts.min()}; no stimuli are dropped"
        )
    return data, {
        "source_file": str(path.resolve()),
        "category_file": str(args.category_path.resolve()),
        "source_file_mtime_ns": path.stat().st_mtime_ns,
        "repetition_counts": counts.tolist(),
        "condition_labels": conditions.values.astype(str).tolist(),
        "n_neurons": data.sizes["neuron"],
        "time_ms": times.tolist(),
    }


def repetition_counts(data, conditions):
    return np.asarray(
        [np.count_nonzero(data.trials.values == label) for label in conditions.values]
    )


def report_progress(message):
    if _progress_update is not None:
        _progress_update(message)


def _initialize_worker(status):
    global _progress_update
    _progress_update = status.put
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threadpool_limits(limits=1)


def run_jobs(function, jobs, n_jobs, desc="Encoding sessions/ROIs"):
    global _progress_update
    workers = min(n_jobs, len(jobs))
    print(
        f"{desc}: running {len(jobs)} jobs with {workers} worker processes",
        flush=True,
    )
    with (
        threadpool_limits(limits=1),
        tqdm(total=len(jobs), desc=desc, unit="job", dynamic_ncols=True) as progress,
    ):
        if n_jobs == 1:
            _progress_update = progress.set_postfix_str
            try:
                for job in jobs:
                    function(job)
                    progress.update(1)
            finally:
                _progress_update = None
        else:
            # Set limits before spawn imports NumPy/SciPy in each worker.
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
                    workers, initializer=_initialize_worker, initargs=(status,)
                ) as pool:
                    results = pool.imap_unordered(function, jobs)
                    while True:
                        try:
                            results.next(timeout=0.1)
                        except mp.TimeoutError:
                            pass
                        except StopIteration:
                            break
                        else:
                            progress.update(1)
                        # Display only the latest worker message on the parent bar.
                        message = None
                        while True:
                            try:
                                message = status.get_nowait()
                            except Empty:
                                break
                        if message is not None:
                            progress.set_postfix_str(message)
            finally:
                status.close()
                status.join_thread()
                for name, value in previous.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value


def cv_splits(data, conditions):
    """Hold out repetition k in recording order; average the other repetitions."""
    counts = repetition_counts(data, conditions)
    if len(counts) != N_STIMULI or counts.min() < MIN_REPETITIONS:
        raise ValueError(
            f"Require all {N_STIMULI} stimuli with at least two repetitions each"
        )
    trials = [data.values[data.trials.values == label] for label in conditions.values]
    for fold in range(min(int(counts.min()), MAX_FOLDS)):
        train = np.stack(
            [values[np.arange(len(values)) != fold].mean(axis=0) for values in trials]
        )
        test = np.stack([values[fold] for values in trials])
        yield train, test


def score_prediction(prediction, heldout, window):
    """Score predictions on the target's scale: raw or baseline-subtracted.

    R2_full uses the supplied heldout tensor. R2_stim centers prediction/target
    independently across stimuli at each neuron/time.
    Never add a heldout stimulus mean to either prediction.

    prediction: The fitted encoding model's predicted firing rate (S,N,T)
    heldout: The measured firing rate from a held-out repetition (S,N,T)
    window: (T,) boolean mask selecting time points to score (default 0-450 ms)

    """
    p = np.asarray(prediction)[:, :, window]
    y = np.asarray(heldout)[:, :, window]
    pc, yc = p - p.mean(axis=0, keepdims=True), y - y.mean(axis=0, keepdims=True)
    # Reference errors: one global mean, or a stimulus mean per neuron/time.
    global_mean_reference_sse = np.sum((y - y.mean()) ** 2)
    stimulus_mean_reference_sse = np.sum(yc**2)
    return {
        "R2_full_tensor": (
            float(1 - np.sum((y - p) ** 2) / global_mean_reference_sse)
            if global_mean_reference_sse > 0
            else np.nan
        ),
        "R2_stim_tensor": (
            float(1 - np.sum((yc - pc) ** 2) / stimulus_mean_reference_sse)
            if stimulus_mean_reference_sse > 0
            else np.nan
        ),
    }


def data_configuration(args):
    config = {key: getattr(args, key) for key in DATA_KEYS}
    for key in ("data_dir", "category_path"):
        config[key] = str(config[key].resolve())
    config["variant"] = variant_name(args.variant)
    if config["variant"] == "baseline-subtracted":
        config["baseline_window"] = list(args.baseline_window)
    return config


def noise_configuration(configuration):
    config = {key: configuration[key] for key in DATA_KEYS}
    config["variant"] = variant_name(configuration)
    if config["variant"] == "baseline-subtracted":
        config["baseline_window"] = configuration["baseline_window"]
    return config


def get_output_name(config):
    name = (
        f"{Path(config['data_dir']).name}_step{config['downsample_ms']}ms"
        f"_fit{config['analysis_start']}_{config['analysis_end']}ms"
        f"_score{config['window_start']}_{config['window_end']}ms"
    )
    if "n_basis" in config:
        name += (
            f"_basis{config['n_basis']}_ridge{config['ridge']}"
            f"_restarts{config['n_restarts']}_iter{config['max_iter']}_seed{config['seed']}"
        )
        # Append objective and stationarity settings when present in the configuration.
        if "objective" in config:
            name += f"_{config['objective']}"
        if "stationarity_tolerance" in config:
            name += f"_kkt{config['stationarity_tolerance']:g}"
    if "basis_sweep" in config:
        name += "_sweep" + "-".join(map(str, config["basis_sweep"]))
        if config["include_matched"]:
            name += "_matched"
    if variant_name(config) == "baseline-subtracted":
        start, end = config["baseline_window"]
        name += f"_baseline{start}_{end}ms_baseline-subtracted"
    return name


def session_identity(job):
    monkey, session, roi = job
    return {
        "monkey": monkey,
        "session": session,
        "ROI": get_roi_map(monkey, roi),
        "source_roi": roi,
        "session_uid": f"{monkey}_{session}",
    }


def check_outputs(directory, job, overwrite):
    existing = list(directory.glob(f"{'_'.join(job)}_*"))
    if existing and not overwrite:
        raise FileExistsError(f"Outputs exist; pass --overwrite: {existing}")


def write_scores(directory, job, configuration, row, arrays, metadata, overwrite=False):
    check_outputs(directory, job, overwrite)
    directory.mkdir(parents=True, exist_ok=True)
    stem = "_".join(job)
    metadata_path = directory / f"{stem}_metadata.json"
    # Write completion metadata last so interrupted runs are not loaded.
    metadata_path.unlink(missing_ok=True)
    np.savez_compressed(directory / f"{stem}_parameters.npz", **arrays)
    pd.DataFrame([session_identity(job) | row]).to_csv(
        directory / f"{stem}_scores.csv", index=False
    )
    document = {
        "status": "complete",
        "configuration": configuration,
        **metadata,
    }
    metadata_path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")


def select_configuration(root, name=None):
    if name and (name not in VARIANTS or (root / name).is_dir()):
        return root / name
    available = []
    for directory in sorted(p for p in root.glob("*") if p.is_dir()):
        metadata = next(directory.rglob("*_metadata.json"), None)
        if metadata is not None:
            configuration = json.loads(metadata.read_text())["configuration"]
            variant = configuration.get("variant")
            # Variant shorthand selects configurations with the default analysis window.
            if configuration.get("analysis_end") != 450 or configuration.get("window_end") != 450:
                continue
            if variant in VARIANTS and (name is None or variant == name):
                available.append(directory)
    if len(available) != 1:
        raise ValueError(
            f"Select --config from {[p.name for p in available]} in {root}"
        )
    return available[0]


def load_completed_scores(root):
    rows, configuration = [], None
    for path in sorted(root.rglob("*_metadata.json")):
        meta = json.loads(path.read_text())
        if meta.get("status") != "complete":
            continue
        score_path = path.with_name(
            path.name.removesuffix("metadata.json") + "scores.csv"
        )
        frame = pd.read_csv(score_path, dtype={"session": str})
        if len(frame) != 1:
            raise ValueError(f"Expected one session-level row: {score_path}")
        row = frame.iloc[0].to_dict()
        variant = variant_name(meta["configuration"])
        if "model" in row:
            formulation = {
                "full": "raw_nonnegative",
                "baseline-subtracted": "baseline-subtracted",
            }
            if (
                meta["configuration"].get("response_formulation")
                != formulation[variant]
            ):
                raise ValueError(f"Unknown/inconsistent model variant: {path}")
            if "variant" in row and variant_name(row["variant"]) != variant:
                raise ValueError(f"Score/configuration variants differ: {path}")
            row["variant"] = variant
        if configuration is not None and meta["configuration"] != configuration:
            raise ValueError(f"Results mix numerical configurations: {root}")
        if (
            rows
            and meta["data"]["condition_labels"]
            != rows[0]["_metadata"]["data"]["condition_labels"]
        ):
            raise ValueError(f"Results use different stimulus mappings: {root}")
        configuration = meta["configuration"]
        row["_metadata"] = meta
        rows.append(row)
    if not rows:
        raise ValueError(f"No completed results in {root}")
    return pd.DataFrame(rows), configuration

