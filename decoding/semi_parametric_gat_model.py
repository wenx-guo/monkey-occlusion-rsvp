"""Free-envelope Gaussian model of session-level temporal-generalization matrices."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
from tqdm import tqdm
import xarray as xr

from exp_info import get_roi_map
from ._shared import ROOT


def empty_envelope_summary():
    return {
        "envelope_peak_time_ms": np.nan,
        "envelope_peak_value": np.nan,
        "envelope_peak_at_window_boundary": False,
    }


def summarize_envelope(time, envelope):
    """Summarize the envelope peak over the full analysis window.

    Envelope peak times use the first maximal sample, including pre-stimulus
    times when present. Peak values describe a(t), not decoding accuracy.
    """
    time = np.asarray(time, dtype=float)
    envelope = np.asarray(envelope, dtype=float)
    if (
        time.ndim != 1
        or envelope.shape != time.shape
        or time.size == 0
        or not np.isfinite(time).all()
        or not np.isfinite(envelope).all()
        or np.any(np.diff(time) <= 0)
        or np.any(envelope < 0)
    ):
        raise ValueError(
            "Expected a finite, nonnegative envelope on increasing time samples"
        )
    peak_index = int(np.argmax(envelope))
    peak_value = float(envelope[peak_index])
    summary = empty_envelope_summary()
    summary.update(
        envelope_peak_time_ms=float(time[peak_index]),
        envelope_peak_value=peak_value,
        envelope_peak_at_window_boundary=bool(
            envelope[0] == peak_value or envelope[-1] == peak_value
        ),
    )
    return summary


def create_gaussian_temporal_similarity(time, sigma):
    t1, t2 = np.meshgrid(time, time, indexing="ij")
    return np.exp(-((t1 - t2) ** 2) / (2 * sigma**2))


def make_difference_matrix(n_time):
    """Return the second-difference operator for equally spaced time samples."""
    D = np.zeros((n_time - 2, n_time))
    for i in range(n_time - 2):
        D[i, i] = 1
        D[i, i + 1] = -2
        D[i, i + 2] = 1
    return D


def model_residuals(params, Y, time, D, lambda_env):
    envelope, sigma = params[:-1], params[-1]
    kernel = create_gaussian_temporal_similarity(time, sigma)
    residuals = [(np.outer(envelope, envelope) * kernel - Y).ravel()]  # T^2
    if lambda_env > 0:
        # Second differences penalize changes in slope, discouraging noisy wiggles.
        # Constant or linear envelopes have zero penalty.
        residuals.append(np.sqrt(lambda_env) * (D @ envelope))  # T-2
    return np.concatenate(residuals)


def fit_gat_model(Y, time, envelope0, sigma0, lambda_env=10.0):
    """Fit an already symmetrized, chance-subtracted matrix from one start."""
    n_time = len(time)
    dt = np.median(np.diff(time))
    D = make_difference_matrix(n_time) if lambda_env > 0 else None
    opt = least_squares(
        model_residuals,
        x0=np.concatenate([envelope0, [sigma0]]),
        bounds=(
            np.concatenate([np.zeros(n_time), [dt / 2]]),
            np.full(n_time + 1, np.inf),
        ),  # envelope: non-negative; sigma: > dt / 2
        args=(Y, time, D, lambda_env),
        method="trf",
        loss="linear",
        max_nfev=10000,
        x_scale="jac",
    )
    envelope, sigma = opt.x[:-1], float(opt.x[-1])
    predicted = np.outer(envelope, envelope) * create_gaussian_temporal_similarity(
        time, sigma
    )
    rss = float(np.sum((Y - predicted) ** 2))  # residual sum of squares
    ss_tot = float(np.sum((Y - np.mean(Y)) ** 2))
    penalty = float(lambda_env * np.sum((D @ envelope) ** 2)) if D is not None else 0.0
    return {
        "envelope": envelope,
        "sigma_ms": sigma,
        "rss": rss,
        "rmse": float(np.sqrt(rss / Y.size)),
        "r2": 1 - rss / ss_tot if ss_tot > 0 else np.nan,
        "smoothness_penalty": penalty,
        "objective": 2 * float(opt.cost),
        "success": bool(opt.success),
        "status": int(opt.status),
        "message": str(opt.message),
        "nfev": int(opt.nfev),
        "njev": int(opt.njev) if opt.njev is not None else 0,
        "optimality": float(opt.optimality),
        "sigma_at_lower_bound": bool(opt.active_mask[-1] == -1),
        "n_envelope_at_lower_bound": int(np.sum(opt.active_mask[:-1] == -1)),
    }


def fit_start(job):
    case_index, restart, Y, time, envelope0, sigma0, lambda_env = job
    started = perf_counter()
    try:
        with threadpool_limits(limits=1):
            result = fit_gat_model(Y, time, envelope0, sigma0, lambda_env)
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        result = {
            "success": False,
            "status": -999,
            "message": str(exc),
            "objective": np.nan,
            "sigma_ms": np.nan,
        }
    result["fit_seconds"] = perf_counter() - started
    result["sigma_initial_ms"] = sigma0
    return case_index, restart, result


def save_session_fit(case, results, output_dir, seed, lambda_env):
    results = sorted(results, key=lambda item: item[0])
    meta = case["metadata"]
    rows = [
        dict(
            meta,
            seed=seed,
            restart=restart,
            lambda_env=lambda_env,
            **{k: v for k, v in result.items() if k != "envelope"},
        )
        for restart, result in results
    ]
    restarts = pd.DataFrame(rows)
    restarts.to_csv(output_dir / "restarts" / f"{case['stem']}.csv", index=False)
    converged = [
        (restart, result)
        for restart, result in results
        if result["success"] and np.isfinite(result["objective"])
    ]
    summary = dict(
        meta,
        seed=seed,
        n_starts=len(results),
        n_converged=len(converged),
        lambda_env=lambda_env,
        time_start_ms=float(case["time"][0]),
        time_stop_ms=float(case["time"][-1]),
        time_step_ms=10.0,
        success=bool(converged),
        fit_file="",
    )
    summary.update(empty_envelope_summary())
    if not converged:
        summary.update(
            sigma_ms=np.nan, message="No converged starts; inspect restart diagnostics"
        )
        return summary, restarts

    restart, best = min(converged, key=lambda item: (item[1]["objective"], item[0]))
    summary.update(
        {k: v for k, v in best.items() if k not in ("envelope", "sigma_initial_ms")}
    )
    near = [
        result["sigma_ms"]
        for _, result in converged
        if result["objective"] <= 1.01 * best["objective"]
    ]
    summary.update(
        best_restart=restart,
        n_near_optimal_1pct=len(near),
        sigma_near_optimal_min_ms=float(np.min(near)),
        sigma_near_optimal_max_ms=float(np.max(near)),
        sigma_exceeds_window=bool(best["sigma_ms"] > np.ptp(case["time"])),
    )
    summary["fit_file"] = f"fits/{case['stem']}.nc"
    envelope = best["envelope"]
    kernel = create_gaussian_temporal_similarity(case["time"], best["sigma_ms"])
    summary.update(summarize_envelope(case["time"], envelope))
    predicted = np.outer(envelope, envelope) * kernel + 0.5
    symmetric = 0.5 * (case["empirical"] + case["empirical"].T)
    restart_envelopes = np.full((len(results), len(case["time"])), np.nan)
    for index, result in results:
        if "envelope" in result:
            restart_envelopes[index] = result["envelope"]
    ds = xr.Dataset(
        {
            "empirical": (("time_1", "time_2"), case["empirical"]),
            "empirical_symmetric": (("time_1", "time_2"), symmetric),
            "fit_target": (("time_1", "time_2"), symmetric - 0.5),
            "predicted": (("time_1", "time_2"), predicted),
            "residual": (("time_1", "time_2"), symmetric - predicted),
            "envelope": ("time_1", envelope),
            "kernel": (("time_1", "time_2"), kernel),
            "restart_envelope": (("restart", "time_1"), restart_envelopes),
            "restart_sigma_ms": ("restart", restarts.sigma_ms.to_numpy()),
            "restart_objective": ("restart", restarts.objective.to_numpy()),
            "restart_success": ("restart", restarts.success.to_numpy(dtype=np.int8)),
        },
        coords={
            "time_1": case["time"],
            "time_2": case["time"],
            "restart": np.arange(len(results)),
        },
        attrs={
            k: int(v) if isinstance(v, (bool, np.bool_)) else v
            for k, v in summary.items()
        },
    )
    ds.attrs["chance_level"] = 0.5
    ds.time_1.attrs["units"] = "ms"
    ds.time_2.attrs["units"] = "ms"
    ds.to_netcdf(output_dir / summary["fit_file"])
    return summary, restarts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT
        / "output/cross_temporal_decoding/linear_discriminant/neuron_matched",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "output/semi_parametric_gat_model/linear_discriminant/neuron_matched",
    )
    parser.add_argument("--monkey", choices=("M1", "M2"))
    parser.add_argument("--session-dates", nargs="+")
    parser.add_argument(
        "--n-starts", type=int, default=36, help="Includes the canonical initialization"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lambda-env", type=float, default=10.0)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Independent fitting-start processes; 1 runs serially",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.n_starts < 1 or args.n_jobs < 1 or args.seed < 0:
        parser.error("--n-starts/--n-jobs must be positive and --seed nonnegative")
    if not np.isfinite(args.lambda_env) or args.lambda_env < 0:
        parser.error("--lambda-env must be finite and nonnegative")
    if args.session_dates and not args.monkey:
        parser.error("--session-dates requires --monkey")

    paths = []
    pattern = r"(M[12])_(\d{8})_(V4|TEO)_(front_dif_only|back_dif_only)\.xr"
    for path in sorted(args.input_dir.glob("M*_????????_*.xr")):
        match = re.fullmatch(pattern, path.name)
        if not match:
            continue
        monkey, date, roi, component = match.groups()
        if args.monkey and monkey != args.monkey:
            continue
        if args.session_dates and date not in args.session_dates:
            continue
        paths.append((path, monkey, date, roi, component))
    if not paths:
        raise FileNotFoundError(f"No selected GAT files in {args.input_dir}")
    if args.session_dates:
        missing = set(args.session_dates) - {date for _, _, date, _, _ in paths}
        if missing:
            raise ValueError(f"Unavailable session dates: {sorted(missing)}")
    output_paths = [
        args.output_dir / name
        for name in (
            "session_fits.csv",
            "fit_restarts.csv",
            "front_back_stats.csv",
            "region_stats.csv",
            "paired_sigma_values.csv",
        )
    ]
    for path, *_ in paths:
        output_paths.extend(
            [
                args.output_dir / "fits" / f"{path.stem}.nc",
                args.output_dir / "restarts" / f"{path.stem}.csv",
            ]
        )
    for path in output_paths:
        if path.exists() and not args.overwrite:
            raise FileExistsError(
                f"{path} exists; use --overwrite or another --output-dir"
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for directory in ("fits", "restarts"):
        (args.output_dir / directory).mkdir(exist_ok=True)

    cases, jobs = [], []
    reference_time = None
    for path, monkey, date, roi, component in paths:
        with xr.open_dataarray(path) as data:
            expected = dict(
                classifier="linear_discriminant",
                population="neuron_matched",
                monkey=monkey,
                session_date=date,
                roi=roi,
            )
            for key, value in expected.items():
                if data.attrs.get(key) != value:
                    raise ValueError(
                        f"{path}: expected {key}={value!r}; found {data.attrs.get(key)!r}"
                    )
            if (
                data.sizes.get("stim_pair") != 168
                or "stim_pair" not in data.coords
                or len(np.unique(data.stim_pair.values)) != 168
            ):
                raise ValueError(
                    f"{path}: expected 168 distinct labeled stimulus pairs; averaged GATs are not accepted"
                )
            time = np.asarray(data.time_1.values, dtype=float)
            if (
                len(time) < 3
                or not np.array_equal(time, data.time_2.values)
                or not np.all(np.diff(time) == 10)
            ):
                raise ValueError(
                    f"{path}: expected identical train/test axes on a 10-ms grid"
                )
            if reference_time is not None and not np.array_equal(time, reference_time):
                raise ValueError("All selected GATs must use the same time interval")
            reference_time = time
            metadata = dict(
                monkey=monkey,
                session_date=date,
                roi=roi,
                roi_label=get_roi_map(monkey, roi),
                component=component,
                classifier=data.attrs["classifier"],
                population=data.attrs["population"],
            )
            # Retain every stimulus pair; missing cells must not be silently omitted.
            data = data.mean("stim_pair", skipna=False)
            empirical = np.asarray(
                data.transpose("time_1", "time_2").values, dtype=float
            )
        if not np.isfinite(empirical).all():
            raise ValueError(f"{path}: nonfinite empirical GAT values")
        Y = 0.5 * (empirical + empirical.T) - 0.5
        envelope0 = np.sqrt(np.clip(np.diag(Y), 0, None))
        if np.all(envelope0 == 0):
            envelope0 = np.full(len(time), 1e-3)
        sigma0 = 5 * np.median(np.diff(time))
        # Reset the seed per matrix so initialization is independent of file selection.
        rng = np.random.default_rng(args.seed)
        initializations = [(envelope0.copy(), sigma0)]
        for _ in range(1, args.n_starts):
            envelope = np.clip(
                envelope0 * np.exp(rng.normal(0, 0.15, size=envelope0.shape)), 0, None
            )
            sigma = max(5.0, float(sigma0 * np.exp(rng.normal(0, 0.35))))
            initializations.append((envelope, sigma))
        case_index = len(cases)
        cases.append(
            dict(stem=path.stem, metadata=metadata, empirical=empirical, time=time)
        )
        for restart, (envelope, sigma) in enumerate(initializations):
            jobs.append(
                (case_index, restart, Y, time, envelope, sigma, args.lambda_env)
            )

    if args.overwrite:
        for path in output_paths:
            if path.exists():
                path.unlink()

    monkeys = sorted({case["metadata"]["monkey"] for case in cases})
    progress = {
        monkey: tqdm(
            total=sum(case["metadata"]["monkey"] == monkey for case in cases)
            * args.n_starts,
            desc=f"{monkey} GAT",
            position=i,
            dynamic_ncols=True,
            disable=not sys.stderr.isatty(),
            bar_format="{desc}: {n_fmt}/{total_fmt} starts [{elapsed}]{postfix}",
        )
        for i, monkey in enumerate(monkeys)
    }
    results = [[] for _ in cases]
    summaries, restart_tables = [], []
    thread_vars = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    )
    previous = {name: os.environ.get(name) for name in thread_vars}
    os.environ.update(dict.fromkeys(thread_vars, "1"))
    executor = None
    try:
        if args.n_jobs == 1:
            iterator = jobs
        else:
            executor = ProcessPoolExecutor(
                max_workers=min(args.n_jobs, len(jobs)),
                mp_context=mp.get_context("spawn"),
            )
            futures = {executor.submit(fit_start, job) for job in jobs}
            iterator = as_completed(futures)
        for item in iterator:
            if args.n_jobs == 1:
                case_index, restart, result = fit_start(item)
            else:
                case_index, restart, result = item.result()
                futures.remove(item)
            case = cases[case_index]
            meta = case["metadata"]
            results[case_index].append((restart, result))
            bar = progress[meta["monkey"]]
            bar.set_postfix_str(
                f"{meta['session_date']} {meta['roi']} {meta['component'].split('_')[0]} {len(results[case_index])}/{args.n_starts} done",
                refresh=False,
            )
            bar.update(1)
            if len(results[case_index]) == args.n_starts:
                summary, restarts = save_session_fit(
                    case,
                    results[case_index],
                    args.output_dir,
                    args.seed,
                    args.lambda_env,
                )
                summaries.append(summary)
                restart_tables.append(restarts)
                state = (
                    f"sigma={summary['sigma_ms']:.2f} ms, R2={summary['r2']:.3f}"
                    if summary["success"]
                    else "NO CONVERGED FIT"
                )
                bar.set_postfix_str(
                    f"{case['stem']}: {state} ({summary['n_converged']}/{args.n_starts} converged)"
                )
    finally:
        if executor is not None:
            executor.shutdown()
        for bar in progress.values():
            bar.close()
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    summary = pd.DataFrame(summaries).sort_values(
        ["monkey", "session_date", "roi", "component"]
    )
    summary.to_csv(args.output_dir / "session_fits.csv", index=False)
    pd.concat(restart_tables, ignore_index=True).sort_values(
        ["monkey", "session_date", "roi", "component", "restart"]
    ).to_csv(args.output_dir / "fit_restarts.csv", index=False)
    n_failed = int((~summary.success).sum())
    if n_failed:
        raise RuntimeError(
            f"{n_failed} matrices have no converged fit; inspect session_fits.csv and restart diagnostics"
        )


if __name__ == "__main__":
    main()
