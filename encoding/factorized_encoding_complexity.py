"""Sweep nP_tO temporal basis size and match nO_tP's nominal parameter count.

Only nP_tO is refitted. The reference nO_tP fit (8 bases by default) comes from
the primary encoding output. Matched M = ceil((3*N + M_reference)/4); when this
exceeds the sampled time count, a skipped record is saved instead of a fit.
"""

import json
from functools import partial

from . import _shared as shared
from . import factorized_encoding as encoding
from . import factorized_encoding_noise_ceiling as ceiling

MODEL, REFERENCE_MODEL = "nP_tO", "nO_tP"


def matched_basis(n_neurons, reference_basis, n_time):
    size = (3 * n_neurons + reference_basis + 3) // 4
    return size if size <= n_time else None


def build_parser():
    parser = encoding.build_parser(include_models=False)
    parser.description = __doc__
    parser.add_argument(
        "--pn-basis-sweep",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8, 16, 32, 64, 66],
    )
    parser.add_argument(
        "--no-matched",
        action="store_true",
        help="Omit the session-specific parameter-matched fit",
    )
    return parser


def process_session(job, *, args, conditions, configuration, root, sweep):
    session_label = "_".join(job)
    if args.verbose:
        shared.report_progress(f"[{session_label}] loading recording")
    data, meta = shared.load_session_data(args, job, conditions)
    ceiling.ensure_saved(args, job, data, conditions, meta)
    n_time = data.sizes["time"]
    matched = matched_basis(data.sizes["neuron"], args.n_basis, n_time)
    reference_count = encoding.nominal_parameter_count(
        REFERENCE_MODEL,
        data.sizes["neuron"],
        args.n_basis,
    )
    sizes = {f"M{m}": m for m in sweep}
    if not args.no_matched:
        sizes["matched"] = matched
    results = {}
    for label, size in sizes.items():
        if size is None:
            directory = root / label
            directory.mkdir(parents=True, exist_ok=True)
            stem = "_".join(job)
            # An unattainable match has skip metadata and no parameter or score files.
            for suffix in ("parameters.npz", "scores.csv", "metadata.json"):
                (directory / f"{stem}_{suffix}").unlink(missing_ok=True)
            (directory / f"{stem}_metadata.json").write_text(
                json.dumps(
                    {
                        "status": "skipped",
                        **shared.session_identity(job),
                        "configuration": configuration,
                        "data": meta,
                        "reason": f"parameter matching requires M > T={n_time}",
                        "required_n_basis": (
                            3 * data.sizes["neuron"] + args.n_basis + 3
                        )
                        // 4,
                        "reference_nominal_n_params": reference_count,
                    },
                    indent=2,
                )
                + "\n"
            )
            continue
        if size not in results:
            results[size] = encoding.run_analysis(
                data,
                conditions,
                models=[MODEL],
                n_basis=size,
                ridge=args.ridge,
                n_restarts=args.n_restarts,
                seed=args.seed,
                max_iter=args.max_iter,
                window_start=args.window_start,
                window_end=args.window_end,
                verbose=args.verbose,
                session_label=f"{session_label} M={size}",
                variant=args.variant,
                baseline_window=args.baseline_window,
            )
        basis, fitted = results[size]
        encoding.save_model(
            root / label,
            job,
            configuration,
            MODEL,
            fitted[MODEL],
            basis,
            data,
            conditions,
            meta,
            overwrite=args.overwrite,
            extra={
                "fit_kind": "matched" if label == "matched" else "fixed",
                "reference_model": REFERENCE_MODEL,
                "reference_n_basis": args.n_basis,
                "reference_nominal_n_params": reference_count,
            },
        )


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    encoding.validate_fit_arguments(args)
    n_time = (args.analysis_end - args.analysis_start) // args.downsample_ms + 1
    sweep = sorted(set(args.pn_basis_sweep))
    if not all(1 <= m <= n_time for m in sweep):
        parser.error(f"all sweep sizes must be in 1..{n_time}")
    jobs = shared.session_jobs(args)
    conditions = shared.load_conditions(args.category_path)
    configuration = encoding.numerical_configuration(args) | {
        "analysis": "temporal_basis_complexity",
        "model": MODEL,
        "reference_model": REFERENCE_MODEL,
        "reference_n_basis": args.n_basis,
        "basis_sweep": sweep,
        "include_matched": not args.no_matched,
    }
    root = (
        args.output_dir / "complexity" / shared.get_output_name(configuration) / MODEL
    )
    labels = [f"M{m}" for m in sweep] + ([] if args.no_matched else ["matched"])
    for job in jobs:
        for label in labels:
            shared.check_outputs(root / label, job, args.overwrite)
    print(f"Complexity output: {root}", flush=True)

    process = partial(
        process_session,
        args=args,
        conditions=conditions,
        configuration=configuration,
        root=root,
        sweep=sweep,
    )
    shared.run_jobs(process, jobs, args.n_jobs, desc="Complexity sessions/ROIs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
