"""Plot the supplementary figures from saved recognition and RSA results."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from exp_info import get_roi_map
from dnn.checkpoints import unique_checkpoint, inspect_checkpoint
from dnn import NETWORK_TYPES, RDM_COMPARISONS
from mds import RDM_METHOD
from dnn.model_rsa_bu import prepare_rdm_vectors, compare_rdm_vectors, layer_block
from dnn.supplementary_figures.common import (
    ROOT,
    ORDER,
    BASE,
    PARAMS,
    family,
    readout_metrics,
    setup_style,
    save_figure,
)
from dnn.supplementary_figures.plotting import (
    accuracy_plot,
    accuracy_comparison,
    paired_plot,
    fitting_overview,
    rdm_comparison,
)
from dnn.supplementary_figures.grid import load_grid_summary
from dnn.supplementary_figures.neural import (
    load_neural,
    load_model_cache,
    mapped_rdm,
    trajectory_support,
    global_zscore,
)
from dnn.supplementary_figures.stimuli import (
    load_conditions,
    condition_order,
    permute_rdms,
)
from dnn.supplementary_figures.experimental import generate_panels
from dnn.supplementary_figures.severity import generate_severity


def load_test_metrics(metrics_dir):
    metrics = {}
    for model in ORDER:
        paths = sorted((metrics_dir / model).glob("test_metrics*.csv"))
        if not paths:
            print(f"Missing test metrics: {metrics_dir / model}")
            continue
        assert len(paths) == 1, f"Expected one test metrics CSV for {model}"
        data = pd.read_csv(paths[0]).sort_values("timestep")
        assert not data.timestep.duplicated().any(), f"Duplicate timesteps: {paths[0]}"
        columns = [
            "top2_both",
            "top5_both",
            "front_in_top2",
            "back_in_top2",
            "front_in_top5",
            "back_in_top5",
        ]
        assert (
            data[columns].stack().between(0, 1).all()
        ), f"Invalid accuracies: {paths[0]}"
        data["model"] = model
        metrics[model] = data
    return metrics


def load_fits(path, compare_method="corr"):
    data = pd.read_csv(path, dtype={"session": str})
    if "compare_method" in data and not data.compare_method.eq(compare_method).all():
        raise ValueError(
            f"{path}: saved RSA comparator does not match --compare-method"
        )
    data["model"] = data.network.str.replace(
        "Net", "", regex=False
    ) + data.kernel_size.astype(int).astype(str)
    recurrent = data.network.str.replace("Net", "", regex=False).isin(NETWORK_TYPES)
    data = data[recurrent].copy()
    assert not data.duplicated(
        ["model", "session"]
    ).any(), f"Duplicate held-out fits: {path}"
    assert data.model.isin(ORDER).all(), f"Unknown model: {path}"
    v4 = data.v4_layer.map(layer_block)
    teo = data.teo_layer.map(layer_block)
    assert (teo > v4).all(), "V4 must precede TEO"
    assert np.allclose(
        data.teo_start_time, data.v4_start_time + (teo - v4) * data.duration
    ), "Inconsistent TEO onset"
    data["joint_corr"] = (data.v4_corr + data.teo_corr) / 2
    return data


def architecture_table(output_dir, models_root, metrics):
    rows = []
    for model in ORDER:
        row = dict(
            model_variant=model,
            architecture_family=family(model),
            kernel_size=int("".join(filter(str.isdigit, model))),
        )
        data = metrics.get(model)
        final = data.iloc[-1] if data is not None else None
        paths = list(models_root.glob(f"{model}_epoch=*-val_top5_both=*.ckpt"))
        if paths:
            checkpoint, epoch, score = unique_checkpoint(models_root, model)
            info = inspect_checkpoint(checkpoint, model)
            row.update(
                channel_widths=info["channel_widths"],
                trainable_parameters=info["trainable_parameters"],
                best_validation_epoch_zero_based=epoch,
                validation_top5_both=(
                    info["validation_callback_score"]
                    if info["validation_callback_score"] is not None
                    else score
                ),
                initial_learning_rate=info["initial_learning_rate"],
            )
            if data is not None:
                assert set(data.checkpoint) == {
                    checkpoint.name
                }, f"{model}: test metrics use a different checkpoint"
                assert (
                    int(final.timestep) == info["checkpoint_timesteps"]
                ), f"{model}: timestep mismatch"
        else:
            print(f"Missing checkpoint for architecture table: {model}")
        if final is not None:
            row.update(
                test_top2_both=final.top2_both,
                test_top5_both=final.top5_both,
                reported_test_timestep_one_based=int(final.timestep),
                initial_learning_rate=final.initial_learning_rate,
            )
        rows.append(row)
    columns = [
        "model_variant",
        "architecture_family",
        "kernel_size",
        "channel_widths",
        "trainable_parameters",
        "best_validation_epoch_zero_based",
        "validation_top5_both",
        "test_top2_both",
        "test_top5_both",
        "reported_test_timestep_one_based",
        "initial_learning_rate",
    ]
    table = pd.DataFrame(rows).reindex(columns=columns)
    for column in [
        "kernel_size",
        "trainable_parameters",
        "best_validation_epoch_zero_based",
        "reported_test_timestep_one_based",
    ]:
        table[column] = pd.array(table[column], dtype="Int64")
    dest = output_dir / "supplementary_table"
    dest.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest / "architecture_performance.csv", index=False, na_rep="NA")
    table.columns = [
        "Model",
        "Family",
        "Kernel",
        "Channels",
        "Trainable parameters",
        "Best epoch (0 based)",
        "Val. top-5 both",
        "Test top-2 both",
        "Test top-5 both",
        "Test timestep (1 based)",
        "Initial LR",
    ]
    (dest / "architecture_performance.tex").write_text(
        table.to_latex(
            index=False,
            na_rep="--",
            escape=True,
            float_format=lambda value: f"{value:.6g}",
        )
    )
    print(f"Saved {dest / 'architecture_performance.csv'}")


def plot_fitting(
    output_dir, fits, monkey, grid_path, chunksize, compare_method="corr",
    *, file_format="pdf",
):
    suffix = f"_compare-{compare_method}"
    score_label = (
        "Pearson r" if compare_method == "corr" else RDM_COMPARISONS[compare_method]
    )
    fold = min(fits.session)
    paired = fits.groupby("model").session.apply(set)
    if all(sessions == set(fits.session) for sessions in paired):
        for column in PARAMS:
            categorical = column.endswith("layer")
            ylabel = column.replace("_", " ") + ("" if categorical else " (ms)")
            fig = paired_plot(fits, column, ylabel, categorical=categorical)
            save_figure(
                output_dir / f"fig_s3/dnn_s3c_{monkey}_{column}{suffix}", fig, fits,
                file_format=file_format,
            )
        for roi in ["v4", "teo"]:
            name = get_roi_map(monkey, "TEO") if roi == "teo" else "V4"
            fig = paired_plot(fits, roi + "_corr", f"held-out RDM {score_label}")
            save_figure(
                output_dir / f"fig_s3/dnn_s3d_{monkey}_{name}{suffix}", fig, fits,
                file_format=file_format,
            )
    else:
        print(f"Skipping S3c/d {monkey}: models have different session sets")
    if not grid_path.exists():
        print(f"Skipping S3a/b: missing {grid_path}")
        return
    grid = load_grid_summary(grid_path, fits, fold, chunksize=chunksize)
    selected = fits[fits.session.eq(fold)]
    fig, data = fitting_overview(
        grid["layers"],
        grid["temporal"],
        selected,
        monkey,
        fold,
        score_label=score_label,
    )
    save_figure(
        output_dir / f"fig_s3/dnn_s3ab_{monkey}_heldout_{fold}{suffix}", fig, data,
        file_format=file_format,
    )


def plot_dynamics(
    output_dir,
    selected,
    fits,
    neural_root,
    cache_root,
    category_path,
    compare_method="corr",
    *, file_format="pdf",
):
    monkey, session, roi = selected.monkey, selected.session, selected.roi
    missing_fits = [
        model
        for model in BASE
        if fits[fits.model.eq(model) & fits.session.eq(session)].empty
    ]
    if missing_fits:
        print(
            f"Skipping S2: missing {monkey} {session} fits for {', '.join(missing_fits)}"
        )
        return
    missing = [model for model in BASE if not (cache_root / f"{model}.npz").exists()]
    if missing:
        print(
            f"Skipping S2: missing model RDM caches for {', '.join(missing)} in {cache_root}"
        )
        return
    actual, times, stims = load_neural(neural_root / monkey, session, roi)
    grouping = None
    display_stims = stims
    if category_path.exists():
        grouping = condition_order(stims, load_conditions(category_path))
        display_stims = grouping.stimulus.tolist()
    else:
        print(f"Missing {category_path}; S2 retains native RDM stimulus order")
    dest = output_dir / "fig_s2"
    dest.mkdir(parents=True, exist_ok=True)
    order = (
        grouping
        if grouping is not None
        else pd.DataFrame(
            {"display_index_one_based": np.arange(1, 65), "stimulus": stims}
        )
    )
    order.to_csv(
        dest / f"stimulus_order_{monkey}_compare-{compare_method}.csv", index=False
    )

    def display(vectors):
        if grouping is None:
            return vectors
        return permute_rdms(vectors, grouping.source_index_zero_based.to_numpy())

    snapshots = np.arange(50, 301, 50)
    indices = [list(times).index(time) for time in snapshots]
    actual_z, standardization = global_zscore(actual, indices)
    rows = [
        dict(
            model="neural",
            values=display(actual_z[indices]),
            standardized_values=display(actual_z[indices]),
            raw_values=display(actual[indices]),
            standardization=standardization,
            states=None,
        )
    ]
    for model in ["BT5", "BR5", "BL5", "BLT5"]:
        fit = fits[fits.model.eq(model) & fits.session.eq(session)]
        assert len(fit) == 1, f"No unique saved {model} fit for {monkey} {session}"
        fit = fit.iloc[0]
        arrays, metadata = load_model_cache(cache_root / f"{model}.npz", stims, model)
        assert metadata["timesteps"] == int(
            fit.timestep
        ), "Cache/model timestep mismatch"
        prefix = roi.lower()
        layer, start = fit[prefix + "_layer"], fit[prefix + "_start_time"]
        predicted = mapped_rdm(arrays[layer], start, fit.duration, times)
        recovered = compare_rdm_vectors(
            prepare_rdm_vectors(actual, compare_method),
            prepare_rdm_vectors(predicted, compare_method),
            compare_method,
        ).item()
        assert np.isfinite(recovered) and np.isclose(
            recovered, fit[prefix + "_corr"], atol=1e-5, rtol=0
        ), f"{model}: saved held-out correlation is not reproduced"
        states = trajectory_support(arrays[layer], start, fit.duration, times)[indices]
        before = states == "pre_onset"
        predicted_z, standardization = global_zscore(
            predicted, np.asarray(indices)[~before]
        )
        values = predicted_z[indices].copy()
        values[before] = 0  # Display only; raw predictions remain unchanged.
        rows.append(
            dict(
                model=model,
                values=display(values),
                standardized_values=display(predicted_z[indices]),
                raw_values=display(predicted[indices]),
                standardization=standardization,
                states=states,
            )
        )
    name = get_roi_map(monkey, "TEO") if roi == "TEO" else roi
    fig, data, _ = rdm_comparison(
        rows, snapshots, display_stims, grouping, monkey + " " + name, session
    )
    save_figure(
        dest
        / f"dnn_s2a_comparison_{monkey}_{name}_heldout_{session}_compare-{compare_method}",
        fig,
        data,
        file_format=file_format,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=ROOT / "model_checkpoints")
    parser.add_argument("--neural-root", type=Path, default=ROOT / "output/rdms")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "output/dnn")
    parser.add_argument(
        "--metrics-dir", type=Path, default=ROOT / "output/dnn/test_metrics"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/fig6")
    parser.add_argument(
        "--monkey", nargs="+", choices=["M1", "M2"], default=["M1", "M2"]
    )
    parser.add_argument("--only-s2", action="store_true")
    parser.add_argument("--compare-method", choices=RDM_COMPARISONS, default="corr")
    parser.add_argument("--format", choices=("pdf", "svg"), default="pdf")
    parser.add_argument(
        "--font-path", type=Path, help="Font file for figure text; default: see utils.FONT_FILES"
    )
    parser.add_argument(
        "--category-metadata", type=Path, default=ROOT / "neural_data/metadata/category.nc"
    )
    parser.add_argument(
        "--experimental-predictions-dir",
        type=Path,
        default=ROOT / "output/dnn/experimental_predictions",
    )
    parser.add_argument(
        "--synthetic-predictions-dir",
        type=Path,
        default=ROOT / "output/dnn/synthetic_predictions",
    )
    parser.add_argument(
        "--model-rdm-dir", type=Path, help="Default: <results-dir>/model_rdm_cache"
    )
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "occlusion_dataset")
    parser.add_argument("--grid-chunk-size", type=int, default=20000)
    args = parser.parse_args()
    setup_style(args.font_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.only_s2:
        metrics = load_test_metrics(args.metrics_dir)
        synthetic = (
            pd.concat(list(metrics.values()), ignore_index=True) if metrics else None
        )
        if synthetic is not None:
            for k in [2, 5]:
                for role in ["front", "back"]:
                    column = f"{role}_in_top{k}"
                    used = readout_metrics(synthetic[synthetic.model.isin(BASE)])
                    used = used[used[column].notna()]
                    if not used.empty:
                        fig = accuracy_plot(used, column, BASE)
                        save_figure(
                            args.output_dir / f"fig_s1/dnn_s1b_{role}_top{k}", fig, used,
                            file_format=args.format,
                        )
        experimental = None
        if any(
            (args.experimental_predictions_dir / f"{model}.csv").exists()
            for model in ORDER
        ):
            experimental = generate_panels(
                args.output_dir,
                args.experimental_predictions_dir,
                args.category_metadata,
                file_format=args.format,
            )
        else:
            print(
                f"Skipping experimental recognition panels: missing predictions in {args.experimental_predictions_dir}"
            )
        if synthetic is not None or experimental is not None:
            fig, data = accuracy_comparison(synthetic, experimental)
            save_figure(
                args.output_dir / "fig_s1/dnn_s1_both_object_accuracy", fig, data,
                file_format=args.format,
            )
        if (
            any(
                (args.synthetic_predictions_dir / f"{model}.csv").exists()
                for model in ORDER
            )
            and (args.dataset_root / "metadata.csv").exists()
        ):
            generate_severity(
                args.output_dir, args.synthetic_predictions_dir, args.dataset_root,
                file_format=args.format,
            )
        else:
            print(
                f"Skipping IoU panels: need {args.synthetic_predictions_dir} and {args.dataset_root / 'metadata.csv'}"
            )
        architecture_table(args.output_dir, args.models_root, metrics)

    fits_by_monkey = {}
    suffix = f"gaussian_25_{RDM_METHOD}_compare-{args.compare_method}_rdm_flattened.csv"
    candidates = []
    for monkey in args.monkey:
        path = args.results_dir / monkey / f"bu_model_neural_test_corr_{suffix}"
        if not path.exists():
            print(f"Skipping RSA panels for {monkey}: missing {path}")
            continue
        fits = load_fits(path, args.compare_method)
        fits_by_monkey[monkey] = fits
        if not args.only_s2:
            grid_path = (
                args.results_dir
                / monkey
                / f"bu_temporal_model_grid_search_record_{suffix}"
            )
            plot_fitting(
                args.output_dir,
                fits,
                monkey,
                grid_path,
                args.grid_chunk_size,
                args.compare_method,
                file_format=args.format,
            )
        for roi in ["V4", "TEO"]:
            data = fits[fits.model.eq("BL5")].copy()
            data["roi"] = roi
            data["monkey"] = monkey
            data["heldout_r"] = data[roi.lower() + "_corr"]
            candidates.append(data)
    if candidates:
        candidates = pd.concat(candidates, ignore_index=True).sort_values(
            ["heldout_r", "monkey", "roi", "session"],
            ascending=[False, True, True, True],
            kind="stable",
        )
        candidates = candidates[np.isfinite(candidates.heldout_r)]
        if not candidates.empty:
            candidates["selected_for_visualization"] = False
            candidates.loc[candidates.index[0], "selected_for_visualization"] = True
            dest = args.output_dir / "fig_s2"
            dest.mkdir(parents=True, exist_ok=True)
            candidates.to_csv(
                dest / f"dnn_s2a_session_selection_compare-{args.compare_method}.csv",
                index=False,
            )
            selected = candidates.iloc[0]
            print(
                f"S2 illustration: {selected.monkey} {selected.roi}, session {selected.session}, "
                f"BL(5) {args.compare_method}={selected.heldout_r:.4f}"
            )
            plot_dynamics(
                args.output_dir,
                selected,
                fits_by_monkey[selected.monkey],
                args.neural_root,
                args.model_rdm_dir or args.results_dir / "model_rdm_cache",
                args.category_metadata,
                args.compare_method,
                file_format=args.format,
            )
        else:
            print("Skipping S2: no finite BL(5) held-out correlations")
    else:
        print("Skipping S2: no saved BL(5) held-out correlations")
