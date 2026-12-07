"""Plot held-out BU model fits for each monkey and both monkeys pooled."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
from statsmodels.stats.multitest import fdrcorrection, multipletests

from dnn import NETWORK_TYPES, RDM_COMPARISONS
from mds import RDM_METHOD
from utils import plot_font_name

ROOT = Path(__file__).resolve().parents[1]
MODEL_ORDER = [
    "BL(5)",
    "BL(7)",
    "BL-w(5)",
    "BLT(5)",
    "BT(5)",
    "BT(7)",
    "BT-w(5)",
    "BR(5)",
    "BR(11)",
    "BR-w(5)",
]
MODEL_COLORS = {
    "BR": "#000000",
    "BT": "#8b0000",
    "BL": "#ff8080",
    "BLT": "#ff0000",
}
plt.rcParams["font.family"] = plot_font_name()


def _style_performance_axis(ax, axis_top):
    """Keep only the y spine and ticks, below the comparison annotations."""
    axis_bottom = min(0, ax.dataLim.ymin)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_bounds(axis_bottom, axis_top)
    ax.tick_params(axis="x", which="both", bottom=False, top=False)
    ax.tick_params(axis="y", which="both", right=False)
    # Fix ticks to the data region before reserving space for comparisons.
    ticks = ax.yaxis.get_major_locator().tick_values(axis_bottom, axis_top)
    ax.set_yticks(ticks[(ticks >= axis_bottom) & (ticks <= axis_top)])
    ax.set_ylim(axis_bottom, axis_top)


def compare_models(results, correction_method="holm"):
    """Paired two-sided t-tests on arctanh-transformed joint scores.

    Both Pearson and cosine inputs use arctanh after averaging V4 and TEO.
    The Fisher-z sampling interpretation is specific to Pearson correlation.
    """
    results = results.copy()
    results["z"] = results["joint_corr"].transform(np.arctanh)
    comparisons = []
    for model1, model2 in combinations(results.model_name.unique(), 2):
        first = results[results.model_name == model1]
        second = results[results.model_name == model2]
        assert np.all(first.session.values == second.session.values)
        model1_z, model2_z = first.z, second.z
        statistic, p = stats.ttest_rel(model1_z, model2_z, alternative="two-sided")
        cohens_d = np.abs(model1_z.mean() - model2_z.mean()) / np.sqrt(
            (model1_z.var() + model2_z.var())
            - 2
            * np.corrcoef(model1_z, model2_z)[0, 1]
            * model1_z.std()
            * model2_z.std()
        )
        if np.sign(statistic) == -1:
            model1, model2 = model2, model1
            statistic = -statistic
            cohens_d = -cohens_d
        comparisons.append(
            dict(level1=model1, level2=model2, t=statistic, p=p, cohens_d=cohens_d)
        )

    comparisons = pd.DataFrame(
        comparisons, columns=["level1", "level2", "t", "p", "cohens_d"]
    )
    if comparisons.empty:
        comparisons["is_sig"] = pd.Series(dtype=bool)
        comparisons["p_corrected"] = pd.Series(dtype=float)
        return comparisons
    if correction_method == "fdr_bh":
        comparisons["is_sig"], comparisons["p_corrected"] = fdrcorrection(
            comparisons.p, alpha=0.05, is_sorted=False
        )
    elif correction_method == "holm":
        comparisons["p_corrected"] = multipletests(
            comparisons.p, alpha=0.05, method="holm"
        )[1]
        comparisons["is_sig"] = comparisons.p_corrected < 0.05
    return comparisons


def save_comparison_tables(
    results, summary, comparisons, output_dir, scope, compare_method, correction_method
):
    """Export the scores and tests used in one within-monkey or pooled figure."""
    suffix = f"{scope}_{RDM_METHOD}_compare-{compare_method}"
    metadata = dict(scope=scope, compare_method=compare_method)
    sessions = results[
        [
            "monkey",
            "recording_session",
            "model_name",
            "v4_corr",
            "teo_corr",
            "joint_corr",
        ]
    ].rename(columns={"recording_session": "session"})
    sessions["session_uid"] = sessions.monkey + ":" + sessions.session.astype(str)
    sessions["joint_z"] = np.arctanh(sessions.joint_corr)
    sessions.assign(**metadata).to_csv(
        output_dir / f"model_performance_sessions_{suffix}.csv", index=False
    )

    model_summary = summary.copy()
    for region in ("v4", "teo", "joint"):
        model_summary[f"{region}_sem"] = model_summary[f"{region}_std"] / np.sqrt(
            model_summary[f"{region}_n"]
        )
    model_summary.assign(**metadata).to_csv(
        output_dir / f"model_performance_summary_{suffix}.csv", index=False
    )

    tests = comparisons[["level1", "level2", "t", "p", "p_corrected", "is_sig"]].copy()
    counts = results.groupby("model_name", observed=True).size()
    tests["n_pairs"] = tests.level1.map(counts)
    tests["df"] = tests.n_pairs - 1
    tests.assign(
        **metadata,
        correction_method=correction_method,
        transform="arctanh",
        alternative="two-sided",
    ).to_csv(
        output_dir / f"model_pairwise_tests_{suffix}_{correction_method}.csv",
        index=False,
    )


def plot_roi_performance(
    summary, noise_bounds, score_label="model-neural RDM correlation"
):
    """Per-ROI and joint mean correlations for one monkey."""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(20, 6),
        sharey=True,
        gridspec_kw={"width_ratios": [1, 1], "wspace": 0.1},
    )
    x = np.arange(len(summary))
    width = 0.35
    legend_handles = None
    ax = axes[0]
    for i, row in summary.iterrows():
        family = row.model_name.split("(")[0].split("-")[0]
        color = MODEL_COLORS.get(family, (0.5, 0.5, 0.5))
        teo_color = sns.desaturate(color, 0.4)
        v4_sem = row.v4_std / np.sqrt(row.v4_n)
        teo_sem = row.teo_std / np.sqrt(row.teo_n)
        v4_bar = ax.bar(
            i - width / 2, row.v4_mean, width, color=color, edgecolor="white"
        )
        ax.errorbar(
            i - width / 2,
            row.v4_mean,
            yerr=v4_sem,
            fmt="none",
            color="black",
            capsize=3,
        )
        teo_bar = ax.bar(
            i + width / 2, row.teo_mean, width, color=teo_color, edgecolor="white"
        )
        ax.errorbar(
            i + width / 2,
            row.teo_mean,
            yerr=teo_sem,
            fmt="none",
            color="black",
            capsize=3,
        )
        if legend_handles is None:
            legend_handles = [v4_bar, teo_bar]
    ax.set_xticks(x)
    ax.set_xticklabels(summary.model_name, rotation=45, ha="right", fontsize=11)
    ax.set_ylabel(score_label)
    ax.set_title("per-ROI model performance\n(jointly fitted for overall performance)")
    ax.legend(legend_handles, ["V4", "TEO (Posterior)"], loc="upper left")

    ax = axes[1]
    for i, row in summary.iterrows():
        family = row.model_name.split("(")[0].split("-")[0]
        color = MODEL_COLORS.get(family, (0.5, 0.5, 0.5))
        sem = row.joint_std / np.sqrt(row.joint_n)
        ax.bar(i, row.joint_mean, 0.6, color=color, linewidth=0.5)
        ax.errorbar(
            i,
            row.joint_mean,
            yerr=sem,
            fmt="none",
            color="black",
            capsize=4,
            elinewidth=1.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(summary.model_name, rotation=45, ha="right", fontsize=11)
    ax.set_ylabel(score_label)
    ax.set_title("overall model performance")
    ax.axhspan(*noise_bounds, color="gray", alpha=0.3)
    axis_top = max(noise_bounds[1], *(ax.dataLim.ymax for ax in axes)) + 0.02
    for ax in axes:
        _style_performance_axis(ax, axis_top)
    fig.suptitle(
        "Model Fit to Neural Dynamics (Cross-Validated RSA)", fontsize=16, y=1.0
    )
    fig.tight_layout()
    return fig


def plot_model_comparison(
    results,
    summary,
    comparisons,
    model_order,
    noise_bounds,
    pooled=False,
    score_label="model-neural RDM correlation",
):
    """Joint scores, model-colored session circles, and paired comparisons."""
    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.arange(len(summary))
    for i, row in summary.iterrows():
        family = row.model_name.split("(")[0].split("-")[0]
        color = MODEL_COLORS.get(family, (0.5, 0.5, 0.5))
        sem = row.joint_std / np.sqrt(row.joint_n)
        ax.bar(
            i,
            row.joint_mean,
            0.6,
            color=color,
            edgecolor=color,
            linewidth=1,
        )

    # Match the encoding delta plots, aligning each trace by session/model.
    session_scores = results.pivot(
        index="session", columns="model_name", values="joint_corr"
    ).reindex(columns=summary.model_name)
    ax.plot(
        x,
        session_scores.to_numpy(float).T,
        color="0.55",
        alpha=0.35,
        linewidth=0.45,
        zorder=2,
    )
    for i, model_name in enumerate(summary.model_name):
        family = model_name.split("(")[0].split("-")[0]
        color = MODEL_COLORS.get(family, (0.5, 0.5, 0.5))
        values = session_scores[model_name].to_numpy(float)
        ax.scatter(
            np.full(len(values), i),
            values,
            marker="o",
            s=20,
            facecolors="white",
            edgecolors=color,
            linewidths=0.7,
            alpha=0.9,
            zorder=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(summary.model_name, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel(score_label, fontsize=11 if pooled else 10)
    if pooled:
        ax.set_xlabel("model variant", fontsize=11)
    ax.axhspan(*noise_bounds, color="gray", alpha=0.4 if pooled else 0.3)

    axis_top = max(noise_bounds[1], ax.dataLim.ymax) + 0.02
    _style_performance_axis(ax, axis_top)
    target_options = {"s": 24, "linewidths": 0.6} if pooled else {"s": 32}
    comparison_rows = []
    for anchor_x, model_name in enumerate(model_order):
        significant = comparisons[
            (comparisons.level1 == model_name) & comparisons.is_sig
        ]
        target_xs = [model_order.index(name) for name in significant.level2]
        if not target_xs:
            continue
        comparison_rows.append((anchor_x, target_xs))

    fig.tight_layout()
    if comparison_rows:
        # Keep rows eight points apart and give the remaining height to the bars.
        axes_height = fig.get_figheight() * ax.get_position().height * 72
        row_fraction = 7 / axes_height
        axis_bottom = ax.get_ylim()[0]
        plot_range = (axis_top - axis_bottom) / (
            1 - row_fraction * (len(comparison_rows) + 1)
        )
        hook_spacing = row_fraction * plot_range
        first_hook_height = axis_top + hook_spacing
        ax.set_ylim(top=axis_bottom + plot_range)
    for hook_layer, (anchor_x, target_xs) in enumerate(comparison_rows):
        # Count rows first so even the lowest comparison clears the ceiling.
        hook_height = first_hook_height + hook_spacing * (
            len(comparison_rows) - hook_layer - 1
        )
        ax.plot(
            anchor_x,
            hook_height,
            marker="o",
            markersize=5 if pooled else 6,
            color="dimgrey",
            linestyle="None",
            zorder=10,
        )
        x_start, x_end = min(min(target_xs), anchor_x), max(max(target_xs), anchor_x)
        ax.plot(
            [x_start, x_end],
            [hook_height, hook_height],
            color="dimgrey",
            linewidth=0.8 if pooled else 1,
            zorder=10,
        )
        for target_x in target_xs:
            ax.scatter(
                target_x,
                hook_height,
                marker="o",
                color="white",
                edgecolors="dimgrey",
                zorder=10,
                **target_options,
            )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot cross-validated BU RSA figures")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "output/dnn")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/fig6")
    parser.add_argument(
        "--monkey", nargs="+", choices=["M1", "M2"], default=["M2", "M1"]
    )
    parser.add_argument("--compare-method", choices=RDM_COMPARISONS, default="corr")
    parser.add_argument(
        "--format", choices=("pdf", "svg"), default="pdf",
        help="Output format for all main RSA figures (default: pdf)",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    correction = "holm"
    table_suffix = (
        f"gaussian_25_{RDM_METHOD}_compare-{args.compare_method}_rdm_flattened.csv"
    )
    figure_suffix = f"{RDM_METHOD}_compare-{args.compare_method}"
    score_label = (
        "model-neural RDM correlation"
        if args.compare_method == "corr"
        else f"model-neural RDM\n{RDM_COMPARISONS[args.compare_method]}"
    )
    pooled_results, pooled_noise_ceilings = [], []

    for monkey in args.monkey:
        monkey_dir = args.results_dir / monkey
        results = pd.read_csv(
            monkey_dir / f"bu_model_neural_test_corr_{table_suffix}",
            dtype={"session": str},
        )
        recurrent = results.network.str.replace("Net", "", regex=False).isin(
            NETWORK_TYPES
        )
        results = results[recurrent].copy()
        if results.empty:
            raise ValueError(f"No recurrent model fits in {monkey_dir}")
        results["model_name"] = results.apply(
            lambda row: row.network.split("Net")[0] + f"({row.kernel_size})", axis=1
        )
        keys = ["model_name", "session"]
        duplicate_rows = results.duplicated(keys, keep=False)
        if duplicate_rows.any():
            pairs = results.loc[duplicate_rows, keys].drop_duplicates()
            raise ValueError(
                f"{monkey}: multiple held-out results for model/session pairs:\n"
                f"{pairs.to_string(index=False)}\n"
                "Select one fitting configuration or training run without using "
                "held-out correlations before plotting."
            )
        # Layer/time selection has already been performed on the training sessions.
        results["joint_corr"] = (results.v4_corr + results.teo_corr) / 2
        model_order = [name for name in MODEL_ORDER if name in set(results.model_name)]

        noise_path = monkey_dir / f"bu_neural_rdm_noise_ceiling_{table_suffix}"
        noise_ceiling = pd.read_csv(noise_path, dtype={"session": str})
        for frame in (results, noise_ceiling):
            if (
                "compare_method" in frame
                and not frame.compare_method.eq(args.compare_method).all()
            ):
                raise ValueError(
                    f"{monkey}: saved RSA comparator does not match --compare-method"
                )
        session_bounds = noise_ceiling.groupby("session")[
            ["lower_bound", "upper_bound"]
        ].mean()
        pooled_noise_ceilings.append(session_bounds)
        print(f"{monkey}: loaded {noise_path}")
        print(
            f"  {len(session_bounds)} sessions; "
            f"mean lower={session_bounds.lower_bound.mean():.6f}, "
            f"mean upper={session_bounds.upper_bound.mean():.6f}"
        )
        # Average ROI/session rows within each monkey.
        noise_bounds = (
            noise_ceiling.lower_bound.mean().item(),
            noise_ceiling.upper_bound.mean().item(),
        )
        summary = (
            results.groupby("model_name")
            .agg(
                v4_mean=("v4_corr", "mean"),
                v4_std=("v4_corr", "std"),
                v4_n=("v4_corr", "count"),
                teo_mean=("teo_corr", "mean"),
                teo_std=("teo_corr", "std"),
                teo_n=("teo_corr", "count"),
                joint_mean=("joint_corr", "mean"),
                joint_std=("joint_corr", "std"),
                joint_n=("joint_corr", "count"),
            )
            .reset_index()
        )
        summary["model_name"] = pd.Categorical(
            summary.model_name, categories=model_order, ordered=True
        )
        summary = summary.sort_values("model_name").reset_index(drop=True)

        fig = plot_roi_performance(summary, noise_bounds, score_label)
        fig.savefig(
            args.output_dir / f"model_performance_{monkey}_{figure_suffix}.{args.format}",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)

        model_results = results[
            ["model_name", "v4_corr", "teo_corr", "joint_corr", "session"]
        ].copy()
        model_results["monkey"] = monkey
        model_results["recording_session"] = model_results.session
        model_results["model_name"] = pd.Categorical(
            model_results.model_name, categories=model_order, ordered=True
        )
        model_results = model_results.sort_values(["model_name", "session"])
        comparisons = compare_models(model_results, correction_method=correction)
        save_comparison_tables(
            model_results,
            summary,
            comparisons,
            args.output_dir,
            monkey,
            args.compare_method,
            correction,
        )
        fig = plot_model_comparison(
            model_results,
            summary,
            comparisons,
            model_order,
            noise_bounds,
            score_label=score_label,
        )
        fig.savefig(
            args.output_dir
            / f"model_performance_comparison_{monkey}_{figure_suffix}.{args.format}",
            dpi=200,
        )
        plt.close(fig)
        model_results["session"] = model_results.session.astype(str) + monkey
        pooled_results.append(model_results)

    if len(args.monkey) > 1:
        pooled_results = pd.concat(pooled_results, ignore_index=True)
        session_bounds = pd.concat(pooled_noise_ceilings, ignore_index=True)
        noise_bounds = (
            session_bounds.lower_bound.mean().item(),
            session_bounds.upper_bound.mean().item(),
        )
        print(
            f"Pooled ({', '.join(args.monkey)}): {len(session_bounds)} sessions; "
            f"mean lower={noise_bounds[0]:.6f}, mean upper={noise_bounds[1]:.6f}"
        )
        model_order = [
            name for name in MODEL_ORDER if name in set(pooled_results.model_name)
        ]
        summary = (
            pooled_results.groupby("model_name")
            .agg(
                v4_mean=("v4_corr", "mean"),
                v4_std=("v4_corr", "std"),
                v4_n=("v4_corr", "count"),
                teo_mean=("teo_corr", "mean"),
                teo_std=("teo_corr", "std"),
                teo_n=("teo_corr", "count"),
                joint_mean=("joint_corr", "mean"),
                joint_std=("joint_corr", "std"),
                joint_n=("joint_corr", "count"),
            )
            .reset_index()
        )
        summary["model_name"] = pd.Categorical(
            summary.model_name, categories=model_order, ordered=True
        )
        summary = summary.sort_values("model_name").reset_index(drop=True)
        comparisons = compare_models(pooled_results, correction_method=correction)
        save_comparison_tables(
            pooled_results,
            summary,
            comparisons,
            args.output_dir,
            "2monkeys",
            args.compare_method,
            correction,
        )
        fig = plot_model_comparison(
            pooled_results,
            summary,
            comparisons,
            model_order,
            noise_bounds,
            pooled=True,
            score_label=score_label,
        )
        fig.savefig(
            args.output_dir
            / f"model_performance_comparison_2monkeys_{figure_suffix}_{correction}.{args.format}",
            dpi=200,
        )
        plt.close(fig)
