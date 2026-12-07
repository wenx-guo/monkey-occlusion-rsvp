"""Shared plot style and figure export."""

import os
from pathlib import Path

FIGURE_WIDTH = 7.08
ROOT = Path(__file__).resolve().parents[2]


ORDER = [
    "BL5",
    "BL7",
    "BL-w5",
    "BLT5",
    "BT5",
    "BT7",
    "BT-w5",
    "BR5",
    "BR11",
    "BR-w5",
]
BASE = ["BL5", "BT5", "BLT5", "BR5"]
COLORS = {
    "BR": "#000000",
    "BT": "#8b0000",
    "BL": "#ff8080",
    "BLT": "#ff0000",
}
PARAMS = ["v4_layer", "teo_layer", "v4_start_time", "teo_start_time", "duration"]


LAYER_ORDER = [
    x
    for i in range(6)
    for x in (
        [f"conv-{i}", f"relu-{i}", f"maxpool-{i}"]
        if i < 5
        else [f"conv-{i}", f"relu-{i}"]
    )
] + ["global_pool-6", "fc-6"]


def family(model):
    return model.rstrip("0123456789").replace("-w", "")


def model_label(model):
    name = model.rstrip("0123456789")
    return f"{name}({model[len(name):]})"


def readout_metrics(data):
    """Keep recurrent variants and biologically unrolled readout steps only."""
    return data[data.model.isin(ORDER) & data.timestep.ge(7)].copy()


def style(model):
    return dict(
        color=COLORS[family(model)],
        linestyle=":" if "-w" in model else "--" if model not in BASE else "-",
        marker="o",
        markersize=2.5,
        linewidth=0.85,
    )


def metric_label(column):
    k = 2 if "top2" in column else 5
    if column.endswith("both"):
        return f"top-{k} both-object accuracy"
    role = "front" if column.startswith("front") else "back"
    return f"{role}-object top-{k} inclusion accuracy"


def setup_style(font_path=None):
    # Apply the shared style for supplementary network figures.
    # Keep font caches in scratch space, not the user's home directory.
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/oxford-supplementary-matplotlib")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/oxford-supplementary-cache")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils import plot_font_name

    font_name = plot_font_name(font_path)

    plt.rcParams.update(
        {
            "font.family": font_name,
            "figure.figsize": (FIGURE_WIDTH, 3),
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 350,
            "savefig.bbox": None,
            "axes.grid": False,
        }
    )
    print(f"Figure style: {font_name}; width {FIGURE_WIDTH} in")


def save_figure(path, fig, data, *, file_format="pdf"):
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix("." + file_format), dpi=350)
    plt.close(fig)
    data.to_csv(path.with_suffix(".csv"), index=False, na_rep="NA")
    print(f"Saved {path}.{file_format}/.csv", flush=True)
