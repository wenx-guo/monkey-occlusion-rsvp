# An amodal code for occluded objects emerges in primate visual cortex

Data analysis code for the paper *An amodal code for occluded objects emerges in primate visual cortex* (Guo et al., 2026).
The study examines how macaque V4 and posterior inferotemporal cortex represent
object identity, visible fragments, and front-back position during natural
object-object occlusion.

[![Figure 1. Occlusion stimuli, viewing task, recording sites, and decoding comparisons.](docs/assets/fig1.png)](docs/assets/fig1.pdf)

Recordings are labeled **M1** and **M2**. Anatomical filenames use `TEO`;
**TEO1** denotes M1's TEO recordings and **TEO2** denotes M2's. Main V4
summaries pool sessions across monkeys.

## Environment setup

Use Python 3.12 and run commands from the repository root:

```bash
python3.12 -m venv .venv-monkey-occlusion
source .venv-monkey-occlusion/bin/activate
python -m pip install -r requirements.txt
```

Scripts that accept `--n-jobs` can run in parallel by setting it above 1,
for example `--n-jobs 4`; the default is 1.

Figures use Helvetica Neue when it is installed (as on macOS) or when a copy of
`HelveticaNeue.ttc` is placed in the repository root; otherwise they fall back to
Helvetica, Arial, or DejaVu Sans. The font is not included in this repository.

## Download data and models

Download the data and models below and place them in the repository root
before running the analyses.

### Neural recordings and experimental stimuli

Download `neural_data.zip` from Zenodo:
[10.5281/zenodo.24947052](https://doi.org/10.5281/zenodo.24947052).
Extract it in the repository root:

```bash
unzip /path/to/neural_data.zip -d .
```

The extracted `neural_data/` folder should sit directly in the repository root,
with `spike_data/`, `behavioral_timestamps/`, `metadata/`, and `stimuli/` inside
it, as shown below. Avoid an extra `neural_data/neural_data/` level.

### Recurrent model checkpoints and model training dataset

Download the checkpoints and training dataset from
[wenx-guo/occlusion-recurrent-models on Hugging Face](https://huggingface.co/wenx-guo/occlusion-recurrent-models).
Arrange the downloaded files in two separate locations:

- Place the selected `.ckpt` files directly in `model_checkpoints/`, with exactly
  one checkpoint per variant. Preserve the filenames
  `<variant>_epoch=<epoch>-val_top5_both=<score>.ckpt`, including any optional
  `-lr=<learning_rate>` suffix.
- Extract the synthetic occlusion dataset into
  `dnn_datasets/occlusion_dataset/`. This directory must contain `metadata.csv`,
  `categories.json`, and the images at the relative paths recorded in
  `metadata.csv`. Preserve the original train/validation/test splits.

The required layout is:

```text
model_checkpoints/
    <variant>_epoch=<epoch>-val_top5_both=<score>.ckpt
dnn_datasets/
    occlusion_dataset/
        metadata.csv
        categories.json
        ...  (images at the paths listed in metadata.csv)
```

These directories belong in the repository root, rather than inside an extra
`occlusion-recurrent-models/` directory. Model-neural RSA finds
`model_checkpoints/` automatically. For the downloaded dataset, pass
`--dataset_dir dnn_datasets/occlusion_dataset` to `dnn.train_model`,
`--dataset-dir dnn_datasets/occlusion_dataset` to `dnn.compute_test_metric`, and
`--dataset-root dnn_datasets/occlusion_dataset` to
`dnn.supplementary_figures.evaluate_synthetic` and
`dnn.supplementary_figures.generate_all`. For
`dnn.supplementary_figures.evaluate_experimental`, pass
`--categories-file dnn_datasets/occlusion_dataset/categories.json`.
These options override the scripts' defaults of `occlusion_dataset/` at the
repository root. See the [network README](dnn/README.md#recognition-and-supplementary-figures)
for complete evaluation commands using this layout.

## Data and preprocessing

Gaussian smoothing (σ = 25 ms) converts spike timestamps into firing-rate
estimates for the population analyses, retaining spikes from −200 ms up to each
trial's reward signal. Rates are sampled from −200 to 450 ms.

After extracting the Zenodo download, the neural inputs have this layout
before preprocessing:

```text
neural_data/
    spike_data/
        M1_02032018_V4_spike_timestamps.xr
        M1_02032018_TEO_spike_timestamps.xr
        ...
    behavioral_timestamps/
        M1_02032018_reward_signal.npy
        ...
    metadata/
        category.nc
    stimuli/
        stimulus<ID>.bmp
        stimulus<ID>_partial.bmp
```

Dates use `DDMMYYYY`. Raw arrays contain trials × neurons × spike timestamps
in milliseconds relative to stimulus onset, with NaN padding. Reward-signal
arrays contain the code-34 event time relative to stimulus onset, with one
positive timestamp per trial in matching order. These arrays are required for
Gaussian preprocessing. `category.nc` maps the eight front and back object
identities to stimulus IDs.

```bash
python preprocess_sessions.py
```

Preprocessing creates `neural_data/gaussian_25ms/` and saves the processed
rates there at 1-ms spacing. This directory is generated by the command above
and is not part of the input layout.

## Cross-temporal decoding — Figure 2

This analysis measures how accurately front- and back-object identities can be
read from population activity, and how well those codes generalize across time.
LDA classifiers compare stimuli differing in one object's identity while holding
the other fixed; V4 and TEO neuron counts are matched.

[![Front-only, back-only, and both-different stimulus comparisons.](docs/assets/fig1d.png)](docs/assets/fig1d.pdf)

The first two comparisons are analyzed; pairs in which both objects differ are
excluded. Chance accuracy is 0.5.

```bash
python -m decoding.cross_temporal_decoding
python -m decoding.cross_temporal_decoding --analysis same-time
python -m decoding.plot_ctd \
  --same-time-dir output/same_time_decoding/linear_discriminant/neuron_matched/1ms \
  --format pdf
```

Cross-temporal matrices use 10-ms spacing and same-time curves use 1-ms spacing.
Plotting selects the separate 1-ms same-time results automatically. Both analysis
commands above supply the required inputs; `--same-time-source ctd-diagonal`
explicitly selects curves at the CTD sampling interval. LDA covariance is estimated from within-stimulus training residuals. Results are
saved in `output/cross_temporal_decoding/` and `output/same_time_decoding/`;
figures are in `figures/fig2/`.

## Cross-decoding — Figure 3

![Isolated-object and fragment cross-decoding, and object-presence detectors.](docs/assets/fig3.png)

Classifiers trained on isolated objects or visible fragments are tested on
occluded back objects to distinguish whole-object from fragment-like coding.
Isolated-object detectors also measure object evidence in front objects, back
objects, and fragments using AUROC, testing suppression by the occluder. The
primary cross-decoding analyses use full neural populations.

```bash
python -m decoding.cross_decoding
python -m decoding.plot_cd --format pdf
python -m decoding.cross_decoding --analysis object_presence_auroc
python -m decoding.plot_cd --analysis object_presence_auroc --format pdf
```

## Representational geometry and variance partitioning — Figure 4

![Peak-time MDS geometry of isolated objects, occlusions, and fragments in V4, TEO1, and TEO2.](docs/assets/fig4.png)

Crossnobis dissimilarities and multidimensional scaling (MDS) show whether
occlusion responses resemble isolated whole objects or their visible fragments.
Variance partitioning separates contributions of retinotopic image content and
object presence, tracking the shift toward amodal representations across regions.

```bash
python -m mds.generate_rdms
python -m mds.mds
python -m mds.mds_plot --format pdf
python -m mds.variance_partitioning --format pdf
```

The six summarized conditions are two isolated objects, the two depth orders
of their occlusion pair, and the two matching fragments. Crossnobis distances
use training-only noise-covariance estimates. Statistical tests use raw distances;
distance-against-zero tests select peak times using other sessions. MDS uses
signed square roots of averaged distances, clipping negative values to zero
only for embedding; heatmaps show signed values. Time-course embeddings show
the evolution of the geometry.

RDM movies are saved at 10-ms spacing in `output/rdms/{M1,M2}/`, summaries in
`output/mds/`, and figures and statistics in `figures/fig4/`. The movies also
supply the model-neural comparisons in Figure 6.

## Space-time factorized encoding models — Figure 5

![Neural and temporal modes of the space-time factorized encoding models.](docs/assets/fig5.png)

Ten models test whether object identity, front-back position, and stimulus
identity determine activity patterns across neurons, their temporal profiles,
or both. Prediction of held-out responses distinguishes compositional object
codes from stimulus-specific and object-dynamics accounts.

```bash
python -m encoding.factorized_encoding --variant baseline-subtracted
python -m encoding.factorized_encoding_model_performance \
  --config baseline-subtracted --format pdf
```

Models use eight temporal bases, a training-only baseline from −200 to −50 ms,
and held-out scoring over 0-450 ms. See [encoding](encoding/README.md) for model
definitions and supplementary comparisons.

## Recurrent networks and model-neural RSA — Figure 6

![Recurrent network with bottom-up, lateral, and top-down connections.](docs/assets/fig6.png)

Networks trained to recognize both objects in synthetic occlusion images test
which recurrent computations explain V4-TEO representational dynamics.
Leave-one-session-out fitting jointly selects model layers and timing for V4
and TEO, then compares model and neural RDM trajectories on the held-out session.

```bash
python -m dnn.model_rsa_bu
python -m dnn.plot_rsa
```

The ten variants are BL5, BL7, BL-w5, BLT5, BT5, BT7, BT-w5, BR5, BR11, and
BR-w5. See [recurrent networks](dnn/README.md) for dataset generation, training,
recognition metrics, and the supplementary cosine-similarity comparison.

## Supplementary analyses

### Visual response latency

A causal spike-density kernel estimates response onset and the delay between
simultaneously recorded V4 and TEO populations. Trial-averaged 1-ms spike counts
are convolved with a unit-integral kernel proportional to
`(1 − exp(−t/1)) exp(−t/20)` over 0-125 ms. Baseline is the mean over −75 to 0 ms;
peak is the first maximum over 0-250 ms. Primary onset estimates use the first
rising crossing of 50% of the baseline-to-peak amplitude. The analysis also
supports a 10% criterion with `--threshold 0.1`; nonpositive amplitudes or
missing crossings yield undefined latencies.

```bash
python -m latency_analysis
```

Inputs are raw `neural_data/spike_data/M*_DDMMYYYY_{V4,TEO}_spike_timestamps.xr`
files. Add `--kernel gaussian` for the σ = 4-ms Gaussian comparison.
Use `--threshold 0.1 0.5` to include both threshold estimates and figures.
CSV summaries in `output/latency_analysis/{causal,gaussian}/` contain neuron and
session latencies and paired TEO−V4 differences. Figures in
`figures/latency_analysis/` show population curves, session medians, and regional
delays. Population curves use baseline-subtracted, peak-normalized responses.

### Face and animacy selectivity

Responses to eight isolated objects characterize face preference in each
recorded population. Following Issa & DiCarlo (2012), each image's baseline is
its mean rate over 0-50 ms. A neuron is visually responsive if at least one
image's 60-160-ms response exceeds its baseline by more than twice the trial
response SEM. A two-segment change-point fit to the cumulative net response
estimates each responsive image's onset between 50 ms and its initial peak
in 50-200 ms. The earliest valid onset defines a common 40-ms measurement
window for all images in that neuron.

Baseline-subtracted rates are averaged with equal image weights. Face preference
compares the two faces with the other six objects; animacy compares faces and
hands with bowl, mug, banana, and watermelon. Both indices use:

$$
\mathrm{SI}=\frac{\mu_{+}-\mu_{-}}{|\mu_{+}|+|\mu_{-}|}.
$$

Positive values indicate face or animate preference. Zero denominators, invalid
onsets, and incomplete response windows give undefined indices. No selectivity
cutoff is applied.

```bash
python -m selectivity_analysis
```

Inputs are `neural_data/metadata/category.nc` and the raw spike files.
Tables in `output/selectivity_analysis/` contain per-neuron measurements and
session summaries. Figures in `figures/selectivity_analysis/` show normalized
histograms and Gaussian density estimates, with equal session weighting and
pointwise SEM. The default plot is face selectivity; `--contrast face animacy`
plots both indices. Undefined indices are recorded in tables and excluded from densities.

### Classifier and population-size controls

Linear SVM decoding checks whether temporal-generalization results depend on
LDA. Neuron-matched AUROC controls population size in the object-presence analysis.

```bash
python -m decoding.cross_temporal_decoding --classifier svm
python -m decoding.cross_temporal_decoding --classifier svm --analysis same-time
python -m decoding.plot_ctd --classifier svm \
  --same-time-dir output/same_time_decoding/svm/neuron_matched/1ms --format pdf
python -m decoding.cross_decoding --analysis object_presence_auroc --match-neurons
python -m decoding.plot_cd --analysis object_presence_auroc --match-neurons --format pdf
```

### Temporal-generalization model

A Gaussian model separates decoding strength from temporal stability by fitting
the symmetrized, chance-subtracted accuracy matrix:

$$
\widehat Y(t_1,t_2)=a(t_1)a(t_2)
\exp\left[-\frac{(t_1-t_2)^2}{2\sigma^2}\right],\qquad a(t)\geq0.
$$

The envelope captures decoding strength; σ measures generalization width.
Paired Wilcoxon tests compare widths with Holm correction.

```bash
python -m decoding.semi_parametric_gat_model
python -m decoding.semi_parametric_gat_stats
python -m decoding.plot_semi_parametric_gat_model --format pdf
```

### Encoding modes and model complexity

Fitted neural and temporal modes illustrate the encoding hypotheses. Expanded
temporal bases and parameter-matched comparisons test whether model performance
reflects temporal flexibility or parameter count. Commands are in the
[encoding README](encoding/README.md#supplementary-analyses).

### V4 results by monkey

Separate M1 and M2 summaries assess consistency and individual differences in
V4 decoding, geometry, and encoding.

```bash
python -m decoding.plot_ctd --v4-only \
  --same-time-dir output/same_time_decoding/linear_discriminant/neuron_matched/1ms \
  --format pdf
python -m decoding.plot_cd --analysis v4_only --format pdf
python -m mds.variance_partitioning --v4-only --format pdf
python -m encoding.factorized_encoding_model_performance \
  --config baseline-subtracted --v4-only --format pdf
```

### Network recognition and fitting diagnostics

Both-object recognition accuracy evaluates the trained networks on synthetic
and experimental stimuli. Layer and timing landscapes show how model dynamics
are aligned to each monkey's neural responses. Commands are in the
[network README](dnn/README.md#recognition-and-supplementary-figures).
