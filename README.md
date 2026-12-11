# An amodal code for occluded objects emerges in primate visual cortex

Wenxuan Guo, Matthew Ainsworth, Tim C. Kietzmann, Marieke Mur,
Heiko H. Schütt, Fan L. Cheng, Mark J. Buckley, John Duncan,
Andrew H. Bell, and Nikolaus Kriegeskorte

[![arXiv](https://img.shields.io/badge/arXiv-2612.17160-b31b1b.svg)](https://arxiv.org/abs/2612.17160)

This repository contains the data analysis and modeling
code for our [paper](https://arxiv.org/abs/2612.17160).

Using neural recordings from macaque V4 and posterior inferotemporal cortex, this study examines 
how amodal object representations emerge under occlusion, characterizes the joint encoding of 
object identity and front-back position, and identifies lateral recurrence as a candidate 
computational mechanism underlying these representational dynamics.

[![Figure 1. Occlusion stimuli, viewing task, recording sites, and decoding comparisons.](docs/assets/fig1.png)](docs/assets/fig1.pdf)

Recordings are labeled **M1** and **M2**. Anatomical filenames use `TEO`;
**TEO1** denotes M1's TEO recordings and **TEO2** denotes M2's. Main V4
analyses pool sessions across monkeys.

## Environment setup

Use Python 3.12 and run commands from the repository root:

```bash
python3.12 -m venv .venv-monkey-occlusion
source .venv-monkey-occlusion/bin/activate
python -m pip install -r requirements.txt
```

Use `--n-jobs` to enable parallel processing where supported.

Figures use Helvetica Neue when it is installed (as on macOS) or when a copy of
`HelveticaNeue.ttc` is placed in the repository root; otherwise they fall back to
Helvetica, Arial, or DejaVu Sans. The font is not included in this repository.

## Data and models

### Neural recordings and experimental stimuli

The neural data will be made available upon publication in a journal.
The Zenodo record is currently an unpublished draft accessible to editors 
and reviewers through a private link provided to the journal.
Once available, place the `neural_data/` folder in the repository root
using the directory structure described below.

### Recurrent model checkpoints and model training dataset

Download the model checkpoints and training dataset from
[Hugging Face](https://huggingface.co/wenx-guo/occlusion-recurrent-models).

Place one checkpoint per model variant in `model_checkpoints/` and
extract the dataset into `dnn_datasets/occlusion_dataset/`,
preserving the original filenames, directory structure, and
train/validation/test splits.

```text
model_checkpoints/
    <variant>_epoch=<epoch>-val_top5_both=<score>.ckpt
dnn_datasets/
    occlusion_dataset/
        metadata.csv
        categories.json
        ...  (images at the paths listed in metadata.csv)
```

See the [network README](dnn/README.md) for instructions on model training,
evaluation, and supplementary figure generation.

## Data and preprocessing

Gaussian smoothing (σ = 25 ms) converts spike timestamps into firing-rate
estimates, retaining spikes from −200 ms up to each trial's reward signal.
Rates are sampled from −200 to 450 ms relative to stimulus onset.

Expected neural data layout:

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

Dates use `DDMMYYYY`. Spike timestamps and reward signals are expressed in
milliseconds relative to stimulus onset. The file `category.nc` maps
object identities to stimulus IDs.

```bash
python preprocess_sessions.py
```

Preprocessed firing rates are saved at 1-ms resolution in
`neural_data/gaussian_25ms/`.

## Cross-temporal decoding — Figure 2

This analysis characterizes the temporal dynamics of front- and back-object representations 
under occlusion using same-time and cross-temporal decoding. Linear discriminant analysis (LDA) 
classifiers discriminate between pairs of stimuli that differ in the identity of one object 
while sharing the identity of the other. Same-time decoding quantifies the decodability of object 
identity at each time point, whereas cross-temporal decoding assesses the temporal stability of 
these representations. Neuron counts are matched across V4 and TEO to enable comparisons between
regions.

[![Front-only, back-only, and both-different stimulus comparisons.](docs/assets/fig1d.png)](docs/assets/fig1d.pdf)

```bash
python -m decoding.cross_temporal_decoding
python -m decoding.cross_temporal_decoding --analysis same-time
python -m decoding.plot_ctd \
  --same-time-dir output/same_time_decoding/linear_discriminant/neuron_matched/1ms \
  --format pdf
```

Same-time decoding uses 1-ms resolution and cross-temporal decoding
uses 10-ms resolution.

Results are saved in `output/cross_temporal_decoding/` and
`output/same_time_decoding/`, and figures in `figures/fig2/`.

### Temporal-generalization model

To quantify the temporal generalizability of object representations, we developed 
a semi-parametric model combining a non-parametric temporal envelope with a Gaussian generalization kernel.
The temporal envelope captures time-varying decoding strength, while the Gaussian 
kernel width quantifies temporal generalizability, enabling comparisons of 
temporal generalizability between front and back objects, as well as between regions.

```bash
python -m decoding.semi_parametric_gat_model
python -m decoding.semi_parametric_gat_stats
python -m decoding.plot_semi_parametric_gat_model --format pdf
```

## Cross-decoding — Figure 3

![Isolated-object and fragment cross-decoding, and object-presence detectors.](docs/assets/fig3.png)

Binary classifiers trained on isolated objects or their visible fragments are 
tested on occluded back objects to distinguish whole-object from fragment-like representations. 
Separately, one-vs-rest object detectors trained on isolated objects quantify object identity 
information in front objects, back objects, and fragments using AUROC.

```bash
python -m decoding.cross_decoding
python -m decoding.plot_cd --format pdf
python -m decoding.cross_decoding --analysis object_presence_auroc
python -m decoding.plot_cd --analysis object_presence_auroc --format pdf
```

## Representational geometry and variance partitioning — Figure 4

![Peak-time MDS geometry of isolated objects, occlusions, and fragments in V4, TEO1, and TEO2.](docs/assets/fig4.png)

Representational similarity analysis (RSA) using crossnobis dissimilarities characterizes 
the full representational geometry of isolated objects, visible fragments, and object-object 
occlusion stimuli. Multidimensional scaling (MDS) visualizes this geometry. 
Variance partitioning quantifies the relative contributions of retinotopic image content 
and object presence to the representational geometry, tracking the emergence of amodal 
object representations across cortical regions.

```bash
python -m mds.generate_rdms
python -m mds.mds
python -m mds.mds_plot --format pdf
python -m mds.variance_partitioning --format pdf
```

RDM movies are saved in `output/rdms/{M1,M2}/`, summaries in
`output/mds/`, and figures and statistics in `figures/fig4/`.
The RDM movies are also required for the model-neural comparisons in Figure 6.

## Space-time factorized encoding models — Figure 5

![Neural and temporal modes of the space-time factorized encoding models.](docs/assets/fig5.png)

A family of ten space-time factorized encoding models (stFEMs) tests systematic hypotheses 
about how object identity, front-back position, and stimulus identity determine neural 
population patterns and their temporal profiles. Cross-validated prediction of held-out 
responses evaluates assumptions about the compositionality, position dependence, and 
temporal dynamics of object representations.

```bash
python -m encoding.factorized_encoding --variant baseline-subtracted
python -m encoding.factorized_encoding_model_performance \
  --config baseline-subtracted --format pdf
```

See the [encoding README](encoding/README.md) for model definitions
and supplementary comparisons.

## Recurrent networks and model-neural RSA — Figure 6

![Recurrent network with bottom-up, lateral, and top-down connections.](docs/assets/fig6.png)

Recurrent convolutional networks trained to recognize both objects in synthetic occlusion images 
test which recurrent mechanisms best explain neural representational dynamics. 
Using leave-one-session-out cross-validation, model RDM movies are jointly fitted to neural RDM 
movies in V4 and TEO by optimizing layer assignments, response onset, and a shared timestep duration. 
The fitting constrains V4 to an earlier layer than TEO, with one timestep of delay per layer transition. 
Model performance is quantified by the correlation between predicted and measured RDM movies in held-out sessions.

```bash
python -m dnn.model_rsa_bu
python -m dnn.plot_rsa
```

This analysis requires the model checkpoints, experimental stimuli,
and neural RDM movies generated for Figure 4.

See the [network README](dnn/README.md) for model architectures,
dataset generation, training, and supplementary analyses.

## Supplementary analyses

### Visual response latency

A causal spike-density kernel estimates response onset and the delay
between simultaneously recorded V4 and TEO populations.

```bash
python -m latency_analysis
```

Use `--kernel gaussian` for the Gaussian-kernel control and
`--threshold 0.1 0.5` to evaluate both onset criteria.

Results are saved in `output/latency_analysis/` and
`figures/latency_analysis/`.

### Face and animacy selectivity

Responses to isolated objects characterize face and animacy
selectivity in each recorded population.

```bash
python -m selectivity_analysis
```

Use `--contrast face animacy` to evaluate both types of selectivity.

Results are saved in `output/selectivity_analysis/` and
`figures/selectivity_analysis/`.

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

### Encoding modes and model complexity

Fitted neural and temporal modes illustrate the encoding hypotheses. Expanded
temporal bases and parameter-matched comparisons test whether model performance
reflects temporal flexibility or parameter count.

See the [encoding README](encoding/README.md#supplementary-analyses).

### V4 results by monkey

Separate M1 and M2 summaries assess consistency and individual differences in
V4 decoding, geometry, and encoding.

```bash
python -m decoding.plot_ctd --v4-only \
  --same-time-dir output/same_time_decoding/linear_discriminant/neuron_matched/1ms \
  --format pdf
python -m decoding.plot_cd --analysis v4_only --format pdf
python -m mds.variance_partitioning --v4-only --format pdf
```

### Network recognition and fitting diagnostics

Both-object recognition accuracy evaluates the trained networks on synthetic
and experimental stimuli. Layer and timing landscapes show how model dynamics
are aligned to each monkey's neural responses.

See the [network README](dnn/README.md#recognition-and-supplementary-figures).

## Citation

If you use this code, model checkpoints, or training dataset in your research,
please cite our paper:

```bibtex
@article{guo_amodal_2026,
  title   = {An amodal code for occluded objects emerges in primate visual cortex},
  author  = {Guo, Wenxuan and Ainsworth, Matthew and
             Kietzmann, Tim C. and Mur, Marieke and
             Sch{\"u}tt, Heiko H. and Cheng, Fan L. and
             Buckley, Mark J. and Duncan, John and
             Bell, Andrew H. and Kriegeskorte, Nikolaus},
  journal = {arXiv preprint arXiv:2612.17160},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.17160}
}
```