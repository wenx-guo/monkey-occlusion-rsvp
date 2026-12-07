# Recurrent networks and model–neural RSA

The analysis in Figure 6 tests which recurrent computations
best explain the changing neural geometry of occluded objects. Networks learn
to recognize both objects in synthetic occlusion images; their representational
dynamics are then compared with V4 and TEO recordings.
Plots use PDF output and Pearson correlation by default.
Run commands from the repository root after [environment setup](../README.md#environment-setup).

## Synthetic occlusion dataset

Pairs of segmented objects are composed on colored backgrounds to vary object
identity, spatial arrangement, and occlusion. Training uses 82 categories, with
separate object exemplars and category combinations for validation and testing.

Place transparent PNG cutouts in
`dnn_datasets/obj_segment_dataset/<category>/*.png`. Each category needs at least
100 exemplars by default. A 100-image example is:

```bash
python -m dnn.objClutter --n_train 80 --n_val 10 --n_test 10 --seed 42
```

Images, `metadata.csv`, and `categories.json` are written to
`dnn_datasets/occlusion_dataset/`. Full-size defaults are 480,000 training,
20,000 validation, and 20,000 test images. `--im_dir` and `--output_dir` select
other locations; use a separate output directory for a small example dataset.

## Architectures and training

![Recurrent network with bottom-up, lateral, and top-down connections.](../docs/assets/fig6.png)

Biologically unrolled networks propagate activity through six convolutional
layers over 12 timesteps. The recurrent families test lateral connections
(BL), top-down feedback (BT), both (BLT), and ramping self-connections (BR).
Wider and larger-kernel variants control model capacity.

| Family | Variants |
| --- | --- |
| Lateral recurrence | `BL5`, `BL7`, `BL-w5` |
| Lateral recurrence and feedback | `BLT5` |
| Top-down feedback | `BT5`, `BT7`, `BT-w5` |
| Ramping self-connections | `BR5`, `BR11`, `BR-w5` |

The training objective is multilabel focal binary cross-entropy, with both
object categories as targets. Checkpoints are selected by validation top-5
both-object accuracy. For example, train BL5 with:

```bash
python -m dnn.train_model --network_type BL \
  --dataset_dir dnn_datasets/occlusion_dataset --save_root_dir model_checkpoints_bl5
```

Place one selected checkpoint per variant in `model_checkpoints/`, named
`<variant>_epoch=<epoch>-val_top5_both=<score>.ckpt` (optionally with a learning-rate
suffix). To collect checkpoints from a local training directory:

```bash
python -m dnn.copy_checkpoints /path/to/trained_models
```

## Model–neural representational similarity

Squared-Euclidean model RDMs are aligned to crossnobis neural RDM trajectories.
Within each monkey, leave-one-session-out fitting jointly selects V4 and TEO
layers, V4 onset, and a shared model-timestep duration. V4 must precede TEO in
layer order. Held-out correlations assess generalization to unseen sessions.

Required inputs are the selected checkpoints, the 64 non-partial experimental
images in `neural_data/stimuli/`, and neural RDM movies in
`output/rdms/{M1,M2}/` from [RDM generation](../README.md#representational-geometry-and-variance-partitioning--figure-4).

```bash
python -m dnn.model_rsa_bu
python -m dnn.plot_rsa
```

These examples compare trajectories over 0–450 ms with Pearson correlation.
Held-out V4 and TEO scores are averaged per session. Model comparisons use
paired two-sided tests on Fisher-z-transformed joint scores, with Holm correction.
Fits and model RDM caches go to `output/dnn/`; figures and statistics go to
`figures/fig6/`.

### Cosine-similarity comparison

Cosine similarity preserves the crossnobis zero, providing a complementary
comparison to mean-centered Pearson correlation.

```bash
python -m dnn.model_rsa_bu --compare-method cosine
python -m dnn.plot_rsa --compare-method cosine
```

## Recognition and supplementary figures

Top-2 and top-5 both-object accuracy measure whether both true categories occur
among the highest-scoring predictions. Experimental recognition, synthetic
occlusion-severity summaries, and layer/timing landscapes characterize model
behavior and the alignment to neural dynamics.

Use the full dataset matching the selected models, including its
`metadata.csv`, `categories.json`, and images:

```bash
DNN_DATASET_DIR=dnn_datasets/occlusion_dataset

for model in BL5 BL7 BL-w5 BLT5 BT5 BT7 BT-w5 BR5 BR11 BR-w5; do
  python -m dnn.compute_test_metric --model "$model" --dataset-dir "$DNN_DATASET_DIR"
  python -m dnn.supplementary_figures.evaluate_experimental \
    --model "$model" --categories-file "$DNN_DATASET_DIR/categories.json"
  python -m dnn.supplementary_figures.evaluate_synthetic \
    --model "$model" --dataset-root "$DNN_DATASET_DIR"
done

python -m dnn.supplementary_figures.generate_all --dataset-root "$DNN_DATASET_DIR"
```

The RDM illustration shows 50–300 ms at 50-ms intervals, including 250 ms.
Supplementary panels and CSVs are saved in `figures/fig6/fig_s1/`, `fig_s2/`,
and `fig_s3/`. Add `--compare-method cosine` to the final command for the
corresponding RSA panels. Panel descriptions are in
[figure legends](supplementary_figures/figure_legends.md).
