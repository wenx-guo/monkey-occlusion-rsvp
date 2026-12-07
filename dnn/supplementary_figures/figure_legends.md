# Supplementary network figure legends

## Figure S1. Recognition of synthetic and experimental occluded objects

**a**, Both-object recognition accuracy across biologically unrolled model
timesteps on the synthetic test set and the 56 experimental occlusion stimuli.
Top-2 and top-5 accuracy require both true categories among the highest-scoring
predictions. Readouts begin at timestep 7. Colors identify recurrent families;
line styles distinguish variants. Each subplot has its own vertical scale.
**b**, Front- and back-object top-k inclusion accuracy for the base recurrent
models on synthetic test images. **c**, Final-timestep recognition across five
bins of object-mask intersection-over-union (IoU), with image counts per bin.
IoU measures overlap between masks, rather than the back object's visible fraction.
**d**, Experimental recognition by identity and front/back role, with occluded
pairs and isolated objects summarized separately. **e**, Conditional error
summaries for BLT(5), using BL(5) when BLT(5) predictions are unavailable. Counts
identify the highest-ranked incorrect category among the top-five predictions
when a target is missed by the top-two predictions; both present categories
are excluded from incorrect-category counts. The readout is unordered and
multilabel, with front/back accuracy assigned from stimulus metadata.

## Figure S2. Held-out neural and model representational dynamics

RDMs at 50, 100, 150, 200, 250, and 300 ms for one held-out session and region.
Rows show neural RDMs and predictions from BT(5), BR(5), BL(5), and BLT(5).
Both axes contain the same 64 conditions, grouped by front-object identity:
seven occlusion pairs followed by the corresponding isolated object.

The example has the highest BL(5) region-specific held-out correlation across
sessions and monkeys. It illustrates representational structure rather than
population-average model performance. The session-selection CSV identifies the
session, region, and fitted parameters. Model layers and timing are fitted
without the displayed session. Neural RDMs use full-covariance crossnobis
distances after Gaussian smoothing (σ = 25 ms); model RDMs use squared Euclidean
distances divided by feature count. Temporal alignment uses linear interpolation
and extrapolation, with extrapolated snapshots labeled.

Each row is standardized using the mean and population SD of all off-diagonal
distances pooled across the six displayed times. Model pre-onset snapshots are
excluded from the normalization reference. Colors use a symmetric blue–white–red
scale centered at the row's pooled mean, with fixed limits across snapshots.
The diagonal is excluded from normalization and RSA. Pre-onset predictions have
raw zero distances and display as uniform white panels labeled “before model
onset”; CSVs record their standardized value, `−mu/sd`, separately from the
plotted value. Display normalization applies only to the figure; RSA uses the
full-trajectory distances. Pearson correlation is the default comparator.

## Figure S3. Layer assignments and temporal fitting of recurrent models

**a,b**, Training-session fitting landscapes for each monkey, excluding the
held-out session. Four panels show V4/TEO layer assignments for BL(5), BT(5),
BLT(5), and BR(5). Each cell gives the maximum joint training similarity over
temporal candidates, averaging V4 and TEO scores. The remaining panels show the
BL(5) temporal grid for its selected layer pair, expressed in V4-onset and
TEO-onset coordinates. Stars mark the training-selected parameters.
**c**, Layer and timing parameters across held-out sessions, paired across
models within each monkey. **d**, Held-out similarities between flattened
neural and model RDM trajectories for M1 V4, M1 TEO1, M2 V4, and M2 TEO2,
showing individual sessions and model means. These panels describe the fitted
parameters and scores; model-comparison inference is reported with the main
RSA results.

### TEO-onset coordinates

For the selected layer pair, ΔL is the TEO layer index minus the V4 layer index:

`TEO onset = V4 onset + ΔL × timestep duration`.

The horizontal axis is model-timestep duration; the vertical axis is the inferred
TEO onset. Color shows the joint V4/TEO training score, using the same candidates
as the V4-onset panel. Sheared grid cells follow this coordinate transformation.
The slanted boundary follows the timing constraint and does not estimate a
biological latency–duration relationship. Similar scores over a broad region
indicate limited identification of individual temporal parameters.
