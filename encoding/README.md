# Space-time factorized encoding models

The analysis in Figure 5 tests how object identity and
front–back position determine population patterns and their temporal profiles.
Ten space-time factorized encoding models (stFEMs) predict responses to the
56 occlusion stimuli and are compared on held-out repetitions.
Plotting defaults to the baseline-subtracted configuration and PDF output.
Run commands from the repository root using processed rates in
`neural_data/gaussian_25ms/` and `neural_data/metadata/category.nc`.

## Model hypotheses

![Neural and temporal modes of the space-time factorized encoding models.](../docs/assets/fig5.png)

Each response is a neural pattern multiplied by a temporal profile, or the sum
of separate front- and back-object contributions. The labels identify which
properties determine the neural mode (`n`) and temporal mode (`t`): object
identity (`O`), position (`P`), or complete stimulus (`S`).

| Model | Neural mode | Temporal mode |
| --- | --- | --- |
| `nO_t` | Object | Shared |
| `nO_tP` | Object | Position |
| `nO_tPO` | Object | Position × object |
| `nO_tPS` | Object | Position × stimulus |
| `nPO_tP` | Position × object | Position |
| `nP_tO` | Position | Object |
| `nPO_tO` | Position × object | Object |
| `nPS_tO` | Position × stimulus | Object |
| `nS_t` | Stimulus | Shared |
| `nS_tS` | Stimulus | Stimulus |

The models distinguish compositional object codes, position-dependent object
patterns, object-specific dynamics, and holistic stimulus codes.

## Fitting and held-out prediction

Fits use eight nonnegative raised-cosine temporal bases over −200 to 450 ms.
Each fold subtracts a neuron-specific baseline estimated only from training
trials over −200 to −50 ms, then evaluates predictions on held-out repetitions
from 0 to 450 ms. Initializations are selected by the penalized training objective.

```bash
python -m encoding.factorized_encoding --variant baseline-subtracted
python -m encoding.factorized_encoding_model_performance \
  --config baseline-subtracted --format pdf
```

Full-tensor R² measures prediction across stimuli, neurons, and time.
Stimulus-dependent R² first centers prediction and target across stimuli at
each neuron and time point. Paired session-level model comparisons use exact
two-sided Wilcoxon tests, with Holm correction across 45 pairs per region and
metric. Empirical repetition-mean noise references contextualize prediction
accuracy.

Results are saved under `output/factorized_encoding/`; figures and CSV summaries
are in `figures/fig5/<configuration>/`. `--config baseline-subtracted` selects
the saved baseline-subtracted configuration; use its full directory name if
several configurations are present.

### Alternative response treatments

The default `baseline-subtracted` variant analyzes baseline-adjusted responses.
The `full` variant fits raw responses to assess the influence of baseline activity.
Select it with `--variant full` when fitting and `--config full` when plotting.

## Supplementary analyses

### Fitted neural and temporal modes

The mode illustration uses a neuron-rich TEO2 session by default; select another
region with `--example-roi TEO1`, or a particular recording with
`--example-session M2_DDMMYYYY`. Example neural weights show object and position tuning. Session-averaged
temporal profiles show how front- and back-object contributions unfold.
Temporal factors use a unit-RMS neural-factor convention, so their amplitudes
are in arbitrary units.

```bash
python -m encoding.plot_factorized_encoding_examples --config baseline-subtracted --format pdf
python -m encoding.plot_factorized_encoding_temporal_modes --config baseline-subtracted --format pdf
```

### Model complexity and temporal capacity

Performance versus parameter count assesses model capacity. Expanding `nP_tO`'s
temporal basis and matching its parameter count to `nO_tP` tests whether the
object-dynamics model's lower performance reflects limited temporal flexibility.
The primary ten-model comparison uses eight bases.

```bash
python -m encoding.plot_factorized_encoding_parameters --config baseline-subtracted --format pdf
python -m encoding.factorized_encoding_complexity --variant baseline-subtracted
python -m encoding.plot_factorized_encoding_complexity --config baseline-subtracted --format pdf
```

The sweep includes all 66 samples in the −200…450-ms grid. Parameter-matched
comparisons use sessions where matching is attainable. Paired Wilcoxon tests
use Holm correction across the planned comparisons within each region and metric.

### Within-session contrasts and regional summaries

Session-centered performance removes shared session offsets to highlight model
differences. Separate V4 summaries assess consistency across M1 and M2.
The performance command produces absolute, session, and session-centered views;
performance and complexity plotters also produce regional views with V4
separated by monkey.

```bash
python -m encoding.factorized_encoding_model_performance \
  --config baseline-subtracted --v4-only --format pdf
```
