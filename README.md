# PLMdenoise

**Probabilistic Longitudinal Microbiome Denoising with Flexible Post-event Responses**

[PyPI v0.1.0](https://pypi.org/project/plmdenoise/) | Python 3.10+

## Overview

PLMdenoise estimates taxon abundance trajectories from repeated microbiome count measurements. Counts can fluctuate with sequencing depth, and an observed zero can occur even when a taxon is present. The model combines a zero-inflated negative binomial observation model with smooth background trajectories and flexible responses to recorded events. It returns posterior estimates of microbial composition, latent log abundance and the probability of structural absence.

## Installation

```bash
pip install plmdenoise
```

## Quick start

This example follows the [synthetic data script](https://github.com/GengS2000/plmdenoise/blob/main/examples/synthetic.py). Four subjects are sampled at six visits. The first two experience an event between visits at times 2 and 3. For those subjects, the simulated count rate for the first taxon doubles after the event.

```python
import numpy as np
import torch

from plmdenoise import EventAwareDenoiser, m4_flex_config

torch.set_num_threads(1)
rng = np.random.default_rng(12)
times = np.tile(np.arange(6, dtype=float), (4, 1))
depth = np.full(times.shape, 2000.0)
batch = np.zeros(times.shape, dtype=int)
events = np.array([2.5, 2.5, np.nan, np.nan])

rates = np.broadcast_to([12., 20., 30.], (*times.shape, 3)).copy()
rates[:2, 3:, 0] *= 2
counts = rng.poisson(rates)

# Short fitting runs keep this CPU example quick. For analysis, start with m4_flex_config().
config = m4_flex_config(
    map_steps=5, vi_steps=8, map_starts=1, posterior_samples=8, early_stopping=False
)
fit = EventAwareDenoiser(config).fit(counts, times, depth, batch, event_times=events)
posterior = fit.posterior()
composition = posterior["composition_mean"]
print(composition.shape)  # (4, 6, 3)
```

To plot the first subject's estimated composition, install Matplotlib (`pip install matplotlib`) and continue in the same session.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
for j in range(composition.shape[2]):
    ax.plot(times[0], composition[0, :, j], marker="o", label=f"Taxon {j + 1}")
ax.axvline(events[0], color="black", linestyle="--", label="Event")
ax.set(xlabel="Time", ylabel="Posterior mean relative abundance", title="Subject 1")
ax.legend()
fig.tight_layout()
plt.show()
```

## Input and output

For `N` subjects, `T` visits and `K` taxa, pass the following arrays to `fit`.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `Y` | (N, T, K) | Raw counts. Observed entries must be nonnegative integers. |
| `times` | (N, T) | Finite visit times, strictly increasing within each subject. |
| `depth` | (N, T) | Positive sequencing depth or exposure per visit. |
| `batch` | (N, T) | Nonnegative integer batch labels. Use zeros for a single batch. |
| `event_times` (optional) | (N,) or (N, E) | Event times in the same units as `times`, with one column per event type. Use `np.nan` for an event a subject did not experience. |
| `mask` (optional) | (N, T, K) | Boolean array. True marks an observed count, including a measured zero. |
| `group` (optional) | (N,) | One binary group label per subject. |

Without a mask, finite nonnegative counts are treated as observed. Each taxon needs at least one observation. Visit times, depths and batch labels must be valid even at masked visits.

Three summaries in `fit.posterior()` have the same shape as `Y`:

| Key | Interpretation |
| --- | --- |
| `composition_mean` | Mean relative abundance. Each posterior draw accounts for structural absence and is normalized across taxa before averaging. |
| `Z_mean` | Mean latent log abundance before accounting for structural absence. |
| `absence_probability_mean` | Estimated probability of structural absence for each subject, visit and taxon. |

## Command line

Supply a NumPy `.npz` archive using the argument names above. For the quick-start data, create the archive with `np.savez("input.npz", Y=counts, times=times, depth=depth, batch=batch, event_times=events)`.

```bash
plmdenoise input.npz --out results
```

The command writes posterior arrays to `input_denoised.npz`, the fitted model to `input_fit.pt` and diagnostics to `input_diagnostics.json` in the output directory.

## Project resources

- [Analysis scripts](https://github.com/GengS2000/plmdenoise/tree/main/analysis)
- [Questions and bug reports](https://github.com/GengS2000/plmdenoise/issues)
