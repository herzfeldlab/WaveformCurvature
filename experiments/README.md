# Experiments

Analysis code for Jones & Herzfeld (2026): how well the continuous dynamics of action potentials separate spikes from noise and artifacts.

### Setup

From the repository root:

```bash
pip install -e ".[experiments]" scipy pandas
cd experiments
```

### Analyses

| Figure | Module | Question |
|---|---|---|
| 1 | [`smooth.py`](./smooth.py) | Are spikes smooth and noise not? |
| 1 | [`biophysics.py`](./biophysics.py) | Why are extracellular spikes smooth? |
| 1 | [`common.py`](./common.py) | Curvature metric and shared statistics |
| 2, 3 | [`artifact_benchmark.py`](./artifact_benchmark.py) | Does curvature separate spikes from synthetic artifacts? |
| 4 | [`sorting.py`](./sorting.py) | Can curvature make a lower Mountainsort5 threshold pay off? |

### Usage

```python
import numpy as np
from common import highpass_normalize
from smooth import spike_noise_clips, class_summary

rng = np.random.default_rng(0)
x = highpass_normalize(trace, fs)  # one channel
spikes, noise, _ = spike_noise_clips(x, fs, gt_times, rng)  # gt_times in samples
summary = class_summary(spikes, noise, rng)
```

`sorting.py` takes the spike detector as an argument and expects preprocessed, MAD-normalised recordings.
