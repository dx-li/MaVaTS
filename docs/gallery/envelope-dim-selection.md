# Envelope dimension selection: an air-quality walkthrough

[Gallery and data protocol](../real-world-examples.md) · [All examples](index.md) · [API](https://dx-li.github.io/MaVaTS/mavats.html#select_envelope_dims)

## Question and applicability

Can yesterday's station-by-pollutant pattern predict tomorrow's transformed observations?

BIC searches only the predeclared positive envelope grid on training data. Selection uncertainty is not propagated into forecasts.

Paper attribution: [samadi2026envelope](../citations.md#samadi2026envelope).

## Data and execution

Observed Beijing data: (365, 4, 3) = day × station × pollutant.
Train: January–September 2014 (273 days). Held out: October–December (92 days).
The [shared protocol](../real-world-examples.md#data-and-preprocessing) specifies
provenance, missingness, and training-only preprocessing.

```bash
python -m examples.air_quality --methods envelope-dim-selection --output /tmp/mavats-gallery
```

```python
from examples.air_quality.data import load, preprocess
from examples.air_quality.cases import CASES
case = next(c for c in CASES if c.id == "envelope-dim-selection")
dates, values, counts = load()
x, observed, preprocessing = preprocess(values, counts, train=273, tensor=False)
from mavats import select_envelope_dims
result = select_envelope_dims(x[:273], max_dims=(2, 2), criterion='bic', max_iter=100)
```

## Computed result

Run status: **completed**. [Full diagnostics](envelope-dim-selection.json) include
warnings, convergence, preprocessing counts and method-specific quantities.

Training cells imputed: 142; held-out cells imputed: 62. Gaps in the observed trace mark insufficient readings; predictions over those gaps are not scored.

Computed forecast_mse: **1.6553** over 1042 observed target cells. Previous-day MSE: 1.8212; fixed-training-mean MSE: 1.6649.

![Envelope dimension selection: computed output and diagnostics](envelope-dim-selection.png)

[Numerical plot/score arrays](envelope-dim-selection.npz) and [run provenance](provenance.json)
allow checking displayed results. No causal, health or regulatory conclusion follows.
