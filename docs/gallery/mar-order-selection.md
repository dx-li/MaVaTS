# MAR lag-order selection: an air-quality walkthrough

[Gallery and data protocol](../real-world-examples.md) · [All examples](index.md) · [API](https://dx-li.github.io/MaVaTS/mavats.html#select_mar_order)

## Question and applicability

Can yesterday's station-by-pollutant pattern predict tomorrow's transformed observations?

BIC compares candidate lag orders on the common training window only. Selection uncertainty is not included in subsequent forecasts.

Paper attribution: [chen2021mar](../citations.md#chen2021mar), [tashman2000evaluation](../citations.md#tashman2000evaluation).

## Data and execution

Observed Beijing data: (365, 4, 3) = day × station × pollutant.
Train: January–September 2014 (273 days). Held out: October–December (92 days).
The [shared protocol](../real-world-examples.md#data-and-preprocessing) specifies
provenance, missingness, and training-only preprocessing.

```bash
python -m examples.air_quality --methods mar-order-selection --output /tmp/mavats-gallery
```

```python
from examples.air_quality.data import load, preprocess
from examples.air_quality.cases import CASES
case = next(c for c in CASES if c.id == "mar-order-selection")
dates, values, counts = load()
x, observed, preprocessing = preprocess(values, counts, train=273, tensor=False)
from mavats import select_mar_order
result = select_mar_order(x[:273], max_order=3, criterion='bic', fit_intercept=True, max_iter=500)
```

## Computed result

Run status: **completed**. [Full diagnostics](mar-order-selection.json) include
warnings, convergence, preprocessing counts and method-specific quantities.

Training cells imputed: 142; held-out cells imputed: 62. Gaps in the observed trace mark insufficient readings; predictions over those gaps are not scored.

Computed forecast_mse: **1.5087** over 1042 observed target cells. Previous-day MSE: 1.8212; fixed-training-mean MSE: 1.6649.

![MAR lag-order selection: computed output and diagnostics](mar-order-selection.png)

[Numerical plot/score arrays](mar-order-selection.npz) and [run provenance](provenance.json)
allow checking displayed results. No causal, health or regulatory conclusion follows.
