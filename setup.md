# Time-Series Forecasting: Setup Guide

## Before You Start

This module uses the same `ml` conda environment from Module 3.1. If you haven't set it up yet, follow the setup from **3.1-supervised-learning/setup.md** first.

## Quick Start

Activate the environment and verify all required packages are installed:

```bash
conda activate ml
python -c "import pandas; print(f'pandas version: {pandas.__version__}')"
```

## Smoke Test: Import All Required Modules

Run this Python script to confirm all key packages are available:

```python
# Test time-series libraries
import pandas as pd
print("✓ pandas imported")

import numpy as np
print("✓ numpy imported")

import matplotlib.pyplot as plt
print("✓ matplotlib imported")

# Test statsmodels for ARIMA
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
print("✓ statsmodels ARIMA imported")

# Test evaluation metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error
print("✓ sklearn metrics imported")

# Verify all imports successful
print("\nAll imports successful! You're ready to start time-series forecasting.")
```

If you see `✓` marks for all imports, you're good to go.

## Troubleshooting

### Import Error: `No module named 'statsmodels'`

statsmodels is not included in the default ML environment. Install it:

```bash
conda activate ml
pip install statsmodels --break-system-packages
```

If that doesn't work, try:

```bash
pip install --user statsmodels
```

### Import Error: `No module named 'sklearn'`

Your conda environment may not be activated. Run:

```bash
conda activate ml
```

Then retry the smoke test.

### ARIMA not found

If you get `No module named 'statsmodels.tsa.arima'`, your statsmodels version is too old. Upgrade:

```bash
pip install --upgrade statsmodels --break-system-packages
```

### Jupyter kernel issues

If you're using Jupyter notebooks, ensure the `ml` environment is your active kernel:

```bash
conda activate ml
python -m ipykernel install --user --name ml --display-name "Python (ML)"
```

Then restart Jupyter and select the "Python (ML)" kernel from the Kernel menu.

## What You've Just Verified

You now have access to:
- **pandas & numpy**: Data manipulation and numerical computing
- **matplotlib**: Visualization (plotting time-series, forecasts, metrics)
- **statsmodels**: ARIMA models, time-series decomposition, ACF/PACF plots
- **sklearn.metrics**: Evaluation metrics (MAE, RMSE, MAPE)

These tools are used throughout this module to build and evaluate forecasting models.

## Optional: Advanced Visualization

For better time-series plots, install `seaborn`:

```bash
conda install seaborn -y
```

This allows you to create more polished plots in less code.

## Next Step

Open **lesson.md** to begin learning about time-series forecasting concepts, starting with visualization and moving through decomposition, metrics, and forecasting models.
