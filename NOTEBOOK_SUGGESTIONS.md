# Time-Series Forecasting: Jupyter Notebook Suggestions

This guide suggests how to structure Jupyter notebooks for hands-on time-series learning. Each notebook should follow this template, emphasizing the workflow from visualization → decomposition → modelling → evaluation.

---

## Notebook 1: Time-Series Visualisation (Retail Sales Scenario)

### Cell 1: Real-World Scenario (Markdown)

```markdown
# Understanding Sales Patterns Over Time

## The Problem
A retail store has 3 years of daily sales data. Management asks: "Are sales growing? Do certain seasons sell better? Can we forecast next quarter accurately?"

Your job: **Visualize the data to understand trend, seasonality, and random variation.**

## Why This Matters
- **Inventory planning**: Stock the right amount at the right time
- **Staff scheduling**: Schedule more staff during busy seasons
- **Budget forecasting**: Revenue projections depend on understanding these patterns

## The Approach
1. Plot raw sales data
2. Calculate and plot rolling averages to see trend
3. Create autocorrelation plot to spot seasonality
4. Interpret what you see in business terms
```

### Cell 2: Load and Explore (Code)

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Load sales data
sales = pd.read_csv('retail_sales.csv', parse_dates=['date'], index_col='date')

print("Dataset shape:", sales.shape)
print("\nFirst few rows:")
print(sales.head(10))

print("\nBasic statistics:")
print(sales.describe())

# Check for missing values
print(f"\nMissing values: {sales.isnull().sum().sum()}")

# Visualize the raw data
plt.figure(figsize=(14, 5))
plt.plot(sales.index, sales['sales_amount'], linewidth=1, color='steelblue')
plt.xlabel('Date')
plt.ylabel('Sales ($)')
plt.title('Daily Sales: Raw Data')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("Observations from raw plot:")
print("- Do you see an upward/downward trend?")
print("- Are there repeating patterns (weekly, monthly, yearly)?")
print("- How much does sales vary day-to-day?")
```

### Cell 3: Pause and Think (Markdown)

```markdown
## Pause and Think: What Patterns Do You See?

Look at the raw plot and ask yourself:

1. **Is there a trend?** Does the overall level increase, decrease, or stay flat over the 3 years?
   - If increasing: Sales are growing. Why? Market expansion? New stores?
   - If decreasing: Sales are declining. Why? Market saturation? Competition?
   - If flat: Sales are stable. Good for predictable forecasting.

2. **Is there seasonality?** Do certain times of year have higher or lower sales?
   - Weekly seasonality: Some days of week (weekends) busier than others?
   - Seasonal: Some months or quarters consistently different?
   - Holiday spikes: December higher due to holidays?

3. **How much random noise?** How much variation is unpredictable (one-off events)?
   - Large noise: Harder to forecast
   - Small noise: Easier to forecast

These observations guide your model choice. If strong seasonality, you need a model that captures it (ETS, seasonal ARIMA). If just trend, simpler models work.

Next, we'll separate trend from noise using a rolling average.
```

### Cell 4: Rolling Average to Reveal Trend (Code)

```python
# Calculate rolling averages with different windows
rolling_7 = sales['sales_amount'].rolling(window=7).mean()     # Weekly
rolling_30 = sales['sales_amount'].rolling(window=30).mean()   # Monthly

# Plot all three together
plt.figure(figsize=(14, 6))
plt.plot(sales.index, sales['sales_amount'], label='Daily Sales', alpha=0.3, linewidth=0.5, color='lightblue')
plt.plot(sales.index, rolling_7, label='7-Day Moving Average', linewidth=2, color='orange')
plt.plot(sales.index, rolling_30, label='30-Day Moving Average', linewidth=2.5, color='red')
plt.xlabel('Date')
plt.ylabel('Sales ($)')
plt.title('Rolling Averages: Revealing Trend and Seasonality')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("Interpretation:")
print("- 7-day average: Removes daily noise, reveals weekly patterns")
print("- 30-day average: Removes weekly noise, reveals monthly/seasonal trends")
print("- Longer window = smoother line = clearer long-term trend, but lags behind changes")
```

### Cell 5: Autocorrelation Plot to Spot Seasonality (Code)

```python
# Create ACF plot
fig, ax = plt.subplots(figsize=(12, 5))
plot_acf(sales['sales_amount'], lags=90, ax=ax)
ax.set_xlabel('Lag (days)')
ax.set_ylabel('Autocorrelation')
ax.set_title('Autocorrelation Function (ACF): Spotting Periodicity')
plt.tight_layout()
plt.show()

# Analyze specific lags
print("Interpreting the ACF plot:")
print("\nHigh correlation at lag=7:")
print("  -> Sales today is similar to sales 7 days ago")
print("  -> Indicates WEEKLY seasonality (same day each week is similar)")

print("\nHigh correlation at lag=30:")
print("  -> Sales today is similar to sales 30 days ago")
print("  -> Indicates MONTHLY or 4-WEEK seasonality")

print("\nVery high correlation at lag=365:")
print("  -> Sales today is similar to sales 365 days ago")
print("  -> Indicates ANNUAL seasonality (same date each year is similar)")

print("\nDeclining correlation with lag:")
print("  -> Sales from far in the past (e.g., lag=500) are less correlated with today")
print("  -> Suggests trend (if declining) or non-stationary data")
```

### Cell 6: Improved Comments on Seasonality Detection (Code)

```python
# Seasonality shows up as REGULAR SPIKES at specific lags in the ACF plot
#
# Example interpretation:
# If ACF is high at lags 7, 14, 21, 28, ... (multiples of 7)
#   -> WEEKLY seasonality: Mondays similar to previous Mondays, etc.
#   -> Period = 7 days
#
# If ACF is high at lags 365, 730, 1095, ... (multiples of 365)
#   -> ANNUAL seasonality: January similar to previous January, etc.
#   -> Period = 365 days
#
# If ACF is generally high but no clear spikes
#   -> Data is TRENDING (non-stationary, mean is changing)
#   -> Need to difference (ARIMA parameter d) to make it stationary
#
# If ACF drops to near-zero quickly (no spikes, just declining)
#   -> Data is STATIONARY with no clear seasonality
#   -> Simpler models (MA, AR without differencing) might work

# Let's find the dominant periodicity programmatically
from statsmodels.graphics.tsaplots import acf

acf_values = acf(sales['sales_amount'], nlags=365)

# Find peaks (lags with high correlation)
# Look for lags where ACF > 0.5 (arbitrary threshold for "high")
high_acf_lags = [lag for lag, val in enumerate(acf_values) if val > 0.5 and lag > 0]

print("Lags with high autocorrelation (>0.5):")
print(high_acf_lags[:20])  # Print first 20

# Look for periodicity
if high_acf_lags:
    differences = np.diff(high_acf_lags[:5])  # Differences between first 5 high lags
    probable_period = np.median(differences)
    print(f"\nProbable seasonality period: {probable_period:.0f} days")
```

### Cell 7: Try It Yourself (Code)

```python
# TRY IT YOURSELF: Explore different rolling windows

test_windows = [3, 7, 14, 30, 60]

fig, axes = plt.subplots(len(test_windows), 1, figsize=(14, 12))

for idx, window in enumerate(test_windows):
    ax = axes[idx]
    rolling_mean = sales['sales_amount'].rolling(window=window).mean()
    
    ax.plot(sales.index, sales['sales_amount'], label='Daily', alpha=0.3, linewidth=0.5)
    ax.plot(sales.index, rolling_mean, label=f'{window}-Day MA', linewidth=2, color='red')
    ax.set_ylabel('Sales ($)')
    ax.set_title(f'{window}-Day Rolling Average')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Questions to reflect on:
print("As you increase the rolling window:")
print("1. The line becomes smoother (noise is removed)")
print("2. The line lags behind actual data (slower to respond to changes)")
print("3. Which window size best reveals the trend while keeping responsiveness?")
print("   -> For daily retail data, 7-14 days is often good")
```

---

## Notebook 2: Decomposition (Electricity Demand Scenario)

### Cell 1: Real-World Scenario (Markdown)

```markdown
# Decomposing Electricity Demand

## The Problem
An electricity company needs to forecast demand to:
- Schedule power generation
- Plan maintenance (can't go down during peak demand)
- Manage costs (expensive to ramp up generation quickly)

Demand varies:
- Long-term: Growing 2%/year (population growth)
- Seasonally: Higher in summer (AC) and winter (heating), lower in spring/fall
- Daily: Random variation (some days hotter than expected)

## Your Goal
**Separate these three components** so you can forecast each independently and rebuild the total forecast.

## The Math
```
Additive:       Demand = Trend + Seasonal + Residual
Multiplicative: Demand = Trend × Seasonal × Residual
```

Choose based on whether seasonal magnitude is constant (additive) or grows with trend (multiplicative).
```

### Cell 2: Load and Decompose (Code)

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# Load electricity demand data (monthly)
demand = pd.read_csv('electricity_demand.csv', parse_dates=['date'], index_col='date')

print("Data shape:", demand.shape)
print("\nFirst few rows:")
print(demand.head())

# Decompose using additive model (seasonality magnitude constant)
decomposition_add = seasonal_decompose(demand['demand_mw'], model='additive', period=12)

# Decompose using multiplicative model (seasonality magnitude grows with trend)
decomposition_mul = seasonal_decompose(demand['demand_mw'], model='multiplicative', period=12)

# Plot side-by-side
fig, axes = plt.subplots(4, 2, figsize=(14, 12))

# Additive
axes[0, 0].plot(demand.index, demand['demand_mw'])
axes[0, 0].set_ylabel('Observed')
axes[0, 0].set_title('Additive Decomposition')
axes[0, 0].grid(True, alpha=0.3)

axes[1, 0].plot(demand.index, decomposition_add.trend)
axes[1, 0].set_ylabel('Trend')
axes[1, 0].grid(True, alpha=0.3)

axes[2, 0].plot(demand.index, decomposition_add.seasonal)
axes[2, 0].set_ylabel('Seasonality')
axes[2, 0].grid(True, alpha=0.3)

axes[3, 0].plot(demand.index, decomposition_add.resid)
axes[3, 0].set_ylabel('Residual')
axes[3, 0].set_xlabel('Date')
axes[3, 0].grid(True, alpha=0.3)

# Multiplicative
axes[0, 1].plot(demand.index, demand['demand_mw'])
axes[0, 1].set_ylabel('Observed')
axes[0, 1].set_title('Multiplicative Decomposition')
axes[0, 1].grid(True, alpha=0.3)

axes[1, 1].plot(demand.index, decomposition_mul.trend)
axes[1, 1].set_ylabel('Trend')
axes[1, 1].grid(True, alpha=0.3)

axes[2, 1].plot(demand.index, decomposition_mul.seasonal)
axes[2, 1].set_ylabel('Seasonality')
axes[2, 1].grid(True, alpha=0.3)

axes[3, 1].plot(demand.index, decomposition_mul.resid)
axes[3, 1].set_ylabel('Residual')
axes[3, 1].set_xlabel('Date')
axes[3, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

### Cell 3: Pause and Think (Markdown)

```markdown
## Pause and Think: Additive vs Multiplicative?

Look at the two decompositions side-by-side:

**Additive** (left):
- Seasonal component is roughly constant (e.g., always ±200 MW)
- Works when: Seasonality doesn't grow with trend
- Example: If baseline is 5,000 MW and seasonal spike is +200 MW (2%), then when baseline grows to 6,000 MW, spike is still +200 MW (now 3%)

**Multiplicative** (right):
- Seasonal component changes over time (e.g., starts ±200 MW, grows to ±300 MW as trend increases)
- Works when: Seasonality is proportional to trend
- Example: If baseline is 5,000 MW and seasonal spike is 1.04× (4% increase), then when baseline grows to 6,000 MW, spike is 6,000 × 1.04 = 6,240 MW (also ~4% increase)

For electricity:
- If the summer peak has been growing as overall demand grows, that's multiplicative
- If the summer peak stays constant (say, always 500 MW above baseline), that's additive

**Which decomposition produces cleaner residuals?** The better one has residuals with smaller magnitude and more randomness. Choose that method.

Next, we'll forecast each component independently, then recombine.
```

### Cell 4: Improved Comments on seasonal_decompose Parameters (Code)

```python
# seasonal_decompose() parameters:
#
# model='additive':
#   Value = Trend + Seasonal + Residual
#   Use when seasonality magnitude is constant (doesn't grow with trend)
#
# model='multiplicative':
#   Value = Trend × Seasonal × Residual
#   Use when seasonality magnitude grows/shrinks with trend
#
# period=12:
#   The seasonality period (in data points)
#   For monthly data with annual seasonality, period=12
#   For daily data with weekly seasonality, period=7
#   For hourly data with daily seasonality, period=24
#
# extrapolate='freq':
#   How to handle NaN values at the start/end of series
#   'freq' extends the pattern beyond the original range
#   Other options: 'ns' (no extrapolation, leaves NaN), 'center' (if period is odd)

# Example: If we had hourly temperature data with daily patterns
# decomposition = seasonal_decompose(temperature, model='additive', period=24)

print("Key insight:")
print("The seasonal_decompose() function:")
print("1. Calculates rolling average (trend)")
print("2. Subtracts trend from data (additive) or divides by trend (multiplicative) to get seasonal pattern")
print("3. Calculates residual (what remains)")
print("\nFor forecasting:")
print("- Forecast the detrended data (seasonal + residual) as stationary")
print("- Add trend back to get final forecast")
```

### Cell 5: Analyze Components (Code)

```python
# Extract components
trend = decomposition_add.trend
seasonal = decomposition_add.seasonal
residual = decomposition_add.resid

# Analyze trend
print("=== TREND ===")
print(f"Trend at start (month 1): {trend.iloc[10]:.0f} MW")  # Skip NaN at start
print(f"Trend at end (month {len(trend)}): {trend.iloc[-1]:.0f} MW")
trend_change = trend.iloc[-1] - trend.iloc[10]
months_elapsed = len(trend) - 10
trend_per_month = trend_change / months_elapsed
print(f"Change per month: {trend_per_month:.1f} MW/month")
print(f"Annual growth rate: {12 * trend_per_month / trend.iloc[10] * 100:.2f}%")

# Analyze seasonality
print("\n=== SEASONALITY ===")
print(f"Seasonal component ranges from {seasonal.min():.0f} to {seasonal.max():.0f} MW")
seasonal_amplitude = (seasonal.max() - seasonal.min()) / 2
print(f"Seasonal amplitude (peak-to-trough / 2): {seasonal_amplitude:.0f} MW")

# Identify peak and trough months
seasonal_by_month = seasonal.groupby(seasonal.index.month).mean()
peak_month = seasonal_by_month.idxmax()
trough_month = seasonal_by_month.idxmin()
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
print(f"Peak month: {month_names[peak_month-1]} ({seasonal_by_month[peak_month]:.0f} MW above trend)")
print(f"Trough month: {month_names[trough_month-1]} ({seasonal_by_month[trough_month]:.0f} MW below trend)")

# Analyze residual
print("\n=== RESIDUAL (NOISE) ===")
print(f"Residual std dev: {residual.std():.1f} MW")
print(f"Residual mean: {residual.mean():.1f} MW (should be ~0)")
print(f"Max positive residual: {residual.max():.0f} MW")
print(f"Max negative residual: {residual.min():.0f} MW")
```

### Cell 6: Try It Yourself (Code)

```python
# TRY IT YOURSELF: Decompose with both additive and multiplicative, compare

# Calculate reconstruction error for each model
def reconstruction_error(original, trend, seasonal, residual, model='additive'):
    if model == 'additive':
        reconstructed = trend + seasonal + residual
    else:  # multiplicative
        reconstructed = trend * seasonal * residual
    
    error = original - reconstructed
    rmse = np.sqrt((error ** 2).mean())
    return rmse

# Remove NaN for fair comparison
clean_demand = demand['demand_mw'].dropna()
clean_trend_add = decomposition_add.trend.dropna()
clean_seasonal_add = decomposition_add.seasonal.dropna()
clean_residual_add = decomposition_add.resid.dropna()

clean_trend_mul = decomposition_mul.trend.dropna()
clean_seasonal_mul = decomposition_mul.seasonal.dropna()
clean_residual_mul = decomposition_mul.resid.dropna()

rmse_add = reconstruction_error(clean_demand, clean_trend_add, clean_seasonal_add, clean_residual_add, model='additive')
rmse_mul = reconstruction_error(clean_demand, clean_trend_mul, clean_seasonal_mul, clean_residual_mul, model='multiplicative')

print(f"Additive RMSE: {rmse_add:.1f} MW (should be small)")
print(f"Multiplicative RMSE: {rmse_mul:.1f} MW (should be small)")

if rmse_add < rmse_mul:
    print(f"\nAdditive model is better (RMSE {rmse_add:.1f} < {rmse_mul:.1f})")
    print("Seasonality magnitude stays constant as trend changes")
else:
    print(f"\nMultiplicative model is better (RMSE {rmse_mul:.1f} < {rmse_add:.1f})")
    print("Seasonality magnitude grows/shrinks with trend")

print("\nQuestion: What does this mean for forecasting?")
print("- If additive: Forecast trend, add seasonal component, add/subtract residual")
print("- If multiplicative: Forecast trend, multiply by seasonal component, multiply by residual")
```

---

## Notebook 3: Forecasting Models (Airline Passengers Scenario)

### Cell 1: Real-World Scenario (Markdown)

```markdown
# Forecasting Airline Passengers

## The Problem
An airline wants to forecast monthly passenger numbers 12 months ahead to:
- Schedule flights (more planes needed if demand growing)
- Staff hiring (hire pilots, flight attendants in advance)
- Pricing strategy (high demand -> higher prices)

Historical data: 1949-1960 (12 years, 144 months)

## Three Models to Compare
1. **Naive**: Next month = this month (surprisingly good baseline)
2. **ARIMA**: Captures trend and autocorrelation
3. **ETS**: Exponential smoothing with trend and seasonality

## Training and Testing
- Train on 1949-1959 (120 months)
- Test on 1960 (12 months)
- Best model gets to forecast future
```

### Cell 2: Load and Prepare (Code)

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.datasets import co2
# Alternative: load your own CSV
# data = pd.read_csv('airline_passengers.csv', parse_dates=['date'], index_col='date')

# Use classic airline passengers dataset
from statsmodels.datasets.co2 import load
data = load()  # Returns monthly CO2 data (use as example)

# Or use airline data (from statsmodels)
from statsmodels.tsa.seasonal import seasonal_decompose
from datetime import datetime

# Create sample airline data (or load your own)
# For this example, we'll generate synthetic data that resembles airline patterns
np.random.seed(42)
dates = pd.date_range('1949-01-01', periods=144, freq='M')
trend = np.linspace(100, 500, 144)
seasonal = 100 * np.sin(np.arange(144) * 2 * np.pi / 12)
noise = np.random.normal(0, 20, 144)
passengers = trend + seasonal + noise

data = pd.DataFrame({'date': dates, 'passengers': passengers})
data.set_index('date', inplace=True)

print("Data shape:", data.shape)
print("\nFirst 12 months:")
print(data.head(12))

# Split into train and test
train = data['passengers'][:120]  # First 10 years
test = data['passengers'][120:]   # Last year (12 months)

print(f"\nTrain set: {len(train)} months ({train.index[0].date()} to {train.index[-1].date()})")
print(f"Test set: {len(test)} months ({test.index[0].date()} to {test.index[-1].date()})")

# Plot
plt.figure(figsize=(12, 5))
plt.plot(train.index, train.values, label='Train', linewidth=2)
plt.plot(test.index, test.values, label='Test', linewidth=2)
plt.axvline(train.index[-1], color='red', linestyle='--', alpha=0.5)
plt.xlabel('Date')
plt.ylabel('Passengers')
plt.title('Airline Passengers: Train-Test Split')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

### Cell 3: Pause and Think (Markdown)

```markdown
## Pause and Think: Before Building Models

Consider:

1. **Why train-test split?**
   - Train: Build model parameters on known data
   - Test: Evaluate on unknown data to see if model generalizes
   - If you train and test on the same data, you'll get falsely optimistic results (overfitting)

2. **Why a Naive baseline?**
   - Naive (next month = this month) is simple and fast
   - If your complex model barely beats Naive, complexity isn't worth it
   - Naive is good for volatile or random data (hard to improve upon)

3. **Why ARIMA and ETS?**
   - ARIMA: Captures trend and autocorrelation via parameters p, d, q
   - ETS: Simpler, focuses on trend and seasonality with exponential weights
   - Different data favors different models; you won't know until you try

Next, we'll build each model and compare.
```

### Cell 4: Build Naive Forecast (Code)

```python
# Naive: Next value = last training value

# For a 12-month forecast, repeat the last training value
naive_forecast = np.full(len(test), train.iloc[-1])

# Calculate metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae_naive = mean_absolute_error(test.values, naive_forecast)
rmse_naive = np.sqrt(mean_squared_error(test.values, naive_forecast))
mape_naive = np.mean(np.abs((test.values - naive_forecast) / test.values)) * 100

print("Naive Forecast Results:")
print(f"MAE:  {mae_naive:.1f}")
print(f"RMSE: {rmse_naive:.1f}")
print(f"MAPE: {mape_naive:.1f}%")

# Plot
plt.figure(figsize=(12, 5))
plt.plot(train.index, train.values, label='Train', linewidth=2)
plt.plot(test.index, test.values, label='Actual Test', linewidth=2, color='black')
plt.plot(test.index, naive_forecast, label='Naive Forecast', linestyle='--', linewidth=2, color='red')
plt.axvline(train.index[-1], color='gray', linestyle='--', alpha=0.5)
plt.xlabel('Date')
plt.ylabel('Passengers')
plt.title('Naive Forecast (Next Month = This Month)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

### Cell 5: Build ARIMA Model (Code)

```python
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Check ACF/PACF to guide parameter selection
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(train.values, lags=20, ax=axes[0])
plot_pacf(train.values, lags=20, ax=axes[1])
plt.tight_layout()
plt.show()

# Try different ARIMA parameters
results = []

for p in range(0, 3):
    for d in range(0, 2):
        for q in range(0, 3):
            try:
                model = ARIMA(train, order=(p, d, q))
                fitted = model.fit()
                
                # Forecast test period
                forecast = fitted.get_forecast(steps=len(test))
                forecast_values = forecast.predicted_mean.values
                
                # Calculate metrics
                mae = mean_absolute_error(test.values, forecast_values)
                rmse = np.sqrt(mean_squared_error(test.values, forecast_values))
                mape = np.mean(np.abs((test.values - forecast_values) / test.values)) * 100
                
                results.append({
                    'order': (p, d, q),
                    'AIC': fitted.aic,
                    'MAE': mae,
                    'RMSE': rmse,
                    'MAPE': mape,
                    'fitted_model': fitted,
                    'forecast': forecast_values
                })
            except:
                pass  # Skip if model doesn't converge

# Sort by MAE (best forecast accuracy)
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('MAE')

print("Top 5 ARIMA models by MAE:")
print(results_df[['order', 'AIC', 'MAE', 'RMSE', 'MAPE']].head(5))

# Use best model
best_result = results_df.iloc[0]
best_order = best_result['order']
arima_forecast = best_result['forecast']

print(f"\nBest ARIMA: {best_order}")
print(f"MAE:  {best_result['MAE']:.1f}")
print(f"RMSE: {best_result['RMSE']:.1f}")
print(f"MAPE: {best_result['MAPE']:.1f}%")
```

### Cell 6: Build ETS Model (Code)

```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Fit ETS (exponential smoothing with trend and seasonality)
# For airline data (monthly with annual seasonality), seasonal_periods=12
model_ets = ExponentialSmoothing(
    train,
    trend='add',           # Additive trend
    seasonal='add',        # Additive seasonality (or 'mul' for multiplicative)
    seasonal_periods=12    # 12-month seasonality
)

fitted_ets = model_ets.fit()

# Forecast test period
ets_forecast = fitted_ets.forecast(steps=len(test)).values

# Calculate metrics
mae_ets = mean_absolute_error(test.values, ets_forecast)
rmse_ets = np.sqrt(mean_squared_error(test.values, ets_forecast))
mape_ets = np.mean(np.abs((test.values - ets_forecast) / test.values)) * 100

print("ETS Forecast Results:")
print(f"MAE:  {mae_ets:.1f}")
print(f"RMSE: {rmse_ets:.1f}")
print(f"MAPE: {mape_ets:.1f}%")
```

### Cell 7: Improved Comments on ARIMA Parameter Choice (Code)

```python
# ARIMA(p, d, q) parameters explained in plain English:
#
# p (AR order): How many past values matter for predicting next?
#   p=0: Past values don't matter (rare)
#   p=1: Yesterday matters (most common for airline data)
#   p=2: Yesterday and 2 days ago matter
#   -> Look at PACF plot: How many spikes before cutoff?
#
# d (Differencing): How many times to detrend?
#   d=0: Data is already stationary (use as-is)
#   d=1: Data is trending (take differences: value[t] - value[t-1])
#   d=2: Data has trend in trend (rare, take differences of differences)
#   -> Look at original plot: Is there an upward/downward trend?
#
# q (MA order): How many past forecast errors matter?
#   q=0: Errors don't affect next forecast
#   q=1: Yesterday's error influences today (common)
#   q=2: Last 2 errors matter
#   -> Look at ACF plot: How many spikes before cutoff?
#
# For airline passengers:
#   - ACF shows spikes at regular intervals (seasonality)
#   - Strong upward trend (d=1 needed)
#   - AR and MA both present (p=1, q=1 likely)
#   -> Try ARIMA(1, 1, 1) or ARIMA(1, 1, 2) as starting points

print("Parameter selection strategy:")
print("1. Plot ACF/PACF (done above)")
print("2. Count spikes before they drop near zero")
print("3. Start with moderate values (p=1, d=1, q=1)")
print("4. Grid search nearby values (p=0-3, d=0-2, q=0-3)")
print("5. Pick based on lowest AIC (for fit) or lowest test-set error (for forecast)")
```

### Cell 8: Compare All Three Models (Code)

```python
# Create comparison table
comparison = pd.DataFrame({
    'Model': ['Naive', f'ARIMA{best_order}', 'ETS'],
    'MAE': [mae_naive, best_result['MAE'], mae_ets],
    'RMSE': [rmse_naive, best_result['RMSE'], rmse_ets],
    'MAPE': [mape_naive, best_result['MAPE'], mape_ets]
})

print("Model Comparison (on test set):")
print(comparison.to_string(index=False))

# Plot all three forecasts
plt.figure(figsize=(14, 6))
plt.plot(train.index, train.values, label='Train', linewidth=2, color='blue')
plt.plot(test.index, test.values, label='Actual Test', linewidth=2.5, color='black', marker='o', markersize=4)
plt.plot(test.index, naive_forecast, label='Naive', linestyle='--', alpha=0.7, linewidth=2, color='red')
plt.plot(test.index, arima_forecast, label=f'ARIMA{best_order}', linestyle='--', alpha=0.7, linewidth=2, color='orange')
plt.plot(test.index, ets_forecast, label='ETS', linestyle='--', alpha=0.7, linewidth=2, color='green')
plt.axvline(train.index[-1], color='gray', linestyle='--', alpha=0.3)
plt.xlabel('Date')
plt.ylabel('Passengers')
plt.title('Model Comparison: Naive vs ARIMA vs ETS')
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Determine winner
best_model = comparison.loc[comparison['MAE'].idxmin(), 'Model']
print(f"\nBest model (by MAE): {best_model}")
```

### Cell 9: Try It Yourself (Code)

```python
# TRY IT YOURSELF: Change ARIMA parameters and re-run

# Pick a specific ARIMA order to test
test_order = (2, 1, 1)  # Change p, d, q here and re-run

print(f"Testing ARIMA{test_order}")

model_test = ARIMA(train, order=test_order)
fitted_test = model_test.fit()

forecast_test = fitted_test.get_forecast(steps=len(test)).predicted_mean.values

mae_test = mean_absolute_error(test.values, forecast_test)
rmse_test = np.sqrt(mean_squared_error(test.values, forecast_test))
mape_test = np.mean(np.abs((test.values - forecast_test) / test.values)) * 100

print(f"MAE:  {mae_test:.1f}")
print(f"RMSE: {rmse_test:.1f}")
print(f"MAPE: {mape_test:.1f}%")
print(f"\nBetter than best found? {mae_test < best_result['MAE']}")

# Visualize residuals (forecast - actual)
residuals = test.values - forecast_test

plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(residuals)
plt.ylabel('Residual')
plt.title(f'ARIMA{test_order} Residuals (should be random, not patterned)')
plt.grid(True, alpha=0.3)
plt.axhline(0, color='red', linestyle='--', alpha=0.5)

plt.subplot(2, 1, 2)
plt.hist(residuals, bins=10, edgecolor='black')
plt.xlabel('Residual Value')
plt.ylabel('Frequency')
plt.title('Distribution of Residuals (should be roughly normal)')
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

print("\nQuestions to reflect on:")
print("1. Are residuals random, or do they show a pattern?")
print("2. Is the residual distribution roughly normal (bell-shaped)?")
print("3. Does this ARIMA order work better or worse than previous best?")
print("4. What would you change next? (p, d, q values?)")
```

---

## Notebook 4: Metrics and Evaluation (Inventory Planning Scenario)

### Cell 1: Real-World Scenario (Markdown)

```markdown
# Choosing the Right Forecast Metric

## The Problem
An inventory manager has two competing demand forecasting models:
- Model A: Good at predicting the average, but occasionally way off
- Model B: Consistently okay, never drastically wrong

Which model should you use? **Depends on which metric you care about.**

## Three Common Metrics
1. **MAE**: Average absolute error (easy to understand)
2. **RMSE**: Root mean squared error (penalizes large errors more)
3. **MAPE**: Mean absolute percentage error (good for comparing different scales)

## The Business Context
- **Under-forecasting** (predict 100, actual 200): Lost sales, customer disappointment
- **Over-forecasting** (predict 200, actual 100): Wasted inventory, capital tied up
- **Which is worse?** Depends on your product: Perishable goods? Financial products? Luxury items?
```

### Cell 2: Calculate All Metrics (Code)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Example: Two forecasting models on test data
actual = np.array([100, 110, 95, 120, 105, 98, 115, 108, 102, 110])
forecast_a = np.array([105, 108, 100, 115, 108, 100, 112, 110, 100, 112])
forecast_b = np.array([102, 109, 97, 118, 106, 99, 114, 109, 101, 111])

# Calculate metrics for Model A
errors_a = actual - forecast_a
mae_a = np.mean(np.abs(errors_a))
rmse_a = np.sqrt(np.mean(errors_a ** 2))
mape_a = np.mean(np.abs(errors_a / actual)) * 100

# Calculate metrics for Model B
errors_b = actual - forecast_b
mae_b = np.mean(np.abs(errors_b))
rmse_b = np.sqrt(np.mean(errors_b ** 2))
mape_b = np.mean(np.abs(errors_b / actual)) * 100

# Create comparison table
metrics_df = pd.DataFrame({
    'Metric': ['MAE', 'RMSE', 'MAPE'],
    'Model A': [mae_a, rmse_a, mape_a],
    'Model B': [mae_b, rmse_b, mape_b],
    'Winner': [
        'A' if mae_a < mae_b else 'B',
        'A' if rmse_a < rmse_b else 'B',
        'A' if mape_a < mape_b else 'B'
    ]
})

print("Metric Comparison:")
print(metrics_df)

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# MAE comparison
axes[0].bar(['Model A', 'Model B'], [mae_a, mae_b], color=['skyblue', 'lightcoral'])
axes[0].set_ylabel('MAE')
axes[0].set_title(f'Mean Absolute Error (MAE)\nLower is better')
axes[0].grid(True, alpha=0.3, axis='y')

# RMSE comparison
axes[1].bar(['Model A', 'Model B'], [rmse_a, rmse_b], color=['skyblue', 'lightcoral'])
axes[1].set_ylabel('RMSE')
axes[1].set_title(f'Root Mean Squared Error (RMSE)\nLower is better')
axes[1].grid(True, alpha=0.3, axis='y')

# MAPE comparison
axes[2].bar(['Model A', 'Model B'], [mape_a, mape_b], color=['skyblue', 'lightcoral'])
axes[2].set_ylabel('MAPE (%)')
axes[2].set_title(f'Mean Absolute Percentage Error (MAPE)\nLower is better')
axes[2].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()
```

### Cell 3: Pause and Think (Markdown)

```markdown
## Pause and Think: When Does Each Metric Matter?

**MAE (Mean Absolute Error)**:
- Intuitive: "On average, I'm off by $50"
- Use for: Revenue forecasting, where over and under equally bad
- Weakness: Doesn't distinguish big errors from small ones

**RMSE (Root Mean Squared Error)**:
- Penalizes large errors: Big mistakes are heavily penalized
- Use for: Inventory planning (running out is catastrophic) or safety-critical (airplane fuel)
- Weakness: Harder to interpret (units are squared, then square-rooted)

**MAPE (Mean Absolute Percentage Error)**:
- Percentage-based: "I'm off by 10%"
- Use for: Comparing forecasts across different scales (revenue, units, different products)
- Weakness: Undefined when actual=0, heavily influenced by small actual values

**Real example**:
- Forecast revenue: "MAE = $10k, RMSE = $25k"
  -> Occasional big errors (RMSE > MAE means some outliers)
  -> Ask: Are those big errors acceptable? If costs are on the line, they're not.

- Forecast units: "MAPE = 8%"
  -> 8% off is usually good in retail
  -> But if you're forecasting a niche product (few units), 8% might mean 1-2 units, irrelevant noise

**Choose based on business impact**, not just the number.
```

### Cell 4: Deep Dive: Error Patterns (Code)

```python
# Analyze errors in detail

print("=== MODEL A ===")
print(f"Errors: {errors_a}")
print(f"Mean error: {errors_a.mean():.2f} (bias: is model systematically over/under forecasting?)")
print(f"Max error: {errors_a.max():.2f}")
print(f"Min error: {errors_a.min():.2f}")
print(f"Std dev of errors: {errors_a.std():.2f} (consistency)")

print("\n=== MODEL B ===")
print(f"Errors: {errors_b}")
print(f"Mean error: {errors_b.mean():.2f}")
print(f"Max error: {errors_b.max():.2f}")
print(f"Min error: {errors_b.min():.2f}")
print(f"Std dev of errors: {errors_b.std():.2f}")

# Visualize error distributions
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].scatter(actual, errors_a, s=100, alpha=0.6, label='Model A', color='skyblue')
axes[0].scatter(actual, errors_b, s=100, alpha=0.6, label='Model B', color='lightcoral')
axes[0].axhline(0, color='black', linestyle='--', linewidth=1)
axes[0].set_xlabel('Actual Value')
axes[0].set_ylabel('Error (Actual - Forecast)')
axes[0].set_title('Error Patterns')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Histogram of errors
axes[1].hist(errors_a, bins=5, alpha=0.6, label='Model A', edgecolor='black')
axes[1].hist(errors_b, bins=5, alpha=0.6, label='Model B', edgecolor='black')
axes[1].set_xlabel('Error')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Distribution of Errors')
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

# Key insight: Standard deviation of errors
print(f"\nKey insight:")
print(f"Model A error std dev: {errors_a.std():.2f}")
print(f"Model B error std dev: {errors_b.std():.2f}")
print(f"\nModel with lower std dev is more predictable.")
print(f"For inventory, predictability matters as much as average accuracy.")
```

---

## Summary: Notebook Progression

| Notebook | Focus | Key Lesson |
|----------|-------|-----------|
| **1** | Visualisation | Trend, seasonality, and noise are the building blocks |
| **2** | Decomposition | Separate components for independent forecasting |
| **3** | Modelling | Compare simple (Naive) to complex (ARIMA, ETS) |
| **4** | Evaluation | Choose metrics aligned with business goals |

Each notebook emphasizes the workflow: **Explore → Decompose → Model → Evaluate → Decide**.
