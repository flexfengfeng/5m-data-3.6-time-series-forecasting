# Time-Series Forecasting: Hands-On Practice

This document outlines three tiered practice exercises. Start at Tier 1 (guided), progress to Tier 2 (partial guidance), and attempt Tier 3 (open-ended) once you're confident.

---

## Tier 1: Guided — Retail Sales Visualisation and Decomposition

### Context

You work for a mid-size retail chain with 60 stores. Head office wants to understand sales patterns to plan inventory and staffing. You have monthly sales data for the past 3 years (36 months). Your task: **Visualize and decompose the data to reveal trend, seasonality, and noise.**

### Objective

Create time-series plots and decomposition that you can present to management showing what drives sales variation.

### Steps (Follow These Exactly)

1. **Load and Explore**
   - Load the monthly sales dataset (format: date, sales)
   - Print basic statistics (min, max, mean, std)
   - Check for missing values

2. **Line Chart**
   ```python
   # Plot raw data
   plt.figure(figsize=(12, 5))
   plt.plot(dates, sales, linewidth=2, marker='o', markersize=4)
   plt.xlabel('Month')
   plt.ylabel('Sales ($)')
   plt.title('Monthly Sales: 3-Year History')
   plt.grid(True, alpha=0.3)
   plt.xticks(rotation=45)
   plt.tight_layout()
   plt.show()
   ```
   - Observation: Do you see trend? Seasonality? Noise?

3. **Rolling Average**
   ```python
   # Calculate 3-month rolling average (smooths out monthly noise)
   rolling_mean = sales.rolling(window=3).mean()
   
   # Plot original + rolling average
   plt.figure(figsize=(12, 5))
   plt.plot(dates, sales, label='Original', alpha=0.5, linewidth=1)
   plt.plot(dates, rolling_mean, label='3-Month Moving Average', linewidth=2, color='red')
   plt.xlabel('Month')
   plt.ylabel('Sales ($)')
   plt.title('Sales with 3-Month Rolling Average')
   plt.legend()
   plt.grid(True, alpha=0.3)
   plt.xticks(rotation=45)
   plt.tight_layout()
   plt.show()
   ```
   - Observation: Does the rolling average clarify the trend?

4. **Decomposition**
   ```python
   from statsmodels.tsa.seasonal import seasonal_decompose
   
   # Decompose using additive model (assume seasonality is constant, not growing)
   decomposition = seasonal_decompose(sales, model='additive', period=12)
   
   # Plot components
   fig, axes = plt.subplots(4, 1, figsize=(12, 10))
   
   axes[0].plot(dates, sales)
   axes[0].set_ylabel('Observed')
   axes[0].set_title('Original Sales Data')
   axes[0].grid(True, alpha=0.3)
   
   axes[1].plot(dates, decomposition.trend)
   axes[1].set_ylabel('Trend')
   axes[1].grid(True, alpha=0.3)
   
   axes[2].plot(dates, decomposition.seasonal)
   axes[2].set_ylabel('Seasonality')
   axes[2].grid(True, alpha=0.3)
   
   axes[3].plot(dates, decomposition.resid)
   axes[3].set_ylabel('Residual')
   axes[3].set_xlabel('Month')
   axes[3].grid(True, alpha=0.3)
   
   plt.tight_layout()
   plt.show()
   ```

5. **Interpret Components** (Write 2-3 sentences for each)
   - **Trend**: What direction is sales moving? How much growth per month?
   - **Seasonality**: Which months are peaks? Which are troughs? How large is the seasonal swing?
   - **Residual**: How much noise is present? Any unusual spikes?

6. **Additive or Multiplicative?**
   - Does seasonality magnitude stay constant (additive) or grow with trend (multiplicative)?
   - Re-decompose with the opposite model and compare

### Expected Insights

- Decomposition separates signal from noise, making patterns clear
- You can now explain to management: "Sales trend up $2k/month, spike $15k every December"
- Residuals show which months have unexpected variations (investigate those)

---

## Tier 2: Partial Guidance — Building Naive, ARIMA, and ETS Models

### Context

You have airline passenger data (1949-1960, monthly). You want to forecast the next 12 months to plan crew scheduling and capacity. You've decided to build three models:
1. Naive: Next month = This month
2. ARIMA: Capturing trend and autocorrelation
3. ETS: Exponential smoothing for trend + seasonality

### Objective

Build all three models, evaluate each on a validation set, and recommend which to use for forecasting.

### Steps (Partial Guidance)

**Phase 1: Prepare Data**
- Load airline passenger data (classic dataset, available in statsmodels)
- Split into train (first 120 months) and test (last 12 months)
- Scale if needed (optional for time-series, but consistency helps metrics)

**Phase 2: Build Naive Forecast**
```python
# Naive: next value = last value
naive_forecast = train_data[-1]  # Last training value
```
- Create forecast for all 12 test months (constant prediction)
- Calculate MAE and RMSE on test set

**Phase 3: Build ARIMA Model**
```python
from statsmodels.tsa.arima.model import ARIMA

# Try ARIMA(1, 1, 1) as a starting point
model = ARIMA(train_data, order=(1, 1, 1))
fitted_model = model.fit()

# Forecast 12 months ahead
arima_forecast = fitted_model.forecast(steps=12)
```
- Try different (p, d, q) combinations (at least 3-5)
- For each, calculate MAE and RMSE on test set
- Pick the best

**Phase 4: Build ETS Model**
```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Use exponential smoothing (includes trend + seasonality)
model = ExponentialSmoothing(train_data, trend='add', seasonal='add', seasonal_periods=12)
fitted_model = model.fit()

# Forecast 12 months ahead
ets_forecast = fitted_model.forecast(steps=12)
```
- Calculate MAE and RMSE on test set

**Phase 5: Compare Models**
- Create a table:
  | Model | MAE | RMSE |
  |-------|-----|------|
  | Naive | ... | ...  |
  | ARIMA | ... | ...  |
  | ETS   | ... | ...  |
- Plot actual vs forecasts for all three models side-by-side

**Phase 6: Visualize Forecasts**
```python
plt.figure(figsize=(12, 6))
plt.plot(train_dates, train_data, label='Train', linewidth=2)
plt.plot(test_dates, test_data, label='Actual Test', linewidth=2, color='black')
plt.plot(test_dates, naive_forecast, label='Naive', linestyle='--', alpha=0.7)
plt.plot(test_dates, arima_forecast, label='ARIMA', linestyle='--', alpha=0.7)
plt.plot(test_dates, ets_forecast, label='ETS', linestyle='--', alpha=0.7)
plt.xlabel('Month')
plt.ylabel('Passengers')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

### Guidance

- Use `statsmodels` documentation for ARIMA parameter selection
- Try grid search: loop through p=0-3, d=0-2, q=0-3 (27 combinations) and keep top 5 by AIC
- ETS is usually faster to fit; use as a quick alternative if ARIMA tuning is slow

### Expected Insights

- Naive might be surprisingly good for short-term forecasts
- ARIMA excels with clear AR/MA patterns
- ETS often handles trend + seasonality smoothly without complex parameter tuning
- Different models suit different data characteristics

---

## Tier 3: Open-Ended — Build Your Best Forecasting Model

### Context

Choose a time-series dataset of your interest:
- **Option 1**: Electricity demand (UCI Machine Learning Repository)
- **Option 2**: Stock prices (Yahoo Finance via yfinance)
- **Option 3**: Weather data (temperature, precipitation)
- **Option 4**: Your own dataset (work data, hobby data, etc.)

You have complete freedom in approach. Your goal: **Build the best forecast model you can and justify your choices.**

### Objective

Produce a time-series forecasting solution with:
1. Clear data understanding (visualizations, decomposition)
2. Thoughtful model selection and tuning
3. Rigorous evaluation on a held-out test set
4. Clear interpretation and business recommendations

### Steps (You Decide)

**Phase 1: Explore**
- Load data and understand its format
- Check for missing values, outliers, anomalies
- Calculate basic statistics and visualize

**Phase 2: Visualise and Decompose**
- Create line chart, rolling average, ACF plot
- Decompose into trend, seasonality, residual
- Decide: additive or multiplicative?
- Identify any data quality issues

**Phase 3: Train-Test Split**
- Decide on train/test split (e.g., 80/20, or last 3 months as test)
- Ensure temporal order is preserved

**Phase 4: Build Multiple Models**
- **At minimum**: Naive, one ARIMA variant, one ETS variant
- **Optional**: Try Prophet, SARIMA (seasonal ARIMA), ensemble of multiple models
- For each, document:
  - How you chose parameters
  - Why you expect it to work
  - Training time and computational cost

**Phase 5: Evaluate**
- Calculate MAE, RMSE, MAPE on test set for each model
- Create comparison table
- Plot actual vs forecasts for all models
- Visualize residuals (should be random, not patterned)

**Phase 6: Select and Interpret**
- Choose your best model
- **Justify why**: Is it best RMSE? Best MAPE? Best interpretability? Balance of criteria?
- Generate final forecast for next period (beyond test set)
- Provide confidence intervals if possible

**Phase 7: Business Insights**
- Write a brief (500 words max) for a stakeholder:
  - What patterns did you find (trend, seasonality)?
  - Which model won and why?
  - What's your forecast for next period?
  - What's the uncertainty range?
  - What assumptions might break your model? (data shifts, regime changes, anomalies)

### Deliverables

- **Jupyter notebook or script** with:
  - All code (commented)
  - All visualizations (line chart, decomposition, ACF, comparisons)
  - Model evaluation metrics and comparison table
  - Final forecast with confidence intervals

- **Written brief** (1-2 pages) with:
  - Executive summary of findings
  - Data characteristics (trend, seasonality, noise)
  - Model selection rationale
  - Forecast and uncertainty
  - Limitations and assumptions

### Guidance

- You have complete freedom. The "best" model depends on your data and goals.
- If you're stuck on parameter choice, use:
  - **Auto ARIMA**: `pmdarima` library's `auto_arima()` function (searches best p,d,q automatically)
  - **Grid search**: Loop through combinations and keep best by AIC
  - **Domain knowledge**: If you know the data well, set parameters based on business understanding
  
- Always validate on held-out test data. Train/test performance should be similar (if test is much worse, you're overfitting)

### Expected Insights

- Real-world data is messier than textbook examples
- Visual inspection of data (trends, seasonality, outliers) matters as much as algorithms
- Different evaluation metrics tell different stories (MAE vs RMSE vs MAPE)
- Simple models often outperform complex ones; complexity must be justified by improvement

---

## Reflection Across All Tiers

After completing at least two tiers, reflect on:

1. **Which forecasting challenge would you most likely face in your work?** (Demand planning? Resource scheduling? Sales forecasting?) How would the approach differ?

2. **What was the hardest part?** (Choosing between additive/multiplicative? Setting ARIMA parameters? Interpreting results?)

3. **How did you know your forecast was good?** (Did you trust MAE? RMSE? Did you compare to Naive?)

4. **What would you do differently next time?** (Collect more data? Use ensemble of models? Simplify if overfit?)

---

## Tips for Success

- **Always plot first**: Visualization prevents stupid mistakes and reveals model-selection clues
- **Always build Naive**: It's a reality check. If complex models barely beat Naive, question if the complexity is worth it
- **Always validate on test set**: Never train and test on the same data; you'll get falsely optimistic results
- **Decompose before modeling**: Understand trend and seasonality so you know what ARIMA parameters might work
- **Document assumptions**: "I assumed seasonality is additive" or "I expect trend to continue next quarter"—these are testable claims
- **Compare metrics holistically**: One metric can mislead. Use MAE + RMSE + MAPE together
