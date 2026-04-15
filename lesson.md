# Time-Series Forecasting: Predicting the Future from the Past

## Why This Matters: The Weather Forecasting Analogy

A weather forecaster predicts tomorrow's temperature by understanding three components of the historical data:

1. **Trend**: It's been getting warmer over the past decade (long-term direction)
2. **Seasonality**: It's always hotter in July and colder in January (repeating annual cycles)
3. **Noise**: A cold front today doesn't mean it will be permanently cold (random daily variation)

The forecaster decomposes temperature history into these three parts, then projects forward. A naive forecast (assuming tomorrow equals today) fails because it ignores trend and seasonality. But a smart forecast captures these patterns.

**Time-series forecasting is the same**: Understanding your data's components (trend, seasonality, noise) lets you predict the future more accurately than naive approaches.

In this lesson, you'll learn:
1. **Time-Series Visualization** — recognizing patterns
2. **Decomposition** — splitting trend, seasonality, and noise
3. **Evaluation Metrics** — measuring forecast accuracy fairly
4. **Forecasting Models** — from simple (Naive) to sophisticated (ARIMA, ETS)

---

## Part 1: Time-Series Visualisation (40 minutes)

### What Makes Time-Series Data Special

Most data is independent: a customer's age doesn't depend on another customer's age. But time-series data has **temporal dependence**: today's value depends on yesterday's value.

**Analogy**: A patient's health record over time vs. a single snapshot.
- A snapshot (December blood pressure reading): "This patient is healthy."
- The history (December's reading is much higher than November's): "This patient's health is declining—investigate."
- The trend matters as much as the current value.

### Recognizing Patterns: Key Plots

**1. Line Chart**

The simplest plot: time on x-axis, value on y-axis, lines connecting points.

*What you see*:
- **Trend**: Does the line generally go up, down, or stay flat?
- **Seasonality**: Does the line repeat a pattern (spikes every 12 months)?
- **Noise**: Does the line jiggle around the trend?

*Example*: Retail sales line chart shows:
- Upward trend (sales growing year-over-year)
- Annual seasonality (spike in December)
- Daily noise (sales vary day-to-day)

**2. Rolling Average**

A smoothed version of the line chart that reduces noise.

```python
rolling_mean = data.rolling(window=7).mean()  # 7-day moving average
```

*What it does*: Instead of plotting each day's sales, plot the average of that day plus the past 6 days. This smooths out daily noise and reveals underlying trend.

*How to choose window*:
- Shorter window (e.g., 3 days): Follows the data closely, keeps more noise
- Longer window (e.g., 30 days): Smoother line, removes noise, might miss short-term changes
- Typical window: 7 days (weekly average), 30 days (monthly average)

**3. Autocorrelation Plot (ACF)**

Measures how correlated the data is with its past versions.

*Example*: Daily website traffic data.
- ACF at lag=1: Correlation between today's traffic and yesterday's traffic
- ACF at lag=7: Correlation between today's traffic and traffic 7 days ago
- High ACF at lag=7 suggests weekly seasonality (Mondays are similar to previous Mondays)

*Reading the plot*:
- Tall bars = high correlation at that lag = strong pattern
- Bars outside confidence bands (shaded region) = statistically significant
- Regular spikes (e.g., every 12 lags) = seasonality at that period

### Quick Check: Time-Series Visualisation

**Question 1**: You plot monthly electricity consumption for a residential building. The line chart shows: (a) a slow upward trend over 3 years, (b) a regular spike every 12 months (summer peak), (c) random daily wiggles. Which part is trend, seasonality, and noise?

*Sample Answer*:
- (a) Trend: Slow upward trend (building's usage growing over years, possibly due to population growth nearby)
- (b) Seasonality: Regular annual spike (higher consumption in summer due to air conditioning)
- (c) Noise: Random variations (one day might use more due to a hot day or party, another less due to occupants away)

**Question 2**: An autocorrelation plot shows high spikes at lags 1, 2, 3, and a much larger spike at lag=12. What does this tell you about the data?

*Sample Answer*:
- High ACF at lags 1, 2, 3: Strong short-term dependence (today's value is similar to the past few days). This suggests the data is trending or has persistence.
- Much larger spike at lag=12: Very strong correlation with the same point 12 months ago. This indicates monthly seasonality (e.g., January is always similar to the previous January).
- Together: The data has both a trend/persistence (short-term) and seasonality (yearly).

**Question 3**: Should you ever forecast using raw data without visualization? Why or why not?

*Sample Answer*:
No. Visualization is critical because:
1. It reveals patterns (trend, seasonality) that inform which models to use
2. It identifies anomalies (unusual spikes) that might break forecasts
3. It shows whether the data is stationary (stable over time) or non-stationary (growing/shrinking)—this affects model choice
4. It helps you set realistic expectations (if trend is strong upward, forecasts should reflect that)

Always visualize first.

---

## Part 2: Decomposition (30 minutes)

### The Three Components

**Trend**: Long-term direction. Over years or decades, does the value increase, decrease, or stay stable?

**Seasonality**: Repeating cycles at fixed periods. Examples:
- Monthly: Retail sales spike at month-end (paydays)
- Quarterly: Tax deadlines cause spikes in accounting software usage
- Yearly: Hotels busier in summer, retail stores busier before Christmas
- Weekly: Website traffic higher on weekdays than weekends

**Residual (Noise)**: Random variation that doesn't fit trend or seasonality.

### Additive vs Multiplicative Decomposition

**Additive**: `Value = Trend + Seasonality + Residual`

Use when seasonality is constant in magnitude (e.g., retail sales spike by $10,000 every December, whether baseline is $50,000 or $100,000).

**Multiplicative**: `Value = Trend × Seasonality × Residual`

Use when seasonality grows with the trend (e.g., retail sales spike by 20% every December—so if baseline grows from $50,000 to $100,000, December spike grows from $10,000 to $20,000).

**How to choose**:
- Plot the data. If seasonality looks constant (equal height spikes), use **additive**.
- If seasonality looks proportional to trend (spike height grows as trend increases), use **multiplicative**.

*Example*: Electric power demand
- Baseline demand: 1,000 MW in winter
- Seasonal spike in summer: +500 MW (peak = 1,500 MW)
- Next year, baseline grows to 1,100 MW
- If seasonal spike stays 500 MW, that's **additive** (peak = 1,600 MW)
- If seasonal spike grows to 550 MW (10% increase), that's **multiplicative** (peak = 1,650 MW)

### Interpreting Components for Business

Once decomposed, you understand your data:

**Example**: Retail sales decomposition

```
Trend:      $50K → $55K → $60K (growing 5% per month)
Seasonality: +$8K spike in December, -$2K dip in February
Residual:   ±$1K random daily variation
```

*Business insight*: Baseline growth is $5K/month. Always expect seasonal adjustments. Random variation is small, so outliers deserve investigation.

### Quick Check: Decomposition

**Question 1**: You decompose 3 years of hotel occupancy data and find:
- Trend: Growing 2% per year (from 70% to 74% occupancy)
- Seasonality: 15% spike every summer, 10% dip every winter
- Residual: ±2% random noise

If your forecast for next summer is 74% (baseline) + 15% (summer) + 2% (expected noise) = 91%, is this additive or multiplicative decomposition?

*Sample Answer*:
This is **additive** because you're adding the components together. The 15% seasonal spike is absolute (stays constant), not proportional to trend. If it were multiplicative, summer would be baseline × 1.15, which would give different results.

**Question 2**: Why must you remove the trend before applying a forecasting model like ARIMA?

*Sample Answer*:
ARIMA assumes the data is "stationary"—meaning the statistical properties (mean, variance) don't change over time. Trend violates this (mean is increasing). You must remove (detrend) the data so ARIMA works properly. Then:
1. Decompose: Trend + Seasonality + Residual
2. Forecast Seasonality + Residual (stationarity satisfied)
3. Add back Trend to get final forecast

If you don't detrend, ARIMA might produce poor forecasts because it assumes a stable baseline.

---

## Part 3: Evaluation Metrics (20 minutes)

### Three Key Metrics

**MAE (Mean Absolute Error)**

```
MAE = average of |actual - forecast|
```

Intuitive: If MAE = $50, your forecast is typically off by $50.

*Strengths*: Same units as target (easy to explain)
*Weaknesses*: Doesn't penalize large errors more heavily (a $100 error and ten $10 errors have the same total)

**RMSE (Root Mean Squared Error)**

```
RMSE = sqrt(average of (actual - forecast)²)
```

Penalizes large errors more than small errors (because of the squaring).

*Strengths*: Large errors are heavily penalized (useful if big misses are costly)
*Weaknesses*: Harder to interpret (units are squared)

**MAPE (Mean Absolute Percentage Error)**

```
MAPE = average of |actual - forecast| / actual
```

Expresses error as a percentage.

*Strengths*: Comparable across different scales (is 10% error good? Yes for demand, maybe not for heart rate)
*Weaknesses*: Undefined or infinite when actual = 0, can be dominated by small values

### Choosing the Right Metric

| Metric | Use When | Example |
|--------|----------|---------|
| **MAE** | Errors have equal cost at all scales | Forecasting stock price (off by $10 is bad at any level) |
| **RMSE** | Large errors are much worse than small errors | Inventory forecasting (running out is catastrophic; overshooting wastes money) |
| **MAPE** | You want percentage error (comparing across scales) | Revenue forecasting (10% error is consistently "good or bad") |

### Quick Check: Evaluation Metrics

**Question 1**: You built two demand forecasting models for an e-commerce warehouse:
- Model A: MAE = $1,000, RMSE = $2,500
- Model B: MAE = $900, RMSE = $4,800

Which model would you recommend for warehouse stocking?

*Sample Answer*:
**Recommend Model A**, even though Model B has lower MAE. Here's why:
- Model B has very high RMSE, meaning it has occasional huge misses (e.g., forecast 1,000 units but actual was 10,000)
- In warehouse stocking, running out of inventory (huge miss) is catastrophic (lost sales, angry customers)
- Model A is more consistent (lower RMSE), meaning smaller, more predictable errors
- You'd rather have $1,000 average error with predictable variance than surprise $4,800 errors

Trade-off: Model A might need more safety stock (buffer), but reliability matters more.

**Question 2**: You're forecasting hourly website traffic. Two models:
- Model A: MAPE = 5%
- Model B: MAPE = 8%

Model A forecasts peak hours well but is terrible during off-peak hours (traffic=10 visitors, forecast=9, that's 10% error). Model B is consistently 8% off everywhere. Which is better?

*Sample Answer*:
Depends on your use case:
- **For capacity planning** (servers scale at peak hours): Model A is better. You care most about getting peak hours right. Off-peak errors don't matter if they're small absolute numbers.
- **For cost optimization** (paying per unit traffic)**: Model B might be better because percentage errors are consistent, easier to budget for.

In practice, you'd investigate why Model A fails off-peak (maybe different user behavior at night) and fix it. MAPE is less useful when actual values are very small (10 visitors vs 9 is a huge percentage error but irrelevant).

---

## Part 4: Forecasting Models (50 minutes)

### Naive Forecast: Always Start Here

**The Model**: Next value = Last value

```python
forecast[t+1] = actual[t]
```

*Surprisingly good*: For data with strong short-term autocorrelation (e.g., daily stock returns, where yesterday's value is correlated with today's), Naive forecasts are competitive.

*Why it matters*:
- Establishes a baseline (any complex model should beat Naive, or why use it?)
- Fast to compute
- Reveals if your data is predictable (if Naive beats your fancy model, data might be random)

**When to use**: Before investing time in ARIMA/ETS, always build Naive and compare.

### ARIMA: Auto-Regressive Integrated Moving Average

**The Idea**: Today's value depends on past values (AR) and past errors (MA). Use differencing (I) to make non-stationary data stationary.

**Parameters**:
- **p (AR order)**: How many past values matter? p=2 means today depends on the past 2 days.
- **d (differencing)**: How many times to difference (detrend) the data? d=1 for trending data, d=2 for data with trend in trend.
- **q (MA order)**: How many past forecast errors matter? q=1 means yesterday's forecast error influences today's forecast.

*Example*: ARIMA(1, 1, 1)
- p=1: Use 1 past value
- d=1: Difference once (remove trend)
- q=1: Use 1 past error

*When to use*:
- Data is stationary or can be made stationary (differencing works)
- Clear trend and/or seasonality
- You want interpretability (p, d, q tell you what matters)

*Limitations*:
- Hard to set p, d, q (often use ACF/PACF plots or grid search)
- Assumes linear relationships
- Struggles with sudden changes or regime shifts

### ETS: Exponential Smoothing

**The Idea**: Recent observations are more important than old ones. Weight them exponentially (recent = higher weight).

*Analogy*: If predicting next Tuesday's weather, today's temperature matters more than weather from 3 months ago.

**Why it's called "exponential"**: Weights decrease exponentially as you go back in time:
- Yesterday: weight = α (e.g., 0.3)
- 2 days ago: weight = α(1-α) (e.g., 0.21)
- 3 days ago: weight = α(1-α)² (e.g., 0.15)
- And so on (decreasing exponentially)

*When to use*:
- Strong short-term autocorrelation (each value strongly depends on the previous)
- Trend and seasonality both present
- Want a quick, intuitive model
- Data is non-stationary but trend is smooth

*Advantages over ARIMA*:
- Easier to understand and implement
- Faster to compute
- Often produces good forecasts with less tuning

### Choosing Your Model

| Model | Best For | Tradeoff |
|-------|----------|----------|
| **Naive** | Baseline, testing if data is predictable | Too simple for complex patterns |
| **ARIMA** | Linear trends, interpretability, ACF/PACF patterns | Harder to tune (p, d, q), assumes stationarity |
| **ETS** | Short-term autocorrelation, trend + seasonality | Less flexible, less interpretable than ARIMA |

**Decision flowchart**:
1. Always build Naive first and establish baseline
2. Plot ACF/PACF. Do you see clear AR/MA patterns (ARIMA might work) or smooth trend/seasonality (ETS might work)?
3. Try both ARIMA and ETS, compare on validation set
4. Use the model with better metrics (RMSE or MAE depending on your goal)
5. Combine: Use ensemble (average predictions from multiple models)

### Quick Check: Forecasting Models

**Question 1**: You have 2 years of weekly supermarket sales data. Forecasting next week, which model would you start with?

*Sample Answer*:
Start with **Naive** (next week's sales = this week's sales). Then:
1. Build ARIMA (likely ARIMA(1,0,0) or ARIMA(0,1,0) if trending)
2. Build ETS (simple exponential smoothing with trend)
3. Compare MAE on a validation set (hold out last 4 weeks)
4. Choose the winner

Why Naive first? Retail sales are somewhat autocorrelated (similar week-to-week), so Naive might be surprisingly good.

**Question 2**: ARIMA(2, 1, 1) means what in plain English?

*Sample Answer*:
- *p=2*: Next value depends on the past 2 values. (If this week's sales are high, last week's and two weeks ago's sales matter)
- *d=1*: Difference once. (The data is trending, so forecast the change in sales, not absolute sales)
- *q=1*: Use 1 past forecast error. (If last week's forecast was too high, adjust this week's forecast down)

**Question 3**: When should you prefer ETS over ARIMA?

*Sample Answer*:
- Data has strong short-term autocorrelation (each value strongly depends on the previous)
- Trend and seasonality are both present and smooth
- You want a simpler, faster-to-compute model
- You don't care about interpretability (what matters is forecast accuracy)

Example: Airline passenger data (strong trend, clear seasonality, smooth patterns). ETS often outperforms ARIMA here.

---

## Hackathon Lens 🔨

**Challenge**: Build an interactive time-series decomposition and forecasting tool for beginners.

Users can:
- Upload or use sample datasets (monthly sales, daily traffic, etc.)
- Select decomposition method (additive or multiplicative)
- See trend, seasonality, and residual plots split out
- Adjust forecast model (Naive, ARIMA, ETS) with sliders for parameters
- Watch forecast change in real-time
- Toggle between training period, validation period, and forecast period

**Learning objectives**:
- Develop intuition for trend and seasonality
- Understand that different models produce different forecasts
- See how parameters (e.g., ARIMA p, d, q) affect predictions
- Learn the decomposition → detrending → forecasting workflow

**Bonus**: Include a "model comparison" view showing Naive, ARIMA, and ETS forecasts side-by-side with metrics.

---

## Key Takeaways

1. **Visualize first**: Line charts, rolling averages, and ACF plots reveal patterns before modeling
2. **Decompose**: Understand trend, seasonality, and noise to choose the right model
3. **Choose metrics wisely**: MAE for equal-cost errors, RMSE for large-error sensitivity, MAPE for percentage comparison
4. **Build Naive first**: A simple baseline prevents overfitting and tests data predictability
5. **ARIMA for linear trends**: Best when you have clear AR/MA structure and can make data stationary
6. **ETS for smooth data**: Best when trend and seasonality are present and smooth
7. **Always validate**: Test on held-out data; never train and test on the same period
