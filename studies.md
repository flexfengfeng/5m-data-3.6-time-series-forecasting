# Time-Series Forecasting: Studies and Active Learning

This document contains three self-study tasks. Each task has a real-world scenario, mini-exercises with sample answers, and reflection questions. Plan for 20 minutes per task.

---

## Task 1: Time-Series Visualisation (20 minutes)

### Real-World Scenario

You work as a business analyst at a retail chain. Your manager asks: "Why are December sales always so different from the forecast? And why do some months surprise us while others don't?"

You decide to pull 3 years of monthly sales data and visualize it to understand the patterns. Your goal: **Identify trend, seasonality, and noise so you can explain the patterns to your manager.**

### Mini-Exercise 1A: Identifying Components from a Description

Read this description of a time-series plot:

"The line chart shows monthly sales from January 2022 to December 2024. The line starts at $50,000 in Jan 2022, generally increases to $65,000 by Dec 2024. There are regular spikes: February 2022 ($48k), March 2022 ($52k), April 2022 ($54k), May 2022 ($58k), June 2022 ($62k), December 2022 ($72k). The same pattern repeats in 2023 and 2024 (seasonal spikes and dips at the same months each year). The line is not smooth—there are random wiggles of ±$2k day-to-day."

**Questions**:
1. Is there a trend? If so, describe it.
2. Is there seasonality? If so, what's the period and which months are peaks/troughs?
3. What's the approximate noise level?

*Sample Answers*:
1. **Trend**: Yes, there's an upward trend. Sales grow from $50k to $65k over 3 years. That's about $5k per year or ~1.4% per month growth.
2. **Seasonality**: Yes, clear seasonality. The period is 12 months (annual). December peaks ($72k, highest of the year). February and March are troughs ($48-52k). The pattern repeats identically each year.
3. **Noise**: Small noise, ±$2k variation day-to-day. This is relatively small compared to trend and seasonality.

### Mini-Exercise 1B: Understanding Autocorrelation

An autocorrelation (ACF) plot shows these correlations:
- Lag 1: 0.85 (high)
- Lag 2: 0.72 (high)
- Lag 3: 0.68 (high)
- Lag 6: 0.55 (moderate)
- Lag 12: 0.92 (very high)
- Lag 13: 0.81 (high)
- Lag 24: 0.88 (very high)

**Question**: What does this tell you about the data? What patterns are present?

*Sample Answer*:
- **High correlations at lags 1-3**: Values are correlated with the immediate past 1-3 months. This suggests persistence or trend (if sales are high this month, they're likely high next month too).
- **Much higher correlation at lag 12**: Values are very similar 12 months apart. This is a **strong annual seasonality signal**. January 2022 is very similar to January 2023 and January 2024. December 2022 is similar to December 2023, etc.
- **Still high at lag 13**: Even though you jumped ahead 13 months, the correlation is still high (0.81). This is because you're still capturing the seasonal effect (13 months ahead has similar seasonality pattern to lag 1 ahead, just in the next year's cycle).
- **Lags 24**: Correlation at 24 months (2 years) is still very high (0.88), confirming the annual seasonality repeats consistently year after year.

**In plain English**: The data has both a trend (short-term dependence) and strong annual seasonality (peaks and troughs repeat every 12 months).

### Reflection Question

**Why is plotting time-series data the most important first step before any modelling?**

*Sample Answer*:
1. **Reveals patterns**: Plot shows trend, seasonality, and structure that inform which model to use. ARIMA, ETS, Prophet—each is best for certain patterns.
2. **Identifies anomalies**: Sudden spikes or drops might indicate data errors or real events (holiday, promotion, supply disruption). If you don't see them, your model won't handle them.
3. **Determines stationarity**: Does the mean/variance stay constant? Or is the data trending? This affects whether you need differencing (ARIMA parameter d).
4. **Sets expectations**: If trend is strong upward, naive forecasts that assume stable mean will fail. The plot shows this immediately.
5. **Catches data quality issues**: Missing values, duplicates, or outliers are obvious in a plot but hidden in summary statistics.

Example: If you tried ARIMA without plotting, you might miss that the data is non-stationary (trending), leading to poor d parameter choice and bad forecasts.

---

## Task 2: Decomposition and Metrics (20 minutes)

### Real-World Scenario

You work as a data scientist for an electricity company. Electricity demand varies wildly:
- **Long-term trend**: Demand increases 2% per year as the region grows
- **Seasonal pattern**: Demand spikes in summer (air conditioning) and winter (heating), dips in spring/fall
- **Daily noise**: Some days are hotter than expected, some colder—creating random variation

Your manager wants you to:
1. Decompose the data to understand each component
2. Choose the right forecast model
3. Pick the right evaluation metric

### Mini-Exercise 2A: Classifying Components

For each observation, classify whether it's primarily **Trend**, **Seasonality**, or **Residual (Noise)**:

*Observation 1*: Electricity demand grows from 5,000 MW (2020) to 5,100 MW (2024), a steady increase each year.

*Sample Answer*: **Trend**. This is long-term growth, not a repeating cycle or random variation.

*Observation 2*: Peak electricity demand is always in July/August (summer heat, high AC usage). Peak is 500 MW higher than average.

*Sample Answer*: **Seasonality**. This is a repeating annual pattern (peaks at the same time each year).

*Observation 3*: One unusually hot day (38°C instead of expected 25°C) causes demand to spike an extra 50 MW above the July average.

*Sample Answer*: **Residual (Noise)**. This is random daily variation. The spike is not part of the regular pattern; it's due to an unexpected weather event.

*Observation 4*: Winter peak (January heating demand) has shifted from 4,800 MW in 2020 to 4,700 MW in 2024, a 1% decrease each year. This is not part of the long-term trend but rather a shift in the seasonal pattern.

*Sample Answer*: **Multiplicative seasonality** (a modification of the base seasonal pattern). The seasonal pattern itself is changing over time. This is neither pure trend, seasonality, nor noise—it's seasonality that varies with the trend. In this case, you'd use **multiplicative decomposition** instead of additive.

### Mini-Exercise 2B: Choosing the Right Metric

You have two competing electricity demand forecasting models:

**Model A**: 
- MAE: 45 MW
- RMSE: 120 MW
- MAPE: 1.2%

**Model B**: 
- MAE: 52 MW
- RMSE: 85 MW
- MAPE: 1.5%

Your company prioritizes avoiding blackouts. Running out of generating capacity (forecasting 5,000 MW but actual demand is 5,200 MW) is catastrophic. Forecasting slightly high (5,200 MW when actual is 5,000 MW) is less critical (wastes some power but doesn't cause blackouts).

**Question**: Which model would you recommend for predicting peak demand capacity needed?

*Sample Answer*:
**Recommend Model A**, even though it has slightly higher MAE and MAPE. Here's why:
- **Model A has much lower RMSE** (120 vs 85 MW). This means its large errors are smaller, more predictable.
- **For capacity planning, large errors are catastrophic**. If Model B occasionally misses by 150 MW (causing blackout), that's worse than Model A's consistent 45 MW average errors.
- RMSE penalizes large errors heavily—which is exactly what you want for capacity planning.
- Model A's higher MAE (52 vs 45) and MAPE (1.5% vs 1.2%) are acceptable trade-offs for the lower RMSE.

**In practice**: You'd build a buffer: "Plan capacity for Model A's forecast + 1.5 × RMSE" to avoid blackouts with very high confidence.

### Reflection Question

**When would MAPE be a bad metric to use? Give a specific example.**

*Sample Answer*:
MAPE is a bad metric when actual values are zero or very close to zero:

Example: Electricity demand forecast at 3 AM (off-peak, very low demand):
- Actual demand: 100 MW
- Forecast 1: 95 MW (error = 5 MW)
  - MAPE = |5| / 100 = 5%
- Forecast 2: 110 MW (error = 10 MW)
  - MAPE = |10| / 100 = 10%

Now consider forecasting for an electric vehicle (EV) charging station at 3 AM:
- Actual demand: 5 kW (almost nobody charging at 3 AM)
- Forecast 1: 3 kW (error = 2 kW)
  - MAPE = |2| / 5 = 40% (huge!)
- Forecast 2: 8 kW (error = 3 kW)
  - MAPE = |3| / 5 = 60% (worse!)

Here, MAPE is inflated because the actual value is small. An error of 2-3 kW might be acceptable (not far off), but MAPE shows 40-60%, making the model look terrible.

**Better metric for EV charging**: Use MAE instead (2-3 kW is clearly small absolute error, even if percentage is large).

---

## Task 3: Forecasting Models (20 minutes)

### Real-World Scenario

You work as a demand planner for an e-commerce company. You need to forecast customer orders 4 weeks in advance so supply chain can plan inventory and shipping. You have 2 years of weekly order history.

Your challenge: **Choose the right forecasting model for inventory planning.**

### Mini-Exercise 3A: Matching Models to Scenarios

For each scenario, choose the best starting model (Naive, ARIMA, or ETS):

*Scenario 1*: You notice weekly order data is highly correlated day-to-day (autocorrelation at lag 1 is 0.92). There's no obvious trend or seasonality, just persistence. Next week looks similar to this week.

*Sample Answer*: Start with **Naive** (next week = this week). Because of high short-term autocorrelation, Naive will likely be very competitive. If you want to improve, try **ETS (simple exponential smoothing)** to weight recent weeks more heavily. ARIMA is overkill when there's no trend/seasonality to model.

*Scenario 2*: Weekly sales data shows a strong upward trend (growing 5% per month) and clear seasonality (spikes every 12 weeks, probably holiday seasons). No obvious AR/MA structure in the residuals.

*Sample Answer*: Start with **ETS**. It naturally handles trend and seasonality with exponential smoothing. ARIMA could work too if you set d=1 to detrend, but ETS is simpler and often faster to fit. Still build Naive as baseline.

*Scenario 3*: You have 10 years of daily data. The ACF plot shows clear AR structure (high at lag 1-7) and MA structure (high spikes at lag 1, 4, 9). Trend is minimal after differencing (d=1 solves it).

*Sample Answer*: Use **ARIMA**. The ACF/PACF patterns directly suggest AR and MA components. The d=1 differencing removes trend. You'd set p=7 (based on AR structure) and q=4 or q=9 (based on MA spikes), then test different p, d, q combinations. Start with ARIMA(7, 1, 4) and ARIMA(7, 1, 9).

### Mini-Exercise 3B: Understanding ARIMA Parameters

ARIMA has three parameters: p (AR order), d (differencing), q (MA order).

**Question**: In plain English, what does each control?

*Sample Answer*:

- **p (AR order)**: How many past values does today depend on?
  - p=0: Today is independent of past (unlikely)
  - p=1: Today depends on yesterday (first-order autocorrelation)
  - p=2: Today depends on yesterday and two days ago
  - Higher p: Longer memory, more historical values matter

- **d (Differencing)**: How many times do you difference (detrend) the data?
  - d=0: Use data as-is (assumes it's stationary)
  - d=1: Take differences (remove linear trend). New series = today - yesterday
  - d=2: Second difference (remove trend in the trend, like acceleration). Use for data with trend + trend change
  - Higher d: Better for data that trends multiple times (rare)

- **q (MA order)**: How many past forecast errors matter?
  - q=0: Errors don't affect next forecast
  - q=1: Yesterday's error influences today's forecast
  - q=2: Yesterday's and two-days-ago's errors matter
  - Higher q: Model remembers past mistakes longer

**Example**: ARIMA(2, 1, 1)
- p=2: This week depends on the past 2 weeks of orders
- d=1: The data is trending, so we difference it once (work with changes, not absolute values)
- q=1: If last week's forecast was too high, dial down this week's forecast

### Reflection Question

**Why should you always compare your model against a Naive forecast before declaring success?**

*Sample Answer*:
1. **Establishes baseline**: If your fancy ARIMA model only beats Naive by 2%, it might not be worth the extra complexity. The improvement might be due to overfitting, not real predictability.

2. **Tests data predictability**: If Naive is hard to beat, it suggests the data is mostly random. No model can do much better. This saves you time—don't invest in complex modeling if data is inherently unpredictable.

3. **Prevents overconfidence**: A model that beats Naive on training data might fail on test data (overfitting). Comparing on validation data reveals this.

4. **Guides feature selection**: If Naive beats your ARIMA, ask: "Why?" Maybe you're overfitting, or the model is too complex. Simplifying (lower p/q) might help.

5. **Practical reality check**: Naive is interpretable to non-technical stakeholders. If ARIMA beats Naive by 0.5%, is the added complexity justified? Business context matters.

**Example**: You build ARIMA(3, 1, 2) that achieves 10% MAPE. Naive achieves 11% MAPE. Improvement is 1%. But ARIMA requires tuning 3 parameters, explaining to management why p=3 matters, and re-fitting weekly. Is 1% improvement worth it? Depends on the business impact.

---

## Learning App Idea 🔨

**Challenge**: Design an "Interactive Time-Series Explorer" for beginners.

Users can:
- Select a sample dataset (retail sales, airline passengers, electricity demand, stock prices)
- Slide a date range to see different training/test periods
- Visualize the original data with trend, seasonal, and noise components highlighted
- Choose decomposition method (additive or multiplicative)
- Select forecast model (Naive, ARIMA with p/d/q sliders, ETS)
- See forecast plotted vs actual in real-time
- Compare models side-by-side with metrics (MAE, RMSE, MAPE)

**Learning objectives**:
- Understand trend, seasonality, and noise visually
- Develop intuition for what each ARIMA parameter does
- Learn to choose evaluation metrics based on business context
- See that different models suit different data

**Bonus features**:
- "Model recommendation" engine: based on data patterns (ACF, trend, seasonality), suggest which model to try
- "Challenge mode": given a dataset, predict which model will win, then see results
- "Forecast with uncertainty": show confidence intervals around forecast (not point estimates)

---

## What to Bring to Your Session

- Any questions about when to use Naive vs ARIMA vs ETS
- Your understanding of additive vs multiplicative decomposition
- Examples of time-series forecasting problems from your own work or industry
- If you have a dataset, we can practice decomposition and forecasting together
