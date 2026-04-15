# Time-Series Forecasting: Graded Assignment

## Your Role

You are a **Data Scientist at a mid-sized retail company** responsible for inventory planning and sales forecasting. Your forecasts directly impact:
- Inventory levels (too high = wasted capital; too low = lost sales)
- Staff scheduling (wrong forecast = overstaffing or understaffing)
- Supply chain planning (need to order stock 6-8 weeks in advance)

The VP of Operations has tasked you with three analyses to improve forecasting accuracy and reduce inventory waste.

---

## Exercise 1: Visualisation and Decomposition

### The Challenge

Your company has 3 years of monthly sales data (`sales_data.csv` with columns: date, sales_amount). The Operations team notices sales vary unpredictably month-to-month, making inventory planning difficult. Your job: **Decompose sales into trend, seasonality, and noise components so the team understands what's driving variation.**

### Your Task

1. **Load and explore the data**. Check for missing values, outliers, and basic statistics.

2. **Create four time-series visualizations**:
   - **Plot 1**: Raw sales (line chart)
   - **Plot 2**: Rolling 3-month average overlaid on raw data (to reveal trend)
   - **Plot 3**: Autocorrelation plot (ACF) to identify seasonality period
   - **Plot 4**: Full decomposition (observed, trend, seasonality, residual) using both additive and multiplicative models

3. **Compare additive vs multiplicative decomposition**. Which fits better? Why? (Hint: Look at whether seasonal magnitude is constant or grows with trend.)

4. **Interpret each component in business terms**:
   - **Trend**: Is sales growing or shrinking? How much per month?
   - **Seasonality**: Which months are peaks and troughs? How large is the seasonal effect?
   - **Residual**: How much unexplained variation remains? Are there anomalous months?

5. **Write a business summary for the Operations team** (200 words):
   - Explain the three components in plain English (no jargon)
   - What does this mean for inventory planning? (e.g., "expect a $50k spike every December, plan accordingly")
   - What months are risky (high residual variation)?

### Assessment Rubric (Tier 2)

| Criterion | Excellent | Good | Needs Improvement |
|-----------|-----------|------|-------------------|
| **Data Exploration** | Thoroughly checks missing values, outliers, statistics; visualizes initial patterns; identifies data quality issues | Checks basics (missing values, stats); some visualization | Minimal exploration or missing checks |
| **Visualizations** | All four plots present, clear labels, informative; rolling average clearly shows trend; ACF identifies seasonality | All plots present; mostly clear; minor labeling gaps | Missing plots or unclear interpretation |
| **Decomposition** | Correctly applies both additive and multiplicative; clearly compares and justifies choice; explains why one fits better | Applies both; compares; choice is justified | Applies one only or comparison unclear |
| **Component Interpretation** | Clear, specific statements about trend (e.g., "$2k/month growth"), seasonality (e.g., "December peak is $50k above average"), residual ("±$3k noise") | Interprets all components; mostly specific | Vague or incomplete interpretation |
| **Business Summary** | Plain language throughout; specific numbers and actionable insights; clearly ties decomposition to inventory planning | Clear and mostly actionable; some specificity | Generic or hard for non-technical reader |
| **Code Quality** | Well-commented; logical flow; handles edge cases (NaN, outliers); reproducible | Clean code; mostly commented; reproducible | Uncommented or hard to follow |

---

## Exercise 2: Model Comparison and Selection

### The Challenge

You need to build a sales forecast model that the company can use monthly. You decide to compare three approaches:
1. **Naive**: Next month = this month (simple baseline)
2. **ARIMA**: Capture trend and autocorrelation
3. **ETS**: Exponential smoothing for trend and seasonality

You have 36 months of data. You'll train on first 30 months and test on last 6 months.

### Your Task

1. **Prepare data**. Split into train (months 1-30) and test (months 31-36). Consider scaling if features vary widely.

2. **Build Naive model**. Forecast last 6 months as constant (last training value).

3. **Build ARIMA model**. 
   - Use ACF/PACF plots or grid search to select p, d, q
   - Try at least 5 different (p, d, q) combinations
   - For each, calculate AIC and test set MAE
   - Select the best ARIMA variant

4. **Build ETS model**.
   - Fit exponential smoothing with trend and seasonality components
   - Calculate test set MAE

5. **Evaluate all three on test set**. Calculate:
   - MAE (mean absolute error)
   - RMSE (root mean squared error)
   - MAPE (mean absolute percentage error)

6. **Create a comparison table**:
   ```
   Model      MAE    RMSE   MAPE   AIC
   Naive      ...    ...    ...    N/A
   ARIMA(p,d,q) ...  ...    ...    ...
   ETS        ...    ...    ...    N/A
   ```

7. **Visualize forecasts**. Plot:
   - Training data (months 1-30)
   - Actual test data (months 31-36)
   - Forecasts from all three models on test period

8. **Write a recommendation** (300 words):
   - Which model performed best and why?
   - Which metric matters most for inventory planning (MAE, RMSE, MAPE)?
   - What's your recommended model going forward?
   - What are the limitations of your chosen model?

### Assessment Rubric (Tier 2-3)

| Criterion | Excellent | Good | Needs Improvement |
|-----------|-----------|------|-------------------|
| **Model Implementation** | All three models built correctly; ARIMA parameter selection well-justified; ETS properly configured | All models built; parameters reasonable; minor gaps | Missing model or incorrect implementation |
| **Evaluation** | All three metrics calculated correctly; comparison table is clear; test set used properly (no data leakage) | Metrics correct; comparison present; mostly clean | Missing metrics or unclear comparison |
| **Visualization** | Clear plots showing train, test, and all three forecasts; easy to see which model fits best | Plots present; mostly clear | Plots missing or hard to interpret |
| **Model Selection** | Recommendation is clear and well-justified with metrics; acknowledges trade-offs (MAE vs RMSE) | Recommendation clear; some justification | Vague recommendation or no justification |
| **Business Insight** | Explains why inventory planning cares about RMSE vs MAE; discusses limitations and confidence | Mentions business context; some limitations | Missing business context |
| **Code Quality** | Well-commented; reproducible; handles edge cases; clear variable names | Clean code; mostly commented; reproducible | Uncommented or unclear logic |

---

## Exercise 3: Forecasting and Planning Brief

### The Challenge

Using your best model from Exercise 2, generate a forecast for the next 3 months and communicate it to the Operations team in a way they can act on. Inventory managers need:
- A point forecast (expected demand)
- An uncertainty range (confidence interval)
- Actionable recommendations on stock levels

### Your Task

1. **Generate forecast for next 3 months** using your best model (Naive, ARIMA, or ETS).

2. **Calculate confidence intervals**. For ARIMA/ETS, these often come from the model. For Naive, use:
   ```
   Upper bound = forecast + 1.96 × std(residuals)
   Lower bound = forecast - 1.96 × std(residuals)
   ```
   This gives a 95% confidence interval (±2 standard deviations).

3. **Create a forecast table**:
   ```
   Month    Forecast   Lower 95%   Upper 95%
   Month+1  ...        ...         ...
   Month+2  ...        ...         ...
   Month+3  ...        ...         ...
   ```

4. **Visualize the forecast**. Plot:
   - Historical sales (train + test)
   - Forecast for next 3 months (point estimate + confidence interval as a shaded band)

5. **Write a planning brief for the Inventory Manager** (400-500 words). Include:
   - **Executive summary**: "Based on 3 years of historical data and [model name], here's what we expect:"
   - **Point forecast**: Expected sales for each month
   - **Uncertainty**: Confidence intervals ("we're 95% confident demand will be between $X and $Y")
   - **Recommended actions**: 
     - How much stock to order? (forecast + safety stock = upper CI?)
     - How much staff to schedule?
     - What's the risk if demand is lower than forecast? (Overstocking costs)
   - **Model limitations**: When might this forecast fail? (Data shifts, promotions, external shocks)
   - **Monitoring**: How will you know if forecast is accurate? (Compare actual to forecast next month)

6. **Address a specific scenario**:
   - "The marketing team wants to run a heavy promotion in Month+2, expecting to boost sales by 30%. How does this affect your forecast?"
   - Answer: Explain whether your forecast captures this (it won't unless it happened in historical data), and what adjustment you'd recommend

### Assessment Rubric (Tier 2-3)

| Criterion | Excellent | Good | Needs Improvement |
|-----------|-----------|------|-------------------|
| **Forecast Generation** | Confidence intervals calculated correctly; uses appropriate model; intervals are reasonable (not too wide/narrow) | Forecast generated; CI present; mostly correct | Missing CI or incorrect calculation |
| **Forecast Visualization** | Clear plot with historical data, forecast, and confidence band; easy to read; legend and labels present | Plot present; mostly clear; minor gaps | Plot missing or unclear |
| **Planning Brief** | Written for a busy manager (clear, concise); specific numbers; actionable recommendations; addresses the promotion scenario; discusses limitations and monitoring | Brief is clear and mostly actionable; some specificity | Generic or unclear recommendations |
| **Safety Stock Reasoning** | Clearly explains how to choose stock levels given forecast and uncertainty (e.g., "order forecast + 1 SD to have 84% service level") | Mentions safety stock; some reasoning | Doesn't address stock planning |
| **Scenario Response** | Clearly explains why historical model won't capture new promotion; suggests reasonable approach (e.g., "adjust forecast up 30% or use judgment") | Acknowledges promotion effect; some solution | Ignores or dismisses scenario |
| **Code Quality** | Well-commented; reproducible; handles CI calculation correctly | Clean code; mostly commented | Uncommented or CI calculation unclear |

---

## Overall Grading Approach

Each exercise is assessed on:
1. **Technical correctness** (Does the model work? Are calculations right?)
2. **Interpretation** (Can you explain results in business terms?)
3. **Actionability** (Can someone actually use your forecast to make a decision?)
4. **Communication** (Can a busy executive understand your brief in 5 minutes?)

A strong submission balances rigor (correct statistics) with clarity (non-technical explanations).

---

## Submission Requirements

Submit a **Jupyter notebook or Python script** containing:
- Fully commented code
- All visualizations (plots for all three exercises)
- All model fits, evaluations, and comparisons
- Clear output showing metrics and forecasts

PLUS a **written report** (PDF or Word) with:
- Exercise 1: Business summary for Operations team
- Exercise 2: Recommendation comparing models
- Exercise 3: Planning brief for Inventory Manager
- All plots embedded in the report for easy reference

---

## Tips for Success

1. **Always visualize**: Plot raw data, decomposition, forecasts, residuals. Visualization catches errors and builds intuition.

2. **Always use a test set**: Never train and test on the same data. If you do, you'll get falsely optimistic results.

3. **Always compare to Naive**: If your complex model barely beats "next month = this month," question whether the complexity is worth it.

4. **Write for your audience**: Inventory managers don't care about ARIMA(1,1,1). They care: "Order $150k-$200k stock" or "Expect 10% variance, plan accordingly."

5. **Acknowledge limitations**: "This model assumes historical patterns continue." "Promotions will break this forecast." "We'll refit monthly to capture changes." Honest limitations build trust.

6. **Document decisions**: "I chose additive decomposition because seasonality is constant" or "I selected ARIMA over ETS because AIC was lower." These are testable, repeatable choices.

7. **Validate continually**: After you forecast, track actual vs predicted. When actual diverges from forecast, investigate why. Is the model broken? Did data shift? Did an external event occur? Use these insights to improve next month's forecast.
