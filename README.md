# MGARCH Models for FX Volatility — A Comparative Study

This project implements and compares **nine Multivariate GARCH (MGARCH) models** applied to daily log-returns of **10 major FX currency pairs**. The goal is to estimate time-varying covariance matrices, evaluate out-of-sample forecast accuracy, and perform formal model selection via the **Model Confidence Set (MCS)**.

---

## Models Implemented

All models are built from scratch in `class_mgarch.py` using maximum likelihood estimation via `scipy.optimize.minimize` (SLSQP).

| Model | Type | Description |
|---|---|---|
| **CCC** | Constant Conditional Correlation | Bollerslev (1990) — constant R, time-varying D |
| **DCC** | Dynamic Conditional Correlation | Engle (2002) — time-varying Q_t, R_t |
| **BEKK** | Full BEKK | Engle & Kroner (1995) — full A, B matrices |
| **DBEKK** | Diagonal BEKK | Restricted diagonal A, B |
| **SBEKK** | Scalar BEKK | Scalar α, β |
| **Hadamard** | Hadamard (element-wise) BEKK | Element-wise product structure |
| **OGARCH** | Orthogonal GARCH | Alexander (2001) — PCA factors + GARCH(1,1) per factor |
| **SVECH** | Scalar VECH | Scalar α, β with covariance targeting |
| **DVECH** | Diagonal VECH | Diagonal α, β with covariance targeting |

All BEKK and VECH variants use **variance targeting** (`C = (I - α - β) · S`) to reduce the parameter space and improve numerical stability.

---

## Data

- **Universe**: 10 FX pairs — `EURUSD`, `GBPUSD`, `USDJPY`, `AUDUSD`, `NZDUSD`, `USDCAD`, `USDCHF`, `USDHKD`, `USDSGD`, `USDKRW`
- **Frequency**: Daily log-returns (×100), downloaded via `yfinance`
- **Training period**: 2014-01-01 — 2022-12-31
- **Test period**: 2023-01-01 — 2023-02-01
- **Subsets tested**: 2, 3, 5, and 10 assets

---

## Project Structure

```
MGARCH_project/
│
├── class_mgarch.py       # MGARCH class: fit, forecast, loss evaluation, MCS
├── sure_functions.py     # Data download (yfinance), stationarity tests, plots
├── diagnostic.py         # Post-fit diagnostics: Ljung-Box, Jarque-Bera, ARCH test
│
├── mgarch_2.py           # Experiment: 2 assets
├── mgarch_3.py           # Experiment: 3 assets
├── mgarch_5.py           # Experiment: 5 assets
├── mgarch_10.py          # Experiment: 10 assets
│
├── ACF_PACF_TS_QQ/       # Time series, ACF/PACF, QQ plots per asset
├── Correlation Plot/     # Time-varying conditional correlations per model
├── Comparison Correlation/  # Cross-model correlation comparisons
│
└── *_diagnostic__summary_*.csv  # Diagnostic test results per model and asset subset
```

---

## Methodology

### Estimation
- All models estimated by **Quasi-Maximum Likelihood (QML)** under the Gaussian assumption
- Positive definiteness enforced via eigenvalue correction and symmetric matrix operations (no Cholesky dependency)
- **OGARCH**: PCA orthogonalization → GARCH(1,1) on each principal component → reconstruction via loading matrix

### Forecasting
- Multi-step conditional covariance forecasts implemented for all models
- DCC forecasts use the recursive Q_t update with `E[ηη'] → Q̄` for h > 1
- OGARCH forecasts factor variances via each univariate GARCH forecast

### Evaluation
- **Loss functions**: MSE, MAE, QLIKE (matrix-form)
- **Realized covariance**: proxy built from out-of-sample returns
- **Model Confidence Set (MCS)**: Hansen, Lunde & Nason (2011) — bootstrap-based formal model selection at α = 5%

### Diagnostics (on standardized residuals)
- Ljung-Box test for residual autocorrelation
- ARCH-LM test for remaining heteroskedasticity
- Jarque-Bera test for normality

---

## Key Results

- Dynamic models (DCC, BEKK variants) capture volatility clustering and correlation shifts more accurately than static (CCC) models
- OGARCH provides a dimensionality-reducing alternative with competitive forecasting performance on larger asset sets
- QLIKE loss consistently favors models with better-calibrated covariance matrices
- MCS results vary across asset subsets, reflecting trade-offs between model flexibility and parameter parsimony

---

## Tech Stack

| Library | Role |
|---|---|
| `numpy`, `scipy` | Numerical optimization, linear algebra |
| `polars`, `pandas` | Data manipulation |
| `arch` | Univariate GARCH for CCC/DCC/OGARCH inner loop |
| `sklearn` | PCA for OGARCH |
| `yfinance` | FX data download |
| `plotly`, `matplotlib`, `seaborn` | Interactive and static visualization |
| `model_confidence_set` | MCS bootstrap procedure |
| `statsmodels` | ADF, ARCH-LM, Ljung-Box tests |

---

## Installation

```bash
git clone https://github.com/<your-username>/MGARCH_project.git
cd MGARCH_project
pip install -r requirements.txt
```

> Data is downloaded automatically via `yfinance` at runtime — no local dataset needed.

---

## References

- Bollerslev, T. (1990). Modelling the coherence in short-run nominal exchange rates. *Review of Economics and Statistics*.
- Engle, R. (2002). Dynamic conditional correlation. *Journal of Business & Economic Statistics*.
- Engle, R. & Kroner, K. (1995). Multivariate simultaneous generalized ARCH. *Econometric Theory*.
- Alexander, C. (2001). Orthogonal GARCH. *Mastering Risk*.
- Hansen, P., Lunde, A. & Nason, J. (2011). The model confidence set. *Econometrica*.
