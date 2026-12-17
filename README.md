# Correlation Check — Portfolio Correlation & Diversity Analyzer

A quantitative toolkit that measures how *truly* diversified a portfolio is. Instead of relying on a single Pearson correlation matrix, it combines several complementary techniques and applies them to the **Nifty 100** universe (92 stocks with usable data) as a worked case study.

## What it does

| Layer | Module | Technique |
|---|---|---|
| Covariance | `core/covariance.py` | EWMA covariance + shrinkage at three horizons: **tactical** (60d, λ=0.94), **cyclical** (252d, λ=0.97), **macro** (1260d, λ=0.99) |
| Noise removal | `core/rmt_filter.py` | Random Matrix Theory — Marchenko–Pastur filtering keeps only eigenvalues above the noise bulk ("signal factors") |
| Dependency | `core/dependency.py` | Distance correlation (captures non-linear dependence), Student-t copula tail dependence (joint-crash risk), effective rank, diversification ratio |
| Structure | `core/tda.py` | Topological Data Analysis — persistent homology (Betti numbers β₀/β₁), Wasserstein-1 distance between rolling persistence diagrams for regime detection |
| Orchestration | `core/analyzer.py` | `PortfolioAnalyzer` wires everything into a `FullReport` |
| Input | `core/data_loader.py` | Load prices from CSV, NumPy array or pandas DataFrame (forward-fills gaps, converts to log-returns) |
| Service | `api/main.py` | FastAPI REST layer (`/upload`, `/analyze`, `/correlation`, `/pairs`, `/regime`, `/summary`) |
| Case study | `deepdiveakastart.py` | Downloads Nifty 100 prices via `yfinance` and writes the result CSVs below |

```
.
├── deepdiveakastart.py            # Nifty 100 deep-dive script
├── run.py                         # minimal usage example
├── nifty100_stock_report.csv      # per-stock results
├── nifty100_pairs_report.csv      # all 4,186 pair results
├── nifty100_factors.csv           # RMT signal factors per horizon
├── nifty100_regime_timeline.csv   # rolling topology / regime timeline
└── portfolio_analyzer/            # the library (core/, api/, tests/) — see its README for API details
```

## Quick start

```bash
pip install numpy scipy pandas yfinance fastapi uvicorn python-multipart pytest
```

```python
from portfolio_analyzer.core.data_loader import load_from_csv
from portfolio_analyzer.core.analyzer import PortfolioAnalyzer

data     = load_from_csv("prices.csv")        # closing prices, oldest first
analyzer = PortfolioAnalyzer(data.returns, data.tickers)
report   = analyzer.full_report()
print(report.summary())
```

REST API: `uvicorn portfolio_analyzer.api.main:app --reload --port 8000` (run from this folder), or from inside `portfolio_analyzer/`: `uvicorn api.main:app`.
Tests: `python -m pytest portfolio_analyzer/tests/test_all.py -v` (39 tests).

Limits: max 300 assets, min 20 observations (≥60 / ≥252 / ≥1260 recommended for tactical / cyclical / macro).

---

## Core methods (what actually measures correlation)

| # | Method | Role in the pipeline |
|---|---|---|
| 1 | **EWMA covariance + Ledoit-Wolf shrinkage** | Estimates the covariance/correlation matrix at 3 horizons (λ = 0.94 / 0.97 / 0.99). |
| 2 | **Pearson correlation** | The baseline linear correlation every other measure is compared against. |
| 3 | **Eigen-decomposition (PCA-style) + Marchenko-Pastur RMT filtering** | Splits signal factors from noise eigenvalues and rebuilds a cleaned correlation matrix. |
| 4 | **Distance correlation (dCor)** | Captures non-linear dependence that Pearson misses. |
| 5 | **Student-t copula tail dependence (λ, ν = 5)** | Symmetric two-tailed co-movement: probability of joint extreme moves / crashes. |
| 6 | **Effective rank + diversification ratio** | Turns the matrix into "how many independent bets do I really have". |
| 7 | **Correlation-distance graph (MST) + persistent homology (β₀, β₁)** | Cluster and loop structure of the market. |
| 8 | **Wasserstein-1 on rolling persistence diagrams** | Detects regime changes over time. |

Supporting only (not correlation measures): log-return conversion, forward-fill cleaning, SVD pseudoinverse, FastAPI layer.

---

## Results — Nifty 100 case study

Universe: 92 stocks (`.NS` tickers), ≈1,845 daily log-return observations (~7 years), Student-t copula ν = 5. Pairs analysed: 4,186 (all 92·91/2 combinations). All figures below are computed directly from the CSVs in this repo.

### 1. Diversification is weak at the top, and rises with horizon

Average pairwise correlation (RMT-filtered, off-diagonal):

| Horizon | Avg correlation | Avg tail dependence λ | Avg annualised vol |
|---|---|---|---|
| Tactical (60d) | **0.215** | 0.113 | 27.1% |
| Cyclical (252d) | **0.268** | 0.124 | 29.4% |
| Macro (1260d) | **0.287** | 0.122 | 29.1% |

Across all pairs the mean raw Pearson is 0.277, mean distance correlation is **0.361**, and mean non-linearity excess (dCor − |Pearson|) is **+0.062** — i.e. Pearson systematically understates dependence.

### 2. One dominant market factor

| Horizon | Signal factors (above MP bulk) | Factor 1 eigenvalue | Factor 1 variance explained |
|---|---|---|---|
| Tactical | 27 | 27.2 | 29.6% |
| Cyclical | 10 | 30.9 | 33.5% |
| Macro | 1 | 30.6 | 33.3% |

At the macro horizon only a single market-wide factor survives noise filtering, explaining ~⅓ of variance; the rest is idiosyncratic. At the tactical horizon the short 60-day window relative to 92 assets makes the Marchenko–Pastur cutoff loose, so the 27 "signal" factors (92% of variance) should be read with caution.

### 3. Most-coupled pairs (tactical, RMT-filtered)

| Pair | Pearson | RMT ρ (tactical) | RMT ρ (macro) | Tail dep. λ (tactical) |
|---|---|---|---|---|
| ACC – AMBUJACEM | 0.891 | 0.855 | 0.483 | 0.519 |
| BAJFINANCE – CHOLAFIN | 0.890 | 0.853 | 0.453 | 0.515 |
| CHOLAFIN – SHRIRAMFIN | 0.889 | 0.851 | 0.471 | 0.513 |
| BPCL – IOC | 0.939 | 0.843 | 0.422 | 0.502 |
| PERSISTENT – TECHM | 0.835 | 0.807 | 0.066 | 0.454 |
| DLF – PRESTIGE | 0.859 | 0.786 | 0.480 | 0.428 |

Cement, NBFC, oil marketing and real-estate pairs dominate. Pairs that look near-identical short-term can decouple at the macro horizon: **PERSISTENT–TECHM** (horizon dispersion 0.32), **INFY–TCS** (0.29), **INFY–TECHM** (0.29) and **COFORGE–PERSISTENT** (0.29) show the largest cross-horizon disagreement — IT-services correlation is largely a short-term phenomenon.

Largest non-linear dependence not captured by Pearson: **TATACONSUM–TITAN** (+0.38), **EMAMILTD–HCLTECH** (+0.36), **CIPLA–HAVELLS** (+0.32).

### 4. Stock-level highlights (tactical)

- **Most correlated with the rest of the market:** DLF (0.373), IOC (0.366), ULTRACEMCO (0.363), ACC (0.361), BAJFINANCE (0.360) — poor diversifiers.
- **Best diversifiers (lowest/negative avg correlation):** ONGC (−0.120), AUROPHARMA (−0.108), NESTLEIND (−0.045), POWERGRID (0.009), TECHM (0.017).
- **Lowest volatility:** APOLLOHOSP (15.0%), MARICO (15.2%), BRITANNIA (15.5%), ITC (15.9%), SUNPHARMA (16.1%).
- **Highest volatility:** VEDL (129.8% — almost certainly a corporate-action/data artefact, see caveats), BERGEPAINT (42.6%), INFY (41.2%), CHOLAFIN (39.1%), ADANIGREEN (38.3%).

### 5. Topology / regime detection

358 rolling windows (60-day window, step 5) were analysed:

- β₀ = 45 in every window; β₁ ranged from 24 to 293 (mean ≈ 121).
- Largest regime shifts (Wasserstein-1 on H₀): window starting at index **1280** (22.3), **430** (18.8), **115** (14.9), **235** (14.2), **925** (13.3).
- All 358 windows were flagged "Elevated — loop structure detected; possible contagion."

### Caveats (please read)

- **The regime alert is not discriminating in this run:** it fired on 100% of windows and β₀ never changed, so use the Wasserstein distances (relative spikes), not the binary flag, to locate regime changes. The alert threshold needs recalibration for N = 92.
- β₁ is estimated by random-triangle sampling (exact computation is O(N³)), so it is approximate.
- VEDL's 130% volatility points to unadjusted corporate-action data (the demerger); consider excluding or repairing it.
- Cluster IDs in `nifty100_stock_report.csv` come out degenerate (72 of 92 stocks fall in a single cluster), so they are not yet useful for grouping.
- The script's ticker list is nominally the Nifty 100, but only 92 stocks appear in the results (the rest were presumably dropped for missing/insufficient price history; not verified).
- `deepdiveakastart.py` references `START_DATE`/`END_DATE` that are not defined in the committed file — define them (and `OUT_DIR`) before re-running to reproduce the CSVs.
- Not investment advice.

## Further documentation

Data-loading options, REST examples, output-field glossary and data requirements: [`portfolio_analyzer/README.md`](portfolio_analyzer/README.md).
