# SRT-ML: next-year loan losses of US banks, and a first-loss SRT pricer

## Quick start (no key needed)

- **Open the app:** <https://TO-BE-COMPLETED.streamlit.app> (link to be completed). Nothing to install, no
  account, no key.
- **It opens on the Welcome tab:** a short narrated video introduction (2 min 20; click the image, sound on),
  then a guided case study (about five minutes): two smaller banks offer the same first-loss SRT tranche and
  you can take only one. Each of the six steps has a "Show me" button that opens the right tab with every
  setting filled in; a strip at the top of that tab brings you back. One-page printable version:
  [`docs/case_study.pdf`](docs/case_study.pdf).
- **Then, tab by tab** (in the top bar):

  | Tab | Where to look |
  |---|---|
  | Overview | loss rates today and the forecast for the next four quarters, history since 1985, map by state |
  | SRT pricer | choose a bank, describe the pool and the tranche, click **Price deal**: fair coupon, GO / NO-GO, loss distribution, crisis replays |
  | Bank explorer | one bank: its forecast, its risk rank, why (SHAP), its position against its peers |
  | Model performance | out-of-sample results 2000-2025 and the early-warning test on bank failures |
  | Features | the 52 inputs and which ones matter |
  | Data and method | sources, publication lags, target, validation, limits |

- **Locally** (with [uv](https://docs.astral.sh/uv/) installed), in the project folder: `uv sync`, then
  `uv run python -m streamlit run app/main.py`. Every tab, the pricer included, runs on the shipped copy in
  `deploy/`; a free FRED API key is only needed to download fresh data (Update data button).

Individual project, Machine Learning course (emlyon business school, Prof. Coqueret), 2026.

> From macro and bank data, I forecast next-year loan losses of US banks by size, and use the forecast to
> price first-loss SRT tranches.

A **significant risk transfer (SRT)** is a deal in which a bank buys protection on the first losses of a
pool of its loans from an investor (a credit fund), who receives a coupon in exchange. To price such a
tranche, the investor needs a forecast of the pool's losses. This project builds that forecast from public
data, bank by bank, and turns it into a price.

1. **Forecast**: for every US bank, the net charge-off rate of its loans over the next four quarters, in
   total and for four loan families (real estate, commercial & industrial, consumer, other).
2. **Price**: a one-factor Vasicek / Monte Carlo pricer of a first-loss tranche on a pool of that bank's
   loans: fair coupon, loss distribution of the tranche (VaR, ES, wipe-out probability), investor IRR,
   GO / NO-GO against a proposed coupon, replay of past crises.
3. **Dashboard**: a Streamlit application with seven tabs (Welcome, Overview, SRT pricer, Bank explorer,
   Model performance, Features, Data and method), in a dark "risk desk" theme with a light mode. The Welcome
   tab is the landing page: the introduction video (`app/static/intro.mp4`, served by Streamlit's static file
   serving) and the guided case study; the choice of its two banks is documented in `docs/case_study.md`
   (in French) and made by `scripts/case_study_select.py`.

## Data

| Source | Content | Access |
|---|---|---|
| FDIC BankFind API | Call reports of every insured bank, 1985 Q1 to the latest quarter (about 1.6 million bank-quarters, about 60 fields: loans by type, charge-offs, provisions, non-performing loans, capital); institution directory, failures, mergers | free, no key |
| FRED (St. Louis Fed) | 128 series: Fed charge-off rates by bank size and loan type (benchmarks), unemployment, rates, credit spread, oil, GDP, CPI; unemployment and FHFA house prices for the 50 states and DC | free API key |
| Yahoo Finance | KRE, SPY, HYG prices (for a trading-signal study that was set aside) | `yfinance` |

Every input is lagged to the date it is actually published (call reports 30-45 days after quarter end,
state unemployment about 3 weeks, FHFA house prices about 8 weeks). A forecast is dated 60 days after the
call-report quarter end, and only uses what was public at that date. Raw downloads are cached in
`data/raw/` and cleaned tables in `data/processed/` (Parquet); neither is versioned.

## Method

**Target.** Net charge-offs (loans written off minus recoveries) over quarters t+1 to t+4, divided by the
average gross loans of those quarters, in % per year; computed for total loans and for each loan family.
A bank must survive at least two of the four future quarters (failures before that are studied separately).

**Features.** 52 variables (`config/features.yaml`, English catalogue in the Features tab): bank size,
loan mix, loan and asset growth, capital ratios, non-performing and past-due loans, allowances, provisions,
past charge-offs, profitability, national macro (unemployment, Sahm indicator, rates, term and credit
spreads, oil, GDP) and state macro of the headquarters (unemployment, house prices).

**Chronological validation.** One test year at a time, from 2000 to 2025 (26 folds). Each fold trains on all
earlier data since 1985, with a gap: a training row is used only once its four-quarter target is fully
published at the fold's decision date. Hyperparameters are chosen on the last 12 quarters of each training
window, never on the test year. Errors are measured per bank (RMSE, R² against a naive forecast) and in
dollars (loan-weighted aggregate loss rate of a size group, the quantity a portfolio investor cares about).

**Models.** Naive (last observed loss rate), LASSO, random forest and LightGBM (retained), against an
autoregressive model of the aggregate panel loss rate ("AR panel", the fair aggregate benchmark).

| Out-of-sample, 2000-2025 | Naive | LASSO | Random forest | LightGBM | AR panel | Retained rule |
|---|---|---|---|---|---|---|
| RMSE per bank (pp) | 0.917 | 0.871 | 0.820 | 0.798 | - | 0.796 |
| RMSE in dollars, all banks (pp) | 0.415 | - | 0.274 | 0.286 | 0.279 | 0.280 |

**Hybrid chosen in each fold (brick 5e).** LightGBM ranks banks well but can miss the aggregate level; the AR
panel gets the level right in crises. The hybrid keeps LightGBM's bank-to-bank dispersion and rescales its
group level to the AR panel. Whether to use the hybrid or raw LightGBM is decided in each fold, for each
target and size group, on that fold's validation window only (no look at the test year), and the same rule
picks the production choice on the most recent window (`models/hybrid.json`).

**Early warning.** In the 2007-2011 test folds, 84% of the bank-quarters that preceded a failure were in the
riskiest decile of the LightGBM ranking (AUC 0.935, naive forecast 68%).

**Pricer.** Expected loss of the pool in year 1 = the bank's forecast by loan family (or the investor's own
estimate), times a pool-quality factor; it then reverts to the segment's long-run average (half-life 2
years). Losses become default probabilities through a loss-given-default per family, and a one-factor
Vasicek model spreads them: asset correlation estimated by loan family on 1985-2025 US loss history and
by Census region (shrunk towards the regional mean), with a persistent economic factor (φ = 0.83) and a
Gaussian or Student copula. A year-by-year Monte Carlo (50,000 paths by default) gives the tranche losses,
cash flows and IRR; the fair coupon makes the expected discounted cash flows equal to the amount invested.
Crisis replays apply the S&L, 2008 and Covid loss paths to the pool.

Detailed reports (in French) are in `docs/`: data and target (`methode-briques-2-3.md`, `control_3f.md`),
aggregate model (`model_4.md`), validation protocol (`protocol_5.md`), models (`model_5a.md` to
`model_5e.md`), pricer (`pricer_6a.md` to `pricer_6c.md`), dashboard (`dashboard_8a.md` to `dashboard_8d.md`,
case study `case_study.md`).

## Install and run locally (Windows, macOS or Linux)

1. Install [uv](https://docs.astral.sh/uv/) and Python 3.12.
2. `uv sync --extra dev` creates `.venv` with the locked libraries (`uv.lock`).
3. Launch the dashboard: `uv run python -m streamlit run app/main.py`
   (on Windows with Smart App Control, always go through `python -m streamlit`). Without local data, the
   app reads the light copy in `deploy/`: all seven tabs, the video, the case study and the pricer work, with the banks of the latest
   call report.
4. Optional, only to download and rebuild the data: copy `.env.example` to `.env` and paste a free FRED API
   key (<https://fredaccount.stlouisfed.org/apikeys>; the key never goes into the code or Git), then click
   **Update data** or run `uv run python scripts/update_all.py` (about 30 to 45 minutes the first time, the
   FDIC history is the longest part). The back-test results of brick 5 are not re-run by this step
   (several hours, see `docs/protocol_5.md`): a fresh copy keeps those shipped in `deploy/`.
5. Tests: `uv run pytest`. In a fresh copy (no `data/raw/`, no `data/processed/`), the tests of the code,
   `deploy/` and `models/` run and those that read the full data are skipped with the message "full data not
   available, run the update first" (289 passed and 135 skipped, about 3 minutes, on 22 December 2026). With the full local data (step 4 and the back-tests):
   all of them run (424 tests, about 10 minutes).

## Updating the data

Click **Update data** in the sidebar of the local app, or run `uv run python scripts/update_all.py`. Each
step only downloads what is missing, then rebuilds what depends on it:

1. FRED series, 2. FDIC call reports (missing quarters), 3. market prices,
4. cleaning, target and features (`srt_ml.panel build --all`), 5. retraining of the five production models
and the hybrid choice (`srt_ml.production train`), 6. pricer parameters, 7. dashboard files
(`scripts/build_dashboard_data.py`), 8. light copy for the online app (`scripts/build_deploy.py`).

Measured on 8 December 2026, through the button, with one new FDIC quarter (Q3 2026): 12 minutes in total,
mostly the FDIC download (about 4 minutes, including the merger history) and the retraining (about 4 minutes).
The dialog shows the time of each step and stops at the first error with its message.

## Online version

The app can run on Streamlit Community Cloud without the raw data: `deploy/` holds a light copy (about
7 MB) of the dashboard files and of the pricer's calibration tables, and `models/` (2 MB) holds the
production models; both are versioned. When `data/raw/` is absent (online, or a fresh clone), the app reads
`deploy/` and only banks of the latest call report can be selected. The Update button is disabled online
only; in a fresh local clone it explains how to get and install a free FRED key. Dependencies:
`app/requirements.txt` (exported from `uv.lock`, read before the root `uv.lock` because it sits next to the
entry point) and `packages.txt` (OpenMP runtime for LightGBM). Step-by-step guide (in French):
`docs/deploiement.md`. To preview the online behaviour locally: set `SRT_DASHBOARD_ONLINE=1`.

## Repository structure

    app/                 Streamlit dashboard: main.py, app_pages/ (one file per tab), lib/ (theme, charts,
                         data access, pricer adapter, update pipeline), requirements.txt (online)
    src/srt_ml/          one module per step: data_fred, data_fdic, data_market (downloads); exits, nco,
                         target, features, panel (cleaning and target); agg_model, evaluation, models,
                         robustness, families, selection, production (forecasting); vasicek,
                         pricer_params, pricer (SRT pricer); report_* (generated reports)
    config/              features.yaml (52 inputs), fred_series.yaml, pricer.yaml (pricer settings)
    models/              production LightGBM models (.txt trees + .json metadata) and hybrid.json
    deploy/              light data for the online app (built by scripts/build_deploy.py)
    scripts/             build_dashboard_data.py, build_deploy.py, update_all.py, captures and benchmarks
    tests/               pytest suite (data, target, models, pricer, dashboard, simulated online mode)
    docs/                method reports and figures (French), dashboard specifications
    data/                raw/, processed/, dashboard/ (local only, not versioned)

## Main limitations

- **Crises are not anticipated.** The models react to the 2008 crisis with a lag, and forecast a Covid loss
  surge that did not materialise.
- **Bank level vs dollar level.** Bank-level errors are dominated by a few specialist lenders with extreme
  losses; consumer and "other" loan forecasts are the least reliable per bank. The hybrid choice, made on a
  short 12-quarter window, lags the cycle.
- **Headquarters are not loan locations.** State macro and regions use the headquarters state; large card
  lenders book national portfolios in a few states.
- **The pricer prices a pool from a bank-wide forecast.** A real SRT pool is selected; pool quality,
  amortization and loan count are investor inputs without data behind them, and they move the coupon more
  than the model does. Probabilities are historical (physical), not market-implied: this is an analysis
  tool, not a market quote.
- **Revised data.** FRED and FDIC histories are today's revised values, not the vintages available at the
  time; publication lags reduce, but do not remove, this look-ahead.
