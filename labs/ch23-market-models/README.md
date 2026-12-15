# Lab 23: Market-Data Foundation Models Against GARCH

Companion lab for **Chapter 23** of *Financial Engineering and the Evidence*.

**What you will explore:** whether foundation models trained or fine-tuned on market data forecast volatility better than GARCH and HAR.

## Quick start

```bash
pip install -r requirements.txt
python lab23.py                       # downloads the bars with yfinance; classical models only
```

The models are optional, and each needs PyTorch:

```bash
pip install chronos-forecasting timesfm                        # Chronos-Bolt and TimesFM (zero-shot)
git clone https://github.com/shiyu-coder/Kronos ../Kronos     # Kronos: code from the authors' repository
pip install -r ../Kronos/requirements.txt
python lab23.py --models chronos-bolt-small timesfm --kronos-dir ../Kronos
```

The first run downloads the model weights from Hugging Face. On a laptop CPU, the zero-shot forecasts take from several minutes (Chronos-Bolt) to a few hours (Kronos, which samples paths). `--fm-every 5` forecasts with the foundation models every fifth day only, which cuts the time by about five. The classical models still forecast every day, and every comparison uses only the days on which all models have a forecast.

**Fine-tuning (Parts B and C) needs a GPU.** Open `lab23_finetune_colab.ipynb` in a free cloud notebook such as Google Colab, choose a GPU runtime and run it. It writes `timesfm_finetuned.csv` and `timesfm_finetuned_meta.json`. Save both in `data/`, then run:

```bash
python lab23.py --models chronos-bolt-small timesfm --kronos-dir ../Kronos \
    --finetuned data/timesfm_finetuned.csv --ft-meta data/timesfm_finetuned_meta.json
```

Or open `lab23_walkthrough.ipynb`, which runs the same steps with a prediction prompt before each part.

### Data

| Data | Source | Option |
|---|---|---|
| Daily OHLCV bars, adjusted for splits and dividends: SPY, QQQ, IWM, EFA, EEM and the single-country ETFs EWZ (Brazil), EWW (Mexico), EWS (Singapore), EIS (Israel) and EPU (Peru) | Yahoo Finance via the `yfinance` package; cached in `data/bars_<TICKER>.csv` | `--tickers`, `--start`, `--refresh` |
| Your own bars instead, for example from Stooq or a data vendor | One CSV per ticker, `<TICKER>.csv`, with a date column and open, high, low, close (and volume) | `--bars-dir` |
| CBOE Volatility Index, VIXCLS (an extra benchmark for SPY) | FRED, downloaded automatically | `--vix-file`, `--no-vix` |
| Fallback: daily market returns and 49 industry portfolios | Kenneth R. French Data Library, downloaded automatically | `--source french`, `--ff3d-file`, `--ind49d-file` |

Yahoo Finance is free and needs no key, but it is not an official data service: `yfinance` scrapes it, and its interface can change. If a download fails, save the bars yourself and use `--bars-dir`. If fewer than three assets load, the lab switches to the fallback automatically.

### Testing the code without real data

```bash
python lab23.py --source sim --models standin --finetuned standin
```

The simulation builds ten assets whose variance follows a Student-t GARCH(1,1), with daily bars taken from a simulated intraday path. On these data GARCH is the correct model, so it should win. The stand-ins are **test doubles, not foundation models**. The univariate stand-in averages simple forecasts, the bar stand-in rescales recent ranges, and the fine-tuning stand-in is a HAR regression on log variance. Results on simulated data test the code only.

## What the lab does

Every forecast for day t+1 uses only data available at the close of day t. The day's variance is measured by the Garman–Klass estimator of Equation (23.2), or by the squared return in the fallback mode. Forecasts are scored from `--eval-start` (default 2016-01-01).

| Model | How it forecasts tomorrow's variance |
|---|---|
| GARCH(1,1) | Fitted to close-to-close returns, refit every 250 days on the last 2,000; scaled to the Garman–Klass level by the trailing ratio of the two (the proxy leaves out the overnight gap) |
| HAR | Regression of tomorrow's variance on today's and the 5- and 22-day averages, refit every 22 days on the last 1,000 days: **the benchmark** |
| VIX (SPY only) | (VIX/100)²/252, scaled by its trailing ratio to the proxy |
| Chronos-Bolt, TimesFM (zero-shot) | Forecast tomorrow's log variance from the last 512 days; turned into variance with Duan's smearing factor estimated on past errors |
| Kronos-small (zero-shot) | Forecasts tomorrow's whole bar from the last 512 bars (the average of 10 sampled paths); the Garman–Klass variance of the predicted bar, scaled by its trailing ratio to the realized proxy |
| TimesFM, fine-tuned | Fine-tuned on log variance in the notebook, walk-forward in five folds; read from its CSV |

| Part | Question | Method | Output |
|---|---|---|---|
| A. Zero-shot | Do models trained on other data forecast tomorrow? | Variance: QLIKE and MSE, a pooled Diebold–Mariano test on the daily cross-asset average loss difference against HAR, and the number of assets in which each model beats HAR at 5%. Returns: Spearman rank correlation across assets each day | Lab Figures 23.1 and 23.2 |
| B. Fine-tuned | Does fine-tuning on log variance beat GARCH and HAR? | Diebold–Mariano and Giacomini–White tests on QLIKE differences | Table |
| C. Choices | Which history length and method, and at what cost? | QLIKE against HAR for 64, 128 and 512 days, last layers or LoRA; gain per GPU hour | Lab Figure 23.5 |
| D. Synthetic paths | Are generated paths realistic? | Excess kurtosis, volatility clustering, return autocorrelation and the leverage effect of one-year SPY paths from Kronos and a Student-t GARCH, against real one-year windows | Lab Figure 23.4 |
| E. Risk | Do better forecasts give better VaR? | 99% one-day VaR by filtered historical simulation; Kupiec and Christoffersen tests by asset | Lab Figure 23.3 |
| F. Clean data | Do the results hold on data the models could not have seen? | Parts A, B and E on the days after each model's public release | Lab Figures 23.1 to 23.3 |

**Release dates** used by Part F (in `fintest/mdfm.py`): Chronos-Bolt 27 November 2024, Kronos 2 August 2025 (arXiv paper and open weights), TimesFM 2.5 15 September 2025. A model's training data end before its release, so later days are clean. Its training cutoff is usually earlier still, so this choice is conservative.

**Robustness.** The report shows losses for February–April 2020 and for 2022. It also shows the average log ratio of forecast to realized variance in each window's first ten days, which reveals whether a model reacted before the jump or only after it. It compares the major and single-country ETFs, where a large drop for a foundation model would suggest memory. It reports the QLIKE gain over HAR per hour of computation. `--garch-check` also runs Part A on simulated GARCH data, where GARCH is the correct model.

### Design notes

- **Why scale GARCH and Kronos.** Garman–Klass measures the open-to-close variance, but GARCH models close-to-close returns, and Kronos predicts bars that may be on a different scale. Each forecast is multiplied by the ratio of the realized proxy to the model's own fitted values over the previous days, which uses only past data. HAR and the log-variance models are fitted to the proxy directly and need no scaling.
- **VaR.** Filtered historical simulation uses the 1% quantile of the past 1,000 standardized returns r / √F, so any difference in level between a variance forecast and close-to-close returns cancels out.
- **Giacomini–White** uses a constant and yesterday's loss difference as instruments, so it asks whether one method is better on average and whether its advantage can be predicted. With the constant only, it reduces to a Diebold–Mariano test that stays valid under rolling re-estimation.
- **Adapters.** The Chronos-Bolt and TimesFM adapters are those of Lab 21. The Kronos adapter follows the README of the Kronos repository (`KronosPredictor.predict` and `predict_batch`). The fine-tuning notebook loads TimesFM 2.5 through Hugging Face Transformers, falling back to TimesFM 2.0. These packages change between releases. If an adapter fails, the lab says so and continues; fixing it usually means following the package's current usage example.

## Options

```text
--source {yf,french,sim}   bars from Yahoo Finance (default), the fallback, or simulated data
--tickers T [T ...]        assets (default: SPY QQQ IWM EFA EEM EWZ EWW EWS EIS EPU)
--bars-dir DIR             read <TICKER>.csv bars from DIR instead of downloading
--start, --eval-start      first day of data (2000-01-01) and first day forecast (2016-01-01)
--models M [M ...]         chronos-bolt-small, chronos-bolt-base, timesfm, standin
--kronos-dir DIR           clone of github.com/shiyu-coder/Kronos (enables Kronos)
--kronos-samples N         sampled paths averaged per Kronos forecast (default 10)
--fm-every N               foundation-model forecasts every N-th day (default 1)
--context N                history given to the foundation models (default 512)
--finetuned FILE|standin   forecasts from lab23_finetune_colab.ipynb
--ft-meta FILE             training hours from the notebook
--ft-headline M:L          variant used in Part B (default lora:64)
--paths N                  Part D: Kronos paths (default 20)
--garch-check              also run Part A on simulated GARCH data
--out DIR                  output folder (default report/)
```

## Outputs (`report/`)

- `lab23_report.md`: every table, the figures and the questions to answer.
- `fig23_1_qlike.png` to `fig23_5_choices.png`: Lab Figures 23.1 to 23.5.
- `table_*.csv` and `summary.json`.

## Files

```text
lab23.py                       the lab
lab23_finetune_colab.ipynb     Parts B and C: fine-tuning TimesFM on a GPU
lab23_walkthrough.ipynb        the lab step by step, with predictions
fintest/mdfm.py                bars, Garman-Klass, GARCH and HAR forecasts, losses, DM and GW tests, VaR,
                               stylized facts, GARCH-t paths, the Kronos adapter
fintest/tsfm.py                Chronos-Bolt and TimesFM adapters (from Lab 21)
fintest/vol.py, fintest/risk.py   GARCH estimation (Lab 7); Kupiec and Christoffersen tests (Lab 8)
fintest/data.py, stats.py, forecast.py, inference.py, plots.py   shared helpers
tests/test_lab23.py            offline tests
data/                          downloaded bars and the notebook's output
```

## Code testing status

| Part | Status |
|---|---|
| Garman–Klass and Parkinson | Tested: match the chapter's worked example |
| GARCH and HAR forecasts | Tested: no look-ahead; GARCH beats HAR on GARCH data |
| Diebold–Mariano and Giacomini–White | Tested under the null and the alternative |
| VaR | Tested: breach rate near 1% on simulated data |
| Local bars, fallback mode, fine-tuned file | Tested |
| Full lab | Tested end to end on simulated data with stand-ins |
| Chronos-Bolt, TimesFM, Kronos adapters; fine-tuning notebook | Not tested here: the packages, the model weights and a GPU are not available in the build environment |
| Real data | Not run in the build environment (no network) |

Run the tests with `python -m pytest tests/`.

## Exercises

1. Re-run with `--eval-start 2020-01-01`. Do the rankings in Part A change when the sample starts with a crisis?
2. Raise `--kronos-samples` from 10 to 30. Does averaging more sampled paths improve Kronos's variance forecasts, and at what cost?
3. In the notebook, set `STEPS = 100` and then `STEPS = 1000`. Does more fine-tuning help after the release date, or only before it?
4. Add three more single-country ETFs with `--tickers`. Does the gap between major and single-country ETFs grow or shrink?

## Data citation

Yahoo Finance, accessed through the `yfinance` package (https://github.com/ranaroussi/yfinance).
Federal Reserve Bank of St. Louis, FRED: CBOE Volatility Index (VIXCLS).
Kenneth R. French Data Library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
