# Lab 22: A Linear-Transformer SDF on Anomaly Portfolios

Companion lab for **Chapter 22** of *Financial Engineering and the Evidence*.

**What you will explore:** whether attention across assets improves an SDF's out-of-sample pricing and Sharpe ratio.

## Quick start

```bash
pip install -r requirements.txt
pip install torch                     # optional: only Part D needs it
python lab22.py --jkp-file data/jkp_usa_factors.csv --clusters-file data/cluster_labels.csv
```

The JKP data are free but need a manual download, so the lab cannot fetch them for you:

| Data | Source | Option |
|---|---|---|
| JKP factor returns, United States, monthly, all 153 factors | [jkpfactors.com](https://jkpfactors.com) | `--jkp-file` (or save it in `data/` with `jkp` in the name) |
| JKP theme clusters of the factors | [jkpfactors.com](https://jkpfactors.com) | `--clusters-file` (or save it in `data/` with `cluster` in the name) |
| Fama/French 5 Factors (2x3), monthly | Kenneth R. French Data Library (downloaded automatically) | `--ff5-file` |
| Momentum Factor (Mom), monthly | Kenneth R. French Data Library (downloaded automatically) | `--mom-file` |

The JKP file comes in long format (one row per factor and month). If it contains more than one weighting scheme, `--weighting` picks one, for example `--weighting vw_cap`; otherwise the first scheme in the file is used. Without the clusters file the lab still runs, but Lab Figure 22.3 shows a single "unassigned" group.

A full run takes a few minutes for Parts A to C and E. Part D trains small transformers and takes much longer on a CPU; `--blocks 1 2` and `--seeds 3` shorten it, and `--no-transformer` skips it.

### Testing the code without real data

```bash
python lab22.py --source sim
```

The simulation builds 153 factors in 13 theme clusters. Each factor's expected return depends on its own past returns and, more strongly, on the past returns of the other factors in its cluster, so attention has something to find. Results on simulated data test the code only.

## What the lab does

Stock-level characteristics need paid CRSP and Compustat data, so the lab illustrates the mechanism of Kelly, Kuznetsov, Malamud and Xu (2025) one level up. Its assets are the 153 JKP factors. Each month, each factor is described by five characteristics known at the end of the month, ranked across factors: its past 1-, 3- and 12-month returns, its 12-month volatility and its 36-month average return. Every SDF portfolio return in month t+1 uses weights computed from data up to the end of month t.

| Part | Model | How it is estimated | Output |
|---|---|---|---|
| A. Simple baselines | The SDF from the Fama–French five factors plus momentum; the shrinkage SDF of Kozak, Nagel and Santosh (2020) on all 153 factors | Ridge tangency portfolio on the previous 60 months, penalty chosen by cross-validation | Tables |
| B. No attention | Each factor's weight depends only on its own characteristics, linearly and through a shallow random-feature network | Same, on the characteristic-managed portfolios | Tables |
| C. Linear attention | w_t = (X_t W X_t') X_t λ: a factor's weight also depends on the characteristics of the others (Equation 22.7) | Closed-form ridge regression on the 125 products of three characteristics | Lab Figure 22.3 |
| D. A small transformer | One to four blocks, trained to maximize the SDF's Sharpe ratio and averaged over ten random starts | Retrained every 12 months (`--refit`) on the previous 60 months; needs PyTorch | Tables |
| E. Scoring | Every model | Out-of-sample Sharpe ratios, alphas of every model against every other, and pricing errors of the 153 factors, for the full period and after 2002 | Lab Figures 22.1 and 22.2 |

**Robustness.** The lab repeats the linear-attention model with a 120-month window, runs a placebo in which characteristics are shuffled across factors each month, reports net returns after a cost for each change in factor weights (`--cost`, default 0.1% per unit of weight change), and compares the attention portfolio with a simple rule that overweights factors with high recent returns and low volatility, following Nagel's (2025) test in Chapter 20.

### Design notes

- **Timing.** The characteristics at month t use returns up to t; the managed portfolio formed at t earns its return in t+1; the coefficients used at t are estimated on the previous 60 managed returns, all known by the end of t.
- **Pricing error** is the root-mean-square alpha of the factors' next-month returns on each SDF portfolio, per year.
- **Part D** is retrained once a year rather than every month to keep the run time manageable; the other models are re-estimated every month.

## Options

```text
--source {files,sim}      real data (default) or simulated data
--jkp-file PATH           JKP U.S. monthly factor returns (CSV)
--clusters-file PATH      JKP theme clusters (CSV)
--weighting NAME          JKP weighting scheme to keep, e.g. vw_cap
--ff5-file, --mom-file    local copies of the French factor files
--window N                estimation window in months (default 60)
--cost C                  cost per unit of weight change, decimal (default 0.001)
--blocks N [N ...]        Part D transformer depths (default 1 2 3 4)
--seeds N                 Part D random starts per fit (default 10)
--refit N                 Part D months between refits (default 12)
--no-transformer          skip Part D even if PyTorch is installed
--out DIR                 output folder (default report/)
```

## Outputs (`report/`)

- `lab22_report.md`: every table, the three figures and the questions to answer.
- `fig22_1_growth.png`, `fig22_2_sharpe.png`, `fig22_3_attention.png`: Lab Figures 22.1 to 22.3.
- `table_*.csv`: scores, alphas, costs, robustness and attention by cluster.
- `summary.json`: the headline numbers.

## Files

```text
lab22.py              the lab
fintest/sdf.py        JKP readers, characteristics, managed portfolios, shrinkage and walk-forward SDF
fintest/data.py       French library downloads
fintest/stats.py      Newey–West regressions
fintest/plots.py      figure style
tests/test_lab22.py   offline tests
data/                 put downloaded files here
```

## Code testing status

| Part | Status |
|---|---|
| Characteristics | Tested: use only past returns; ranks lie in [−0.5, 0.5] |
| Shrinkage and walk-forward | Tested: a larger penalty shrinks the weights; changing future returns leaves earlier SDF returns unchanged |
| Turnover | Tested: zero for constant weights |
| Parts A–C and E | Tested end to end on simulated data |
| Part D | Not tested here (PyTorch is not installed in the build environment) |
| Real data | Not run in the build environment (no network); check the JKP reader on the file you download |

Run the tests with `python -m pytest tests/`.

## Exercises

1. Compare the Sharpe ratio of linear attention with that of the no-attention models after 2002. Is attention adding anything that a factor's own characteristics do not already capture?
2. Re-run with `--window 120`. Which models gain from the longer window, and why?
3. Raise `--cost` to 0.005. Which model's advantage survives?
4. How closely does the attention portfolio follow the simple timing rule? If the correlation is high, what has attention rediscovered?

## Data citation

Jensen, T. I., Kelly, B. and Pedersen, L. H. (2023). Is There a Replication Crisis in Finance? *Journal of Finance* 78(5): 2465–2518. Data: https://jkpfactors.com.

Kenneth R. French Data Library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
