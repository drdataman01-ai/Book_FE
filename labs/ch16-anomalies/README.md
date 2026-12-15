# Lab 16: Two Standards of Evidence for Published Anomalies

Companion lab for **Chapter 16** of *Financial Engineering and the Evidence*.

**What you will explore:** how the share of published predictors that hold up changes when each side's standards of evidence are applied to the same data.

## Quick start

1. Download from [Open Source Asset Pricing](https://www.openassetpricing.com) (Chen and Zimmermann 2022):
   - long-short returns for the original papers' portfolios, either the wide file (`PredictorLSretWide.csv`: a date column, then one column per signal) or the long format (`signalname, port, date, ret`, of which the lab keeps `port == "LS"`);
   - the signal documentation, `SignalDoc.csv` (columns `Acronym`, `Year`, `SampleStartYear`, `SampleEndYear`).

   The Python package `openassetpricing` downloads both (`dl_port("op", "pandas")` and `dl_signal_doc("pandas")`); save them as CSV in `data/`.
2. Run:

```bash
pip install -r requirements.txt
python lab16.py --returns data/PredictorLSretWide.csv --signal-doc data/SignalDoc.csv
```

Optional, Part C: a second construction of the same signals, for example value-weighted deciles or the version excluding stocks below the NYSE 20th size percentile:

```bash
python lab16.py --returns-alt data/ex_nyse_p20_me_LS.csv --label-alt "Micro-caps excluded"
```

Part E: factor returns from [Global Factor Data](https://jkpfactors.com) (Jensen, Kelly and Pedersen 2023), one file for the United States and one or more for other markets (a region such as world ex U.S., or several countries), monthly, capped value-weighted, all factors:

```bash
python lab16.py --jkp-us "data/[usa]_[all_factors]_[monthly]_[vw_cap].csv" \
                --jkp-intl "data/[world_ex_us]_[all_factors]_[monthly]_[vw_cap].csv"
```

Each JKP file has the columns `location, name, freq, weighting, direction, n_stocks, n_stocks_min, date, ret`. Publication years come from a starter list of 26 well-known factors in `fintest/anomalies.py` (`JKP_PUB_YEARS`); check the names against the JKP documentation for the version you download, or pass your own list with `--jkp-years years.csv` (columns `name, pub_year`). The report lists the factors it matched.

Returns in percent are converted to decimals automatically.

### Testing the code without real data

```bash
python lab16.py --source sim
```

## What the lab does

| Part | Question | Method | Output |
|---|---|---|---|
| A. Original samples | How strong was the original evidence? | t-statistic of each long-short return over the paper's own sample; shares clearing t > 1.96, t > 3 and Benjamini–Hochberg at 2.5% | Lab Figure 16.1 |
| B. Decay | What happened afterward? | Returns after the sample ended (before publication) and after publication; pooled regression of returns scaled by each signal's in-sample mean on post-sample and post-publication indicators, month-clustered errors (McLean and Pontiff 2016) | Lab Figures 16.2–16.3 |
| C. Methodology | Does the construction change the answer? | The same statistics for a second construction (optional) | Table |
| D. Shrinkage | How much to believe each estimate? | Empirical Bayes: each in-sample mean shrunk toward the cross-sectional average by its noise; posterior probability of a positive true mean; accuracy for post-publication returns | Lab Figure 16.4 |
| E. U.S. against other markets | Is the post-publication decline a U.S. effect, as arbitrage after publication would predict? | The same factors in the United States and in other markets; pooled regression of returns on a post-publication indicator with a fixed effect per factor and market, month-clustered errors; the U.S. also over the months the international data cover (Jacobs and Müller 2020) | Lab Figure 16.3 |

### Design notes

- **Periods.** In-sample: the paper's `SampleStartYear` to `SampleEndYear`. Post-sample: after the sample ended, up to and including the publication year. Post-publication: after the publication year. Years are calendar years, a simplification of McLean and Pontiff's month-level dates.
- **Decay regression.** Only signals with positive in-sample means enter, and each signal's returns are divided by its in-sample mean, so coefficients read as proportional changes.
- **Shrinkage** uses a normal prior estimated from the signals themselves. Because published signals were selected for strong in-sample results, this reduces noise but does not undo selection; Jensen, Kelly and Pedersen (2023) use a richer hierarchical model with factor themes and many countries.

## Code testing status

| Part | Status |
|---|---|
| Readers (wide, long, SignalDoc; percent conversion) | Tested on files in the documented layouts; **confirm on the live files at first run** |
| Period statistics | Tested against direct calculation |
| Decay regression | Tested: recovers a known 50% post-publication decline |
| Shrinkage | Tested: noisier estimates are shrunk more |
| JKP reader and Part E | Tested on a file in the published layout; recovers a known U.S.-only decline in simulated data |
| Full lab and notebook | Run end to end on simulated data |
| Real data | Not run from the build environment (network blocked) |

Run the tests with `python tests/test_lab16.py`.

## Exercises

1. Run Part C with the micro-caps-excluded construction. How many signals drop below t = 1.96?
2. Restrict the sample to signals published after 2000. Is post-publication decay larger or smaller?
3. Replace the normal prior in Part D with a mixture: a share of signals with zero mean and the rest normal. Estimate the share of zeros.
4. Group signals by category (for example valuation, momentum, profitability). Does decay differ by category?
5. In Part E, use single countries instead of a region (for example Japan, the United Kingdom and Germany). Is the post-publication change similar across them?

## Data citation

Chen, A. Y., and Zimmermann, T. (2022). Open source cross-sectional asset pricing. *Critical Finance Review*, 11(2), 207–264. Data: https://www.openassetpricing.com.

Jensen, T. I., Kelly, B., and Pedersen, L. H. (2023). Is there a replication crisis in finance? *Journal of Finance*, 78(5), 2465–2518. Data: https://jkpfactors.com.
