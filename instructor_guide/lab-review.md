# Lab review: content, feasibility with free data, and overlaps

Reviewed from the LaTeX lab sections of Chapters 1–24 (December 2026). The zip contains no Python code, so feasibility is judged from what each lab says it does and what the free sources actually provide.

## 1. The labs

| Ch | Lab | What it does (paper → parts) | Free data | Feasible? | Main caveat |
|---|---|---|---|---|---|
| 1 | Brilliant by Chance | 1,000 random market-timing rules; best-of-N t; Bailey et al. (2014), Harvey–Liu–Zhu (2016) | French monthly | Yes | None; the luck simulation is the point |
| 2 | Data Traps | A arithmetic vs geometric; B survivorship (simulated); C 200-day MA look-ahead and window search; D size premium before/after Banz | French + simulation | Yes | Part B must be simulated, as the text says |
| 3 | Multifactor Models and the Factor Zoo | A FF3 on 25 portfolios; B 1,000 simulated zero-premium factors; C premium vs Sharpe | French | Yes | Part B is pure simulation |
| 4 | Momentum and Its Crashes | A Jegadeesh–Titman; B Daniel–Moskowitz crashes; C Barroso–Santa-Clara scaling; D TSMOM on industries; E costs | French | Yes | 35% turnover is assumed, not measured |
| 5 | Trend Rules and the Cost of Searching | A BLL 26 rules; B Reality Check/SPA; C AQR TSMOM; D smile; E Huang et al. (2020) | French daily, AQR, FRED | Partly | Part E: Huang et al. used ~55 futures; spot oil, yield-built bonds and spot FX without carry are not futures returns |
| 6 | OOS Forecasts of the Equity Premium | Goyal–Welch; Campbell–Thompson; combinations; post-2005; Reality Check on simulated rules | Goyal data | Yes | Data Sources lists ALFRED vintages for Ch 6 but the lab never uses them; Part E is off-topic |
| 7 | Forecasting Volatility | Stylized facts; 7 models incl. HAR, VIX; crises; Moreira–Muir | French daily, VIX | Mostly | No free intraday realized variance, so the Andersen–Bollerslev point can only be illustrated and HAR runs on squared daily returns; VIX is S&P 500, French market is CRSP |
| 8 | Backtesting Value at Risk | Kupiec, Christoffersen, McNeil–Frey on 6 models | French daily | Yes | None |
| 9 | Optimized Portfolios Against 1/N | DeMiguel–Garlappi–Uppal, 9 rules | French | Yes | Text quotes turnover from "a simulated run"; replace with real-data numbers |
| 10 | Correlations in Calm and Crises | Longin–Solnik, Forbes–Rigobon, stock–bond, protection | French (incl. developed from 1990), FRED | Yes | Bond returns approximated from GS10; spot oil is not an investable return |
| 11 | UIP and the Carry Trade | Fama (1984); Lustig–Roussanov–Verdelhan carry | FRED H.10 + OECD interbank | Partly | Several OECD 3-month series on FRED stopped in 2024; legacy European currencies end in 1999; H.10 monthly = averages (use daily DEX at month-end); interest gap ≠ forward discount after 2008; 3-of-9 portfolios is thin |
| 12 | Forward Rates and Bond Returns | Fama–Bliss, Campbell–Shiller, Cochrane–Piazzesi | Fed GSW curve | Yes | Smoothed curve may weaken the CP factor; Data Sources URL points to the Z.1 page instead of the nominal yield curve page |
| 13 | What Selling Rules Do | 6 selling rules; optional stopping; Odean comparison; taxes | Simulation + 49 industries | Yes | Mostly simulation by design; only Part D follows a paper |
| 14 | Paper Returns, Costs and Capacity | Novy-Marx–Velikov; capacity; banding | French HML/Mom/STRev + simulated universe | Partly | Only Part A uses real data; turnover, capacity and banding come from a simulated universe |
| 15 | SML and Betting Against Beta | BJS, Fama–MacBeth, Frazzini–Pedersen | French beta/variance deciles | Yes | Decile portfolios, not stock-level rank weights |
| 16 | Two Standards for Anomalies | OSAP 200+ predictors; McLean–Pontiff; HXZ vs JKP; shrinkage; simulated literature | OSAP | Yes | Part C "if supplied": OSAP's alternative portfolio implementations could make it mandatory |
| 17 | Decomposing Credit Spreads | Elton–Gruber–Agrawal–Mann; Gilchrist–Zakrajšek | FRED Moody's, Fed EBP | Partly | No free default/recovery data, so expected loss is an assumed input; Part B is arithmetic, not EGAM's bond-level test |
| 18 | Delta Hedging | Black–Scholes hedge; Bakshi–Kapadia | French daily, VIX | Partly | No free option prices: options are priced at the VIX; real-path P&L is mostly VIX minus realized, i.e. Ch 19's VRP |
| 19 | VRP and Option Selling | Carr–Wu VRP; Whaley PUT/BXM | VIX, French, Cboe | A yes; B–D partly | Strategies are synthetic; Cboe's actual PUT/BXM histories should be primary, not optional |
| 20 | ML on a Portfolio Panel | Gu–Kelly–Xiu on 149 portfolios; Kelly–Malamud–Zhou | French + Goyal | Partly | Size/BM portfolios have near-fixed characteristics, so little for ML to find; Part D is close to KMZ |
| 21 | Zero-Shot Forecasts on Six Series | Chronos-Bolt, TimesFM vs AR/HAR/GARCH | French, FRED, HF | Yes | Post-cutoff sample is short (acknowledged) |
| 22 | Linear-Transformer SDF | Kozak–Nagel–Santosh; Kelly et al. (2025) | JKP 153 factors | Partly | With own-return characteristics this is factor timing, not stock-level attention; 153 assets vs 60 months |
| 23 | Market-Data FMs vs GARCH | Kronos, fine-tuned TimesFM, GARCH/HAR, VaR | Stooq (key), French, VIX, GPU | Partly | Needs Stooq key and GPU; Kronos post-release window ~1 year; fallback drops Kronos |
| 24 | Capstone Template | Power, forking paths, Bayes p, pre-registration; momentum demo | French | Yes | All reported results come from simulated data |

## 2. Overlaps and suggested fixes

| Theme | Where it repeats | Suggested fix |
|---|---|---|
| Multiple testing / luck | Ch 1 (Parts 2–3), Ch 3 B, Ch 6 E, Ch 16 E, Ch 24 B–C (and Ch 5 B) | Keep Ch 1, Ch 5 B, Ch 16. Replace Ch 3 B with a real test (GRS on the 25 portfolios, or a spanning test of HML against FF5). Drop Ch 6 E. Cut Ch 24 B to a pointer to Ch 1 |
| Moving-average rules | Ch 2 C, Ch 5 A–B, Ch 6 E | Rebuild Ch 2 C around publication-lag look-ahead using ALFRED vintages (already in Data Sources) |
| Time-series momentum | Ch 4 D, Ch 5 C, Ch 5 E | Drop Ch 4 D; replace with momentum in international markets (French international / JKP) |
| Momentum + trading costs | Ch 4 E, Ch 14, Ch 24 demo | Drop Ch 4 E; give the Ch 24 demo a claim no lab tests (e.g. Halloween effect, profitability/RMW) |
| Size premium | Ch 2 D, Ch 24 C | Run the Ch 24 specification curve on the new demo claim |
| Volatility forecasting | Ch 7 B, Ch 21 (log RV + HAR + GARCH), Ch 23 A–B | Drop the variance series from Ch 21; Ch 23 owns FM-vs-GARCH |
| VaR backtest | Ch 8, Ch 23 E | Ch 23 E reuses Ch 8 functions; one table, no new figures |
| Volatility scaling | Ch 4 C, Ch 7 D | Make Ch 7 D scale by the Part B model forecasts, not last month's realized variance |
| Synthetic VIX-priced options | Ch 18, Ch 19 | Ch 18: simulations with known truth (BS, jumps, stochastic vol), real paths only for worst months, drop the implied-minus-realized regression. Ch 19: Cboe PUT/BXM as primary |
| OOS scoring toolkit | Ch 6, Ch 12 B, Ch 20 D, Ch 21 | Fine to reuse code; present Ch 20 D explicitly as an extension of Lab 6 |
| Crisis windows 2008/2020/2022 | Ch 7 C, 9 C, 10 D, 15 C, 19 C, 23 | Keep in Ch 10; one line elsewhere |
| Post-publication decay | Ch 2 D, Ch 4 A, Ch 16 B, Ch 24 | Ch 16 is home; others one row |
| Volatility drag / log growth | Ch 2 A, Ch 13 B | Cross-reference |

## 3. Replacing the duplicated multiple-testing simulations (from the lab code)

**Status (2026-12-05): implemented** in the labs and chapters as listed below, with one change from the plan: the Lab 24 specification curve uses outlier treatment (kept or winsorized) as its fourth choice. Lab 15 Part A now uses Fama–MacBeth. See CHANGES.md in the returned zips.

The duplicated luck simulations are six parts in five labs: 1C, 3B, 6E, 16E, 24B and 24C. Lab 5B is a search correction on real data and stays. Several helpers already in `fintest` are never called by any lab: `deflated_sharpe`, `cscv_pbo`, `fama_macbeth`, `long_horizon_tstats` and `ar1_predictors`.

| Part | Now | Proposed replacement | Paper | Data | Code needed |
|---|---|---|---|---|---|
| 1B | Best of 1,000 random strategies | Keep: this is the book's only luck simulation | Bailey et al. (2014) | French | None |
| 1C | Best t rises with k (repeated in 24B) | Deflated Sharpe ratio and probability of backtest overfitting (CSCV) for the 1,000 strategies | Bailey & López de Prado (2014); Bailey, Borwein, López de Prado & Zhu (2017) | French | Call `deflated_sharpe`, `cscv_pbo` |
| 3B | 1,000 simulated zero-premium factors | The real factor zoo: spanning regressions of HML, SMB, RMW, CMA, Mom, ST/LT Rev on the other factors; GRS of FF3 vs FF5 on the 25 portfolios | Fama & French (2015); Barillas & Shanken (2018) | French FF5, Mom, reversal factors | Reuse `ols_all_se`, `grs_test` |
| 6E | Reality Check on simulated trading rules (twin of 5B) | Does D/P predict returns or dividend growth? Cochrane's present-value identity; Stambaugh bias and long-horizon t-statistics for a persistent predictor | Cochrane (2008); Stambaugh (1999); Boudoukh, Richardson & Whitelaw (2008) | Goyal–Welch (Index, D12) | `long_horizon_tstats`, `ar1_predictors` |
| 16E | Simulated literature with publication selection | Is decay a U.S. arbitrage effect? Post-publication returns in the U.S. vs other countries | Jacobs & Müller (2020) | JKP country factors + publication years (OSAP SignalDoc) | New loader for JKP country files |
| 24B | Bonferroni threshold vs number of tests | Power of the replication sample: chance of detecting the published effect, and half of it, in the post-publication years | McLean & Pontiff (2016) for the halving | French | `power_for_sharpe` |
| 24C | Noise signal in 36 specifications | Specification curve for the demo claim on real data, with the curve's own bootstrap test under the null | Simonsohn, Simmons & Nelson (2020) | French | Replace `noise_grid_experiment` |

Also: move the Ch 24 demo and spec curve from size (Ch 2D) and momentum (Ch 4, 14) to a claim no other lab tests, e.g. the Halloween effect (Bouman & Jacobsen 2002). Ch 15 text says it follows Fama–MacBeth (1973), but `lab15.py` fits the SML with `np.polyfit`; `fama_macbeth` with the Shanken correction could be used there.
