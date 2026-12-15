# Changes: labs aligned with the 23-chapter book (15 December 2026)

The book has 23 chapters and no capstone, so the capstone lab (ch24-capstone) has been removed. References to Lab 24
and Chapter 24 in the sections below describe earlier versions and no longer apply.

Labs:

- Removed `ch24-capstone/`.
- Book title corrected from *Financial Engineering in Practice* to *Financial Engineering and the Evidence* in every
  README, lab script, notebook and `fintest/__init__.py` (Labs 1-22).
- Lab titles in READMEs, scripts, notebooks and report headings now match the lab titles in the book (Labs 2, 3, 5, 6,
  8-15 and 17-22).
- Lab 5: new `--delay N` option (extra trading days between signal and trade) for Part B, so the one-day-delay check
  described in the book can be run; README option list and Exercise 1 updated.
- Lab 6: stale section comment for Part E corrected.
- Lab 22: added README.md, requirements.txt, .gitignore, data/.gitkeep and tests/test_lab22.py (7 tests). No
  walkthrough notebook yet.
- Removed `__pycache__` folders.
- Lab 23 added (`ch23-market-models/`): lab23.py (Parts A-F and the robustness checks), fintest/mdfm.py,
  lab23_finetune_colab.ipynb (TimesFM fine-tuning on a GPU, walk-forward in five folds), lab23_walkthrough.ipynb,
  README, requirements and 12 tests. Bars come from Yahoo Finance through yfinance (or local CSVs with --bars-dir);
  the French-library fallback needs no bars. Tested on simulated data with stand-ins; the Kronos, Chronos-Bolt and
  TimesFM adapters and the notebook have not been run (no network or GPU in the build environment).

Book (chapters/):

- preface.tex: removed the reference to the capstone project; ch24.tex (the capstone chapter, not included in fe.tex)
  deleted; references.tex: removed Bouman & Jacobsen (2002), Gelman & Loken (2014) and Simonsohn, Simmons & Nelson
  (2020), which were cited only in ch24.tex.
- ch01.tex: rewrote the garbled deflated-Sharpe-ratio sentence in Lab 1, Part 3.
- ch05.tex and ch05-infographic.tex: "a few thousand" rules changed to "about 1,800" (the code tests 1,764).
- ch09.tex and ch09-infographic.tex: removed the turnover figures that came from a simulated run (74% against 3%).
- ch19.tex: noted that the rebuilt option strategies start in 1990, so October 1987 appears only in Cboe's histories.
- ch23.tex and datasources.tex: Lab 23's bars now come from Yahoo Finance through yfinance instead of Stooq
  (Stooq stays for Chapter 5); the lab section names the repository folder and the fine-tuning notebook and cites
  Lab Figures 23.4 and 23.5.
- ch22.tex: Part D is retrained yearly, not monthly; Part B uses a shallow random-feature network; the robustness
  check with large-stock factors (not in the code) replaced by the 120-month window that the code runs.
- Lab figures that the code produces but the book never cited are now cited in Labs 3, 4, 5 (5.4-5.5), 6, 12 (12.1),
  14 (14.3-14.5), 16 and 20.

# Changes: replacing the duplicated multiple-testing labs (December 2026)

Six lab parts across five labs each simulated luck from multiple testing. One simulation is kept (Lab 1, Part B);
the others now test a different, real-data question that stays with the chapter's claim and papers. All lab tests
pass and every changed notebook runs on simulated data. Real data were not downloaded (no network in the build
environment), so confirm the new loaders on the live files at first run.

| Lab | Before | After | Papers |
|---|---|---|---|
| 1, Part C | Best t rises with the number of strategies tried | Deflated Sharpe ratio of the best backtest and probability of backtest overfitting (CSCV) for the 1,000 strategies | Bailey & Lopez de Prado (2014); Bailey, Borwein, Lopez de Prado & Zhu (2017) |
| 3, Part B | 1,000 simulated zero-premium factors | Real factor zoo: spanning regressions of eight French-library factors, GRS of CAPM/FF3/FF5/FF5+Mom, maximum Sharpe ratio, full sample and from 2015 | Fama & French (2015); Barillas & Shanken (2018) |
| 6, Part E | Reality Check on simulated trading rules | The dog that did not bark: annual regressions of returns, dividend growth and dp on dp, the present-value identity, null simulation and Stambaugh bias | Cochrane (2008); Stambaugh (1999) |
| 16, Part E | Simulated literature with publication selection | Post-publication decay in the U.S. against other markets, JKP factor data | Jacobs & Muller (2020) |
| 24, Part B | Bonferroni threshold against number of tests | Power of the replication sample for the full and half effect | McLean & Pontiff (2016) |
| 24, Part C | Pure-noise signal in 36 specifications; size effect curve | Halloween-effect specification curve on real data with the within-year shuffle test of the whole curve | Bouman & Jacobsen (2002); Simonsohn, Simmons & Nelson (2020) |
| 24, capstone demo | Momentum (repeated Labs 4 and 14) | Halloween effect, 1970-1998 replication, post-2003 extension | Bouman & Jacobsen (2002) |
| 15, Part A | SML slope by a simple line fit, although the text cites Fama-MacBeth | Fama-MacBeth price of beta and zero-beta rate with Shanken t-statistics | Fama & MacBeth (1973); Shanken (1992) |

## Files changed

Labs: lab01.py, lab03.py, lab06.py, lab15.py, lab16.py, lab24.py, lab24_capstone.py, their tests, READMEs
(including README_planning.md) and walkthrough notebooks; fintest/multiple.py added to Lab 1; fintest/data.py
(Lab 3: FF5, ST and LT reversal files); fintest/predictors.py (Lab 6: price and dividend levels);
fintest/anomalies.py (Lab 16: JKP reader, publication years, U.S./international regression);
fintest/design.py (Lab 24: specification-curve shuffle test replaces the noise experiment);
fintest/search.py removed from Lab 6 (no longer used there).

Book: chapters ch01, ch03, ch06, ch15, ch16, ch24 (lab sections, plus chapter 24's forking-paths text and the
introductions of chapters 3, 6 and 24), infographics for chapters 1, 3, 6 and 16, key terms in chapters 1 and 3,
datasources.tex (new data, corrected Federal Reserve yield-curve URL), references.tex (Bailey et al. 2017,
Barillas & Shanken 2018, Bouman & Jacobsen 2002, Gelman & Loken 2014, Gibbons, Ross & Shanken 1989,
Jacobs & Muller 2020, Shanken 1992, Simonsohn, Simmons & Nelson 2020).

## Things to check

- Lab 16 Part E uses a starter list of 26 JKP factor names and publication years (fintest/anomalies.py,
  JKP_PUB_YEARS). Check the names against the JKP documentation for the version you download.
- The book compiles (fe.tex, and all 24 chapters in a test build). One undefined reference predates these changes:
  eq:se-vol in chapter 1.

# Page reduction (December 2026)

A full build of all 24 chapters with infographics went from 537 to 511 pages (about 5% shorter; a 500-page
build would come to about 475). Nothing was done to the type size or margins.

1. Part pages. `\part` no longer makes its own page (common/glory-style.tex). The part number and title now
   appear in gold above the first chapter tag of each part, and the table of contents still lists each part.
   Thumb tabs are unchanged. Saves 9 pages.
2. Key-terms boxes cut from 436 to 250 terms: basic words and terms repeated from earlier chapters removed;
   chapters with 11 or fewer terms left as they were. Chapter 1 went from 51 to 15 and Chapter 20 from 53 to 16.
3. Overlaps removed.
   - Section 6.7 (Reality Check) is now one paragraph that points to the Chapter 5 subsection "Rule universes and the SPA test", where the
     test is explained.
   - Lab 4 Parts D (time-series momentum) and E (costs) removed from the chapter, the infographic, lab04.py,
     its tests, README and notebook; Labs 5 and 14 cover them.
   - Lab 18 no longer measures the implied-minus-realized variance gap; the chapter and code point to Lab 19.
   - Lab 23 already cites Chapter 8's VaR tests, so it needed no change.
4. Chapter 20 went from 38 to 33 pages: the duplicate lab paragraph, the archery, boosting and gradient-descent
   figures, the logistic-regression subsection (now one paragraph) and the applications table were removed, and
   the portfolio-sort paragraph shortened. The preface went from 11 to 6 pages: the "Foundations sections by
   chapter" table was removed (the Further Reading list covers it) and the five criteria became one paragraph.
