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

# Chapter 3 overlap with Chapters 15 and 16 (December 2026)

- The flat security market line is now one paragraph in Chapter 3 that points to Chapter 15; the four-consequence
  list and Figure 3.x (fig:04-sml) were removed, since Chapter 15 covers them with its own figure.
- The factor-zoo subsection is one paragraph that points to the lab (which factors add anything) and to Chapter 16
  (how many published predictors are real); its factor table was removed (Chapter 16 has one).
- "The Factor Zoo and the Multiple-Testing Problem" and "Economical magnitude" were removed; the Harvey-Liu-Zhu
  t > 3 point is one sentence in "Statistical significance versus economic significance", pointing to Chapter 16.
- Chapter 3 went from 27 to 22 pages; the full build is now 507 pages.

# Chapter 3 body and lab aligned (December 2026)

- New paragraphs in Section 3.2.3 (five-factor model), "Testing whether a factor is redundant": the spanning
  regression (Equation eq:04-spanning) and the Barillas-Shanken maximum Sharpe ratio (eq:04-maxsr), so the lab's
  Part B now applies tools the chapter has taught.
- The lab is now "Lab 3: Multifactor Models and Redundant Factors"; Part B is "Which factors are redundant?" and
  refers to the two equations. Same renaming in lab03.py, README and notebook; the infographic and the chapter
  introduction now describe redundant factors instead of the factor zoo, which lives in Chapter 16.

# Infographics checked against their chapters (December 2026)

Each infographic's question, evidence rows, key numbers and lab panel were compared with its chapter.
- Chapter 3: the chapter's question sentence still asked "how high a bar must a new factor clear"; it now matches
  the infographic ("which of the published factors still add anything once the others are known").
- Chapter 18: lab panel B no longer mentions the implied-minus-realized variance gap (moved to Lab 19).
- Chapter 10: key number "19%, the 60/40 portfolio's deepest fall" is not in the chapter; replaced by
  "40 years since inflation was last as high as in 2022", which the chapter states.
- Chapter 19: "0.5-0.7" beta corrected to the chapter's "0.5-0.8"; "over 61% of option volume in same-day
  options, May 2025" is not in the chapter, replaced by the chapter's PUT-index volatility (9.3% against 13.9%).
- Evidence rows differ from the chapter tables only by shortened wording; lab panels match the lab parts in all
  23 chapters.
