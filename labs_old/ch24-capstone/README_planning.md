# Lab 24: From Claim to Study — Pre-registration and Power

Companion lab for **Chapter 24** of *Financial Engineering and the Evidence: Active Learning by Verifying Famous Claims*.

This chapter is about designing a study, not testing a claim. The lab gives you the tools to plan one: how much data a claim needs, whether the years since publication are enough to find the effect again, how much the answer depends on research choices, and a pre-registration document that fixes the plan before you see the data. The worked claim is the Halloween effect of Bouman and Jacobsen (2002), which no other lab tests.

## Quick start

```bash
pip install -r requirements.txt
python lab24.py                                   # downloads the monthly Fama/French 3 Factors for Part C
python lab24.py --claim-file my_claim.json --expected-sharpe 0.4
```

The run takes under a minute. It writes `report/lab24_report.md`, five figures and `report/preregistration.md`.

If the download is blocked, save `F-F_Research_Data_Factors_CSV.zip` from the [French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) in `data/` and pass `--factors-file`. The lab uses the monthly `Mkt-RF` column.

Or open `lab24_walkthrough.ipynb`, which runs the same steps with a prediction prompt before each one.

### Your own pre-registration

Write a JSON file with any of these fields and pass it with `--claim-file`; fields you leave out keep the Halloween-effect example:

```json
{
  "title": "...", "authors": "...", "claim": "...", "hypotheses": "...", "data": "...", "sample": "...",
  "primary": "...", "secondary": "...", "power": "{power}", "decision": "...", "reporting": "..."
}
```

Leave `"power": "{power}"` to have the lab fill in the power analysis for `--expected-sharpe`. The document ends with a SHA-256 hash of its text; `fintest.design.verify_preregistration` checks that nothing was changed. Commit the file to a public repository, or post it on the Open Science Framework, **before** running the primary test, so the time stamp is independent of you.

### Testing the code without real data

```bash
python lab24.py --source sim
```

Only Part C uses data; with `--source sim` it uses a simulated market with a winter premium of 0.8% a month built in.

## What the lab does

| Part | Question | Method | Output |
|---|---|---|---|
| A. Power for returns | How many years are needed to detect a Sharpe ratio? | t ≈ SR × √years; 80% power at t = 1.96 and 3.0; simulation check with Student-t(4) shocks and AR(1) = 0.15 | Lab Figure 24.1 |
| B. Predictability and replication power | How many observations for an R²? Can the years since publication find the effect, or half of it? | T ≈ (z_α + z_β)²(1 − R²)/R²; power of a one-sided test at t = 1.96 for the full published Sharpe ratio and for half of it, the share McLean and Pontiff (2016) found left after publication (`--post-years`, default: years since 2003) | Lab Figure 24.2 |
| C. Forking paths | How much do research choices matter, and is the whole curve stronger than chance? | Halloween effect (Bouman and Jacobsen 2002) under 36 combinations of start date (1926, 1963, 2003), winter window (Nov–Apr, Oct–Mar, Dec–May), January treatment and outlier treatment; the whole curve tested by shuffling months within each year 300 times (Simonsohn, Simmons and Nelson 2020) | Lab Figures 24.3–24.4 |
| D. Bayesianized p-values | How likely is the null after a given t? | Minimum Bayes factor exp(−t²/2) with prior odds from 1:1 to 99:1 against (Harvey 2017) | Lab Figure 24.5 |
| E. Pre-registration | What exactly will be tested? | A 10-section template filled in and hashed | `preregistration.md` |

## Verification status

| Part | Status |
|---|---|
| Power formulas | Tested against closed form and simulation |
| R² sample size, replication power | Tested |
| Bayesianized p-values | Tested against Harvey's (2017) example (p = 0.05, odds 4:1 → about 37%) |
| Specification grid and shuffle test | Tested: a built-in seasonal effect is detected and the shuffles remove it; with no seasonal effect the real curve looks like the shuffles |
| Pre-registration hash | Tested: detects a one-word change |
| Full lab and notebook | Run end to end with a simulated market |
| Real data | Not run from the build environment (network blocked) |

Run the tests with `python tests/test_lab24.py`.

## Exercises

1. A colleague's strategy has a backtested Sharpe ratio of 0.6 over 12 years. What is the power of that test if the true Sharpe ratio is 0.3?
2. Add a fifth choice to the specification grid in Part C (for example, dropping the 1930s). How does the share of significant specifications change?
3. Which single research choice moves the estimate most? Compare the post-2003 specifications with the others.
4. Write a pre-registration for the claim you plan to replicate in Chapter 24, including the power analysis.
5. For the Halloween effect after 2003, what is the lowest probability that the null is true under prior odds of 4:1 against?

## Data citation

Kenneth R. French Data Library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html (Fama/French 3 Factors, monthly).

Bouman, S., and Jacobsen, B. (2002). The Halloween indicator, "Sell in May and go away": Another puzzle. *American Economic Review*, 92(5), 1618–1635.
