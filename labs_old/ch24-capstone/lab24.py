"""Lab 24: From Claim to Study - Pre-registration and Power.

Chapter 24 of *Financial Engineering and the Evidence: Active Learning by Verifying Famous Claims*.

WHAT THE LAB DOES
  Part A  Power for return claims: years of data needed to detect a Sharpe
          ratio at t = 2 and t = 3, analytically and by simulation with fat
          tails and autocorrelation.
  Part B  Power for predictability claims and for the replication itself:
          observations needed to detect a given R-squared, and the chance
          that the years since publication detect the published effect, or
          half of it (McLean and Pontiff 2016).
  Part C  Forking paths: a specification curve for the Halloween effect
          (Bouman and Jacobsen 2002) over 36 reasonable research choices, and
          a test of the whole curve that shuffles months within each year
          (Simonsohn, Simmons and Nelson 2020).
  Part D  Bayesianized p-values: how likely the null still is after a given
          t-statistic, for different prior odds (Harvey 2017).
  Part E  A pre-registration document for a claim of your choice, with the
          power analysis filled in and a SHA-256 hash to freeze it.

DATA (free)
  Kenneth R. French Data Library: Fama/French 3 Factors, monthly (Part C).
  Everything else is computed or simulated.

USAGE
  python lab24.py
  python lab24.py --claim-file my_claim.json      # your own pre-registration fields
  python lab24.py --source sim
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from fintest import plots
from fintest.data import DataUnavailable, load_french_factors
from fintest.design import (min_bayes_factor, months_for_r2, posterior_null, power_for_sharpe, preregistration,
                            simulated_power, specification_null, years_for_sharpe)
from fintest.stats import ols_newey_west

ROOT = Path(__file__).resolve().parent
SHARPES = (0.2, 0.3, 0.4, 0.5, 0.75, 1.0)

PUBLISHED = "2003-01"  # Bouman and Jacobsen (2002) appeared in the December 2002 American Economic Review

EXAMPLE_CLAIM = {
    "title": "Stocks earn more from November to April than from May to October (the Halloween effect)",
    "claim": "The U.S. stock market's average monthly excess return is higher from November to April than from May "
             "to October ('Sell in May and go away').",
    "hypotheses": "H0: the mean monthly market excess return in November-April is no higher than in May-October. "
                  "H1: it is higher.",
    "data": "Kenneth R. French Data Library, Fama/French 3 Factors, monthly Mkt-RF and RF, downloaded on the date "
            "above.",
    "sample": "July 1926 to the latest month available; the primary sample is the post-publication period from "
              "January 2003 (Bouman and Jacobsen 2002). No observations dropped.",
    "primary": "Regression of the monthly market excess return on a November-April indicator, one-sided test of a "
               "positive slope, Newey-West standard errors with 6 lags, significance at t > 1.96, post-2003 sample.",
    "secondary": "All 36 combinations of sample start (1926, 1963, 2003), window (November-April, October-March, "
                 "December-May), January (included, excluded) and extreme months (kept, winsorized at the 1st and 99th "
                 "percentiles) are reported as a "
                 "specification curve, with the within-year shuffle test of the whole curve.",
    "power": "{power}",
    "decision": "Support: post-2003 t > 1.96. Failure: post-2003 point estimate at or below zero. Inconclusive: "
                "anything else, reported as such.",
    "reporting": "All 36 specifications, the full-sample and post-2003 results, and the power analysis, whatever "
                 "the outcome.",
}

WINDOWS = {"Nov-Apr": (11, 12, 1, 2, 3, 4), "Oct-Mar": (10, 11, 12, 1, 2, 3), "Dec-May": (12, 1, 2, 3, 4, 5)}
GRID = {"start": ["1926-07", "1963-07", PUBLISHED], "window": list(WINDOWS), "january": ["included", "excluded"],
        "outliers": ["kept", "winsorized"]}


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------


def part_a(sim_check: bool = True) -> pd.DataFrame:
    rows = []
    for s in SHARPES:
        r = {"sharpe": s, "years_t2": years_for_sharpe(s, 1.96), "years_t3": years_for_sharpe(s, 3.0),
             "power_20y_t2": power_for_sharpe(s, 20, 1.96), "power_50y_t2": power_for_sharpe(s, 50, 1.96)}
        if sim_check:
            y = r["years_t2"]
            r["sim_power_at_years_t2_normal"] = simulated_power(s, y, df=np.inf, n_sims=2000)
            r["sim_power_fat_tails_autocorr"] = simulated_power(s, y, df=4, rho=0.15, n_sims=2000)
        rows.append(r)
    return pd.DataFrame(rows)


def part_b(expected_sharpe: float, post_years: float) -> dict:
    """Sample sizes for predictability claims, and the power of a replication's post-publication sample."""
    r2 = pd.DataFrame([{"r2": x, "months_t2": months_for_r2(x, 1.96), "months_t3": months_for_r2(x, 3.0)}
                       for x in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)])
    rows = []
    for s in SHARPES:
        rows.append({"published_sharpe": s, "power_full_effect": power_for_sharpe(s, post_years),
                     "power_half_effect": power_for_sharpe(s / 2, post_years),
                     "years_needed_half_effect": years_for_sharpe(s / 2)})
    return {"r2": r2, "replication": pd.DataFrame(rows), "post_years": post_years, "expected_sharpe": expected_sharpe}


def halloween_builder(data: pd.DataFrame):
    """Return the function specification_grid calls: the winter-minus-summer gap in monthly market returns."""

    def f(start, window, january, outliers):
        d = data.loc[pd.Period(start, "M"):]
        y = d["Mkt-RF"]
        if outliers == "winsorized":  # clip the most extreme 1% of months at each end, such as October 1987
            y = y.clip(y.quantile(0.01), y.quantile(0.99))
        m = d.index.month
        keep = m != 1 if january == "excluded" else np.ones(len(d), dtype=bool)
        winter = np.isin(m, WINDOWS[window]).astype(float)
        r = ols_newey_west(y.to_numpy()[keep], winter[keep], lags=6)
        return {"estimate": float(r["coef"][1, 0]), "t": float(r["t"][1, 0]), "months": int(keep.sum())}

    return f


def simulated_factors(seed: int = 0) -> pd.DataFrame:
    """Fake monthly Mkt-RF and RF with a winter premium of 0.8% a month. Testing only."""
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1926-07", periods=1188, freq="M")
    winter = np.isin(idx.month, WINDOWS["Nov-Apr"])
    mkt = 0.003 + 0.008 * winter + 0.05 * rng.standard_t(5, len(idx)) / np.sqrt(5 / 3)
    return pd.DataFrame({"Mkt-RF": mkt, "RF": 0.003}, index=idx)


def part_c(args) -> dict:
    if args.source == "sim":
        data = simulated_factors(args.sim_seed)
    else:
        try:
            data = load_french_factors("ff3_monthly", path=args.factors_file)[["Mkt-RF", "RF"]].dropna()
        except DataUnavailable as e:
            print(f"Market factor not loaded ({str(e).splitlines()[0]}); specification curve skipped")
            return {"spec": None, "null": None}
    null = specification_null(halloween_builder, GRID, data, n_perm=args.n_perm, seed=args.sim_seed)
    return {"spec": null["real"], "null": null}


def part_d() -> pd.DataFrame:
    rows = []
    for t in (1.96, 2.5, 3.0, 3.5, 4.0):
        r = {"t": t, "p_two_sided": 2 * (1 - 0.5 * (1 + math.erf(t / math.sqrt(2)))), "min_bayes_factor": min_bayes_factor(t)}
        for odds, lab in ((1, "even_odds"), (4, "odds_4_to_1_against"), (9, "odds_9_to_1_against"),
                          (99, "odds_99_to_1_against")):
            r[f"p_null_{lab}"] = posterior_null(t, odds)
        rows.append(r)
    return pd.DataFrame(rows)


def part_e(args, a: pd.DataFrame, spec) -> str:
    fields = dict(EXAMPLE_CLAIM)
    if args.claim_file:
        fields.update(json.loads(Path(args.claim_file).read_text()))
    s = args.expected_sharpe
    y = args.post_years
    power = (f"Expected annualized Sharpe ratio of the effect: {s:.2f} (set before seeing the data). Years needed for "
             f"80% power at t = 1.96: {years_for_sharpe(s):.0f}; at t = 3.0: {years_for_sharpe(s, 3.0):.0f}. "
             f"Power with the {y:.0f} post-publication years at t = 1.96: {power_for_sharpe(s, y):.0%} for the full "
             f"effect and {power_for_sharpe(s / 2, y):.0%} if half of it remains.")
    if "{power}" in fields.get("power", "{power}"):
        fields["power"] = power
    return preregistration(fields)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _sub(sim, text):
    return text + ("  ·  SIMULATED DATA: tests the code only" if sim else "")


def fig_power(a, out, sim):
    fig, ax, plt = plots.new_figure(9.0, 4.4)
    s = np.linspace(0.15, 1.2, 100)
    ax.plot(s, [years_for_sharpe(x, 1.96) for x in s], color=plots.BLUE, linewidth=1.8, label="t = 1.96, 80% power")
    ax.plot(s, [years_for_sharpe(x, 3.0) for x in s], color=plots.RED, linewidth=1.8, label="t = 3.0, 80% power")
    for y, lab in ((100, "US stock data since 1926"), (40, "Typical post-publication sample")):
        ax.axhline(y, color=plots.INK_3, linewidth=0.8, linestyle="--")
        ax.text(1.18, y * 1.08, lab, ha="right", fontsize=8, color=plots.INK_2)
    ax.set_yscale("log")
    ax.set_xlabel("True annualized Sharpe ratio of the effect")
    ax.set_ylabel("Years of monthly data needed (log scale)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    plots.titles(fig, "Lab Figure 24.1  How long a sample does a claim need?",
                 "Normal returns, no autocorrelation; the table checks the effect of fat tails and autocorrelation by simulation")
    plots.finish(fig, out / "fig24_1_power.png")
    plt.close(fig)


def fig_replication(b, out, sim):
    fig, ax, plt = plots.new_figure(9.0, 4.2)
    years = np.linspace(1, 60, 120)
    s = b["expected_sharpe"]
    ax.plot(years, [power_for_sharpe(s, y) for y in years], color=plots.BLUE, linewidth=1.8,
            label=f"full effect (Sharpe {s:.2f})")
    ax.plot(years, [power_for_sharpe(s / 2, y) for y in years], color=plots.ORANGE, linewidth=1.8,
            label=f"half the effect (Sharpe {s / 2:.2f})")
    ax.axhline(0.8, color=plots.INK_3, linewidth=0.8, linestyle="--")
    ax.axvline(b["post_years"], color=plots.RED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(b["post_years"], 0.03, f" years since\n publication: {b['post_years']:.0f}", fontsize=8, color=plots.RED)
    plots.percent_axis(ax)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Years of post-publication data")
    ax.set_ylabel("Chance of t > 1.96")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    plots.titles(fig, "Lab Figure 24.2  Can the replication sample find the effect?",
                 "Power of a one-sided test at t = 1.96; McLean and Pontiff (2016) found about half of the average "
                 "effect left after publication")
    plots.finish(fig, out / "fig24_2_replication_power.png")
    plt.close(fig)


def fig_spec(spec, out, sim):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.0), sharex=True, gridspec_kw={"height_ratios": [2, 1.4]})
    fig.patch.set_facecolor(plots.SURFACE)
    x = np.arange(len(spec))
    sig = spec["t"] > 1.96
    plots.style_axes(ax1)
    ax1.scatter(x[sig], 100 * spec["estimate"][sig], color=plots.BLUE, s=22, label="t > 1.96", zorder=3)
    ax1.scatter(x[~sig], 100 * spec["estimate"][~sig], color=plots.INK_3, s=22, label="not significant", zorder=3)
    ax1.axhline(0, color=plots.INK_3, linewidth=0.8)
    ax1.set_ylabel("Winter minus summer, % a month")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")
    plots.style_axes(ax2)
    rows = [("start", GRID["start"]), ("window", GRID["window"]), ("january", ["excluded"]), ("outliers", ["winsorized"])]
    labels, yy = [], 0
    for col, opts in rows:
        for o in opts:
            m = (spec[col] == o).to_numpy()
            ax2.scatter(x[m], np.full(m.sum(), yy), marker="|", s=60, color=plots.INK)
            labels.append(f"{col}: {o}")
            yy += 1
    ax2.set_yticks(range(len(labels)), labels, fontsize=7.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Specification, sorted by estimate")
    ax2.grid(False)
    plots.titles(fig, "Lab Figure 24.3  One claim, 36 reasonable ways to test it",
                 _sub(sim, "Halloween effect (November–April minus May–October market return) under every combination "
                           "of research choices"))
    plots.finish(fig, out / "fig24_3_spec_curve.png")
    plt.close(fig)


def fig_null(c, out, sim):
    fig, ax, plt = plots.new_figure(9.0, 4.2)
    n = c["null"]
    bins = np.arange(-0.5, n["n_specs"] + 1.5, 1)
    ax.hist(n["n_sig_null"], bins=bins, color=plots.INK_3, edgecolor=plots.SURFACE)
    ax.axvline(n["n_sig_real"], color=plots.RED, linewidth=1.8)
    ax.text(n["n_sig_real"], ax.get_ylim()[1] * 0.95, f" real data: {n['n_sig_real']}", fontsize=9, color=plots.RED,
            va="top")
    ax.set_xlabel(f"Specifications with t > 1.96, out of {n['n_specs']}")
    ax.set_ylabel("Number of shuffles")
    plots.titles(fig, "Lab Figure 24.4  Is the whole curve stronger than chance?",
                 _sub(sim, f"{n['n_perm']} shuffles of the months within each year · share at least as many significant: "
                           f"{n['p_n_sig']:.1%}; median estimate at least as large: {n['p_median']:.1%}"))
    plots.finish(fig, out / "fig24_4_spec_null.png")
    plt.close(fig)


def fig_bayes(d, out):
    fig, ax, plt = plots.new_figure(9.0, 4.2)
    cols = [c for c in d.columns if c.startswith("p_null_")]
    shades = [plots.GREEN, plots.BLUE, plots.VIOLET, plots.RED]
    for c, col in zip(cols, shades):
        ax.plot(d["t"], d[c], marker="o", color=col, linewidth=1.6,
                label=c.replace("p_null_", "").replace("_", " ").replace("odds", "prior odds"))
    plots.percent_axis(ax)
    ax.set_xlabel("t-statistic")
    ax.set_ylabel("Lowest probability the null is true")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    plots.titles(fig, "Lab Figure 24.5  What a t-statistic of 2 is worth",
                 "Minimum Bayes factor exp(−t²/2) combined with prior odds against a real effect (Harvey 2017)")
    plots.finish(fig, out / "fig24_5_bayes.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _md(df, fmt):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt[c](r[c]) if c in fmt else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _num(spec):
    return lambda v: "" if (v is None or (isinstance(v, float) and math.isnan(v))) else format(v, spec)


def write_report(out, a, b, c, d, prereg, sim):
    md = ["# Lab 24 results: From Claim to Study", ""]
    if sim:
        md += ["> **Simulated data** for the specification curve. These results test the code only.", ""]
    md += ["## Part A: Years of data needed to detect a Sharpe ratio", "",
           _md(a, {"sharpe": _num(".2f"), "years_t2": _num(".0f"), "years_t3": _num(".0f"), "power_20y_t2": _num(".0%"),
                   "power_50y_t2": _num(".0%"), "sim_power_at_years_t2_normal": _num(".0%"),
                   "sim_power_fat_tails_autocorr": _num(".0%")}), "",
           "The simulated columns re-check the analytic answer at the years it gives for t = 1.96: about 80% with normal "
           "returns. With fat tails and autocorrelation the naive t-test's rejection rate changes, which is why backtests "
           "need robust standard errors.", "", "![Lab Figure 24.1](fig24_1_power.png)", "",
           "## Part B: Predictability and the power of a replication", "",
           _md(b["r2"], {"r2": _num(".1%"), "months_t2": _num(",.0f"), "months_t3": _num(",.0f")}), "",
           f"**Power of the replication sample**: {b['post_years']:.0f} years since publication, one-sided test at "
           "t = 1.96. McLean and Pontiff (2016) found that published predictors kept about half of their return "
           "after publication, so the half-effect column is the realistic one.", "",
           _md(b["replication"], {"published_sharpe": _num(".2f"), "power_full_effect": _num(".0%"),
                                  "power_half_effect": _num(".0%"), "years_needed_half_effect": _num(".0f")}), "",
           "![Lab Figure 24.2](fig24_2_replication_power.png)", "",
           "## Part C: Forking paths", ""]
    if c["spec"] is not None:
        sp, n = c["spec"], c["null"]
        md += [f"Halloween effect across {len(sp)} specifications: estimates from {sp['estimate'].min():+.2%} to "
               f"{sp['estimate'].max():+.2%} a month; {n['n_sig_real']} of {len(sp)} significant at t > 1.96.", "",
               _md(sp, {"estimate": _num("+.3%"), "t": _num("+.2f")}), "",
               "![Lab Figure 24.3](fig24_3_spec_curve.png)", "",
               f"**Test of the whole curve** (Simonsohn, Simmons and Nelson 2020): the months of each year were shuffled "
               f"{n['n_perm']} times, which removes any seasonal pattern, and all {len(sp)} specifications were re-run "
               f"each time. Share of shuffles with at least {n['n_sig_real']} significant specifications: "
               f"{n['p_n_sig']:.1%}; with a median estimate at least {n['median_real']:+.3%}: {n['p_median']:.1%}.", "",
               "![Lab Figure 24.4](fig24_4_spec_null.png)", ""]
    else:
        md += ["Skipped: the market factor could not be loaded.", ""]
    md += [
           "## Part D: Bayesianized p-values", "",
           _md(d, {k: _num(".3f") for k in d.columns if k != "t"} | {"t": _num(".2f")}), "",
           "![Lab Figure 24.5](fig24_5_bayes.png)", "", "## Part E: Pre-registration", "",
           "Written to `preregistration.md`. Publish it (or its hash) somewhere time-stamped before running the primary "
           "test.", "", "```", prereg, "```", ""]
    (out / "lab24_report.md").write_text("\n".join(md))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["french", "sim"], default="french")
    ap.add_argument("--factors-file", help="F-F_Research_Data_Factors_CSV.zip (monthly)")
    ap.add_argument("--claim-file", help="JSON with pre-registration fields to override the example")
    ap.add_argument("--expected-sharpe", type=float, default=0.3, help="expected Sharpe ratio for the power section")
    ap.add_argument("--n-perm", type=int, default=300, help="Part C: within-year shuffles for the curve's test")
    ap.add_argument("--post-years", type=float, default=float(date.today().year - int(PUBLISHED[:4])),
                    help="Part B: years of post-publication data for the replication")
    ap.add_argument("--sim-seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "report"))
    return ap.parse_args(argv)


def run(args) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = args.source == "sim"
    a = part_a()
    b = part_b(args.expected_sharpe, args.post_years)
    c = part_c(args)
    d = part_d()
    prereg = part_e(args, a, c["spec"])
    (out / "preregistration.md").write_text(prereg)
    fig_power(a, out, sim)
    fig_replication(b, out, sim)
    if c["spec"] is not None:
        fig_spec(c["spec"], out, sim)
        c["spec"].to_csv(out / "table_spec_curve.csv", index=False)
    if c["null"] is not None:
        fig_null(c, out, sim)
    fig_bayes(d, out)
    a.to_csv(out / "table_power.csv", index=False)
    d.to_csv(out / "table_bayes.csv", index=False)
    write_report(out, a, b, c, d, prereg, sim)
    summary = {"simulated": sim, "power": a.to_dict(orient="records"),
               "replication_power": b["replication"].to_dict(orient="records"), "post_years": b["post_years"],
               "spec_significant": None if c["spec"] is None else c["null"]["n_sig_real"],
               "spec_null_p_n_sig": None if c["null"] is None else c["null"]["p_n_sig"],
               "spec_null_p_median": None if c["null"] is None else c["null"]["p_median"],
               "spec_n": None if c["spec"] is None else len(c["spec"])}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(a[["sharpe", "years_t2", "years_t3"]].round(1).to_string(index=False))
    if c["null"] is not None:
        n = c["null"]
        print(f"Halloween: {n['n_sig_real']} of {n['n_specs']} specifications significant; shuffle p = {n['p_n_sig']:.3f}")
    print(f"Report: {out / 'lab24_report.md'}")
    return summary


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
