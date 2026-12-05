"""Tests for Lab 24. Run with:  python tests/test_lab24.py   (or: pytest tests/)

Runs offline: the analytic power formulas against simulation, the R-squared sample size, multiple-testing
thresholds, Bayesianized p-values against Harvey's example, the specification grid, the specification-curve shuffle test and the replication power, the pre-registration hash, and the full lab on simulated data.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fintest.design import (months_for_r2, multiple_testing_threshold,  # noqa: E402
                            posterior_null, power_for_sharpe, preregistration, simulated_power, specification_grid,
                            specification_null, verify_preregistration, years_for_sharpe)


def test_power_formulas():
    y = years_for_sharpe(0.5)
    assert abs(y - ((1.96 + 0.8416) / 0.5) ** 2) < 0.01
    assert abs(power_for_sharpe(0.5, y) - 0.8) < 1e-3
    assert abs(simulated_power(0.5, y, df=np.inf, n_sims=4000) - 0.8) < 0.03


def test_r2_and_multiple_testing():
    assert 3000 < months_for_r2(0.0025) < 3200        # (2.80)^2 x 0.9975 / 0.0025
    assert abs(multiple_testing_threshold(1) - 1.96) < 0.01
    assert multiple_testing_threshold(300) > 3.4


def test_bayesianized_p():
    # Harvey (2017): p = 0.05 with prior odds 4:1 against gives about a 37% chance the null is true
    assert abs(posterior_null(1.96, 4) - 0.37) < 0.02


def test_specification_grid():
    f = lambda a, b: {"estimate": a * b, "t": a + b}  # noqa: E731
    g = specification_grid(f, {"a": [1, 2], "b": [3, 4, 5]})
    assert len(g) == 6 and list(g["estimate"]) == sorted(g["estimate"])


def test_specification_null():
    """The within-year shuffle keeps each year's months and removes a true seasonal effect."""
    import lab24

    data = lab24.simulated_factors(seed=3)
    n = specification_null(lab24.halloween_builder, lab24.GRID, data, n_perm=30, seed=1)
    assert n["n_specs"] == 36 and n["n_sig_real"] >= 10
    assert n["p_n_sig"] < 0.1 and np.median(n["n_sig_null"]) < 6
    # With no seasonal effect, the real curve should look like the shuffles.
    flat = data.copy()
    flat["Mkt-RF"] = 0.005 + 0.05 * np.random.default_rng(4).standard_normal(len(flat))
    n0 = specification_null(lab24.halloween_builder, lab24.GRID, flat, n_perm=30, seed=2)
    assert n0["p_median"] > 0.02


def test_replication_power():
    import lab24

    b = lab24.part_b(0.4, 20)["replication"].set_index("published_sharpe")
    assert abs(b.loc[0.4, "power_full_effect"] - power_for_sharpe(0.4, 20)) < 1e-12
    assert (b["power_half_effect"] < b["power_full_effect"]).all()


def test_preregistration_hash():
    fields = {k: "x" for k in ("title", "claim", "hypotheses", "data", "sample", "primary", "secondary", "power",
                               "decision", "reporting")}
    text = preregistration(fields)
    assert verify_preregistration(text)
    assert not verify_preregistration(text.replace("## 5. Primary test\nx", "## 5. Primary test\ny"))


def test_full_lab_runs_on_simulated_data():
    import lab24

    with tempfile.TemporaryDirectory() as tmp:
        s = lab24.main(["--source", "sim", "--n-perm", "20", "--out", tmp])
        assert len(list(Path(tmp).glob("fig24_*.png"))) == 5
        assert verify_preregistration((Path(tmp) / "preregistration.md").read_text())
        assert s["spec_n"] == 36


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
