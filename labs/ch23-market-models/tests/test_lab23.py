"""Tests for Lab 23. Run with:  python tests/test_lab23.py   (or: pytest tests/)

Runs offline: the Garman-Klass and Parkinson estimators match the chapter's worked example, the GARCH and HAR
forecasts and the Kronos calibration use only past data, GARCH beats HAR on data simulated from a GARCH model,
the Giacomini-White and Diebold-Mariano tests behave under the null and the alternative, the VaR has the right
breach rate on simulated data, local bar files are read, the fine-tuned forecast file is read, and the full lab runs
on simulated data. The foundation-model adapters (Kronos, TimesFM, Chronos-Bolt) and the fine-tuning notebook are
not tested here, because their packages and a GPU are not available in the build environment.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lab23  # noqa: E402
from fintest.mdfm import (dm_test, garch_forecasts, garman_klass, giacomini_white, har_forecasts,  # noqa: E402
                          load_bars, panel_from_bars, parkinson, qlike, simulated_bars, stylized_facts, var_fhs)


def test_range_estimators_match_worked_example():
    # Chapter 23: open 100, high 103, low 98, close 101
    assert abs(parkinson(103, 98) - 0.00089) < 0.00001
    assert abs(garman_klass(100, 103, 98, 101) - 0.00120) < 0.00001


def test_garman_klass_is_floored():
    # a tiny range with a large open-to-close move would give a negative estimate
    assert garman_klass(100, 101.0001, 100, 101) > 0


def _panel(seed=0, n_days=2500, n_assets=3):
    return panel_from_bars(simulated_bars(n_assets=n_assets, n_days=n_days, seed=seed))


def test_classical_forecasts_use_only_the_past():
    p = _panel()
    a = p["ret"].columns[0]
    r, v = p["ret"][a].dropna(), p["proxy"][a]
    first = 1500
    g1, h1 = garch_forecasts(r, v.reindex(r.index), first), har_forecasts(v, first)
    r2, v2 = r.copy(), v.copy()
    cut = r.index[1800]
    r2[r2.index > cut] *= 3
    v2[v2.index > cut] *= 9
    g2, h2 = garch_forecasts(r2, v2.reindex(r2.index), first), har_forecasts(v2, first)
    upto = r.index[1800]                       # forecasts for days up to `cut` were made by the close before it
    assert np.allclose(g1[:upto].dropna(), g2[:upto].dropna())
    assert np.allclose(h1[:upto].dropna(), h2[:upto].dropna())


def test_garch_beats_har_on_garch_data():
    p = _panel(seed=1, n_days=3000, n_assets=4)
    f = lab23.classical_forecasts(p, str(p["ret"].index[1500].date()))
    mask = lab23.common_mask(f, p["proxy"], list(f))
    t = lab23.loss_table(f, p["proxy"], mask).set_index("model")
    assert t.loc["GARCH(1,1)", "qlike_minus_bench"] < 0


def test_dm_and_gw_tests():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(3000), rng.standard_normal(3000)
    assert abs(dm_test(a, b)["t"]) < 3.5
    assert giacomini_white(a, b)["p"] > 0.001
    worse = b + 0.2
    assert dm_test(worse, b)["t"] > 3
    assert giacomini_white(worse, b)["p"] < 0.01


def test_var_breach_rate_on_simulated_data():
    p = _panel(seed=2, n_days=4000, n_assets=1)
    a = p["ret"].columns[0]
    f = lab23.classical_forecasts(p, str(p["ret"].index[1500].date()))["GARCH(1,1)"][a]
    v = var_fhs(p["ret"][a], f, alpha=0.01)
    ok = v.notna()
    rate = float((p["ret"][a][ok] < -v[ok]).mean())
    assert 0.003 < rate < 0.025


def test_stylized_facts_of_garch_paths():
    p = _panel(seed=3, n_days=4000, n_assets=1)
    s = stylized_facts(p["ret"].iloc[:, 0].dropna().to_numpy())
    assert s["excess_kurtosis"] > 0.5 and s["acf_abs_1_20"] > 0.02 and abs(s["acf_r1"]) < 0.1


def test_qlike_accepts_zero_proxy():
    assert np.isfinite(qlike(0.0, 0.0001))


def test_local_bar_files_are_read():
    bars = simulated_bars(n_assets=2, n_days=300, seed=4)
    with tempfile.TemporaryDirectory() as tmp:
        for t, b in bars.items():
            b.rename(columns=str.capitalize).rename_axis("Date").to_csv(Path(tmp) / f"{t}.csv")
        got, notes = load_bars(list(bars), bars_dir=tmp, cache_dir=Path(tmp) / "cache")
    assert not notes and set(got) == set(bars)
    t = list(bars)[0]
    assert np.allclose(got[t]["close"].to_numpy(), bars[t]["close"].to_numpy())


def test_finetuned_file_is_read_and_converted():
    p = _panel(seed=5, n_days=1500, n_assets=2)
    d = p["proxy"].index
    rows = [(d[i].date().isoformat(), a, "lora", 64, float(np.log(p["proxy"][a].iloc[i - 1])))
            for a in p["proxy"].columns for i in range(1000, 1500)]
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "ft.csv"
        pd.DataFrame(rows, columns=["date", "asset", "method", "context", "log_forecast"]).to_csv(f, index=False)
        ft = lab23.read_finetuned(f)
    v = lab23.finetuned_variance(ft, p, "lora", 64)
    assert v.notna().sum().sum() == len(rows) and (v.dropna() > 0).all().all()


def test_full_lab_on_simulated_data():
    with tempfile.TemporaryDirectory() as tmp:
        summary = lab23.main(["--source", "sim", "--models", "standin", "--finetuned", "standin", "--sim-days", "3000",
                              "--eval-start", "2013-01-01", "--paths", "5", "--out", tmp])
        out = Path(tmp)
        assert (out / "lab23_report.md").exists()
        for f in ("fig23_1_qlike.png", "fig23_2_cumulative.png", "fig23_3_var.png", "fig23_4_paths.png",
                  "fig23_5_choices.png"):
            assert (out / f).exists(), f
        saved = json.loads((out / "summary.json").read_text())
    assert summary["simulated"] and saved["simulated"]
    models = {r["model"] for r in summary["variance"]}
    assert {"GARCH(1,1)", "HAR", "Stand-in (not a foundation model)", "Bar stand-in (not Kronos)"} <= models
    assert summary["finetuned"] is not None
    rates = [r["breach_rate"] for r in summary["var_backtest"]]
    assert all(0.002 < x < 0.03 for x in rates)


def test_local_bars_run_and_fallback_mode():
    bars = simulated_bars(n_assets=4, n_days=1800, seed=6)
    with tempfile.TemporaryDirectory() as tmp:
        for t, b in bars.items():
            b.rename_axis("date").to_csv(Path(tmp) / f"{t}.csv")
        s = lab23.main(["--source", "yf", "--bars-dir", tmp, "--tickers", *bars, "--no-vix", "--start", "2006-01-01",
                        "--eval-start", "2011-01-01", "--paths", "3", "--out", str(Path(tmp) / "out")])
        assert s["mode"] == "yf" and not s["simulated"]
        # fallback: daily returns only (the French files are replaced by simulated returns here)
        ret = pd.DataFrame({t: b["close"].pct_change() for t, b in bars.items()}).dropna()
        orig = lab23._french_returns
        lab23._french_returns = lambda files: ret
        try:
            s2 = lab23.main(["--source", "french", "--no-vix", "--start", "2006-01-01", "--eval-start", "2011-01-01",
                             "--kronos-dir", tmp, "--paths", "3", "--out", str(Path(tmp) / "out2")])
        finally:
            lab23._french_returns = orig
    assert s2["mode"] == "french"
    assert any("left out" in n for n in s2["notes"])          # Kronos needs bars
    assert {r["model"] for r in s2["variance"]} == {"GARCH(1,1)", "HAR"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
