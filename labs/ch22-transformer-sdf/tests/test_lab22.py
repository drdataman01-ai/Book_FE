"""Tests for Lab 22. Run with:  python tests/test_lab22.py   (or: pytest tests/)

Runs offline: the characteristics use only past returns and are ranked into
[-0.5, 0.5], a larger ridge penalty shrinks the SDF weights, the walk-forward
SDF does not look ahead, turnover is zero for constant weights, the JKP reader
accepts the long format, and Parts A to C and E run end to end on simulated
data. Part D (the transformer) needs PyTorch and is not tested here.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lab22  # noqa: E402
from fintest.sdf import (characteristic_array, rank_standardize, read_jkp_factors, ridge_tangency,  # noqa: E402
                         turnover, walk_forward_sdf)


def _returns(T=200, N=20, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1990-01", periods=T, freq="M")
    return pd.DataFrame(0.005 + 0.03 * rng.standard_normal((T, N)), index=idx,
                        columns=[f"f{i:02d}" for i in range(N)])


def test_rank_standardize_range_and_missing():
    x = np.array([3.0, np.nan, 1.0, 2.0, 5.0])
    r = rank_standardize(x)
    assert r.min() == -0.5 and r.max() == 0.5
    assert r[1] == 0.0  # missing value set to the median rank


def test_characteristics_use_only_the_past():
    R = _returns()
    X = characteristic_array(R)
    t = 120
    R2 = R.copy()
    R2.iloc[t + 1:] = R2.iloc[t + 1:] * 5 + 0.1  # change every return after month t
    X2 = characteristic_array(R2)
    assert np.allclose(X[: t + 1], X2[: t + 1])
    assert not np.allclose(X[t + 1:], X2[t + 1:])


def test_ridge_penalty_shrinks_weights():
    rng = np.random.default_rng(1)
    F = 0.004 + 0.02 * rng.standard_normal((120, 8))
    small = ridge_tangency(F, 1e-6)
    large = ridge_tangency(F, 10.0)
    assert np.linalg.norm(large) < np.linalg.norm(small)


def test_walk_forward_sdf_does_not_look_ahead():
    rng = np.random.default_rng(2)
    F = 0.003 + 0.02 * rng.standard_normal((150, 5))
    a = walk_forward_sdf(F, window=60, cv=False)
    F2 = F.copy()
    F2[100:] += 0.5  # change only the managed returns from month 100 on
    b = walk_forward_sdf(F2, window=60, cv=False)
    # The return at t uses coefficients estimated on F[t-60 .. t-1] and the managed return F[t], so
    # everything before month 100 must be unchanged.
    assert np.allclose(a["ret"][60:100], b["ret"][60:100], equal_nan=True)
    assert np.allclose(a["theta"][60:100], b["theta"][60:100], equal_nan=True)


def test_turnover_is_zero_for_constant_weights():
    W = np.tile(np.array([0.2, -0.3, 0.5]), (6, 1))
    t = turnover(W)
    assert np.isnan(t[0]) and np.allclose(t[1:], 0.0)


def test_jkp_reader_long_format():
    rows = []
    for name in ("value", "momentum"):
        for w in ("ew", "vw_cap"):
            for m, d in enumerate(pd.date_range("2000-01-31", periods=3, freq="ME")):
                rows.append({"location": "usa", "name": name, "weighting": w, "date": d.strftime("%Y-%m-%d"),
                             "ret": 0.01 * (m + 1) + (0.1 if w == "vw_cap" else 0.0)})
    rows.append({"location": "gbr", "name": "value", "weighting": "ew", "date": "2000-01-31", "ret": 9.0})
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "jkp.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        wide = read_jkp_factors(p, weighting="vw_cap")
    assert list(wide.columns) == ["momentum", "value"]
    assert len(wide) == 3
    assert np.allclose(wide["value"].to_numpy(), [0.11, 0.12, 0.13])  # U.S. rows, chosen weighting only


def test_full_lab_on_simulated_data():
    with tempfile.TemporaryDirectory() as tmp:
        summary = lab22.main(["--source", "sim", "--no-transformer", "--out", tmp])
        out = Path(tmp)
        assert (out / "lab22_report.md").exists()
        for f in ("fig22_1_growth.png", "fig22_2_sharpe.png", "fig22_3_attention.png"):
            assert (out / f).exists()
        saved = json.loads((out / "summary.json").read_text())
    assert summary["simulated"] and saved["simulated"]
    models = {r["model"] for r in summary["scores"]}
    assert {"FF5 + momentum", "KNS shrinkage", "Linear attention"} <= models
    assert {r["variant"] for r in summary["robustness"]} >= {"Placebo: characteristics shuffled across factors",
                                                          "Linear attention, 120-month window"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
