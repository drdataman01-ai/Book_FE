"""Lab 23: Market-Data Foundation Models Against GARCH.

Chapter 23 of *Financial Engineering and the Evidence*.

WHAT YOU WILL EXPLORE
  Whether foundation models trained or fine-tuned on market data forecast
  volatility better than GARCH and HAR.

WHAT THE LAB DOES
  Part A  Zero-shot forecasts. Kronos (Shi et al. 2025), TimesFM and
          Chronos-Bolt forecast next-day returns, scored by rank correlation
          across assets, and next-day variance, scored by QLIKE and MSE
          against GARCH(1,1) and HAR.
  Part B  Fine-tuned TimesFM (Goel, Pasricha, Magris and Kanniainen 2025),
          tested against GARCH and HAR with Diebold-Mariano and
          Giacomini-White tests. The fine-tuning runs on a GPU in
          lab23_finetune_colab.ipynb; this script reads its forecasts.
  Part C  Fine-tuning choices: history lengths of 64, 128 and 512 days, last
          layers only or LoRA, and the QLIKE gain per hour of computation.
  Part D  Synthetic paths: one-year S&P 500 paths from Kronos and from a
          Student-t GARCH, scored on the stylized facts.
  Part E  Risk: each variance forecast becomes a 99% one-day VaR, backtested
          with the Kupiec and Christoffersen tests of Chapter 8.
  Part F  Clean data: Parts A, B and E on the days after each model's
          public release only.
  Robustness: February-April 2020 and 2022, major against single-country
  ETFs, and (with --garch-check) simulated GARCH data on which GARCH is the
  correct model.

DATA (free)
  Daily OHLCV bars from Yahoo Finance through the yfinance package (or your
  own CSV files with --bars-dir): SPY, QQQ, IWM, EFA, EEM and five
  single-country ETFs. The day's variance is the Garman-Klass estimator.
  FRED: VIXCLS (optional benchmark for SPY).
  Fallback (--source french): daily market and 49 industry returns from the
  Kenneth R. French Data Library; the variance proxy is the squared return
  and Kronos, which needs full bars, is left out.

USAGE
  python lab23.py                                   # classical models only
  python lab23.py --models chronos-bolt-small timesfm --kronos-dir ../Kronos
  python lab23.py --finetuned data/timesfm_finetuned.csv --ft-meta data/timesfm_finetuned_meta.json
  python lab23.py --source french                   # fallback, no bars needed
  python lab23.py --source sim --models standin --finetuned standin   # test the code

OUTPUT
  report/lab23_report.md, five figures (PNG), CSV tables and summary.json.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fintest import plots
from fintest.data import DataUnavailable, find_table, load_french_factors, load_french_tables
from fintest.mdfm import _nw_var  # noqa: E402
from fintest.mdfm import (CRISES, MAJOR, RELEASES, SMALL_COUNTRY, BarStandIn, KronosForecaster, ModelUnavailable,
                          daily_rank_ic, dm_test, garch_forecasts, garch_t_paths, garman_klass, giacomini_white,
                          har_forecasts, load_bars, mse, panel_from_bars, panel_from_returns, qlike, real_windows,
                          simulated_bars, smearing_exp, stylized_facts, var_fhs)
from fintest.risk import christoffersen, kupiec
from fintest.tsfm import load_foundation_models

ROOT = Path(__file__).resolve().parent
BENCH = "HAR"
CLASSICAL = ["GARCH(1,1)", "HAR"]
FT_CONTEXTS = (64, 128, 512)
FT_METHODS = ("last_layers", "lora")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _french_returns(files: dict) -> pd.DataFrame:
    ff = load_french_factors("ff3_daily", path=files.get("ff3d"))
    mkt = (ff["Mkt-RF"] + ff["RF"]).rename("Market")
    tables = load_french_tables("industry_49_daily", path=files.get("ind49d"))
    ind = find_table(tables, "value", "weight")
    ind = ind.where(ind > -99)  # -99.99 marks missing
    if ind.abs().stack().median() > 0.2:
        ind = ind / 100
    if mkt.abs().median() > 0.2:
        mkt = mkt / 100
    df = pd.concat([mkt, ind], axis=1)
    df.index = pd.to_datetime(df.index.to_timestamp() if isinstance(df.index, pd.PeriodIndex) else df.index)
    return df.sort_index()


def load(args) -> dict:
    notes, bars = [], None
    tickers = args.tickers or (MAJOR + SMALL_COUNTRY)
    source = args.source
    if source == "sim":
        bars = simulated_bars(n_assets=min(len(tickers), 10), n_days=args.sim_days, seed=args.sim_seed)
        panel = panel_from_bars(bars)
    elif source == "yf":
        bars, msgs = load_bars(tickers, start=args.start, bars_dir=args.bars_dir, refresh=args.refresh)
        notes += msgs
        if len(bars) < 3:
            notes.append(f"Only {len(bars)} assets with bars: switching to the fallback (--source french).")
            source, bars = "french", None
        else:
            panel = panel_from_bars(bars)
    if source == "french":
        files = {"ff3d": args.ff3d_file, "ind49d": args.ind49d_file}
        try:
            ret = _french_returns(files)
        except DataUnavailable as e:
            raise SystemExit(f"{e}\nTo test the code without data, use --source sim.") from None
        ret = ret[ret.index >= pd.Timestamp(args.start)]
        panel = panel_from_returns(ret)
        bars = None
    panel["ret"] = panel["ret"][panel["ret"].index >= pd.Timestamp(args.start)]
    for k in ("proxy", "close"):
        panel[k] = panel[k].reindex(panel["ret"].index)
    groups = {a: ("single-country" if a in SMALL_COUNTRY else "major") for a in panel["ret"].columns}
    vix = None
    if source != "sim" and not args.no_vix:
        try:
            from fintest.vol import load_fred
            vix = load_fred("VIXCLS", path=args.vix_file)
            vix.index = pd.to_datetime(vix.index)
        except Exception as e:  # noqa: BLE001
            notes.append(f"VIX not loaded ({str(e).splitlines()[0]}); the VIX benchmark is skipped.")
    return {"panel": panel, "bars": bars, "mode": source, "simulated": source == "sim", "notes": notes,
            "groups": groups, "vix": vix}


# ---------------------------------------------------------------------------
# Part A: forecasts
# ---------------------------------------------------------------------------


def classical_forecasts(panel: dict, eval_start: str) -> dict:
    ret, proxy = panel["ret"], panel["proxy"]
    first_date = pd.Timestamp(eval_start)
    out = {m: pd.DataFrame(index=ret.index, columns=ret.columns, dtype=float) for m in CLASSICAL}
    for a in ret.columns:
        r = ret[a].dropna()
        pv = proxy[a].reindex(r.index)
        first = int(np.searchsorted(r.index, first_date)) - 1
        if first < 500:
            continue
        out["GARCH(1,1)"][a] = garch_forecasts(r, pv, first).reindex(ret.index)
        out["HAR"][a] = har_forecasts(pv, first).reindex(ret.index)
    return out


def vix_forecast(panel: dict, vix: pd.Series, asset: str, window: int = 500) -> pd.Series:
    """The VIX as a forecast of SPY's next-day proxy: (VIX/100)^2/252, scaled by the trailing ratio of the proxy to
    that variance, since the VIX is a 30-day, close-to-close, risk-neutral measure."""
    idx = panel["ret"].index
    v = (vix.reindex(idx).ffill() / 100) ** 2 / 252
    f = v.shift(1)                                         # known at the close of t, for day t+1
    p = panel["proxy"][asset]
    ratio = (p.rolling(window, min_periods=100).mean() / v.rolling(window, min_periods=100).mean()).shift(1)
    return f * ratio


def fm_logvar_forecasts(panel: dict, models, eval_start: str, every: int = 1, context: int = 512,
                        batch: int = 256) -> tuple[dict, dict]:
    """Zero-shot forecasts of next-day log variance from univariate foundation models. Returns (forecasts in
    variance units after smearing, seconds per model)."""
    proxy = panel["proxy"]
    logp = np.log(proxy)
    dates = proxy.index
    first = int(np.searchsorted(dates, pd.Timestamp(eval_start))) - 1
    origins = list(range(max(first, 300), len(dates) - 1, every))
    out, secs = {}, {}
    for m in models:
        t0 = time.time()
        lf = pd.DataFrame(index=dates, columns=proxy.columns, dtype=float)
        for a in proxy.columns:
            x = logp[a].to_numpy(dtype=float)
            jobs = [t for t in origins if np.isfinite(x[t]) and np.isfinite(x[max(0, t - 299):t + 1]).sum() >= 250]
            for i in range(0, len(jobs), batch):
                chunk = jobs[i:i + batch]
                ctx = []
                for t in chunk:
                    c = x[max(0, t - context + 1):t + 1]
                    ctx.append(c[np.isfinite(c)])
                point, _ = m.predict(ctx)
                lf.iloc[[t + 1 for t in chunk], lf.columns.get_loc(a)] = np.asarray(point, float)
        out[m.name] = pd.DataFrame({a: smearing_exp(lf[a], proxy[a]) for a in proxy.columns})
        secs[m.name] = time.time() - t0
    return out, secs


def fm_return_forecasts(panel: dict, models, eval_start: str, every: int = 1, context: int = 512,
                        batch: int = 256) -> dict:
    """Zero-shot forecasts of next-day log returns: each model forecasts the next log close from the last
    `context` log closes; the forecast return is the forecast minus today's log close."""
    lc = np.log(panel["close"])
    dates = lc.index
    first = int(np.searchsorted(dates, pd.Timestamp(eval_start))) - 1
    origins = list(range(max(first, 300), len(dates) - 1, every))
    out = {}
    for m in models:
        f = pd.DataFrame(index=dates, columns=lc.columns, dtype=float)
        for a in lc.columns:
            x = lc[a].to_numpy(dtype=float)
            jobs = [t for t in origins if np.isfinite(x[t])]
            for i in range(0, len(jobs), batch):
                chunk = jobs[i:i + batch]
                ctx = [x[max(0, t - context + 1):t + 1][np.isfinite(x[max(0, t - context + 1):t + 1])] for t in chunk]
                point, _ = m.predict(ctx)
                f.iloc[[t + 1 for t in chunk], f.columns.get_loc(a)] = np.asarray(point, float) - x[chunk]
        out[m.name] = f
    return out


def kronos_forecasts(bars: dict, panel: dict, kronos, eval_start: str, every: int = 1) -> tuple[pd.DataFrame,
                                                                                             pd.DataFrame, float]:
    """Kronos's predicted next bar for every asset and day: Garman-Klass variance of the predicted bar (scaled by the
    trailing ratio of realized to predicted Garman-Klass variance) and the predicted log return."""
    t0 = time.time()
    idx = panel["ret"].index
    first = int(np.searchsorted(idx, pd.Timestamp(eval_start))) - 1
    var_f = pd.DataFrame(index=idx, columns=panel["ret"].columns, dtype=float)
    ret_f = var_f.copy()
    for t in range(max(first, 300), len(idx) - 1, every):
        d = idx[t]
        assets = [a for a, b in bars.items() if d in b.index and b.index.get_loc(d) >= kronos.context - 1]
        if not assets:
            continue
        hist = [bars[a].loc[:d] for a in assets]
        preds = kronos.next_bars(hist)
        for a, h, p in zip(assets, hist, preds):
            c = float(h["close"].iloc[-1])
            var_f.loc[idx[t + 1], a] = float(garman_klass(p["open"], p["high"], p["low"], p["close"]))
            ret_f.loc[idx[t + 1], a] = math.log(float(p["close"]) / c)
    # Kronos's bars are on a different scale from the realized ones; calibrate with information up to t
    for a in var_f.columns:
        raw = var_f[a]
        realized = panel["proxy"][a]
        ratio = (realized.where(raw.notna()).rolling(250, min_periods=20).mean() /
                 raw.rolling(250, min_periods=20).mean()).shift(1)
        var_f[a] = raw * ratio.fillna(1.0)
    return var_f, ret_f, time.time() - t0


def common_mask(forecasts: dict, proxy: pd.DataFrame, names) -> pd.DataFrame:
    m = proxy.notna()
    for n in names:
        m &= forecasts[n].notna() & (forecasts[n] > 0)
    return m


def loss_table(forecasts: dict, proxy: pd.DataFrame, mask: pd.DataFrame, bench: str = BENCH) -> pd.DataFrame:
    """Average QLIKE and MSE of each model on the common days, the QLIKE difference from the benchmark (negative:
    better), a pooled Diebold-Mariano t on the daily cross-asset average loss difference, and the number of assets
    in which the model beats the benchmark at the 5% level."""
    rows = []
    qb = pd.DataFrame(qlike(proxy.where(mask), forecasts[bench].where(mask)), index=proxy.index, columns=proxy.columns)
    mb = pd.DataFrame(mse(proxy.where(mask), forecasts[bench].where(mask)), index=proxy.index, columns=proxy.columns)
    for name, f in forecasts.items():
        q = pd.DataFrame(qlike(proxy.where(mask), f.where(mask)), index=proxy.index, columns=proxy.columns)
        m = pd.DataFrame(mse(proxy.where(mask), f.where(mask)), index=proxy.index, columns=proxy.columns)
        d = (q - qb).mean(axis=1).dropna()
        dm = dm_test(d.to_numpy(), np.zeros(len(d)))
        wins = 0
        for a in proxy.columns:
            r = dm_test(q[a].dropna().to_numpy(), qb[a].reindex(q[a].dropna().index).to_numpy())
            wins += int(np.isfinite(r["t"]) and r["t"] < -1.96)
        rows.append({"model": name, "days": int(mask.any(axis=1).sum()), "qlike": float(np.nanmean(q.to_numpy())),
                     "qlike_minus_bench": float(np.nanmean((q - qb).to_numpy())), "dm_t_pooled": dm["t"],
                     "assets_better_5pct": wins, "mse_ratio": float(np.nanmean(m.to_numpy()) / np.nanmean(mb.to_numpy()))})
    return pd.DataFrame(rows)


def return_scores(ret_forecasts: dict, ret: pd.DataFrame, mask_dates=None) -> pd.DataFrame:
    rows = []
    for name, f in ret_forecasts.items():
        realized = ret.reindex(f.index)
        ic = daily_rank_ic(f.dropna(how="all"), realized)
        if mask_dates is not None:
            ic = ic[ic.index.isin(mask_dates)]
        if len(ic) < 30:
            rows.append({"model": name, "days": len(ic), "mean_ic": np.nan, "t": np.nan, "share_positive": np.nan})
            continue
        x = ic.to_numpy()
        t = x.mean() / math.sqrt(_nw_var(x, 5) / len(x))
        rows.append({"model": name, "days": len(ic), "mean_ic": float(ic.mean()), "t": float(t),
                     "share_positive": float((ic > 0).mean())})
    return pd.DataFrame(rows)


def classical_return_forecasts(ret: pd.DataFrame) -> dict:
    return {"Historical mean (250 days)": ret.rolling(250, min_periods=200).mean().shift(1),
            "Past 20-day return": ret.rolling(20).sum().shift(1)}


# ---------------------------------------------------------------------------
# Parts B and C: fine-tuned TimesFM
# ---------------------------------------------------------------------------


def read_finetuned(path) -> pd.DataFrame:
    """Forecasts written by lab23_finetune_colab.ipynb: columns date, asset, method, context, log_forecast."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    need = {"date", "asset", "method", "context", "log_forecast"}
    if not need <= set(df.columns):
        raise DataUnavailable(f"{path}: expected columns {sorted(need)}")
    df["date"] = pd.to_datetime(df["date"])
    return df


def standin_finetuned(panel: dict, eval_start: str) -> pd.DataFrame:
    """TEST DOUBLE, NOT TIMESFM: for each history length L, a HAR regression on log variance estimated on the last
    L days ('last_layers') or on the last 4L days ('lora'). It lets Parts B and C run without a GPU."""
    logp = np.log(panel["proxy"])
    dates = logp.index
    first = int(np.searchsorted(dates, pd.Timestamp(eval_start))) - 1
    rows = []
    for a in logp.columns:
        x = logp[a].to_numpy(dtype=float)
        s = pd.Series(x)
        X = np.column_stack([np.ones(len(x)), x, s.rolling(5).mean(), s.rolling(22).mean()])
        y = np.r_[x[1:], np.nan]
        for L in FT_CONTEXTS:
            for method, mult in (("last_layers", 1), ("lora", 4)):
                b = None
                for t in range(max(first, 600), len(x) - 1):
                    if b is None or t % 22 == 0:
                        lo = max(0, t - max(L * mult, 60))
                        ok = np.isfinite(X[lo:t]).all(axis=1) & np.isfinite(y[lo:t])
                        if ok.sum() > 30:
                            b, *_ = np.linalg.lstsq(X[lo:t][ok], y[lo:t][ok], rcond=None)
                    if b is not None and np.isfinite(X[t]).all():
                        rows.append((dates[t + 1], a, method, L, float(X[t] @ b)))
    return pd.DataFrame(rows, columns=["date", "asset", "method", "context", "log_forecast"])


def finetuned_variance(ft: pd.DataFrame, panel: dict, method: str, context: int) -> pd.DataFrame:
    sub = ft[(ft["method"] == method) & (ft["context"] == context)]
    lf = sub.pivot_table(index="date", columns="asset", values="log_forecast").reindex(panel["proxy"].index)
    lf = lf.reindex(columns=panel["proxy"].columns)
    return pd.DataFrame({a: smearing_exp(lf[a], panel["proxy"][a]) for a in lf.columns})


def compare_tests(f_model: pd.DataFrame, others: dict, proxy: pd.DataFrame, since=None) -> pd.DataFrame:
    """Pooled (daily cross-asset average) QLIKE difference of the model against each benchmark, with Diebold-Mariano
    and Giacomini-White tests. Negative differences favour the model."""
    rows = []
    for name, fb in others.items():
        mask = proxy.notna() & f_model.notna() & fb.notna() & (f_model > 0) & (fb > 0)
        if since is not None:
            mask &= pd.DataFrame(np.repeat((proxy.index >= pd.Timestamp(since))[:, None], proxy.shape[1], axis=1),
                                 index=proxy.index, columns=proxy.columns)
        qa = pd.DataFrame(qlike(proxy.where(mask), f_model.where(mask)), index=proxy.index, columns=proxy.columns)
        qb = pd.DataFrame(qlike(proxy.where(mask), fb.where(mask)), index=proxy.index, columns=proxy.columns)
        d = (qa - qb).mean(axis=1).dropna().to_numpy()
        dm = dm_test(d, np.zeros(len(d)))
        gw = giacomini_white(d, np.zeros(len(d)))
        rows.append({"against": name, "days": len(d), "qlike_diff": float(np.mean(d)) if len(d) else np.nan,
                     "dm_t": dm["t"], "dm_p": dm["p"], "gw_stat": gw["stat"], "gw_p": gw["p"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part E: VaR
# ---------------------------------------------------------------------------


def var_backtests(forecasts: dict, ret: pd.DataFrame, mask: pd.DataFrame, alpha: float = 0.01,
                  since=None) -> tuple[pd.DataFrame, dict]:
    rows, hits_all = [], {}
    for name, f in forecasts.items():
        H = pd.DataFrame(index=ret.index, columns=ret.columns, dtype=float)
        for a in ret.columns:
            v = var_fhs(ret[a], f[a], alpha)
            h = (ret[a] < -v).astype(float).where(v.notna() & mask[a])
            H[a] = h
        hits_all[name] = H
        Hs = H if since is None else H[H.index >= pd.Timestamp(since)]
        n = int(Hs.notna().sum().sum())
        x = int(np.nansum(Hs.to_numpy()))
        rej_uc = rej_cc = 0
        for a in ret.columns:
            h = Hs[a].dropna().to_numpy()
            if len(h) < 250:
                continue
            rej_uc += int(kupiec(h, alpha)["p"] < 0.05)
            rej_cc += int(christoffersen(h, alpha)["p_cc"] < 0.05)
        rows.append({"model": name, "asset_days": n, "breaches": x, "breach_rate": x / n if n else np.nan,
                     "kupiec_rejections": rej_uc, "christoffersen_rejections": rej_cc})
    return pd.DataFrame(rows), hits_all


# ---------------------------------------------------------------------------
# Part D: synthetic paths
# ---------------------------------------------------------------------------


def part_d(d: dict, kronos, n_paths: int = 20, seed: int = 0) -> dict | None:
    ret = d["panel"]["ret"]
    asset = "SPY" if "SPY" in ret.columns else ("Market" if "Market" in ret.columns else ret.columns[0])
    r = ret[asset].dropna().to_numpy()
    if len(r) < 1000:
        return None
    sets = {"Real one-year windows": real_windows(r),
            "Student-t GARCH": garch_t_paths(r, n_paths=max(n_paths, 100), seed=seed)}
    if kronos is not None and d["bars"] is not None and asset in d["bars"]:
        sets[kronos.name] = kronos.paths(d["bars"][asset], n_paths=n_paths, seed=seed)
    rows, acfs = [], {}
    from fintest.mdfm import acf
    for name, P in sets.items():
        st = pd.DataFrame([stylized_facts(p) for p in P])
        rows.append({"source": name, "paths": len(P), **{k: float(st[k].median()) for k in st.columns},
                     "kurtosis_p10": float(st["excess_kurtosis"].quantile(0.1)),
                     "kurtosis_p90": float(st["excess_kurtosis"].quantile(0.9))})
        acfs[name] = np.mean([acf(np.abs(p), range(1, 21)) for p in P], axis=0)
    return {"asset": asset, "table": pd.DataFrame(rows), "acf": acfs}


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------


def window_table(forecasts: dict, proxy: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, (a, b) in CRISES.items():
        sel = (proxy.index >= pd.Timestamp(a)) & (proxy.index <= pd.Timestamp(b))
        if sel.sum() < 10:
            continue
        m = mask.copy()
        m.loc[~sel] = False
        tab = loss_table(forecasts, proxy, m)
        for _, r in tab.iterrows():
            rows.append({"window": label, "model": r.model, "qlike_minus_bench": r.qlike_minus_bench})
        # does the model react before the jump? average log(forecast / proxy) in the first two weeks of the window
        first2 = proxy.index[sel][:10]
        for name, f in forecasts.items():
            lr = np.log(f.loc[first2] / proxy.loc[first2]).replace([np.inf, -np.inf], np.nan)
            rows[-len(forecasts) + list(forecasts).index(name)]["log_ratio_first_10_days"] = float(np.nanmean(lr))
    return pd.DataFrame(rows)


def group_table(forecasts: dict, proxy: pd.DataFrame, mask: pd.DataFrame, groups: dict) -> pd.DataFrame:
    rows = []
    for g in sorted(set(groups.values())):
        cols = [a for a in proxy.columns if groups.get(a) == g]
        if not cols:
            continue
        tab = loss_table({k: v[cols] for k, v in forecasts.items()}, proxy[cols], mask[cols])
        for _, r in tab.iterrows():
            rows.append({"group": g, "model": r.model, "assets": len(cols), "qlike_minus_bench": r.qlike_minus_bench})
    return pd.DataFrame(rows)


def release_of(name: str) -> str | None:
    if "stand-in" in name.lower():
        return None
    for k, v in RELEASES.items():
        if k.lower().split("-")[0] in name.lower():
            return v
    return None


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _sub(sim, text):
    return ("SIMULATED DATA (code test only). " if sim else "") + text


COLORS = [plots.INK_3, plots.INK, plots.BLUE, plots.ORANGE, plots.AQUA, plots.VIOLET, plots.GREEN, plots.MAGENTA,
          plots.YELLOW, plots.RED]


def fig_qlike(full: pd.DataFrame, post: pd.DataFrame, out, sim, proxy_name):
    fig, ax, plt = plots.new_figure(9.5, 4.6)
    t = full[full.model != BENCH].reset_index(drop=True)
    y = np.arange(len(t))
    ax.barh(y + 0.2, t.qlike_minus_bench, height=0.38, color=plots.BLUE, label="Full evaluation period")
    pv = [post.set_index("model").qlike_minus_bench.get(m, np.nan) if post is not None else np.nan for m in t.model]
    ax.barh(y - 0.2, pv, height=0.38, color=plots.ORANGE, label="After the model's public release")
    ax.axvline(0, color=plots.INK_3, linewidth=1)
    ax.set_yticks(y, t.model)
    ax.invert_yaxis()
    ax.set_xlabel(f"Average QLIKE minus {BENCH}'s (negative = better than {BENCH})")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    plots.titles(fig, "Lab Figure 23.1  Next-day variance forecasts against HAR",
                 _sub(sim, f"QLIKE loss against the {proxy_name} variance, averaged over assets and days. Classical "
                           "models have no release date, so their second bar is missing."))
    plots.finish(fig, out / "fig23_1_qlike.png")
    plt.close(fig)


def fig_cumulative(forecasts: dict, proxy, mask, out, sim):
    fig, ax, plt = plots.new_figure(9.5, 4.6)
    qb = pd.DataFrame(qlike(proxy.where(mask), forecasts[BENCH].where(mask)), index=proxy.index, columns=proxy.columns)
    for k, (name, f) in enumerate(forecasts.items()):
        if name == BENCH:
            continue
        q = pd.DataFrame(qlike(proxy.where(mask), f.where(mask)), index=proxy.index, columns=proxy.columns)
        d = (qb - q).mean(axis=1).dropna()
        ax.plot(d.index, d.cumsum(), color=COLORS[k % len(COLORS)], linewidth=1.5, label=name)
        rel = release_of(name)
        if rel and d.index[0] <= pd.Timestamp(rel) <= d.index[-1]:
            ax.axvline(pd.Timestamp(rel), color=COLORS[k % len(COLORS)], linestyle=":", linewidth=1)
    ax.axhline(0, color=plots.INK_3, linewidth=1)
    for a, b in CRISES.values():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=plots.SHADE, zorder=0)
    ax.set_ylabel(f"Cumulative QLIKE of {BENCH} minus model")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    plots.titles(fig, "Lab Figure 23.2  When does each model gain or lose against HAR?",
                 _sub(sim, "Rising lines: the model is beating HAR. Dotted lines mark public releases; shaded "
                           "bands are February-April 2020 and 2022."))
    plots.finish(fig, out / "fig23_2_cumulative.png")
    plt.close(fig)


def fig_var(full: pd.DataFrame, post: dict, out, sim, alpha=0.01):
    fig, ax, plt = plots.new_figure(9.5, 4.4)
    y = np.arange(len(full))
    ax.barh(y + 0.2, full.breach_rate, height=0.38, color=plots.BLUE, label="Full evaluation period")
    ax.barh(y - 0.2, [post.get(m, np.nan) for m in full.model], height=0.38, color=plots.ORANGE,
            label="After the model's public release")
    ax.axvline(alpha, color=plots.INK, linestyle="--", linewidth=1, label="Target: 1%")
    ax.set_yticks(y, full.model)
    ax.invert_yaxis()
    plots.percent_axis(ax, "x")
    ax.set_xlabel("Share of asset-days with a loss beyond the 99% VaR")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    plots.titles(fig, "Lab Figure 23.3  How often is each model's 99% VaR breached?",
                 _sub(sim, "VaR by filtered historical simulation from each variance forecast."))
    plots.finish(fig, out / "fig23_3_var.png")
    plt.close(fig)


def fig_paths(dd: dict, out, sim):
    fig, ax, plt = plots.new_figure(9.0, 4.4)
    for k, (name, a) in enumerate(dd["acf"].items()):
        ax.plot(range(1, 21), a, color=[plots.INK, plots.ORANGE, plots.BLUE, plots.AQUA][k % 4], linewidth=2,
                marker="o", markersize=3, label=name)
    ax.axhline(0, color=plots.INK_3, linewidth=1)
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Autocorrelation of absolute returns")
    ax.legend(frameon=False, fontsize=9)
    plots.titles(fig, "Lab Figure 23.4  Do synthetic paths cluster like real returns?",
                 _sub(sim, f"{dd['asset']}: average over one-year paths. Volatility clustering shows as autocorrelation "
                           "that stays positive for many lags."))
    plots.finish(fig, out / "fig23_4_paths.png")
    plt.close(fig)


def fig_choices(c: pd.DataFrame, out, sim):
    fig, ax, plt = plots.new_figure(9.0, 4.4)
    for k, m in enumerate(FT_METHODS):
        s = c[c.method == m].sort_values("context")
        ax.plot(s.context, s.qlike_minus_bench, marker="o", linewidth=2, color=[plots.BLUE, plots.ORANGE][k],
                label={"last_layers": "Last layers only", "lora": "LoRA"}[m])
    ax.axhline(0, color=plots.INK_3, linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(FT_CONTEXTS), [str(x) for x in FT_CONTEXTS])
    ax.set_xlabel("History length (days)")
    ax.set_ylabel(f"QLIKE minus {BENCH}'s")
    ax.legend(frameon=False, fontsize=9)
    plots.titles(fig, "Lab Figure 23.5  Fine-tuning choices",
                 _sub(sim, "Fine-tuned TimesFM by history length and fine-tuning method; below zero beats HAR."))
    plots.finish(fig, out / "fig23_5_choices.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    if df is None or len(df) == 0:
        return "_(none)_"
    fmt = fmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt and isinstance(v, (int, float, np.floating)) and np.isfinite(v):
                cells.append(format(v, fmt[c]))
            elif isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else f"{v:.4g}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(out, d, res, args):
    sim = d["simulated"]
    md = ["# Lab 23 results: Market-Data Foundation Models Against GARCH", ""]
    if sim:
        md += ["> **Simulated data.** These results test the code only. The stand-ins are not foundation models.", ""]
    p = d["panel"]
    md += [f"Mode: **{d['mode']}**. Assets: {', '.join(p['ret'].columns[:12])}"
           f"{' …' if p['ret'].shape[1] > 12 else ''} ({p['ret'].shape[1]}). Variance proxy: {p['proxy_name']}. "
           f"Forecasts from {args.eval_start} to {p['ret'].index[-1].date()}; every forecast for day t+1 uses data up "
           "to the close of day t.", ""]
    for n in d["notes"] + res["notes"]:
        md.append(f"- {n}")
    md += ["", "## Part A: Zero-shot forecasts", "", "**Next-day variance** (common days on which every model has a "
           "forecast; QLIKE = log F + proxy / F; negative differences beat HAR)", "",
           _md(res["a_var"], {"qlike": ".4f", "qlike_minus_bench": "+.4f", "dm_t_pooled": "+.2f", "mse_ratio": ".3f"}),
           "", "![Lab Figure 23.1](fig23_1_qlike.png)", "", "![Lab Figure 23.2](fig23_2_cumulative.png)", "",
           "**Next-day returns** (Spearman rank correlation across assets, one value per day)", "",
           _md(res["a_ret"], {"mean_ic": "+.4f", "t": "+.2f", "share_positive": ".1%"}), ""]
    md += ["## Part B: Fine-tuned TimesFM", ""]
    if res.get("b") is None:
        md += ["Skipped: no fine-tuned forecasts. Run `lab23_finetune_colab.ipynb` on a GPU and pass its CSV with "
               "`--finetuned`.", ""]
    else:
        md += [f"Headline variant: **{res['b_label']}**. Pooled daily QLIKE differences (negative favours the fine-tuned "
               "model). Diebold–Mariano is two-sided; Giacomini–White uses a constant and yesterday's loss difference.",
               "", _md(res["b"], {"qlike_diff": "+.4f", "dm_t": "+.2f", "dm_p": ".3f", "gw_stat": ".2f", "gw_p": ".3f"}),
               ""]
    md += ["## Part C: Fine-tuning choices", ""]
    if res.get("c") is None:
        md += ["Skipped: no fine-tuned forecasts.", ""]
    else:
        md += [_md(res["c"], {"qlike_minus_bench": "+.4f", "gpu_hours": ".2f", "qlike_gain_per_hour": "+.4f"}), "",
               "![Lab Figure 23.5](fig23_5_choices.png)", ""]
    md += ["## Part D: Synthetic paths", ""]
    if res.get("d") is None:
        md += ["Skipped: not enough data.", ""]
    else:
        md += [f"One-year paths for {res['d']['asset']}; medians across paths.", "",
               _md(res["d"]["table"], {k: "+.3f" for k in ("excess_kurtosis", "acf_r1", "acf_abs_1_20", "leverage",
                                                          "kurtosis_p10", "kurtosis_p90")}),
               "", "![Lab Figure 23.4](fig23_4_paths.png)", ""]
    md += ["## Part E: Risk", "", "99% one-day VaR by filtered historical simulation from each variance forecast "
           "(1,000-day window of standardized returns). Rejections count assets at the 5% level.", "",
           _md(res["e"], {"breach_rate": ".2%"}), "", "![Lab Figure 23.3](fig23_3_var.png)", ""]
    md += ["## Part F: Clean data (after each model's public release)", "",
           "Release dates used: " + ", ".join(f"{k} {v}" for k, v in RELEASES.items()) + ".", "",
           _md(res["f"], {"qlike_minus_bench_full": "+.4f", "qlike_minus_bench_post": "+.4f", "dm_t_post": "+.2f",
                          "breach_rate_full": ".2%", "breach_rate_post": ".2%", "mean_ic_post": "+.4f"}), ""]
    md += ["## Robustness", "", "**February–April 2020 and 2022.** `log_ratio_first_10_days` is the average log of "
           "forecast over realized variance in the first ten trading days of each window: strongly negative means "
           "the model reacted only after the jump.", "",
           _md(res["windows"], {"qlike_minus_bench": "+.4f", "log_ratio_first_10_days": "+.2f"}), "",
           "**Major against single-country ETFs**", "", _md(res["groups"], {"qlike_minus_bench": "+.4f"}), "",
           "**Computation** (QLIKE gain over HAR per hour of computation; zero-shot: inference time on this machine; "
           "fine-tuned: training plus inference time reported by the notebook)", "",
           _md(res["compute"], {"seconds": ".1f", "qlike_gain": "+.4f", "gain_per_hour": "+.4f"}), ""]
    if res.get("garch_check") is not None:
        md += ["**Simulated GARCH data** (GARCH is the correct model, so a model that beats it is fitting noise)", "",
               _md(res["garch_check"], {"qlike_minus_bench": "+.4f"}), ""]
    md += ["## Questions to think about", "",
           "1. Does any foundation model beat HAR significantly under QLIKE after its release date?",
           "2. Is the fine-tuned model's advantage, if any, worth the GPU hours?",
           "3. Do the gains shrink on the single-country ETFs, as memorization would predict?",
           "4. Do Kronos's synthetic paths show the fat tails and volatility clustering of real returns better than a "
           "Student-t GARCH?", ""]
    (out / "lab23_report.md").write_text("\n".join(md))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", choices=["yf", "french", "sim"], default="yf")
    ap.add_argument("--tickers", nargs="*", default=None, help="default: five broad and five single-country ETFs")
    ap.add_argument("--bars-dir", default=None, help="folder with <TICKER>.csv bars (date, open, high, low, close, volume)")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--eval-start", default="2016-01-01", help="first day forecast")
    ap.add_argument("--refresh", action="store_true", help="download the bars again")
    ap.add_argument("--ff3d-file", default=None)
    ap.add_argument("--ind49d-file", default=None)
    ap.add_argument("--vix-file", default=None)
    ap.add_argument("--no-vix", action="store_true")
    ap.add_argument("--models", nargs="*", default=[], help="chronos-bolt-small, chronos-bolt-base, timesfm, standin")
    ap.add_argument("--kronos-dir", default=None, help="path to a clone of github.com/shiyu-coder/Kronos")
    ap.add_argument("--kronos-samples", type=int, default=10)
    ap.add_argument("--fm-every", type=int, default=1, help="forecast every n-th day with the foundation models")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--finetuned", default=None, help="CSV from lab23_finetune_colab.ipynb, or 'standin'")
    ap.add_argument("--ft-meta", default=None, help="JSON with training hours from the notebook")
    ap.add_argument("--ft-headline", default="lora:64", help="method:context used in Part B")
    ap.add_argument("--paths", type=int, default=20, help="Part D: Kronos paths")
    ap.add_argument("--garch-check", action="store_true", help="also run Part A on simulated GARCH data")
    ap.add_argument("--sim-days", type=int, default=4500, help=argparse.SUPPRESS)
    ap.add_argument("--sim-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "report"))
    return ap.parse_args(argv)


def run_part_a(d: dict, fms, kronos, args) -> dict:
    panel = d["panel"]
    t0 = time.time()
    var_f = classical_forecasts(panel, args.eval_start)
    secs = {m: (time.time() - t0) / 2 for m in CLASSICAL}
    ret_f = classical_return_forecasts(panel["ret"])
    if d["vix"] is not None and "SPY" in panel["ret"].columns:
        vf = pd.DataFrame(np.nan, index=panel["ret"].index, columns=panel["ret"].columns)
        vf["SPY"] = vix_forecast(panel, d["vix"], "SPY")
        d["vix_frame"] = vf
    fv, s = fm_logvar_forecasts(panel, fms, args.eval_start, args.fm_every, args.context)
    var_f.update(fv)
    secs.update(s)
    fr = fm_return_forecasts(panel, fms, args.eval_start, args.fm_every, args.context)
    ret_f.update(fr)
    if kronos is not None and d["bars"] is not None:
        kv, kr, ks = kronos_forecasts(d["bars"], panel, kronos, args.eval_start, args.fm_every)
        var_f[kronos.name], ret_f[kronos.name], secs[kronos.name] = kv, kr, ks
    return {"var": var_f, "ret": ret_f, "secs": secs}


def run(args) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load(args)
    notes = []
    fm_names = [m for m in args.models if m != "standin"]
    fms, msgs = load_foundation_models(fm_names, context=args.context)
    notes += msgs
    kronos = None
    if "standin" in args.models:
        from fintest.tsfm import StandIn
        fms.append(StandIn())
        if d["bars"] is not None:
            kronos = BarStandIn()
    if args.kronos_dir:
        if d["bars"] is None:
            notes.append("Kronos needs full bars, so it is left out in the fallback mode.")
        else:
            try:
                kronos = KronosForecaster(args.kronos_dir, context=args.context, samples=args.kronos_samples)
            except ModelUnavailable as e:
                notes.append(str(e))
            except Exception as e:  # noqa: BLE001
                notes.append(f"Kronos could not be loaded ({e})")
    if not fms and kronos is None:
        notes.append("No foundation model was loaded: Part A compares the classical models only. Install the packages "
                     "listed in the README, or use --models standin to test the code.")
    panel = d["panel"]
    proxy, ret = panel["proxy"], panel["ret"]

    # Part A
    a = run_part_a(d, fms, kronos, args)
    var_f = dict(a["var"])
    if d.get("vix_frame") is not None:
        notes.append("The VIX benchmark covers SPY only, so it is scored in its own row on SPY's days.")
    mask = common_mask(var_f, proxy, list(var_f))
    a_var = loss_table(var_f, proxy, mask)
    if d.get("vix_frame") is not None:
        vm = common_mask({"VIX": d["vix_frame"], BENCH: var_f[BENCH]}, proxy, ["VIX", BENCH])
        vm.loc[:, [c for c in proxy.columns if c != "SPY"]] = False
        t = loss_table({"VIX (SPY only)": d["vix_frame"], BENCH: var_f[BENCH]}, proxy, vm)
        a_var = pd.concat([a_var, t[t.model != BENCH]], ignore_index=True)
    dates_common = mask.index[mask.any(axis=1)]
    a_ret = return_scores(a["ret"], ret, dates_common)

    # Parts B and C
    res = {"notes": notes, "a_var": a_var, "a_ret": a_ret}
    ft = None
    if args.finetuned == "standin":
        ft = standin_finetuned(panel, args.eval_start)
        res["notes"].append("Parts B and C use a STAND-IN for the fine-tuned model (HAR on log variance), not TimesFM.")
    elif args.finetuned:
        try:
            ft = read_finetuned(args.finetuned)
        except (DataUnavailable, FileNotFoundError) as e:
            res["notes"].append(f"Fine-tuned forecasts not read ({e}).")
    meta = {}
    if args.ft_meta and Path(args.ft_meta).exists():
        meta = json.loads(Path(args.ft_meta).read_text())
    ft_frames = {}
    if ft is not None:
        for m in FT_METHODS:
            for L in FT_CONTEXTS:
                if ((ft["method"] == m) & (ft["context"] == L)).any():
                    ft_frames[(m, L)] = finetuned_variance(ft, panel, m, L)
        hm, hl = args.ft_headline.split(":")
        key = (hm, int(hl)) if (hm, int(hl)) in ft_frames else (next(iter(ft_frames)) if ft_frames else None)
        if key is not None:
            res["b_label"] = f"TimesFM fine-tuned ({key[0].replace('_', ' ')}, {key[1]} days)"
            res["b"] = compare_tests(ft_frames[key], {"GARCH(1,1)": var_f["GARCH(1,1)"], BENCH: var_f[BENCH]}, proxy)
            var_f_ft = {**var_f, res["b_label"]: ft_frames[key]}
            rows = []
            hb = mask & ft_frames[key].notna()
            for (m, L), f in ft_frames.items():
                mk = proxy.notna() & f.notna() & var_f[BENCH].notna() & (f > 0) & (var_f[BENCH] > 0)
                t = loss_table({BENCH: var_f[BENCH], "ft": f}, proxy, mk)
                diff = float(t.set_index("model").loc["ft", "qlike_minus_bench"])
                hours = float(meta.get(f"{m}:{L}", {}).get("hours", np.nan)) if meta else np.nan
                rows.append({"method": m, "context": L, "qlike_minus_bench": diff, "gpu_hours": hours,
                             "qlike_gain_per_hour": -diff / hours if hours and np.isfinite(hours) else np.nan})
            res["c"] = pd.DataFrame(rows)
            fig_choices(res["c"], out, d["simulated"])
        else:
            var_f_ft = var_f
            hb = mask
    else:
        var_f_ft, hb = var_f, mask

    # Part D
    res["d"] = part_d(d, kronos, n_paths=args.paths, seed=args.seed)
    if res["d"] is not None:
        fig_paths(res["d"], out, d["simulated"])

    # Part E
    mask_e = common_mask(var_f_ft, proxy, list(var_f_ft))
    res["e"], hits = var_backtests(var_f_ft, ret, mask_e)

    # Part F
    rows, post_loss, post_breach = [], [], {}
    for name in var_f_ft:
        rel = release_of(name)
        if rel is None:
            continue
        mpost = mask_e.copy()
        mpost.loc[mpost.index < pd.Timestamp(rel)] = False
        n_post = int(mpost.any(axis=1).sum())
        row = {"model": name, "release": rel, "days_after_release": n_post}
        full_t = loss_table({BENCH: var_f_ft[BENCH], name: var_f_ft[name]}, proxy, mask_e).set_index("model")
        row["qlike_minus_bench_full"] = full_t.loc[name, "qlike_minus_bench"]
        if n_post >= 30:
            post_t = loss_table({BENCH: var_f_ft[BENCH], name: var_f_ft[name]}, proxy, mpost).set_index("model")
            row["qlike_minus_bench_post"] = post_t.loc[name, "qlike_minus_bench"]
            row["dm_t_post"] = post_t.loc[name, "dm_t_pooled"]
            post_loss.append({"model": name, "qlike_minus_bench": row["qlike_minus_bench_post"]})
            H = hits[name][hits[name].index >= pd.Timestamp(rel)]
            br = float(np.nansum(H.to_numpy()) / H.notna().sum().sum()) if H.notna().sum().sum() else np.nan
            row["breach_rate_post"], post_breach[name] = br, br
            if name in a["ret"]:
                ic = return_scores({name: a["ret"][name]}, ret, mpost.index[mpost.any(axis=1)])
                row["mean_ic_post"] = float(ic.mean_ic.iloc[0])
        else:
            row["qlike_minus_bench_post"] = np.nan
        row["breach_rate_full"] = float(res["e"].set_index("model").loc[name, "breach_rate"])
        rows.append(row)
    res["f"] = pd.DataFrame(rows)
    full_for_fig = loss_table(var_f_ft, proxy, mask_e)
    fig_qlike(full_for_fig, pd.DataFrame(post_loss) if post_loss else None, out, d["simulated"], panel["proxy_name"])
    fig_cumulative(var_f_ft, proxy, mask_e, out, d["simulated"])
    fig_var(res["e"], post_breach, out, d["simulated"])

    # Robustness
    res["windows"] = window_table(var_f_ft, proxy, mask_e)
    res["groups"] = group_table(var_f_ft, proxy, mask_e, d["groups"])
    comp = []
    bench_q = full_for_fig.set_index("model").loc[BENCH, "qlike"]
    for name in var_f_ft:
        secs = a["secs"].get(name)
        if name.startswith("TimesFM fine-tuned") and meta:
            key = args.ft_headline
            secs = 3600 * float(meta.get(key, {}).get("hours", np.nan))
        if secs is None or not np.isfinite(secs):
            continue
        gain = bench_q - full_for_fig.set_index("model").loc[name, "qlike"]
        comp.append({"model": name, "seconds": secs, "qlike_gain": gain,
                     "gain_per_hour": gain / (secs / 3600) if secs > 0 and name != BENCH else np.nan})
    res["compute"] = pd.DataFrame(comp)
    if args.garch_check and not d["simulated"]:
        sim_args = argparse.Namespace(**{**vars(args), "source": "sim", "eval_start": "2010-01-01"})
        ds = load(sim_args)
        sa = run_part_a(ds, fms, kronos if isinstance(kronos, BarStandIn) or kronos is None else kronos, sim_args)
        sm = common_mask(sa["var"], ds["panel"]["proxy"], list(sa["var"]))
        res["garch_check"] = loss_table(sa["var"], ds["panel"]["proxy"], sm, bench="GARCH(1,1)")[
            ["model", "days", "qlike_minus_bench", "dm_t_pooled"]]

    # Save
    for k in ("a_var", "a_ret", "b", "c", "e", "f", "windows", "groups", "compute"):
        if isinstance(res.get(k), pd.DataFrame):
            res[k].to_csv(out / f"table_{k}.csv", index=False)
    if res.get("d") is not None:
        res["d"]["table"].to_csv(out / "table_d_paths.csv", index=False)
    write_report(out, d, res, args)
    summary = {"simulated": d["simulated"], "mode": d["mode"], "assets": list(ret.columns),
               "variance": res["a_var"].to_dict(orient="records"), "returns": res["a_ret"].to_dict(orient="records"),
               "var_backtest": res["e"].to_dict(orient="records"), "clean": res["f"].to_dict(orient="records"),
               "finetuned": None if res.get("b") is None else res["b"].to_dict(orient="records"), "notes": res["notes"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    for _, r in res["a_var"].iterrows():
        print(f"{r.model:38s} QLIKE {r.qlike:+.4f}  minus HAR {r.qlike_minus_bench:+.4f}  DM t {r.dm_t_pooled:+.2f}")
    print(f"Report: {out / 'lab23_report.md'}")
    if d["simulated"]:
        print("NOTE: simulated data. These results test the code only.")
    return summary


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
