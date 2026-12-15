"""Market-data foundation models against GARCH and HAR (Chapter 23).

* Daily OHLCV bars from Yahoo Finance (yfinance) or local CSV files, cached in data/
* Range-based variance: Parkinson (1980) and Garman-Klass (1980)
* A simulated market of OHLC bars with GARCH-t variance, where the truth is known
* Rolling one-day-ahead variance forecasts from GARCH(1,1) and HAR, using only data up to each day
* Losses (QLIKE, MSE), Diebold-Mariano on any loss, and the Giacomini-White (2006) conditional test
* Value at risk from a variance forecast by filtered historical simulation
* Stylized facts of a return path and Student-t GARCH path simulation
* An adapter for Kronos (Shi et al. 2025), which forecasts whole bars

Every forecast for day t+1 uses information available at the close of day t.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEFAULT_CACHE, DataUnavailable
from .vol import fit_garch, garch_variance

# Default assets: five broad ETFs and five single-country ETFs (the second group tests memorization)
MAJOR = ["SPY", "QQQ", "IWM", "EFA", "EEM"]
SMALL_COUNTRY = ["EWZ", "EWW", "EWS", "EIS", "EPU"]

# Public release dates used by Part F. A model cannot have been trained on data after its release.
RELEASES = {"Kronos": "2025-08-02",       # paper and open weights (Kronos-small) public by this date
            "TimesFM": "2025-09-15",      # TimesFM 2.5 (200M) on Hugging Face
            "Chronos-Bolt": "2024-11-27"}  # Chronos-Bolt models on Hugging Face

CRISES = {"Feb-Apr 2020": ("2020-02-01", "2020-04-30"), "2022": ("2022-01-01", "2022-12-31")}


# ---------------------------------------------------------------------------
# Range-based variance
# ---------------------------------------------------------------------------


def parkinson(high, low) -> np.ndarray:
    """Parkinson (1980): (ln H/L)^2 / (4 ln 2)."""
    hl = np.log(np.asarray(high, float) / np.asarray(low, float))
    return hl ** 2 / (4 * math.log(2))


def garman_klass(open_, high, low, close) -> np.ndarray:
    """Garman and Klass (1980): 0.5 (ln H/L)^2 - (2 ln 2 - 1) (ln C/O)^2. Floored at a tiny positive value,
    because the second term can make the estimate negative on days with a small range."""
    hl = np.log(np.asarray(high, float) / np.asarray(low, float))
    co = np.log(np.asarray(close, float) / np.asarray(open_, float))
    v = 0.5 * hl ** 2 - (2 * math.log(2) - 1) * co ** 2
    return np.maximum(v, 1e-10)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _clean_bars(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if "adj_close" in df.columns and "close" not in df.columns:
        df["close"] = df["adj_close"]
    need = ["open", "high", "low", "close"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise DataUnavailable(f"bars are missing columns {missing}")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[need + ["volume"]].apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    ok = (df[need] > 0).all(axis=1) & (df["high"] >= df[["open", "close", "low"]].max(axis=1) - 1e-9) & \
        (df["low"] <= df[["open", "close", "high"]].min(axis=1) + 1e-9)
    return df[ok]


def read_bars_csv(path) -> pd.DataFrame:
    """One asset's daily bars from a CSV with a date column and open, high, low, close (and volume) columns, as
    written by this lab's cache, Yahoo Finance or Stooq."""
    p = Path(path)
    if not p.exists():
        raise DataUnavailable(f"File not found: {p}")
    df = pd.read_csv(p)
    date_col = next((c for c in df.columns if str(c).strip().lower() in ("date", "datetime", "timestamp")),
                    df.columns[0])
    return _clean_bars(df.set_index(date_col))


def load_bars(tickers, start: str = "2000-01-01", cache_dir: Path = DEFAULT_CACHE, bars_dir=None,
              refresh: bool = False) -> tuple[dict, list[str]]:
    """Daily OHLCV bars for each ticker. Reads `bars_dir/<TICKER>.csv` if given, else the cache
    (data/bars_<TICKER>.csv), else downloads with yfinance (prices adjusted for splits and dividends, so open, high,
    low and close are on the same scale). Returns ({ticker: bars}, notes)."""
    bars, notes = {}, []
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    yf = None
    for t in tickers:
        local = Path(bars_dir) / f"{t}.csv" if bars_dir else None
        cached = cache_dir / f"bars_{t}.csv"
        try:
            if local is not None and local.exists():
                bars[t] = read_bars_csv(local)
                continue
            if cached.exists() and not refresh:
                bars[t] = read_bars_csv(cached)
                continue
            if yf is None:
                try:
                    import yfinance as yf  # noqa: F811
                except ImportError as e:
                    raise DataUnavailable("install yfinance (`pip install yfinance`) or pass --bars-dir") from e
            raw = yf.download(t, start=start, auto_adjust=True, progress=False, multi_level_index=False)
            if raw is None or raw.empty:
                raise DataUnavailable(f"no data returned for {t}")
            df = _clean_bars(raw)
            df.rename_axis("date").to_csv(cached)
            bars[t] = df
        except DataUnavailable as e:
            notes.append(f"{t}: {e}")
        except Exception as e:  # noqa: BLE001  (network errors, changed interfaces)
            notes.append(f"{t}: download failed ({e})")
    return bars, notes


def simulated_bars(n_assets: int = 10, n_days: int = 5000, seed: int = 0, start: str = "2006-01-03",
                   steps: int = 78) -> dict:
    """Fake daily bars whose variance follows a GARCH(1,1) with Student-t shocks, the case in which GARCH is the
    correct model. Each day's open, high, low and close come from a simulated intraday path, and an overnight gap
    carries a fifth of the day's variance. TESTING ONLY."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    names = (MAJOR + SMALL_COUNTRY)[:n_assets] if n_assets <= 10 else [f"A{i:02d}" for i in range(n_assets)]
    out = {}
    for k, name in enumerate(names):
        omega, alpha, beta, nu = 2e-6 * (1 + 0.1 * k), 0.08, 0.90, 6.0
        s2 = omega / (1 - alpha - beta)
        price = 100.0
        rows = []
        for _ in range(n_days):
            z = rng.standard_t(nu) * math.sqrt((nu - 2) / nu)
            r = 0.0003 + math.sqrt(s2) * z
            # split the day's log return into an overnight gap and an intraday Brownian bridge
            on = math.sqrt(0.2 * s2) * rng.standard_normal()
            intra_total = r - on
            w = np.cumsum(rng.standard_normal(steps)) * math.sqrt(0.8 * s2 / steps)
            path = w - (np.arange(1, steps + 1) / steps) * (w[-1] - intra_total)
            o = price * math.exp(on)
            prices = o * np.exp(path)
            rows.append((o, max(o, prices.max()), min(o, prices.min()), prices[-1], 1e6))
            price = prices[-1]
            s2 = omega + alpha * (r - 0.0003) ** 2 + beta * s2
        out[name] = pd.DataFrame(rows, index=dates, columns=["open", "high", "low", "close", "volume"])
    return out


def panel_from_bars(bars: dict) -> dict:
    """Aligned daily tables (dates x assets): close-to-close log returns, Garman-Klass variance and closes."""
    close = pd.DataFrame({t: b["close"] for t, b in bars.items()}).sort_index()
    gk = pd.DataFrame({t: pd.Series(garman_klass(b["open"], b["high"], b["low"], b["close"]), index=b.index)
                       for t, b in bars.items()}).reindex(close.index)
    ret = np.log(close).diff()
    return {"ret": ret, "proxy": gk, "close": close, "proxy_name": "Garman-Klass"}


def panel_from_returns(ret: pd.DataFrame) -> dict:
    """Fallback mode: daily simple returns (decimals) only. The variance proxy is the squared return."""
    r = np.log1p(ret)
    return {"ret": r, "proxy": r ** 2, "close": np.exp(r.cumsum()), "proxy_name": "squared return"}


# ---------------------------------------------------------------------------
# Rolling classical forecasts
# ---------------------------------------------------------------------------


def garch_forecasts(r: pd.Series, proxy: pd.Series, first: int, refit_every: int = 250, window: int = 2000,
                    scale_window: int = 500) -> pd.Series:
    """One-day-ahead GARCH(1,1) forecasts of the proxy. The model is refit every `refit_every` days on the last
    `window` returns; between refits the filter runs with fixed parameters, so sigma2[t+1] uses returns up to t.
    GARCH forecasts close-to-close variance, while the Garman-Klass proxy leaves out the overnight gap, so each
    forecast is multiplied by the ratio of the average proxy to the average GARCH variance over the previous
    `scale_window` days (1 when the proxy is the squared return). Index: the day the forecast is for."""
    rr = r.to_numpy()
    pv = proxy.reindex(r.index).to_numpy()
    T = len(rr)
    out = np.full(T, np.nan)
    sq = np.nanmean(np.abs(pv / np.where(rr ** 2 > 0, rr ** 2, np.nan) - 1)) < 1e-9
    t0 = first
    while t0 < T - 1:
        lo = max(0, t0 - window)
        x = rr[lo:t0 + 1]
        x = x[np.isfinite(x)]
        if len(x) < 250:
            t0 += refit_every
            continue
        p = fit_garch(x)
        seg_end = min(T - 1, t0 + refit_every)
        hist = rr[lo:seg_end + 1]
        mu = np.nanmean(x)
        h = np.nan_to_num(hist - mu)
        s2 = garch_variance(np.r_[h, 0.0], p["omega"], p["alpha"], p["beta"],
                            init=float(np.var(x)))  # s2[i] uses h[:i]; started from the training variance
        fitted = s2[:-1]
        for t in range(t0, seg_end):
            i = t - lo
            f = s2[i + 1]
            if sq:
                c = 1.0
            else:
                a = max(0, i - scale_window + 1)
                num, den = pv[lo + a:lo + i + 1], fitted[a:i + 1]
                ok = np.isfinite(num) & np.isfinite(den)
                c = num[ok].mean() / den[ok].mean() if ok.sum() > 20 else 1.0
            out[t + 1] = c * f
        t0 = seg_end
    return pd.Series(out, index=r.index, name="GARCH(1,1)")


def har_forecasts(proxy: pd.Series, first: int, refit_every: int = 22, window: int = 1000) -> pd.Series:
    """One-day-ahead HAR forecasts (Corsi 2009): proxy[t+1] on a constant and the proxy's 1-, 5- and 22-day averages
    at t, by least squares on the last `window` days, refit every `refit_every` days. Index: the target day."""
    v = proxy.to_numpy(dtype=float)
    s = pd.Series(v)
    X = np.column_stack([np.ones(len(v)), v, s.rolling(5).mean().to_numpy(), s.rolling(22).mean().to_numpy()])
    y = np.r_[v[1:], np.nan]                      # y[t] = proxy[t+1]
    T = len(v)
    out = np.full(T, np.nan)
    b = None
    for t in range(first, T - 1):
        if b is None or (t - first) % refit_every == 0:
            lo = max(0, t - window)
            Xa, ya = X[lo:t], y[lo:t]           # rows up to t-1, targets up to t: known at t
            ok = np.isfinite(Xa).all(axis=1) & np.isfinite(ya)
            if ok.sum() > 100:
                b, *_ = np.linalg.lstsq(Xa[ok], ya[ok], rcond=None)
                floor = np.nanmin(ya[ok][ya[ok] > 0]) if (ya[ok] > 0).any() else 1e-10
        if b is not None and np.isfinite(X[t]).all():
            out[t + 1] = max(float(X[t] @ b), floor)
    return pd.Series(out, index=proxy.index, name="HAR")


def smearing_exp(log_forecast: pd.Series, proxy: pd.Series, window: int = 500) -> pd.Series:
    """Turn forecasts of log variance into variance: exp(f) times Duan's smearing factor, the average of
    exp(log proxy - f) over the previous `window` days (known when the forecast is made)."""
    lf = log_forecast.to_numpy(dtype=float)
    lp = np.log(proxy.reindex(log_forecast.index).to_numpy(dtype=float))
    e = np.exp(lp - lf)
    out = np.full(len(lf), np.nan)
    for i in range(len(lf)):
        if not np.isfinite(lf[i]):
            continue
        past = e[max(0, i - window):i]
        past = past[np.isfinite(past)]
        c = past.mean() if len(past) >= 20 else 1.0
        out[i] = math.exp(lf[i]) * c
    return pd.Series(out, index=log_forecast.index)


# ---------------------------------------------------------------------------
# Losses and tests
# ---------------------------------------------------------------------------


def qlike(proxy, forecast) -> np.ndarray:
    f = np.asarray(forecast, float)
    return np.log(f) + np.asarray(proxy, float) / f


def mse(proxy, forecast) -> np.ndarray:
    return (np.asarray(proxy, float) - np.asarray(forecast, float)) ** 2


def _nw_var(x: np.ndarray, lags: int) -> float:
    x = x - x.mean()
    n = len(x)
    v = x @ x / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / n
    return v


def dm_test(loss_a, loss_b, lags: int = 5) -> dict:
    """Diebold-Mariano on any loss. d = loss_a - loss_b; a positive t means b has the lower average loss."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    if len(d) < 30:
        return {"t": np.nan, "p": np.nan, "n": len(d), "mean_diff": np.nan}
    from .stats import normal_sf
    v = _nw_var(d, lags)
    if not v > 0:
        return {"t": np.nan, "p": np.nan, "n": len(d), "mean_diff": float(d.mean())}
    t = d.mean() / math.sqrt(v / len(d))
    return {"t": float(t), "p": float(2 * normal_sf(abs(t))), "n": len(d), "mean_diff": float(d.mean())}


def giacomini_white(loss_a, loss_b) -> dict:
    """Giacomini and White (2006) one-step conditional test with instruments h_t = (1, d_t): H0 E[d_{t+1} | F_t] = 0.
    Wald statistic n Zbar' S^-1 Zbar ~ chi2(2), with Z_t = h_t d_{t+1}. Also returns the unconditional version
    (constant only), which is a Diebold-Mariano test valid for rolling estimation."""
    from scipy import stats
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    if len(d) < 30:
        return {"stat": np.nan, "p": np.nan, "p_unconditional": np.nan, "n": len(d)}
    Z = np.column_stack([np.ones(len(d) - 1), d[:-1]]) * d[1:, None]
    n = len(Z)
    zbar = Z.mean(axis=0)
    S = (Z - zbar).T @ (Z - zbar) / n
    stat = float(n * zbar @ np.linalg.solve(S, zbar))
    u = float(n * zbar[0] ** 2 / S[0, 0])
    return {"stat": stat, "p": float(stats.chi2.sf(stat, 2)), "p_unconditional": float(stats.chi2.sf(u, 1)),
            "n": n, "mean_diff": float(d.mean())}


def daily_rank_ic(forecast: pd.DataFrame, realized: pd.DataFrame, min_assets: int = 4) -> pd.Series:
    """Spearman rank correlation across assets between forecast and realized returns, one value per day."""
    f, r = forecast.align(realized, join="inner")
    vals = {}
    for d in f.index:
        a, b = f.loc[d], r.loc[d]
        ok = a.notna() & b.notna()
        if ok.sum() >= min_assets and a[ok].nunique() > 1:
            vals[d] = a[ok].rank().corr(b[ok].rank())
    return pd.Series(vals, dtype=float)


# ---------------------------------------------------------------------------
# Value at risk
# ---------------------------------------------------------------------------


def var_fhs(ret: pd.Series, var_forecast: pd.Series, alpha: float = 0.01, window: int = 1000,
            min_obs: int = 250) -> pd.Series:
    """One-day VaR (a positive loss threshold) by filtered historical simulation: the alpha-quantile of the past
    `window` standardized returns r_s / sqrt(F_s), scaled by sqrt(F_t+1). Using standardized returns also absorbs
    any difference in level between the variance proxy and close-to-close returns. Index: the day it is for."""
    r = ret.to_numpy(dtype=float)
    F = var_forecast.reindex(ret.index).to_numpy(dtype=float)
    z = r / np.sqrt(F)
    out = np.full(len(r), np.nan)
    for t in range(len(r)):
        if not np.isfinite(F[t]):
            continue
        past = z[max(0, t - window):t]
        past = past[np.isfinite(past)]
        if len(past) >= min_obs:
            out[t] = -np.quantile(past, alpha) * math.sqrt(F[t])
    return pd.Series(out, index=ret.index)


# ---------------------------------------------------------------------------
# Synthetic paths and stylized facts
# ---------------------------------------------------------------------------


def acf(x: np.ndarray, lags) -> np.ndarray:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)] - np.nanmean(x)
    d = x @ x
    return np.array([(x[k:] @ x[:-k]) / d for k in lags])


def stylized_facts(r: np.ndarray) -> dict:
    """Excess kurtosis, lag-1 autocorrelation of returns, the average autocorrelation of absolute returns at lags
    1-20 (volatility clustering) and the correlation of today's return with tomorrow's absolute return (leverage)."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    m, s = r.mean(), r.std()
    kurt = float(((r - m) ** 4).mean() / s ** 4 - 3)
    return {"excess_kurtosis": kurt, "acf_r1": float(acf(r, [1])[0]),
            "acf_abs_1_20": float(acf(np.abs(r), range(1, 21)).mean()),
            "leverage": float(np.corrcoef(r[:-1], np.abs(r[1:]))[0, 1])}


def garch_t_paths(r: np.ndarray, n_paths: int = 100, n_days: int = 252, seed: int = 0) -> np.ndarray:
    """Return paths from a Student-t GARCH(1,1) fitted to `r`, each started at the last filtered variance."""
    p = fit_garch(r, dist="t")
    mu = float(np.mean(r))
    s2 = garch_variance(np.r_[r - mu, 0.0], p["omega"], p["alpha"], p["beta"])[-1]
    nu = p["nu"] if np.isfinite(p["nu"]) else 8.0
    rng = np.random.default_rng(seed)
    out = np.zeros((n_paths, n_days))
    for i in range(n_paths):
        v = s2
        for t in range(n_days):
            e = math.sqrt(v) * rng.standard_t(nu) * math.sqrt((nu - 2) / nu)
            out[i, t] = mu + e
            v = p["omega"] + p["alpha"] * e ** 2 + p["beta"] * v
    return out


def real_windows(r: np.ndarray, n_days: int = 252, step: int = 63) -> np.ndarray:
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    return np.array([r[i:i + n_days] for i in range(0, len(r) - n_days + 1, step)])


# ---------------------------------------------------------------------------
# Kronos (optional: clone https://github.com/shiyu-coder/Kronos and add it to the Python path)
# ---------------------------------------------------------------------------


class ModelUnavailable(RuntimeError):
    pass


class KronosForecaster:
    """Kronos (Shi et al. 2025) via the classes in its GitHub repository: KronosTokenizer, Kronos and
    KronosPredictor. Written for the interface in the repository's README (predict and predict_batch with df,
    x_timestamp, y_timestamp, pred_len, T, top_p, sample_count); check the README if it fails."""

    name = "Kronos-small"

    def __init__(self, repo_dir: str | None = None, model_id: str = "NeoQuasar/Kronos-small",
                 tokenizer_id: str = "NeoQuasar/Kronos-Tokenizer-base", context: int = 512, samples: int = 10,
                 device: str = "cpu"):
        import sys
        if repo_dir:
            sys.path.insert(0, str(Path(repo_dir).resolve()))
        try:
            from model import Kronos, KronosPredictor, KronosTokenizer
        except ImportError as e:
            raise ModelUnavailable("Kronos: clone https://github.com/shiyu-coder/Kronos, install its requirements "
                                   f"and pass --kronos-dir PATH ({e})") from e
        tok = KronosTokenizer.from_pretrained(tokenizer_id)
        mdl = Kronos.from_pretrained(model_id)
        try:
            self.pred = KronosPredictor(mdl, tok, device=device, max_context=context)
        except TypeError:
            self.pred = KronosPredictor(mdl, tok, max_context=context)
        self.context, self.samples = context, samples

    @staticmethod
    def _frame(bars: pd.DataFrame) -> pd.DataFrame:
        df = bars[["open", "high", "low", "close", "volume"]].copy()
        df["amount"] = df["close"] * df["volume"]
        return df.reset_index(drop=True)

    def next_bars(self, histories: list[pd.DataFrame]) -> list[pd.Series]:
        """The next day's predicted bar for each history (the average of `samples` sampled paths)."""
        dfs = [self._frame(h.iloc[-self.context:]) for h in histories]
        xts = [pd.Series(h.index[-self.context:]) for h in histories]
        yts = [pd.Series([h.index[-1] + pd.tseries.offsets.BDay(1)]) for h in histories]
        if hasattr(self.pred, "predict_batch") and len({len(d) for d in dfs}) == 1:
            res = self.pred.predict_batch(df_list=dfs, x_timestamp_list=xts, y_timestamp_list=yts, pred_len=1,
                                          T=1.0, top_p=0.9, sample_count=self.samples, verbose=False)
        else:
            res = [self.pred.predict(df=d, x_timestamp=x, y_timestamp=y, pred_len=1, T=1.0, top_p=0.9,
                                     sample_count=self.samples) for d, x, y in zip(dfs, xts, yts)]
        return [r.iloc[0] for r in res]

    def paths(self, history: pd.DataFrame, n_paths: int = 20, n_days: int = 252, seed: int = 0) -> np.ndarray:
        """`n_paths` sampled one-year paths of daily log returns, each from one sampled future (sample_count=1)."""
        import torch
        df = self._frame(history.iloc[-self.context:])
        xt = pd.Series(history.index[-self.context:])
        yt = pd.Series(pd.bdate_range(history.index[-1] + pd.tseries.offsets.BDay(1), periods=n_days))
        last = float(history["close"].iloc[-1])
        out = np.zeros((n_paths, n_days))
        for i in range(n_paths):
            torch.manual_seed(seed + i)
            p = self.pred.predict(df=df, x_timestamp=xt, y_timestamp=yt, pred_len=n_days, T=1.0, top_p=0.9,
                                  sample_count=1)
            c = np.r_[last, p["close"].to_numpy(dtype=float)]
            out[i] = np.diff(np.log(c))
        return out


class BarStandIn:
    """TEST DOUBLE, NOT KRONOS: predicts tomorrow's bar as today's close with today's range scaled by the HAR-style
    average range of the last 22 days, and simulates paths by resampling past returns in blocks. It lets the bar
    pipeline run where Kronos is not installed."""

    name = "Bar stand-in (not Kronos)"
    context = 512

    def next_bars(self, histories):
        out = []
        for h in histories:
            c = float(h["close"].iloc[-1])
            rng_ = np.log(h["high"] / h["low"]).iloc[-22:].mean()
            drift = float(np.log(h["close"]).diff().iloc[-5:].mean())
            out.append(pd.Series({"open": c, "high": c * math.exp(rng_ / 2), "low": c * math.exp(-rng_ / 2),
                                  "close": c * math.exp(drift)}))
        return out

    def paths(self, history, n_paths=20, n_days=252, seed=0):
        r = np.diff(np.log(history["close"].to_numpy(dtype=float)))[-750:]
        rng = np.random.default_rng(seed)
        out = np.zeros((n_paths, n_days))
        for i in range(n_paths):
            path = []
            while len(path) < n_days:
                s = rng.integers(0, len(r) - 20)
                path.extend(r[s:s + 20])
            out[i] = path[:n_days]
        return out
