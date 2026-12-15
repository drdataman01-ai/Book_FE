"""fintest: the analysis module for *Financial Engineering and the Evidence*.

This copy contains the parts this lab uses:

* fintest.data   - download and parse data from the Kenneth R. French Data Library
* fintest.stats  - returns, Sharpe ratios, drawdowns, Newey-West regressions
* fintest.inference - stylized facts, robust and bootstrap errors
* fintest.forecast - walk-forward forecasts, out-of-sample R2, Diebold-Mariano, scoring rules
* fintest.vol    - EWMA, GARCH and GJR models, HAR, volatility-forecast losses, a FRED reader
* fintest.risk   - VaR and expected shortfall, Kupiec and Christoffersen tests, Basel traffic light
* fintest.tsfm   - classical one-step forecasters, Chronos-Bolt and TimesFM adapters, rolling-origin evaluation
* fintest.mdfm   - daily bars, Garman-Klass variance, rolling GARCH and HAR forecasts, Giacomini-White test,
                   filtered-historical-simulation VaR, stylized facts, GARCH-t paths, the Kronos adapter
* fintest.plots  - the book's chart style

Later chapters add backtesting with costs.
"""

__version__ = "0.23.0"
