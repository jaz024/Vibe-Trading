"""Connect reviewed India B3 inputs to B6's existing native portfolio API."""

from collections.abc import Mapping

import pandas as pd

from backtest.cross_market import FXBook
from backtest.cross_market_india import NSECalendar, make_india_sleeve
from backtest.cross_market_native import NativeSleeve


def india_portfolio_inputs(
    engine_config: dict,
    frames: dict[str, pd.DataFrame],
    targets: pd.DataFrame,
    calendar: NSECalendar,
    inr_rates: pd.Series,
    *,
    other_rates: Mapping[str, pd.Series] | None = None,
) -> tuple[NativeSleeve, FXBook]:
    """Build the India sleeve and shared FX book passed to `run_portfolio`.

    Rates are INR per USD indexed by availability time, as returned by B3 or
    supplied by a reviewed timestamped source. Bars retain the caller's
    exchange-open index and actual `close_at` times. Engine fees, target
    weights and portfolio funding remain caller-owned. No data is fetched.
    """
    quotes = dict(other_rates or {})
    if "INR" in quotes:
        raise ValueError("Supply INR rates only through inr_rates")
    if inr_rates.empty:
        raise ValueError("India portfolio requires INR-per-USD rates")
    fx = FXBook({**quotes, "INR": inr_rates})
    sleeve = make_india_sleeve(
        engine_config, frames, targets, calendar, sleeve_factory=NativeSleeve
    )
    return sleeve, fx
