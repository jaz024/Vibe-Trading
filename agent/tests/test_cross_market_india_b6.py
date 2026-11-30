"""Synthetic integration tests using the actual B3 and B6 implementations."""

from unittest.mock import patch

import pandas as pd
import pytest

from backtest.cross_market import run_portfolio
from backtest.cross_market_india import NSECalendar
from backtest.cross_market_india_b6 import india_portfolio_inputs
from backtest.engines.india_equity import IndiaEquityEngine

_SYMBOL = "INFY.NS"


def _bars(opens: list[str]) -> pd.DataFrame:
    index = pd.to_datetime(opens, utc=True)
    return pd.DataFrame(
        {
            "open": 100.0,
            "close": 100.0,
            "volume": 10_000,
            "close_at": index + pd.Timedelta("30min"),
        },
        index=index,
    )


def _target(times: list[str], values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({_SYMBOL: values}, index=pd.to_datetime(times, utc=True))


def _rates() -> pd.Series:
    return pd.Series(
        [80.0, 100.0, 120.0],
        index=pd.to_datetime(
            ["2026-11-23T00:00Z", "2026-11-26T12:00Z", "2026-11-27T00:00Z"],
            utc=True,
        ),
    )


def _run(sleeve, fx, start: str, end: str):
    return run_portfolio(
        {
            "markets": {"in": {"weight": 1.0}},
            "base_currency": "USD",
            "rebalance": "weekly",
        },
        {"in": sleeve},
        fx,
        10_000.0,
        start,
        end + "T23:59:59.999999Z",
    )


def test_filters_holiday_and_out_of_session_bars_and_accepts_muhurat() -> None:
    opens = [
        "2026-11-06T10:00Z",  # 15:30 IST, at the exclusive close boundary
        "2026-11-07T04:00Z",  # Saturday closure
        "2026-11-08T03:45Z",  # Regular open is invalid on Muhurat day
        "2026-11-08T08:50Z",  # 14:20 IST, actual Muhurat opening
        "2026-11-24T03:45Z",  # NSE holiday
    ]
    rates = pd.Series([80.0], index=pd.to_datetime(["2026-11-06T00:00Z"]))
    sleeve, fx = india_portfolio_inputs(
        {"initial_cash": 0},
        {_SYMBOL: _bars(opens)},
        _target(["2026-11-06T00:00Z"], [0.5]),
        NSECalendar("2026-11-06", "2026-11-24"),
        rates,
    )
    _run(sleeve, fx, "2026-11-06T00:00Z", "2026-11-08")
    assert list(sleeve.open_events) == [pd.Timestamp("2026-11-08T08:50Z")]
    assert [fill.timestamp for fill in sleeve.engine.fill_records] == [
        pd.Timestamp("2026-11-08T08:50Z"),
    ]


def test_native_fills_and_daily_usd_marks_with_causal_fx() -> None:
    engine_config = {
        "initial_cash": 0,
        "position_adjustment": "rebalance",
        "slippage": 0.0,
        "in_dp_charge": 12.0,
    }
    hk_rates = pd.Series([7.8], index=pd.to_datetime(["2026-11-23T00:00Z"]))
    sleeve, fx = india_portfolio_inputs(
        engine_config,
        {
            _SYMBOL: _bars(
                ["2026-11-25T03:45Z", "2026-11-26T03:45Z", "2026-11-27T03:45Z"]
            )
        },
        _target(["2026-11-25T00:00Z", "2026-11-26T19:00Z"], [0.5, 0.0]),
        NSECalendar("2026-11-24", "2026-11-27"),
        _rates(),
        other_rates={"HKD": hk_rates},
    )
    assert fx.rate("HKD", "2026-11-25T10:00Z") == 7.8
    assert fx.rate("USD", "2026-11-25T10:00Z") == 1.0
    with patch.object(
        sleeve.engine, "calc_commission", wraps=sleeve.engine.calc_commission
    ) as commission:
        result = _run(sleeve, fx, "2026-11-25T00:00Z", "2026-11-27")
    buy, sell = sleeve.engine.fill_records
    assert buy.signed_quantity > 0 > sell.signed_quantity
    native = IndiaEquityEngine(engine_config)
    assert commission.call_count >= 2
    assert buy.fee == pytest.approx(
        native.calc_commission(buy.signed_quantity, buy.execution_price, 1, True)
    )
    assert sell.fee == pytest.approx(
        native.calc_commission(-sell.signed_quantity, sell.execution_price, 1, False)
    )
    local_mark = 800_000 - buy.fee
    assert result.equity.in_local.tolist() == pytest.approx(
        [local_mark, local_mark, local_mark - sell.fee]
    )
    assert result.equity.in_usd.tolist() == pytest.approx(
        [local_mark / 80, local_mark / 100, (local_mark - sell.fee) / 120]
    )
    assert result.transfers[0]["local_per_usd"] == 80
    assert fx.rate("INR", "2026-11-26T03:45Z") == 80
    with pytest.raises(ValueError, match="Missing or stale prior FX"):
        fx.rate("INR", "2026-11-22T23:59Z")
