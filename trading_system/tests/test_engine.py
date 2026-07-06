"""backtest/engine.py 합성 데이터 검증.

기준 수치 (초기 자본 10,000,000원, position_size 15%, slippage 0.1%):
- 매수일 시가 100 -> 체결가 100 x 1.001 = 100.1
- 손절가 = 100.1 x 0.97 = 97.097
- 익절가 = 100.1 x 1.05 = 105.105
"""

import pandas as pd
import pytest

from backtest.engine import BacktestEngine
from config import config

TICKER = "005930"
SECTOR = "semiconductor"
DATES = pd.bdate_range("2024-01-02", periods=12)

FLAT = (100.0, 101.0, 99.0, 100.0)  # 손절/익절 어느 쪽도 건드리지 않는 행


def make_price_df(rows):
    """rows: 날짜 순서대로 (Open, High, Low, Close). 부족분은 마지막 행으로 채움."""
    filled = list(rows) + [rows[-1]] * (len(DATES) - len(rows))
    return pd.DataFrame(
        [{"Open": o, "High": h, "Low": l, "Close": c} for o, h, l, c in filled],
        index=DATES,
    )


def make_data(rows):
    kospi = pd.DataFrame(
        {"Open": 2500.0, "High": 2510.0, "Low": 2490.0, "Close": 2500.0}, index=DATES
    )
    return {"kr": {"KS11": kospi, TICKER: make_price_df(rows)}}


def buy_signal_on(date_idx, strength="STRONG"):
    return {
        "date": DATES[date_idx].strftime("%Y-%m-%d"),
        "signals": [
            {
                "ticker": TICKER,
                "action": "BUY",
                "strength": strength,
                "reason": "NVDA +5.0%",
                "sector": SECTOR,
            }
        ],
    }


BUY_FILL = 100.0 * (1 + 0.001)          # 100.1
STOP_PRICE = BUY_FILL * 0.97            # 97.097
TAKE_PRICE = BUY_FILL * 1.05            # 105.105


def run_engine(rows, signals):
    return BacktestEngine().run(signals, make_data(rows))


def test_intraday_stop_loss():
    """1. 장중 손절 도달 -> 손절가 체결 (슬리피지 미적용)."""
    rows = [FLAT, FLAT, (100.0, 101.0, 96.0, 98.0)]  # d2 Low 96 <= 97.097
    result = run_engine(rows, [buy_signal_on(1)])
    log = result["trade_log"]

    assert len(log) == 1
    row = log.iloc[0]
    assert row["exit_reason"] == "STOP_LOSS"
    assert row["sell_date"] == DATES[2]
    assert row["sell_price"] == pytest.approx(STOP_PRICE)


def test_stop_priority_when_both_hit():
    """2. 같은 날 익절/손절 동시 충족 -> 손절 우선 (보수적 가정)."""
    rows = [FLAT, FLAT, (100.0, 106.0, 96.0, 100.0)]  # High >= 익절가, Low <= 손절가
    result = run_engine(rows, [buy_signal_on(1)])
    log = result["trade_log"]

    assert len(log) == 1
    row = log.iloc[0]
    assert row["exit_reason"] == "STOP_LOSS"
    assert row["sell_price"] == pytest.approx(STOP_PRICE)


def test_gap_down_open_below_stop():
    """3. 갭하락 시가가 손절가 아래 -> 시가 체결 (슬리피지 적용)."""
    rows = [FLAT, FLAT, (95.0, 101.0, 94.0, 95.0)]  # d2 Open 95 <= 97.097
    result = run_engine(rows, [buy_signal_on(1)])
    log = result["trade_log"]

    assert len(log) == 1
    row = log.iloc[0]
    assert row["exit_reason"] == "GAP_STOP"
    assert row["sell_price"] == pytest.approx(95.0 * (1 - 0.001))


def test_time_exit_after_max_holding_days():
    """4. 5거래일 만료 -> 당일 종가 체결 (슬리피지 적용)."""
    rows = [FLAT]  # 전 기간 손절/익절 미발동
    result = run_engine(rows, [buy_signal_on(1)])
    log = result["trade_log"]

    assert len(log) == 1
    row = log.iloc[0]
    assert row["exit_reason"] == "TIME_EXIT"
    # 매수일(DATES[1]) 포함 5거래일째 = DATES[5]
    assert row["sell_date"] == DATES[5]
    assert row["holding_days"] == config.trade.max_holding_days
    assert row["sell_price"] == pytest.approx(100.0 * (1 - 0.001))


def test_weight_limit_skip(monkeypatch):
    """5. 종목 비중 15% 초과 매수 시도 -> 스킵."""
    monkeypatch.setattr(config.trade, "position_size_pct", 0.20)  # 20% > 종목 상한 15%
    result = run_engine([FLAT], [buy_signal_on(1)])

    assert result["trade_log"].empty
    # 매수가 전혀 일어나지 않아 현금이 초기 자본 그대로여야 함
    assert (result["daily_portfolio"]["cash"] == config.backtest.initial_capital).all()


def test_resignal_while_holding_skipped():
    """6. 보유 중 재시그널 -> 스킵 (1종목 1포지션)."""
    result = run_engine([FLAT], [buy_signal_on(1), buy_signal_on(2)])
    log = result["trade_log"]

    # 두 번째 시그널이 스킵되어 거래는 1건만 존재
    assert len(log) == 1
    assert log.iloc[0]["buy_date"] == DATES[1]
