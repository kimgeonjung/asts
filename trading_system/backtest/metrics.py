"""백테스팅 성과 지표 계산.

calculate_metrics(result, kospi) -> dict
- result: BacktestEngine.run 반환값 ({'daily_portfolio', 'trade_log'})
- kospi: KOSPI 지수 OHLC DataFrame (벤치마크 Buy&Hold 비교용)
"""

import numpy as np
import pandas as pd

from config import config

RISK_FREE_RATE = 0.035          # 무위험 수익률 (연 3.5%)
TRADING_DAYS_PER_YEAR = 252

# 구간별 성과 분석 구간 (약세/횡보 vs 강세)
PERIODS = [
    ("약세/횡보", pd.Timestamp("2023-06-01"), pd.Timestamp("2025-05-31")),
    ("강세", pd.Timestamp("2025-06-01"), pd.Timestamp("2026-06-01")),
]


def _window_return_pct(series: pd.Series, start, end, fallback_base=None):
    """[start, end] 구간 수익률(%). 기준가는 start 직전 값, 없으면 fallback_base 또는 구간 첫 값."""
    if series is None or series.empty:
        return None
    seg = series.loc[(series.index >= start) & (series.index <= end)].dropna()
    if seg.empty:
        return None
    prev = series.loc[series.index < start].dropna()
    base = prev.iloc[-1] if not prev.empty else (fallback_base if fallback_base else seg.iloc[0])
    if base == 0:
        return None
    return (seg.iloc[-1] / base - 1) * 100


def _trade_group_stats(trades: pd.DataFrame) -> dict:
    """거래 묶음의 (거래 수, 승률 %, 평균 수익률 %) 집계."""
    if trades.empty:
        return {"count": 0, "win_rate_pct": None, "avg_return_pct": None}
    wins = trades[trades["return_pct"] > 0]
    return {
        "count": int(len(trades)),
        "win_rate_pct": len(wins) / len(trades) * 100,
        "avg_return_pct": trades["return_pct"].mean() * 100,
    }


def calculate_metrics(result: dict, kospi: pd.DataFrame) -> dict:
    daily = result["daily_portfolio"]
    trades = result["trade_log"]
    initial = config.backtest.initial_capital

    if daily.empty:
        return {"error": "일별 포트폴리오 데이터가 비어 있습니다."}

    equity = daily["total_value"]
    start_date, end_date = equity.index[0], equity.index[-1]
    final_value = float(equity.iloc[-1])

    # 1. 총 수익률
    total_return_pct = (final_value - initial) / initial * 100

    # 2. CAGR (연환산 수익률)
    years = (end_date - start_date).days / 365.25
    cagr = (final_value / initial) ** (1 / years) - 1 if years > 0 and final_value > 0 else None

    # 3. MDD: 고점 대비 최대 낙폭 + 발생 구간
    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1
    mdd_trough_date = drawdown.idxmin()
    mdd_pct = drawdown.min() * 100
    mdd_peak_date = equity.loc[:mdd_trough_date].idxmax()

    # 4. 샤프 비율: (CAGR - 무위험) / 일별 수익률의 연환산 변동성
    #    주의: 현금 비중이 큰 전략은 변동성이 낮아 샤프가 부풀려질 수 있음.
    #    -> 6번 거래 단위 지표(승률/손익비/Profit Factor)를 함께 참고할 것.
    daily_returns = equity.pct_change().dropna()
    ann_vol = daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = (cagr - RISK_FREE_RATE) / ann_vol if cagr is not None and ann_vol > 0 else None

    # 5. 벤치마크: 같은 기간 KOSPI Buy&Hold 수익률과 알파
    benchmark_return_pct = None
    if kospi is not None and not kospi.empty and "Close" in kospi.columns:
        kospi_close = kospi["Close"].dropna()
        window = kospi_close.loc[(kospi_close.index >= start_date) & (kospi_close.index <= end_date)]
        if len(window) >= 2:
            benchmark_return_pct = (window.iloc[-1] / window.iloc[0] - 1) * 100
    alpha_pct = (
        total_return_pct - benchmark_return_pct if benchmark_return_pct is not None else None
    )

    # 6. 거래 단위 지표
    trade_stats = {
        "count": 0, "win_rate_pct": None,
        "avg_win_pct": None, "avg_loss_pct": None, "payoff_ratio": None,
        "profit_factor": None, "exit_reason_dist": {},
    }
    if not trades.empty:
        wins = trades[trades["return_pct"] > 0]
        losses = trades[trades["return_pct"] <= 0]
        gross_profit = wins["profit"].sum()
        gross_loss = abs(losses["profit"].sum())
        avg_win = wins["return_pct"].mean() * 100 if not wins.empty else None
        avg_loss = losses["return_pct"].mean() * 100 if not losses.empty else None
        trade_stats = {
            "count": int(len(trades)),
            "win_rate_pct": len(wins) / len(trades) * 100,
            "avg_win_pct": avg_win,
            "avg_loss_pct": avg_loss,
            "payoff_ratio": (
                avg_win / abs(avg_loss)
                if avg_win is not None and avg_loss not in (None, 0)
                else None
            ),
            "profit_factor": gross_profit / gross_loss if gross_loss > 0 else None,
            "exit_reason_dist": (
                trades["exit_reason"].value_counts(normalize=True) * 100
            ).round(1).to_dict(),
        }

    # 7. 구간별 성과 (약세/횡보 vs 강세)
    kospi_close = (
        kospi["Close"].dropna()
        if kospi is not None and not kospi.empty and "Close" in kospi.columns
        else None
    )
    periods = []
    for name, p_start, p_end in PERIODS:
        in_period = (
            trades[(trades["buy_date"] >= p_start) & (trades["buy_date"] <= p_end)]
            if not trades.empty
            else trades
        )
        periods.append(
            {
                "name": name,
                "start": p_start,
                "end": p_end,
                "return_pct": _window_return_pct(equity, p_start, p_end, fallback_base=initial),
                "kospi_return_pct": _window_return_pct(kospi_close, p_start, p_end),
                **{f"trade_{k}": v for k, v in _trade_group_stats(in_period).items()},
            }
        )

    # 8. 시그널 강도별 성과 (include_weak_signals=True로 돌린 경우 WEAK도 채워짐)
    by_strength = {}
    if not trades.empty:
        for strength, group in trades.groupby("strength"):
            by_strength[strength] = _trade_group_stats(group)

    # 9. 장세별 성과 (매수 시점 KOSPI 60일선 기준 UPTREND/DOWNTREND)
    by_regime = {}
    if not trades.empty:
        for regime, group in trades.groupby("market_regime"):
            by_regime[regime] = _trade_group_stats(group)

    # 10. 갭 분해 분석 (이 전략의 핵심 검증 지표)
    #     - 시그널일 시가 갭 평균: 미국발 정보가 한국 시가에 얼마나 선반영되는지
    #     - 시가 이후 수익률 평균: 매수 체결가 -> 청산가 (비용 차감 후, 실제로 먹는 부분)
    #     해석 가이드: 갭이 크고(예: +1% 이상) 시가 이후 수익이 0 근처면
    #     엣지가 시가에 이미 소진된 것 -> 시가 진입 전략 재검토 필요.
    #     갭이 작고 시가 이후 수익이 양(+)이면 시차 정보가 아직 유효하다는 의미.
    gap_analysis = {"avg_gap_pct": None, "avg_post_open_return_pct": None, "by_strength": {}}
    if not trades.empty:
        gap_analysis["avg_gap_pct"] = trades["buy_gap_pct"].dropna().mean() * 100
        gap_analysis["avg_post_open_return_pct"] = trades["return_pct"].mean() * 100
        for strength, group in trades.groupby("strength"):
            gap_analysis["by_strength"][strength] = {
                "avg_gap_pct": group["buy_gap_pct"].dropna().mean() * 100,
                "avg_post_open_return_pct": group["return_pct"].mean() * 100,
            }

    return {
        "start_date": start_date,
        "end_date": end_date,
        "initial_capital": initial,
        "final_value": final_value,
        "total_return_pct": total_return_pct,
        "cagr_pct": cagr * 100 if cagr is not None else None,
        "mdd_pct": mdd_pct,
        "mdd_peak_date": mdd_peak_date,
        "mdd_trough_date": mdd_trough_date,
        "sharpe": sharpe,
        "benchmark_return_pct": benchmark_return_pct,
        "alpha_pct": alpha_pct,
        "trades": trade_stats,
        "periods": periods,
        "by_strength": by_strength,
        "by_regime": by_regime,
        "gap_analysis": gap_analysis,
    }
