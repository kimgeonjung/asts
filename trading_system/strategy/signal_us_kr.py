"""2안: 미국-한국 시차 연동 시그널.

전제: 미국 장 마감 후 (한국 기준 다음날 오전 9시 전), 미국 대장주의
당일 등락률을 바탕으로 연동된 한국 종목의 매매 시그널을 생성한다.

1안(뉴스 감성 분석, strategy/signal_news.py)은 API 연동이 필요해 추후 추가 예정이며,
+1.5%~+3% 구간의 '약' 매수 시그널은 1안과의 교차검증이 필요하다는 점을 reason에 남긴다.
"""

import pandas as pd

from config import config
from data.collector import CORRELATION_MAP, KR_INDEX

# 미국-한국 연동 종목의 섹터 (섹터 중복/비중 상한 체크용)
SECTOR_MAP = {
    "000660": "semiconductor",           # SK하이닉스
    "005930": "semiconductor",           # 삼성전자
    "011070": "electronics_components",  # LG이노텍
    "086520": "battery_materials",       # 에코프로
    "003670": "battery_materials",       # 포스코퓨처엠
    "035720": "internet_platform",       # 카카오
    "035420": "internet_platform",       # 네이버
}

STRONG_BUY_THRESHOLD = 0.03
WEAK_BUY_THRESHOLD = 0.015
SELL_THRESHOLD = -0.03


def _latest_return(df: pd.DataFrame, as_of: pd.Timestamp):
    """as_of(한국 기준일) 이전에 완료된 최근 미국 거래일의 등락률을 계산한다."""
    if df is None or df.empty or "Close" not in df.columns:
        return None

    prior = df.loc[df.index < as_of, "Close"].dropna()
    if len(prior) < 2:
        return None

    prev_close, latest_close = prior.iloc[-2], prior.iloc[-1]
    if prev_close == 0:
        return None

    return (latest_close - prev_close) / prev_close


def _classify(pct: float):
    """등락률 -> (action, strength). 해당 없으면 None."""
    if pct >= STRONG_BUY_THRESHOLD:
        return "BUY", "STRONG"
    if pct >= WEAK_BUY_THRESHOLD:
        return "BUY", "WEAK"
    if pct <= SELL_THRESHOLD:
        return "SELL", "STRONG"
    return None


def _sector_cap(sector: str) -> int:
    """섹터별 동시 시그널 허용 개수 (섹터 비중 상한 / 단일 종목 비중 상한)."""
    sector_limit = (
        config.risk.max_semiconductor_weight
        if sector == "semiconductor"
        else config.risk.max_sector_weight
    )
    return max(1, int(sector_limit // config.risk.max_stock_weight))


def generate_signals(date, us_data: dict, vix_data: pd.DataFrame, monthly_signal_count: int) -> dict:
    """미국 대장주 등락률을 기반으로 한국 연동 종목 시그널을 생성한다.

    Args:
        date: 시그널을 적용할 한국 거래일 (str 또는 datetime-like)
        us_data: {티커: OHLC DataFrame} (data.collector.load_us_data 형식)
        vix_data: VIX OHLC DataFrame (data.collector.load_vix_data 형식)
        monthly_signal_count: 이번 달에 이미 발생한 시그널 개수

    Returns:
        {'date': 'YYYY-MM-DD', 'signals': [{'ticker', 'action', 'strength', 'reason', 'sector'}, ...]}
    """
    kr_date = pd.Timestamp(date)
    result = {"date": kr_date.strftime("%Y-%m-%d"), "signals": []}

    # 규칙 3: VIX 상한 초과 시 전체 시그널 무시
    if vix_data is not None and not vix_data.empty:
        vix_prior = vix_data.loc[vix_data.index < kr_date, "Close"].dropna()
    else:
        vix_prior = pd.Series(dtype=float)
    if not vix_prior.empty and vix_prior.iloc[-1] > config.risk.vix_upper_limit:
        return result

    # 규칙 4: 월 최대 시그널 횟수 제한
    remaining_slots = config.risk.max_monthly_signals - monthly_signal_count
    if remaining_slots <= 0:
        return result

    # 규칙 1, 2: 미국 대장주 등락률 계산 및 시그널 강도 분류
    candidates = []
    for us_ticker, kr_tickers in CORRELATION_MAP.items():
        pct = _latest_return(us_data.get(us_ticker), kr_date)
        if pct is None:
            continue

        classification = _classify(pct)
        if classification is None:
            continue

        action, strength = classification
        reason = f"{us_ticker} {pct * 100:+.1f}%"
        if strength == "WEAK":
            reason += " (1안 뉴스 교차검증 필요)"

        for kr_ticker in kr_tickers:
            candidates.append(
                {
                    "ticker": kr_ticker,
                    "action": action,
                    "strength": strength,
                    "reason": reason,
                    "sector": SECTOR_MAP.get(kr_ticker, "unknown"),
                    "_pct": pct,
                }
            )

    # 규칙 5-1: 동일 종목에 여러 시그널이 겹치면 등락률이 더 큰(강한) 시그널만 채택
    best_by_ticker = {}
    for candidate in candidates:
        current = best_by_ticker.get(candidate["ticker"])
        if current is None or abs(candidate["_pct"]) > abs(current["_pct"]):
            best_by_ticker[candidate["ticker"]] = candidate

    ordered = sorted(best_by_ticker.values(), key=lambda c: abs(c["_pct"]), reverse=True)

    # 규칙 5-2: 섹터 중복 매수 방지 + 섹터별 비중 상한, 규칙 4의 남은 횟수만큼만 채택
    sector_counts = {}
    final_signals = []
    for candidate in ordered:
        if len(final_signals) >= remaining_slots:
            break

        sector = candidate["sector"]
        if candidate["action"] == "BUY":
            if sector_counts.get(sector, 0) >= _sector_cap(sector):
                continue
            sector_counts[sector] = sector_counts.get(sector, 0) + 1

        candidate = {k: v for k, v in candidate.items() if k != "_pct"}
        final_signals.append(candidate)

    result["signals"] = final_signals
    return result


class UsKrLinkedSignal:
    """미국-한국 시차 연동 전략 (2안). 거래일별로 generate_signals를 적용한다."""

    def generate(self, data: dict) -> list:
        """data: DataCollector.collect() 형식의 {'kr', 'us', 'vix', 'correlation_map'} 딕셔너리."""
        us_data = data.get("us", {})
        vix_data = data.get("vix")
        kospi = data.get("kr", {}).get(KR_INDEX)

        if kospi is None or kospi.empty:
            return []

        monthly_count = {}
        all_signals = []
        for kr_date in kospi.index.sort_values():
            month_key = kr_date.strftime("%Y-%m")
            count = monthly_count.get(month_key, 0)

            daily = generate_signals(kr_date, us_data, vix_data, count)
            if daily["signals"]:
                monthly_count[month_key] = count + len(daily["signals"])
                all_signals.append(daily)

        return all_signals
