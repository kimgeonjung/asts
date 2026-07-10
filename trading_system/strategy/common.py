"""전략 공용 헬퍼: 뉴스→진입 타이밍, 시그널 레벨 공통 필터.

⚠️ 타이밍 단일 소스 원칙: 뉴스일 → 진입일 규칙은 진단(backtest/
diagnostics_sentiment.py)과 시그널 생성(strategy/signal_news.py)이 반드시
동일해야 한다. 진단이 측정한 수익률과 백테스트가 체결하는 수익률의 타이밍이
어긋나면 진단 결과로 파라미터를 고르는 것 자체가 무효가 되므로, 두 모듈 모두
여기의 entry_day()를 import해서 쓴다 (각자 재구현 금지).
"""

import pandas as pd

from config import config

# 진입 지연(거래일): 뉴스일 D(=T-1) → 시그널일 T(다음 거래일) → 진입 E(그 다음
# 거래일) 시가. 진입일은 항상 뉴스일보다 엄격히 뒤라 look-ahead가 구조적으로 불가.
ENTRY_LAG = 2


def entry_day(trading_index, news_date, lag=ENTRY_LAG):
    """뉴스일 이후 lag거래일째 거래일(진입일)을 반환. 없으면 None.

    searchsorted(side='right')로 '뉴스일보다 엄격히 큰 첫 거래일'(=시그널일 T)을
    찾고, 거기서 (lag-1)칸 더 간 날이 진입일 E. 항상 E > news_date.
    """
    pos = trading_index.searchsorted(news_date, side="right")
    tgt = pos + (lag - 1)
    if 0 <= tgt < len(trading_index):
        return trading_index[tgt]
    return None


def vix_blocked(vix_data, as_of) -> bool:
    """직전 VIX 종가가 상한(config.risk.vix_upper_limit) 초과면 True(매매 중단).

    2안(signal_us_kr)과 1안(signal_news)이 공유하는 시그널 레벨 필터.
    as_of 이전 마지막 종가만 보므로 당일 VIX를 미리 아는 look-ahead가 없다.
    """
    if vix_data is None or vix_data.empty or "Close" not in vix_data.columns:
        return False
    prior = vix_data.loc[vix_data.index < pd.Timestamp(as_of), "Close"].dropna()
    return (not prior.empty) and prior.iloc[-1] > config.risk.vix_upper_limit
