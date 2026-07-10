"""1안: 뉴스 감성 시그널 생성기.

sentiment_daily.parquet(종목×일 감성 점수)를 백테스트 엔진(backtest/engine.py)이
소비하는 시그널 형식으로 변환한다. 출력 구조는 2안(signal_us_kr.generate 형식)과
동일하므로 엔진 수정 없이 그대로 꽂힌다.

⚠️ 파라미터 미확정: 임계값/최소 기사 수/보유기간은 config.sentiment에 사전등록
   후보의 임시 기본값만 있다. in-sample(2024) 완주 후 1회 선택으로 확정하며,
   그 전에 실데이터 백테스트를 돌리는 것 자체가 사전등록 오염이므로 금지
   (main.py의 커버리지 가드가 차단, --force로만 해제).

타이밍 (진단과 공용 — strategy/common.py):
    뉴스일 D → 시그널일 T(다음 거래일) → 진입일 E(그 다음 거래일).
    엔진은 시그널 dict의 date '당일 시가'에 체결하므로, 여기서는 date=진입일 E로
    발행한다. entry_day()를 진단(diagnostics_sentiment)과 공유하므로 진단이 측정한
    수익률과 백테스트 체결 타이밍이 어긋나는 것이 구조적으로 불가능하다.

시그널 규칙:
    BUY : sentiment >= +임계값 AND n_relevant >= 최소 기사 수
    SELL: sentiment <= -임계값 AND n_relevant >= 최소 기사 수
          (엔진의 기존 SELL 처리 재사용: 당일 BUY 무시 + 보유 시 시가 조기청산)
    strength: |sentiment| >= 0.7 → STRONG, 그 외 WEAK.
          ⚠️ 1안에서 매매 필터는 임계값이고 strength는 용량-반응 분석용 '기록'이다.
          엔진의 include_weak_signals 토글이 꺼져 있으면 WEAK 매수가 걸러지므로,
          1안 백테스트 실행 경로(main.py)에서 토글을 켠다.

공통 필터 (2안과 공용/동일 규칙):
    · VIX 상한 초과 시 그날 시그널 전체 무시 (strategy.common.vix_blocked)
    · 월 시그널 상한: 이벤트(날) 단위 4건 — 2안 generate 루프와 동일한 집계
"""

import logging
from pathlib import Path

import pandas as pd

from config import config
from strategy.common import entry_day, vix_blocked
from strategy.signal_us_kr import SECTOR_MAP as _US_KR_SECTOR_MAP

logger = logging.getLogger(__name__)

SENT_PATH = Path(__file__).resolve().parent.parent / "data" / "news_processed" / "sentiment_daily.parquet"

# 2안 섹터 맵 재사용 + 1안 유니버스에만 있는 자동차 2종목 보강.
SECTOR_MAP = {**_US_KR_SECTOR_MAP, "005380": "auto", "000270": "auto"}

# 용량-반응 기록용 STRONG 경계. 진단(DOSE_BINS)의 강/약 경계(0.7)와 일치시킨다.
# 매매 필터가 아니라 거래 로그의 strength 라벨 기준이므로 탐색 대상이 아니다.
STRONG_SENTIMENT = 0.7


def _classify(sentiment: float, n_relevant: int, threshold: float, min_articles: int):
    """감성 점수 -> (action, strength). 시그널 아니면 None."""
    if n_relevant < min_articles:
        return None
    if sentiment >= threshold:
        action = "BUY"
    elif sentiment <= -threshold:
        action = "SELL"
    else:
        return None
    strength = "STRONG" if abs(sentiment) >= STRONG_SENTIMENT else "WEAK"
    return action, strength


class NewsSentimentSignal:
    """뉴스 감성 전략 (1안). 감성 점수 테이블을 거래일별 시그널 리스트로 변환."""

    def __init__(self, sentiment_df: pd.DataFrame = None, sent_path=SENT_PATH):
        """sentiment_df를 직접 주입하면 그것을 쓰고(테스트용), 없으면 parquet 로드."""
        self._df = sentiment_df
        self._path = Path(sent_path)

    def _load(self) -> pd.DataFrame:
        if self._df is not None:
            df = self._df
        elif self._path.exists():
            df = pd.read_parquet(self._path)
        else:
            logger.warning("감성 데이터 없음: %s", self._path)
            return pd.DataFrame(columns=["ticker", "date", "sentiment", "n_relevant"])
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        return df

    def generate(self, data: dict) -> list:
        """data: DataCollector.collect() 형식. 반환: 2안 generate와 동일 구조.

        [{'date': 'YYYY-MM-DD'(진입일), 'signals': [{'ticker','action','strength',
          'reason','sector'}, ...]}, ...]
        """
        kr_data = data.get("kr", {})
        vix_data = data.get("vix")
        sent = self._load()
        if sent.empty:
            return []

        threshold = config.sentiment.sentiment_threshold       # [in-sample 선택 후 확정]
        min_articles = config.sentiment.min_relevant_articles  # [in-sample 선택 후 확정]

        # 1) 조건 충족 행 -> 진입일 계산 -> 후보. 같은 (종목, 진입일)에 여러 뉴스일이
        #    겹치면(주말 기사 등) |sentiment| 최대만 채택 (2안 best_by_ticker와 동일 취지).
        best = {}
        for r in sent.itertuples(index=False):
            cls = _classify(r.sentiment, r.n_relevant, threshold, min_articles)
            if cls is None:
                continue
            px = kr_data.get(r.ticker)
            if px is None or px.empty:
                continue
            entry = entry_day(px.index, r.date)  # 진단과 공용 타이밍
            if entry is None:
                continue
            key = (r.ticker, entry)
            cur = best.get(key)
            if cur is None or abs(r.sentiment) > abs(cur["sentiment"]):
                action, strength = cls
                best[key] = {
                    "ticker": r.ticker, "entry": entry, "action": action,
                    "strength": strength, "sentiment": float(r.sentiment),
                    "n_relevant": int(r.n_relevant),
                }

        # 2) 진입일별로 묶어 날짜순 처리: VIX/월 상한(이벤트·날 단위) 필터 적용.
        by_day = {}
        for cand in best.values():
            by_day.setdefault(cand["entry"], []).append(cand)

        all_signals = []
        monthly_count = {}
        for day in sorted(by_day):
            if vix_blocked(vix_data, day):
                continue
            month_key = day.strftime("%Y-%m")
            if monthly_count.get(month_key, 0) >= config.risk.max_monthly_signals:
                continue

            ordered = sorted(by_day[day], key=lambda c: abs(c["sentiment"]), reverse=True)
            signals = [{
                "ticker": c["ticker"],
                "action": c["action"],
                "strength": c["strength"],
                "reason": f"sentiment {c['sentiment']:+.2f} (n={c['n_relevant']})",
                "sector": SECTOR_MAP.get(c["ticker"], "unknown"),
            } for c in ordered]

            monthly_count[month_key] = monthly_count.get(month_key, 0) + 1
            all_signals.append({"date": day.strftime("%Y-%m-%d"), "signals": signals})

        return all_signals
