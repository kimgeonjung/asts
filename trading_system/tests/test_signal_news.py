"""1안 뉴스 감성 시그널 생성기 테스트 (합성 데이터).

⚠️ 실데이터 백테스트는 in-sample 선택 전 실행 금지(사전등록 오염). 여기서는
합성 sentiment/가격 데이터로 시그널 규칙·타이밍·엔진 연동만 검증한다.
"""

import pandas as pd
import pytest

from config import config
from backtest.engine import BacktestEngine
from data.collector import KR_INDEX
from strategy.common import ENTRY_LAG, entry_day
from strategy.signal_news import NewsSentimentSignal, SECTOR_MAP


IDX = pd.bdate_range("2024-01-01", periods=40)


def _flat_px(price=100.0, index=IDX):
    """정지 시세: 손절/익절/갭 어느 것도 안 걸리는 평평한 가격."""
    return pd.DataFrame(
        {"Open": price, "High": price, "Low": price, "Close": price, "Volume": 1000},
        index=index,
    )


def _data(vix_close=None):
    """kr(2종목+KOSPI) + vix 합성 data dict."""
    kr = {"005930": _flat_px(), "000270": _flat_px(), KR_INDEX: _flat_px(2500.0)}
    vix = None
    if vix_close is not None:
        vix = pd.DataFrame({"Close": vix_close}, index=IDX)
    return {"kr": kr, "vix": vix}


def _sent(rows):
    """rows: (ticker, date, sentiment, n_relevant) 리스트 -> DataFrame."""
    return pd.DataFrame(rows, columns=["ticker", "date", "sentiment", "n_relevant"])


@pytest.fixture
def default_params(monkeypatch):
    """테스트 기준 파라미터 고정 (임계값 0.5 / 최소 3건)."""
    monkeypatch.setattr(config.sentiment, "sentiment_threshold", 0.5)
    monkeypatch.setattr(config.sentiment, "min_relevant_articles", 3)


# --- 1. 임계값/기사 수 조건 충족 시그널만 생성 -------------------------

def test_only_qualifying_rows_become_signals(default_params):
    sent = _sent([
        ("005930", IDX[0], 0.6, 3),    # BUY (통과)
        ("005930", IDX[5], 0.4, 10),   # 임계값 미달
        ("005930", IDX[10], 0.9, 2),   # 기사 수 미달
        ("005930", IDX[15], -0.3, 5),  # 중립 구간
    ])
    out = NewsSentimentSignal(sentiment_df=sent).generate(_data())
    assert len(out) == 1
    assert len(out[0]["signals"]) == 1
    sig = out[0]["signals"][0]
    assert sig["action"] == "BUY"
    assert sig["ticker"] == "005930"
    assert sig["sector"] == SECTOR_MAP["005930"]
    assert sig["reason"] == "sentiment +0.60 (n=3)"


# --- 2. SELL 시그널 생성 ----------------------------------------------

def test_sell_signal_generated_symmetric(default_params):
    sent = _sent([("005930", IDX[0], -0.6, 5)])
    out = NewsSentimentSignal(sentiment_df=sent).generate(_data())
    assert len(out) == 1
    sig = out[0]["signals"][0]
    assert sig["action"] == "SELL"
    assert sig["reason"] == "sentiment -0.60 (n=5)"


# --- 3. STRONG/WEAK 분류 ----------------------------------------------

def test_strength_classification(default_params):
    sent = _sent([
        ("005930", IDX[0], 0.82, 5),    # |s|>=0.7 -> STRONG
        ("000270", IDX[5], 0.55, 5),    # STRONG 미만 -> WEAK
        ("005930", IDX[10], -0.75, 5),  # 부정도 절대값 기준 STRONG
    ])
    out = NewsSentimentSignal(sentiment_df=sent).generate(_data())
    by_reason = {s["reason"]: s["strength"] for day in out for s in day["signals"]}
    assert by_reason["sentiment +0.82 (n=5)"] == "STRONG"
    assert by_reason["sentiment +0.55 (n=5)"] == "WEAK"
    assert by_reason["sentiment -0.75 (n=5)"] == "STRONG"


# --- 4. VIX / 월 상한 필터 --------------------------------------------

def test_vix_filter_blocks_day(default_params):
    # 진입일 직전 VIX 종가 35 > 상한 30 -> 그날 시그널 무시
    news = IDX[3]
    entry = entry_day(IDX, news)              # IDX[5]
    vix = pd.Series(10.0, index=IDX)
    vix[IDX[IDX.get_loc(entry) - 1]] = 35.0   # 진입일 직전 거래일만 급등
    sent = _sent([("005930", news, 0.9, 5)])
    out = NewsSentimentSignal(sentiment_df=sent).generate(_data(vix_close=vix.values))
    assert out == []


def test_monthly_cap_event_day_unit(default_params):
    # 같은 달에 시그널 후보일 5일 -> 이벤트(날) 단위 상한 4건만 발행
    sent = _sent([("005930", IDX[i], 0.9, 5) for i in range(5)])  # 진입 IDX[2..6], 전부 1월
    out = NewsSentimentSignal(sentiment_df=sent).generate(_data())
    months = {day["date"][:7] for day in out}
    assert months == {"2024-01"}
    assert len(out) == config.risk.max_monthly_signals  # 4


# --- 5. 진입 타이밍 = 진단 공용 함수와 일치 ----------------------------

def test_entry_timing_matches_shared_function(default_params):
    news = IDX[7]
    sent = _sent([("005930", news, 0.8, 5)])
    out = NewsSentimentSignal(sentiment_df=sent).generate(_data())
    signal_date = pd.Timestamp(out[0]["date"])
    # 시그널 dict의 date == strategy.common.entry_day (진단과 동일 함수)
    assert signal_date == entry_day(IDX, news)
    assert signal_date == IDX[7 + ENTRY_LAG]      # 뉴스일 + 2거래일
    assert signal_date > news                     # look-ahead 불가


# --- 6. holding_days=10 설정 시 엔진 10일째 종가 청산 ------------------

def test_engine_time_exit_at_10_days(default_params, monkeypatch):
    monkeypatch.setattr(config.trade, "max_holding_days", 10)
    data = _data()
    sent = _sent([("005930", IDX[0], 0.9, 5)])    # 진입 IDX[2]
    signals = NewsSentimentSignal(sentiment_df=sent).generate(data)
    assert pd.Timestamp(signals[0]["date"]) == IDX[2]

    result = BacktestEngine().run(signals, data)
    log = result["trade_log"]
    assert len(log) == 1
    row = log.iloc[0]
    # 평평한 시세라 손절/익절 미발동 -> 기간만료(TIME_EXIT)로만 청산
    assert row["exit_reason"] == "TIME_EXIT"
    assert row["holding_days"] == 10
    # 매수일(IDX[2])이 1일째 -> 10일째 세션 = IDX[11] 종가 청산
    assert pd.Timestamp(row["buy_date"]) == IDX[2]
    assert pd.Timestamp(row["sell_date"]) == IDX[11]


def test_engine_time_exit_follows_config_default5(default_params, monkeypatch):
    # 대조군: 5일 설정이면 5일째(IDX[6]) 청산 — 엔진이 config를 읽는다는 검증
    monkeypatch.setattr(config.trade, "max_holding_days", 5)
    data = _data()
    signals = NewsSentimentSignal(
        sentiment_df=_sent([("005930", IDX[0], 0.9, 5)])).generate(data)
    log = BacktestEngine().run(signals, data)["trade_log"]
    assert pd.Timestamp(log.iloc[0]["sell_date"]) == IDX[6]
    assert log.iloc[0]["holding_days"] == 5


# --- 보조: 같은 (종목, 진입일) 충돌 시 |sentiment| 최대만 --------------

def test_same_entry_day_keeps_strongest(default_params):
    # 금~일 뉴스가 모두 같은 진입일로 몰리는 상황: |s| 최대(-0.9)만 채택
    fri = IDX[4]                                   # 금요일
    sat, sun = fri + pd.Timedelta(days=1), fri + pd.Timedelta(days=2)
    sent = _sent([
        ("005930", fri, 0.6, 5),
        ("005930", sat, -0.9, 5),
        ("005930", sun, 0.7, 5),
    ])
    out = NewsSentimentSignal(sentiment_df=sent).generate(_data())
    assert len(out) == 1
    assert len(out[0]["signals"]) == 1
    assert out[0]["signals"][0]["action"] == "SELL"     # -0.9가 최강
    assert out[0]["signals"][0]["reason"] == "sentiment -0.90 (n=5)"


# --- 보조: parquet 로드 경로 검증 --------------------------------------

def test_loads_from_parquet_path(default_params, tmp_path):
    p = tmp_path / "sent.parquet"
    _sent([("005930", IDX[0], 0.8, 5)]).to_parquet(p, index=False)
    out = NewsSentimentSignal(sent_path=p).generate(_data())
    assert len(out) == 1
    assert out[0]["signals"][0]["action"] == "BUY"
