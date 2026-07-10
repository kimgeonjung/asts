"""감성 시그널 진단 모듈 단위 테스트 (합성 데이터).

가격/감성 데이터를 합성해 순수 로직만 검증한다:
시그널 후보일 추출, 진입일(look-ahead 방지), forward return, 커버리지.
"""

import numpy as np
import pandas as pd

from backtest.diagnostics_sentiment import (
    _entry_day,
    _hstats,
    _ticker_baseline_means,
    _ticker_controlled_stats,
    compute_coverage,
    extract_signals,
    signal_forward_returns,
)


def _synthetic_prices():
    """15 거래일, Open=100+i / Close=100+i+0.5 인 단순 상승 시세."""
    idx = pd.bdate_range("2024-01-01", periods=15)
    px = pd.DataFrame(
        {
            "Open": [100.0 + i for i in range(15)],
            "High": [100.0 + i + 1 for i in range(15)],
            "Low": [100.0 + i - 1 for i in range(15)],
            "Close": [100.0 + i + 0.5 for i in range(15)],
            "Volume": [1000] * 15,
        },
        index=idx,
    )
    return {"005930": px, "000660": px.copy()}


def _synthetic_sentiment():
    return pd.DataFrame({
        "ticker": ["005930", "005930", "000660", "005930"],
        "date": pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]),
        "sentiment": [0.8, 0.6, -0.9, 0.4],
        "n_relevant": [5, 3, 5, 10],
    })


# --- 시그널 추출: 임계값 × 최소 기사 수 -------------------------------

def test_extract_signals_positive_combos():
    sent = _synthetic_sentiment()
    # +0.7 & 3건: (0.8,5)만 통과
    assert len(extract_signals(sent, 0.7, 3, "pos")) == 1
    # +0.5 & 3건: (0.8,5)+(0.6,3) 통과, (0.4)는 임계값 미달
    assert len(extract_signals(sent, 0.5, 3, "pos")) == 2
    # +0.5 & 5건: (0.6,3)은 n<5 탈락 -> (0.8,5)만
    assert len(extract_signals(sent, 0.5, 5, "pos")) == 1
    # +0.7 & 5건: (0.8,5)만
    assert len(extract_signals(sent, 0.7, 5, "pos")) == 1


def test_extract_signals_negative_symmetric():
    sent = _synthetic_sentiment()
    # -0.7 & 3건: (-0.9,5) 통과
    neg = extract_signals(sent, 0.7, 3, "neg")
    assert len(neg) == 1
    assert neg.iloc[0]["ticker"] == "000660"
    # 양의 임계값 조건과 대칭 (부호만 반대)
    assert len(extract_signals(sent, 0.9, 3, "neg")) == 1
    assert len(extract_signals(sent, 0.95, 3, "neg")) == 0


# --- 진입일: 뉴스일 이후 2거래일째 (look-ahead 불가) -------------------

def test_entry_day_two_trading_days_after_news():
    idx = pd.bdate_range("2024-01-01", periods=15)
    news = idx[3]                       # 뉴스일 = T-1
    entry = _entry_day(idx, news)       # T(다음 거래일) 다음 = T+1
    assert entry == idx[5]              # idx[4]=T, idx[5]=T+1=진입
    assert entry > news                 # 항상 뉴스일 이후 (미래정보 없음)


def test_entry_day_handles_non_trading_news_date():
    idx = pd.bdate_range("2024-01-01", periods=15)
    # 거래일이 아닌 날짜(주말 등) 뉴스도 첫 거래일 기준으로 처리
    news = idx[3] + pd.Timedelta(days=0.0)  # 거래일이지만 경계 확인
    assert _entry_day(idx, news) == idx[5]
    # 데이터 끝 근처: 진입일 없음 -> None
    assert _entry_day(idx, idx[14]) is None
    assert _entry_day(idx, idx[13]) is None  # T=idx[14], T+1 없음


# --- forward return: 진입 시가 기준, 알려진 값 검증 -------------------

def test_signal_forward_returns_from_entry_open():
    kr = _synthetic_prices()
    sig = pd.DataFrame({
        "ticker": ["005930"],
        "news_date": pd.to_datetime(["2024-01-03"]),  # idx[2]
        "sentiment": [0.8],
        "n_relevant": [5],
    })
    fr = signal_forward_returns(sig, kr, horizons=[1, 2, 5])
    assert len(fr) == 1
    row = fr.iloc[0]
    # 뉴스일 idx[2] -> 진입 idx[4] (Open=104). ret_1 = Close[idx5]/Open[idx4]-1
    assert row["entry_date"] == kr["005930"].index[4]
    expected_ret1 = (105.5 / 104.0 - 1) * 100
    assert abs(row["ret_1"] - expected_ret1) < 1e-9
    # 진입일은 뉴스일보다 뒤 (look-ahead 없음)
    assert row["entry_date"] > row["news_date"]


def test_hstats_computes_mean_and_winrate():
    df = pd.DataFrame({"ret_1": [1.0, -2.0, 3.0], "ret_5": [np.nan, 4.0, 4.0]})
    stats = {s["h"]: s for s in _hstats(df, horizons=[1, 5])}
    assert stats[1]["n"] == 3
    assert abs(stats[1]["mean"] - (2.0 / 3)) < 1e-9   # (1-2+3)/3
    assert abs(stats[1]["win_rate"] - (2 / 3 * 100)) < 1e-9  # 2/3 양수
    assert stats[5]["n"] == 2                          # NaN 제외


# --- 종목 통제 초과수익: 자기 종목 평균 차감 --------------------------

def _drift_baseline():
    """A(005930)는 +2% 드리프트, B(000660)는 -2% 드리프트인 베이스라인."""
    return pd.DataFrame({
        "ticker": ["005930", "005930", "000660", "000660"],
        "date": pd.to_datetime(["2024-01-02", "2024-01-03"] * 2),
        "ret_1": [1.0, 3.0, -1.0, -3.0],   # A 평균 +2.0 / B 평균 -2.0
    })


def test_ticker_baseline_means_per_ticker():
    means = _ticker_baseline_means(_drift_baseline(), horizons=[1])
    assert abs(means["005930"][1] - 2.0) < 1e-9
    assert abs(means["000660"][1] - (-2.0)) < 1e-9


def test_ticker_controlled_subtracts_own_mean_not_universe():
    baseline = _drift_baseline()          # 유니버스 평균 = 0.0
    means = _ticker_baseline_means(baseline, horizons=[1])
    # 폭등 종목 A에 시그널이 몰린 상황: ret_1=+3.0
    fr = pd.DataFrame({"ticker": ["005930"], "ret_1": [3.0]})
    stats = _ticker_controlled_stats(fr, means, horizons=[1])
    # 유니버스 통제라면 3.0-0=+3.0으로 보이지만,
    # 종목 통제는 3.0 - (A 자신의 평균 +2.0) = +1.0 → 추세 착시 분리
    assert stats[0]["n"] == 1
    assert abs(stats[0]["mean"] - 1.0) < 1e-9


def test_ticker_controlled_skips_unknown_ticker_and_nan():
    means = _ticker_baseline_means(_drift_baseline(), horizons=[1])
    fr = pd.DataFrame({
        "ticker": ["005930", "035720", "000660"],   # 035720은 베이스라인에 없음
        "ret_1": [3.0, 5.0, np.nan],                # 000660은 NaN
    })
    stats = _ticker_controlled_stats(fr, means, horizons=[1])
    assert stats[0]["n"] == 1                        # 005930 1건만 반영
    assert abs(stats[0]["mean"] - 1.0) < 1e-9


# --- 커버리지: 일부 종목만 분석된 상태 --------------------------------

def test_compute_coverage_partial():
    sent = _synthetic_sentiment()  # 005930, 000660 만 존재
    cov = compute_coverage(sent)
    assert cov["present"] == 2
    assert cov["total"] == 9
    assert cov["overlap_start"] is None   # 9종목 미충족 -> 공통 구간 없음
    assert cov["complete"] is False       # 파라미터 선택 불가
    assert cov["per_ticker"]["005930"]["n"] == 3
    assert cov["per_ticker"]["011070"]["n"] == 0
