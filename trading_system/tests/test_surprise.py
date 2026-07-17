"""가설 A 서프라이즈 계산 테스트 (합성 데이터).

look-ahead 차단이 최우선 검증 대상이다.
"""

import numpy as np
import pandas as pd

from strategy.surprise import MIN_BASELINE_OBS, compute_surprise


def _sent(rows):
    """(ticker, date, sentiment, n_relevant) 리스트 -> DataFrame."""
    return pd.DataFrame(rows, columns=["ticker", "date", "sentiment", "n_relevant"])


def _series(ticker, sentiments, start="2024-01-01", n_relevant=3):
    """한 종목의 연속 관측 시계열(모두 relevant)."""
    dates = pd.bdate_range(start, periods=len(sentiments))
    return [(ticker, d.strftime("%Y-%m-%d"), s, n_relevant)
            for d, s in zip(dates, sentiments)]


# --- 1. look-ahead 차단 (가장 중요) -----------------------------------

def test_baseline_excludes_current_day():
    # 6개 관측. 마지막 날의 sentiment를 극단값으로 바꿔도 그날 baseline은 불변이어야
    base_rows = _series("005930", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    out1 = compute_surprise(_sent(base_rows), k=5)
    b1 = out1.iloc[-1]["baseline"]

    spiked = base_rows[:-1] + [(base_rows[-1][0], base_rows[-1][1], 9.9, 3)]
    out2 = compute_surprise(_sent(spiked), k=5)
    b2 = out2.iloc[-1]["baseline"]

    assert b1 == b2                    # 당일 감성은 자기 baseline에 안 들어감
    # baseline = 직전 5개(0.1~0.5) 평균 = 0.3
    assert abs(b1 - 0.3) < 1e-9
    # surprise는 당일 감성으로 계산되므로 바뀜 (0.6-0.3=0.3 vs 9.9-0.3=9.6)
    assert abs(out1.iloc[-1]["surprise"] - 0.3) < 1e-9
    assert abs(out2.iloc[-1]["surprise"] - 9.6) < 1e-9


def test_first_observation_has_no_baseline():
    out = compute_surprise(_sent(_series("005930", [0.5, 0.6])), k=5)
    first = out.iloc[0]
    assert pd.isna(first["baseline"])          # 과거 관측 0개
    assert first["n_obs_baseline"] == 0
    assert first["valid_baseline"] == False


# --- 2. 최소 관측 5회 미만 -> valid_baseline=False --------------------

def test_valid_baseline_requires_5_past_obs():
    out = compute_surprise(_sent(_series("005930", [0.1] * 8)), k=10)
    # 위치 0~4 (과거 0~4회) -> False, 위치 5~ (과거 5회+) -> True
    valid = out["valid_baseline"].tolist()
    assert valid[:MIN_BASELINE_OBS] == [False] * MIN_BASELINE_OBS
    assert all(valid[MIN_BASELINE_OBS:])
    assert out.iloc[MIN_BASELINE_OBS]["n_obs_baseline"] == MIN_BASELINE_OBS


# --- 3. K=5 vs K=10 baseline 차이 -------------------------------------

def test_k5_vs_k10_baseline_differs():
    # 12개 관측: 앞 6개 0.0, 뒤 6개 1.0. 12번째(idx 11) 시점 baseline 비교
    sentiments = [0.0] * 6 + [1.0] * 6
    rows = _series("005930", sentiments)
    out5 = compute_surprise(_sent(rows), k=5).iloc[11]
    out10 = compute_surprise(_sent(rows), k=10).iloc[11]
    # 직전 관측(idx 0~10): 0*6 + 1*5
    # K=5 -> 최근 5개(모두 1.0) 평균 = 1.0
    assert abs(out5["baseline"] - 1.0) < 1e-9
    # K=10 -> 최근 10개(0*5 + 1*5) 평균 = 0.5
    assert abs(out10["baseline"] - 0.5) < 1e-9


# --- 4. 기사 없는 날은 K 윈도우에서 건너뜀 (달력일 아님) --------------

def test_non_relevant_days_skipped_in_window():
    # relevant 관측 사이에 n_relevant=0 행을 끼워 넣어도 baseline 관측 카운트에서 제외
    rows = [
        ("005930", "2024-01-01", 0.2, 3),   # obs 1
        ("005930", "2024-01-02", 9.9, 0),   # relevant 아님 -> 무시
        ("005930", "2024-01-03", 0.4, 3),   # obs 2
        ("005930", "2024-01-04", 0.6, 3),   # obs 3, baseline = mean(0.2,0.4)=0.3
    ]
    out = compute_surprise(_sent(rows), k=5)
    # n_relevant=0 행은 결과에서 제외 (relevant 관측만 반환)
    assert len(out) == 3
    assert "2024-01-02" not in out["date"].dt.strftime("%Y-%m-%d").tolist()
    last = out.iloc[-1]
    assert abs(last["baseline"] - 0.3) < 1e-9     # 9.9(비relevant)는 안 섞임
    assert last["n_obs_baseline"] == 2


def test_two_tickers_independent():
    rows = _series("005930", [0.1, 0.2, 0.3]) + _series("000660", [0.9, 0.8, 0.7])
    out = compute_surprise(_sent(rows), k=5)
    # 종목별로 독립 계산: 000660의 baseline에 005930 관측이 섞이지 않음
    s = out[out["ticker"] == "000660"].sort_values("date")
    assert abs(s.iloc[1]["baseline"] - 0.9) < 1e-9   # 000660 첫 관측만
