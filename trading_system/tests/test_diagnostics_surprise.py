"""가설 A 서프라이즈 진단 모듈 테스트 (합성 데이터)."""

import pandas as pd

from backtest.diagnostics_surprise import (
    MIN_ARTICLES,
    extract_surprise_signals,
    surprise_forward_returns,
)
from strategy.common import ENTRY_LAG, entry_day
from strategy.surprise import compute_surprise

IDX = pd.bdate_range("2024-01-01", periods=40)


def _flat_px(price=100.0):
    return pd.DataFrame(
        {"Open": price, "High": price, "Low": price, "Close": price, "Volume": 1000},
        index=IDX)


def _surp_row(ticker, date, surprise, n_relevant=3, valid=True, sentiment=0.6):
    return {"ticker": ticker, "date": pd.Timestamp(date), "sentiment": sentiment,
            "n_relevant": n_relevant, "baseline": sentiment - surprise,
            "surprise": surprise, "n_obs_baseline": 5, "valid_baseline": valid}


# --- 시그널 추출: 임계값 + 최소기사수 + valid_baseline -----------------

def test_extract_requires_threshold_articles_and_valid_baseline():
    df = pd.DataFrame([
        _surp_row("005930", IDX[0], 0.4),                     # 통과 (0.4>=0.3)
        _surp_row("005930", IDX[1], 0.2),                     # 임계값 미달
        _surp_row("005930", IDX[2], 0.5, n_relevant=2),       # 기사 수 미달
        _surp_row("005930", IDX[3], 0.5, valid=False),        # baseline 미검증
    ])
    pos = extract_surprise_signals(df, threshold=0.3)
    assert len(pos) == 1
    assert pos.iloc[0]["date"] == IDX[0]


def test_extract_negative_symmetric():
    df = pd.DataFrame([
        _surp_row("005930", IDX[0], -0.4),   # 음의 서프라이즈 통과
        _surp_row("005930", IDX[1], -0.2),   # 미달
    ])
    neg = extract_surprise_signals(df, threshold=0.3, direction="neg")
    assert len(neg) == 1


def test_min_articles_default_is_3():
    assert MIN_ARTICLES == 3   # 수정안1 고정값


# --- forward return: 타이밍 공용 함수 + surprise 부착 ------------------

def test_forward_returns_use_shared_entry_and_attach_surprise():
    kr = {"005930": _flat_px()}
    sig = pd.DataFrame([_surp_row("005930", IDX[5], 0.42)])
    fr = surprise_forward_returns(sig, kr)
    assert len(fr) == 1
    row = fr.iloc[0]
    # 진입일 = 공용 entry_day (뉴스일 + 2거래일)
    assert row["entry_date"] == entry_day(IDX, IDX[5])
    assert row["entry_date"] == IDX[5 + ENTRY_LAG]
    assert row["entry_date"] > row["news_date"]      # look-ahead 없음
    # surprise 값이 forward return 결과에 붙어 있어야 (용량-반응용)
    assert abs(row["surprise"] - 0.42) < 1e-9


# --- 통합: compute_surprise → extract 파이프라인 ----------------------

def test_pipeline_from_compute_surprise():
    # 한 종목에 8개 관측(모두 relevant). 마지막에 큰 점프 → 큰 양의 서프라이즈
    sentiments = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9]
    dates = pd.bdate_range("2024-01-01", periods=8)
    df = pd.DataFrame({
        "ticker": "005930", "date": dates,
        "sentiment": sentiments, "n_relevant": 3,
    })
    surp = compute_surprise(df, k=5)
    # 마지막 관측: baseline=최근5(모두 0)=0, surprise=0.9, valid(과거7회>=5)
    pos = extract_surprise_signals(surp, threshold=0.5)
    assert len(pos) == 1
    assert pos.iloc[0]["surprise"] > 0.5
    assert bool(pos.iloc[0]["valid_baseline"]) is True
