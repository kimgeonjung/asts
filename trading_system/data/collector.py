"""FinanceDataReader 기반 한국/미국 주가 데이터 수집 및 로컬 캐싱."""

from pathlib import Path

import FinanceDataReader as fdr
import pandas as pd

from config import config

CACHE_DIR = Path(__file__).resolve().parent / "cache"

# 한국 종목: 종목명 -> 종목코드
KR_TICKERS = {
    "삼성전자": "005930",
    "SK하이닉스": "000660",
    "LG이노텍": "011070",
    "에코프로": "086520",
    "포스코퓨처엠": "003670",
    "카카오": "035720",
    "네이버": "035420",
    "현대차": "005380",
    "기아": "000270",
}

KR_INDEX = "KS11"  # 코스피 지수

# 미국 대장주
US_TICKERS = ["NVDA", "AAPL", "TSLA", "META", "GOOGL"]

# FinanceDataReader 지수 코드 (Yahoo Finance ^VIX, ^GSPC 에 대응)
VIX_TICKER = "VIX"
SP500_TICKER = "US500"

# 미국 대장주 -> 연동 한국 종목코드 매핑
CORRELATION_MAP = {
    "NVDA": ["000660", "005930"],   # 엔비디아 -> SK하이닉스, 삼성전자
    "AAPL": ["011070"],             # 애플 -> LG이노텍
    "TSLA": ["086520", "003670"],   # 테슬라 -> 에코프로, 포스코퓨처엠
    "META": ["035720", "035420"],   # 메타 -> 카카오, 네이버
    "GOOGL": ["035720", "035420"],  # 구글 -> 카카오, 네이버
}


def _fetch(symbol: str, cache_name: str, start, end) -> pd.DataFrame:
    """캐시가 있으면 캐시를 읽고, 없으면 FinanceDataReader로 수집 후 캐싱한다.

    수집 실패 시 에러 메시지만 출력하고 빈 DataFrame을 반환하여
    전체 파이프라인이 중단되지 않도록 한다.
    """
    cache_file = CACHE_DIR / f"{cache_name}.csv"

    if cache_file.exists():
        return pd.read_csv(cache_file, index_col=0, parse_dates=True)

    try:
        df = fdr.DataReader(symbol, start, end)
    except Exception as exc:
        print(f"[collector] '{cache_name}'({symbol}) 데이터 수집 실패: {exc}")
        return pd.DataFrame()

    if df.empty:
        print(f"[collector] '{cache_name}'({symbol}) 수집 결과가 비어 있습니다.")
        return df

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_file)
    return df


def load_kr_data(start=None, end=None) -> dict:
    """코스피 지수 + 한국 종목 데이터를 로드한다.

    Returns:
        dict[str, pd.DataFrame]: 키는 종목코드 (코스피 지수는 'KS11')
    """
    start = start or config.backtest.start_date
    end = end or config.backtest.end_date

    data = {KR_INDEX: _fetch(KR_INDEX, KR_INDEX, start, end)}
    for code in KR_TICKERS.values():
        data[code] = _fetch(code, code, start, end)
    return data


def load_us_data(start=None, end=None) -> dict:
    """미국 대장주 + S&P500 데이터를 로드한다.

    Returns:
        dict[str, pd.DataFrame]: 키는 티커 (S&P500은 'US500')
    """
    start = start or config.backtest.start_date
    end = end or config.backtest.end_date

    data = {SP500_TICKER: _fetch(SP500_TICKER, SP500_TICKER, start, end)}
    for ticker in US_TICKERS:
        data[ticker] = _fetch(ticker, ticker, start, end)
    return data


def load_vix_data(start=None, end=None) -> pd.DataFrame:
    """VIX 지수 데이터를 로드한다."""
    start = start or config.backtest.start_date
    end = end or config.backtest.end_date
    return _fetch(VIX_TICKER, VIX_TICKER, start, end)


class DataCollector:
    """load_kr_data / load_us_data / load_vix_data 를 묶어 전체 수집 파이프라인을 구성한다."""

    def collect(self) -> dict:
        return {
            "kr": load_kr_data(),
            "us": load_us_data(),
            "vix": load_vix_data(),
            "correlation_map": CORRELATION_MAP,
        }
