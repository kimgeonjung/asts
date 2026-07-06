"""수집된 원본 데이터 전처리."""

import pandas as pd


class DataPreprocessor:
    """결측치 처리, 정렬, 파생 지표 계산 등 전처리를 담당한다."""

    def process(self, raw_data: dict) -> dict:
        """TODO: 결측치 처리 / 수익률 계산 / 정렬 등 구현."""
        raise NotImplementedError

    def align_trading_days(self, data: pd.DataFrame) -> pd.DataFrame:
        """TODO: 한국/미국 거래일 정렬 (휴장일 차이 보정)."""
        raise NotImplementedError
