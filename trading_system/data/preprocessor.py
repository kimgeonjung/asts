"""수집된 원본 데이터 전처리.

캐시 CSV 재로드 시 타입이 흐트러질 수 있으므로 인덱스/숫자형을 정리하고,
중복 날짜 제거·정렬·종가 결측 행 제거를 수행한다.
(한국/미국 거래일 정렬은 전략 계산 시 날짜 비교로 처리하므로 여기서 하지 않는다.)
"""

import pandas as pd


class DataPreprocessor:
    def process(self, raw_data: dict) -> dict:
        processed = dict(raw_data)
        processed["kr"] = {k: self._clean(v) for k, v in raw_data.get("kr", {}).items()}
        processed["us"] = {k: self._clean(v) for k, v in raw_data.get("us", {}).items()}
        processed["vix"] = self._clean(raw_data.get("vix"))
        return processed

    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        if "Close" in df.columns:
            df = df.dropna(subset=["Close"])
        return df
