"""가설 A — 감성 서프라이즈 계산.

핵심 아이디어: 시장을 움직이는 것은 감성의 절대 수준이 아니라 '평소 대비
변화량'이다. 서프라이즈 = 당일 감성 − 그 종목의 최근 기준선.

    baseline_t = 해당 종목의 'relevant 기사가 있는(n_relevant>=1) 과거 관측'
                 중 **최근 K회**의 sentiment 단순 평균 (**당일 t 제외**)
    surprise_t = sentiment_t − baseline_t

⚠️ look-ahead 방지가 최우선 요건이다. baseline은 shift(1) 후 rolling으로
   계산해 당일 t의 감성이 자기 기준선에 절대 들어가지 않게 한다. 또한 관측
   기준(달력일 아님)이라, 기사 없는 날은 K 윈도우에서 자동으로 건너뛴다.

⚠️ 캐시하지 않는다. 2023 하반기 데이터가 적재될수록 2024 초 시그널의 baseline이
   소급 개선되므로, 매 실행 시 전체 파일에서 재계산한다.
"""

import pandas as pd

# baseline 신뢰를 위한 최소 과거 관측 수. 미달이면 valid_baseline=False → 시그널 제외.
MIN_BASELINE_OBS = 5

OUTPUT_COLUMNS = [
    "ticker", "date", "sentiment", "n_relevant",
    "baseline", "surprise", "n_obs_baseline", "valid_baseline",
]


def compute_surprise(sent_df: pd.DataFrame, k: int) -> pd.DataFrame:
    """종목별 서프라이즈 시계열을 계산한다.

    Args:
        sent_df: sentiment_daily 형식 (ticker, date, sentiment, n_relevant, ...)
        k: 기준선 윈도우 (최근 K회 relevant 관측). 후보 {5, 10}.

    Returns:
        OUTPUT_COLUMNS DataFrame. relevant 관측(n_relevant>=1)만 행으로 남긴다
        (기사 없는/미달 날은 baseline 대상이 아니므로 제외).
    """
    if sent_df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    df = sent_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"])

    parts = []
    for ticker, g in df.groupby("ticker", sort=False):
        # 'relevant 기사가 있는 관측'만 기준선/시그널 대상 (관측 기준, 달력일 아님)
        obs = g[g["n_relevant"] >= 1].sort_values("date").copy()
        if obs.empty:
            continue

        # 당일 제외(shift 1) 후 최근 K회 평균 = look-ahead 없는 기준선
        shifted = obs["sentiment"].shift(1)
        obs["baseline"] = shifted.rolling(k, min_periods=1).mean()

        # 당일 이전 relevant 관측 수 (0,1,2,...). obs는 종목 내 시간순이므로 위치=과거수
        past = pd.Series(range(len(obs)), index=obs.index)
        obs["n_obs_baseline"] = past.clip(upper=k)              # 기준선에 실제 쓰인 관측 수
        obs["valid_baseline"] = past >= MIN_BASELINE_OBS        # 과거 5회 이상이어야 신뢰
        obs["surprise"] = obs["sentiment"] - obs["baseline"]
        parts.append(obs)

    if not parts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    out = pd.concat(parts, ignore_index=True)
    return out[OUTPUT_COLUMNS]
