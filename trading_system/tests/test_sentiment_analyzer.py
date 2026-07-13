"""감성 분석기 단위 테스트 (Gemini 호출은 mock).

실제 API를 호출하지 않고, 집계/샘플링/분할/캐시 로직만 검증한다.
실호출 방향성 검증은 `python -m strategy.sentiment_analyzer --smoke-test`로 별도 수행.
"""

import pandas as pd

from strategy import sentiment_analyzer as sa
from strategy.sentiment_analyzer import (
    OUTPUT_COLUMNS,
    PROMPT_VERSION,
    SentimentAnalyzer,
    _cached_keys,
    _map_scores,
    _save_rows,
    aggregate_day,
    estimate_calls,
    sample_articles,
)


def _art(title="t", press="p", ts=""):
    return {"title": title, "body": "", "press": press, "ts": ts}


def _row(ticker, date_str, sentiment=0.5):
    return {
        "ticker": ticker, "date": date_str, "sentiment": sentiment,
        "n_articles": 1, "n_relevant": 1, "prompt_version": PROMPT_VERSION,
        "model_name": "mock", "analyzed_at": "2026-07-07T00:00:00",
    }


# --- 집계: relevance 필터 + 가중 평균 ---------------------------------

def test_aggregate_relevance_filter_and_weighted_avg():
    scored = [
        {"sentiment": 1.0, "relevance": 1.0},   # 포함
        {"sentiment": -1.0, "relevance": 0.4},  # 제외 (< 0.5)
        {"sentiment": 0.0, "relevance": 0.5},   # 포함
    ]
    agg = aggregate_day(n_original=5, scored=scored)
    assert agg["n_articles"] == 5          # 원본 기사 수
    assert agg["n_relevant"] == 2          # 필터 통과 수
    # 가중평균 = (1.0*1.0 + 0.0*0.5) / (1.0+0.5) = 0.6667
    assert abs(agg["sentiment"] - (1.0 / 1.5)) < 1e-9


def test_aggregate_no_relevant_returns_zero():
    agg = aggregate_day(3, [{"sentiment": 0.9, "relevance": 0.2}])
    assert agg["n_relevant"] == 0
    assert agg["sentiment"] == 0.0


# --- 40건 분할 호출 ---------------------------------------------------

def test_split_into_40_chunks(monkeypatch):
    monkeypatch.setattr(sa.time, "sleep", lambda s: None)
    analyzer = SentimentAnalyzer(client=object())  # _get_client 안 타게 주입
    sizes = []

    def fake_chunk(name, arts):
        sizes.append(len(arts))
        return [{"sentiment": 0.1, "relevance": 0.6} for _ in arts]

    monkeypatch.setattr(analyzer, "_score_chunk", fake_chunk)

    articles = [_art(title=f"t{i}") for i in range(85)]
    analyzed, scores = analyzer.score_articles("삼성전자", articles)

    assert sizes == [40, 40, 5]     # 40씩 분할 후 나머지
    assert len(scores) == 85        # 합산 결과 전체 정렬


# --- 샘플링: 상한 초과 시 언론사 다양성 + 최신순 ----------------------

def test_sampling_caps_with_press_diversity_and_recency():
    # 언론사 A/B 각 5건, ts로 최신순 구분. cap=4 -> A2 + B2 (라운드로빈)
    arts = []
    for i in range(5):
        arts.append(_art(title=f"A{i}", press="A", ts=f"2024-01-0{i+1}"))
        arts.append(_art(title=f"B{i}", press="B", ts=f"2024-01-0{i+1}"))
    sampled = sample_articles(arts, cap=4)
    assert len(sampled) == 4
    presses = sorted(a["press"] for a in sampled)
    assert presses == ["A", "A", "B", "B"]      # 다양성 유지
    # 각 언론사에서 최신(ts 큰)부터 선택됐는지
    a_titles = {a["title"] for a in sampled if a["press"] == "A"}
    assert a_titles == {"A4", "A3"}             # 최신 2건


def test_sampling_noop_when_under_cap():
    arts = [_art(title=f"t{i}") for i in range(10)]
    assert len(sample_articles(arts, cap=40)) == 10


# --- 예상 호출 수 -----------------------------------------------------

def test_estimate_calls():
    assert estimate_calls(1) == 1
    assert estimate_calls(40) == 1
    assert estimate_calls(41) == 2
    assert estimate_calls(200) == 3   # MAX_ARTICLES_PER_DAY=120 -> 3콜 상한


# --- idx 매핑: 누락 idx는 relevance 0 -------------------------------

def test_map_scores_fills_missing_idx():
    raw = [{"idx": 0, "sentiment": 0.5, "relevance": 0.9}]  # idx 1 누락
    out = _map_scores(raw, 2)
    assert out[0] == {"sentiment": 0.5, "relevance": 0.9}
    assert out[1] == {"sentiment": 0.0, "relevance": 0.0}   # 누락 -> 집계서 제외


# --- 캐시: 중복 (ticker,date,version) 시 기존 유지 ------------------

def test_save_rows_keeps_existing_on_duplicate(tmp_path, monkeypatch):
    monkeypatch.setattr(sa, "SENTIMENT_PATH", tmp_path / "s.parquet")
    existing = pd.DataFrame([_row("005930", "2024-01-02", sentiment=0.5)],
                            columns=OUTPUT_COLUMNS)
    # 같은 키인데 sentiment 다른 새 행 -> 기존(0.5) 유지, 재호출 금지 의미
    combined = _save_rows(existing, [_row("005930", "2024-01-02", sentiment=0.9)])
    assert len(combined) == 1
    assert combined.iloc[0]["sentiment"] == 0.5
    assert ("005930", "2024-01-02", PROMPT_VERSION) in _cached_keys(combined)


# --- 한도일 경계: 태평양 자정(= KST 16시, 서머타임 기준) -------------

def test_quota_day_rolls_over_at_kst_16_not_local_midnight():
    from datetime import datetime, timedelta, timezone
    kst = timezone(timedelta(hours=9))

    # KST 7/13 09:26 (배치 실행 시각) -> 아직 태평양 7/12
    assert sa.quota_day(datetime(2026, 7, 13, 9, 26, tzinfo=kst)) == "2026-07-12"
    # KST 7/13 15:59 -> 여전히 태평양 7/12 (리셋 직전)
    assert sa.quota_day(datetime(2026, 7, 13, 15, 59, tzinfo=kst)) == "2026-07-12"
    # KST 7/13 16:00 -> 태평양 7/13으로 롤오버 (한도 리셋)
    assert sa.quota_day(datetime(2026, 7, 13, 16, 0, tzinfo=kst)) == "2026-07-13"
    # 로컬 자정은 경계가 아님: KST 7/13 00:10도 태평양 7/12
    assert sa.quota_day(datetime(2026, 7, 13, 0, 10, tzinfo=kst)) == "2026-07-12"


def test_quota_day_uses_pst_in_us_winter():
    # 미국 표준시(PST) 기간에는 태평양 자정 = KST 17시로 자동 이동
    from datetime import datetime, timedelta, timezone
    kst = timezone(timedelta(hours=9))
    assert sa.quota_day(datetime(2026, 1, 15, 16, 30, tzinfo=kst)) == "2026-01-14"
    assert sa.quota_day(datetime(2026, 1, 15, 17, 0, tzinfo=kst)) == "2026-01-15"


def test_run_skips_cached_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(sa, "SENTIMENT_PATH", tmp_path / "s.parquet")
    monkeypatch.setattr(sa, "QUOTA_PATH", tmp_path / "q.json")
    monkeypatch.setattr(sa.time, "sleep", lambda s: None)

    # 기존 캐시: (005930, 2024-01-02, v1)
    pd.DataFrame([_row("005930", "2024-01-02")], columns=OUTPUT_COLUMNS).to_parquet(
        tmp_path / "s.parquet", index=False)

    groups = [("005930", "2024-01-02", [_art()]),   # 캐시됨 -> 스킵
              ("000660", "2024-01-02", [_art()])]   # 신규 -> 분석
    monkeypatch.setattr(sa, "_load_source", lambda src: groups)

    called = []

    def fake_analyze(self, ticker, date_str, articles):
        called.append((ticker, date_str))
        return _row(ticker, date_str)

    monkeypatch.setattr(sa.SentimentAnalyzer, "analyze_day", fake_analyze)

    sa.run("bigkinds")
    assert called == [("000660", "2024-01-02")]     # 캐시된 종목×일은 호출 안 됨
