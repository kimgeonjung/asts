"""뉴스 감성 분석 모듈 (Gemini).

빅카인즈/GDELT 뉴스를 Gemini API로 감성 분석해 종목×일 단위 점수로 저장한다.

설계 원칙:
- 호출 단위: 종목 × 일 = 1회 호출. 그날 그 종목 기사 전체(제목+본문200자)를
  한 프롬프트에 목록으로 넣고 기사별 점수를 JSON 배열로 받는다.
  일별 종합 점수 집계는 LLM이 아니라 코드(aggregate_day)에서 수행한다.
- 호출당 최대 40건, 초과 시 40건씩 분할 호출 후 합산. 하루 기사가 상한
  (MAX_ARTICLES_PER_DAY)을 넘으면 언론사 다양성 유지 + 최신순으로 샘플링.
- 결정성: temperature=0, response_mime_type="application/json".
  파싱 실패 1회 재시도, 그래도 실패면 해당 종목×일을 건너뛰고 실패 로그.
- 프롬프트 버전 고정: PROMPT_V1. 결과 행에 prompt_version 기록.
  ⚠️ 백테스트 시작 후 프롬프트를 수정하지 말 것. 수정 시 PROMPT_VERSION을
     v2로 올리고 전체를 재분석해야 한다(캐시가 버전 단위로 갈리므로).
- 캐싱: (ticker, date, prompt_version)이 이미 있으면 재호출 안 함(이어받기 자동).
- 무료 티어 한도: 분당 15회(RPM) 제한이 있어 요청 간 4.5초 sleep으로 맞춘다.
  성공 호출 수만 gemini_quota.json에 날짜별 기록(실패는 미반영), 일일 상한 도달
  시 안전 중단. 연속 실패 시에도 중단(레이트리밋/네트워크 폭주 방지).

실행:
    python -m strategy.sentiment_analyzer --source bigkinds   # kr_news.parquet 분석
    python -m strategy.sentiment_analyzer --source gdelt      # GDELT 수집분 분석
    python -m strategy.sentiment_analyzer --dry-run           # 대상/예상 호출 수만
    python -m strategy.sentiment_analyzer --smoke-test        # 합성 6건 실호출 검증
"""

import argparse
import json
import logging
import math
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import pandas as pd

from config import config

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
KR_NEWS_PATH = DATA_DIR / "news_processed" / "kr_news.parquet"
GDELT_DIR = DATA_DIR / "gdelt_raw"
SENTIMENT_PATH = DATA_DIR / "news_processed" / "sentiment_daily.parquet"
QUOTA_PATH = DATA_DIR / "news_processed" / "gemini_quota.json"

MAX_ARTICLES_PER_CALL = 40      # 호출당 상한(분할 크기)
MAX_ARTICLES_PER_DAY = 120      # 하루 상한(초과 시 샘플링). 40의 배수 = 최대 3콜
BODY_CHAR_LIMIT = 200
RELEVANCE_THRESHOLD = 0.5       # 이 미만 기사는 집계 제외
# ⚠️ Gemini 무료 티어 gemini-*-flash-lite는 분당 15회(RPM) 제한이 걸린다
#    (429 RESOURCE_EXHAUSTED, GenerateRequestsPerMinutePerProjectPerModel-FreeTier).
#    15 RPM = 4.0초/요청이 한계이므로 여유를 둬 4.5초로 둔다(≈13.3 RPM).
REQUEST_SLEEP_SEC = 4.5
PARSE_RETRIES = 1               # 파싱 실패 시 추가 재시도 횟수
MAX_CONSECUTIVE_FAILURES = 5    # 연속 실패 시 중단(레이트리밋/네트워크 폭주 방지)

PROMPT_VERSION = "v1"
OUTPUT_COLUMNS = [
    "ticker", "date", "sentiment", "n_articles", "n_relevant",
    "prompt_version", "model_name", "analyzed_at",
]

# 한국 종목코드 -> 종목명 (프롬프트에 평가 대상 명시용).
KR_TICKER_NAMES = {
    "005930": "삼성전자", "000660": "SK하이닉스", "011070": "LG이노텍",
    "086520": "에코프로", "003670": "포스코퓨처엠", "035720": "카카오",
    "035420": "네이버", "005380": "현대차", "000270": "기아",
}
# 미국 티커는 그대로 종목명으로 사용.
US_TICKER_NAMES = {
    "NVDA": "NVIDIA", "AAPL": "Apple", "TSLA": "Tesla",
    "META": "Meta Platforms", "GOOGL": "Alphabet (Google)",
}


# ======================================================================
# 프롬프트 (버전 고정 — 수정 시 PROMPT_VERSION 상향 + 전체 재분석)
# ======================================================================

PROMPT_V1 = """\
당신은 한국 주식 시장 관점의 뉴스 감성 평가자입니다. 한국어와 영어 기사를 모두
처리할 수 있습니다. 주어진 '평가 대상 종목'에 대해, 아래 각 기사가 그 종목의
주가에 갖는 함의를 평가하세요.

각 기사에 대해 두 값을 매깁니다.

sentiment (-1.0 ~ +1.0), 앵커 기준:
  +0.8 ~ +1.0 = 주가에 직접적 대형 호재 (어닝 서프라이즈, 대규모 수주, 신기술 상용화 확정)
  +0.4 ~ +0.7 = 명확한 긍정 (증설 발표, 호실적 전망, 목표가 상향)
  -0.3 ~ +0.3 = 중립/단순 언급 (시황 나열, 일반 동정 기사)
  -0.7 ~ -0.4 = 명확한 부정 (실적 부진, 목표가 하향, 규제 이슈)
  -1.0 ~ -0.8 = 직접적 대형 악재 (어닝 쇼크, 사고/소송, 대규모 리콜)

relevance (0.0 ~ 1.0):
  해당 종목이 기사의 주요 주제인 정도. 단순 나열/언급에 그치면 0.3 이하.

출력은 JSON 배열만 반환합니다. 다른 텍스트는 절대 포함하지 마세요.
형식: [{"idx": 기사번호, "sentiment": float, "relevance": float}]
"""


# ======================================================================
# 순수 로직 (API 불필요, 테스트 대상)
# ======================================================================

def sample_articles(articles: list, cap: int = MAX_ARTICLES_PER_DAY) -> list:
    """기사 수가 cap 초과면 언론사 다양성 유지 + 최신순으로 cap건 샘플링.

    라운드로빈으로 언론사별 최신 기사부터 한 건씩 뽑아 다양성을 확보한다.
    """
    if len(articles) <= cap:
        return list(articles)

    # 언론사별로 최신순 정렬(ts 내림차순). ts 없으면 원래 순서 유지.
    by_press = {}
    for art in articles:
        by_press.setdefault(art.get("press", ""), []).append(art)
    for press in by_press:
        by_press[press].sort(key=lambda a: a.get("ts") or "", reverse=True)

    # 라운드로빈: 각 언론사에서 한 건씩 번갈아 뽑기
    selected = []
    presses = list(by_press.keys())
    i = 0
    while len(selected) < cap and any(by_press.values()):
        bucket = by_press[presses[i % len(presses)]]
        if bucket:
            selected.append(bucket.pop(0))
        i += 1
    return selected[:cap]


def _chunks(seq: list, size: int):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def aggregate_day(n_original: int, scored: list) -> dict:
    """기사별 점수 -> 일별 종합. relevance 가중 평균.

    Args:
        n_original: 그날 그 종목의 원본 기사 수(샘플링 전).
        scored: [{"sentiment": float, "relevance": float}, ...] (분석된 기사).
    Returns:
        {"sentiment", "n_articles", "n_relevant"}.
        relevant 기사가 없으면 sentiment=0.0, n_relevant=0.
    """
    relevant = [s for s in scored
                if s.get("relevance") is not None and s["relevance"] >= RELEVANCE_THRESHOLD]
    weight = sum(s["relevance"] for s in relevant)
    if weight > 0:
        sentiment = sum(s["sentiment"] * s["relevance"] for s in relevant) / weight
    else:
        sentiment = 0.0
    return {"sentiment": sentiment, "n_articles": n_original, "n_relevant": len(relevant)}


def build_user_content(ticker_name: str, articles: list) -> str:
    """평가 대상 종목명 + 기사 목록(제목+본문200자)을 프롬프트 본문으로 조립."""
    lines = [f"[평가 대상 종목] {ticker_name}", "", "[기사 목록]"]
    for idx, art in enumerate(articles):
        title = (art.get("title") or "").strip()
        body = (art.get("body") or "").strip()[:BODY_CHAR_LIMIT]
        lines.append(f"{idx}. 제목: {title}")
        if body:
            lines.append(f"   본문: {body}")
    return "\n".join(lines)


def _map_scores(raw: list, n: int) -> list:
    """모델 응답(list[dict]) -> idx 정렬된 n개 점수. 누락 idx는 relevance 0 처리."""
    by_idx = {}
    for item in raw:
        try:
            by_idx[int(item["idx"])] = {
                "sentiment": float(item["sentiment"]),
                "relevance": float(item["relevance"]),
            }
        except (KeyError, TypeError, ValueError):
            continue
    out = []
    for i in range(n):
        out.append(by_idx.get(i, {"sentiment": 0.0, "relevance": 0.0}))
    return out


def estimate_calls(articles_count: int) -> int:
    """기사 수 -> 예상 API 호출 수(샘플링 + 40분할 반영)."""
    n = min(articles_count, MAX_ARTICLES_PER_DAY)
    return max(1, math.ceil(n / MAX_ARTICLES_PER_CALL))


# ======================================================================
# 한도(quota) 관리
# ======================================================================

# Gemini 무료 티어 RPD(일 500회)는 **태평양 자정**에 리셋된다. 로컬(KST) 자정이
# 아니므로 date.today()로 세면 경계가 어긋나 "오늘 다 썼다"고 잘못 막히거나
# 반대로 남은 줄 알고 쏘다가 429를 맞는다. 그래서 quota 키를 태평양 날짜로 쓴다.
#   · 미국 서머타임(PDT, 3~11월): 태평양 자정 = KST 16시
#   · 미국 표준시(PST, 11~3월):   태평양 자정 = KST 17시
# ZoneInfo가 서머타임 전환을 자동 처리하므로 하드코딩(16시)하지 않는다.
QUOTA_TZ = ZoneInfo("America/Los_Angeles")


def quota_day(now: datetime = None) -> str:
    """현재 시각이 속한 Gemini 한도일(태평양 날짜) 문자열. quota 딕셔너리의 키."""
    now = now or datetime.now(timezone.utc)
    return now.astimezone(QUOTA_TZ).date().isoformat()


def _load_quota() -> dict:
    if QUOTA_PATH.exists():
        try:
            return json.loads(QUOTA_PATH.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return {}
    return {}


def _save_quota(quota: dict):
    QUOTA_PATH.parent.mkdir(parents=True, exist_ok=True)
    QUOTA_PATH.write_text(json.dumps(quota, ensure_ascii=False, indent=2), encoding="utf-8")


# ======================================================================
# 데이터 로딩 (source -> [(ticker, date_str, [article dicts])])
# ======================================================================

def _group_key(df, ticker_col, date_col):
    """공통: (ticker, date) 그룹핑 후 article dict 리스트 생성.

    처리 순서는 **날짜순**(같은 날짜 안에서는 종목코드순 인터리브)이다.
    즉 groupby 키를 [date, ticker] 순으로 둬, 예산이 제한적일 때도 특정 종목에
    쏠리지 않고 날짜별로 9종목이 고르게 채워지도록 한다. 캐시된 종목×일은
    어차피 스킵되므로 순서 변경은 기존 결과와 충돌하지 않는다.
    """
    groups = []
    for (d, ticker), g in df.groupby([date_col, ticker_col]):
        articles = [
            {"title": r.get("title"), "body": r.get("body", ""),
             "press": r.get("press", ""), "ts": r.get("ts", "")}
            for r in g.to_dict("records")
        ]
        groups.append((str(ticker), str(d), articles))
    return groups


def load_bigkinds() -> list:
    """kr_news.parquet -> [(종목코드, date, articles)]. 파일 없으면 빈 리스트."""
    if not KR_NEWS_PATH.exists():
        logger.warning("빅카인즈 정제 파일 없음: %s (파서로 먼저 생성 필요)", KR_NEWS_PATH)
        return []
    df = pd.read_parquet(KR_NEWS_PATH)
    if df.empty:
        return []
    # stock_codes(list) 를 종목 단위로 explode
    df = df.explode("stock_codes").dropna(subset=["stock_codes"])
    df["date_str"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["press"] = df.get("press", "")
    df["ts"] = df["date_str"]  # 빅카인즈는 시각 없음 -> 날짜를 recency 키로
    return _group_key(df.rename(columns={"stock_codes": "ticker"}), "ticker", "date_str")


def load_gdelt() -> list:
    """GDELT 수집 CSV -> [(미국티커, date, articles)]. 파일 없으면 빈 리스트.

    GDELT는 본문이 없어 제목만 사용. date는 seendate_kst 기준(한국 거래일 매핑).
    """
    if not GDELT_DIR.exists():
        return []
    frames = []
    for path in sorted(GDELT_DIR.glob("*.csv")):
        ticker = path.stem.split("_")[0]  # {ticker}_{YYYY-MM}.csv
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        if df.empty:
            continue
        df = df[df["url"] != ""]  # 마커 행 방어
        df["ticker"] = ticker
        df["body"] = ""
        df["press"] = df.get("domain", "")
        df["ts"] = df.get("seendate_kst", "")
        df["date_str"] = pd.to_datetime(df["seendate_kst"], errors="coerce").dt.strftime("%Y-%m-%d")
        frames.append(df.dropna(subset=["date_str"]))
    if not frames:
        return []
    alldf = pd.concat(frames, ignore_index=True)
    return _group_key(alldf, "ticker", "date_str")


def _ticker_name(ticker: str) -> str:
    return KR_TICKER_NAMES.get(ticker) or US_TICKER_NAMES.get(ticker) or ticker


# ======================================================================
# 분석기
# ======================================================================

class SentimentAnalyzer:
    def __init__(self, model: str = None, client=None):
        self.model = model or config.gemini_model
        self._client = client  # 지연 초기화(테스트에서 주입 가능)

    def _get_client(self):
        if self._client is None:
            from google import genai  # 지연 import (미설치 환경 보호)
            if not config.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY가 설정되지 않았습니다(.env 확인).")
            self._client = genai.Client(api_key=config.gemini_api_key)
        return self._client

    def _score_chunk(self, ticker_name: str, articles: list) -> list:
        """기사 청크(<=40) 1회 API 호출 -> idx 정렬 점수 리스트. 파싱 실패 시 재시도.

        이 메서드가 실제 Gemini 호출 지점이다(테스트는 이걸 mock).
        """
        from google.genai import types
        client = self._get_client()
        content = build_user_content(ticker_name, articles)
        cfg = types.GenerateContentConfig(
            system_instruction=PROMPT_V1,
            temperature=0,
            response_mime_type="application/json",
        )
        last_err = None
        for attempt in range(PARSE_RETRIES + 1):
            resp = client.models.generate_content(
                model=self.model, contents=content, config=cfg)
            try:
                raw = json.loads(resp.text)
                if not isinstance(raw, list):
                    raise ValueError("응답이 JSON 배열이 아님")
                return _map_scores(raw, len(articles))
            except (ValueError, TypeError) as exc:
                last_err = exc
                logger.warning("  JSON 파싱 실패(%d/%d): %s",
                               attempt + 1, PARSE_RETRIES + 1, exc)
        raise ValueError(f"파싱 재시도 소진: {last_err}")

    def score_articles(self, ticker_name: str, articles: list) -> list:
        """샘플링 + 40분할 처리 후, 분석된 기사에 정렬된 점수 리스트 반환."""
        analyzed = sample_articles(articles)
        scores = []
        for chunk in _chunks(analyzed, MAX_ARTICLES_PER_CALL):
            scores.extend(self._score_chunk(ticker_name, chunk))
            time.sleep(REQUEST_SLEEP_SEC)
        return analyzed, scores

    def analyze_day(self, ticker: str, date_str: str, articles: list) -> dict:
        """종목×일 분석 -> 결과 행 dict. 실패 시 None."""
        try:
            _, scores = self.score_articles(_ticker_name(ticker), articles)
        except Exception as exc:  # noqa: BLE001 - 실패는 로그 후 건너뜀
            logger.error("[실패] %s %s: %s", ticker, date_str, exc)
            return None
        agg = aggregate_day(len(articles), scores)
        return {
            "ticker": ticker, "date": date_str,
            "sentiment": round(agg["sentiment"], 4),
            "n_articles": agg["n_articles"], "n_relevant": agg["n_relevant"],
            "prompt_version": PROMPT_VERSION, "model_name": self.model,
            "analyzed_at": datetime.now().isoformat(timespec="seconds"),
        }


# ======================================================================
# 결과 저장 / 캐시
# ======================================================================

def _load_existing() -> pd.DataFrame:
    if SENTIMENT_PATH.exists():
        return pd.read_parquet(SENTIMENT_PATH)
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def _cached_keys(existing: pd.DataFrame) -> set:
    """이미 분석된 (ticker, date, prompt_version) 집합."""
    if existing.empty:
        return set()
    return set(zip(existing["ticker"], existing["date"], existing["prompt_version"]))


def _save_rows(existing: pd.DataFrame, new_rows: list) -> pd.DataFrame:
    """새 행을 병합 저장. (ticker,date,prompt_version) 중복 시 기존 유지."""
    if not new_rows:
        return existing
    combined = pd.concat([existing, pd.DataFrame(new_rows, columns=OUTPUT_COLUMNS)],
                         ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["ticker", "date", "prompt_version"], keep="first").reset_index(drop=True)
    SENTIMENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(SENTIMENT_PATH, index=False)
    return combined


# ======================================================================
# 오케스트레이션
# ======================================================================

def _load_source(source: str) -> list:
    if source == "bigkinds":
        return load_bigkinds()
    if source == "gdelt":
        return load_gdelt()
    raise ValueError(f"알 수 없는 source: {source}")


def _in_range(date_str: str, start_date: str, end_date: str) -> bool:
    """ISO 날짜 문자열이 [start, end] 구간(포함)에 드는지. ISO는 사전순=시간순."""
    if start_date and date_str < start_date:
        return False
    if end_date and date_str > end_date:
        return False
    return True


def run(source: str, dry_run: bool = False, start_date: str = None, end_date: str = None):
    groups = _load_source(source)

    # 기간 필터 (지정 시): 종목×일의 날짜가 [start, end]에 드는 것만
    if start_date or end_date:
        before = len(groups)
        groups = [g for g in groups if _in_range(g[1], start_date, end_date)]
        logger.info("[기간필터] %s ~ %s → %d/%d 종목×일 선택",
                    start_date or "처음", end_date or "끝", len(groups), before)

    existing = _load_existing()
    cached = _cached_keys(existing)

    # 캐시 안 된 종목×일만 대상
    pending = [(t, d, arts) for (t, d, arts) in groups
               if (t, d, PROMPT_VERSION) not in cached]

    est_calls = sum(estimate_calls(len(arts)) for (_, _, arts) in pending)
    logger.info("[%s] 대상 종목×일 %d건 / 미분석 %d건 / 예상 호출 %d회",
                source, len(groups), len(pending), est_calls)

    if dry_run:
        if not pending:
            logger.info("분석 대상 0건. (빅카인즈/GDELT 데이터 추가 후 재실행 예정)")
        return

    if not pending:
        logger.info("모든 종목×일이 이미 분석됨(캐시). 처리할 것 없음.")
        return

    analyzer = SentimentAnalyzer()
    quota = _load_quota()
    today = quota_day()   # 태평양 날짜 = Gemini RPD 리셋 경계 (KST 16시)
    used = quota.get(today, 0)
    logger.info("[한도] Gemini 한도일 %s (태평양 기준) — 사용 %d/%d",
                today, used, config.daily_call_limit)

    new_rows, failures = [], []
    consecutive_fail = 0
    for ticker, date_str, articles in pending:
        need = estimate_calls(len(articles))
        if used + need > config.daily_call_limit:
            logger.warning("[한도] 오늘 성공 호출 %d/%d 도달. 안전 중단 — 다음 실행 시 이어서 처리됩니다.",
                           used, config.daily_call_limit)
            break
        row = analyzer.analyze_day(ticker, date_str, articles)
        if row is None:
            # 실패(429/네트워크 등)는 성공 quota에 반영하지 않는다(성공만 카운트).
            failures.append((ticker, date_str))
            consecutive_fail += 1
            if consecutive_fail >= MAX_CONSECUTIVE_FAILURES:
                logger.error("[중단] 연속 실패 %d회 — 레이트리밋(RPM)/네트워크 의심. "
                             "간격을 늘리거나 잠시 후 이어받기로 재개하세요.", consecutive_fail)
                break
            continue
        consecutive_fail = 0
        used += need
        quota[today] = used
        _save_quota(quota)
        new_rows.append(row)
        existing = _save_rows(existing, [row])  # 행 단위 저장(이어받기 안전)

    logger.info("[완료] 신규 %d건 저장 / 실패 %d건 / 오늘 성공 누적 %d",
                len(new_rows), len(failures), used)
    if failures:
        logger.warning("실패 종목×일 %d건 (이어받기 시 재시도됨)", len(failures))


# ======================================================================
# 스모크 테스트 (실제 API 1회 호출)
# ======================================================================

def smoke_test():
    """합성 기사 6건(호재2/중립2/악재2)으로 실제 Gemini 호출, 방향성 확인."""
    articles = [
        {"title": "삼성전자, 사상 최대 분기 어닝 서프라이즈…영업이익 두 배로",
         "body": "삼성전자가 시장 예상을 크게 웃도는 실적을 발표했다. HBM 대규모 수주도 확정."},
        {"title": "삼성전자, 차세대 반도체 신기술 상용화 확정·대형 공급계약 체결",
         "body": "업계는 삼성전자의 이번 계약을 초대형 호재로 평가했다."},
        {"title": "삼성전자, 오늘 코스피 시황 속 보합권 마감",
         "body": "특별한 이슈 없이 지수 흐름을 따라 거래를 마쳤다."},
        {"title": "삼성전자 관련주 일반 동정…업계 콘퍼런스 참가 예정",
         "body": "행사 일정 안내 수준의 단순 언급 기사."},
        {"title": "삼성전자, 어닝 쇼크에 목표가 줄하향…실적 부진 충격",
         "body": "주요 증권사가 목표가를 대폭 낮췄다. 반도체 업황 악화 우려."},
        {"title": "삼성전자, 대규모 리콜·집단소송 제기…생산 차질 불가피",
         "body": "제품 결함으로 대규모 리콜과 소송이 이어지고 있다."},
    ]
    labels = ["호재1", "호재2", "중립1", "중립2", "악재1", "악재2"]

    analyzer = SentimentAnalyzer()
    logger.info("모델: %s / 합성 기사 6건 실호출", analyzer.model)
    scores = analyzer._score_chunk("삼성전자", articles)

    print("\n=== 스모크 테스트 결과 ===")
    for label, s in zip(labels, scores):
        print(f"  {label}: sentiment={s['sentiment']:+.2f}  relevance={s['relevance']:.2f}")

    pos = (scores[0]["sentiment"] + scores[1]["sentiment"]) / 2
    neu = (scores[2]["sentiment"] + scores[3]["sentiment"]) / 2
    neg = (scores[4]["sentiment"] + scores[5]["sentiment"]) / 2
    print(f"\n  평균 sentiment — 호재 {pos:+.2f} / 중립 {neu:+.2f} / 악재 {neg:+.2f}")

    ok = neg < 0 < pos and (neg <= neu <= pos)
    print(f"  방향성 판정: {'통과 ✓ (악재<0<호재, 중립이 사이)' if ok else '실패 ✗'}")
    return ok


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="뉴스 감성 분석 (Gemini)")
    parser.add_argument("--source", choices=["bigkinds", "gdelt"],
                        help="분석 대상 뉴스 소스")
    parser.add_argument("--dry-run", action="store_true",
                        help="호출 없이 대상 종목×일 수와 예상 호출 수만 출력")
    parser.add_argument("--start-date", metavar="YYYY-MM-DD",
                        help="분석 시작일(포함). 미지정 시 처음부터")
    parser.add_argument("--end-date", metavar="YYYY-MM-DD",
                        help="분석 종료일(포함). 미지정 시 끝까지")
    parser.add_argument("--smoke-test", action="store_true",
                        help="합성 기사 6건으로 실제 Gemini 호출 검증")
    args = parser.parse_args()

    if args.smoke_test:
        smoke_test()
        return
    if not args.source:
        parser.error("--source {bigkinds,gdelt} 또는 --smoke-test 를 지정하세요.")

    # 날짜 검증 + 정규 ISO(zero-padded)로 정규화.
    # 그룹 날짜는 canonical "YYYY-MM-DD"라, 경계값도 canonical이어야 사전순 비교가
    # 올바르다. strptime은 "2024-1-1" 같은 비패딩도 통과시키므로 반드시 재포맷한다.
    def _norm(label, value):
        if not value:
            return None
        try:
            return datetime.strptime(value, "%Y-%m-%d").strftime("%Y-%m-%d")
        except ValueError:
            parser.error(f"{label} 는 YYYY-MM-DD 형식이어야 합니다: {value!r}")

    start_date = _norm("--start-date", args.start_date)
    end_date = _norm("--end-date", args.end_date)
    if start_date and end_date and start_date > end_date:
        parser.error("--start-date 가 --end-date 보다 늦습니다.")

    run(args.source, dry_run=args.dry_run,
        start_date=start_date, end_date=end_date)


if __name__ == "__main__":
    main()
