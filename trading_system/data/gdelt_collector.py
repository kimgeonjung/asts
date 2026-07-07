"""GDELT 2.0 DOC API 기반 미국 대장주 영문 뉴스 수집기.

1안(뉴스 감성 전략)의 '글로벌 뉴스' 소스. API 키 불필요·무료.

수집 정책:
- 대상: NVDA/AAPL/TSLA/META/GOOGL 관련 영문 기사
- 쿼리: 기업 키워드 AND (stock OR shares OR earnings) AND sourcelang:english
  (GDELT DOC API 문법: 괄호는 OR 그룹에만 허용, AND는 공백=암묵적 결합)
- 기간: config 백테스트 기간, 1일 단위 분할 요청
- 저장: data/gdelt_raw/{ticker}_{YYYY-MM}.csv (월별), 완료된 월 파일은 스킵
- 이어받기: 수집 중 일 단위로 {ticker}_{YYYY-MM}.partial.csv에 누적 저장하고,
  재실행 시 이미 받은 날짜는 건너뛴다. 월 전체 완료 시 정식 CSV로 승격
- seendate는 UTC이므로 한국 거래일 매핑용 KST 컬럼(seendate_kst)을 함께 저장
  (한국은 서머타임이 없어 KST = UTC + 9h 고정)

레이트 리밋: GDELT는 "5초당 1회"를 요청한다(429 응답 문구 기준). 과제 사양의
'1초 이상'보다 보수적으로 기본 5초 간격을 쓰고, 429 시 백오프 재시도한다.

사용법:
    python -m data.gdelt_collector            # 전체 기간·전 종목
    python -m data.gdelt_collector --sample   # 검증용: 2024-01 NVDA만
"""

import argparse
import calendar
import logging
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from config import config

logger = logging.getLogger(__name__)

GDELT_ENDPOINT = "https://api.gdeltproject.org/api/v2/doc/doc"
OUTPUT_DIR = Path(__file__).resolve().parent / "gdelt_raw"

# 기업별 쿼리 키워드. 단일어는 따옴표 구절로, 복수 후보는 OR 그룹(괄호)으로.
# GDELT DOC API는 단일 term을 괄호로 싸면 문법 오류이므로 주의.
QUERY_KEYWORDS = {
    "NVDA": '"NVIDIA"',
    "AAPL": '"Apple"',
    "TSLA": '"Tesla"',
    "META": '("Meta Platforms" OR "Facebook")',
    "GOOGL": '("Google" OR "Alphabet")',
}
# 주가 관련성을 높이는 AND 필터(암묵적 결합)와 언어 필터.
STOCK_FILTER = "(stock OR shares OR earnings)"
LANG_FILTER = "sourcelang:english"

MAX_RECORDS = 250
# 요청 간 최소 간격. GDELT는 "5초당 1회"를 요구하지만, 경계값(5s)에서는 연속
# 요청 시 429가 지속적으로 발생하고 롤링 윈도우가 풀리지 않는 현상이 관측됐다.
# 안전하게 30초로 둔다(과제 사양의 '1초 이상' 하한을 크게 상회).
REQUEST_INTERVAL_SEC = 30.0
BACKOFF_SEC = 30.0           # 429/오류 시 추가 대기
MAX_RETRIES = 3
KST_OFFSET = timedelta(hours=9)  # 한국은 DST 없음 → 고정 +9h

_HEADERS = {"User-Agent": "asts-research/0.1 (backtesting news sentiment)"}
CSV_COLUMNS = ["url", "title", "seendate", "seendate_kst", "domain", "language"]


def _build_query(ticker: str) -> str:
    """종목 쿼리 문자열 조립."""
    return f"{QUERY_KEYWORDS[ticker]} {STOCK_FILTER} {LANG_FILTER}"


def _parse_seendate(raw: str):
    """GDELT seendate(UTC) -> (utc_iso, kst_iso). 파싱 실패 시 (원문, None)."""
    if not raw:
        return raw, None
    digits = "".join(ch for ch in str(raw) if ch.isdigit())
    if len(digits) < 8:
        return raw, None
    digits = (digits + "000000")[:14]  # YYYYMMDDHHMMSS 로 패딩
    try:
        dt_utc = datetime.strptime(digits, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return raw, None
    dt_kst = dt_utc + KST_OFFSET
    return dt_utc.isoformat(), dt_kst.replace(tzinfo=None).isoformat()


def _parse_articles(articles: list) -> list:
    """GDELT artlist 응답 -> 저장용 행 리스트."""
    rows = []
    for a in articles:
        utc_iso, kst_iso = _parse_seendate(a.get("seendate", ""))
        rows.append({
            "url": a.get("url", ""),
            "title": a.get("title", ""),
            "seendate": utc_iso,
            "seendate_kst": kst_iso,
            "domain": a.get("domain", ""),
            "language": a.get("language", ""),
        })
    return rows


def _rate_limited_get(params: dict) -> requests.Response:
    """최소 간격을 지키는 GET (module-level 마지막 호출시각 추적)."""
    now = time.monotonic()
    wait = REQUEST_INTERVAL_SEC - (now - _rate_limited_get.last)
    if wait > 0:
        time.sleep(wait)
    resp = requests.get(GDELT_ENDPOINT, params=params, headers=_HEADERS, timeout=30)
    _rate_limited_get.last = time.monotonic()
    return resp


_rate_limited_get.last = 0.0


def _fetch_day(ticker: str, day: date):
    """하루치 기사 행 리스트를 반환. 실패 시 None.

    구간: [day 00:00:00, day+1 00:00:00) UTC.
    """
    params = {
        "query": _build_query(ticker),
        "mode": "artlist",
        "format": "json",
        "startdatetime": day.strftime("%Y%m%d") + "000000",
        "enddatetime": (day + timedelta(days=1)).strftime("%Y%m%d") + "000000",
        "maxrecords": MAX_RECORDS,
    }
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = _rate_limited_get(params)
        except requests.RequestException as exc:
            logger.warning("  %s %s 요청 예외(%d/%d): %s", ticker, day, attempt, MAX_RETRIES, exc)
            time.sleep(BACKOFF_SEC)
            continue

        text = resp.text.strip()
        # 429 또는 비-JSON(문구 응답)이면 백오프 후 재시도
        if resp.status_code == 429 or not text.startswith("{"):
            logger.warning("  %s %s 레이트리밋/비정상 응답(%d/%d): %s",
                           ticker, day, attempt, MAX_RETRIES, text[:80])
            time.sleep(BACKOFF_SEC)
            continue
        try:
            data = resp.json()
        except ValueError:
            logger.warning("  %s %s JSON 파싱 실패(%d/%d)", ticker, day, attempt, MAX_RETRIES)
            time.sleep(BACKOFF_SEC)
            continue
        return _parse_articles(data.get("articles", []))

    return None  # 재시도 소진


def _months_in_range(start: date, end: date):
    """[start, end] 사이의 (year, month) 순서 리스트."""
    months = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append((y, m))
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return months


# ----------------------------------------------------------------------
# 이어받기(resume)용 partial 체크포인트
# ----------------------------------------------------------------------
# 월 수집 도중 중단(429/타임아웃/프로세스 종료)되어도 다시 처음부터 받지 않도록,
# 일 단위로 {ticker}_{YYYY-MM}.partial.csv 에 누적 저장한다. 재실행 시 이미
# 수집된 날짜는 건너뛰고 이어받으며, 월 전체가 실패 없이 끝나면 정식 CSV로 승격.
#
# 진행 상황 추적: partial 행마다 내부용 collect_date 컬럼을 둔다. 기사가 0건인
# 날은 데이터가 없어도 '수집 완료'를 표시해야 하므로 url이 빈 '마커 행'을 남기고,
# 정식 CSV로 승격할 때 마커 행과 collect_date 컬럼을 제거한다.
PARTIAL_SUFFIX = ".partial.csv"
_PARTIAL_COLUMNS = CSV_COLUMNS + ["collect_date"]


def _load_partial(path: Path):
    """partial CSV -> (누적 행 리스트, 수집 완료된 날짜 set). 없으면 ([], set())."""
    if not path.exists():
        return [], set()
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    done = set(df["collect_date"].unique()) if "collect_date" in df.columns else set()
    return df.to_dict("records"), done


def _write_partial(path: Path, rows: list):
    """partial을 원자적으로 갱신(temp 작성 후 replace)해 쓰기 중 중단에 안전하게."""
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows, columns=_PARTIAL_COLUMNS).to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def _finalize_partial(partial_path: Path, final_path: Path):
    """partial을 정식 CSV로 승격: 마커 행·collect_date 제거 후 저장, partial 삭제."""
    df = pd.read_csv(partial_path, dtype=str, keep_default_na=False)
    if "url" in df.columns:
        df = df[df["url"] != ""]                 # 0건 마커 행 제거
    df = df.reindex(columns=CSV_COLUMNS)         # 내부 컬럼(collect_date) 제외
    df.to_csv(final_path, index=False, encoding="utf-8-sig")
    partial_path.unlink()


def collect(start: date, end: date, tickers: list):
    """종목×월별로 GDELT 뉴스를 수집·저장.

    - 완료된 월(정식 CSV 존재)은 스킵.
    - 미완료 월은 partial에서 이어받아 남은 날짜만 수집.
    - 실패 일자가 하나라도 남으면 partial을 유지(다음 실행 시 재시도), 없으면 승격.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ticker in tickers:
        for year, month in _months_in_range(start, end):
            final_path = OUTPUT_DIR / f"{ticker}_{year:04d}-{month:02d}.csv"
            partial_path = OUTPUT_DIR / f"{ticker}_{year:04d}-{month:02d}{PARTIAL_SUFFIX}"
            if final_path.exists():
                logger.info("[skip] %s 이미 완료", final_path.name)
                continue

            # 이 달에서 수집 대상 일자 (전체 기간과 교집합)
            last_day = calendar.monthrange(year, month)[1]
            month_start = max(start, date(year, month, 1))
            month_end = min(end, date(year, month, last_day))

            rows, done_days = _load_partial(partial_path)
            if done_days:
                logger.info("[resume] %s: %d일 이미 수집됨, 이어받기",
                            partial_path.name, len(done_days))

            failed = []
            day = month_start
            while day <= month_end:
                key = day.isoformat()
                if key in done_days:
                    day += timedelta(days=1)
                    continue

                res = _fetch_day(ticker, day)
                if res is None:
                    failed.append(key)
                else:
                    if res:
                        for r in res:
                            rows.append({**r, "collect_date": key})
                    else:
                        # 0건 성공: 완료 표시용 마커 행(url 빈 값)
                        rows.append({**{c: "" for c in CSV_COLUMNS}, "collect_date": key})
                    done_days.add(key)
                    _write_partial(partial_path, rows)  # 일 단위 플러시
                day += timedelta(days=1)

            if failed:
                logger.warning("[partial] %s: %d일 실패 %s — partial 유지(재실행 시 이어받기)",
                               partial_path.name, len(failed), failed)
            else:
                _finalize_partial(partial_path, final_path)
                n_articles = sum(1 for r in rows if r.get("url"))
                logger.info("[save] %s: %d건 (월 완료)", final_path.name, n_articles)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="GDELT 미국 대장주 뉴스 수집기")
    parser.add_argument("--sample", action="store_true",
                        help="검증용: 2024-01 한 달 NVDA만 수집")
    args = parser.parse_args()

    if args.sample:
        logger.info("[sample] 2024-01 NVDA 수집")
        collect(date(2024, 1, 1), date(2024, 1, 31), ["NVDA"])
    else:
        collect(config.backtest.start_date, config.backtest.end_date,
                list(QUERY_KEYWORDS.keys()))


if __name__ == "__main__":
    main()
