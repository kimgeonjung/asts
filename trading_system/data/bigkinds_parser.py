"""빅카인즈(BigKinds) 수동 다운로드 엑셀 -> 정제 뉴스 DataFrame 파서 (뼈대).

⚠️ 실행 테스트 보류: 현재 실제 빅카인즈 파일이 없다. 이 모듈은 코드 뼈대만
제공하며, 실데이터 통합 테스트는 data/bigkinds_raw/{sector}/ 에 실제 엑셀을
추가한 뒤 별도로 진행한다. 단위 로직(병합/중복제거/종목태깅)은 합성 데이터
pytest(tests/test_bigkinds_parser.py)로만 검증된 상태다.

입력:
    data/bigkinds_raw/{sector}/{sector}_{YYYY}H{1|2}.xlsx
    예) data/bigkinds_raw/semiconductor/semiconductor_2023H2.xlsx
    sector ∈ {semiconductor, battery, internet, auto}

파이프라인:
    엑셀 로드 → 컬럼 표준화 → 병합 → 뉴스 식별자 중복 제거
    → 일자 datetime 변환 → 유니버스 종목명 태깅(복수 매핑 가능)
    → data/news_processed/kr_news.parquet 저장

주의:
- 실제 빅카인즈 컬럼명은 다운로드 시점/설정에 따라 다를 수 있으므로
  COLUMN_MAP 상수로 분리했다. 실파일 확인 후 이 매핑만 수정하면 된다.
- parquet 저장에는 pyarrow가 필요하다(requirements 참고). 태깅/병합 등
  핵심 로직은 pyarrow 없이도 동작하며 테스트도 그렇게 구성했다.
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

RAW_DIR = Path(__file__).resolve().parent / "bigkinds_raw"
PROCESSED_PATH = Path(__file__).resolve().parent / "news_processed" / "kr_news.parquet"

SECTORS = ["semiconductor", "battery", "internet", "auto"]

# 빅카인즈 기본 컬럼명 -> 내부 표준 컬럼명.
# ⚠️ 실제 파일 확인 후 우변(빅카인즈 실제 헤더)만 조정하면 된다.
COLUMN_MAP = {
    "뉴스 식별자": "news_id",
    "일자": "date",
    "언론사": "press",
    "제목": "title",
    "본문": "body",       # 빅카인즈 본문은 200자로 잘려 제공됨
    "URL": "url",
}

# 유니버스 9종목: 종목코드 -> 제목/본문에서 탐지할 종목명 후보(별칭 포함).
# 주의: '카카오'는 카카오뱅크/페이 등, '에코프로'는 에코프로비엠 등도 매칭됨.
#       실데이터 태깅 정밀도는 실파일 확인 후 별칭 목록을 조정한다.
STOCK_ALIASES = {
    "005930": ["삼성전자"],
    "000660": ["SK하이닉스", "하이닉스"],
    "011070": ["LG이노텍", "이노텍"],
    "086520": ["에코프로"],
    "003670": ["포스코퓨처엠", "포스코케미칼"],
    "035720": ["카카오"],
    "035420": ["네이버", "NAVER"],
    "005380": ["현대차", "현대자동차"],
    "000270": ["기아"],
}


# ----------------------------------------------------------------------
# 순수 로직 (DataFrame -> DataFrame). pyarrow/openpyxl 불필요, 테스트 대상.
# ----------------------------------------------------------------------

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """빅카인즈 원본 컬럼명을 내부 표준명으로 변경(존재하는 것만)."""
    rename = {src: dst for src, dst in COLUMN_MAP.items() if src in df.columns}
    return df.rename(columns=rename)


def merge_frames(frames: list) -> pd.DataFrame:
    """여러 DataFrame을 세로 병합. 빈 입력은 빈 DataFrame."""
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """뉴스 식별자(news_id) 기준 중복 제거. 식별자 컬럼이 없으면 전체 행 기준."""
    if df.empty:
        return df
    subset = ["news_id"] if "news_id" in df.columns else None
    return df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """일자 컬럼(빅카인즈 'YYYYMMDD')을 datetime으로 변환."""
    if df.empty or "date" not in df.columns:
        return df
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(),
                                format="%Y%m%d", errors="coerce")
    return df


def tag_stocks(df: pd.DataFrame) -> pd.DataFrame:
    """제목+본문에 유니버스 종목명이 있으면 stock_codes(list)로 태깅.

    한 기사가 복수 종목에 매핑될 수 있다(list). 매칭 없으면 빈 리스트.
    """
    if df.empty:
        out = df.copy()
        out["stock_codes"] = pd.Series(dtype=object)
        return out

    title = df.get("title", pd.Series("", index=df.index)).fillna("")
    body = df.get("body", pd.Series("", index=df.index)).fillna("")
    text = title.astype(str) + " " + body.astype(str)

    def _codes(s: str) -> list:
        return [code for code, aliases in STOCK_ALIASES.items()
                if any(alias in s for alias in aliases)]

    out = df.copy()
    out["stock_codes"] = text.map(_codes)
    return out


def build_processed(frames: list) -> pd.DataFrame:
    """원본 프레임 리스트 -> 정제 완료 DataFrame (전체 파이프라인)."""
    df = merge_frames([normalize_columns(f) for f in frames])
    df = deduplicate(df)
    df = parse_dates(df)
    df = tag_stocks(df)
    return df


# ----------------------------------------------------------------------
# 파일 I/O (실데이터 필요, 테스트 보류 대상)
# ----------------------------------------------------------------------

def load_sector_files(sector: str) -> list:
    """data/bigkinds_raw/{sector}/*.xlsx 를 모두 읽어 DataFrame 리스트로 반환.

    ⚠️ 실데이터 없이는 빈 리스트를 반환한다. openpyxl 필요.
    """
    sector_dir = RAW_DIR / sector
    if not sector_dir.exists():
        logger.warning("섹터 폴더 없음: %s", sector_dir)
        return []
    frames = []
    for path in sorted(sector_dir.glob("*.xlsx")):
        try:
            frames.append(pd.read_excel(path))  # engine='openpyxl' 자동 선택
            logger.info("로드: %s", path.name)
        except Exception as exc:  # noqa: BLE001 - 실파일 포맷 편차 대비
            logger.error("로드 실패 %s: %s", path.name, exc)
    return frames


def process_all(save: bool = True) -> pd.DataFrame:
    """전 섹터 파일을 정제·병합하고 parquet으로 저장한다.

    ⚠️ 실데이터 추가 후 사용. 파일이 없으면 빈 결과.
    """
    all_frames = []
    for sector in SECTORS:
        all_frames.extend(load_sector_files(sector))

    df = build_processed(all_frames)

    if save and not df.empty:
        PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(PROCESSED_PATH, index=False)  # pyarrow 필요
        logger.info("저장: %s (%d건)", PROCESSED_PATH, len(df))
    elif df.empty:
        logger.warning("정제 결과가 비어 있습니다(실데이터 없음). 저장 생략.")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    process_all()
