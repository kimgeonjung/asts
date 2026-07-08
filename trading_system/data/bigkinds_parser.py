"""빅카인즈(BigKinds) 수동 다운로드 엑셀 -> 정제 뉴스 DataFrame 파서.

입력:
    data/bigkinds_raw/{sector}/*.xlsx
    - 섹터는 **폴더 위치**로 구분한다(파일명 규칙에 의존하지 않는다).
      빅카인즈 기본 다운로드명(예: "ssl NewsResult_20230701-20231231.xlsx")을
      그대로 두어도 되며, 폴더 안의 모든 xlsx를 병합한다.
    - sector ∈ {semiconductor, battery, internet, auto}
    - .xlsx 이외 파일(Zone.Identifier, 엑셀 임시 ~$ 락파일 등)은 무시한다.

파이프라인:
    엑셀 로드 → 컬럼 표준화 → 병합 → 뉴스 식별자 중복 제거
    → 일자 datetime 변환 → 유니버스 종목명 태깅(복수 매핑 가능)
    → data/news_processed/kr_news.parquet 저장

컬럼 매핑:
- 실측 빅카인즈 헤더(뉴스 식별자/일자/언론사/제목/본문/URL)를 COLUMN_MAP으로
  표준화한다. 다운로드 설정이 달라 헤더가 바뀌면 COLUMN_MAP만 수정하면 된다.
- parquet 저장에는 pyarrow가 필요하다(requirements 참고).
"""

import logging
import warnings
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

RAW_DIR = Path(__file__).resolve().parent / "bigkinds_raw"
PROCESSED_PATH = Path(__file__).resolve().parent / "news_processed" / "kr_news.parquet"

SECTORS = ["semiconductor", "battery", "internet", "auto"]

# 빅카인즈 기본 컬럼명 -> 내부 표준 컬럼명.
# 헤더가 다르면 이 매핑만 수정하면 된다(실측 헤더 기준으로 이미 맞춰짐).
#
# ⚠️ orgs/keywords/features(기관/키워드/특성추출)는 **종목 태깅 전용**이다.
#    빅카인즈가 기사에서 사전 추출한 엔티티라 종목명 탐지 재현율을 크게 높인다.
#    단, 감성 분석 입력에는 쓰지 않는다(감성은 제목+본문 200자만 사용). 따라서
#    이 3개 컬럼은 태깅 후 저장 직전에 제거한다(build_processed 참조).
COLUMN_MAP = {
    "뉴스 식별자": "news_id",
    "일자": "date",
    "언론사": "press",
    "제목": "title",
    "본문": "body",       # 빅카인즈 본문은 200자로 잘려 제공됨
    "URL": "url",
    "기관": "orgs",                       # 태깅 전용
    "키워드": "keywords",                 # 태깅 전용
    "특성추출(가중치순 상위 50개)": "features",  # 태깅 전용
}

# 태깅용 텍스트 소스(제목+본문 + 엔티티 컬럼). 감성 입력과 분리된 별도 소스임.
TAG_TEXT_COLUMNS = ["title", "body", "orgs", "keywords", "features"]
# 저장 직전 제거할 태깅 전용 컬럼(감성 파이프라인으로 새어나가지 않게).
TAG_ONLY_COLUMNS = ["orgs", "keywords", "features"]

# 유니버스 9종목 태깅 규칙.
#   aliases: 대표 종목명 후보(별칭 포함).
#   exclude: 별도로 상장된 자회사명. 태깅 텍스트에서 이 이름들을 먼저 제거한 뒤에도
#            대표 별칭이 남아야 태깅한다. 즉 "자회사만 언급"된 기사가 모회사로
#            오태깅되는 것을 막는다(예: '카카오뱅크' 기사 → 카카오(035720) 태깅 금지).
STOCK_TAG_RULES = {
    "005930": {"aliases": ["삼성전자"]},
    "000660": {"aliases": ["SK하이닉스", "하이닉스"]},
    "011070": {"aliases": ["LG이노텍", "이노텍"]},
    "086520": {"aliases": ["에코프로"],
               # 에코프로비엠(247540)·에코프로에이치엔(383310)은 별도 상장 자회사.
               # 에코프로머티(에코프로머티리얼즈, 450080)도 별도 상장이라 함께 배제.
               "exclude": ["에코프로비엠", "에코프로에이치엔", "에코프로머티"]},
    "003670": {"aliases": ["포스코퓨처엠", "포스코케미칼"]},
    "035720": {"aliases": ["카카오"],
               "exclude": ["카카오뱅크", "카카오페이", "카카오게임즈",
                           "카카오모빌리티", "카카오엔터"]},
    "035420": {"aliases": ["네이버", "NAVER"],
               # 네이버웹툰(WBTN, 나스닥 상장)·네이버파이낸셜(비상장) 자회사 언급 배제.
               "exclude": ["네이버웹툰", "네이버파이낸셜"]},
    "005380": {"aliases": ["현대차", "현대자동차"]},
    # '기아'는 짧아 오탐 위험(기아대책/飢餓 등). 실측 확인 결과 자동차 섹터
    # 뉴스에선 무시 가능 수준이라 별도 배제 없이 둔다('기아차'는 정상 매칭).
    "000270": {"aliases": ["기아"]},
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


def _rule_matches(text: str, rule: dict, apply_exclusions: bool = True) -> bool:
    """태깅 텍스트가 규칙에 매칭되는지.

    exclude(자회사명)를 먼저 제거한 뒤에도 대표 별칭이 남아야 매칭으로 본다.
    apply_exclusions=False면 배제 없이 별칭만 검사(배제 효과 비교용).
    """
    if apply_exclusions and rule.get("exclude"):
        for sub in rule["exclude"]:
            text = text.replace(sub, " ")
    return any(alias in text for alias in rule["aliases"])


def tag_stocks(df: pd.DataFrame, apply_exclusions: bool = True) -> pd.DataFrame:
    """태깅 텍스트(제목+본문+엔티티 컬럼)에 종목명이 있으면 stock_codes(list) 부여.

    - 태깅 소스는 TAG_TEXT_COLUMNS(제목/본문/기관/키워드/특성추출). 엔티티 컬럼은
      빅카인즈 사전추출값으로 태깅 재현율을 높이며, 감성 입력에는 쓰이지 않는다.
    - 자회사만 언급된 기사가 모회사로 오태깅되지 않도록 배제 규칙 적용
      (apply_exclusions=False로 끄면 배제 전 결과를 얻어 효과를 비교할 수 있다).
    - 한 기사가 복수 종목에 매핑될 수 있다(list). 매칭 없으면 빈 리스트.
    """
    if df.empty:
        out = df.copy()
        out["stock_codes"] = pd.Series(dtype=object)
        return out

    text = pd.Series("", index=df.index)
    for col in TAG_TEXT_COLUMNS:
        if col in df.columns:
            text = text + " " + df[col].fillna("").astype(str)

    def _codes(s: str) -> list:
        return [code for code, rule in STOCK_TAG_RULES.items()
                if _rule_matches(s, rule, apply_exclusions)]

    out = df.copy()
    out["stock_codes"] = text.map(_codes)
    return out


def build_processed(frames: list) -> pd.DataFrame:
    """원본 프레임 리스트 -> 정제 완료 DataFrame (전체 파이프라인).

    엔티티 컬럼은 태깅에만 쓰고, 결과(kr_news.parquet)에는 남기지 않는다.
    """
    df = merge_frames([normalize_columns(f) for f in frames])
    df = deduplicate(df)
    df = parse_dates(df)
    df = tag_stocks(df)
    # 태깅 전용 엔티티 컬럼 제거 → 저장물은 감성 파이프라인이 쓰는 컬럼만 유지
    df = df.drop(columns=[c for c in TAG_ONLY_COLUMNS if c in df.columns])
    return df


# ----------------------------------------------------------------------
# 파일 I/O (실데이터 필요, 테스트 보류 대상)
# ----------------------------------------------------------------------

def _is_valid_xlsx(path: Path) -> bool:
    """실제 병합 대상 xlsx인지. 엑셀 임시 락파일(~$)·숨김파일은 제외."""
    return (
        path.is_file()
        and path.suffix.lower() == ".xlsx"
        and not path.name.startswith("~$")
        and not path.name.startswith(".")
    )


def load_sector_files(sector: str) -> list:
    """data/bigkinds_raw/{sector}/ 안의 모든 xlsx를 읽어 DataFrame 리스트로 반환.

    - 섹터는 폴더 위치로 결정(파일명 무관), 폴더 내 xlsx 전부 병합.
    - Zone.Identifier·~$락파일 등 비-xlsx는 무시.
    - 대용량 대비 COLUMN_MAP에 정의된 컬럼만 읽는다(usecols). openpyxl 필요.
    """
    sector_dir = RAW_DIR / sector
    if not sector_dir.exists():
        logger.warning("섹터 폴더 없음: %s", sector_dir)
        return []

    wanted = set(COLUMN_MAP.keys())
    frames = []
    for path in sorted(p for p in sector_dir.iterdir() if _is_valid_xlsx(p)):
        try:
            # 필요한 컬럼만 로드(usecols 콜백). 헤더가 달라 하나도 안 맞으면
            # 전체 로드로 폴백하여 원인 파악이 가능하도록 한다.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # openpyxl 기본 스타일 경고 억제
                df = pd.read_excel(path, usecols=lambda c: c in wanted)
                if df.shape[1] == 0:
                    df = pd.read_excel(path)
            frames.append(df)
            logger.info("로드: %s (%d행)", path.name, len(df))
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
