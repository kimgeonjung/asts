"""빅카인즈 파서 단위 테스트 (합성 데이터).

실제 빅카인즈 파일이 없으므로 파일 I/O(load_sector_files/process_all)는
테스트하지 않는다. 순수 로직 — 병합/중복제거/종목태깅 — 만 검증한다.
실데이터 통합 테스트는 data/bigkinds_raw/ 에 파일 추가 후 별도 진행.
"""

import pandas as pd

from data.bigkinds_parser import (
    build_processed,
    deduplicate,
    merge_frames,
    normalize_columns,
    tag_stocks,
)


def _synthetic_frame():
    """빅카인즈 다운로드 형식(원본 컬럼명)을 흉내 낸 5행 프레임."""
    return pd.DataFrame({
        "뉴스 식별자": ["N1", "N2", "N3", "N4", "N5"],
        "일자": ["20240102", "20240102", "20240103", "20240104", "20240105"],
        "언론사": ["매경", "한경", "매경", "연합", "조선"],
        "제목": [
            "삼성전자 신형 반도체 공개",
            "SK하이닉스 HBM 수요 급증",
            "카카오 신규 서비스 출시",       # 인터넷 섹터
            "삼성전자·SK하이닉스 동반 강세",  # 복수 종목 매핑
            "특별한 종목 언급 없는 시황 기사",  # 매칭 없음
        ],
        "본문": [
            "삼성전자가 새로운 칩을 발표했다. (200자 제한)",
            "하이닉스 실적이 개선되고 있다.",
            "카카오뱅크와 함께 성장 중이다.",
            "두 반도체 대장주가 나란히 올랐다.",
            "코스피가 보합권에서 마감했다.",
        ],
        "URL": [f"http://x/{i}" for i in range(1, 6)],
    })


def test_normalize_columns_renames_to_canonical():
    df = normalize_columns(_synthetic_frame())
    assert {"news_id", "date", "title", "body", "url"} <= set(df.columns)
    assert "뉴스 식별자" not in df.columns


def test_merge_frames_concatenates():
    a = normalize_columns(_synthetic_frame())
    b = normalize_columns(_synthetic_frame())
    merged = merge_frames([a, b])
    assert len(merged) == 10  # 5 + 5 (중복제거 전)


def test_deduplicate_removes_duplicate_news_id():
    a = normalize_columns(_synthetic_frame())
    b = normalize_columns(_synthetic_frame())  # 동일 news_id 5건 중복
    deduped = deduplicate(merge_frames([a, b]))
    assert len(deduped) == 5
    assert deduped["news_id"].is_unique


def test_tag_stocks_maps_names_to_codes():
    tagged = tag_stocks(normalize_columns(_synthetic_frame()))
    codes = tagged.set_index("news_id")["stock_codes"]
    # N1: 삼성전자
    assert codes["N1"] == ["005930"]
    # N2: 하이닉스(별칭) → SK하이닉스 코드
    assert codes["N2"] == ["000660"]
    # N3: 카카오
    assert codes["N3"] == ["035720"]


def test_tag_stocks_allows_multiple_codes():
    tagged = tag_stocks(normalize_columns(_synthetic_frame()))
    codes = tagged.set_index("news_id")["stock_codes"]
    # N4: 삼성전자 + SK하이닉스 동시 매핑
    assert set(codes["N4"]) == {"005930", "000660"}


def test_tag_stocks_empty_when_no_match():
    tagged = tag_stocks(normalize_columns(_synthetic_frame()))
    codes = tagged.set_index("news_id")["stock_codes"]
    # N5: 매칭 종목 없음
    assert codes["N5"] == []


def test_build_processed_end_to_end():
    df = build_processed([_synthetic_frame(), _synthetic_frame()])
    # 병합(10) → 중복제거(5), 일자 datetime, 태깅 컬럼 존재
    assert len(df) == 5
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert "stock_codes" in df.columns
    assert df.loc[df["news_id"] == "N4", "stock_codes"].iloc[0] == ["005930", "000660"]


# --- 배제 규칙(자회사 오태깅 방지) + 엔티티 컬럼 태깅 -------------------

def test_subsidiary_only_not_tagged_as_parent():
    # '카카오뱅크'만 언급, '카카오' 단독 언급 없음 -> 카카오(035720) 태깅 안 됨
    df = pd.DataFrame({"title": ["카카오뱅크 신용대출 확대"], "body": ["카카오페이도 참여"]})
    tagged = tag_stocks(df)
    assert tagged["stock_codes"].iloc[0] == []


def test_parent_tagged_when_mentioned_with_subsidiary():
    # '카카오'와 '카카오뱅크' 함께 언급 -> 카카오 태깅 됨
    df = pd.DataFrame({"title": ["카카오, 카카오뱅크 지분 확대"], "body": [""]})
    tagged = tag_stocks(df)
    assert tagged["stock_codes"].iloc[0] == ["035720"]


def test_ecopro_subsidiary_excluded():
    # 에코프로비엠만 언급 -> 에코프로(086520) 태깅 안 됨
    df = pd.DataFrame({"title": ["에코프로비엠 양극재 증설"], "body": [""]})
    assert tag_stocks(df)["stock_codes"].iloc[0] == []


def test_exclusions_toggle_off_tags_naively():
    # apply_exclusions=False면 배제 없이 '카카오' 부분매칭으로 태깅됨(배제 효과 비교용)
    df = pd.DataFrame({"title": ["카카오뱅크 신용대출 확대"], "body": [""]})
    assert tag_stocks(df, apply_exclusions=False)["stock_codes"].iloc[0] == ["035720"]


def test_tag_uses_entity_columns():
    # 제목/본문엔 종목명 없고 기관(orgs) 컬럼에만 있으면 -> 엔티티 소스로 태깅
    df = pd.DataFrame({
        "title": ["반도체 시장 전망"], "body": ["업황 분석"],
        "orgs": ["삼성전자,SK하이닉스"], "keywords": [""], "features": [""],
    })
    codes = tag_stocks(df)["stock_codes"].iloc[0]
    assert set(codes) == {"005930", "000660"}


def test_build_processed_drops_entity_columns():
    # 저장물에는 태깅 전용 엔티티 컬럼이 남지 않아야 함
    frame = pd.DataFrame({
        "뉴스 식별자": ["N1"], "일자": ["20240102"], "제목": ["삼성전자 신제품"],
        "본문": ["내용"], "기관": ["삼성전자"], "키워드": [""],
        "특성추출(가중치순 상위 50개)": [""],
    })
    df = build_processed([frame])
    for col in ("orgs", "keywords", "features"):
        assert col not in df.columns
    assert df["stock_codes"].iloc[0] == ["005930"]
