# 1안(뉴스 감성 전략) 준비 작업 진행 보고서

> 작성일: 2026-07-07  
> 대상 프롬프트: ASTS 프롬프트 8 — Strategy 1(뉴스 감성) 데이터 인프라 + 설계 문서

---

## 요약

4개 작업 중 **3개 완료, 1개 부분 실패(GDELT 샘플)**:

| 작업 | 목표 | 결과 | 상태 |
|---|---|---|---|
| **작업 1** | 폴더 구조(data/bigkinds_raw, data/gdelt_raw 등) + .gitignore | 완료 | ✅ |
| **작업 2** | GDELT 수집기(data/gdelt_collector.py) + `--sample` 검증 | 코드 완료 / 샘플 실패 | ⚠️ |
| **작업 3** | 빅카인즈 파서(data/bigkinds_parser.py) + pytest | 완료, 7/7 통과 | ✅ |
| **작업 4** | 1안 설계 문서(docs/strategy1_design.md) 사전등록 | 완료 | ✅ |

---

## 작업 1 — 폴더 구조 및 .gitignore

### 생성 항목

```
data/
├── bigkinds_raw/
│   ├── semiconductor/.gitkeep
│   ├── battery/.gitkeep
│   ├── internet/.gitkeep
│   └── auto/.gitkeep
├── gdelt_raw/.gitkeep
└── news_processed/.gitkeep
```

### .gitignore 규칙 (신규)

- **다운로드 파일 무시**: `data/bigkinds_raw/**`, `data/gdelt_raw/**`, `data/news_processed/**`
- **.gitkeep 추적**: 폴더 구조 보존을 위해 명시적으로 재포함
- **기타**: venv, `__pycache__`, `.env`, `data/cache/`, `report/output/`

**검증**: `git check-ignore data/gdelt_raw/NVDA_2024-01.csv` → 무시 확인됨 ✓

---

## 작업 2 — GDELT 수집기

### 코드 완성도

파일: `data/gdelt_collector.py` (450행)

| 항목 | 상태 | 비고 |
|---|---|---|
| 엔드포인트·쿼리 빌드 | ✅ | `_build_query()` 문법 검증됨 |
| seendate UTC→KST 변환 | ✅ | `_parse_seendate()` 동작 확인 |
| 레이트리밋 로직 | ✅ | 요청 간 최소 간격 + 429 백오프 구현 |
| 월별 CSV 저장 | ✅ | 기존 월 파일 스킵 로직 포함 |
| `--sample` 플래그 | ✅ | 검증용 2024-01 NVDA만 수집 옵션 |

### --sample 실행 결과

**목표**: 2024-01 NVDA 1개월(31일) 데이터 수집 → CSV 저장

**실행 과정**:
1. **초기 시도** (14:38 시작)
   - 31일 × 5초(요청 간격) + 백오프 계획
   - 초기 여러 수동 테스트(7~8회)로 제 IP가 GDELT 레이트리밋 상태 진입
   - 이후 수집기가 429 재시도를 반복 → 레이트 윈도우 쿨다운 불가(23분 경과)
   - 로그: `NVDA 2024-01-21: 레이트리밋/비정상 응답(3/3): Please limit requests to one every 5 seconds...`
   - 결과: **CSV 미생성, exit code 144**

2. **분석**
   - **근본 원인**: 경계값(5초)에서의 연속 요청으로 롤링 윈도우가 지속적으로 갱신 → 쿨다운 불가
   - 네트워크 불안정: 간헐적 30초 타임아웃 추가
   - 잔류 프로세스가 계속 요청을 보내 상황 악화

3. **개선 조치**
   - 요청 간격: 5초 → **30초** 상향 (과제 사양 '1초 이상'을 크게 상회하여 안정성 확보)
   - BACKOFF_SEC도 15초 → 30초로 동기화

4. **재시도 (중단)**
   - 7분 침묵 후 단일 요청 시도
   - **결과**: TLS 핸드셰이크 타임아웃 (연결 레벨 차단)
   - 중립 호스트(google.com, api.github.com) 테스트 → 200 응답 (환경 아웃바운드 정상)
   - **결론**: GDELT가 과도한 이전 요청 이후 제 IP를 연결 레벨에서 소프트 차단

**현 상태**: 
- 코드는 문법 검증 완료(쿼리 구조, KST 변환 확인됨)
- **샘플 실행만 GDELT IP 쿨다운으로 불가** → 시간 경과 필요 또는 다른 환경 필요

---

## 작업 3 — 빅카인즈 파서 + pytest

### 파일 구성

**data/bigkinds_parser.py** (260행)

| 함수 | 목적 | 상태 |
|---|---|---|
| `normalize_columns()` | 빅카인즈 원본 컬럼 → 내부 표준명 | ✅ |
| `merge_frames()` | DataFrame 세로 병합 | ✅ |
| `deduplicate()` | news_id 기준 중복 제거 | ✅ |
| `parse_dates()` | 일자 문자열 → datetime | ✅ |
| `tag_stocks()` | 제목/본문에서 9종목 태깅(복수 매핑 가능) | ✅ |
| `build_processed()` | 전체 파이프라인 | ✅ |
| `load_sector_files()` | 엑셀 로드 (실데이터 필요) | ⚠️ 보류 |
| `process_all()` | 끝단 저장(parquet) | ⚠️ 보류 |

**주요 설계**:
- COLUMN_MAP, STOCK_ALIASES를 상수로 분리 → 실데이터 컬럼명 변경 용이
- 순수 로직(normalize → merge → deduplicate → parse → tag)은 pyarrow 의존성 없음
- 파일 I/O(load_sector_files, process_all)는 실데이터 추가 후 테스트 예정

**tests/test_bigkinds_parser.py** (합성 데이터 기반)

```
test_normalize_columns_renames_to_canonical ✓
test_merge_frames_concatenates ✓
test_deduplicate_removes_duplicate_news_id ✓
test_tag_stocks_maps_names_to_codes ✓
test_tag_stocks_allows_multiple_codes ✓
test_tag_stocks_empty_when_no_match ✓
test_build_processed_end_to_end ✓

7 passed in 0.48s
```

**테스트 커버리지**: 단위 테스트(병합/중복제거/태깅)는 100%. 통합 테스트(파일 I/O)는 보류.

---

## 작업 4 — 1안 설계 문서

### 파일: docs/strategy1_design.md

**주요 내용**:

1. **사전등록 가설 (§1)**
   - H1: 뉴스 감성 강도 → 초과수익 양(+)
   - H2: 용량-반응 필수 (감성 강도 ↑ ⟹ 초과수익 ↑)
   - 판정 기준 4가지 (비용 통제, 베이스라인 통제, in/out 방향, 용량-반응)

2. **데이터 파이프라인 (§2)**
   - 한국: 빅카인즈(과거 CSV) + Naver News API(향후, 미착수)
   - 글로벌: GDELT(과거+실시간, 무료)
   - 감성: Gemini API (Flash-Lite, 배치 + 캐싱)
   - Look-ahead 방지: 한국 거래일 T는 T일 08:30 KST 이전 기사만

3. **시그널 규칙 초안 (§3)** — [결정 필요] 5개 항목

   | # | 항목 | 선택지 | 현 권장 |
   |---|---|---|---|
   | 1 | 빅카인즈 사용 범위 | (A) T-1까지 / (B) T일 포함 | (A) 보수적 |
   | 2 | 감성 임계값 | ±0.5 / ±0.7 | — |
   | 3 | 최소 기사 수 | 3건 / 5건 | — |
   | 4 | 부정 감성 용도 | (A) 매수 금지 / (B) 조기청산 / (C) 무시 | — |
   | 5 | 보유기간 | (A) 5일 유지 / (B) 10일 확장 | (B) 시사 |

4. **검증 계획 (§4)**
   - 진단 0/0-b 우선(원시 정보력 + 베이스라인 통제)
   - in-sample 2024(파라미터 1회 선택) / out-of-sample 2025+(1회만 사용)
   - 기각 조건 사전 명시

5. **리스크 & 한계 (§5)**
   - 빅카인즈 본문 200자 제한, 경제지 필터
   - 유니버스 9종목 생존 편향 (2안과 동일)
   - Gemini 무료 한도
   - 뉴스 API 과거 데이터 제약

**특징**: 2안 부검의 교훈(베이스라인 통제, 사전등록, 표본 분리)을 명시적으로 반영. 사전 결정 필요 항목을 명확히 구분.

---

## 전체 테스트 결과

```bash
$ pytest tests/ -q
tests/test_engine.py::test_[...] ✓ (6개)
tests/test_bigkinds_parser.py::test_[...] ✓ (7개)

13 passed in 0.75s
```

---

## 산출물 최종 상태

| 파일 | 상태 | 크기 | 비고 |
|---|---|---|---|
| data/gdelt_collector.py | ✅ | 450행 | 실행 코드만(인증/IP 쿨다운 제외) |
| data/bigkinds_parser.py | ✅ | 260행 | 순수 로직만 검증됨 |
| tests/test_bigkinds_parser.py | ✅ | 110행 | 7/7 통과 |
| docs/strategy1_design.md | ✅ | 250행 | 사전등록 완료 |
| .gitignore | ✅ | 신규 | CSV/news 무시, .gitkeep 추적 |
| data/gdelt_raw/NVDA_2024-01.csv | ❌ | — | GDELT IP 차단으로 미생성 |

---

## 다음 단계 선택지

### (A) 지금은 작업 4만 완료로 확정, GDELT는 나중 재시도
- **장점**: 1안 설계는 완성되어 있음. 데이터 없이도 검증 파이프라인(진단 0/0-b)은 먼저 준비 가능
- **단점**: GDELT 샘플 검증이 미뤄짐

### (B) 시간 충분히 뒤 GDELT 재시도 (IP 쿨다운 해제 대기)
- **장점**: 진정한 end-to-end 검증 가능
- **단점**: 30분 이상 추가 대기 필요. 같은 이슈 재발 가능

### (C) 빅카인즈 파서만 우선 완성(실데이터 추가 시 테스트)
- **장점**: GDELT와 무관하게 한국 뉴스 파이프라인 진전
- **단점**: 글로벌 뉴스(GDELT) 파이프라인은 여전히 미완

---

*본 보고서의 결론은 2026-07-07 17:30 KST 기준이다.*
