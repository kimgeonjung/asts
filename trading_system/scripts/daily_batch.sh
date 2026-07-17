#!/usr/bin/env bash
# 일일 감성 분석 배치.
#   실행: ./scripts/daily_batch.sh              (배치 + 커버리지)
#         ./scripts/daily_batch.sh --coverage-only  (커버리지만, API 호출 없음)
# 동작: 감성 분석 실행 → 커버리지 매트릭스 출력 → logs/에 전체 로그 저장.
# 이어받기/일일 한도는 sentiment_analyzer가 자체 처리하므로 그냥 매일 1회
# 실행하면 된다 (캐시된 종목×일은 스킵, RPD 도달 시 자체 중단).
set -uo pipefail

# ── 분석 기간 (필요 시 여기만 수정) ──────────────────────────────────
# 가설 A(서프라이즈) baseline 소급용 최우선 구간: 2023 하반기.
# 완료 후 2025-01-01~2026-06-30으로 전환(A안 out-of-sample 검증용).
START="2023-07-01"
END="2023-12-31"
# ─────────────────────────────────────────────────────────────────────

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs
LOG="logs/sentiment_batch_$(date +%Y%m%d).log"

# shellcheck disable=SC1091
source venv/bin/activate

if [[ "${1:-}" != "--coverage-only" ]]; then
    echo "=== 감성 분석 배치: $START ~ $END ($(date '+%F %T')) ===" | tee -a "$LOG"
    echo "(전체 로그: $LOG)"
    # 전체 출력은 로그 파일에, 콘솔에는 핵심 라인만 필터해 표시
    python -m strategy.sentiment_analyzer --source bigkinds \
        --start-date "$START" --end-date "$END" >> "$LOG" 2>&1
    RC=$?
    echo "--- 배치 요약 (exit=$RC) ---"
    grep -E "기간필터|미분석|\[한도\]|\[중단\]|\[완료\]|실패 종목" "$LOG" | tail -6
    # "429"만으로 세면 로그 속 건수 표기(예: 1429건, 949건)에 우연히 낀
    # 부분 문자열까지 오검출된다. 실제 레이트리밋 응답 패턴만 잡는다.
    N429=$(grep -cE "429 Too Many Requests|RESOURCE_EXHAUSTED" "$LOG" || true)
    echo "429 발생 라인: $N429"
fi

echo ""
echo "=== 커버리지 매트릭스 ($(date '+%F %T')) ===" | tee -a "$LOG"
python - <<'PY' 2>&1 | tee -a "$LOG"
import pandas as pd
from strategy.sentiment_analyzer import KR_TICKER_NAMES
from backtest.diagnostics_sentiment import UNIVERSE, compute_coverage

df = pd.read_parquet("data/news_processed/sentiment_daily.parquet")
df["date"] = pd.to_datetime(df["date"])
print(f"누적: {len(df):,} 종목×일 / 기간 {df['date'].min():%Y-%m-%d} ~ {df['date'].max():%Y-%m-%d}")

tmp = df.copy()
tmp["ym"] = tmp["date"].dt.to_period("M").astype(str)
piv = tmp.pivot_table(index="ym", columns="ticker", values="date",
                      aggfunc="count", fill_value=0)
for c in UNIVERSE:
    if c not in piv.columns:
        piv[c] = 0
piv = piv[UNIVERSE]
print("연월     " + " ".join(f"{KR_TICKER_NAMES.get(c, c)[:4]:>5}" for c in UNIVERSE))
for ym in piv.index:
    print(f"{ym}  " + " ".join(f"{int(piv.loc[ym, c]):>5}" for c in UNIVERSE))

cov = compute_coverage(df)
print(f"\n커버된 종목: {cov['present']}/{cov['total']}")
if cov["overlap_start"] is not None:
    print(f"9종목 공통 커버 구간: {cov['overlap_start']:%Y-%m-%d} ~ {cov['overlap_end']:%Y-%m-%d}")
else:
    print("9종목 공통 커버 구간: 없음 (일부 종목 미분석)")
print("파라미터 선택 가능(2024 완주):", "예" if cov["complete"] else "아니오 — 예비 실행만 가능")
PY
