"""백테스팅 시스템 진입점.

사용법:
    python main.py                        # 1안(뉴스 감성) 백테스트 — in-sample
                                          #   미완주 시 가드가 차단 (--force 해제)
    python main.py --strategy us_kr       # 2안(미국-한국 시차, 기각됨) 백테스트
    python main.py --compare-weak --strategy us_kr  # 2안 WEAK 포함/미포함 비교
    python main.py --diagnose             # 2안 사인 진단 0~3
    python main.py --diagnose-sentiment   # 1안 감성 시그널 원시 정보력 진단
"""

import argparse
import logging

from config import config
from data.collector import DataCollector, KR_INDEX
from data.preprocessor import DataPreprocessor
from strategy.signal_us_kr import UsKrLinkedSignal
from strategy.signal_news import NewsSentimentSignal
from backtest.engine import BacktestEngine
from backtest.metrics import calculate_metrics
from backtest.diagnostics import run_diagnostics
from backtest.diagnostics_sentiment import (
    compute_coverage,
    load_sentiment,
    run_sentiment_diagnostics,
)
from backtest.diagnostics_surprise import run_surprise_diagnostics
from report.visualizer import Visualizer

logging.basicConfig(level=config.log_level)
logger = logging.getLogger(__name__)


def run_backtest(data: dict, include_weak: bool, strategy: str = "us_kr"):
    """시그널 생성 -> 백테스트 -> 지표 계산까지 수행."""
    config.trade.include_weak_signals = include_weak
    if strategy == "news":
        # 1안 보유기간: config.sentiment에서 주입 [in-sample 선택 후 확정]
        config.trade.max_holding_days = config.sentiment.holding_days_sentiment
        # 1안의 매매 필터는 임계값이고 strength(STRONG/WEAK)는 용량-반응 기록용.
        # 토글이 꺼져 있으면 WEAK 매수가 걸러져 임계값 의미가 왜곡되므로 켠다.
        config.trade.include_weak_signals = True
        signals = NewsSentimentSignal().generate(data)
    else:
        signals = UsKrLinkedSignal().generate(data)
    result = BacktestEngine().run(signals, data)
    metrics = calculate_metrics(result, data["kr"].get(KR_INDEX))
    return result, metrics


def _news_backtest_guard(force: bool) -> bool:
    """1안 실데이터 백테스트 가드. 실행 가능하면 True.

    in-sample(2024) 감성 분석 완주 전에 임의 파라미터로 백테스트를 돌리는 것
    자체가 사전등록 오염이므로, 커버리지 미완 상태에서는 차단한다.
    """
    cov = compute_coverage(load_sentiment())
    if cov["complete"]:
        return True
    if force:
        print("⚠️ [--force] in-sample 미완주 상태 강제 실행 — 이 결과로 파라미터를")
        print("   선택하면 사전등록 위반이다. 파이프라인 점검 외 용도로 쓰지 말 것.")
        return True
    print("=" * 70)
    print("[가드] --strategy news 백테스트 차단: in-sample(2024) 감성 분석 미완주.")
    print("  in-sample 선택 전에 임의 파라미터로 실데이터 백테스트를 돌리는 것")
    print("  자체가 사전등록 오염이다 (docs/strategy1_design.md §3).")
    print(f"  현재 커버리지: {cov['present']}/{cov['total']}종목, "
          f"9종목 공통 구간: "
          + (f"{cov['overlap_start']:%Y-%m-%d}~{cov['overlap_end']:%Y-%m-%d}"
             if cov["overlap_start"] is not None else "없음"))
    print("  진행 확인: ./scripts/daily_batch.sh --coverage-only")
    print("  (파이프라인 점검 목적의 강제 실행은 --force, 권장하지 않음)")
    print("=" * 70)
    return False


def _fmt(value, pattern="{:.1f}", fallback="-"):
    return pattern.format(value) if value is not None else fallback


def print_report(metrics: dict, label: str = ""):
    if "error" in metrics:
        print(f"[오류] {metrics['error']}")
        return

    t = metrics["trades"]

    # 청산 사유 콘솔 표기: 익절(TAKE_PROFIT+GAP_TAKE) / 손절(STOP_LOSS+GAP_STOP)
    # / 만료(TIME_EXIT) / 기타(SELL_SIGNAL 등)
    dist = t["exit_reason_dist"]
    take = dist.get("TAKE_PROFIT", 0) + dist.get("GAP_TAKE", 0)
    stop = dist.get("STOP_LOSS", 0) + dist.get("GAP_STOP", 0)
    time_exit = dist.get("TIME_EXIT", 0)
    etc = max(0.0, 100 - take - stop - time_exit) if dist else 0

    periods = {p["name"]: p for p in metrics["periods"]}
    bear = periods.get("약세/횡보", {})
    bull = periods.get("강세", {})
    up = metrics["by_regime"].get("UPTREND", {})
    down = metrics["by_regime"].get("DOWNTREND", {})
    gap = metrics["gap_analysis"]

    header = f"=== 백테스팅 결과{f' ({label})' if label else ''} ==="
    print()
    print(header)
    print(f"기간: {metrics['start_date']:%Y.%m} ~ {metrics['end_date']:%Y.%m}")
    print(f"초기 자본: {metrics['initial_capital']:,.0f}원")
    print(f"최종 자산: {metrics['final_value']:,.0f}원")
    print(f"총 수익률: {_fmt(metrics['total_return_pct'])}% / CAGR: {_fmt(metrics['cagr_pct'])}%")
    print(f"MDD: {_fmt(metrics['mdd_pct'])}% / 샤프 비율: {_fmt(metrics['sharpe'], '{:.2f}')}")
    print(
        f"벤치마크(KOSPI) 수익률: {_fmt(metrics['benchmark_return_pct'])}% "
        f"/ 알파: {_fmt(metrics['alpha_pct'])}%"
    )
    print(
        f"총 거래: {t['count']}회 / 승률: {_fmt(t['win_rate_pct'])}% "
        f"/ Profit Factor: {_fmt(t['profit_factor'], '{:.2f}')}"
    )
    print(
        f"청산 사유: 익절 {take:.0f}% | 손절 {stop:.0f}% | 만료 {time_exit:.0f}% | 기타 {etc:.0f}%"
    )
    print(
        f"[구간별] 약세: {_fmt(bear.get('return_pct'))}% (KOSPI {_fmt(bear.get('kospi_return_pct'))}%) "
        f"/ 강세: {_fmt(bull.get('return_pct'))}% (KOSPI {_fmt(bull.get('kospi_return_pct'))}%)"
    )
    print(
        f"[장세별] 상승장 승률 {_fmt(up.get('win_rate_pct'))}% "
        f"/ 하락장 승률 {_fmt(down.get('win_rate_pct'))}%"
    )
    print(
        f"[갭 분해] 평균 시가 갭: {_fmt(gap['avg_gap_pct'], '{:+.1f}')}% "
        f"/ 평균 시가 이후 수익: {_fmt(gap['avg_post_open_return_pct'], '{:+.1f}')}%"
    )
    print("====================")


def main():
    parser = argparse.ArgumentParser(description="한국 주식 미국-한국 연동 전략 백테스팅")
    parser.add_argument(
        "--compare-weak",
        action="store_true",
        help="include_weak_signals=False/True 두 케이스를 순차 실행해 비교",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="전략 사인(死因) 분리 진단 0~3 실행 (원인 규명 전용)",
    )
    parser.add_argument(
        "--diagnose-sentiment",
        action="store_true",
        help="감성 시그널 원시 정보력 진단 (진단 0/0-b 방법론, 매매규칙 제거)",
    )
    parser.add_argument(
        "--diagnose-surprise",
        action="store_true",
        help="가설 A: 감성 서프라이즈(변화량) 시그널 진단",
    )
    parser.add_argument(
        "--strategy",
        choices=["us_kr", "news"],
        default="news",
        help="백테스트 전략: us_kr(2안, 기각됨) / news(1안 뉴스 감성, 기본)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="news 전략의 in-sample 미완주 가드를 해제 (파이프라인 점검 전용)",
    )
    args = parser.parse_args()

    # 1안 실데이터 백테스트 가드 (진단 플래그는 자체 배너로 처리하므로 제외)
    if (args.strategy == "news" and not args.diagnose and not args.diagnose_sentiment
            and not args.diagnose_surprise and not _news_backtest_guard(args.force)):
        return

    logger.info("데이터 수집: %s ~ %s", config.backtest.start_date, config.backtest.end_date)
    raw_data = DataCollector().collect()
    data = DataPreprocessor().process(raw_data)
    kospi = data["kr"].get(KR_INDEX)

    if args.diagnose:
        run_diagnostics(data)
        return

    if args.diagnose_sentiment:
        run_sentiment_diagnostics(data)
        return

    if args.diagnose_surprise:
        run_surprise_diagnostics(data)
        return

    visualizer = Visualizer()

    if args.strategy == "news":
        # 1안: 임계값이 필터, WEAK 토글은 run_backtest가 강제로 켠다
        result, metrics = run_backtest(data, include_weak=True, strategy="news")
        print_report(metrics, label="1안 뉴스 감성")
        paths = visualizer.plot(result, metrics, kospi)
        if args.compare_weak:
            print("\n[안내] --compare-weak는 2안(us_kr) 전용 옵션이라 무시됨.")
        if paths:
            print(f"\n차트 저장 위치: {paths[0].parent}")
        return

    # 기본 케이스 (STRONG 시그널만)
    result, metrics = run_backtest(data, include_weak=False)
    print_report(metrics, label="STRONG만" if args.compare_weak else "")
    paths = visualizer.plot(result, metrics, kospi)

    if args.compare_weak:
        result_weak, metrics_weak = run_backtest(data, include_weak=True)
        print_report(metrics_weak, label="STRONG+WEAK")
        visualizer.plot(result_weak, metrics_weak, kospi, suffix="_weak")

        diff = metrics_weak["total_return_pct"] - metrics["total_return_pct"]
        print(f"\n[비교] WEAK 포함 시 총 수익률 변화: {diff:+.1f}%p "
              f"(거래 수 {metrics['trades']['count']} -> {metrics_weak['trades']['count']}회)")

    if paths:
        print(f"\n차트 저장 위치: {paths[0].parent}")


if __name__ == "__main__":
    main()
