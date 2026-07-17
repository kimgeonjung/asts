"""가설 A — 감성 서프라이즈 시그널 진단.

1안(감성 수준) 진단 파이프라인(backtest/diagnostics_sentiment.py)을 서프라이즈
시그널에 적용한다. 시그널 소스만 '감성 수준'에서 '감성 서프라이즈(평소 대비
변화량)'로 바뀌고, 측정 항목(후보일·원시수익·유니버스초과·종목통제초과·
용량-반응·음의 시그널)과 타이밍(entry_day 공용)은 동일하다.

시그널: surprise >= 임계값 AND n_relevant >= 3(수정안1 고정) AND valid_baseline
탐색 공간: K{5,10} × 임계값{+0.3,+0.5} = 4조합 (hypothesis_backlog.md 수정안1)

⚠️ 진단 정식 실행은 **2023 하반기 감성 적재 완료 후 1회**가 원칙이다. 2023H2
   없이 실행하면 2024 초 시그널의 baseline이 부실해 K=10 조합이 구조적으로
   불리해진다. 그 전 실행은 예비(파라미터 선택 금지 배너)로만 취급한다.

실행: `python main.py --diagnose-surprise`
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from data.collector import KR_INDEX
from backtest.diagnostics import (
    AXISLINE, MUTED, SERIES,
    _base_layout, _fmt, _print_table, _regime_series, build_baseline_universe,
)
from backtest.diagnostics_sentiment import (
    MIN_N, PRELIM_BANNER, SENT_HORIZONS, TICKER_NAMES, UNIVERSE,
    _coverage_lines, _excess, _hlabel, _hstats, _ticker_baseline_means,
    _ticker_controlled_stats, _verify_no_lookahead, compute_coverage,
    load_sentiment, print_coverage, signal_forward_returns, _render_html,
)
from strategy.common import entry_day  # noqa: F401 (공용 타이밍 사용 표식)
from strategy.surprise import compute_surprise

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "report" / "output"

# 사전등록 탐색 공간 (hypothesis_backlog.md 수정안1).
K_CANDIDATES = [5, 10]
SURPRISE_THRESHOLDS = [0.3, 0.5]
MIN_ARTICLES = 3                    # 수정안1: 3건 고정
COMBOS = [(k, thr) for k in K_CANDIDATES for thr in SURPRISE_THRESHOLDS]

# 용량-반응: 서프라이즈 크기 구간. [하한, 상한)
SURP_DOSE_BINS = [("약(0.3~0.5)", 0.3, 0.5), ("강(0.5+)", 0.5, np.inf)]


def _combo_label(k, thr):
    return f"K{k}·+{thr}"


# ======================================================================
# 시그널 추출 + forward return
# ======================================================================

def extract_surprise_signals(surp_df, threshold, min_articles=MIN_ARTICLES, direction="pos"):
    """서프라이즈 시그널 후보일 추출.

    조건: |surprise| >= 임계값 AND n_relevant >= min_articles AND valid_baseline.
    valid_baseline(과거 관측 5회 이상)을 반드시 만족해야 기준선을 신뢰한다.
    """
    if surp_df.empty:
        return surp_df.copy()
    m = (surp_df["n_relevant"] >= min_articles) & surp_df["valid_baseline"]
    if direction == "pos":
        m = m & (surp_df["surprise"] >= threshold)
    else:
        m = m & (surp_df["surprise"] <= -threshold)
    return surp_df[m].copy()


def surprise_forward_returns(sig_df, kr_data):
    """시그널 후보일의 forward return + surprise 값 부착.

    signal_forward_returns(진단 공용)를 재사용하고, 용량-반응용으로 surprise를
    (ticker, news_date) 키로 다시 붙인다.
    """
    if sig_df.empty:
        cols = ["ticker", "news_date", "entry_date", "sentiment", "n_relevant",
                "surprise"] + [f"ret_{h}" for h in SENT_HORIZONS]
        return pd.DataFrame(columns=cols)
    src = sig_df.rename(columns={"date": "news_date"})
    fr = signal_forward_returns(src, kr_data)
    key = src[["ticker", "news_date", "surprise"]]
    return fr.merge(key, on=["ticker", "news_date"], how="left")


# ======================================================================
# 측정 1~5 + A-1 분리집계
# ======================================================================

def diagnose_signal_counts(surprise_by_k):
    """[측정1] 조합별 시그널 후보일 수 (양/음 대칭, 종목별)."""
    print("\n" + "=" * 72)
    print("[측정1] 서프라이즈 조합별 시그널 후보일 수 (양의 서프라이즈 / 음의)")
    print("=" * 72)
    result = {}
    for k, thr in COMBOS:
        surp = surprise_by_k[k]
        pos = extract_surprise_signals(surp, thr, direction="pos")
        neg = extract_surprise_signals(surp, thr, direction="neg")
        result[(k, thr)] = {"pos": pos, "neg": neg}
        print(f"\n── {_combo_label(k, thr)} (surprise≥{thr}, 최소 {MIN_ARTICLES}건, "
              f"valid_baseline) → 양 {len(pos)}건 / 음 {len(neg)}건 ──")
        rows = []
        for code in UNIVERSE:
            np_ = int((pos["ticker"] == code).sum()) if not pos.empty else 0
            nn_ = int((neg["ticker"] == code).sum()) if not neg.empty else 0
            if np_ or nn_:
                rows.append([code, TICKER_NAMES.get(code, ""), np_, nn_])
        _print_table(["종목", "이름", "양", "음"], rows) if rows else print("  (시그널 없음)")
    return result


def diagnose_raw_and_excess(counts, baseline):
    """[측정2·3] 조합별 원시수익 + 유니버스/종목통제 초과수익 (2종 병렬)."""
    print("\n" + "=" * 72)
    print("[측정2·3] 서프라이즈 조합별 원시 수익 + 초과수익 (유니버스 / 종목통제)")
    print("=" * 72)
    print("해석: 종목통제 초과가 비용(0.7%)을 넘어야 진짜 엣지. 1안처럼 유니버스")
    print("      초과만 양수면 추세 종목(하이닉스 등) 쏠림 착시일 수 있음")

    base_stats = _hstats(baseline)
    tkr_means = _ticker_baseline_means(baseline)
    print(f"\n── 무조건부 베이스라인 (9종목 × 분석기간, 표본 {len(baseline)}건) ──")
    _print_table(["보유기간", "표본", "평균%", "중앙값%", "승률%"],
                 [[_hlabel(s["h"]), s["n"], _fmt(s["mean"]), _fmt(s["median"]),
                   _fmt(s["win_rate"], "{:.1f}")] for s in base_stats])

    result = {"combos": {}}
    for k, thr in COMBOS:
        pos = counts[(k, thr)]["pos_fr"]
        print(f"\n── {_combo_label(k, thr)} (양의 서프라이즈, 표본 {len(pos)}건) ──")
        if pos.empty:
            print("  (표본 없음)")
            result["combos"][(k, thr)] = []
            continue
        sig_stats = _hstats(pos)
        tc_stats = _ticker_controlled_stats(pos, tkr_means)
        rows, exc_list = [], []
        for s, b, tc in zip(sig_stats, base_stats, tc_stats):
            ex = _excess(s["mean"], b["mean"])
            exc_list.append({"h": s["h"], "mean": s["mean"], "excess": ex,
                             "excess_ticker": tc["mean"], "n": s["n"],
                             "win_rate": s["win_rate"]})
            note = "" if s["n"] >= MIN_N else f"n<{MIN_N} 판단불가"
            rows.append([_hlabel(s["h"]), s["n"], _fmt(s["mean"], "{:+.2f}"),
                         _fmt(ex, "{:+.2f}"), _fmt(tc["mean"], "{:+.2f}"),
                         _fmt(s["win_rate"], "{:.1f}"), note])
        _print_table(["보유기간", "표본", "시그널%", "유니버스초과%p",
                      "종목통제초과%p", "승률%", "비고"], rows)
        result["combos"][(k, thr)] = exc_list
    return result


def diagnose_dose_response(surprise_by_k, kr_data, baseline):
    """[측정4] 용량-반응: 서프라이즈 크기 구간(0.3~0.5 vs 0.5+)별 초과수익.

    강 구간 표본 20건 미만이면 '미검증' 표기하고 in-sample 탈락 사유로 쓰지
    않는다(설계 §4-6-4 준용 — out-of-sample로 이월).
    """
    print("\n" + "=" * 72)
    print("[측정4] 용량-반응 (서프라이즈 크기 구간별 초과수익, K=5 기준 · 최소 3건)")
    print("=" * 72)
    print("해석: 강(0.5+) 초과 > 약(0.3~0.5) 초과 이어야 인과 성립. 역전 시 경고")

    base_means = {s["h"]: s["mean"] for s in _hstats(baseline)}
    # 용량-반응은 대표로 K=5 서프라이즈에서 0.3 이상 전체를 구간 분할
    pool = extract_surprise_signals(surprise_by_k[5], 0.3, direction="pos")
    fr = surprise_forward_returns(pool, kr_data)

    bin_excess, rows, strong_n = {}, [], 0
    for label, lo, hi in SURP_DOSE_BINS:
        sub = fr[(fr["surprise"] >= lo) & (fr["surprise"] < hi)]
        if label.startswith("강"):
            strong_n = len(sub)
        stats = _hstats(sub)
        bin_excess[label] = {}
        cells = [label, len(sub)]
        for s in stats:
            ex = _excess(s["mean"], base_means.get(s["h"]))
            bin_excess[label][s["h"]] = ex
            cells.append(_fmt(ex, "{:+.2f}"))
        rows.append(cells)
    _print_table(["서프라이즈 강도", "표본"] + [_hlabel(h) for h in SENT_HORIZONS], rows)

    if strong_n < MIN_N:
        print(f"\n  ⚠ 강 구간 표본 {strong_n}건 < {MIN_N} → '미검증'. in-sample 탈락")
        print("    사유로 쓰지 않고 out-of-sample 판정으로 이월(§4-6-4).")
        return {"bin_excess": bin_excess, "verified": False, "strong_n": strong_n}

    weak, strong = SURP_DOSE_BINS[0][0], SURP_DOSE_BINS[1][0]
    reversals = [(h, bin_excess[weak][h], bin_excess[strong][h]) for h in SENT_HORIZONS
                 if bin_excess[weak].get(h) is not None and bin_excess[strong].get(h) is not None
                 and bin_excess[strong][h] < bin_excess[weak][h]]
    if reversals:
        print("\n  ⚠ 용량-반응 역전 감지 (강 < 약):")
        for h, ew, es in reversals:
            print(f"    · {_hlabel(h)}: 약 {ew:+.2f}%p > 강 {es:+.2f}%p")
    else:
        print("\n  용량-반응 역전 없음")
    return {"bin_excess": bin_excess, "verified": True, "strong_n": strong_n,
            "reversals": reversals}


def diagnose_negative(counts):
    """[측정5] 음의 서프라이즈 이후 수익률."""
    print("\n" + "=" * 72)
    print("[측정5] 음의 서프라이즈 이후 수익률")
    print("=" * 72)
    result = {}
    for k, thr in COMBOS:
        neg = counts[(k, thr)]["neg_fr"]
        print(f"\n── {_combo_label(k, thr)} (음의 서프라이즈, 표본 {len(neg)}건) ──")
        if neg.empty:
            print("  (표본 없음)")
            result[(k, thr)] = []
            continue
        stats = _hstats(neg)
        _print_table(["보유기간", "표본", "평균%", "중앙값%", "승률%"],
                     [[_hlabel(s["h"]), s["n"], _fmt(s["mean"], "{:+.2f}"),
                       _fmt(s["median"], "{:+.2f}"), _fmt(s["win_rate"], "{:.1f}")]
                      for s in stats])
        result[(k, thr)] = stats
    return result


def diagnose_concentration(surprise_by_k, counts):
    """[A-1 판정용] 종목별 시그널 분포 vs 종목별 감성 변동성.

    "고변동 종목에 시그널이 쏠리는지"를 실측한다. 쏠림이 확인되면 백로그 A-1
    (EWMA + z-score) 착수 근거가 된다. 대표로 K=5·임계값0.3 시그널 사용.
    """
    print("\n" + "=" * 72)
    print("[A-1 판정용] 종목별 시그널 쏠림 vs 감성 변동성")
    print("=" * 72)
    print("해석: 감성 std 높은 종목에 시그널이 몰리면 → A-1(z-score 표준화) 근거")

    surp = surprise_by_k[5]
    vol = surp.groupby("ticker")["sentiment"].std()
    pos = counts[(5, 0.3)]["pos"]
    cnt = pos["ticker"].value_counts() if not pos.empty else pd.Series(dtype=int)

    rows = []
    for code in UNIVERSE:
        n_sig = int(cnt.get(code, 0))
        std = vol.get(code)
        rows.append([code, TICKER_NAMES.get(code, ""), n_sig,
                     _fmt(std, "{:.3f}") if std is not None else "-"])
    rows.sort(key=lambda r: r[2], reverse=True)
    _print_table(["종목", "이름", "시그널수(K5·0.3)", "감성std"], rows)

    # 시그널수와 감성std의 순위상관 (쏠림 강도 지표)
    valid = [(r[2], float(r[3])) for r in rows if r[3] != "-"]
    if len(valid) >= 3:
        a = pd.Series([v[0] for v in valid]); b = pd.Series([v[1] for v in valid])
        rho = a.rank().corr(b.rank())
        print(f"\n  시그널수 vs 감성std 스피어만 상관: {_fmt(rho, '{:+.3f}')} "
              f"(양수 클수록 고변동 종목 쏠림)")
        return {"spearman": rho, "rows": rows}
    return {"spearman": None, "rows": rows}


# ======================================================================
# HTML
# ======================================================================

def _fig_counts(counts):
    fig = go.Figure()
    labels = [_combo_label(k, thr) for k, thr in COMBOS]
    fig.add_trace(go.Bar(x=labels, y=[len(counts[c]["pos"]) for c in COMBOS],
                         name="양의 서프라이즈", marker_color=SERIES[0]))
    fig.add_trace(go.Bar(x=labels, y=[len(counts[c]["neg"]) for c in COMBOS],
                         name="음의 서프라이즈", marker_color=SERIES[5]))
    _base_layout(fig, "서프라이즈 조합별 시그널 후보일 수", hovermode="x")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="일수")
    return fig


def _fig_excess(excess, key="excess_ticker",
                title="서프라이즈 조합별 종목통제 초과수익 (%p)"):
    fig = go.Figure()
    x = [_hlabel(h) for h in SENT_HORIZONS]
    for i, combo in enumerate(COMBOS):
        exc = excess["combos"].get(combo, [])
        if not exc:
            continue
        fig.add_trace(go.Bar(x=x, y=[e.get(key) for e in exc],
                             name=_combo_label(*combo),
                             marker_color=SERIES[i % len(SERIES)], opacity=0.85))
    fig.add_hline(y=0, line=dict(color=AXISLINE, width=1))
    _base_layout(fig, title, hovermode="x")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="초과수익 (%p)", ticksuffix="%")
    return fig


# ======================================================================
# 엔트리포인트
# ======================================================================

def _surprise_banner(cov, sent_df):
    """정식/예비 판정. 2024 완주 AND 2023 하반기 적재 둘 다여야 정식."""
    has_2023h2 = not sent_df[(sent_df["date"] >= "2023-07-01") &
                             (sent_df["date"] <= "2023-12-31")].empty
    if cov["complete"] and has_2023h2:
        return None
    reason = []
    if not cov["complete"]:
        reason.append("2024 미완주")
    if not has_2023h2:
        reason.append("2023 하반기 baseline 미적재")
    return (f"[예비 실행 — 파라미터 선택 금지] {', '.join(reason)}. "
            "2023H2 적재 + 2024 완주 후 정식 1회만 in-sample 선택에 사용.")


def run_surprise_diagnostics(data, sent_path=None, output_dir=None):
    """서프라이즈 진단 전체 실행: 커버리지 → 측정1~5 → A-1 → HTML."""
    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    kr_data = data["kr"]

    sent_df = load_sentiment(sent_path) if sent_path else load_sentiment()
    cov = compute_coverage(sent_df)
    banner = _surprise_banner(cov, sent_df)

    print("\n" + "#" * 72)
    if banner:
        print("# " + banner)
        print("#" * 72)
    print_coverage(sent_df, cov)
    if sent_df.empty:
        print("\n감성 데이터 없음 — 진단 건너뜀.")
        return {"coverage": cov, "banner": banner}

    # K별 서프라이즈 시계열 (캐시 안 함 — 매 실행 재계산)
    surprise_by_k = {k: compute_surprise(sent_df, k) for k in K_CANDIDATES}

    # 베이스라인 (분석기간 제한)
    kospi = kr_data.get(KR_INDEX)
    baseline = build_baseline_universe(data, _regime_series(kospi))
    p_start, p_end = sent_df["date"].min(), sent_df["date"].max()
    if not baseline.empty:
        baseline = baseline[(baseline["date"] >= p_start) & (baseline["date"] <= p_end)]

    counts = diagnose_signal_counts(surprise_by_k)
    for key, d in counts.items():
        d["pos_fr"] = surprise_forward_returns(d["pos"], kr_data)
        d["neg_fr"] = surprise_forward_returns(d["neg"], kr_data)
    _verify_no_lookahead(counts)

    excess = diagnose_raw_and_excess(counts, baseline)
    dose = diagnose_dose_response(surprise_by_k, kr_data, baseline)
    neg = diagnose_negative(counts)
    conc = diagnose_concentration(surprise_by_k, counts)

    figs = [_fig_counts(counts), _fig_excess(excess),
            _fig_excess(excess, key="excess", title="서프라이즈 조합별 유니버스 초과수익 (%p)")]
    _render_html(figs, banner, _coverage_lines(sent_df, cov),
                 output_dir / "diagnostics_surprise.html")
    print(f"\n진단 리포트 저장: {output_dir / 'diagnostics_surprise.html'}")
    if banner:
        print("\n# " + banner)
    return {"coverage": cov, "banner": banner, "counts": counts,
            "excess": excess, "dose": dose, "negative": neg, "concentration": conc}
