"""감성 시그널 원시 정보력 진단 모듈 (진단 0/0-b 방법론의 감성 적용).

목적: 매매 규칙(익절/손절/비중/월한도)을 전부 제거하고, 뉴스 감성 시그널이
가진 **원시 정보력**만 측정한다. 2안 진단(backtest/diagnostics.py)의 진단 0
(원시 forward return) + 0-b(무조건부 베이스라인 대비 초과수익) 방법론을 그대로
감성 시그널에 적용한다.

타이밍 모델 (look-ahead 방지):
    뉴스일 D(=T-1)  →  시그널일 T(=D 다음 거래일)  →  진입 E(=T 다음 거래일) 시가
    즉 진입은 뉴스일로부터 **2거래일째 시가**. 진입일 E는 뉴스일 D보다 항상
    엄격히 뒤(E>D)이므로 미래 정보 누출이 구조적으로 불가능하다.
    forward return = 진입 시가 → {1,2,3,5,10}거래일 후 종가.

사전등록 조합 (docs/strategy1_design.md §3):
    (임계값, 최소 기사 수) ∈ {+0.5, +0.7} × {3건, 5건} = 4개 조합.
    부정 시그널(sentiment <= -임계값)도 대칭 집계하되 별도 표기.

⚠️ 이 모듈의 결과로 파라미터를 '선택'하지 않는다. 파라미터 선택은 2024년 감성
   분석이 **전 종목 완료된 뒤** in-sample 실행 1회로만 한다. 완료 전 실행은
   파이프라인 검증용 예비 실행이며 출력 상단에 배너로 표기된다.

실행: `python main.py --diagnose-sentiment`
결과: 콘솔 + report/output/diagnostics_sentiment.html (plotly)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from data.collector import KR_INDEX, KR_TICKERS
# 2안 진단 모듈의 검증된 헬퍼/팔레트 재사용 (중복 구현 방지)
from backtest.diagnostics import (
    AXISLINE, FONT, GRID, INK, INK2, MUTED, SERIES, SURFACE,
    _base_layout, _fmt, _forward_returns, _print_table, _regime_series,
    build_baseline_universe,
)
# 뉴스일→진입일 타이밍: 시그널 생성기(strategy/signal_news.py)와 공용 함수 공유.
# 진단이 측정한 수익률과 백테스트 체결 타이밍이 어긋나지 않도록 재구현 금지.
from strategy.common import ENTRY_LAG, entry_day as _entry_day

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "report" / "output"
SENT_PATH = Path(__file__).resolve().parent.parent / "data" / "news_processed" / "sentiment_daily.parquet"

# 코드 -> 종목명 (표시용). collector의 {name: code}를 뒤집는다.
TICKER_NAMES = {code: name for name, code in KR_TICKERS.items()}
UNIVERSE = list(KR_TICKERS.values())  # 9종목 코드

# 측정 보유기간 (거래일). 진입 시가 → h거래일 후 종가.
SENT_HORIZONS = [1, 2, 3, 5, 10]

# 사전등록 4개 조합.
THRESHOLDS = [0.5, 0.7]
MIN_ARTICLES = [3, 5]
COMBOS = [(t, m) for t in THRESHOLDS for m in MIN_ARTICLES]

# 용량-반응 감성 구간 (양의 시그널). [하한, 상한)
DOSE_BINS = [("약(0.5~0.7)", 0.5, 0.7), ("강(0.7+)", 0.7, np.inf)]

MIN_N = 20  # 이 미만 표본은 '통계 판단 불가'로 표기


# ======================================================================
# 데이터 로드 + 커버리지
# ======================================================================

def load_sentiment(path=SENT_PATH):
    """sentiment_daily.parquet 로드. date를 Timestamp로 변환."""
    if not Path(path).exists():
        return pd.DataFrame(columns=["ticker", "date", "sentiment", "n_relevant"])
    df = pd.read_parquet(path)
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    return df


def compute_coverage(sent_df, tickers=UNIVERSE):
    """종목별 분석 완료 커버리지 + 9종목 공통 커버 구간 계산.

    Returns dict:
      per_ticker: {code: {"n", "min", "max"}}
      present: 분석 데이터가 하나라도 있는 종목 수
      overlap_start/overlap_end: 9종목 모두 커버된 구간(교집합). 미충족 시 None.
      complete: 2024년을 9종목 모두 사실상 전부 커버하는가(파라미터 선택 가능 여부).
    """
    per = {}
    for code in tickers:
        sub = sent_df[sent_df["ticker"] == code]
        if sub.empty:
            per[code] = {"n": 0, "min": None, "max": None}
        else:
            per[code] = {"n": len(sub), "min": sub["date"].min(), "max": sub["date"].max()}

    covered = [c for c in tickers if per[c]["n"] > 0]
    present = len(covered)
    if present == len(tickers):
        overlap_start = max(per[c]["min"] for c in tickers)
        overlap_end = min(per[c]["max"] for c in tickers)
        if overlap_start > overlap_end:
            overlap_start = overlap_end = None
    else:
        overlap_start = overlap_end = None

    # 파라미터 선택 가능 = 9종목 전부 + 2024년 사실상 전부 커버
    complete = bool(
        present == len(tickers)
        and overlap_start is not None
        and overlap_start <= pd.Timestamp("2024-02-01")
        and overlap_end >= pd.Timestamp("2024-12-01")
    )
    return {
        "per_ticker": per, "present": present, "total": len(tickers),
        "overlap_start": overlap_start, "overlap_end": overlap_end,
        "complete": complete,
    }


def print_coverage(sent_df, cov):
    """커버리지 콘솔 출력: 종목별 요약 + 연월×종목 매트릭스."""
    print("\n" + "=" * 72)
    print("[커버리지] 감성 분석 완료 현황")
    print("=" * 72)
    if sent_df.empty:
        print("  감성 데이터 없음 (sentiment_daily.parquet 비어있음)")
        return
    print(f"  전체 분석: {len(sent_df):,} 종목×일 / 기간 "
          f"{sent_df['date'].min():%Y-%m-%d} ~ {sent_df['date'].max():%Y-%m-%d}")
    print(f"  커버된 종목: {cov['present']}/{cov['total']}")
    if cov["overlap_start"] is not None:
        print(f"  9종목 공통 커버 구간: {cov['overlap_start']:%Y-%m-%d} ~ "
              f"{cov['overlap_end']:%Y-%m-%d}")
    else:
        print("  9종목 공통 커버 구간: 없음 (일부 종목 미분석)")

    # 종목별 요약
    rows = []
    for code in UNIVERSE:
        p = cov["per_ticker"][code]
        rng = f"{p['min']:%Y-%m-%d}~{p['max']:%Y-%m-%d}" if p["n"] else "-"
        rows.append([code, TICKER_NAMES.get(code, ""), p["n"], rng])
    _print_table(["종목", "이름", "분석일수", "커버범위"], rows)

    # 연월 × 종목 매트릭스 (분석 일수)
    print("\n  [연월 × 종목 분석 일수 매트릭스]")
    tmp = sent_df.copy()
    tmp["ym"] = tmp["date"].dt.to_period("M").astype(str)
    pivot = tmp.pivot_table(index="ym", columns="ticker", values="date",
                            aggfunc="count", fill_value=0)
    for code in UNIVERSE:
        if code not in pivot.columns:
            pivot[code] = 0
    pivot = pivot[UNIVERSE]
    headers = ["연월"] + [TICKER_NAMES.get(c, c)[:4] for c in UNIVERSE]
    mrows = [[ym] + [int(pivot.loc[ym, c]) for c in UNIVERSE] for ym in pivot.index]
    _print_table(headers, mrows)


# ======================================================================
# 시그널 추출 + forward return
# ======================================================================

def extract_signals(sent_df, threshold, min_articles, direction="pos"):
    """(임계값, 최소 기사 수) 조합의 시그널 후보일 추출.

    direction="pos": sentiment >= +threshold, "neg": sentiment <= -threshold.
    두 방향 모두 n_relevant >= min_articles 조건을 함께 만족해야 한다.
    """
    if sent_df.empty:
        return sent_df.copy()
    m = sent_df["n_relevant"] >= min_articles
    if direction == "pos":
        m = m & (sent_df["sentiment"] >= threshold)
    else:
        m = m & (sent_df["sentiment"] <= -threshold)
    return sent_df[m].copy()


def signal_forward_returns(sig_df, kr_data, horizons=SENT_HORIZONS):
    """시그널 후보일 각각에 대해 진입일 시가 기준 forward return 계산.

    반환 컬럼: ticker, news_date, entry_date, sentiment, n_relevant, ret_{h}...
    """
    rows = []
    for r in sig_df.itertuples(index=False):
        px = kr_data.get(r.ticker)
        if px is None or px.empty or "Open" not in px.columns:
            continue
        entry = _entry_day(px.index, r.news_date if hasattr(r, "news_date") else r.date)
        if entry is None:
            continue
        fr = _forward_returns(px, entry, horizons)
        if all(fr[h] is None for h in horizons):
            continue
        news_date = r.news_date if hasattr(r, "news_date") else r.date
        row = {"ticker": r.ticker, "news_date": news_date, "entry_date": entry,
               "sentiment": r.sentiment, "n_relevant": r.n_relevant}
        for h in horizons:
            row[f"ret_{h}"] = fr[h]
        rows.append(row)
    cols = ["ticker", "news_date", "entry_date", "sentiment", "n_relevant"] + \
           [f"ret_{h}" for h in horizons]
    return pd.DataFrame(rows, columns=cols)


def _hstats(df, horizons=SENT_HORIZONS):
    """보유기간별 (표본, 평균%, 중앙값%, 승률%) 집계."""
    out = []
    for h in horizons:
        col = df[f"ret_{h}"].dropna() if not df.empty else pd.Series(dtype=float)
        n = len(col)
        out.append({"h": h, "n": n,
                    "mean": col.mean() if n else None,
                    "median": col.median() if n else None,
                    "win_rate": (col > 0).mean() * 100 if n else None})
    return out


def _excess(a, b):
    return a - b if a is not None and b is not None else None


def _ticker_baseline_means(baseline, horizons=SENT_HORIZONS):
    """종목별 무조건부 평균 수익률: {ticker: {h: mean%}}.

    유니버스 평균이 아니라 '그 종목 자신'의 전체 거래일 평균. 종목별 추세
    (예: 특정 종목 폭등기)로 인한 착시를 분리하는 종목 통제 베이스라인.
    """
    out = {}
    if baseline.empty:
        return out
    for ticker, g in baseline.groupby("ticker"):
        out[ticker] = {}
        for h in horizons:
            col = g[f"ret_{h}"].dropna()
            out[ticker][h] = col.mean() if len(col) else None
    return out


def _ticker_controlled_stats(fr_df, tkr_means, horizons=SENT_HORIZONS):
    """시그널 건별 (자기 종목 평균 차감) 초과수익의 보유기간별 평균.

    초과수익_i = ret_h(시그널 i) − 해당 종목의 무조건부 평균 ret_h.
    시그널 단위로 차감 후 평균하므로, 시그널이 특정 종목(추세 종목)에 몰려
    있어도 그 종목의 자체 드리프트가 초과수익으로 잡히지 않는다.
    """
    out = []
    for h in horizons:
        vals = []
        if not fr_df.empty:
            for r in fr_df.itertuples(index=False):
                ret = getattr(r, f"ret_{h}")
                base = tkr_means.get(r.ticker, {}).get(h)
                if ret is not None and not pd.isna(ret) and base is not None:
                    vals.append(ret - base)
        n = len(vals)
        out.append({"h": h, "n": n,
                    "mean": float(np.mean(vals)) if n else None,
                    "win_rate": float(np.mean([v > 0 for v in vals]) * 100) if n else None})
    return out


def _hlabel(h):
    return f"{h}일후"


# ======================================================================
# 진단 본체
# ======================================================================

def diagnose_signal_counts(sent_df):
    """[측정1] 조합별 시그널 후보일 수 (양/음 대칭, 종목별 표 포함)."""
    print("\n" + "=" * 72)
    print("[측정1] 사전등록 조합별 시그널 후보일 수 (양의 시그널 / 부정 시그널)")
    print("=" * 72)
    result = {}
    for thr, mn in COMBOS:
        pos = extract_signals(sent_df, thr, mn, "pos")
        neg = extract_signals(sent_df, thr, mn, "neg")
        result[(thr, mn)] = {"pos": pos, "neg": neg}
        print(f"\n── 임계값 ±{thr} · 최소 {mn}건 "
              f"→ 양의 시그널 {len(pos)}건 / 부정 시그널 {len(neg)}건 ──")
        rows = []
        for code in UNIVERSE:
            np_ = int((pos["ticker"] == code).sum()) if not pos.empty else 0
            nn_ = int((neg["ticker"] == code).sum()) if not neg.empty else 0
            if np_ or nn_:
                rows.append([code, TICKER_NAMES.get(code, ""), np_, nn_])
        if rows:
            _print_table(["종목", "이름", "양의시그널", "부정시그널"], rows)
        else:
            print("  (해당 조합 시그널 없음)")
    return result


def diagnose_raw_and_excess(counts, baseline, horizons=SENT_HORIZONS):
    """[측정2·3] 조합별 원시 forward return + 2종 베이스라인 대비 초과수익.

    초과수익을 두 방식으로 병렬 산출한다:
      · 유니버스 초과: 시그널 평균 − 유니버스 9종목 전체 평균 (기간 편향 통제)
      · 종목 통제 초과: 시그널 건별로 '그 종목 자신'의 무조건부 평균을 차감
        (종목별 추세 착시 통제 — 예: 시그널이 폭등 종목에 몰린 경우 분리)
    """
    print("\n" + "=" * 72)
    print("[측정2·3] 조합별 원시 수익률 + 베이스라인 대비 초과수익 (2종 병렬)")
    print("=" * 72)
    print("해석: 유니버스초과 = 시그널 − 유니버스 평균 (기간 전체가 오른 착시 통제)")
    print("      종목통제초과 = 시그널 − 그 종목 자신의 평균 (종목 추세 착시 통제)")
    print("      둘 다 양수여야 진짜 엣지. 유니버스초과만 양수면 '오르는 종목에")
    print("      시그널이 몰린 것'일 수 있음 (하이닉스 폭등 등)")

    base_stats = _hstats(baseline, horizons)
    tkr_means = _ticker_baseline_means(baseline, horizons)
    print(f"\n── 무조건부 베이스라인 (9종목 × 분석기간 전 거래일, 표본 {len(baseline)}건) ──")
    _print_table(
        ["보유기간", "표본", "평균%", "중앙값%", "승률%"],
        [[_hlabel(s["h"]), s["n"], _fmt(s["mean"]), _fmt(s["median"]),
          _fmt(s["win_rate"], "{:.1f}")] for s in base_stats],
    )

    # 종목별 베이스라인 평균 (종목 통제의 기준값 공개 — 추세 종목 식별용)
    print("\n── 종목별 무조건부 평균 수익률 (종목 통제 기준값) ──")
    trows = []
    for code in UNIVERSE:
        m = tkr_means.get(code)
        if m:
            trows.append([code, TICKER_NAMES.get(code, "")] +
                         [_fmt(m.get(h), "{:+.2f}") for h in horizons])
    _print_table(["종목", "이름"] + [_hlabel(h) for h in horizons], trows)

    result = {"baseline": base_stats, "ticker_means": tkr_means, "combos": {}}
    for thr, mn in COMBOS:
        pos = counts[(thr, mn)]["pos_fr"]
        print(f"\n── 임계값 +{thr} · 최소 {mn}건 (양의 시그널, 표본 {len(pos)}건) ──")
        if pos.empty:
            print("  (표본 없음)")
            result["combos"][(thr, mn)] = []
            continue
        sig_stats = _hstats(pos, horizons)
        tc_stats = _ticker_controlled_stats(pos, tkr_means, horizons)
        rows = []
        exc_list = []
        for s, b, tc in zip(sig_stats, base_stats, tc_stats):
            ex = _excess(s["mean"], b["mean"])
            exc_list.append({"h": s["h"], "mean": s["mean"], "excess": ex,
                             "excess_ticker": tc["mean"],
                             "n": s["n"], "win_rate": s["win_rate"]})
            note = "" if s["n"] >= MIN_N else f"n<{MIN_N} 판단불가"
            rows.append([_hlabel(s["h"]), s["n"], _fmt(s["mean"], "{:+.2f}"),
                         _fmt(b["mean"], "{:+.2f}"), _fmt(ex, "{:+.2f}"),
                         _fmt(tc["mean"], "{:+.2f}"),
                         _fmt(s["win_rate"], "{:.1f}"), note])
        _print_table(
            ["보유기간", "표본", "시그널%", "베이스%", "유니버스초과%p",
             "종목통제초과%p", "승률%", "비고"], rows)
        result["combos"][(thr, mn)] = exc_list
    return result


def diagnose_dose_response(sent_df, kr_data, baseline, horizons=SENT_HORIZONS):
    """[측정4] 용량-반응: 감성 강도(약 0.5~0.7 vs 강 0.7+)별 초과수익 비교.

    강한 감성이 약한 감성보다 초과수익이 커야 인과 가설이 산다. 역전 시 경고.
    표본 확보를 위해 최소 기사 수는 느슨한 3건 기준으로 집계.
    """
    print("\n" + "=" * 72)
    print("[측정4] 용량-반응 체크 (감성 강도별 초과수익, 최소 3건 기준)")
    print("=" * 72)
    print("해석: 강(0.7+) 초과수익 > 약(0.5~0.7) 초과수익 이어야 인과 가설 성립")
    print("      역전(약>강) 시 2안과 동일한 용량-반응 붕괴 → 경고")

    base_stats = {s["h"]: s["mean"] for s in _hstats(baseline, horizons)}
    base_pool = extract_signals(sent_df, 0.5, 3, "pos")  # 0.5 이상 & 3건 이상
    fr = signal_forward_returns(base_pool, kr_data, horizons)

    bin_excess = {}
    rows = []
    for label, lo, hi in DOSE_BINS:
        sub = fr[(fr["sentiment"] >= lo) & (fr["sentiment"] < hi)]
        stats = _hstats(sub, horizons)
        bin_excess[label] = {}
        cells = [label, len(sub)]
        for s in stats:
            ex = _excess(s["mean"], base_stats.get(s["h"]))
            bin_excess[label][s["h"]] = ex
            cells.append(_fmt(ex, "{:+.2f}"))
        rows.append(cells)
    _print_table(["감성 강도", "표본"] + [_hlabel(h) for h in horizons], rows)

    # 역전 경고 (대표 보유기간별로 강-약 초과수익 비교)
    warnings = []
    weak, strong = DOSE_BINS[0][0], DOSE_BINS[1][0]
    for h in horizons:
        ew, es = bin_excess[weak].get(h), bin_excess[strong].get(h)
        if ew is not None and es is not None and es < ew:
            warnings.append((h, ew, es))
    if warnings:
        print("\n  ⚠ 용량-반응 역전 감지 (강 < 약):")
        for h, ew, es in warnings:
            print(f"    · {_hlabel(h)}: 약 {ew:+.2f}%p > 강 {es:+.2f}%p")
    else:
        print("\n  용량-반응 역전 없음 (또는 표본 부족으로 판단 보류)")
    return {"bin_excess": bin_excess, "reversals": warnings}


def diagnose_negative(counts, horizons=SENT_HORIZONS):
    """[측정5] 부정 시그널의 이후 수익률 (조기청산 규칙 근거 확인용)."""
    print("\n" + "=" * 72)
    print("[측정5] 부정 시그널 이후 수익률 (조기청산 규칙 근거)")
    print("=" * 72)
    print("해석: 부정 시그널 이후 수익률이 음수(특히 베이스라인 대비)면 조기청산 근거")

    result = {}
    for thr, mn in COMBOS:
        neg = counts[(thr, mn)]["neg_fr"]
        print(f"\n── 임계값 -{thr} · 최소 {mn}건 (부정 시그널, 표본 {len(neg)}건) ──")
        if neg.empty:
            print("  (표본 없음)")
            result[(thr, mn)] = []
            continue
        stats = _hstats(neg, horizons)
        _print_table(
            ["보유기간", "표본", "평균%", "중앙값%", "승률%"],
            [[_hlabel(s["h"]), s["n"], _fmt(s["mean"], "{:+.2f}"),
              _fmt(s["median"], "{:+.2f}"), _fmt(s["win_rate"], "{:.1f}")]
             for s in stats])
        result[(thr, mn)] = stats
    return result


# ======================================================================
# HTML 리포트
# ======================================================================

def _fig_counts(counts):
    fig = go.Figure()
    labels = [f"+{t}·{m}건" for t, m in COMBOS]
    pos_n = [len(counts[(t, m)]["pos"]) for t, m in COMBOS]
    neg_n = [len(counts[(t, m)]["neg"]) for t, m in COMBOS]
    fig.add_trace(go.Bar(x=labels, y=pos_n, name="양의 시그널", marker_color=SERIES[0]))
    fig.add_trace(go.Bar(x=labels, y=neg_n, name="부정 시그널", marker_color=SERIES[5]))
    _base_layout(fig, "조합별 시그널 후보일 수", hovermode="x")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="일수")
    return fig


def _fig_excess(excess, key="excess", title="조합별 유니버스 베이스라인 대비 초과수익 (%p)",
                horizons=SENT_HORIZONS):
    """조합별 초과수익 차트. key='excess'(유니버스) / 'excess_ticker'(종목 통제)."""
    fig = go.Figure()
    x = [_hlabel(h) for h in horizons]
    for i, (thr, mn) in enumerate(COMBOS):
        exc = excess["combos"].get((thr, mn), [])
        if not exc:
            continue
        y = [e.get(key) for e in exc]
        fig.add_trace(go.Bar(x=x, y=y, name=f"+{thr}·{mn}건",
                             marker_color=SERIES[i % len(SERIES)], opacity=0.85))
    fig.add_hline(y=0, line=dict(color=AXISLINE, width=1))
    _base_layout(fig, title, hovermode="x")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="초과수익 (%p)", ticksuffix="%")
    return fig


def _fig_dose(dose, horizons=SENT_HORIZONS):
    fig = go.Figure()
    x = [_hlabel(h) for h in horizons]
    colors = {"약(0.5~0.7)": SERIES[1], "강(0.7+)": SERIES[0]}
    for label, _, _ in DOSE_BINS:
        y = [dose["bin_excess"].get(label, {}).get(h) for h in horizons]
        fig.add_trace(go.Bar(x=x, y=y, name=label,
                             marker_color=colors.get(label, MUTED), opacity=0.85))
    fig.add_hline(y=0, line=dict(color=AXISLINE, width=1))
    _base_layout(fig, "용량-반응 · 감성 강도별 초과수익 (%p)", hovermode="x")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="초과수익 (%p)", ticksuffix="%")
    return fig


def _render_html(figs, banner, cov_lines, path):
    parts = [fig.to_html(full_html=False, include_plotlyjs=(i == 0))
             for i, fig in enumerate(figs)]
    banner_html = (f'<div class="banner">{banner}</div>' if banner else "")
    cov_html = "<br>".join(cov_lines)
    html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>감성 시그널 진단</title>
<style>
body{{font-family:{FONT};background:{SURFACE};color:{INK2};margin:0;padding:24px;}}
h1{{color:{INK};font-size:22px;}}
.banner{{background:#fff3cd;border:1px solid #e0a800;border-radius:8px;
padding:14px 18px;margin:12px 0 20px;font-size:15px;font-weight:600;color:#7a5b00;}}
.cov{{background:#fff;border:1px solid {GRID};border-radius:8px;
padding:14px 18px;margin:12px 0 24px;font-size:13px;line-height:1.7;color:{INK};}}
.chart{{margin-bottom:32px;}}
</style></head><body>
<h1>감성 시그널 원시 정보력 진단</h1>
{banner_html}
<div class="cov">{cov_html}</div>
{''.join(f'<div class="chart">{p}</div>' for p in parts)}
</body></html>"""
    Path(path).write_text(html, encoding="utf-8")


# ======================================================================
# 엔트리포인트
# ======================================================================

PRELIM_BANNER = ("[예비 실행 — 파이프라인 검증용. 파라미터 선택 금지] "
                 "2024년 전 종목 완료 후의 실행만 in-sample 선택에 사용한다.")


def run_sentiment_diagnostics(data, sent_path=SENT_PATH, output_dir=None):
    """감성 시그널 진단 전체 실행: 커버리지 → 측정1~5 → HTML.

    파라미터 선택 금지 원칙: 커버리지가 불완전하면 모든 출력에 예비 배너를 단다.
    2024년 9종목 완전 커버 후의 실행만 in-sample 파라미터 선택에 사용한다.
    """
    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    kr_data = data["kr"]

    sent_df = load_sentiment(sent_path)
    cov = compute_coverage(sent_df)
    banner = None if cov["complete"] else PRELIM_BANNER

    print("\n" + "#" * 72)
    if banner:
        print("# " + banner)
        print("#" * 72)
    print_coverage(sent_df, cov)

    if sent_df.empty:
        print("\n감성 데이터가 없어 진단을 건너뜁니다.")
        return {"coverage": cov, "banner": banner}

    # 베이스라인: 9종목 × 전 거래일 무조건부. 분석기간으로 제한(기간 편향 통제).
    kospi = kr_data.get(KR_INDEX)
    regime_map = _regime_series(kospi)
    baseline = build_baseline_universe(data, regime_map)
    p_start, p_end = sent_df["date"].min(), sent_df["date"].max()
    if not baseline.empty:
        baseline = baseline[(baseline["date"] >= p_start) & (baseline["date"] <= p_end)]

    # 측정1: 시그널 후보일 수 + forward return 부착
    counts = diagnose_signal_counts(sent_df)
    for key, d in counts.items():
        d["pos_fr"] = signal_forward_returns(
            d["pos"].rename(columns={"date": "news_date"}), kr_data)
        d["neg_fr"] = signal_forward_returns(
            d["neg"].rename(columns={"date": "news_date"}), kr_data)

    # look-ahead 검증: 모든 진입일이 뉴스일보다 뒤인지 확인
    _verify_no_lookahead(counts)

    excess = diagnose_raw_and_excess(counts, baseline)
    dose = diagnose_dose_response(sent_df, kr_data, baseline)
    neg = diagnose_negative(counts)

    # HTML
    cov_lines = _coverage_lines(sent_df, cov)
    figs = [_fig_counts(counts),
            _fig_excess(excess),
            _fig_excess(excess, key="excess_ticker",
                        title="조합별 종목 통제 초과수익 (%p) — 시그널 − 그 종목 자신의 평균"),
            _fig_dose(dose)]
    html_path = output_dir / "diagnostics_sentiment.html"
    _render_html(figs, banner, cov_lines, html_path)
    print(f"\n진단 리포트 저장: {html_path}")
    if banner:
        print("\n" + "#" * 72)
        print("# " + banner)
        print("#" * 72)

    return {"coverage": cov, "banner": banner, "counts": counts,
            "excess": excess, "dose": dose, "negative": neg}


def _verify_no_lookahead(counts):
    """모든 진입일(entry_date)이 뉴스일(news_date)보다 엄격히 뒤인지 확인·출력."""
    min_gap = None
    total = 0
    for d in counts.values():
        for fr in (d.get("pos_fr"), d.get("neg_fr")):
            if fr is None or fr.empty:
                continue
            gaps = (fr["entry_date"] - fr["news_date"]).dt.days
            total += len(gaps)
            g = gaps.min()
            min_gap = g if min_gap is None else min(min_gap, g)
    if total == 0:
        print("\n[look-ahead 검증] 대상 시그널 없음 (검증 생략)")
    elif min_gap is not None and min_gap >= 1:
        print(f"\n[look-ahead 검증] OK — 전 시그널 진입일이 뉴스일 이후 "
              f"(최소 간격 {min_gap}일, 총 {total}건). 미래정보 누출 없음.")
    else:
        print(f"\n[look-ahead 검증] ⚠ 경고: 진입일 간격 {min_gap}일 — 확인 필요!")


def _coverage_lines(sent_df, cov):
    lines = [f"<b>분석 완료</b>: {len(sent_df):,} 종목×일 "
             f"({sent_df['date'].min():%Y-%m-%d} ~ {sent_df['date'].max():%Y-%m-%d})",
             f"커버된 종목: {cov['present']}/{cov['total']}"]
    if cov["overlap_start"] is not None:
        lines.append(f"9종목 공통 커버: {cov['overlap_start']:%Y-%m-%d} ~ "
                     f"{cov['overlap_end']:%Y-%m-%d}")
    else:
        lines.append("9종목 공통 커버 구간: 없음 (일부 종목 미분석)")
    return lines
