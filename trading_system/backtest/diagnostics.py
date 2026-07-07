"""전략 사인(死因) 분리 진단 모듈.

목적: 새 전략을 만들거나 파라미터를 최적화하는 것이 아니라, 기존 백테스트가
"왜 죽었는지"를 4개 진단으로 분리해 원인만 규명한다.

- 진단 0: 매매 규칙/비용을 전부 제거한 시그널 원시 정보력 검증 (최우선)
- 진단 1: 갭 크기 조건부 구조 분석
- 진단 2: 분리 집계 교차표 (2차원까지만)
- 진단 3: 손절 폭 스윕 (사인 분리용, 채택용 아님)

실행: `python main.py --diagnose`
결과: 콘솔 출력 + report/output/diagnostics.html (plotly)
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config import config
from data.collector import CORRELATION_MAP, KR_INDEX, US_TICKERS
from strategy.signal_us_kr import UsKrLinkedSignal
from backtest.engine import BacktestEngine
from backtest.metrics import calculate_metrics

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "report" / "output"

# 진단 0/1에서 측정할 보유기간 (거래일). 0 = 시그널일 당일 종가.
HORIZONS = [0, 1, 2, 3, 5, 10]

# 진단 1 갭 구간 (단위: %). (하한 이상, 상한 미만)
GAP_BINS = [
    ("음수 갭", -np.inf, 0.0),
    ("0~0.5%", 0.0, 0.5),
    ("0.5~1.0%", 0.5, 1.0),
    ("1.0~2.0%", 1.0, 2.0),
    ("2.0% 초과", 2.0, np.inf),
]
GAP_BIN_LABELS = [b[0] for b in GAP_BINS]

MIN_N_BIN = 30   # 진단 1: 이 미만이면 "참고 불가"
MIN_N_CELL = 20  # 진단 2: 이 미만이면 "통계적 판단 불가"

# 검증된 팔레트 (visualizer.py와 동일 계열)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXISLINE = "#c3c2b7"
SERIES = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


# ======================================================================
# 공통 헬퍼
# ======================================================================

def _base_layout(fig, title, hovermode="closest"):
    fig.update_layout(
        title=dict(text=title, font=dict(family=FONT, size=16, color=INK), x=0.02),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=12, color=INK2),
        hovermode=hovermode, margin=dict(l=60, r=30, t=60, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXISLINE, zeroline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXISLINE, zeroline=False, tickfont=dict(color=MUTED))
    return fig


def _fmt(v, pat="{:.2f}", fallback="-"):
    return pat.format(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else fallback


def _print_table(headers, rows):
    """콘솔용 고정폭 표. rows는 이미 문자열화된 셀 리스트."""
    cols = [headers] + rows
    widths = [max(len(str(r[i])) for r in cols) for i in range(len(headers))]
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("  ".join("-" * widths[i] for i in range(len(headers))))
    for r in rows:
        print("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(r)))


def _gap_bin_label(gap_pct):
    """갭(%) -> 구간 라벨. NaN이면 None."""
    if gap_pct is None or (isinstance(gap_pct, float) and np.isnan(gap_pct)):
        return None
    for label, lo, hi in GAP_BINS:
        if lo <= gap_pct < hi:
            return label
    return None


def _cell_stats(group):
    """거래 묶음 -> (거래 수, 승률%, 평균 수익률%, profit factor)."""
    n = len(group)
    if n == 0:
        return {"count": 0, "win_rate": None, "avg_return": None, "profit_factor": None}
    ret = group["return_pct"]
    wins = group[ret > 0]
    profit = group["profit"]
    gross_profit = profit[profit > 0].sum()
    gross_loss = abs(profit[profit <= 0].sum())
    pf = (gross_profit / gross_loss) if gross_loss > 0 else (np.inf if gross_profit > 0 else None)
    return {
        "count": int(n),
        "win_rate": len(wins) / n * 100,
        "avg_return": ret.mean() * 100,
        "profit_factor": pf,
    }


# ======================================================================
# 진단 0 — 시그널 원시 정보력 검증
# ======================================================================

def _forward_returns(df, date, horizons):
    """시그널일 시가 기준 각 보유기간 종가 수익률과 갭을 계산.

    Returns dict: {'gap': 전일종가->시가, 0: 시가->당일종가, N: 시가->N일후종가}
    데이터가 없으면 해당 값은 None.
    """
    out = {"gap": None}
    for h in horizons:
        out[h] = None
    if df is None or df.empty or "Open" not in df.columns or date not in df.index:
        return out

    idx = df.index
    pos = idx.get_loc(date)
    if isinstance(pos, slice) or not isinstance(pos, (int, np.integer)):
        return out

    open_price = df.at[date, "Open"]
    if pd.isna(open_price) or open_price <= 0:
        return out

    # 갭: 전일 종가 -> 시그널일 시가
    if pos >= 1:
        prev_close = df["Close"].iloc[pos - 1]
        if pd.notna(prev_close) and prev_close > 0:
            out["gap"] = (open_price / prev_close - 1) * 100

    # 각 보유기간: 시가 -> pos+h 종가
    for h in horizons:
        tgt = pos + h
        if tgt < len(idx):
            close_h = df["Close"].iloc[tgt]
            if pd.notna(close_h):
                out[h] = (close_h / open_price - 1) * 100
    return out


def build_signal_universe(data, signals):
    """모든 BUY 시그널 발생 건에 대한 원시 수익률 표를 만든다.

    실제 매매 여부·비중 제한·WEAK 토글과 무관하게 generate()가 낸 모든 BUY
    시그널을 포함한다 (월 한도/VIX 게이트는 시그널 단계 필터라 그대로 반영).
    """
    kr_data = data["kr"]
    rows = []
    for day in signals:
        date = pd.Timestamp(day["date"])
        for sig in day["signals"]:
            if sig["action"] != "BUY":
                continue
            fr = _forward_returns(kr_data.get(sig["ticker"]), date, HORIZONS)
            if fr[0] is None and all(fr[h] is None for h in HORIZONS):
                continue  # 해당 종목 시그널일 데이터 없음 -> 측정 불가, 제외
            row = {
                "date": date,
                "ticker": sig["ticker"],
                "strength": sig["strength"],
                "reason": sig["reason"],
                "gap": fr["gap"],
            }
            for h in HORIZONS:
                row[f"ret_{h}"] = fr[h]
            rows.append(row)
    return pd.DataFrame(rows)


def _horizon_stats(df):
    """보유기간별 (표본, 평균, 중앙값, 승률) 집계."""
    stats = []
    for h in HORIZONS:
        col = df[f"ret_{h}"].dropna() if not df.empty else pd.Series(dtype=float)
        n = len(col)
        stats.append({
            "horizon": "당일종가" if h == 0 else f"{h}일후",
            "n": n,
            "mean": col.mean() if n else None,
            "median": col.median() if n else None,
            "win_rate": (col > 0).mean() * 100 if n else None,
        })
    return stats


def _regime_series(kospi):
    """거래일 -> 장세('UPTREND'/'DOWNTREND'). 엔진과 동일하게 KOSPI 60일선 기준."""
    if kospi is None or kospi.empty or "Close" not in kospi.columns:
        return {}
    close = kospi["Close"]
    ma60 = close.rolling(60).mean()
    out = {}
    for date in kospi.index:
        c, m = close.get(date), ma60.get(date)
        if pd.notna(c) and pd.notna(m):
            out[date] = "UPTREND" if c > m else "DOWNTREND"
    return out


def build_baseline_universe(data, regime_map):
    """유니버스 9종목 전체 × 모든 거래일의 무조건부 forward return 표.

    시그널과 무관하게 '아무 종목이나 아무 날 시가에 사면' 얻는 수익 분포.
    진단 0의 시그널 조건부 수익률을 이 베이스라인과 비교하기 위한 대조군.
    """
    kr_data = data["kr"]
    rows = []
    for ticker, df in kr_data.items():
        if ticker == KR_INDEX or df is None or df.empty or "Open" not in df.columns:
            continue
        for date in df.index:
            fr = _forward_returns(df, date, HORIZONS)
            if all(fr[h] is None for h in HORIZONS):
                continue
            row = {"date": date, "ticker": ticker, "regime": regime_map.get(date)}
            for h in HORIZONS:
                row[f"ret_{h}"] = fr[h]
            rows.append(row)
    return pd.DataFrame(rows)


def diagnose_0(universe):
    """진단 0 출력 + 판정 근거 반환."""
    print("\n" + "=" * 70)
    print("[진단 0] 시그널 원시 정보력 검증 (매매 규칙·비용 전부 제거)")
    print("=" * 70)
    print("해석 기준:")
    print("  · 전 구간 평균·중앙값 모두 음수 -> 시가 매수 전제 자체가 틀림 (엣지 없음)")
    print("  · 특정 보유기간만 양수 -> 보유기간 설계 문제")
    print("  · 원시는 양수인데 실제 전략은 음수 -> 매매 규칙/비용이 엣지를 죽인 것")

    result = {}
    for strength in ["STRONG", "WEAK"]:
        sub = universe[universe["strength"] == strength]
        print(f"\n── {strength} 시그널 (총 {len(sub)}건) "
              "[시가 기준 종가 수익률 %] ──")
        if sub.empty:
            print("  (표본 없음)")
            result[strength] = []
            continue
        stats = _horizon_stats(sub)
        result[strength] = stats
        _print_table(
            ["보유기간", "표본", "평균%", "중앙값%", "승률%"],
            [[s["horizon"], s["n"], _fmt(s["mean"]), _fmt(s["median"]), _fmt(s["win_rate"], "{:.1f}")]
             for s in stats],
        )
    return result


def _excess(a, b):
    """a - b, 둘 중 하나라도 None이면 None."""
    return a - b if a is not None and b is not None else None


def diagnose_0b(universe, baseline, d0):
    """진단 0-b: 무조건부 베이스라인과 시그널 조건부의 초과수익 분리.

    시그널의 원시 수익이 '진짜 엣지'인지, 아니면 유니버스 자체가 오른 것(특히
    상승장 편중)에서 오는 착시인지 베이스라인 차감으로 검증한다.
    """
    print("\n" + "=" * 70)
    print("[진단 0-b] 무조건부 베이스라인 대비 초과수익")
    print("=" * 70)
    print("해석 기준:")
    print("  · 초과수익(시그널-베이스라인)이 0 근처/음수 -> 시그널 엣지는 착시")
    print("    (유니버스가 오른 것이지 시그널이 맞춘 게 아님)")
    print("  · 상승장 베이스라인만 높고 시그널이 상승장에 몰려 있으면 -> 장세 편승")

    # A. 무조건부 베이스라인 (9종목 전체, 전 거래일)
    base_stats = _horizon_stats(baseline)
    print(f"\n── 무조건부 베이스라인 (유니버스 9종목 × 전 거래일, 표본 {len(baseline)}건) ──")
    _print_table(
        ["보유기간", "표본", "평균%", "중앙값%", "승률%"],
        [[s["horizon"], s["n"], _fmt(s["mean"]), _fmt(s["median"]), _fmt(s["win_rate"], "{:.1f}")]
         for s in base_stats],
    )

    # B. 초과수익 = 시그널 조건부 - 베이스라인 (보유기간별)
    result = {"baseline": base_stats, "excess": {}, "regime_baseline": {}}
    for strength in ["STRONG", "WEAK"]:
        sig_stats = d0.get(strength, [])
        if not sig_stats:
            continue
        print(f"\n── {strength} 초과수익 (시그널 조건부 − 베이스라인) ──")
        rows = []
        exc_list = []
        for s, b in zip(sig_stats, base_stats):
            ex_mean = _excess(s["mean"], b["mean"])
            ex_med = _excess(s["median"], b["median"])
            ex_wr = _excess(s["win_rate"], b["win_rate"])
            exc_list.append({"horizon": s["horizon"], "mean": ex_mean,
                             "median": ex_med, "win_rate": ex_wr})
            rows.append([
                s["horizon"], _fmt(s["mean"], "{:+.2f}"), _fmt(b["mean"], "{:+.2f}"),
                _fmt(ex_mean, "{:+.2f}"), _fmt(ex_med, "{:+.2f}"), _fmt(ex_wr, "{:+.1f}"),
            ])
        _print_table(
            ["보유기간", "시그널평균%", "베이스%", "초과평균%p", "초과중앙값%p", "초과승률%p"],
            rows,
        )
        result["excess"][strength] = exc_list

    # C. 장세별 베이스라인 (상승장 편승 착시 검증)
    print("\n── 장세별 무조건부 베이스라인 ──")
    for regime in ["UPTREND", "DOWNTREND"]:
        sub = baseline[baseline["regime"] == regime]
        r_stats = _horizon_stats(sub)
        result["regime_baseline"][regime] = r_stats
        print(f"\n  [{regime}] 표본 {len(sub)}건")
        _print_table(
            ["보유기간", "표본", "평균%", "중앙값%", "승률%"],
            [[s["horizon"], s["n"], _fmt(s["mean"]), _fmt(s["median"]), _fmt(s["win_rate"], "{:.1f}")]
             for s in r_stats],
        )

    # D. 장세 편중 검증: 시그널 vs 베이스라인의 장세 분포 + 장세 통제 STRONG 초과수익
    if "regime" in universe.columns and not baseline.empty:
        base_up = (baseline["regime"] == "UPTREND").mean() * 100
        strong = universe[universe["strength"] == "STRONG"]
        sig_up = (strong["regime"] == "UPTREND").mean() * 100 if not strong.empty else None
        print("\n── 장세 편중 검증 ──")
        print(f"  상승장 비중:  베이스라인 {_fmt(base_up, '{:.1f}')}%  "
              f"vs  STRONG 시그널 {_fmt(sig_up, '{:.1f}')}%")
        if sig_up is not None and sig_up - base_up > 5:
            print(f"  → STRONG 시그널이 상승장에 {sig_up - base_up:+.1f}%p 편중. "
                  "장세 통제 초과수익으로 착시 여부 확인:")

        # 장세 통제: 같은 장세 안에서 STRONG − 베이스라인
        print("\n  [장세 통제 STRONG 초과평균 %p] (같은 장세 안에서 비교)")
        ctrl_rows = []
        for h in HORIZONS:
            label = "당일종가" if h == 0 else f"{h}일후"
            cells = [label]
            for regime in ["UPTREND", "DOWNTREND"]:
                s_sub = strong[strong["regime"] == regime][f"ret_{h}"].dropna()
                b_sub = baseline[baseline["regime"] == regime][f"ret_{h}"].dropna()
                ex = _excess(s_sub.mean() if len(s_sub) else None,
                             b_sub.mean() if len(b_sub) else None)
                cells.append(f"{_fmt(ex, '{:+.2f}')} (n={len(s_sub)})")
            ctrl_rows.append(cells)
        _print_table(["보유기간", "상승장 초과%p", "하락장 초과%p"], ctrl_rows)

    return result


# ======================================================================
# 진단 1 — 갭 크기 조건부 구조
# ======================================================================

def diagnose_1(universe, trades):
    """진단 1 출력. 원시 시그널(시가->당일종가)과 실현 거래 양쪽을 갭 구간별 집계."""
    print("\n" + "=" * 70)
    print("[진단 1] 갭 크기 조건부 구조 분석")
    print("=" * 70)
    print("해석 기준:")
    print(f"  · 특정 bin 평균 양수 + 표본 {MIN_N_BIN}건 이상 -> '갭 필터' 후보로 기록")
    print("  · 전 bin 음수 -> 갭 필터로 못 살림")
    print(f"  · 표본 {MIN_N_BIN}건 미만 bin은 '참고 불가'")

    # 원시 시그널: 갭 vs 시가->당일종가 수익률(ret_0)
    uni = universe.dropna(subset=["gap", "ret_0"]).copy()
    uni["bin"] = uni["gap"].map(_gap_bin_label)

    print("\n── 원시 시그널: 갭 구간 × 시가 이후(당일종가) 수익률 ──")
    bin_rows = []
    valid_bins = []
    for label in GAP_BIN_LABELS:
        g = uni[uni["bin"] == label]["ret_0"]
        n = len(g)
        mean = g.mean() if n else None
        median = g.median() if n else None
        wr = (g > 0).mean() * 100 if n else None
        note = "" if n >= MIN_N_BIN else f"참고 불가(n<{MIN_N_BIN})"
        if n >= MIN_N_BIN and mean is not None and mean > 0:
            valid_bins.append((label, n, mean))
            note = "★ 갭 필터 후보"
        bin_rows.append([label, n, _fmt(mean), _fmt(median), _fmt(wr, "{:.1f}"), note])
    _print_table(["갭 구간", "표본", "평균%", "중앙값%", "승률%", "비고"], bin_rows)

    # 상관계수 (피어슨 + 스피어만)
    # 스피어만 = 순위(rank)의 피어슨 상관. scipy 없이 계산하려고 rank로 우회.
    if len(uni) >= 3:
        pearson = uni["gap"].corr(uni["ret_0"], method="pearson")
        spearman = uni["gap"].rank().corr(uni["ret_0"].rank(), method="pearson")
    else:
        pearson = spearman = None
    print(f"\n갭 크기 vs 시가 이후 수익률 상관: "
          f"피어슨 {_fmt(pearson, '{:+.3f}')} / 스피어만 {_fmt(spearman, '{:+.3f}')} "
          f"(표본 {len(uni)})")

    # 실현 거래(trade_log): 갭 vs return_pct — 차트 7 오버레이용 bin 평균
    trade_bin_means = {}
    if not trades.empty:
        t = trades.dropna(subset=["buy_gap_pct", "return_pct"]).copy()
        t["gap_pct"] = t["buy_gap_pct"] * 100
        t["bin"] = t["gap_pct"].map(_gap_bin_label)
        print("\n── 실현 거래(trade_log): 갭 구간 × 실현 수익률(비용 차감) ──")
        rows = []
        for label in GAP_BIN_LABELS:
            g = t[t["bin"] == label]
            n = len(g)
            mean = g["return_pct"].mean() * 100 if n else None
            median = g["return_pct"].median() * 100 if n else None
            wr = (g["return_pct"] > 0).mean() * 100 if n else None
            if n:
                trade_bin_means[label] = mean
            note = "" if n >= MIN_N_BIN else f"참고 불가(n<{MIN_N_BIN})"
            rows.append([label, n, _fmt(mean), _fmt(median), _fmt(wr, "{:.1f}"), note])
        _print_table(["갭 구간", "표본", "평균%", "중앙값%", "승률%", "비고"], rows)

    return {"valid_bins": valid_bins, "pearson": pearson, "spearman": spearman,
            "trade_bin_means": trade_bin_means}


# ======================================================================
# 진단 2 — 분리 집계 교차표
# ======================================================================

def _parse_trigger(reason):
    """reason 첫 토큰에서 미국 트리거 종목 파싱. 예: 'NVDA +3.2%' -> 'NVDA'."""
    if not isinstance(reason, str) or not reason:
        return "?"
    head = reason.split()[0]
    return head if head in US_TICKERS else "?"


def _crosstab(trades, dim1, dim2, order1=None, order2=None):
    """(dim1 × dim2) 셀별 통계 리스트 반환."""
    cells = []
    vals1 = order1 if order1 else sorted(trades[dim1].dropna().unique())
    vals2 = order2 if order2 else sorted(trades[dim2].dropna().unique())
    for v1 in vals1:
        for v2 in vals2:
            g = trades[(trades[dim1] == v1) & (trades[dim2] == v2)]
            if g.empty:
                continue
            s = _cell_stats(g)
            s["k1"], s["k2"] = v1, v2
            cells.append(s)
    return cells


def _print_crosstab(title, cells):
    print(f"\n── {title} ──")
    if not cells:
        print("  (표본 없음)")
        return []
    rows = []
    valid = []
    for c in cells:
        pf = c["profit_factor"]
        pf_s = "inf" if pf == np.inf else _fmt(pf)
        note = "" if c["count"] >= MIN_N_CELL else f"n<{MIN_N_CELL}, 통계 판단 불가"
        if c["count"] >= MIN_N_CELL and pf is not None and pf > 1.0:
            valid.append(c)
            note = "★ n>=20 & PF>1.0"
        rows.append([f"{c['k1']} × {c['k2']}", c["count"],
                     _fmt(c["win_rate"], "{:.1f}"), _fmt(c["avg_return"]), pf_s, note])
    _print_table(["조합", "거래수", "승률%", "평균%", "PF", "비고"], rows)
    return valid


def diagnose_2(trades):
    print("\n" + "=" * 70)
    print("[진단 2] 분리 집계 교차표 (2차원까지만, 3차원 이상 금지)")
    print("=" * 70)

    if trades.empty:
        print("  (거래 없음)")
        return {"valid_cells": []}

    t = trades.copy()
    t["trigger"] = t["reason"].map(_parse_trigger)

    valid = []
    valid += _print_crosstab(
        "시그널 강도 × 장세",
        _crosstab(t, "strength", "market_regime",
                  order1=["STRONG", "WEAK"], order2=["UPTREND", "DOWNTREND"]),
    )
    valid += _print_crosstab(
        "섹터 × 시그널 강도",
        _crosstab(t, "sector", "strength", order2=["STRONG", "WEAK"]),
    )
    valid += _print_crosstab(
        "미국 트리거 종목 × 강도",
        _crosstab(t, "trigger", "strength",
                  order1=US_TICKERS, order2=["STRONG", "WEAK"]),
    )

    print("\n⚠ 경고: 셀을 여러 개 뒤지면 우연히 좋아 보이는 셀이 반드시 나온다.")
    print("  여기서 발견한 패턴은 가설일 뿐이며, 채택하려면 in/out-of-sample")
    print("  분리 재검증을 통과해야 한다.")

    return {"valid_cells": valid}


# ======================================================================
# 진단 3 — 손절 폭 스윕
# ======================================================================

STOP_SWEEP = [
    ("손절 -3% (현재)", -0.03),
    ("손절 -5%", -0.05),
    ("손절 -7%", -0.07),
    ("손절 없음", -1.0),  # stop_price=0 이므로 절대 체결 안 됨
]


def diagnose_3(data, signals):
    """손절 파라미터만 바꿔 4회 백테스트 (익절 +5%, 나머지 전부 고정)."""
    print("\n" + "=" * 70)
    print("[진단 3] 손절 폭 스윕 (사인 분리용, 채택용 아님)")
    print("=" * 70)
    print("해석 기준:")
    print("  · 손절 없음에서도 총 수익 음수 -> 방향 자체가 틀림 (손절 문제 아님)")
    print("  · 손절 완화로 흑자 전환 -> -3%가 갭 변동성 대비 타이트. 단, 이 결과로")
    print("    손절 폭을 바로 바꾸지 말 것 (과최적화). 구조 문제로 기록만 한다.")

    kospi = data["kr"].get(KR_INDEX)
    orig_stop = config.trade.stop_loss_pct
    orig_weak = config.trade.include_weak_signals
    config.trade.include_weak_signals = False  # 기본 케이스(STRONG만)와 동일 조건

    results = []
    rows = []
    try:
        for label, stop in STOP_SWEEP:
            config.trade.stop_loss_pct = stop
            res = BacktestEngine().run(signals, data)
            m = calculate_metrics(res, kospi)
            t = m["trades"]
            dist = t["exit_reason_dist"]
            take = dist.get("TAKE_PROFIT", 0) + dist.get("GAP_TAKE", 0)
            stop_pct = dist.get("STOP_LOSS", 0) + dist.get("GAP_STOP", 0)
            time_exit = dist.get("TIME_EXIT", 0)
            results.append({
                "label": label, "total_return": m["total_return_pct"],
                "win_rate": t["win_rate_pct"], "mdd": m["mdd_pct"],
                "profit_factor": t["profit_factor"],
                "take": take, "stop": stop_pct, "time": time_exit,
            })
            rows.append([
                label, _fmt(m["total_return_pct"], "{:+.1f}"),
                _fmt(t["win_rate_pct"], "{:.1f}"), _fmt(m["mdd_pct"], "{:.1f}"),
                _fmt(t["profit_factor"]),
                f"익{take:.0f}/손{stop_pct:.0f}/만{time_exit:.0f}",
            ])
    finally:
        config.trade.stop_loss_pct = orig_stop
        config.trade.include_weak_signals = orig_weak

    print()
    _print_table(
        ["버전", "총수익%", "승률%", "MDD%", "PF", "청산(익/손/만)%"], rows,
    )
    return {"results": results}


# ======================================================================
# HTML 리포트
# ======================================================================

def _fig_diag0(universe):
    fig = go.Figure()
    x = ["당일종가" if h == 0 else f"{h}일후" for h in HORIZONS]
    colors = {"STRONG": SERIES[0], "WEAK": SERIES[1]}
    for strength in ["STRONG", "WEAK"]:
        sub = universe[universe["strength"] == strength]
        if sub.empty:
            continue
        means = [sub[f"ret_{h}"].dropna().mean() for h in HORIZONS]
        fig.add_trace(go.Bar(x=x, y=means, name=f"{strength} 평균",
                             marker_color=colors[strength], opacity=0.85))
    fig.add_hline(y=0, line=dict(color=AXISLINE, width=1))
    _base_layout(fig, "진단 0 · 보유기간별 원시 평균 수익률 (시가 기준)")
    fig.update_yaxes(title_text="평균 수익률 (%)", ticksuffix="%")
    return fig


def _fig_diag0b(baseline, d0):
    """보유기간별 베이스라인 vs STRONG/WEAK 평균 (초과분 시각화)."""
    x = ["당일종가" if h == 0 else f"{h}일후" for h in HORIZONS]
    base_stats = _horizon_stats(baseline)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=[s["mean"] for s in base_stats], name="베이스라인",
                         marker_color=MUTED, opacity=0.85))
    colors = {"STRONG": SERIES[0], "WEAK": SERIES[1]}
    for strength in ["STRONG", "WEAK"]:
        stats = d0.get(strength, [])
        if stats:
            fig.add_trace(go.Bar(x=x, y=[s["mean"] for s in stats], name=strength,
                                 marker_color=colors[strength], opacity=0.85))
    fig.add_hline(y=0, line=dict(color=AXISLINE, width=1))
    _base_layout(fig, "진단 0-b · 베이스라인 vs 시그널 평균 수익률", hovermode="x")
    fig.update_yaxes(title_text="평균 수익률 (%)", ticksuffix="%")
    fig.update_layout(barmode="group")
    return fig


def _fig_diag1(universe, trades, trade_bin_means):
    """차트 7 산점도 + 갭 구간별 평균선 오버레이."""
    fig = go.Figure()
    if not trades.empty:
        styles = {"STRONG": (SERIES[0], "circle"), "WEAK": (SERIES[1], "diamond")}
        for strength, group in trades.groupby("strength"):
            color, symbol = styles.get(strength, (SERIES[4], "square"))
            fig.add_trace(go.Scatter(
                x=group["buy_gap_pct"] * 100, y=group["return_pct"] * 100,
                mode="markers", name=strength,
                marker=dict(size=8, color=color, symbol=symbol, opacity=0.6,
                            line=dict(width=1, color=SURFACE)),
            ))
    # bin 평균선 (bin 중심 x 좌표 근사)
    bin_centers = {"음수 갭": -0.5, "0~0.5%": 0.25, "0.5~1.0%": 0.75,
                   "1.0~2.0%": 1.5, "2.0% 초과": 2.5}
    xs, ys = [], []
    for label in GAP_BIN_LABELS:
        if label in trade_bin_means and trade_bin_means[label] is not None:
            xs.append(bin_centers[label])
            ys.append(trade_bin_means[label])
    if xs:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name="구간 평균",
                                 line=dict(color=SERIES[5], width=3),
                                 marker=dict(size=12, symbol="x")))
    fig.add_hline(y=0, line=dict(color=AXISLINE, width=1))
    fig.add_vline(x=0, line=dict(color=AXISLINE, width=1))
    _base_layout(fig, "진단 1 · 갭 vs 실현 수익률 + 구간 평균선")
    fig.update_xaxes(title_text="매수일 시가 갭 (%)", ticksuffix="%")
    fig.update_yaxes(title_text="실현 수익률, 비용 차감 (%)", ticksuffix="%")
    return fig


def _fig_diag3(sweep):
    results = sweep["results"]
    labels = [r["label"] for r in results]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=[r["total_return"] for r in results],
                         name="총 수익률", marker_color=SERIES[0]))
    fig.add_trace(go.Bar(x=labels, y=[r["mdd"] for r in results],
                         name="MDD", marker_color=SERIES[5]))
    fig.add_hline(y=0, line=dict(color=AXISLINE, width=1))
    _base_layout(fig, "진단 3 · 손절 폭별 총 수익률 / MDD", hovermode="x")
    fig.update_yaxes(title_text="%", ticksuffix="%")
    fig.update_layout(barmode="group")
    return fig


def _render_html(figs, verdict_lines, path):
    parts = []
    for i, fig in enumerate(figs):
        parts.append(fig.to_html(full_html=False, include_plotlyjs=(i == 0)))
    verdict_html = "<br>".join(verdict_lines)
    html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>전략 사인 진단</title>
<style>
body{{font-family:{FONT};background:{SURFACE};color:{INK2};margin:0;padding:24px;}}
h1{{color:{INK};font-size:22px;}}
.verdict{{background:#fff;border:1px solid {GRID};border-radius:8px;
padding:16px 20px;margin:16px 0 28px;font-size:14px;line-height:1.7;color:{INK};}}
.chart{{margin-bottom:32px;}}
</style></head><body>
<h1>전략 사인(死因) 분리 진단</h1>
<div class="verdict"><b>=== 진단 판정 ===</b><br>{verdict_html}</div>
{''.join(f'<div class="chart">{p}</div>' for p in parts)}
</body></html>"""
    path.write_text(html, encoding="utf-8")


# ======================================================================
# 엔트리포인트
# ======================================================================

def _build_verdict(d0, d1, d2, d3):
    """콘솔/HTML 공통 판정 요약 라인 생성."""
    # 진단 0: STRONG 기준 원시 엣지 유무 (평균·중앙값 모두 양수인 보유기간 존재?)
    edge_horizons = [s for s in d0.get("STRONG", [])
                     if s["mean"] is not None and s["mean"] > 0
                     and s["median"] is not None and s["median"] > 0]
    if edge_horizons:
        best = max(edge_horizons, key=lambda s: s["mean"])
        d0_line = (f"[진단0] 원시 엣지: 있음 "
                   f"({best['horizon']} 평균 {best['mean']:+.2f}% / 중앙값 {best['median']:+.2f}%)")
    else:
        strong = d0.get("STRONG", [])
        means = [s["mean"] for s in strong if s["mean"] is not None]
        worst = f"전 보유기간 평균 {min(means):+.2f}~{max(means):+.2f}%" if means else "표본 없음"
        d0_line = f"[진단0] 원시 엣지: 없음 (STRONG {worst}, 평균·중앙값 동시 양수 구간 없음)"

    # 진단 1
    vb = d1.get("valid_bins", [])
    if vb:
        desc = ", ".join(f"{lab}(n={n}, 평균{m:+.2f}%)" for lab, n, m in vb)
        d1_line = f"[진단1] 갭 조건부 구조: 있음 (유효 bin: {desc})"
    else:
        d1_line = (f"[진단1] 갭 조건부 구조: 없음 "
                   f"(피어슨 {_fmt(d1.get('pearson'), '{:+.3f}')}, n>={MIN_N_BIN} 양수 bin 없음)")

    # 진단 2
    vc = d2.get("valid_cells", [])
    if vc:
        desc = "; ".join(f"{c['k1']}×{c['k2']}(n={c['count']}, PF={_fmt(c['profit_factor'])})"
                         for c in vc)
        d2_line = f"[진단2] 유효 조합 (n>=20 & PF>1.0): {desc}"
    else:
        d2_line = "[진단2] 유효 조합 (n>=20 & PF>1.0): 없음"

    # 진단 3
    no_stop = next((r for r in d3["results"] if r["label"] == "손절 없음"), None)
    if no_stop is not None:
        ret = no_stop["total_return"]
        judgement = "방향 문제 (손절 무관하게 음수)" if ret is not None and ret < 0 else "손절 문제 가능성"
        d3_line = f"[진단3] 손절 없음 버전 수익률: {_fmt(ret, '{:+.1f}')}% → {judgement}"
    else:
        d3_line = "[진단3] 손절 없음 버전: 계산 실패"

    return [d0_line, d1_line, d2_line, d3_line]


def run_diagnostics(data, output_dir=None):
    """진단 0→1→2→3 전부 실행, 콘솔 + HTML 저장, 판정 요약 반환."""
    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # 시그널 생성 (STRONG+WEAK 모두 포함) — 진단 0/3 공용
    signals = UsKrLinkedSignal().generate(data)
    universe = build_signal_universe(data, signals)

    # 무조건부 베이스라인 (진단 0-b) — 유니버스 9종목 전 거래일
    kospi = data["kr"].get(KR_INDEX)
    regime_map = _regime_series(kospi)
    if not universe.empty:
        universe["regime"] = universe["date"].map(regime_map)
    baseline = build_baseline_universe(data, regime_map)

    # 기본 백테스트(STRONG만)로 trade_log 확보 — 진단 1/2 공용
    orig_weak = config.trade.include_weak_signals
    config.trade.include_weak_signals = False
    try:
        base_result = BacktestEngine().run(signals, data)
    finally:
        config.trade.include_weak_signals = orig_weak
    trades = base_result["trade_log"]

    d0 = diagnose_0(universe)
    d0b = diagnose_0b(universe, baseline, d0)
    d1 = diagnose_1(universe, trades)
    d2 = diagnose_2(trades)
    d3 = diagnose_3(data, signals)

    verdict = _build_verdict(d0, d1, d2, d3)
    print("\n" + "=" * 70)
    print("=== 진단 판정 ===")
    for line in verdict:
        print(line)
    print("=" * 70)

    figs = [_fig_diag0(universe), _fig_diag0b(baseline, d0),
            _fig_diag1(universe, trades, d1["trade_bin_means"]), _fig_diag3(d3)]
    html_path = output_dir / "diagnostics.html"
    _render_html(figs, verdict, html_path)
    print(f"\n진단 리포트 저장: {html_path}")

    return {"d0": d0, "d0b": d0b, "d1": d1, "d2": d2, "d3": d3, "verdict": verdict}
