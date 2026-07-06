"""백테스팅 결과 시각화 (plotly, HTML 저장).

모든 차트는 report/output/ 에 HTML로 저장된다.
plotly.min.js는 include_plotlyjs="directory"로 출력 폴더에 1회만 기록해
파일 크기를 줄이면서 오프라인에서도 열리게 한다.
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

# 검증된 기본 팔레트 (dataviz reference palette, light mode)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"          # 제목 등 주요 텍스트
INK2 = "#52514e"         # 보조 텍스트
MUTED = "#898781"        # 축 라벨/보조선
GRID = "#e1e0d9"
AXISLINE = "#c3c2b7"
SERIES = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]
BUY_GREEN = "#008300"
SELL_RED = "#e34948"
# 다이버징(양/음): 한국 시장 관례에 따라 빨강=상승, 파랑=하락. 중립은 회색.
DIVERGING = [[0.0, "#1c5cab"], [0.5, "#f0efec"], [1.0, "#c23636"]]

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _apply_base_layout(fig: go.Figure, title: str, hovermode="closest"):
    fig.update_layout(
        title=dict(text=title, font=dict(family=FONT, size=16, color=INK), x=0.02),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=12, color=INK2),
        hovermode=hovermode,
        margin=dict(l=60, r=30, t=60, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXISLINE, zeroline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXISLINE, zeroline=False, tickfont=dict(color=MUTED))
    return fig


class Visualizer:
    def __init__(self, output_dir=None):
        self.output_dir = Path(output_dir) if output_dir else OUTPUT_DIR

    # ------------------------------------------------------------------
    # 개별 차트
    # ------------------------------------------------------------------

    def _chart_equity_vs_kospi(self, daily, metrics, kospi):
        """1. 포트폴리오 가치 vs KOSPI Buy&Hold (구간 경계 2025-06 세로선)."""
        equity = daily["total_value"]
        initial = metrics["initial_capital"]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=equity.index, y=equity, name="전략 포트폴리오",
            line=dict(color=SERIES[0], width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.0f}원<extra>전략</extra>",
        ))
        if kospi is not None and not kospi.empty:
            close = kospi["Close"].dropna()
            close = close.loc[(close.index >= equity.index[0]) & (close.index <= equity.index[-1])]
            if not close.empty:
                bench = close / close.iloc[0] * initial
                fig.add_trace(go.Scatter(
                    x=bench.index, y=bench, name="KOSPI Buy&Hold",
                    line=dict(color=MUTED, width=2, dash="dot"),
                    hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.0f}원<extra>KOSPI</extra>",
                ))

        boundary = pd.Timestamp("2025-06-01")
        if equity.index[0] <= boundary <= equity.index[-1]:
            # Timestamp 객체는 일부 직렬화 경로(kaleido 등)에서 실패하므로 ISO 문자열 사용
            b = boundary.isoformat()
            fig.add_shape(type="line", x0=b, x1=b, y0=0, y1=1, yref="paper",
                          line=dict(color=MUTED, width=1, dash="dash"))
            # 범례(상단 우측)와 겹치지 않도록 플롯 영역 안쪽 상단에 배치
            fig.add_annotation(x=b, y=0.97, yref="paper", yanchor="top", xanchor="left",
                               text="강세 구간 시작", showarrow=False,
                               font=dict(size=11, color=MUTED))

        _apply_base_layout(fig, "포트폴리오 가치 vs KOSPI Buy&Hold", hovermode="x unified")
        fig.update_yaxes(title_text="자산 가치 (원)", tickformat=",")
        return fig, "01_portfolio_vs_kospi"

    def _chart_monthly_heatmap(self, daily, metrics):
        """2. 월별 수익률 히트맵 (다이버징: 빨강=+, 파랑=-)."""
        equity = daily["total_value"]
        monthly_end = equity.resample("ME").last()
        prev = monthly_end.shift(1)
        prev.iloc[0] = metrics["initial_capital"]
        monthly_ret = (monthly_end / prev - 1) * 100

        table = pd.DataFrame({
            "year": monthly_ret.index.year,
            "month": monthly_ret.index.month,
            "ret": monthly_ret.values,
        }).pivot(index="year", columns="month", values="ret")
        table = table.reindex(columns=range(1, 13))

        z_abs = max(abs(monthly_ret.min()), abs(monthly_ret.max()), 0.1)
        fig = go.Figure(go.Heatmap(
            z=table.values,
            x=[f"{m}월" for m in table.columns],
            y=[str(y) for y in table.index],
            colorscale=DIVERGING, zmin=-z_abs, zmax=z_abs,
            xgap=2, ygap=2,
            texttemplate="%{z:.1f}",
            textfont=dict(size=11),
            hovertemplate="%{y}년 %{x}: %{z:.2f}%<extra></extra>",
            colorbar=dict(title="수익률 %", ticksuffix="%"),
        ))
        _apply_base_layout(fig, "월별 수익률 히트맵 (%)")
        fig.update_yaxes(autorange="reversed")
        return fig, "02_monthly_returns_heatmap"

    def _chart_mdd(self, daily, metrics):
        """3. MDD 구간 음영 표시 그래프."""
        equity = daily["total_value"]
        fig = go.Figure(go.Scatter(
            x=equity.index, y=equity, name="포트폴리오",
            line=dict(color=SERIES[0], width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.0f}원<extra></extra>",
        ))
        peak, trough = metrics.get("mdd_peak_date"), metrics.get("mdd_trough_date")
        if peak is not None and trough is not None and peak != trough:
            fig.add_shape(type="rect", x0=peak.isoformat(), x1=trough.isoformat(),
                          y0=0, y1=1, yref="paper",
                          fillcolor=SELL_RED, opacity=0.08, line_width=0)
            fig.add_annotation(x=trough.isoformat(), y=0.02, yref="paper",
                               yanchor="bottom", xanchor="left",
                               text=f"MDD {metrics['mdd_pct']:.1f}%", showarrow=False,
                               font=dict(size=11, color=SELL_RED))
        _apply_base_layout(fig, "최대 낙폭(MDD) 구간", hovermode="x unified")
        fig.update_yaxes(title_text="자산 가치 (원)", tickformat=",")
        return fig, "03_mdd"

    def _chart_trade_markers(self, daily, trades):
        """4. 포트폴리오 가치 위 매수/매도 시점 마커."""
        equity = daily["total_value"]
        fig = go.Figure(go.Scatter(
            x=equity.index, y=equity, name="포트폴리오",
            line=dict(color=SERIES[0], width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.0f}원<extra></extra>",
        ))
        if not trades.empty:
            buys = trades.dropna(subset=["buy_date"])
            fig.add_trace(go.Scatter(
                x=buys["buy_date"], y=equity.reindex(buys["buy_date"]).values,
                mode="markers", name="매수",
                marker=dict(symbol="triangle-up", size=9, color=BUY_GREEN,
                            line=dict(width=2, color=SURFACE)),
                customdata=buys[["ticker", "reason"]].values,
                hovertemplate="%{x|%Y-%m-%d} 매수 %{customdata[0]}<br>%{customdata[1]}<extra></extra>",
            ))
            sells = trades.dropna(subset=["sell_date"])
            fig.add_trace(go.Scatter(
                x=sells["sell_date"], y=equity.reindex(sells["sell_date"]).values,
                mode="markers", name="매도",
                marker=dict(symbol="triangle-down", size=9, color=SELL_RED,
                            line=dict(width=2, color=SURFACE)),
                customdata=sells[["ticker", "exit_reason"]].values,
                hovertemplate="%{x|%Y-%m-%d} 매도 %{customdata[0]}<br>%{customdata[1]}<extra></extra>",
            ))
        _apply_base_layout(fig, "매수/매도 시점")
        fig.update_yaxes(title_text="자산 가치 (원)", tickformat=",")
        return fig, "04_trade_markers"

    def _chart_sector_pie(self, trades):
        """5. 섹터별 거래 비중 파이차트."""
        fig = go.Figure()
        if not trades.empty:
            counts = trades["sector"].value_counts()
            fig.add_trace(go.Pie(
                labels=counts.index, values=counts.values, hole=0.4,
                marker=dict(colors=SERIES[: len(counts)], line=dict(color=SURFACE, width=2)),
                textinfo="label+percent",
                hovertemplate="%{label}: %{value}건 (%{percent})<extra></extra>",
            ))
        _apply_base_layout(fig, "섹터별 거래 비중")
        return fig, "05_sector_pie"

    def _chart_exit_reasons(self, trades):
        """6. 청산 사유별 분포 바차트."""
        fig = go.Figure()
        if not trades.empty:
            counts = trades["exit_reason"].value_counts().sort_values()
            fig.add_trace(go.Bar(
                x=counts.values, y=counts.index, orientation="h",
                marker=dict(color=SERIES[0]),
                text=counts.values, textposition="outside",
                hovertemplate="%{y}: %{x}건<extra></extra>",
            ))
        _apply_base_layout(fig, "청산 사유별 분포")
        fig.update_xaxes(title_text="거래 수")
        fig.update_layout(bargap=0.4)
        return fig, "06_exit_reasons"

    def _chart_gap_decomposition(self, trades):
        """7. 갭 분해 산점도: (시그널일 시가 갭, 시가 이후 수익률).

        해석: 점들이 오른쪽(갭 큼) + y=0 부근이면 엣지가 시가에 소진된 것.
        """
        fig = go.Figure()
        if not trades.empty:
            styles = {"STRONG": (SERIES[0], "circle"), "WEAK": (SERIES[1], "diamond")}
            for strength, group in trades.groupby("strength"):
                color, symbol = styles.get(strength, (SERIES[4], "square"))
                fig.add_trace(go.Scatter(
                    x=group["buy_gap_pct"] * 100, y=group["return_pct"] * 100,
                    mode="markers", name=strength,
                    marker=dict(size=9, color=color, symbol=symbol, opacity=0.85,
                                line=dict(width=2, color=SURFACE)),
                    customdata=group[["ticker", "reason", "exit_reason"]].values,
                    hovertemplate=("%{customdata[0]}<br>갭 %{x:.2f}% / 이후 수익 %{y:.2f}%<br>"
                                   "%{customdata[1]} -> %{customdata[2]}<extra></extra>"),
                ))
            fig.add_hline(y=0, line=dict(color=AXISLINE, width=1))
            fig.add_vline(x=0, line=dict(color=AXISLINE, width=1))
        _apply_base_layout(fig, "갭 분해: 시가 갭 vs 시가 이후 수익률")
        fig.update_xaxes(title_text="매수일 시가 갭 (%)", ticksuffix="%")
        fig.update_yaxes(title_text="시가 이후 수익률, 비용 차감 (%)", ticksuffix="%")
        return fig, "07_gap_decomposition"

    # ------------------------------------------------------------------
    # 엔트리포인트
    # ------------------------------------------------------------------

    def plot(self, result: dict, metrics: dict, kospi: pd.DataFrame = None, suffix: str = "") -> list:
        """7종 차트를 HTML로 저장하고 파일 경로 리스트를 반환한다."""
        daily = result["daily_portfolio"]
        trades = result["trade_log"]
        if daily.empty:
            print("[visualizer] 일별 포트폴리오 데이터가 없어 차트를 생략합니다.")
            return []

        self.output_dir.mkdir(parents=True, exist_ok=True)
        charts = [
            self._chart_equity_vs_kospi(daily, metrics, kospi),
            self._chart_monthly_heatmap(daily, metrics),
            self._chart_mdd(daily, metrics),
            self._chart_trade_markers(daily, trades),
            self._chart_sector_pie(trades),
            self._chart_exit_reasons(trades),
            self._chart_gap_decomposition(trades),
        ]

        paths = []
        for fig, name in charts:
            path = self.output_dir / f"{name}{suffix}.html"
            fig.write_html(path, include_plotlyjs="directory")
            paths.append(path)
        return paths
