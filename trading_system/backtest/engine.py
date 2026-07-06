"""백테스팅 엔진: 시그널 기반 일별 매매 시뮬레이션.

날짜별 처리 순서 (한국 거래일 기준 루프):
1. 장 시작 전: 당일자 시그널 조회 (시그널의 date = 전일까지의 미국 데이터로 만든 당일 시그널)
2. 장 시작 (시가): SELL 시그널 조기 청산 -> 갭 청산 체크 -> BUY 시그널 매수
3. 장 중: 보유 종목 High/Low 기반 손절/익절 체크 (동시 충족 시 손절 우선)
4. 장 마감 (종가): 기간 만료 청산, 보유 경과일 +1
5. 종가 기준 포트폴리오 가치 기록

체결/비용 규칙:
- 매수: 당일 시가 x (1 + slippage), 체결 금액 x buy_cost_pct 추가 차감
- 시가/종가 체결 매도 (SELL_SIGNAL, GAP_STOP, GAP_TAKE, TIME_EXIT):
  체결가 x (1 - slippage) 적용 후 sell_cost_pct 차감
- 손절가/익절가 지정가 체결 (STOP_LOSS, TAKE_PROFIT):
  가격 자체가 체결가이므로 슬리피지 미적용, sell_cost_pct만 차감

보유 기간 규칙:
- days_held는 매수일을 1로 시작해 매 종가마다 +1
- 종가 시점에 days_held >= max_holding_days면 당일 종가로 청산
  (즉, 포지션은 매수일 포함 최대 max_holding_days 거래일 세션 동안 존재)

비중 상한 규칙 (매수 후 예상 비중 기준, 분모는 당일 시가 기준 총 포트폴리오 가치):
- 단일 종목 15%, 단일 섹터 30%, 반도체(semiconductor) 섹터 합산 40%
- 반도체 섹터는 전용 상한 40%를 적용 (일반 섹터 30% 상한과 별도)
"""

import pandas as pd

from config import config
from data.collector import KR_INDEX

TRADE_LOG_COLUMNS = [
    "ticker", "sector", "strength", "reason",
    "buy_date", "buy_price", "sell_date", "sell_price",
    "exit_reason", "qty", "profit", "return_pct", "holding_days",
    "buy_gap_pct", "market_regime",
]

_EPS = 1e-9


class BacktestEngine:
    def __init__(self):
        self.initial_capital = config.backtest.initial_capital
        self.trade = config.trade
        self.risk = config.risk

        self.cash = 0.0
        self.positions = {}  # 종목코드 -> 포지션 딕셔너리
        self.trade_log = []

    # ------------------------------------------------------------------
    # 가격 조회 헬퍼
    # ------------------------------------------------------------------

    @staticmethod
    def _price_at(df, date, col):
        """당일 해당 컬럼 가격. 데이터가 없으면 None."""
        if df is None or df.empty or date not in df.index:
            return None
        value = df.at[date, col]
        return float(value) if pd.notna(value) else None

    @staticmethod
    def _last_close_before(df, date):
        """date 직전 거래일의 종가. 없으면 None."""
        if df is None or df.empty:
            return None
        past = df.loc[df.index < date, "Close"].dropna()
        return float(past.iloc[-1]) if not past.empty else None

    def _mark_price(self, kr_data, ticker, date, col):
        """평가용 가격: 당일 col 가격, 없으면(거래정지 등) 가장 최근 종가."""
        df = kr_data.get(ticker)
        price = self._price_at(df, date, col)
        if price is not None:
            return price
        if df is not None and not df.empty:
            past = df.loc[df.index <= date, "Close"].dropna()
            if not past.empty:
                return float(past.iloc[-1])
        return None

    def _position_value(self, kr_data, ticker, date, col):
        pos = self.positions[ticker]
        price = self._mark_price(kr_data, ticker, date, col)
        if price is None:
            price = pos["buy_price"]
        return pos["qty"] * price

    def _portfolio_value(self, kr_data, date, col):
        """(총 가치, 주식 평가액). 총 가치 = 현금 + 보유 종목 평가액."""
        stock_value = sum(
            self._position_value(kr_data, ticker, date, col) for ticker in self.positions
        )
        return self.cash + stock_value, stock_value

    def _sector_value(self, kr_data, date, col, sector):
        return sum(
            self._position_value(kr_data, ticker, date, col)
            for ticker, pos in self.positions.items()
            if pos["sector"] == sector
        )

    # ------------------------------------------------------------------
    # 체결 처리
    # ------------------------------------------------------------------

    def _close_position(self, ticker, sell_date, fill_price, reason):
        """포지션 청산: 매도 비용 차감 후 현금 회수, 거래 로그 기록."""
        pos = self.positions.pop(ticker)
        proceeds = fill_price * pos["qty"] * (1 - self.trade.sell_cost_pct)
        self.cash += proceeds

        buy_total = pos["buy_price"] * pos["qty"] * (1 + self.trade.buy_cost_pct)
        self.trade_log.append(
            {
                "ticker": ticker,
                "sector": pos["sector"],
                "strength": pos["strength"],
                "reason": pos["reason"],
                "buy_date": pos["buy_date"],
                "buy_price": pos["buy_price"],
                "sell_date": sell_date,
                "sell_price": fill_price,
                "exit_reason": reason,
                "qty": pos["qty"],
                "profit": proceeds - buy_total,
                "return_pct": proceeds / buy_total - 1,
                "holding_days": pos["days_held"],
                "buy_gap_pct": pos["buy_gap_pct"],
                "market_regime": pos["market_regime"],
            }
        )

    def _try_buy(self, sig, kr_data, kospi, kospi_ma60, today, sell_tickers):
        ticker = sig["ticker"]

        # 당일 SELL 시그널과 겹치면 BUY 무시
        if ticker in sell_tickers:
            return
        # WEAK 시그널은 토글이 켜져 있을 때만 처리
        if sig.get("strength") == "WEAK" and not self.trade.include_weak_signals:
            return
        # 1종목 1포지션, 추가 매수 없음
        if ticker in self.positions:
            return

        df = kr_data.get(ticker)
        open_price = self._price_at(df, today, "Open")
        if open_price is None or open_price <= 0:
            return

        total, _ = self._portfolio_value(kr_data, today, "Open")
        if total <= 0:
            return

        fill_price = open_price * (1 + self.trade.slippage_pct)
        qty = int(total * self.trade.position_size_pct // fill_price)
        if qty <= 0:
            return
        notional = qty * fill_price

        # 비중 체크 (매수 후 예상 비중, 하나라도 초과하면 스킵)
        if notional / total > self.risk.max_stock_weight + _EPS:
            return
        sector = sig.get("sector", "unknown")
        sector_limit = (
            self.risk.max_semiconductor_weight
            if sector == "semiconductor"
            else self.risk.max_sector_weight
        )
        sector_value = notional + self._sector_value(kr_data, today, "Open", sector)
        if sector_value / total > sector_limit + _EPS:
            return

        # 현금 부족 시 스킵 (부분 매수 없음)
        required = notional * (1 + self.trade.buy_cost_pct)
        if required > self.cash + _EPS:
            return

        self.cash -= required

        prev_close = self._last_close_before(df, today)
        buy_gap_pct = (open_price - prev_close) / prev_close if prev_close else None

        kospi_close = self._price_at(kospi, today, "Close")
        ma60 = kospi_ma60.get(today)
        market_regime = (
            "UPTREND"
            if kospi_close is not None and pd.notna(ma60) and kospi_close > ma60
            else "DOWNTREND"
        )

        self.positions[ticker] = {
            "sector": sector,
            "strength": sig.get("strength"),
            "reason": sig.get("reason"),
            "buy_date": today,
            "buy_price": fill_price,
            "qty": qty,
            "days_held": 1,
            "stop_price": fill_price * (1 + self.trade.stop_loss_pct),
            "take_price": fill_price * (1 + self.trade.take_profit_pct),
            "buy_gap_pct": buy_gap_pct,
            "market_regime": market_regime,
        }

    # ------------------------------------------------------------------
    # 메인 루프
    # ------------------------------------------------------------------

    def run(self, signals: list, data: dict) -> dict:
        """시그널 리스트와 시장 데이터로 백테스팅을 수행한다.

        Args:
            signals: [{'date': 'YYYY-MM-DD', 'signals': [...]}, ...]
                     (strategy.signal_us_kr.UsKrLinkedSignal.generate 형식)
            data: {'kr': {종목코드: OHLC DataFrame, 'KS11': KOSPI}, ...}
                  (data.collector.DataCollector.collect 형식)

        Returns:
            {'daily_portfolio': DataFrame(cash/stock_value/total_value),
             'trade_log': DataFrame(TRADE_LOG_COLUMNS)}
        """
        kr_data = data["kr"]
        kospi = kr_data[KR_INDEX]
        kospi_ma60 = kospi["Close"].rolling(60).mean()
        signals_by_date = {pd.Timestamp(day["date"]): day["signals"] for day in signals}

        self.cash = float(self.initial_capital)
        self.positions = {}
        self.trade_log = []
        daily_rows = []

        for today in kospi.index.sort_values():
            day_signals = signals_by_date.get(today, [])
            sell_tickers = {s["ticker"] for s in day_signals if s["action"] == "SELL"}
            buy_signals = [s for s in day_signals if s["action"] == "BUY"]

            # 2-a. 장 시작 (시가): SELL 시그널 조기 청산
            for ticker in [t for t in list(self.positions) if t in sell_tickers]:
                open_price = self._price_at(kr_data.get(ticker), today, "Open")
                if open_price is not None:
                    self._close_position(
                        ticker, today, open_price * (1 - self.trade.slippage_pct), "SELL_SIGNAL"
                    )

            # 2-b. 갭 청산 체크 (시가)
            for ticker, pos in list(self.positions.items()):
                open_price = self._price_at(kr_data.get(ticker), today, "Open")
                if open_price is None:
                    continue
                if open_price <= pos["stop_price"]:
                    self._close_position(
                        ticker, today, open_price * (1 - self.trade.slippage_pct), "GAP_STOP"
                    )
                elif open_price >= pos["take_price"]:
                    self._close_position(
                        ticker, today, open_price * (1 - self.trade.slippage_pct), "GAP_TAKE"
                    )

            # 2-c. BUY 시그널 매수
            for sig in buy_signals:
                self._try_buy(sig, kr_data, kospi, kospi_ma60, today, sell_tickers)

            # 3. 장 중: High/Low 기반 손절/익절 (동시 충족 시 손절 우선, 당일 매수분 포함)
            for ticker, pos in list(self.positions.items()):
                df = kr_data.get(ticker)
                low = self._price_at(df, today, "Low")
                high = self._price_at(df, today, "High")
                if low is None or high is None:
                    continue
                if low <= pos["stop_price"]:
                    self._close_position(ticker, today, pos["stop_price"], "STOP_LOSS")
                elif high >= pos["take_price"]:
                    self._close_position(ticker, today, pos["take_price"], "TAKE_PROFIT")

            # 4. 장 마감 (종가): 기간 만료 청산, 보유 경과일 +1
            for ticker, pos in list(self.positions.items()):
                if pos["days_held"] >= self.trade.max_holding_days:
                    close_price = self._mark_price(kr_data, ticker, today, "Close")
                    if close_price is not None:
                        self._close_position(
                            ticker, today, close_price * (1 - self.trade.slippage_pct), "TIME_EXIT"
                        )
                        continue
                pos["days_held"] += 1

            # 5. 종가 기준 포트폴리오 가치 기록
            total, stock_value = self._portfolio_value(kr_data, today, "Close")
            daily_rows.append(
                {"date": today, "cash": self.cash, "stock_value": stock_value, "total_value": total}
            )

        daily_portfolio = (
            pd.DataFrame(daily_rows).set_index("date")
            if daily_rows
            else pd.DataFrame(columns=["cash", "stock_value", "total_value"])
        )
        trade_log = pd.DataFrame(self.trade_log, columns=TRADE_LOG_COLUMNS)
        return {"daily_portfolio": daily_portfolio, "trade_log": trade_log}
