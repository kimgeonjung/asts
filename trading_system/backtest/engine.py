"""백테스팅 엔진."""

from config import config


class BacktestEngine:
    def __init__(self):
        self.initial_capital = config.backtest.initial_capital
        self.stop_loss_pct = config.trade.stop_loss_pct
        self.take_profit_pct = config.trade.take_profit_pct
        self.max_holding_days = config.trade.max_holding_days
        self.round_trip_cost_pct = config.trade.round_trip_cost_pct

    def run(self, signals, data: dict):
        """TODO: 시그널 기반 매매 시뮬레이션.
        - 손절(-3%)/익절(+5%)/최대 보유 기간(5거래일) 청산 조건 적용
        - 거래 비용(왕복 0.5%) 반영
        """
        raise NotImplementedError
