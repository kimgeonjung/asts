"""VIX 필터, 섹터/종목 비중 제한 등 리스크 필터."""

from config import config


class SignalFilter:
    def apply(self, signals, data: dict):
        """TODO: 아래 필터를 순차 적용.
        1) VIX 필터 (vix_filter)
        2) 섹터/종목 비중 제한 (check_weight_limits)
        3) 월 최대 시그널 횟수 제한 (limit_monthly_signals)
        """
        raise NotImplementedError

    def vix_filter(self, signals, vix_data):
        """VIX가 config.risk.vix_upper_limit을 초과하면 매매 중단."""
        raise NotImplementedError

    def check_weight_limits(self, signals, portfolio):
        """단일 종목/섹터/반도체 합산 비중 상한 체크
        (config.risk.max_stock_weight, max_sector_weight, max_semiconductor_weight).
        """
        raise NotImplementedError

    def limit_monthly_signals(self, signals):
        """월 최대 시그널 횟수 제한 (config.risk.max_monthly_signals)."""
        raise NotImplementedError
