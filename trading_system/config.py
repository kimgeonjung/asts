"""프로젝트 전역 설정값."""

import os
from dataclasses import dataclass, field
from datetime import date

from dotenv import load_dotenv

load_dotenv()


@dataclass
class BacktestConfig:
    """백테스팅 기간 및 자본금 설정."""

    start_date: date = date(2023, 6, 1)
    end_date: date = date(2026, 6, 1)
    initial_capital: int = 10_000_000  # 원


@dataclass
class RiskConfig:
    """포지션/리스크 관리 설정."""

    max_sector_weight: float = 0.30       # 단일 섹터 비중 상한
    max_stock_weight: float = 0.15        # 단일 종목 비중 상한
    max_semiconductor_weight: float = 0.40  # 반도체 섹터 합산 상한
    max_monthly_signals: int = 4          # 월 최대 시그널 횟수
    vix_upper_limit: float = 30.0         # VIX 상한선 (초과 시 매매 중단)


@dataclass
class TradeConfig:
    """매매 조건 설정."""

    stop_loss_pct: float = -0.03      # 목표 손절 -3%
    take_profit_pct: float = 0.05     # 목표 익절 +5%
    max_holding_days: int = 5         # 최대 보유 기간 (거래일)
    position_size_pct: float = 0.15   # 시그널당 매수 비중 (포트폴리오 가치 기준)
    buy_cost_pct: float = 0.0025      # 매수 비용
    sell_cost_pct: float = 0.0025     # 매도 비용
    slippage_pct: float = 0.001       # 슬리피지 (매수/매도 양쪽 적용)
    include_weak_signals: bool = False  # WEAK 시그널 매매 포함 여부 토글


@dataclass
class SentimentConfig:
    """1안(뉴스 감성) 시그널 파라미터.

    ⚠️ 전부 미확정 — 아래 값은 사전등록 후보 중 임시 기본값일 뿐이다.
    in-sample(2024) 감성 분석 완주 후 진단 1회로 후보 내에서 선택·확정한다
    (docs/strategy1_design.md §3). 후보 밖 값 탐색은 사전등록 위반.
    """

    sentiment_threshold: float = 0.5   # [in-sample 선택 후 확정] 후보 {0.5, 0.7}
    min_relevant_articles: int = 3     # [in-sample 선택 후 확정] 후보 {3, 5}
    holding_days_sentiment: int = 5    # [in-sample 선택 후 확정] 후보 {5, 10}


@dataclass
class Config:
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    trade: TradeConfig = field(default_factory=TradeConfig)
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)

    news_api_key: str = os.getenv("NEWS_API_KEY", "")
    fred_api_key: str = os.getenv("FRED_API_KEY", "")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # 감성 분석 (Gemini)
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    # 기본값은 flash-lite 계열 최신. 백테스트 재현성을 위해 실제 분석 실행 시에는
    # 별칭(-latest)이 아닌 고정 버전을 쓰는 것을 권장한다.
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    daily_call_limit: int = int(os.getenv("DAILY_CALL_LIMIT", "480"))


config = Config()
