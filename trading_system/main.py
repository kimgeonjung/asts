"""백테스팅 시스템 진입점."""

import logging

from config import config
from data.collector import DataCollector
from data.preprocessor import DataPreprocessor
from strategy.filter import SignalFilter
from strategy.signal_news import NewsSentimentSignal
from strategy.signal_us_kr import UsKrLinkedSignal
from backtest.engine import BacktestEngine
from backtest.metrics import calculate_metrics
from report.visualizer import Visualizer

logging.basicConfig(level=config.log_level)
logger = logging.getLogger(__name__)


def main():
    logger.info("데이터 수집 시작: %s ~ %s", config.backtest.start_date, config.backtest.end_date)
    collector = DataCollector()
    raw_data = collector.collect()

    preprocessor = DataPreprocessor()
    data = preprocessor.process(raw_data)

    # TODO: 전략 선택 (1안: 뉴스 감성 분석 / 2안: 미국-한국 연동)
    signal_generator = UsKrLinkedSignal()
    signals = signal_generator.generate(data)

    signal_filter = SignalFilter()
    filtered_signals = signal_filter.apply(signals, data)

    engine = BacktestEngine()
    result = engine.run(filtered_signals, data)

    metrics = calculate_metrics(result)
    logger.info("백테스팅 결과: %s", metrics)

    visualizer = Visualizer()
    visualizer.plot(result, metrics)


if __name__ == "__main__":
    main()
