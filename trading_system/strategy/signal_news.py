"""1안: 뉴스 감성 분석 기반 시그널."""


class NewsSentimentSignal:
    def fetch_news(self, ticker: str):
        """TODO: 뉴스 API 호출 (config.news_api_key 사용)."""
        raise NotImplementedError

    def analyze_sentiment(self, articles: list):
        """TODO: 뉴스 감성 점수 계산."""
        raise NotImplementedError

    def generate(self, data: dict):
        """TODO: 감성 점수 -> 매수/매도 시그널 생성."""
        raise NotImplementedError
