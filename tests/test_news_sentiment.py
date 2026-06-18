"""Tests for news sentiment analysis."""

from __future__ import annotations

import pytest

from crypto_agent.news_sentiment import (
    KeywordSentimentAnalyzer,
    NewsDigest,
    NewsItem,
    NewsSentimentAnalyzer,
    base_asset,
)


class TestBaseAsset:
    def test_btcusdt(self) -> None:
        assert base_asset("BTCUSDT") == "BTC"

    def test_ethusdc(self) -> None:
        assert base_asset("ETHUSDC") == "ETH"

    def test_sol_usd(self) -> None:
        assert base_asset("SOLUSD") == "SOL"

    def test_no_quote(self) -> None:
        assert base_asset("BITCOIN") == "BITCOIN"


class TestKeywordSentiment:
    def test_positive_headline(self) -> None:
        analyzer = KeywordSentimentAnalyzer()
        score, label = analyzer.analyze("Bitcoin surges to new all-time high as adoption grows")
        assert label == "positive"
        assert score > 0

    def test_negative_headline(self) -> None:
        analyzer = KeywordSentimentAnalyzer()
        score, label = analyzer.analyze("Crypto crash: Bitcoin plunges amid regulatory crackdown")
        assert label == "negative"
        assert score < 0

    def test_neutral_headline(self) -> None:
        analyzer = KeywordSentimentAnalyzer()
        score, label = analyzer.analyze("Bitcoin price moves sideways in quiet trading")
        assert label == "neutral"

    def test_empty_text(self) -> None:
        analyzer = KeywordSentimentAnalyzer()
        score, label = analyzer.analyze("")
        assert label == "neutral"
        assert score == 0.0


class TestNewsDigest:
    def test_empty_digest(self) -> None:
        digest = NewsDigest(items=[], score=0.0, label="neutral")
        assert digest.label == "neutral"
        assert len(digest.items) == 0

    def test_digest_with_items(self) -> None:
        items = [
            NewsItem(
                title="Bitcoin rallies",
                link="https://example.com/1",
                source="cointelegraph.com",
                published="2024-01-01",
                sentiment=0.8,
                sentiment_label="positive",
            ),
            NewsItem(
                title="Market drops",
                link="https://example.com/2",
                source="coindesk.com",
                published="2024-01-02",
                sentiment=-0.5,
                sentiment_label="negative",
            ),
        ]
        digest = NewsDigest(items=items, score=0.15, label="positive")
        assert len(digest.items) == 2
        assert digest.score == 0.15
        assert digest.label == "positive"


class TestNewsSentimentAnalyzer:
    def test_initialization_default(self) -> None:
        """Should init with keyword fallback (no HF model download needed)."""
        analyzer = NewsSentimentAnalyzer()
        assert analyzer._analyzer is not None

    def test_keyword_mode(self) -> None:
        from crypto_agent.config import NewsConfig
        config = NewsConfig(mode="keyword")
        analyzer = NewsSentimentAnalyzer(config)
        assert isinstance(analyzer._analyzer, KeywordSentimentAnalyzer)

    def test_positive_headline_through_analyzer(self) -> None:
        from crypto_agent.config import NewsConfig
        config = NewsConfig(mode="keyword")
        analyzer = NewsSentimentAnalyzer(config)
        # Test internal analyzer directly
        score, label = analyzer._analyzer.analyze("Bitcoin adoption surges as institutional interest grows")
        assert label == "positive"
        assert score > 0

    def test_negative_headline_through_analyzer(self) -> None:
        from crypto_agent.config import NewsConfig
        config = NewsConfig(mode="keyword")
        analyzer = NewsSentimentAnalyzer(config)
        score, label = analyzer._analyzer.analyze("Crypto hack leads to major losses for investors")
        assert label == "negative"
        assert score < 0
