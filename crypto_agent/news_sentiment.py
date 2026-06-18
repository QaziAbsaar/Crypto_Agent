"""News sentiment analysis — two-tier.

Tier 1 (dev/default): HuggingFace FinBERT (local, free, fast).
Tier 2 (production): LLM API (Anthropic/OpenAI) for deeper analysis.

Keeps the RSS fetching logic from ``news.py`` but replaces keyword
sentiment scoring with model-based sentiment.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from crypto_agent.config import NewsConfig

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NewsItem:
    title: str
    link: str
    source: str
    published: str | None
    sentiment: float  # -1.0 to 1.0
    sentiment_label: str  # positive, negative, neutral


@dataclass(frozen=True)
class NewsDigest:
    items: list[NewsItem]
    score: float  # average sentiment -1..1
    label: str  # positive/negative/neutral


# ---------------------------------------------------------------------------
# Asset keyword mapping (keep from original)
# ---------------------------------------------------------------------------

ASSET_KEYWORDS: dict[str, set[str]] = {
    "BTC": {"btc", "bitcoin"},
    "ETH": {"eth", "ether", "ethereum"},
    "BNB": {"bnb", "binance coin"},
    "SOL": {"sol", "solana"},
    "XRP": {"xrp", "ripple"},
    "ADA": {"ada", "cardano"},
    "DOGE": {"doge", "dogecoin"},
    "DOT": {"dot", "polkadot"},
    "AVAX": {"avax", "avalanche"},
    "MATIC": {"matic", "polygon"},
    "LINK": {"link", "chainlink"},
}

# ---------------------------------------------------------------------------
# RSS fetching (from original news.py)
# ---------------------------------------------------------------------------

DEFAULT_FEEDS = [
    "https://cointelegraph.com/rss",
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://decrypt.co/feed",
    "https://bitcoinmagazine.com/feed",
    "https://cryptoslate.com/feed/",
    "https://blockworks.co/feed/",
    "https://u.today/rss",
]


def base_asset(symbol: str) -> str:
    """Extract base asset from trading pair (e.g., BTCUSDT -> BTC)."""
    normalized = symbol.upper()
    for quote in ("USDT", "USDC", "BUSD", "USD", "BTC", "ETH", "BNB"):
        if normalized.endswith(quote) and len(normalized) > len(quote):
            return normalized[: -len(quote)]
    return normalized


def _fetch_feed(feed_url: str) -> list[dict[str, str]]:
    """Fetch a single RSS feed, return list of {title, link, source, published}."""
    request = Request(feed_url, headers={"User-Agent": "crypto-agent/0.2"})
    with urlopen(request, timeout=15) as response:
        xml_text = response.read().decode("utf-8", errors="replace")

    root = ET.fromstring(xml_text)
    source = _source_name(feed_url)
    items: list[dict[str, str]] = []

    for item in root.findall(".//item"):
        title = _text(item, "title")
        desc = _text(item, "description")
        link = _text(item, "link")
        published = _text(item, "pubDate")
        items.append({
            "title": title.strip(),
            "description": desc.strip(),
            "link": link.strip(),
            "source": source,
            "published": published or "",
        })

    return items


def _text(element: ET.Element, tag: str) -> str:
    child = element.find(tag)
    if child is None or child.text is None:
        return ""
    return child.text


def _source_name(feed_url: str) -> str:
    host = feed_url.split("//", 1)[-1].split("/", 1)[0]
    return host.replace("www.", "")


def _dedupe(items: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    result: list[dict[str, str]] = []
    for item in items:
        key = item["title"].lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


# ---------------------------------------------------------------------------
# Sentiment analyzers
# ---------------------------------------------------------------------------


class KeywordSentimentAnalyzer:
    """Fallback keyword-based analyzer (same as original news.py)."""

    POSITIVE_WORDS = {
        "adoption", "approval", "bull", "bullish", "breakout", "gain", "gains",
        "growth", "rally", "record", "surge", "up", "upgrade",
    }
    NEGATIVE_WORDS = {
        "bear", "bearish", "crackdown", "crash", "decline", "drop", "exploit",
        "fall", "hack", "lawsuit", "loss", "plunge", "risk", "selloff", "slump",
    }

    def analyze(self, text: str) -> tuple[float, str]:
        words = set(re.findall(r"[a-zA-Z]+", text.lower()))
        score = len(words & self.POSITIVE_WORDS) - len(words & self.NEGATIVE_WORDS)
        # Normalize to -1..1
        max_abs = max(len(words), 1)
        normalized = max(-1.0, min(1.0, score / max_abs * 3))
        label = self._label(normalized)
        return normalized, label

    @staticmethod
    def _label(score: float) -> str:
        if score >= 0.25:
            return "positive"
        if score <= -0.25:
            return "negative"
        return "neutral"


class FinBERTAnalyzer:
    """HuggingFace FinBERT sentiment analysis."""

    def __init__(self) -> None:
        self._pipeline = None
        self._device = -1  # CPU by default

    def _lazy_load(self) -> None:
        if self._pipeline is not None:
            return
        try:
            from transformers import pipeline
            self._pipeline = pipeline(
                "sentiment-analysis",
                model="ProsusAI/finbert",
                tokenizer="ProsusAI/finbert",
                max_length=512,
                truncation=True,
                device=self._device,
            )
            log.info("FinBERT pipeline loaded successfully")
        except Exception as exc:
            log.warning("FinBERT load failed (%s), falling back to keyword", exc)
            self._pipeline = KeywordSentimentAnalyzer()  # type: ignore[assignment]

    def analyze(self, text: str) -> tuple[float, str]:
        self._lazy_load()
        if isinstance(self._pipeline, KeywordSentimentAnalyzer):
            return self._pipeline.analyze(text)

        try:
            result = self._pipeline(text[:512])[0]  # type: ignore[union-attr]
            label = result["label"].lower()
            score = result["score"]
            if label == "positive":
                return float(score), "positive"
            elif label == "negative":
                return float(-score), "negative"
            else:
                return 0.0, "neutral"
        except Exception as exc:
            log.warning("FinBERT inference error: %s", exc)
            return 0.0, "neutral"


class LLMAnalyzer:
    """LLM API sentiment analysis (production tier).

    Supports OpenAI and Anthropic API formats.
    """

    def __init__(self, config: NewsConfig):
        self.api_url = config.llm_api_url or ""
        self.api_key = config.llm_api_key or ""
        self.model = config.llm_model or "claude-sonnet-4-6"

    def analyze(self, text: str) -> tuple[float, str]:
        """Send headline to LLM and parse structured sentiment."""
        if not self.api_url or not self.api_key:
            log.warning("LLM analyzer not configured, returning neutral")
            return 0.0, "neutral"

        prompt = f"""Analyze this crypto news headline for sentiment toward the mentioned assets.
Return ONLY valid JSON with fields:
- sentiment: "positive", "negative", or "neutral"
- score: float -1.0 to 1.0
- reasoning: one sentence

Headline: {text[:500]}"""

        try:
            payload = json.dumps({
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 200,
            }).encode()
            req = Request(
                self.api_url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            with urlopen(req, timeout=15) as resp:
                response_data = json.loads(resp.read().decode())

            # Handle both OpenAI and Anthropic-style responses
            content = ""
            if "choices" in response_data:
                content = response_data["choices"][0]["message"]["content"]
            elif "content" in response_data:
                content = response_data["content"][0]["text"]

            # Parse JSON from response
            # Find JSON block in response
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                score = float(result.get("score", 0))
                label = result.get("sentiment", "neutral")
                return max(-1.0, min(1.0, score)), label

        except Exception as exc:
            log.warning("LLM analysis error: %s", exc)

        return 0.0, "neutral"


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class NewsSentimentAnalyzer:
    """Main news sentiment entry point.

    Uses FinBERT by default, LLM if configured, keyword as fallback.
    """

    def __init__(self, config: NewsConfig | None = None):
        self.config = config or NewsConfig()
        self._keyword = KeywordSentimentAnalyzer()

        if self.config.mode == "llm" and self.config.llm_api_url:
            self._analyzer: KeywordSentimentAnalyzer | FinBERTAnalyzer | LLMAnalyzer = LLMAnalyzer(self.config)
            log.info("News mode: LLM API")
        elif self.config.mode == "finbert":
            self._analyzer = FinBERTAnalyzer()
            log.info("News mode: FinBERT")
        else:
            self._analyzer = self._keyword
            log.info("News mode: keyword fallback")

    def analyze(
        self,
        symbol: str,
        feeds: list[str] | None = None,
        max_items: int = 12,
    ) -> NewsDigest:
        """Fetch news and compute sentiment for the given symbol."""
        asset = base_asset(symbol)
        keywords = ASSET_KEYWORDS.get(asset, {asset.lower()})

        raw_items: list[dict[str, str]] = []
        for feed_url in (feeds or DEFAULT_FEEDS):
            try:
                raw_items.extend(_fetch_feed(feed_url))
            except Exception:
                continue

        # Filter by keyword relevance
        relevant = [
            item for item in raw_items
            if any(kw in f"{item['title']} {item['description']}".lower() for kw in keywords)
        ]

        deduped = _dedupe(relevant)[:max_items]

        if not deduped:
            return NewsDigest(items=[], score=0.0, label="neutral")

        analyzed_items: list[NewsItem] = []
        total_score = 0.0

        for item in deduped:
            text = f"{item['title']}. {item['description']}"
            score, label = self._analyzer.analyze(text)
            analyzed_items.append(NewsItem(
                title=item["title"],
                link=item["link"],
                source=item["source"],
                published=item.get("published"),
                sentiment=score,
                sentiment_label=label,
            ))
            total_score += score

        avg_score = total_score / len(analyzed_items)
        digest_label = "positive" if avg_score >= 0.15 else "negative" if avg_score <= -0.15 else "neutral"

        return NewsDigest(items=analyzed_items, score=round(avg_score, 4), label=digest_label)
