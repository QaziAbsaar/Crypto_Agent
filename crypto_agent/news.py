from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import re
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET


DEFAULT_FEEDS = [
    "https://cointelegraph.com/rss",
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://decrypt.co/feed",
    "https://bitcoinmagazine.com/feed",
    "https://cryptoslate.com/feed/",
    "https://blockworks.co/feed/",
    "https://u.today/rss",
]

POSITIVE_WORDS = {
    "adoption",
    "approval",
    "bull",
    "bullish",
    "breakout",
    "gain",
    "gains",
    "growth",
    "rally",
    "record",
    "surge",
    "up",
    "upgrade",
}

NEGATIVE_WORDS = {
    "bear",
    "bearish",
    "crackdown",
    "crash",
    "decline",
    "drop",
    "exploit",
    "fall",
    "hack",
    "lawsuit",
    "loss",
    "plunge",
    "risk",
    "selloff",
    "slump",
}

ASSET_KEYWORDS = {
    "BTC": {"btc", "bitcoin"},
    "ETH": {"eth", "ether", "ethereum"},
    "BNB": {"bnb", "binance"},
    "SOL": {"sol", "solana"},
    "XRP": {"xrp", "ripple"},
    "ADA": {"ada", "cardano"},
    "DOGE": {"doge", "dogecoin"},
}


@dataclass(frozen=True)
class NewsItem:
    title: str
    link: str
    source: str
    published: str | None
    sentiment: int


@dataclass(frozen=True)
class NewsDigest:
    items: list[NewsItem]
    score: float
    label: str


def fetch_news_digest(symbol: str, feeds: list[str] | None = None, max_items: int = 12) -> NewsDigest:
    asset = base_asset(symbol)
    keywords = ASSET_KEYWORDS.get(asset, {asset.lower()})
    items: list[NewsItem] = []

    for feed_url in feeds or DEFAULT_FEEDS:
        try:
            items.extend(_fetch_feed(feed_url, keywords))
        except Exception:
            continue

    deduped = _dedupe(items)[:max_items]
    if not deduped:
        return NewsDigest(items=[], score=0, label="neutral")

    score = sum(item.sentiment for item in deduped) / len(deduped)
    if score >= 0.25:
        label = "positive"
    elif score <= -0.25:
        label = "negative"
    else:
        label = "neutral"
    return NewsDigest(items=deduped, score=score, label=label)


def base_asset(symbol: str) -> str:
    normalized = symbol.upper()
    for quote in ("USDT", "USDC", "BUSD", "USD", "BTC", "ETH", "BNB"):
        if normalized.endswith(quote) and len(normalized) > len(quote):
            return normalized[: -len(quote)]
    return normalized


def score_sentiment(text: str) -> int:
    words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    return len(words & POSITIVE_WORDS) - len(words & NEGATIVE_WORDS)


def _fetch_feed(feed_url: str, keywords: set[str]) -> list[NewsItem]:
    request = Request(feed_url, headers={"User-Agent": "crypto-news-agent/0.1"})
    with urlopen(request, timeout=15) as response:
        xml_text = response.read().decode("utf-8", errors="replace")

    root = ET.fromstring(xml_text)
    source = _source_name(feed_url)
    items: list[NewsItem] = []

    for item in root.findall(".//item"):
        title = _text(item, "title")
        description = _text(item, "description")
        link = _text(item, "link")
        published = _text(item, "pubDate") or None
        haystack = f"{title} {description}".lower()
        if any(keyword in haystack for keyword in keywords):
            items.append(
                NewsItem(
                    title=title.strip(),
                    link=link.strip(),
                    source=source,
                    published=published,
                    sentiment=score_sentiment(haystack),
                )
            )

    return sorted(items, key=lambda item: item.published or "", reverse=True)


def _text(element: ET.Element, tag: str) -> str:
    child = element.find(tag)
    if child is None or child.text is None:
        return ""
    return child.text


def _source_name(feed_url: str) -> str:
    host = feed_url.split("//", 1)[-1].split("/", 1)[0]
    return host.replace("www.", "")


def _dedupe(items: list[NewsItem]) -> list[NewsItem]:
    seen: set[str] = set()
    result: list[NewsItem] = []
    for item in items:
        key = item.title.lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def utc_now_label() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
