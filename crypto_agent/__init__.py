"""Multi-timeframe ML-powered crypto prediction agent."""

__all__ = [
    "__version__",
    "Config",
    "Candle",
    "IndicatorSnapshot",
    "NewsDigest",
    "Recommendation",
]

__version__ = "0.2.0"

from crypto_agent.config import Config
from crypto_agent.market_data import Candle
from crypto_agent.indicators import IndicatorSnapshot
from crypto_agent.news import NewsDigest
from crypto_agent.signals import Recommendation
