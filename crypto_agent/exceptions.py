"""Typed exceptions for the crypto agent."""


class CryptoAgentError(Exception):
    """Base exception for all crypto agent errors."""


class ConfigError(CryptoAgentError):
    """Configuration loading or validation error."""


class BinanceAPIError(CryptoAgentError):
    """Binance API returned an error response."""


class WebSocketDisconnectedError(CryptoAgentError):
    """WebSocket connection was lost."""


class InsufficientDataError(CryptoAgentError):
    """Not enough historical data for computation."""


class ModelNotTrainedError(CryptoAgentError):
    """ML model has not been trained yet."""


class ModelLoadError(CryptoAgentError):
    """Failed to load trained model artifact."""


class FeatureComputationError(CryptoAgentError):
    """Error during feature engineering pipeline."""


class NewsFetchError(CryptoAgentError):
    """Failed to fetch or parse news feed."""


class BacktestError(CryptoAgentError):
    """Error during backtesting."""
