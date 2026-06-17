from datetime import datetime, timezone
import unittest

from crypto_agent.indicators import bollinger_bands, calculate_indicators, ema_series, rsi
from crypto_agent.market_data import Candle


def candle(close: float) -> Candle:
    return Candle(
        open_time=datetime.now(timezone.utc),
        open=close - 1,
        high=close + 2,
        low=close - 2,
        close=close,
        volume=100,
        close_time=datetime.now(timezone.utc),
    )


class IndicatorTests(unittest.TestCase):
    def test_ema_series_preserves_length(self) -> None:
        values = [1, 2, 3, 4, 5]
        self.assertEqual(len(ema_series(values, 3)), len(values))

    def test_rsi_bounds(self) -> None:
        values = [100 + index for index in range(30)]
        self.assertEqual(rsi(values), 100.0)

    def test_bollinger_band_order(self) -> None:
        middle, upper, lower = bollinger_bands([float(index) for index in range(1, 31)])
        self.assertLess(lower, middle)
        self.assertGreater(upper, middle)

    def test_calculate_indicators(self) -> None:
        candles = [candle(100 + index * 0.5) for index in range(80)]
        snapshot = calculate_indicators(candles)
        self.assertGreater(snapshot.ema_20, snapshot.ema_50)


if __name__ == "__main__":
    unittest.main()
