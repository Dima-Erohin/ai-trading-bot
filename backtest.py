import sys
import json
import math
import time
import zlib
import logging
import argparse
import importlib
from itertools import product
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import config

try:
    from utils import sanitize_for_json
except ImportError:
    def sanitize_for_json(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): sanitize_for_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [sanitize_for_json(v) for v in obj]
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, (float, np.floating)):
            val = float(obj)
            return val if math.isfinite(val) else None
        if isinstance(obj, np.ndarray):
            return sanitize_for_json(obj.tolist())
        return obj


logger = logging.getLogger("WalkForwardBacktest")


def _try_import_optional(module_name: str) -> Optional[Any]:
    """Safely imports an optional project module at runtime."""
    try:
        return importlib.import_module(module_name)
    except Exception as exc:
        logger.debug("Optional module '%s' unavailable: %s", module_name, exc)
        return None


_DATA_PROVIDER_CLS = None
_DATA_PROVIDER_CHECKED = False


def _get_data_provider_cls() -> Optional[Any]:
    """Lazily imports DataProvider so CPU/synthetic mode runs without yfinance."""
    global _DATA_PROVIDER_CLS, _DATA_PROVIDER_CHECKED
    if not _DATA_PROVIDER_CHECKED:
        _DATA_PROVIDER_CHECKED = True
        mod = _try_import_optional("data_provider")
        if mod is not None and hasattr(mod, "DataProvider"):
            _DATA_PROVIDER_CLS = mod.DataProvider
    return _DATA_PROVIDER_CLS


# ---------------------------------------------------------------------------
# Forex Domain Helpers (interoperable with DataProvider & market_regime)
# ---------------------------------------------------------------------------

FALLBACK_SPREAD_PIPS: Dict[str, float] = {
    "EURUSD=X": 0.8,
    "GBPUSD=X": 1.1,
    "USDJPY=X": 0.9,
    "USDCHF=X": 1.2,
    "AUDUSD=X": 1.0,
    "USDCAD=X": 1.3,
    "NZDUSD=X": 1.4,
    "EURGBP=X": 1.2,
    "EURJPY=X": 1.4,
    "GBPJPY=X": 2.2,
    "AUDJPY=X": 1.8,
    "EURAUD=X": 2.2,
    "EURCAD=X": 2.2,
    "EURCHF=X": 1.6,
    "CADJPY=X": 2.0,
    "CHFJPY=X": 2.4,
}

SYNTHETIC_DEFAULT_PAIRS: List[str] = [
    "EURUSD=X",
    "GBPUSD=X",
    "USDJPY=X",
    "USDCHF=X",
    "AUDUSD=X",
    "USDCAD=X",
    "EURJPY=X",
    "GBPJPY=X",
]

BASE_PRICES: Dict[str, float] = {
    "EURUSD=X": 1.0850,
    "GBPUSD=X": 1.2720,
    "USDJPY=X": 154.40,
    "USDCHF=X": 0.8840,
    "AUDUSD=X": 0.6590,
    "USDCAD=X": 1.3640,
    "NZDUSD=X": 0.6080,
    "EURGBP=X": 0.8530,
    "EURJPY=X": 167.50,
    "GBPJPY=X": 196.40,
    "AUDJPY=X": 101.70,
    "CADJPY=X": 113.20,
    "CHFJPY=X": 174.60,
}


def get_display_symbol(ticker: str) -> str:
    dp_cls = _get_data_provider_cls()
    if dp_cls is not None:
        return dp_cls.get_display_symbol(ticker)
    raw = ticker.replace("=X", "")
    return f"{raw[:3]}/{raw[3:]}" if len(raw) == 6 else raw


def get_pip_size(symbol: str) -> float:
    dp_cls = _get_data_provider_cls()
    if dp_cls is not None:
        return float(dp_cls.get_pip_size(symbol))
    return 0.01 if "JPY" in symbol.upper() else 0.0001


def get_price_decimals(symbol: str) -> int:
    dp_cls = _get_data_provider_cls()
    if dp_cls is not None:
        return int(dp_cls.get_price_decimals(symbol))
    return 3 if "JPY" in symbol.upper() else 5


def calc_pips(symbol: str, price_diff: float) -> float:
    dp_cls = _get_data_provider_cls()
    if dp_cls is not None:
        return float(dp_cls.calc_pips(symbol, price_diff))
    return round(float(price_diff) / get_pip_size(symbol), 1)


def is_forex_weekend_closed(ts: pd.Timestamp) -> bool:
    dp_cls = _get_data_provider_cls()
    if dp_cls is not None and hasattr(dp_cls, "_is_forex_weekend_closed"):
        return bool(dp_cls._is_forex_weekend_closed(ts))
    wd = ts.weekday()
    if wd == 5:
        return True
    if wd == 4 and ts.hour >= 22:
        return True
    if wd == 6 and ts.hour < 22:
        return True
    return False


def prepare_timestamps(df: pd.DataFrame, pred_len: int = 24, freq: str = "1h") -> Tuple[pd.Series, pd.Series]:
    dp_cls = _get_data_provider_cls()
    if dp_cls is not None:
        return dp_cls.prepare_timestamps(df, pred_len=pred_len, freq=freq)

    if df.empty or "timestamps" not in df.columns:
        raise ValueError("DataFrame is empty or missing 'timestamps' column")

    x_timestamp = pd.Series(pd.to_datetime(df["timestamps"], utc=True).dt.tz_localize(None)).reset_index(drop=True)
    last_time = x_timestamp.iloc[-1]
    tf_norm = str(freq).strip().lower()
    if tf_norm in ("5m", "5min"):
        delta = pd.Timedelta(minutes=5)
    elif tf_norm in ("15m", "15min"):
        delta = pd.Timedelta(minutes=15)
    elif tf_norm in ("30m", "30min"):
        delta = pd.Timedelta(minutes=30)
    elif tf_norm == "4h":
        delta = pd.Timedelta(hours=4)
    elif tf_norm == "1d":
        delta = pd.Timedelta(days=1)
    else:
        delta = pd.Timedelta(hours=1)

    y_dates: List[pd.Timestamp] = []
    cursor = last_time
    while len(y_dates) < pred_len:
        cursor = cursor + delta
        if not is_forex_weekend_closed(cursor):
            y_dates.append(cursor)

    return x_timestamp, pd.Series(y_dates).reset_index(drop=True)


def get_pair_spread_pips(ticker: str, override_spread: Optional[float] = None) -> float:
    """Uses `market_regime.get_spread_pips` when available, with clean fallback."""
    if override_spread is not None:
        return max(0.0, float(override_spread))
    mr_mod = _try_import_optional("market_regime")
    if mr_mod is not None and hasattr(mr_mod, "get_spread_pips"):
        try:
            return max(0.0, float(mr_mod.get_spread_pips(ticker)))
        except Exception:
            pass
    if ticker in FALLBACK_SPREAD_PIPS:
        return FALLBACK_SPREAD_PIPS[ticker]
    raw = ticker.replace("=X", "").upper()
    exotics = ("TRY", "ZAR", "MXN", "SEK", "NOK", "PLN", "CNH", "HKD", "SGD")
    return 20.0 if any(code in raw for code in exotics) else 2.0


_EWMA_WEIGHTS_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _ewma_weights(n: int, period: int) -> np.ndarray:
    key = (n, period)
    w = _EWMA_WEIGHTS_CACHE.get(key)
    if w is None:
        alpha = 1.0 / max(int(period), 1)
        one_minus_alpha = 1.0 - alpha
        exponents = np.arange(n - 1, -1, -1, dtype=np.float64)
        w = alpha * (one_minus_alpha ** exponents)
        w[0] = one_minus_alpha ** (n - 1)
        _EWMA_WEIGHTS_CACHE[key] = w
    return w


def compute_atr(df: pd.DataFrame, period: int = 24) -> float:
    """Fast exact EWMA ATR matching Screener._compute_atr_1h / Analyzer._compute_atr."""
    if df is None or df.empty:
        return 0.0
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    n = close.size
    if n == 0:
        return 0.0
    tr = high - low
    if n > 1:
        prev_c = close[:-1]
        tr[1:] = np.maximum(tr[1:], np.maximum(np.abs(high[1:] - prev_c), np.abs(low[1:] - prev_c)))
    ewma = float(np.dot(tr, _ewma_weights(n, period)))
    return ewma if math.isfinite(ewma) and ewma > 0 else 0.0


def compute_wilder_rsi(close: pd.Series, period: int = 14) -> float:
    """Fast exact Wilder EMA RSI(14) matching Analyzer._compute_wilder_rsi."""
    vals = close.to_numpy(dtype=np.float64)
    if vals.size < 2:
        return 50.0
    diffs = np.diff(vals)
    w = _ewma_weights(diffs.size, period)
    avg_gain = float(np.dot(np.maximum(diffs, 0.0), w))
    avg_loss = float(np.dot(np.maximum(-diffs, 0.0), w))
    if avg_gain == 0.0 and avg_loss == 0.0:
        return 50.0
    if avg_loss == 0.0:
        return 100.0
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return float(rsi) if math.isfinite(rsi) else 50.0


# ---------------------------------------------------------------------------
# Market Regime & Session Detection (runtime bridge + fallback)
# ---------------------------------------------------------------------------

def check_session_and_regime(df_1h: pd.DataFrame, ts_utc: pd.Timestamp, ticker: str = "") -> Dict[str, Any]:
    """
    Combines session check from `market_regime.py` (if present) and price-structure
    regime detection from `df_1h` (strictly historical).
    """
    mr_mod = _try_import_optional("market_regime")
    session = "UNKNOWN"
    tradable = True
    session_reason = ""

    if mr_mod is not None:
        try:
            dt_utc = ts_utc.to_pydatetime().replace(tzinfo=timezone.utc)
            if hasattr(mr_mod, "is_tradable_session"):
                tradable, session, session_reason = mr_mod.is_tradable_session(
                    dt_utc,
                    block_weekend=bool(getattr(config, "BLOCK_WEEKEND", True)),
                    block_rollover=bool(getattr(config, "BLOCK_ROLLOVER", True)),
                )
            elif hasattr(mr_mod, "get_market_session"):
                session = str(mr_mod.get_market_session(dt_utc))
        except Exception as exc:
            logger.debug("market_regime session check fallback for %s: %s", ticker, exc)

    if session == "UNKNOWN":
        hour = int(ts_utc.hour)
        if is_forex_weekend_closed(ts_utc):
            session = "WEEKEND"
            tradable = not bool(getattr(config, "BLOCK_WEEKEND", True))
        elif 21 <= hour < 23:
            session = "ROLLOVER"
            tradable = not bool(getattr(config, "BLOCK_ROLLOVER", True))
        elif hour >= 23 or hour < 7:
            session = "ASIAN"
        elif 7 <= hour < 12:
            session = "LONDON"
        elif 12 <= hour < 16:
            session = "OVERLAP"
        else:
            session = "NEW_YORK"

    # Price-structure regime classification
    if len(df_1h) < 30:
        regime = "UNKNOWN"
        efficiency_ratio = 0.0
        vol_ratio = 1.0
    else:
        closes = df_1h["close"].to_numpy(dtype=np.float64)
        recent_24 = closes[-25:]
        net_move = abs(recent_24[-1] - recent_24[0])
        total_path = float(np.sum(np.abs(np.diff(recent_24))))
        efficiency_ratio = net_move / max(total_path, 1e-12)
        atr_short = compute_atr(df_1h.tail(24), period=14)
        atr_long = compute_atr(df_1h.tail(200), period=48)
        vol_ratio = atr_short / max(atr_long, 1e-12) if atr_long > 0 else 1.0

        if vol_ratio >= 1.45 and efficiency_ratio < 0.25:
            regime = "VOLATILE_CHOP"
        elif efficiency_ratio >= 0.30:
            regime = "TRENDING"
        else:
            regime = "MEAN_REVERTING"

    return {
        "regime": regime,
        "session": session,
        "tradable_session": bool(tradable),
        "session_reason": session_reason,
        "efficiency_ratio": round(float(efficiency_ratio), 3),
        "vol_ratio": round(float(vol_ratio), 3),
    }


# ---------------------------------------------------------------------------
# Synthetic Multi-Pair OHLCV Generator & Causal Mock Forecaster
# ---------------------------------------------------------------------------

def _generate_trading_timestamps_5m(start_ts: pd.Timestamp, total_1h_bars: int) -> pd.DatetimeIndex:
    """Generates contiguous 5m Forex timestamps aligned to clean UTC hours (skipping weekends)."""
    total_5m = total_1h_bars * 12
    stamps: List[pd.Timestamp] = []
    cursor = start_ts.floor("h")
    offsets = [pd.Timedelta(minutes=5 * m) for m in range(12)]
    while len(stamps) < total_5m:
        if not is_forex_weekend_closed(cursor):
            for off in offsets:
                stamps.append(cursor + off)
        cursor = cursor + pd.Timedelta(hours=1)
    return pd.DatetimeIndex(stamps)


def generate_synthetic_forex_data(
    pairs: Sequence[str],
    total_1h_bars: int = 640,
    seed: int = 42,
    start_date: str = "2026-01-05 00:00:00",
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """
    Generates realistic coupled 5m + 1h OHLCV histories across multiple Forex pairs.
    Markets cycle through Trending, Mean-Reverting, and Noisy Chop regimes on 5m,
    and 1h candles are resampled directly from the 5m candles for micro-macro integrity.
    """
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start_date)
    ts_5m = _generate_trading_timestamps_5m(start_ts, total_1h_bars)
    n_5m = len(ts_5m)
    ts_5m_np = ts_5m.to_numpy()

    data_1h: Dict[str, pd.DataFrame] = {}
    data_5m: Dict[str, pd.DataFrame] = {}

    for pair_idx, ticker in enumerate(pairs):
        init_price = BASE_PRICES.get(ticker, 1.1500 if "JPY" not in ticker else 145.00)
        decimals = get_price_decimals(ticker)

        drifts = np.zeros(n_5m, dtype=np.float64)
        vols = np.zeros(n_5m, dtype=np.float64)
        mr_strengths = np.zeros(n_5m, dtype=np.float64)
        base_5m_vol = 0.00022 if "JPY" not in ticker else 0.00025

        cursor = 0
        regime_cycle = ["TREND_UP", "MEAN_REVERT", "TREND_DOWN", "NOISY_CHOP"]
        block_idx = pair_idx % len(regime_cycle)
        while cursor < n_5m:
            block_hours = int(rng.integers(14, 44))
            block_len = min(block_hours * 12, n_5m - cursor)
            reg = regime_cycle[block_idx % len(regime_cycle)]
            if rng.random() < 0.25:
                reg = str(rng.choice(regime_cycle))

            if reg == "TREND_UP":
                drifts[cursor:cursor + block_len] = rng.uniform(0.000018, 0.000040)
                vols[cursor:cursor + block_len] = base_5m_vol * rng.uniform(0.85, 1.15)
                mr_strengths[cursor:cursor + block_len] = 0.002
            elif reg == "TREND_DOWN":
                drifts[cursor:cursor + block_len] = -rng.uniform(0.000018, 0.000040)
                vols[cursor:cursor + block_len] = base_5m_vol * rng.uniform(0.85, 1.15)
                mr_strengths[cursor:cursor + block_len] = 0.002
            elif reg == "MEAN_REVERT":
                drifts[cursor:cursor + block_len] = 0.0
                vols[cursor:cursor + block_len] = base_5m_vol * rng.uniform(0.80, 1.10)
                mr_strengths[cursor:cursor + block_len] = 0.025
            else:
                drifts[cursor:cursor + block_len] = 0.0
                vols[cursor:cursor + block_len] = base_5m_vol * rng.uniform(1.45, 2.20)
                mr_strengths[cursor:cursor + block_len] = 0.008

            cursor += block_len
            block_idx += 1

        log_prices = np.empty(n_5m + 1, dtype=np.float64)
        log_prices[0] = math.log(init_price)
        anchor = log_prices[0]
        eps = rng.normal(0.0, 1.0, size=n_5m)
        wick_up_noise = np.abs(rng.normal(0.0, 0.55, size=n_5m))
        wick_dn_noise = np.abs(rng.normal(0.0, 0.55, size=n_5m))

        for i in range(n_5m):
            anchor = 0.992 * anchor + 0.008 * log_prices[i]
            ret = drifts[i] - mr_strengths[i] * (log_prices[i] - anchor) + vols[i] * eps[i]
            log_prices[i + 1] = log_prices[i] + ret

        opens = np.exp(log_prices[:-1])
        closes = np.exp(log_prices[1:])
        bar_max = np.maximum(opens, closes)
        bar_min = np.minimum(opens, closes)
        highs = bar_max * (1.0 + vols * wick_up_noise)
        lows = bar_min * (1.0 - vols * wick_dn_noise)

        df_5m = pd.DataFrame({
            "open": np.round(opens, decimals),
            "high": np.round(highs, decimals),
            "low": np.round(lows, decimals),
            "close": np.round(closes, decimals),
            "volume": np.zeros(n_5m, dtype=np.float64),
            "amount": np.zeros(n_5m, dtype=np.float64),
            "timestamps": ts_5m_np,
        })
        df_5m["high"] = np.maximum(df_5m["high"], df_5m[["open", "close"]].max(axis=1))
        df_5m["low"] = np.minimum(df_5m["low"], df_5m[["open", "close"]].min(axis=1))

        n_1h = n_5m // 12
        o_1h = df_5m["open"].to_numpy().reshape(n_1h, 12)[:, 0]
        h_1h = df_5m["high"].to_numpy().reshape(n_1h, 12).max(axis=1)
        l_1h = df_5m["low"].to_numpy().reshape(n_1h, 12).min(axis=1)
        c_1h = df_5m["close"].to_numpy().reshape(n_1h, 12)[:, -1]
        ts_1h = ts_5m_np.reshape(n_1h, 12)[:, 0]

        df_1h = pd.DataFrame({
            "open": o_1h,
            "high": h_1h,
            "low": l_1h,
            "close": c_1h,
            "volume": np.zeros(n_1h, dtype=np.float64),
            "amount": np.zeros(n_1h, dtype=np.float64),
            "timestamps": ts_1h,
        })

        data_5m[ticker] = df_5m
        data_1h[ticker] = df_1h

    return data_1h, data_5m


class SyntheticForecaster:
    """
    Fast, strictly causal mock forecaster mimicking Kronos-small and Kronos-base
    multi-sample forecasts on CPU with configurable skill and noise.
    Uses ONLY historical `df_1h` and `df_5m` up to the decision point (zero look-ahead).
    """

    def __init__(
        self,
        skill: float = 0.72,
        noise: float = 0.30,
        screener_samples: Optional[int] = None,
        analyzer_samples: Optional[int] = None,
        seed: int = 123,
    ):
        self.skill = float(np.clip(skill, 0.0, 1.0))
        self.noise = max(0.0, float(noise))
        self.screener_samples = int(screener_samples or getattr(config, "SCREENER_SAMPLE_COUNT", 3))
        self.analyzer_samples = int(analyzer_samples or getattr(config, "ANALYZER_SAMPLE_COUNT", 5))
        self.base_seed = int(seed)

    def _causal_1h_drift_and_vol(self, df_1h: pd.DataFrame, model_variant: str) -> Tuple[float, float, float, float]:
        closes = df_1h["close"].to_numpy(dtype=np.float64)
        curr = float(closes[-1])
        atr_1h = compute_atr(df_1h, period=24)
        if atr_1h <= 0:
            atr_1h = curr * 0.001

        s_6 = (closes[-1] - closes[-7]) / max(closes[-7], 1e-12) if len(closes) >= 7 else 0.0
        s_12 = (closes[-1] - closes[-13]) / max(closes[-13], 1e-12) if len(closes) >= 13 else s_6
        s_24 = (closes[-1] - closes[-25]) / max(closes[-25], 1e-12) if len(closes) >= 25 else s_12
        s_48 = (closes[-1] - closes[-49]) / max(closes[-49], 1e-12) if len(closes) >= 49 else s_24

        recent_24 = closes[-25:] if len(closes) >= 25 else closes
        eff_24 = abs(recent_24[-1] - recent_24[0]) / max(float(np.sum(np.abs(np.diff(recent_24)))), 1e-12)

        if model_variant == "small":
            raw_hourly_drift = 0.45 * (s_6 / 6.0) + 0.35 * (s_12 / 12.0) + 0.20 * (s_24 / 24.0)
        else:
            raw_hourly_drift = 0.25 * (s_6 / 6.0) + 0.35 * (s_12 / 12.0) + 0.25 * (s_24 / 24.0) + 0.15 * (s_48 / 48.0)

        # Realistic Forex 24h drift scaling (0.10% - 0.80% typical 24h target)
        regime_gain = 0.40 + 0.65 * eff_24
        hourly_drift = raw_hourly_drift * regime_gain * (0.30 + 0.70 * self.skill)
        max_hourly_ret = 0.42 * (atr_1h / max(curr, 1e-12))
        hourly_drift = float(np.clip(hourly_drift, -max_hourly_ret, max_hourly_ret))
        step_vol = (atr_1h / max(curr, 1e-12)) * (0.25 + 0.75 * self.noise)
        return curr * hourly_drift, atr_1h, step_vol, eff_24

    def forecast_1h_ensemble(
        self,
        ticker: str,
        df_1h: pd.DataFrame,
        pred_len: int = 24,
        model_variant: str = "base",
        min_return_pct: float = 0.15,
    ) -> Dict[str, Any]:
        """
        Generates `S` causal 24h sample paths in vectorized NumPy and aggregates them
        using the exact median/consensus/IQR logic of `ensemble.aggregate_sample_paths`.
        """
        curr = float(df_1h["close"].iloc[-1])
        drift_price, atr_1h, step_vol, eff_24 = self._causal_1h_drift_and_vol(df_1h, model_variant=model_variant)
        ts_last_raw = df_1h["timestamps"].to_numpy()[-1]
        seed_key = f"{self.base_seed}:{ticker}:{int(ts_last_raw.astype('int64'))}:{model_variant}".encode("utf-8")
        seed_val = (self.base_seed + zlib.crc32(seed_key)) & 0xFFFFFFFF
        rng = np.random.default_rng(seed_val)

        n_samples = self.screener_samples if model_variant == "small" else self.analyzer_samples
        y_idx = pd.RangeIndex(start=0, stop=pred_len)
        steps = np.arange(1, pred_len + 1, dtype=np.float64)

        # Choppy / low-efficiency regimes have wider dispersion and deeper initial counter-swing MAE
        chop_factor = 1.0 + max(0.0, 0.42 - eff_24) * 3.0
        dir_sign = 1.0 if drift_price >= 0 else -1.0
        early_dip_amp = rng.uniform(0.35, 3.80) * chop_factor * atr_1h
        dip_curve = -dir_sign * early_dip_amp * np.exp(-steps / 6.0) * np.sin(np.pi * np.minimum(steps / 10.0, 1.0))

        drift_jitters = rng.normal(0.0, step_vol * curr * 0.75 * chop_factor, size=(n_samples, 1))
        shocks = rng.normal(0.0, step_vol * curr * 0.90, size=(n_samples, pred_len))
        dip_weights = rng.uniform(0.65, 1.35, size=(n_samples, 1))

        # Slight concave deceleration over 24h keeps targets in realistic Forex range
        effective_steps = steps * (1.0 - 0.012 * (steps - 1.0))
        close_paths = np.maximum(
            curr + (drift_price + drift_jitters) * effective_steps[None, :] + np.cumsum(shocks, axis=1) * 0.40 + dip_weights * dip_curve[None, :],
            1e-6,
        )
        wick = 0.35 * atr_1h * chop_factor
        high_paths = close_paths + wick * np.abs(rng.normal(0.6, 0.35, size=(n_samples, pred_len)))
        low_paths = np.maximum(close_paths - wick * np.abs(rng.normal(0.6, 0.35, size=(n_samples, pred_len))), 1e-6)
        open_paths = np.concatenate([np.full((n_samples, 1), curr), close_paths[:, :-1]], axis=1)
        high_paths = np.maximum(high_paths, np.maximum(open_paths, close_paths))
        low_paths = np.minimum(low_paths, np.minimum(open_paths, close_paths))

        zeros = np.zeros(pred_len, dtype=np.float64)
        median_df = pd.DataFrame({
            "open": np.median(open_paths, axis=0),
            "high": np.median(high_paths, axis=0),
            "low": np.median(low_paths, axis=0),
            "close": np.median(close_paths, axis=0),
            "volume": zeros,
            "amount": zeros,
        }, index=y_idx)

        med_ret = (float(median_df["close"].iloc[-1]) - curr) / curr * 100.0
        final_closes = close_paths[:, -1]
        if med_ret >= min_return_pct:
            median_direction = "LONG"
            consensus = float(np.mean(final_closes > curr))
        elif med_ret <= -min_return_pct:
            median_direction = "SHORT"
            consensus = float(np.mean(final_closes < curr))
        else:
            median_direction = "NEUTRAL"
            consensus = 0.0

        p25 = np.percentile(close_paths, 25, axis=0)
        p75 = np.percentile(close_paths, 75, axis=0)
        iqr_atr_ratio = float(np.median(p75 - p25) / max(atr_1h * math.sqrt(pred_len), 1e-12))

        traj = evaluate_trajectory_metrics(curr, median_df, atr_1h, median_direction)
        return {
            "pred_df": median_df,
            "direction": median_direction,
            "consensus": round(consensus, 3),
            "iqr_atr_ratio": round(iqr_atr_ratio, 3),
            "atr_1h": atr_1h,
            "trajectory": traj,
        }

    def forecast_5m(self, ticker: str, df_5m: pd.DataFrame, macro_direction: str, pred_len: int = 24) -> pd.DataFrame:
        """Generates causal 5m micro trajectory from df_5m[:t]."""
        closes = df_5m["close"].to_numpy(dtype=np.float64)
        curr = float(closes[-1])
        atr_5m = compute_atr(df_5m, period=24)
        if atr_5m <= 0:
            atr_5m = curr * 0.0002

        short_slope = (closes[-1] - closes[-7]) / 6.0 if len(closes) >= 7 else 0.0
        med_slope = (closes[-1] - closes[-19]) / 18.0 if len(closes) >= 19 else short_slope
        rsi = compute_wilder_rsi(df_5m["close"], period=14)

        ts_last_raw = df_5m["timestamps"].to_numpy()[-1]
        seed_key = f"{self.base_seed}:{ticker}:{int(ts_last_raw.astype('int64'))}:5m".encode("utf-8")
        seed_val = (self.base_seed + 9991 + zlib.crc32(seed_key)) & 0xFFFFFFFF
        rng = np.random.default_rng(seed_val)

        pullback_bonus = 0.0
        if macro_direction == "LONG" and rsi < 45.0:
            pullback_bonus = 0.12 * atr_5m
        elif macro_direction == "SHORT" and rsi > 55.0:
            pullback_bonus = -0.12 * atr_5m

        micro_step = 0.45 * short_slope + 0.35 * med_slope + pullback_bonus + rng.normal(0.0, 0.08 * self.noise * atr_5m)
        steps = np.arange(1, pred_len + 1, dtype=np.float64)
        noise_walk = np.cumsum(rng.normal(0.0, 0.20 * atr_5m * (0.5 + self.noise), size=pred_len))
        pred_close = np.maximum(curr + micro_step * steps + noise_walk, 1e-6)
        pred_open = np.concatenate(([curr], pred_close[:-1]))
        pred_high = np.maximum(pred_open, pred_close) + 0.18 * atr_5m
        pred_low = np.maximum(np.minimum(pred_open, pred_close) - 0.18 * atr_5m, 1e-6)

        y_idx = pd.RangeIndex(start=0, stop=pred_len)
        zeros = np.zeros(pred_len, dtype=np.float64)
        return pd.DataFrame({
            "open": pred_open,
            "high": pred_high,
            "low": pred_low,
            "close": pred_close,
            "volume": zeros,
            "amount": zeros,
        }, index=y_idx)


# ---------------------------------------------------------------------------
# Pure Trajectory & Signal Evaluation (Bridges metrics.py with clean fallback)
# ---------------------------------------------------------------------------

def evaluate_trajectory_metrics(
    current_price: float,
    pred_df: pd.DataFrame,
    atr: float,
    direction: str,
) -> Dict[str, Any]:
    """Delegates to `metrics.evaluate_trajectory_metrics` when available, with exact fallback."""
    metrics_mod = _try_import_optional("metrics")
    if metrics_mod is not None and hasattr(metrics_mod, "evaluate_trajectory_metrics"):
        try:
            return metrics_mod.evaluate_trajectory_metrics(current_price, pred_df, atr, direction)
        except Exception:
            pass

    pred_close = pred_df["close"].to_numpy(dtype=np.float64)
    pred_high = pred_df["high"].to_numpy(dtype=np.float64) if "high" in pred_df.columns else pred_close
    pred_low = pred_df["low"].to_numpy(dtype=np.float64) if "low" in pred_df.columns else pred_close
    n_steps = int(pred_close.size)
    if n_steps == 0 or current_price <= 0:
        return {
            "valid": False, "trend_r2": 0.0, "mae_price": 0.0, "mfe_price": 0.0,
            "horizon_vol": 0.0, "mae_atr_ratio": 0.0, "mfe_atr_ratio": 0.0,
            "mfe_mae_ratio": 0.0, "expected_atr_move": 0.0, "forecast_sharpe": 0.0,
        }

    anchored = np.concatenate(([current_price], pred_close))
    x_axis = np.arange(anchored.size, dtype=np.float64)
    ss_tot = float(np.sum((anchored - np.mean(anchored)) ** 2))
    if ss_tot <= 1e-12:
        r2 = 0.0
    else:
        slope, intercept = np.polyfit(x_axis, anchored, 1)
        ss_res = float(np.sum((anchored - (slope * x_axis + intercept)) ** 2))
        r2 = float(max(0.0, min(1.0, 1.0 - (ss_res / ss_tot))))

    dir_norm = str(direction or "NEUTRAL").upper()
    if dir_norm == "LONG":
        mae_price = max(0.0, current_price - float(np.min(pred_low)))
        mfe_price = max(0.0, float(np.max(pred_high)) - current_price)
        sign = 1.0
    elif dir_norm == "SHORT":
        mae_price = max(0.0, float(np.max(pred_high)) - current_price)
        mfe_price = max(0.0, current_price - float(np.min(pred_low)))
        sign = -1.0
    else:
        mae_price = 0.0
        mfe_price = 0.0
        sign = 0.0

    horizon_vol = max(max(atr, 0.0) * math.sqrt(n_steps), current_price * 1e-4)
    mae_atr_ratio = mae_price / horizon_vol
    mfe_atr_ratio = mfe_price / horizon_vol
    expected_atr_move = min(abs(float(pred_close[-1]) - current_price) / horizon_vol, 5.0)
    if sign == 0.0:
        sharpe = 0.0
    else:
        step_rets = sign * (np.diff(anchored) / anchored[:-1])
        sharpe = float(np.clip((np.mean(step_rets) / (np.std(step_rets) + 1e-8)) * math.sqrt(n_steps), -10.0, 10.0))

    return {
        "valid": True,
        "trend_r2": r2,
        "mae_price": mae_price,
        "mfe_price": mfe_price,
        "horizon_vol": horizon_vol,
        "mae_atr_ratio": mae_atr_ratio,
        "mfe_atr_ratio": mfe_atr_ratio,
        "mfe_mae_ratio": min(mfe_price / max(mae_price, 1e-12), 20.0) if mfe_price > 0 else 0.0,
        "expected_atr_move": expected_atr_move,
        "forecast_sharpe": sharpe,
    }


def evaluate_macro_trajectory(
    ticker: str,
    current_price: float,
    pred_df: pd.DataFrame,
    historical_df: pd.DataFrame,
    consensus: float = 1.0,
    iqr_atr_ratio: float = 0.0,
) -> Dict[str, Any]:
    """Mirrors Screener.evaluate_macro_trajectory and incorporates metrics.py scoring."""
    pred_close = pred_df["close"].to_numpy(dtype=np.float64)
    n_steps = len(pred_close)
    decimals = get_price_decimals(ticker)

    if n_steps == 0 or current_price <= 0 or not np.all(np.isfinite(pred_close)):
        return {
            "quality_score": 0.0,
            "ticker": ticker,
            "display_name": get_display_symbol(ticker),
            "direction": "NEUTRAL",
            "expected_return_pct": 0.0,
            "expected_pips": 0.0,
            "current_price": round(float(current_price), decimals),
            "pred_final_price": round(float(current_price), decimals),
            "pred_high": round(float(current_price), decimals),
            "pred_low": round(float(current_price), decimals),
            "max_up_pips": 0.0,
            "max_down_pips": 0.0,
            "trend_r2": 0.0,
            "expected_atr_move": 0.0,
            "mae_atr_ratio": 0.0,
        }

    final_price = float(pred_close[-1])
    price_diff = final_price - current_price
    expected_return_pct = float(price_diff / current_price * 100.0)
    expected_pips = calc_pips(ticker, price_diff)

    pred_high = float(np.max(pred_df["high"].values)) if "high" in pred_df.columns else float(np.max(pred_close))
    pred_low = float(np.min(pred_df["low"].values)) if "low" in pred_df.columns else float(np.min(pred_close))
    max_up_pips = calc_pips(ticker, pred_high - current_price)
    max_down_pips = calc_pips(ticker, pred_low - current_price)

    min_exp_ret = float(getattr(config, "MIN_EXPECTED_RETURN_PCT", 0.15))
    if expected_return_pct >= min_exp_ret:
        direction = "LONG"
    elif expected_return_pct <= -min_exp_ret:
        direction = "SHORT"
    else:
        direction = "NEUTRAL"

    atr_1h = compute_atr(historical_df, period=24)
    traj = evaluate_trajectory_metrics(current_price, pred_df, atr_1h, direction)
    r_squared = float(traj["trend_r2"])
    expected_atr_move = float(traj["expected_atr_move"])
    mae_atr_ratio = float(traj["mae_atr_ratio"])
    forecast_sharpe = float(traj["forecast_sharpe"])

    metrics_mod = _try_import_optional("metrics")
    if metrics_mod is not None and hasattr(metrics_mod, "compute_quality_score"):
        horizon_vol = max(atr_1h * math.sqrt(max(len(pred_close), 1)), current_price * 1e-4)
        spread_cost_atr = (get_pair_spread_pips(ticker) * get_pip_size(ticker)) / horizon_vol
        quality_score = float(metrics_mod.compute_quality_score(
            expected_atr_move=expected_atr_move,
            trend_r2=r_squared,
            forecast_sharpe=forecast_sharpe,
            mae_atr_ratio=mae_atr_ratio,
            directional_consensus=consensus,
            iqr_atr_ratio=iqr_atr_ratio,
            spread_cost_atr=spread_cost_atr,
        ))
    else:
        quality_score = float(expected_atr_move * 12.0 + r_squared * 20.0)

    return {
        "quality_score": round(quality_score, 2),
        "ticker": ticker,
        "display_name": get_display_symbol(ticker),
        "direction": direction,
        "expected_return_pct": round(expected_return_pct, 2),
        "expected_pips": expected_pips,
        "current_price": round(float(current_price), decimals),
        "pred_final_price": round(final_price, decimals),
        "pred_high": round(pred_high, decimals),
        "pred_low": round(pred_low, decimals),
        "max_up_pips": max_up_pips,
        "max_down_pips": max_down_pips,
        "trend_r2": round(r_squared, 3),
        "expected_atr_move": round(expected_atr_move, 2),
        "mae_atr_ratio": round(mae_atr_ratio, 3),
        "forecast_sharpe": round(forecast_sharpe, 3),
    }


def calculate_micro_levels(
    ticker: str,
    current_price: float,
    direction: str,
    macro_tp_price: float,
    df_5m: pd.DataFrame,
    df_1h: pd.DataFrame,
) -> Dict[str, Any]:
    """Mirrors Analyzer.calculate_micro_levels identically."""
    decimals = get_price_decimals(ticker)
    atr_1h = compute_atr(df_1h, period=24)
    atr_5m = compute_atr(df_5m, period=24)
    if atr_5m <= 0:
        atr_5m = (atr_1h / math.sqrt(12.0)) if atr_1h > 0 else float(current_price * 0.0005)

    pip_size = get_pip_size(ticker)
    min_sl_dist = max(1.0 * atr_5m, 6.0 * pip_size)
    max_sl_dist = max(4.0 * atr_5m, 1.5 * atr_1h if atr_1h > 0 else 30.0 * pip_size)
    recent_bars = df_5m.tail(12)

    if direction == "LONG":
        take_profit = float(macro_tp_price)
        swing_low = float(recent_bars["low"].min())
        raw_sl = swing_low - 1.2 * atr_5m
        sl_dist = min(max(current_price - raw_sl, min_sl_dist), max_sl_dist)
        stop_loss = current_price - sl_dist
        pullback_entry = max(stop_loss + 0.35 * sl_dist, current_price - 0.5 * atr_5m)
        risk_price = max(current_price - stop_loss, 0.0)
        reward_price = take_profit - current_price
    elif direction == "SHORT":
        take_profit = float(macro_tp_price)
        swing_high = float(recent_bars["high"].max())
        raw_sl = swing_high + 1.2 * atr_5m
        sl_dist = min(max(raw_sl - current_price, min_sl_dist), max_sl_dist)
        stop_loss = current_price + sl_dist
        pullback_entry = min(stop_loss - 0.35 * sl_dist, current_price + 0.5 * atr_5m)
        risk_price = max(stop_loss - current_price, 0.0)
        reward_price = current_price - take_profit
    else:
        return {
            "entry_price": round(float(current_price), decimals),
            "take_profit": None,
            "stop_loss": None,
            "pullback_entry": None,
            "risk_pips": 0.0,
            "reward_pips": 0.0,
            "risk_reward_ratio": 0.0,
            "atr_5m_pips": calc_pips(ticker, atr_5m),
            "atr_5m": atr_5m,
            "atr_1h": atr_1h,
        }

    risk_pips = calc_pips(ticker, risk_price)
    reward_pips = calc_pips(ticker, max(reward_price, 0.0))
    rrr = round(reward_price / risk_price, 2) if (risk_price > 0 and reward_price > 0) else 0.0

    return {
        "entry_price": round(float(current_price), decimals),
        "take_profit": round(float(take_profit), decimals),
        "stop_loss": round(float(stop_loss), decimals),
        "pullback_entry": round(float(pullback_entry), decimals),
        "risk_pips": risk_pips,
        "reward_pips": reward_pips,
        "risk_reward_ratio": rrr,
        "atr_5m_pips": calc_pips(ticker, atr_5m),
        "atr_5m": atr_5m,
        "atr_1h": atr_1h,
    }


class SyntheticScreener:
    """Drop-in replacement for Screener using SyntheticForecaster."""

    def __init__(self, forecaster: SyntheticForecaster):
        self.forecaster = forecaster

    def screen_pairs(
        self,
        pairs_data_1h: Dict[str, pd.DataFrame],
        top_n: int = config.TOP_CANDIDATES_COUNT,
    ) -> List[Dict[str, Any]]:
        if not pairs_data_1h or top_n <= 0:
            return []

        min_exp_ret = float(getattr(config, "MIN_EXPECTED_RETURN_PCT", 0.15))
        candidates: List[Dict[str, Any]] = []
        for sym, df in pairs_data_1h.items():
            if len(df) < config.MACRO_LOOKBACK:
                continue
            df_win = df.iloc[-config.MACRO_LOOKBACK:]
            curr_price = float(df_win["close"].iloc[-1])
            ens = self.forecaster.forecast_1h_ensemble(
                ticker=sym,
                df_1h=df_win,
                pred_len=config.MACRO_PRED_LEN,
                model_variant="small",
                min_return_pct=min_exp_ret,
            )
            eval_res = evaluate_macro_trajectory(
                sym,
                curr_price,
                ens["pred_df"],
                df_win,
                consensus=ens["consensus"],
                iqr_atr_ratio=ens["iqr_atr_ratio"],
            )
            eval_res["pred_df_1h"] = ens["pred_df"]
            eval_res["small_consensus"] = ens["consensus"]
            eval_res["small_iqr_atr_ratio"] = ens["iqr_atr_ratio"]
            candidates.append(eval_res)

        directional = [c for c in candidates if c["direction"] != "NEUTRAL"]
        neutral = [c for c in candidates if c["direction"] == "NEUTRAL"]
        directional.sort(key=lambda x: x["quality_score"], reverse=True)
        neutral.sort(key=lambda x: x["quality_score"], reverse=True)
        return (directional + neutral)[:top_n]


class SyntheticAnalyzer:
    """Drop-in replacement for Analyzer using SyntheticForecaster + metrics.py."""

    def __init__(self, forecaster: SyntheticForecaster):
        self.forecaster = forecaster

    def analyze_candidates(
        self,
        top_candidates: List[Dict[str, Any]],
        pairs_data_1h: Dict[str, pd.DataFrame],
        pairs_data_5m: Dict[str, pd.DataFrame],
    ) -> List[Dict[str, Any]]:
        final_signals: List[Dict[str, Any]] = []
        min_exp_ret = float(getattr(config, "MIN_EXPECTED_RETURN_PCT", 0.15))
        min_macro_ret = float(getattr(config, "MIN_MACRO_RETURN_PCT", 0.20))
        min_rrr = float(getattr(config, "MIN_RISK_REWARD_RATIO", 2.0))
        min_conf = float(getattr(config, "MIN_CONFIDENCE_SCORE", 60.0))
        metrics_mod = _try_import_optional("metrics")

        for idx, candidate in enumerate(top_candidates, 1):
            ticker = candidate["ticker"]
            display_name = candidate["display_name"]
            decimals = get_price_decimals(ticker)
            df_1h = pairs_data_1h[ticker]
            df_5m = pairs_data_5m.get(ticker)
            if df_5m is None or len(df_5m) < config.MICRO_LOOKBACK:
                continue

            curr_price_1h = float(df_1h["close"].iloc[-1])
            curr_price_5m = float(df_5m["close"].iloc[-1])

            ens = self.forecaster.forecast_1h_ensemble(
                ticker=ticker,
                df_1h=df_1h,
                pred_len=config.MACRO_PRED_LEN,
                model_variant="base",
                min_return_pct=min_exp_ret,
            )
            pred_1h = ens["pred_df"]
            base_consensus = float(ens["consensus"])
            traj = ens["trajectory"]
            mae_atr_ratio = round(float(traj["mae_atr_ratio"]), 3)

            macro_final_price = float(pred_1h["close"].iloc[-1])
            macro_diff = macro_final_price - curr_price_1h
            macro_pips = calc_pips(ticker, macro_diff)
            macro_return_pct = float(macro_diff / curr_price_1h * 100.0)

            if macro_return_pct >= min_exp_ret:
                base_macro_direction = "LONG"
                macro_tp_price = macro_final_price
            elif macro_return_pct <= -min_exp_ret:
                base_macro_direction = "SHORT"
                macro_tp_price = macro_final_price
            else:
                base_macro_direction = "NEUTRAL"
                macro_tp_price = curr_price_5m

            small_direction = candidate["direction"]
            macro_models_agree = (base_macro_direction == small_direction and base_macro_direction != "NEUTRAL")

            pred_5m = self.forecaster.forecast_5m(
                ticker=ticker,
                df_5m=df_5m,
                macro_direction=base_macro_direction,
                pred_len=config.MICRO_PRED_LEN,
            )
            pred_5m_close = pred_5m["close"].to_numpy(dtype=np.float64)
            micro_final_price = float(pred_5m_close[-1])
            micro_pips = calc_pips(ticker, micro_final_price - curr_price_5m)
            rsi_5m = compute_wilder_rsi(df_5m["close"], period=14)

            consensus = round(base_consensus, 3)

            if not macro_models_agree:
                levels = calculate_micro_levels(ticker, curr_price_5m, "NEUTRAL", curr_price_5m, df_5m, df_1h)
                action = "NEUTRAL"
                reason = "Macro model divergence (Small vs Base 1h)"
                confidence = 20.0
            elif abs(macro_return_pct) < min_macro_ret:
                levels = calculate_micro_levels(ticker, curr_price_5m, "NEUTRAL", curr_price_5m, df_5m, df_1h)
                action = "NEUTRAL"
                reason = f"Low daily potential ({macro_return_pct:+.2f}%, min {min_macro_ret:.2f}%)"
                confidence = 30.0
            else:
                levels = calculate_micro_levels(
                    ticker=ticker,
                    current_price=curr_price_5m,
                    direction=base_macro_direction,
                    macro_tp_price=macro_tp_price,
                    df_5m=df_5m,
                    df_1h=df_1h,
                )
                atr_5m = levels["atr_5m"]
                spread_price = get_pair_spread_pips(ticker) * get_pip_size(ticker)

                if metrics_mod is not None and hasattr(metrics_mod, "analyze_micro_ohlc"):
                    micro_info = metrics_mod.analyze_micro_ohlc(
                        direction=base_macro_direction,
                        entry_price=curr_price_5m,
                        stop_loss=levels["stop_loss"],
                        take_profit=levels["take_profit"],
                        pred_5m_df=pred_5m,
                        atr_5m=atr_5m,
                        spread_price=spread_price,
                    )
                    micro_slope_atr = float(micro_info["micro_slope_atr"])
                    micro_aligned = bool(micro_info["micro_aligned"])
                    predicted_stop_hit = bool(micro_info["predicted_stop_hit"])
                    effective_rrr = float(micro_info["effective_rrr"])
                    if micro_info["pullback_entry"] is not None:
                        levels["pullback_entry"] = round(float(micro_info["pullback_entry"]), decimals)
                else:
                    micro_series = np.concatenate(([curr_price_5m], pred_5m_close))
                    x_micro = np.arange(len(micro_series), dtype=np.float64)
                    raw_slope = float(np.polyfit(x_micro, micro_series, 1)[0])
                    micro_slope_atr = raw_slope / max(atr_5m, 1e-12)
                    micro_aligned = (micro_slope_atr > 0.02) if base_macro_direction == "LONG" else (micro_slope_atr < -0.02)
                    predicted_stop_hit = False
                    effective_rrr = levels["risk_reward_ratio"]

                if levels["reward_pips"] <= 0:
                    action = "NEUTRAL"
                    reason = "Price already reached macro TP"
                    confidence = 25.0
                elif base_macro_direction == "LONG":
                    if rsi_5m > 75.0:
                        action = "WAIT_PULLBACK"
                        reason = f"5m overbought (RSI {rsi_5m:.1f}); wait pullback to {levels['pullback_entry']:.{decimals}f}"
                        confidence = 70.0
                    elif micro_aligned:
                        action = "LONG"
                        reason = f"Confirmed 1h uptrend (+{macro_pips}p) & 5m impulse"
                        confidence = 85.0
                    else:
                        action = "WAIT_PULLBACK"
                        reason = f"1h uptrend without 5m impulse; wait pullback to {levels['pullback_entry']:.{decimals}f}"
                        confidence = 70.0
                elif base_macro_direction == "SHORT":
                    if rsi_5m < 25.0:
                        action = "WAIT_PULLBACK"
                        reason = f"5m oversold (RSI {rsi_5m:.1f}); wait bounce to {levels['pullback_entry']:.{decimals}f}"
                        confidence = 70.0
                    elif micro_aligned:
                        action = "SHORT"
                        reason = f"Confirmed 1h downtrend ({macro_pips}p) & 5m impulse"
                        confidence = 85.0
                    else:
                        action = "WAIT_PULLBACK"
                        reason = f"1h downtrend without 5m impulse; wait bounce to {levels['pullback_entry']:.{decimals}f}"
                        confidence = 70.0
                else:
                    action = "NEUTRAL"
                    reason = "Sideways / flat"
                    confidence = 25.0

                if metrics_mod is not None and hasattr(metrics_mod, "compute_calibrated_confidence") and action in ("LONG", "SHORT", "WAIT_PULLBACK"):
                    small_ret = abs(float(candidate.get("expected_return_pct") or 0.0))
                    sb_ratio = min(small_ret, abs(macro_return_pct)) / max(max(small_ret, abs(macro_return_pct)), 1e-6)
                    confidence = float(metrics_mod.compute_calibrated_confidence(
                        directional_consensus=consensus,
                        trend_r2=float(traj["trend_r2"]),
                        forecast_sharpe=float(traj["forecast_sharpe"]),
                        mae_atr_ratio=mae_atr_ratio,
                        small_base_ratio=sb_ratio,
                        micro_aligned=micro_aligned,
                        predicted_stop_hit=predicted_stop_hit,
                        effective_rrr=effective_rrr,
                        min_rrr=min_rrr,
                    ))

                if action in ("LONG", "SHORT"):
                    if levels["risk_reward_ratio"] < min_rrr:
                        action = "NEUTRAL"
                        reason = f"Insufficient R:R (1:{levels['risk_reward_ratio']:.2f} < 1:{min_rrr:.1f})"
                        confidence = min(confidence, 40.0)
                    elif confidence < min_conf:
                        action = "NEUTRAL"
                        reason = f"Low confidence ({confidence:.1f}% < {min_conf:.0f}%)"

                if action == "NEUTRAL":
                    levels = calculate_micro_levels(ticker, curr_price_5m, "NEUTRAL", curr_price_5m, df_5m, df_1h)

            final_signals.append({
                "rank": idx,
                "ticker": ticker,
                "symbol": display_name,
                "action": action,
                "confidence_score": round(float(confidence), 1),
                "entry_price": levels["entry_price"],
                "take_profit": levels["take_profit"],
                "stop_loss": levels["stop_loss"],
                "pullback_entry": levels["pullback_entry"],
                "risk_pips": levels["risk_pips"],
                "reward_pips": levels["reward_pips"],
                "risk_reward_ratio": levels["risk_reward_ratio"],
                "macro_expected_pips": macro_pips,
                "macro_return_pct": round(float(macro_return_pct), 2),
                "micro_expected_pips": micro_pips,
                "rsi_5m": round(float(rsi_5m), 1),
                "consensus": consensus,
                "mae_atr_ratio": mae_atr_ratio,
                "iqr_atr_ratio": ens["iqr_atr_ratio"],
                "trend_r2": round(float(traj["trend_r2"]), 3),
                "reason": reason,
            })

        return final_signals


# ---------------------------------------------------------------------------
# Conservative Bar-by-Bar Trade Simulation
# ---------------------------------------------------------------------------

def simulate_trade(
    signal: Dict[str, Any],
    future_bars: pd.DataFrame,
    spread_pips: Optional[float] = None,
    slippage_pips: float = 0.3,
    horizon_bars: int = 24,
) -> Optional[Dict[str, Any]]:
    """
    Conservatively simulates a single trade bar-by-bar over `future_bars[:horizon_bars]`.
    - Applies spread + slippage penalty on entry.
    - Checks SL BEFORE TP on each bar (if both are touched in the same bar, SL wins).
    - Records exit_price, exit_reason (TP, SL, TIME_EXIT), pnl_pips, pnl_r, holding_bars.
    """
    action = str(signal.get("action", "NEUTRAL")).upper()
    if action not in ("LONG", "SHORT"):
        return None
    if future_bars is None or future_bars.empty or horizon_bars <= 0:
        return None

    ticker = str(signal.get("ticker", ""))
    raw_entry = signal.get("entry_price")
    take_profit = signal.get("take_profit")
    stop_loss = signal.get("stop_loss")
    if raw_entry is None or take_profit is None or stop_loss is None:
        return None

    raw_entry = float(raw_entry)
    take_profit = float(take_profit)
    stop_loss = float(stop_loss)
    if not (math.isfinite(raw_entry) and math.isfinite(take_profit) and math.isfinite(stop_loss)):
        return None

    pip_size = get_pip_size(ticker)
    decimals = get_price_decimals(ticker)
    used_spread_pips = get_pair_spread_pips(ticker, override_spread=spread_pips)
    used_slippage_pips = max(0.0, float(slippage_pips))
    entry_cost_price = (used_spread_pips + used_slippage_pips) * pip_size

    if action == "LONG":
        effective_entry = raw_entry + entry_cost_price
        if stop_loss >= raw_entry or take_profit <= raw_entry:
            return None
    else:
        effective_entry = raw_entry - entry_cost_price
        if stop_loss <= raw_entry or take_profit >= raw_entry:
            return None

    raw_risk_pips = abs(raw_entry - stop_loss) / pip_size
    effective_risk_pips = max(abs(effective_entry - stop_loss) / pip_size, 0.1)

    window = future_bars.iloc[:horizon_bars]
    opens = window["open"].to_numpy(dtype=np.float64)
    highs = window["high"].to_numpy(dtype=np.float64)
    lows = window["low"].to_numpy(dtype=np.float64)
    closes = window["close"].to_numpy(dtype=np.float64)
    has_ts = "timestamps" in window.columns
    timestamps = window["timestamps"].to_numpy() if has_ts else None

    exit_price = float(closes[-1])
    exit_reason = "TIME_EXIT"
    holding_bars = len(window)
    exit_time = str(timestamps[-1]) if timestamps is not None else None

    for i in range(len(window)):
        bar_open = float(opens[i])
        bar_high = float(highs[i])
        bar_low = float(lows[i])

        if action == "LONG":
            # Conservative: SL check strictly precedes TP check (and gap-past-SL fills at bar_open)
            if bar_open <= stop_loss:
                exit_price = bar_open
                exit_reason = "SL"
                holding_bars = i + 1
                exit_time = str(timestamps[i]) if timestamps is not None else None
                break
            if bar_low <= stop_loss:
                exit_price = stop_loss
                exit_reason = "SL"
                holding_bars = i + 1
                exit_time = str(timestamps[i]) if timestamps is not None else None
                break
            if bar_high >= take_profit:
                exit_price = take_profit
                exit_reason = "TP"
                holding_bars = i + 1
                exit_time = str(timestamps[i]) if timestamps is not None else None
                break
        else:
            if bar_open >= stop_loss:
                exit_price = bar_open
                exit_reason = "SL"
                holding_bars = i + 1
                exit_time = str(timestamps[i]) if timestamps is not None else None
                break
            if bar_high >= stop_loss:
                exit_price = stop_loss
                exit_reason = "SL"
                holding_bars = i + 1
                exit_time = str(timestamps[i]) if timestamps is not None else None
                break
            if bar_low <= take_profit:
                exit_price = take_profit
                exit_reason = "TP"
                holding_bars = i + 1
                exit_time = str(timestamps[i]) if timestamps is not None else None
                break

    price_pnl = (exit_price - effective_entry) if action == "LONG" else (effective_entry - exit_price)
    pnl_pips = round(price_pnl / pip_size, 2)
    pnl_r = round(pnl_pips / effective_risk_pips, 4)

    return {
        "ticker": ticker,
        "symbol": signal.get("symbol", get_display_symbol(ticker)),
        "action": action,
        "entry_time": signal.get("signal_time"),
        "exit_time": exit_time,
        "raw_entry_price": round(raw_entry, decimals),
        "entry_price": round(effective_entry, decimals),
        "take_profit": round(take_profit, decimals),
        "stop_loss": round(stop_loss, decimals),
        "exit_price": round(exit_price, decimals),
        "exit_reason": exit_reason,
        "spread_pips": round(used_spread_pips, 2),
        "slippage_pips": round(used_slippage_pips, 2),
        "signal_risk_pips": round(raw_risk_pips, 2),
        "risk_pips": round(effective_risk_pips, 2),
        "reward_pips": float(signal.get("reward_pips") or round(abs(take_profit - raw_entry) / pip_size, 2)),
        "risk_reward_ratio": float(signal.get("risk_reward_ratio") or 0.0),
        "macro_return_pct": float(signal.get("macro_return_pct") or 0.0),
        "consensus": float(signal.get("consensus") or 0.0),
        "mae_atr_ratio": float(signal.get("mae_atr_ratio") or 0.0),
        "confidence_score": float(signal.get("confidence_score") or 0.0),
        "regime": signal.get("regime", "UNKNOWN"),
        "session": signal.get("session", "UNKNOWN"),
        "pnl_pips": pnl_pips,
        "pnl_r": pnl_r,
        "holding_bars": int(holding_bars),
    }


# ---------------------------------------------------------------------------
# Comprehensive Backtest Metrics
# ---------------------------------------------------------------------------

def compute_backtest_metrics(trades: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Computes comprehensive backtest performance metrics across simulated trades.
    Interoperates cleanly with sibling `metrics.py` if present at runtime while
    guaranteeing full self-contained output.
    """
    total_trades = len(trades)
    exit_breakdown = {"TP": 0, "SL": 0, "TIME_EXIT": 0}

    if total_trades == 0:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "breakevens": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_r": 0.0,
            "expectancy_pips": 0.0,
            "total_r": 0.0,
            "total_pips": 0.0,
            "max_drawdown_r": 0.0,
            "sharpe_ratio": 0.0,
            "avg_holding_bars": 0.0,
            "exit_breakdown": exit_breakdown,
        }

    r_vals = np.array([float(t["pnl_r"]) for t in trades], dtype=np.float64)
    pip_vals = np.array([float(t["pnl_pips"]) for t in trades], dtype=np.float64)
    hold_vals = np.array([int(t.get("holding_bars", 0)) for t in trades], dtype=np.float64)

    for t in trades:
        reason = str(t.get("exit_reason", "TIME_EXIT"))
        exit_breakdown[reason] = exit_breakdown.get(reason, 0) + 1

    wins = int(np.sum(r_vals > 0.0))
    losses = int(np.sum(r_vals < 0.0))
    breakevens = int(total_trades - wins - losses)
    win_rate_pct = round((wins / total_trades) * 100.0, 2)

    gross_profit_r = float(np.sum(r_vals[r_vals > 0.0]))
    gross_loss_r = abs(float(np.sum(r_vals[r_vals < 0.0])))
    if gross_loss_r > 1e-12:
        profit_factor = round(gross_profit_r / gross_loss_r, 4)
    elif gross_profit_r > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    total_r = round(float(np.sum(r_vals)), 4)
    total_pips = round(float(np.sum(pip_vals)), 2)
    expectancy_r = round(float(np.mean(r_vals)), 4)
    expectancy_pips = round(float(np.mean(pip_vals)), 2)

    equity_curve = np.concatenate(([0.0], np.cumsum(r_vals)))
    running_peak = np.maximum.accumulate(equity_curve)
    max_drawdown_r = round(float(np.max(running_peak - equity_curve)), 4)

    sharpe_ratio = 0.0
    day_keys = [t.get("entry_day") for t in trades if t.get("entry_day") is not None]
    if len(day_keys) == total_trades:
        min_d, max_d = int(min(day_keys)), int(max(day_keys))
        if max_d > min_d:
            # Полный календарь рабочих дней (Пн–Пт), включая дни без сделок (0.0R), без завышения Sharpe!
            start_ts = pd.Timestamp("1970-01-01") + pd.Timedelta(days=min_d)
            end_ts = pd.Timestamp("1970-01-01") + pd.Timedelta(days=max_d)
            bcal = pd.bdate_range(start=start_ts, end=end_ts)
            ts_index = [pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(d)) for d in day_keys]
            daily_series = pd.Series(r_vals, index=ts_index).groupby(level=0).sum().reindex(bcal, fill_value=0.0)
            if len(daily_series) >= 2:
                daily_std = float(daily_series.std(ddof=1))
                if daily_std > 1e-12:
                    sharpe_ratio = round(float(daily_series.mean() / daily_std * math.sqrt(252.0)), 4)
    else:
        entry_times = [t.get("entry_time") for t in trades if t.get("entry_time")]
        if len(entry_times) == total_trades:
            try:
                dts = pd.to_datetime(entry_times)
                bcal = pd.bdate_range(start=dts.min().normalize(), end=dts.max().normalize())
                daily_series = pd.Series(r_vals, index=dts.normalize()).groupby(level=0).sum().reindex(bcal, fill_value=0.0)
                if len(daily_series) >= 2:
                    daily_std = float(daily_series.std(ddof=1))
                    if daily_std > 1e-12:
                        sharpe_ratio = round(float(daily_series.mean() / daily_std * math.sqrt(252.0)), 4)
            except Exception:
                sharpe_ratio = 0.0

    if sharpe_ratio == 0.0 and total_trades >= 2:
        trade_std = float(np.std(r_vals, ddof=1))
        if trade_std > 1e-12:
            sharpe_ratio = round(float(np.mean(r_vals) / trade_std * math.sqrt(min(252, total_trades))), 4)

    result: Dict[str, Any] = {
        "total_trades": total_trades,
        "wins": wins,
        "losses": losses,
        "breakevens": breakevens,
        "win_rate_pct": win_rate_pct,
        "profit_factor": profit_factor,
        "expectancy_r": expectancy_r,
        "expectancy_pips": expectancy_pips,
        "total_r": total_r,
        "total_pips": total_pips,
        "max_drawdown_r": max_drawdown_r,
        "sharpe_ratio": sharpe_ratio,
        "avg_holding_bars": round(float(np.mean(hold_vals)), 2),
        "exit_breakdown": exit_breakdown,
    }

    metrics_mod = _try_import_optional("metrics")
    if metrics_mod is not None:
        try:
            extra_fn = getattr(metrics_mod, "compute_extra_backtest_metrics", None)
            if callable(extra_fn):
                extra = extra_fn(trades)
                if isinstance(extra, dict):
                    for k, v in extra.items():
                        if k not in result:
                            result[k] = v
        except Exception as exc:
            logger.debug("Optional metrics.py enrichment skipped: %s", exc)

    return result


# ---------------------------------------------------------------------------
# Walk-Forward Backtest & Hyperparameter Calibration Engine
# ---------------------------------------------------------------------------

class WalkForwardBacktester:
    """
    Walk-Forward Backtest & Hyperparameter Calibration engine for the Kronos
    1h -> 5m Forex trading cascade.
    """

    def __init__(
        self,
        pairs: Optional[Sequence[str]] = None,
        top_n: int = 3,
        horizon_bars: int = 24,
        step_bars: int = 1,
        spread_pips: Optional[float] = None,
        slippage_pips: float = 0.3,
        sim_timeframe: str = "5m",
        allow_overlapping: bool = False,
        respect_session_filter: bool = True,
        screener: Optional[Any] = None,
        analyzer: Optional[Any] = None,
        data_provider: Optional[Any] = None,
        device: Optional[str] = None,
    ):
        self.pairs = list(pairs) if pairs is not None else list(config.FOREX_PAIRS[:config.NUM_PAIRS_SCAN])
        self.top_n = max(1, int(top_n))
        self.horizon_bars = max(1, int(horizon_bars))
        self.step_bars = max(1, int(step_bars))
        self.spread_pips = spread_pips
        self.slippage_pips = max(0.0, float(slippage_pips))
        self.sim_timeframe = sim_timeframe if sim_timeframe in ("5m", "1h") else "5m"
        self.allow_overlapping = bool(allow_overlapping)
        self.respect_session_filter = bool(respect_session_filter)
        self.device = device
        self.screener = screener
        self.analyzer = analyzer
        self.data_provider = data_provider

    @staticmethod
    def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out.columns = [str(c).lower() for c in out.columns]
        if "timestamps" not in out.columns:
            for alt in ("timestamp", "datetime", "date", "time"):
                if alt in out.columns:
                    out["timestamps"] = out[alt]
                    break
            else:
                out["timestamps"] = out.index

        required = ["open", "high", "low", "close"]
        if not all(col in out.columns for col in required):
            raise ValueError(f"OHLCV DataFrame missing required columns: {required}")

        out["timestamps"] = pd.to_datetime(out["timestamps"], utc=True).dt.tz_localize(None)
        out = out.sort_values("timestamps").drop_duplicates(subset=["timestamps"]).reset_index(drop=True)
        out.replace([np.inf, -np.inf], np.nan, inplace=True)
        out.dropna(subset=required, inplace=True)
        out = out[(out[required] > 0).all(axis=1)].reset_index(drop=True)
        if "volume" not in out.columns:
            out["volume"] = 0.0
        if "amount" not in out.columns:
            out["amount"] = 0.0
        feature_cols = ["open", "high", "low", "close", "volume", "amount"]
        out[feature_cols] = out[feature_cols].astype(np.float64)
        return out

    @classmethod
    def load_cached_data(
        cls,
        cache_dir: Path,
        pairs: Sequence[str],
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """Loads 1h and 5m OHLCV histories from CSV or Parquet cache directory."""
        data_1h: Dict[str, pd.DataFrame] = {}
        data_5m: Dict[str, pd.DataFrame] = {}
        if not cache_dir.exists():
            raise FileNotFoundError(f"Cache directory does not exist: {cache_dir}")

        for ticker in pairs:
            clean = ticker.replace("=X", "")
            for tf, target in (("1h", data_1h), ("5m", data_5m)):
                candidates = [
                    cache_dir / f"{ticker}_{tf}.parquet",
                    cache_dir / f"{clean}_{tf}.parquet",
                    cache_dir / f"{ticker}_{tf}.csv",
                    cache_dir / f"{clean}_{tf}.csv",
                    cache_dir / tf / f"{ticker}.parquet",
                    cache_dir / tf / f"{clean}.parquet",
                    cache_dir / tf / f"{ticker}.csv",
                    cache_dir / tf / f"{clean}.csv",
                ]
                for path in candidates:
                    if path.exists():
                        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
                        target[ticker] = cls._normalize_ohlcv_df(df)
                        break

        return data_1h, data_5m

    @staticmethod
    def save_cached_data(
        cache_dir: Path,
        data_1h: Dict[str, pd.DataFrame],
        data_5m: Dict[str, pd.DataFrame],
    ) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for ticker, df in data_1h.items():
            df.to_csv(cache_dir / f"{ticker.replace('=X', '')}_1h.csv", index=False)
        for ticker, df in data_5m.items():
            df.to_csv(cache_dir / f"{ticker.replace('=X', '')}_5m.csv", index=False)

    def load_live_or_cached_data(
        self,
        needed_1h_bars: int,
        needed_5m_bars: int,
        cache_dir: Optional[Path] = None,
        save_cache_dir: Optional[Path] = None,
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """Loads historical 1h + 5m data from cache and/or DataProvider."""
        data_1h: Dict[str, pd.DataFrame] = {}
        data_5m: Dict[str, pd.DataFrame] = {}

        if cache_dir is not None:
            data_1h, data_5m = self.load_cached_data(cache_dir, self.pairs)
            logger.info("Loaded %d (1h) and %d (5m) pairs from cache %s", len(data_1h), len(data_5m), cache_dir)

        missing = [p for p in self.pairs if p not in data_1h or p not in data_5m]
        if missing:
            dp = self.data_provider
            if dp is None:
                dp_cls = _get_data_provider_cls()
                if dp_cls is None:
                    raise RuntimeError(
                        "DataProvider requires 'yfinance', which is not installed in this Python environment. "
                        "Use --synthetic for CPU simulation or pass --cache-dir with pre-saved CSV/Parquet data."
                    )
                dp = dp_cls(pairs=self.pairs)
                self.data_provider = dp

            fetched_1h = dp.fetch_ohlcv(missing, timeframe=config.MACRO_TIMEFRAME, lookback=needed_1h_bars)
            fetched_5m = dp.fetch_ohlcv(missing, timeframe=config.MICRO_TIMEFRAME, lookback=needed_5m_bars)
            data_1h.update(fetched_1h)
            data_5m.update(fetched_5m)

        if save_cache_dir is not None and data_1h and data_5m:
            self.save_cached_data(save_cache_dir, data_1h, data_5m)

        valid_pairs = [p for p in self.pairs if p in data_1h and p in data_5m]
        if not valid_pairs:
            raise RuntimeError("No pairs with both 1h and 5m historical data available for backtesting.")

        return {p: data_1h[p] for p in valid_pairs}, {p: data_5m[p] for p in valid_pairs}

    def _ensure_live_models(self) -> None:
        """Lazily instantiates real Screener and Analyzer when running live/historical mode."""
        if self.screener is None:
            try:
                from screener import Screener
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot import Screener (requires torch & Kronos weights): {exc}. "
                    "Use --synthetic for lightweight CPU backtesting."
                ) from exc
            self.screener = Screener(device=self.device)

        if self.analyzer is None:
            try:
                from analyzer import Analyzer
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot import Analyzer (requires torch & Kronos weights): {exc}. "
                    "Use --synthetic for lightweight CPU backtesting."
                ) from exc
            self.analyzer = Analyzer(device=self.device)

    @staticmethod
    def _micro_bar_minutes(df_micro: pd.DataFrame) -> int:
        """Определяет реальный шаг микро-баров в минутах (15 для 15m, 5 для 5m)."""
        if df_micro is not None and len(df_micro) >= 2 and "timestamps" in df_micro.columns:
            diffs = pd.to_datetime(df_micro["timestamps"]).diff().dropna()
            pos_diffs = diffs[diffs > pd.Timedelta(0)]
            if not pos_diffs.empty:
                mins = int(round(pos_diffs.median().total_seconds() / 60.0))
                if mins in (1, 5, 15, 30, 60):
                    return mins
        tf = str(getattr(config, "MICRO_TIMEFRAME", "15m")).strip().lower()
        return 15 if tf in ("15m", "15min") else 5

    @classmethod
    def _detect_is_open_stamped(cls, df_1h: pd.DataFrame, df_5m: pd.DataFrame, ts_5m_arr: np.ndarray) -> bool:
        """Detects once per pair whether 1h timestamps mark bar open (yfinance/MT5) or bar close."""
        sample_idx = min(len(df_1h) - 1, int(config.MACRO_LOOKBACK))
        t_1h = pd.Timestamp(df_1h["timestamps"].iloc[sample_idx])
        c_1h = float(df_1h["close"].iloc[sample_idx])
        micro_min = cls._micro_bar_minutes(df_5m)
        last_sub_offset = pd.Timedelta(minutes=max(60 - micro_min, 0))

        pos_open = int(np.searchsorted(ts_5m_arr, np.datetime64(t_1h + last_sub_offset)))
        pos_close = int(np.searchsorted(ts_5m_arr, np.datetime64(t_1h)))

        err_open = abs(float(df_5m["close"].iloc[pos_open]) - c_1h) if pos_open < len(df_5m) and pd.Timestamp(ts_5m_arr[pos_open]) == (t_1h + last_sub_offset) else float("inf")
        err_close = abs(float(df_5m["close"].iloc[pos_close]) - c_1h) if pos_close < len(df_5m) and pd.Timestamp(ts_5m_arr[pos_close]) == t_1h else float("inf")
        if math.isfinite(err_open) or math.isfinite(err_close):
            return err_open <= err_close
        return True

    @staticmethod
    def _derive_signal_features(
        signal: Dict[str, Any],
        candidate: Optional[Dict[str, Any]],
        df_1h_slice: pd.DataFrame,
        regime_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Ensures `consensus`, `mae_atr_ratio`, `regime`, and `session` exist on every signal
        regardless of whether Screener/Analyzer already emit them.
        """
        enriched = dict(signal)
        ticker = str(enriched.get("ticker", ""))

        # 1. Directional consensus extraction / fallback
        cons_val = None
        for key in ("consensus", "directional_consensus", "sample_consensus", "macro_consensus", "direction_consensus", "ensemble_consensus"):
            if key in enriched and enriched[key] is not None:
                cons_val = float(enriched[key])
                break
        if cons_val is None:
            conf = float(enriched.get("confidence_score") or 0.0) / 100.0
            r2 = float(candidate.get("trend_r2", 0.5)) if candidate else 0.5
            cons_val = round(float(np.clip(0.55 * conf + 0.45 * r2, 0.0, 1.0)), 3)
        enriched["consensus"] = cons_val

        # 2. MAE / ATR ratio extraction / fallback (aligned with metrics.evaluate_trajectory_metrics)
        mae_val = None
        for key in ("mae_atr_ratio", "macro_mae_atr_ratio", "predicted_mae_atr_ratio", "adverse_excursion_atr"):
            if key in enriched and enriched[key] is not None:
                mae_val = float(enriched[key])
                break
        if mae_val is None:
            atr_1h = compute_atr(df_1h_slice, period=24)
            action = str(enriched.get("action", "NEUTRAL")).upper()
            if atr_1h > 0 and candidate and isinstance(candidate.get("pred_df_1h"), pd.DataFrame):
                traj = evaluate_trajectory_metrics(float(df_1h_slice["close"].iloc[-1]), candidate["pred_df_1h"], atr_1h, action)
                mae_val = round(float(traj["mae_atr_ratio"]), 3)
            elif atr_1h > 0 and enriched.get("risk_pips"):
                risk_price = float(enriched["risk_pips"]) * get_pip_size(ticker)
                mae_val = round(risk_price / (atr_1h * math.sqrt(max(config.MACRO_PRED_LEN, 1))), 3)
            else:
                mae_val = 0.5
        enriched["mae_atr_ratio"] = mae_val

        enriched["regime"] = enriched.get("regime") or regime_info.get("regime", "UNKNOWN")
        enriched["session"] = enriched.get("session") or regime_info.get("session", "UNKNOWN")
        return enriched

    def collect_walk_forward_candidates(
        self,
        data_1h: Dict[str, pd.DataFrame],
        data_5m: Dict[str, pd.DataFrame],
        max_steps: Optional[int] = None,
        relax_config_for_calibration: bool = False,
        calibration_min_macro_ret: float = 0.05,
        calibration_min_rrr: float = 1.0,
    ) -> List[Dict[str, Any]]:
        """
        Walks forward chronologically without look-ahead bias (`df_1h[:t]`, `df_5m[:t]`),
        using O(log N) binary search slicing on timestamps.
        """
        macro_lb = int(config.MACRO_LOOKBACK)
        micro_lb = int(config.MICRO_LOOKBACK)
        pairs = [p for p in self.pairs if p in data_1h and p in data_5m]
        if not pairs:
            return []

        ts_sets = []
        for p in pairs:
            df1 = data_1h[p]
            if len(df1) <= macro_lb + self.horizon_bars:
                continue
            ts_sets.append(set(df1["timestamps"].iloc[macro_lb - 1: len(df1) - 1]))
        if not ts_sets:
            return []

        common_ts = sorted(set.intersection(*ts_sets) if len(ts_sets) > 1 else ts_sets[0])
        if not common_ts:
            common_ts = sorted(set.union(*ts_sets))

        eval_timestamps = common_ts[::self.step_bars]
        if max_steps is not None and max_steps > 0 and len(eval_timestamps) > max_steps:
            eval_timestamps = eval_timestamps[-max_steps:]

        idx_map_1h: Dict[str, Dict[pd.Timestamp, int]] = {
            p: {pd.Timestamp(ts): idx for idx, ts in enumerate(data_1h[p]["timestamps"])}
            for p in pairs
        }
        ts_arr_1h: Dict[str, np.ndarray] = {p: data_1h[p]["timestamps"].to_numpy() for p in pairs}
        ts_arr_5m: Dict[str, np.ndarray] = {p: data_5m[p]["timestamps"].to_numpy() for p in pairs}
        open_stamped_map: Dict[str, bool] = {
            p: self._detect_is_open_stamped(data_1h[p], data_5m[p], ts_arr_5m[p])
            for p in pairs
        }

        saved_cfg = (
            config.MIN_MACRO_RETURN_PCT,
            config.MIN_RISK_REWARD_RATIO,
            config.MIN_CONFIDENCE_SCORE,
            config.MIN_SAMPLE_CONSENSUS,
            config.MAX_MAE_ATR_RATIO,
        )
        if relax_config_for_calibration:
            config.MIN_MACRO_RETURN_PCT = min(float(config.MIN_MACRO_RETURN_PCT), float(calibration_min_macro_ret))
            config.MIN_RISK_REWARD_RATIO = min(float(config.MIN_RISK_REWARD_RATIO), float(calibration_min_rrr))
            config.MIN_CONFIDENCE_SCORE = 0.0
            config.MIN_SAMPLE_CONSENSUS = min(float(config.MIN_SAMPLE_CONSENSUS), 0.40)
            config.MAX_MAE_ATR_RATIO = max(float(config.MAX_MAE_ATR_RATIO), 1.50)

        micro_min_map = {p: self._micro_bar_minutes(data_5m[p]) for p in pairs}
        records: List[Dict[str, Any]] = []
        try:
            for t_eval in eval_timestamps:
                slice_1h: Dict[str, pd.DataFrame] = {}
                slice_5m: Dict[str, pd.DataFrame] = {}
                sim_starts: Dict[str, pd.Timestamp] = {}

                for p in pairs:
                    idx_1h = idx_map_1h[p].get(t_eval)
                    if idx_1h is None or idx_1h < macro_lb - 1 or idx_1h >= len(data_1h[p]) - 1:
                        continue

                    df1_full = data_1h[p]
                    df5_full = data_5m[p]
                    is_open_stamped = open_stamped_map[p]
                    micro_min = micro_min_map[p]
                    if is_open_stamped:
                        cutoff_5m = t_eval + pd.Timedelta(minutes=max(60 - micro_min, 0))
                        sim_start = t_eval + pd.Timedelta(hours=1)
                    else:
                        cutoff_5m = t_eval
                        sim_start = t_eval + pd.Timedelta(minutes=micro_min)

                    # O(log N) binary search slice strictly <= cutoff_5m
                    end_5m = int(np.searchsorted(ts_arr_5m[p], np.datetime64(cutoff_5m), side="right"))
                    if end_5m < micro_lb:
                        continue

                    df1_win = df1_full.iloc[idx_1h - macro_lb + 1: idx_1h + 1]
                    df5_win = df5_full.iloc[end_5m - micro_lb: end_5m]

                    # Strict zero look-ahead invariant on numpy timestamps
                    if ts_arr_1h[p][idx_1h] > np.datetime64(t_eval):
                        raise AssertionError("Look-ahead violation detected in 1h slice")
                    if ts_arr_5m[p][end_5m - 1] > np.datetime64(cutoff_5m):
                        raise AssertionError("Look-ahead violation detected in micro slice")

                    slice_1h[p] = df1_win
                    slice_5m[p] = df5_win
                    sim_starts[p] = sim_start

                if not slice_1h:
                    continue

                top_candidates = self.screener.screen_pairs(pairs_data_1h=slice_1h, top_n=self.top_n)
                if not top_candidates:
                    continue

                cand_by_ticker = {c["ticker"]: c for c in top_candidates}
                sub_5m = {c["ticker"]: slice_5m[c["ticker"]] for c in top_candidates if c["ticker"] in slice_5m}
                signals = self.analyzer.analyze_candidates(
                    top_candidates=top_candidates,
                    pairs_data_1h=slice_1h,
                    pairs_data_5m=sub_5m,
                )

                for sig in signals:
                    ticker = sig.get("ticker", "")
                    if ticker not in slice_1h or ticker not in sim_starts:
                        continue
                    sim_start = sim_starts[ticker]
                    regime_info = check_session_and_regime(slice_1h[ticker], sim_start, ticker=ticker)
                    if self.respect_session_filter and not regime_info["tradable_session"]:
                        continue

                    enriched = self._derive_signal_features(sig, cand_by_ticker.get(ticker), slice_1h[ticker], regime_info)
                    enriched["signal_time"] = str(sim_start)

                    if self.sim_timeframe in ("5m", "15m"):
                        bars_per_hour = max(1, 60 // micro_min_map.get(ticker, 15))
                        start_5m = int(np.searchsorted(ts_arr_5m[ticker], np.datetime64(sim_start), side="left"))
                        future_5m = data_5m[ticker].iloc[start_5m: start_5m + self.horizon_bars * bars_per_hour]
                        if len(future_5m) >= bars_per_hour:
                            future_bars = future_5m
                            eff_horizon = self.horizon_bars * bars_per_hour
                        else:
                            start_1h = int(np.searchsorted(ts_arr_1h[ticker], np.datetime64(sim_start), side="left"))
                            future_bars = data_1h[ticker].iloc[start_1h: start_1h + self.horizon_bars]
                            eff_horizon = self.horizon_bars
                    else:
                        start_1h = int(np.searchsorted(ts_arr_1h[ticker], np.datetime64(sim_start), side="left"))
                        future_bars = data_1h[ticker].iloc[start_1h: start_1h + self.horizon_bars]
                        eff_horizon = self.horizon_bars

                    trade = simulate_trade(
                        signal=enriched,
                        future_bars=future_bars,
                        spread_pips=self.spread_pips,
                        slippage_pips=self.slippage_pips,
                        horizon_bars=eff_horizon,
                    )
                    if trade is not None:
                        # Unit-independent (совместимо и с pandas 2.x ns, и с pandas 3.x us!)
                        trade["entry_day"] = int((sim_start.normalize() - pd.Timestamp("1970-01-01")).days)
                    records.append({
                        "signal": enriched,
                        "trade": trade,
                        "eval_time": str(t_eval),
                        "sim_start": sim_start,
                    })
        finally:
            if relax_config_for_calibration:
                (
                    config.MIN_MACRO_RETURN_PCT,
                    config.MIN_RISK_REWARD_RATIO,
                    config.MIN_CONFIDENCE_SCORE,
                    config.MIN_SAMPLE_CONSENSUS,
                    config.MAX_MAE_ATR_RATIO,
                ) = saved_cfg

        return records

    def filter_and_select_trades(
        self,
        records: Sequence[Dict[str, Any]],
        min_macro_return_pct: float,
        min_rrr: float,
        min_consensus: float,
        max_mae_atr_ratio: float,
    ) -> List[Dict[str, Any]]:
        """
        Applies hyperparameter filters + non-overlapping position gate chronologically
        on pre-collected walk-forward records.
        """
        selected_trades: List[Dict[str, Any]] = []
        active_exit_by_ticker: Dict[str, pd.Timestamp] = {}

        for rec in records:
            sig = rec["signal"]
            trade = rec["trade"]
            if trade is None:
                continue
            if sig.get("action") not in ("LONG", "SHORT"):
                continue
            if abs(float(sig.get("macro_return_pct") or 0.0)) < min_macro_return_pct:
                continue
            if float(sig.get("risk_reward_ratio") or 0.0) < min_rrr:
                continue
            if float(sig.get("consensus") or 0.0) < min_consensus:
                continue
            if float(sig.get("mae_atr_ratio") or 0.0) > max_mae_atr_ratio:
                continue

            ticker = trade["ticker"]
            entry_ts = rec["sim_start"]
            if not self.allow_overlapping and ticker in active_exit_by_ticker:
                if entry_ts < active_exit_by_ticker[ticker]:
                    continue

            if trade.get("exit_time"):
                active_exit_by_ticker[ticker] = pd.Timestamp(trade["exit_time"])
            selected_trades.append(trade)

        return selected_trades

    def calibrate(
        self,
        records: Sequence[Dict[str, Any]],
        param_grid: Optional[Dict[str, Sequence[float]]] = None,
        min_trades: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Grid searches over `min_macro_return_pct`, `min_rrr`, `min_consensus`, and
        `max_mae_atr_ratio`, returning results sorted by `profit_factor` and `expectancy_r`.
        """
        grid = param_grid or {
            "min_macro_return_pct": [0.15, 0.20, 0.28, 0.38],
            "min_rrr": [1.5, 2.0, 2.5, 3.0],
            "min_consensus": [0.40, 0.60, 0.70, 0.80],
            "max_mae_atr_ratio": [0.35, 0.55, 0.85, 1.25],
        }

        results: List[Dict[str, Any]] = []
        for min_ret, min_rrr, min_cons, max_mae in product(
            grid["min_macro_return_pct"],
            grid["min_rrr"],
            grid["min_consensus"],
            grid["max_mae_atr_ratio"],
        ):
            trades = self.filter_and_select_trades(
                records=records,
                min_macro_return_pct=float(min_ret),
                min_rrr=float(min_rrr),
                min_consensus=float(min_cons),
                max_mae_atr_ratio=float(max_mae),
            )
            if len(trades) < min_trades:
                continue
            m = compute_backtest_metrics(trades)
            results.append({
                "params": {
                    "min_macro_return_pct": float(min_ret),
                    "min_rrr": float(min_rrr),
                    "min_consensus": float(min_cons),
                    "max_mae_atr_ratio": float(max_mae),
                },
                "metrics": m,
            })

        def _sort_key(item: Dict[str, Any]) -> Tuple[float, float, float, int]:
            m = item["metrics"]
            pf = m["profit_factor"]
            pf_score = 1e6 if (pf is None or math.isinf(pf)) else float(pf)
            return (pf_score, float(m["expectancy_r"]), float(m["total_r"]), int(m["total_trades"]))

        results.sort(key=_sort_key, reverse=True)
        return results

    def run(
        self,
        synthetic: bool = False,
        calibrate: bool = False,
        max_steps: Optional[int] = None,
        skill: float = 0.72,
        noise: float = 0.30,
        seed: int = 42,
        min_trades: int = 10,
        cache_dir: Optional[Path] = None,
        save_cache_dir: Optional[Path] = None,
        param_grid: Optional[Dict[str, Sequence[float]]] = None,
    ) -> Dict[str, Any]:
        """Executes end-to-end walk-forward backtest and optional calibration."""
        t0 = time.time()

        if synthetic:
            steps = max_steps or 140
            total_1h = int(config.MACRO_LOOKBACK) + steps * self.step_bars + self.horizon_bars + 2
            data_1h, data_5m = generate_synthetic_forex_data(
                pairs=self.pairs,
                total_1h_bars=total_1h,
                seed=seed,
            )
            forecaster = SyntheticForecaster(skill=skill, noise=noise, seed=seed)
            if self.screener is None:
                self.screener = SyntheticScreener(forecaster=forecaster)
            if self.analyzer is None:
                self.analyzer = SyntheticAnalyzer(forecaster=forecaster)
            mode = "SYNTHETIC"
        else:
            steps = max_steps or 72
            needed_1h = int(config.MACRO_LOOKBACK) + steps * self.step_bars + self.horizon_bars + 2
            needed_5m = int(config.MICRO_LOOKBACK) + (steps * self.step_bars + self.horizon_bars) * 12 + 24
            data_1h, data_5m = self.load_live_or_cached_data(
                needed_1h_bars=needed_1h,
                needed_5m_bars=needed_5m,
                cache_dir=cache_dir,
                save_cache_dir=save_cache_dir,
            )
            self._ensure_live_models()
            mode = "LIVE_OR_CACHE"

        min_grid_ret = min(param_grid["min_macro_return_pct"]) if (param_grid and "min_macro_return_pct" in param_grid) else 0.15
        min_grid_rrr = min(param_grid["min_rrr"]) if (param_grid and "min_rrr" in param_grid) else 1.5

        records = self.collect_walk_forward_candidates(
            data_1h=data_1h,
            data_5m=data_5m,
            max_steps=max_steps,
            relax_config_for_calibration=calibrate,
            calibration_min_macro_ret=min_grid_ret,
            calibration_min_rrr=min_grid_rrr,
        )

        baseline_params = {
            "min_macro_return_pct": float(getattr(config, "MIN_MACRO_RETURN_PCT", 0.20)),
            "min_rrr": float(getattr(config, "MIN_RISK_REWARD_RATIO", 2.0)),
            "min_consensus": float(getattr(config, "MIN_SAMPLE_CONSENSUS", getattr(config, "MIN_CONSENSUS", 0.70))),
            "max_mae_atr_ratio": float(getattr(config, "MAX_MAE_ATR_RATIO", 0.85)),
        }
        baseline_trades = self.filter_and_select_trades(
            records=records,
            **baseline_params,
        )
        baseline_metrics = compute_backtest_metrics(baseline_trades)

        calibration_ranked: List[Dict[str, Any]] = []
        best_params: Optional[Dict[str, Any]] = None
        best_trades: List[Dict[str, Any]] = baseline_trades

        if calibrate:
            effective_min_trades = min_trades
            calibration_ranked = self.calibrate(records=records, param_grid=param_grid, min_trades=effective_min_trades)
            if not calibration_ranked and effective_min_trades > 3:
                effective_min_trades = max(1, min(5, len([r for r in records if r["trade"] is not None])))
                calibration_ranked = self.calibrate(records=records, param_grid=param_grid, min_trades=effective_min_trades)
            if calibration_ranked:
                best_params = calibration_ranked[0]["params"]
                best_trades = self.filter_and_select_trades(records=records, **best_params)

        elapsed_sec = round(time.time() - t0, 2)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        report_path = config.REPORTS_DIR / f"backtest_{ts}.json"

        report = {
            "mode": mode,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "elapsed_seconds": elapsed_sec,
            "settings": {
                "pairs": list(data_1h.keys()),
                "top_n": self.top_n,
                "horizon_bars": self.horizon_bars,
                "step_bars": self.step_bars,
                "sim_timeframe": self.sim_timeframe,
                "slippage_pips": self.slippage_pips,
                "spread_pips_override": self.spread_pips,
                "allow_overlapping": self.allow_overlapping,
                "respect_session_filter": self.respect_session_filter,
                "synthetic_skill": skill if synthetic else None,
                "synthetic_noise": noise if synthetic else None,
                "seed": seed if synthetic else None,
            },
            "candidate_signals_evaluated": len(records),
            "baseline_params": baseline_params,
            "baseline_metrics": baseline_metrics,
            "best_calibrated_params": best_params,
            "best_calibrated_metrics": calibration_ranked[0]["metrics"] if calibration_ranked else None,
            "calibration_top_configs": calibration_ranked[:25],
            "trades": best_trades,
            "report_path": str(report_path),
        }

        clean_report = sanitize_for_json(report)
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(clean_report, f, ensure_ascii=False, indent=2, allow_nan=False)

        return report


# ---------------------------------------------------------------------------
# Console Presentation Helpers
# ---------------------------------------------------------------------------

def _fmt_pf(pf: Any) -> str:
    if pf is None or (isinstance(pf, float) and math.isinf(pf)):
        return "INF"
    return f"{float(pf):.2f}"


def print_backtest_summary(report: Dict[str, Any]) -> None:
    m = report["baseline_metrics"]
    s = report["settings"]
    eb = m["exit_breakdown"]
    print("\n" + "=" * 100)
    print(
        f"KRONOS WALK-FORWARD BACKTEST [{report['mode']}] | "
        f"Pairs: {len(s['pairs'])} | Sim: {s['sim_timeframe']} | "
        f"Horizon: {s['horizon_bars']}h | Slippage: {s['slippage_pips']}p | "
        f"Elapsed: {report['elapsed_seconds']}s"
    )
    print("-" * 100)
    print(f"Candidate signals evaluated : {report['candidate_signals_evaluated']}")
    print(
        f"Baseline ({report['baseline_params']}) -> "
        f"Trades: {m['total_trades']} (W:{m['wins']} / L:{m['losses']}) | "
        f"WinRate: {m['win_rate_pct']:.1f}% | PF: {_fmt_pf(m['profit_factor'])} | "
        f"Exp: {m['expectancy_r']:+.3f}R ({m['expectancy_pips']:+.1f}p)"
    )
    print(
        f"Total Return: {m['total_r']:+.2f}R ({m['total_pips']:+.1f}p) | "
        f"MaxDD: {m['max_drawdown_r']:.2f}R | Sharpe: {m['sharpe_ratio']:.2f} | "
        f"Exits [TP:{eb.get('TP', 0)}, SL:{eb.get('SL', 0)}, TIME:{eb.get('TIME_EXIT', 0)}]"
    )
    print(f"JSON Report saved to: {report['report_path']}")
    print("=" * 100)


def print_calibration_table(ranked: Sequence[Dict[str, Any]], top_k: int = 15) -> None:
    print("\n" + "=" * 124)
    print("HYPERPARAMETER CALIBRATION (Ranked by Profit Factor & Expectancy R)")
    print("-" * 124)
    if not ranked:
        print("No hyperparameter combinations met the minimum trades threshold.")
        print("=" * 124 + "\n")
        return

    header = (
        f"{'Rank':<5} {'MinRet%':<8} {'MinRRR':<7} {'MinCons':<8} {'MaxMAE/ATR':<11} "
        f"{'Trades':<7} {'Win%':<7} {'PF':<7} {'Exp(R)':<9} {'Exp(pips)':<10} "
        f"{'Tot(R)':<9} {'MaxDD(R)':<9} {'Sharpe':<7}"
    )
    print(header)
    print("-" * 124)

    for rank, item in enumerate(ranked[:top_k], 1):
        p = item["params"]
        m = item["metrics"]
        print(
            f"{rank:<5} {p['min_macro_return_pct']:<8.2f} {p['min_rrr']:<7.2f} "
            f"{p['min_consensus']:<8.2f} {p['max_mae_atr_ratio']:<11.2f} "
            f"{m['total_trades']:<7d} {m['win_rate_pct']:<7.1f} {_fmt_pf(m['profit_factor']):<7} "
            f"{m['expectancy_r']:<+9.3f} {m['expectancy_pips']:<+10.1f} "
            f"{m['total_r']:<+9.2f} {m['max_drawdown_r']:<9.2f} {m['sharpe_ratio']:<7.2f}"
        )

    best = ranked[0]
    bp = best["params"]
    bm = best["metrics"]
    print("-" * 124)
    print(
        f"BEST PARAMS: min_macro_return_pct={bp['min_macro_return_pct']}, "
        f"min_rrr={bp['min_rrr']}, min_consensus={bp['min_consensus']}, "
        f"max_mae_atr_ratio={bp['max_mae_atr_ratio']} | "
        f"PF={_fmt_pf(bm['profit_factor'])}, Exp={bm['expectancy_r']:+.3f}R, "
        f"Total={bm['total_r']:+.2f}R over {bm['total_trades']} trades"
    )
    print("=" * 124 + "\n")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Kronos Forex AI Walk-Forward Backtester & Hyperparameter Calibrator"
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run fast CPU walk-forward simulation on synthetic multi-regime Forex 1h+5m data",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Grid search over min_macro_return_pct, min_rrr, min_consensus, and max_mae_atr_ratio",
    )
    parser.add_argument("--pairs", type=int, default=8, help="Number of Forex pairs to test (default: 8)")
    parser.add_argument("--top", type=int, default=3, help="Top candidates selected per step (default: 3)")
    parser.add_argument("--steps", type=int, default=None, help="Max walk-forward evaluation steps")
    parser.add_argument("--step-bars", type=int, default=2, help="1h bars between evaluation steps (default: 2)")
    parser.add_argument("--horizon-bars", type=int, default=24, help="Max trade holding horizon in 1h bars (default: 24)")
    parser.add_argument("--slippage-pips", type=float, default=0.3, help="Entry slippage in pips (default: 0.3)")
    parser.add_argument("--spread-pips", type=float, default=None, help="Optional fixed spread override in pips")
    parser.add_argument("--sim-timeframe", choices=("5m", "1h"), default="5m", help="Bar resolution for SL/TP simulation")
    parser.add_argument("--allow-overlapping", action="store_true", help="Allow concurrent positions on the same pair")
    parser.add_argument("--no-session-filter", action="store_true", help="Disable market_regime weekend/rollover session filter")
    parser.add_argument("--min-trades", type=int, default=10, help="Minimum trades required in calibration (default: 10)")
    parser.add_argument("--top-configs", type=int, default=15, help="Rows to print in calibration table (default: 15)")
    parser.add_argument("--skill", type=float, default=0.72, help="Synthetic forecaster skill in [0, 1] (default: 0.72)")
    parser.add_argument("--noise", type=float, default=0.30, help="Synthetic forecaster noise scale (default: 0.30)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic mode (default: 42)")
    parser.add_argument("--cache-dir", type=str, default=None, help="Directory with cached CSV/Parquet 1h+5m data")
    parser.add_argument("--save-cache-dir", type=str, default=None, help="Optional directory to save downloaded data")
    parser.add_argument("--device", type=str, default=None, help="Torch device for live mode (cpu / cuda:0)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    max_pairs = len(config.FOREX_PAIRS)
    if not (1 <= args.pairs <= max_pairs):
        parser.error(f"--pairs must be in 1..{max_pairs}")
    if not (1 <= args.top <= args.pairs):
        parser.error(f"--top must be in 1..{args.pairs}")

    if args.synthetic and args.pairs <= len(SYNTHETIC_DEFAULT_PAIRS):
        selected_pairs = SYNTHETIC_DEFAULT_PAIRS[:args.pairs]
    else:
        selected_pairs = list(config.FOREX_PAIRS[:args.pairs])

    backtester = WalkForwardBacktester(
        pairs=selected_pairs,
        top_n=args.top,
        horizon_bars=args.horizon_bars,
        step_bars=args.step_bars,
        spread_pips=args.spread_pips,
        slippage_pips=args.slippage_pips,
        sim_timeframe=args.sim_timeframe,
        allow_overlapping=args.allow_overlapping,
        respect_session_filter=not args.no_session_filter,
        device=args.device,
    )

    report = backtester.run(
        synthetic=args.synthetic,
        calibrate=args.calibrate,
        max_steps=args.steps,
        skill=args.skill,
        noise=args.noise,
        seed=args.seed,
        min_trades=args.min_trades,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        save_cache_dir=Path(args.save_cache_dir) if args.save_cache_dir else None,
    )

    print_backtest_summary(report)
    if args.calibrate:
        print_calibration_table(report["calibration_top_configs"], top_k=args.top_configs)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
