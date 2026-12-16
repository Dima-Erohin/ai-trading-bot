import inspect
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd

PRICE_COLS: List[str] = ["open", "high", "low", "close"]
FEATURE_COLS: List[str] = ["open", "high", "low", "close", "volume", "amount"]
DEFAULT_MAX_IQR_ATR_RATIO: float = 1.5


def _compute_atr(df: pd.DataFrame, period: int = 24) -> float:
    """Compute EWMA Average True Range (ATR) on an OHLC DataFrame."""
    if df is None or df.empty or not all(col in df.columns for col in ("high", "low", "close")):
        return 0.0
    prev_close = df["close"].astype(np.float64).shift(1)
    tr = pd.concat([
        df["high"].astype(np.float64) - df["low"].astype(np.float64),
        (df["high"].astype(np.float64) - prev_close).abs(),
        (df["low"].astype(np.float64) - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = float(tr.ewm(alpha=1.0 / max(int(period), 1), adjust=False).mean().iloc[-1])
    return atr if math.isfinite(atr) and atr > 0 else 0.0


def _extract_valid_sample_arrays(
    sample_dfs: Sequence[pd.DataFrame],
) -> Tuple[List[np.ndarray], Optional[pd.Index]]:
    """Filter finite, non-empty sample DataFrames and convert to (pred_len, 6) float64 arrays."""
    valid_arrays: List[np.ndarray] = []
    expected_len: Optional[int] = None
    ref_index: Optional[pd.Index] = None

    for df in sample_dfs:
        if not isinstance(df, pd.DataFrame) or df.empty:
            continue
        if not all(col in df.columns for col in PRICE_COLS):
            continue

        if "volume" in df.columns and "amount" in df.columns:
            arr = df[FEATURE_COLS].to_numpy(dtype=np.float64, copy=True)
        else:
            work_df = df[PRICE_COLS].copy()
            if "volume" not in df.columns:
                work_df["volume"] = 0.0
                work_df["amount"] = 0.0
            else:
                work_df["volume"] = df["volume"]
                work_df["amount"] = df["volume"] * df[PRICE_COLS].mean(axis=1)
            arr = work_df[FEATURE_COLS].to_numpy(dtype=np.float64, copy=True)

        if not np.all(np.isfinite(arr)):
            continue
        # Отбрасываем неположительные декодированные цены и инвертированные свечи (high < low)
        ohlc = arr[:, :4]
        if np.any(ohlc <= 0.0):
            continue
        if np.any(ohlc[:, 1] < ohlc[:, 2]):
            continue
        # Нормализуем инвариант high >= max(open, close) и low <= min(open, close)
        max_oc = np.maximum(ohlc[:, 0], ohlc[:, 3])
        min_oc = np.minimum(ohlc[:, 0], ohlc[:, 3])
        arr[:, 1] = np.maximum(arr[:, 1], max_oc)
        arr[:, 2] = np.minimum(arr[:, 2], min_oc)

        if expected_len is None:
            expected_len = arr.shape[0]
            ref_index = df.index
        elif arr.shape[0] != expected_len:
            continue

        valid_arrays.append(arr)

    return valid_arrays, ref_index


def aggregate_sample_paths(
    sample_dfs: List[pd.DataFrame],
    current_price: float,
    atr: float,
    min_return_pct: float = 0.15,
    max_iqr_atr_ratio: Optional[float] = DEFAULT_MAX_IQR_ATR_RATIO,
    min_consensus: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Aggregate Monte Carlo sample forecast DataFrames into robust median trajectory and uncertainty metrics.

    Args:
        sample_dfs: List of forecast DataFrames (each with OHLCVA columns and length pred_len).
        current_price: Reference spot close price at t=0.
        atr: Single-bar ATR on the forecast timeframe.
        min_return_pct: Minimum absolute percent return threshold to classify LONG/SHORT vs NEUTRAL.
        max_iqr_atr_ratio: Optional threshold above which ``is_uncertain`` becomes True.
            Pass None to disable IQR/ATR uncertainty flagging.
        min_consensus: Optional minimum directional consensus threshold in [0, 1].
            When set and ``directional_consensus < min_consensus``, ``is_uncertain`` becomes True.

    Returns:
        Dictionary containing ``median_df``, ``p25_close``, ``p75_close``, ``sample_count``,
        ``median_direction``, ``directional_consensus``, ``iqr_atr_ratio``,
        ``sample_return_std_pct``, and ``is_uncertain``.
    """
    valid_arrays, ref_index = _extract_valid_sample_arrays(sample_dfs or [])
    valid_count = len(valid_arrays)

    if valid_count == 0:
        return {
            "median_df": pd.DataFrame(columns=FEATURE_COLS, dtype=np.float64),
            "p25_close": np.empty(0, dtype=np.float64),
            "p75_close": np.empty(0, dtype=np.float64),
            "sample_count": 0,
            "median_direction": "NEUTRAL",
            "directional_consensus": 0.0,
            "iqr_atr_ratio": 0.0,
            "sample_return_std_pct": 0.0,
            "is_uncertain": True,
        }

    stacked = np.stack(valid_arrays, axis=0)  # (S, pred_len, 6)
    pred_len = int(stacked.shape[1])

    median_arr = np.median(stacked, axis=0)
    median_df = pd.DataFrame(median_arr, columns=FEATURE_COLS, index=ref_index)

    close_idx = FEATURE_COLS.index("close")
    close_paths = stacked[:, :, close_idx]  # (S, pred_len)
    p25_close = np.percentile(close_paths, 25, axis=0).astype(np.float64)
    p75_close = np.percentile(close_paths, 75, axis=0).astype(np.float64)

    curr = float(current_price) if current_price is not None else float("nan")
    valid_price = math.isfinite(curr) and curr > 0.0

    if valid_price:
        median_final_close = float(median_df["close"].iloc[-1])
        median_return_pct = (median_final_close - curr) / curr * 100.0

        if min_return_pct > 0.0:
            if median_return_pct >= min_return_pct:
                median_direction = "LONG"
            elif median_return_pct <= -min_return_pct:
                median_direction = "SHORT"
            else:
                median_direction = "NEUTRAL"
        else:
            if median_return_pct > 0.0:
                median_direction = "LONG"
            elif median_return_pct < 0.0:
                median_direction = "SHORT"
            else:
                median_direction = "NEUTRAL"

        sample_final_closes = close_paths[:, -1]
        sample_returns_pct = (sample_final_closes - curr) / curr * 100.0
        # Исключаем околонулевой шум (+0.0001%) из направленного консенсуса
        dir_noise_pct = max(min_return_pct * 0.25, 0.02) if min_return_pct > 0.0 else 0.0
        if median_direction == "LONG":
            directional_consensus = float(np.mean(sample_returns_pct > dir_noise_pct))
        elif median_direction == "SHORT":
            directional_consensus = float(np.mean(sample_returns_pct < -dir_noise_pct))
        else:
            directional_consensus = 0.0

        if valid_count > 1:
            sample_return_std_pct = float(np.std(sample_returns_pct))
        else:
            sample_return_std_pct = 0.0
    else:
        median_direction = "NEUTRAL"
        directional_consensus = 0.0
        sample_return_std_pct = 0.0

    if valid_count <= 1:
        iqr_atr_ratio = 0.0
    else:
        safe_atr = float(atr) if (atr is not None and math.isfinite(atr) and atr > 0.0) else 0.0
        price_floor = (curr * 1e-4) if valid_price else 1e-6
        horizon_scale = max(safe_atr * math.sqrt(pred_len), price_floor)
        median_iqr = float(np.median(p75_close - p25_close))
        iqr_atr_ratio = float(median_iqr / horizon_scale)

    is_uncertain = not valid_price
    if not is_uncertain:
        if max_iqr_atr_ratio is not None and iqr_atr_ratio > max_iqr_atr_ratio:
            is_uncertain = True
        if min_consensus is not None and directional_consensus < min_consensus:
            is_uncertain = True

    return {
        "median_df": median_df,
        "p25_close": p25_close,
        "p75_close": p75_close,
        "sample_count": valid_count,
        "median_direction": median_direction,
        "directional_consensus": directional_consensus,
        "iqr_atr_ratio": iqr_atr_ratio,
        "sample_return_std_pct": sample_return_std_pct,
        "is_uncertain": bool(is_uncertain),
    }


def predict_ensemble(
    predictor: Any,
    df: pd.DataFrame,
    x_timestamp: Any,
    y_timestamp: Any,
    pred_len: int,
    T: float = 0.8,
    top_p: float = 0.9,
    sample_count: int = 5,
    current_price: Optional[float] = None,
    atr: Optional[float] = None,
    min_return_pct: float = 0.15,
    top_k: int = 0,
    verbose: bool = False,
    max_iqr_atr_ratio: Optional[float] = DEFAULT_MAX_IQR_ATR_RATIO,
    min_consensus: Optional[float] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Generate ``sample_count`` Monte Carlo paths via ``predictor.predict(..., return_samples=True)``
    and aggregate them using ``aggregate_sample_paths``.
    """
    resolved_price = float(df["close"].iloc[-1]) if current_price is None else float(current_price)
    resolved_atr = _compute_atr(df, period=24) if atr is None else float(atr)

    predict_kwargs: Dict[str, Any] = {
        "df": df,
        "x_timestamp": x_timestamp,
        "y_timestamp": y_timestamp,
        "pred_len": pred_len,
        "T": T,
        "top_k": top_k,
        "top_p": top_p,
        "sample_count": sample_count,
        "verbose": verbose,
        "return_samples": True,
    }
    if seed is not None:
        try:
            if "seed" in inspect.signature(predictor.predict).parameters:
                predict_kwargs["seed"] = seed
        except (TypeError, ValueError):
            pass

    sample_dfs = predictor.predict(**predict_kwargs)
    return aggregate_sample_paths(
        sample_dfs=sample_dfs,
        current_price=resolved_price,
        atr=resolved_atr,
        min_return_pct=min_return_pct,
        max_iqr_atr_ratio=max_iqr_atr_ratio,
        min_consensus=min_consensus,
    )


def predict_batch_ensemble(
    predictor: Any,
    df_list: Sequence[pd.DataFrame],
    x_timestamp_list: Sequence[Any],
    y_timestamp_list: Sequence[Any],
    pred_len: int,
    T: float = 0.8,
    top_p: float = 0.9,
    sample_count: int = 5,
    current_prices: Optional[Sequence[float]] = None,
    atrs: Optional[Union[float, Sequence[float]]] = None,
    min_return_pct: float = 0.15,
    top_k: int = 0,
    verbose: bool = False,
    max_iqr_atr_ratio: Optional[float] = DEFAULT_MAX_IQR_ATR_RATIO,
    min_consensus: Optional[float] = None,
    seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Generate ``sample_count`` Monte Carlo paths per series via ``predictor.predict_batch(..., return_samples=True)``
    and return ``aggregate_sample_paths`` results for each series in order.
    """
    num_series = len(df_list)
    if num_series == 0:
        return []

    if len(x_timestamp_list) != num_series or len(y_timestamp_list) != num_series:
        raise ValueError("df_list, x_timestamp_list, and y_timestamp_list must have equal lengths.")

    if current_prices is None:
        resolved_prices = [float(df["close"].iloc[-1]) for df in df_list]
    else:
        if len(current_prices) != num_series:
            raise ValueError(f"current_prices length ({len(current_prices)}) must match df_list ({num_series}).")
        resolved_prices = [float(p) for p in current_prices]

    if atrs is None:
        resolved_atrs = [_compute_atr(df, period=24) for df in df_list]
    elif isinstance(atrs, (int, float, np.number)):
        resolved_atrs = [float(atrs)] * num_series
    else:
        if len(atrs) != num_series:
            raise ValueError(f"atrs length ({len(atrs)}) must match df_list ({num_series}).")
        resolved_atrs = [float(a) for a in atrs]

    batch_kwargs: Dict[str, Any] = {
        "df_list": list(df_list),
        "x_timestamp_list": list(x_timestamp_list),
        "y_timestamp_list": list(y_timestamp_list),
        "pred_len": pred_len,
        "T": T,
        "top_k": top_k,
        "top_p": top_p,
        "sample_count": sample_count,
        "verbose": verbose,
        "return_samples": True,
    }
    if seed is not None:
        try:
            if "seed" in inspect.signature(predictor.predict_batch).parameters:
                batch_kwargs["seed"] = seed
        except (TypeError, ValueError):
            pass

    batch_samples = predictor.predict_batch(**batch_kwargs)

    return [
        aggregate_sample_paths(
            sample_dfs=samples_i,
            current_price=resolved_prices[i],
            atr=resolved_atrs[i],
            min_return_pct=min_return_pct,
            max_iqr_atr_ratio=max_iqr_atr_ratio,
            min_consensus=min_consensus,
        )
        for i, samples_i in enumerate(batch_samples)
    ]
