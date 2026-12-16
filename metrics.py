import math
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd

DEFAULT_MICRO_SLOPE_THRESHOLD = 0.02
MAX_MFE_MAE_RATIO = 20.0
MAX_EXPECTED_ATR_MOVE = 5.0
MAX_FORECAST_SHARPE = 10.0


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Преобразует значение в конечный float или возвращает default."""
    if value is None:
        return default
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) else default


def _normalize_direction(direction: Optional[str]) -> Tuple[str, int]:
    """Нормализует направление сигнала и возвращает (label, sign)."""
    norm = str(direction or "NEUTRAL").strip().upper()
    if norm == "LONG":
        return "LONG", 1
    if norm == "SHORT":
        return "SHORT", -1
    return "NEUTRAL", 0


def _extract_ohlc(pred_df: Optional[pd.DataFrame]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Извлекает и валидирует конечные массивы close, high, low из прогнозного DataFrame.
    Если колонки high/low отсутствуют, использует close в качестве fallback.
    """
    if pred_df is None or not isinstance(pred_df, pd.DataFrame) or pred_df.empty:
        return None
    if "close" not in pred_df.columns:
        return None

    close = pd.to_numeric(pred_df["close"], errors="coerce").to_numpy(dtype=np.float64)
    if close.size == 0 or not np.all(np.isfinite(close)) or np.any(close <= 0.0):
        return None

    if "high" in pred_df.columns:
        high = pd.to_numeric(pred_df["high"], errors="coerce").to_numpy(dtype=np.float64)
        if high.size != close.size or not np.all(np.isfinite(high)) or np.any(high <= 0.0):
            return None
    else:
        high = close.copy()

    if "low" in pred_df.columns:
        low = pd.to_numeric(pred_df["low"], errors="coerce").to_numpy(dtype=np.float64)
        if low.size != close.size or not np.all(np.isfinite(low)) or np.any(low <= 0.0):
            return None
    else:
        low = close.copy()

    return close, high, low


def _compute_origin_anchored_r2(current_price: float, pred_close: np.ndarray, dir_sign: int = 0) -> float:
    """
    Вычисляет линейный R^2 по ряду [current_price, *pred_close] (0.0 при плоском ряде
    или если знак наклона линейной регрессии противоречит направлению сделки dir_sign).
    """
    anchored = np.concatenate(([current_price], pred_close))
    x_axis = np.arange(anchored.size, dtype=np.float64)
    ss_tot = float(np.sum((anchored - np.mean(anchored)) ** 2))
    scale_floor = max((current_price * 1e-6) ** 2, 1e-12)
    if ss_tot <= scale_floor:
        return 0.0

    slope, intercept = np.polyfit(x_axis, anchored, 1)
    # Контртрендовый наклон (например, скачок вверх на шаге 1 и линейное падение при LONG) -> R^2 = 0
    if dir_sign != 0 and (slope * dir_sign) <= 0.0:
        return 0.0

    fitted = slope * x_axis + intercept
    ss_res = float(np.sum((anchored - fitted) ** 2))
    r2 = 1.0 - (ss_res / ss_tot)
    return float(max(0.0, min(1.0, r2)))


def evaluate_trajectory_metrics(
    current_price: float,
    pred_df: pd.DataFrame,
    atr: float,
    direction: str,
) -> Dict[str, Any]:
    """
    Оценивает качество прогнозной траектории OHLC относительно текущей цены:
    - origin-anchored trend_r2 по [current_price, *pred_close]
    - MAE (Maximum Adverse Excursion) и MFE (Maximum Favorable Excursion) по high/low
    - нормированные ATR-метрики (mae_atr_ratio, mfe_atr_ratio, mfe_mae_ratio, expected_atr_move)
    - направленный forecast_sharpe по пошаговым доходностям, обрезанный в [-10.0, 10.0]
    """
    zero_result: Dict[str, Any] = {
        "valid": False,
        "trend_r2": 0.0,
        "mae_price": 0.0,
        "mfe_price": 0.0,
        "horizon_vol": 0.0,
        "mae_atr_ratio": 0.0,
        "mfe_atr_ratio": 0.0,
        "mfe_mae_ratio": 0.0,
        "expected_atr_move": 0.0,
        "forecast_sharpe": 0.0,
    }

    curr = _safe_float(current_price, default=0.0)
    if curr <= 0.0:
        return zero_result

    ohlc = _extract_ohlc(pred_df)
    if ohlc is None:
        return zero_result

    pred_close, pred_high, pred_low = ohlc
    n_steps = int(pred_close.size)
    dir_label, dir_sign = _normalize_direction(direction)

    trend_r2 = _compute_origin_anchored_r2(curr, pred_close, dir_sign=dir_sign)

    if dir_label == "LONG":
        mae_price = max(0.0, curr - float(np.min(pred_low)))
        mfe_price = max(0.0, float(np.max(pred_high)) - curr)
    elif dir_label == "SHORT":
        mae_price = max(0.0, float(np.max(pred_high)) - curr)
        mfe_price = max(0.0, curr - float(np.min(pred_low)))
    else:
        mae_price = 0.0
        mfe_price = 0.0

    safe_atr = max(0.0, _safe_float(atr, default=0.0))
    horizon_vol = max(safe_atr * math.sqrt(n_steps), curr * 1e-4)

    mae_atr_ratio = mae_price / horizon_vol
    mfe_atr_ratio = mfe_price / horizon_vol
    mfe_mae_ratio = min(mfe_price / max(mae_price, 1e-12), MAX_MFE_MAE_RATIO) if mfe_price > 0.0 else 0.0
    expected_atr_move = min(abs(float(pred_close[-1]) - curr) / horizon_vol, MAX_EXPECTED_ATR_MOVE)

    if dir_sign == 0:
        forecast_sharpe = 0.0
    else:
        anchored = np.concatenate(([curr], pred_close))
        step_returns = np.diff(anchored) / anchored[:-1]
        signed_returns = dir_sign * step_returns
        raw_sharpe = (float(np.mean(signed_returns)) / (float(np.std(signed_returns)) + 1e-8)) * math.sqrt(n_steps)
        forecast_sharpe = float(np.clip(raw_sharpe, -MAX_FORECAST_SHARPE, MAX_FORECAST_SHARPE))

    return {
        "valid": True,
        "trend_r2": float(trend_r2),
        "mae_price": float(mae_price),
        "mfe_price": float(mfe_price),
        "horizon_vol": float(horizon_vol),
        "mae_atr_ratio": float(mae_atr_ratio),
        "mfe_atr_ratio": float(mfe_atr_ratio),
        "mfe_mae_ratio": float(mfe_mae_ratio),
        "expected_atr_move": float(expected_atr_move),
        "forecast_sharpe": float(forecast_sharpe),
    }


def compute_quality_score(
    expected_atr_move: float,
    trend_r2: float,
    forecast_sharpe: float,
    mae_atr_ratio: float,
    directional_consensus: float = 1.0,
    iqr_atr_ratio: float = 0.0,
    spread_cost_atr: float = 0.0,
) -> float:
    """
    Масштабно-инвариантный композитный скор качества траектории (clamped >= 0.0).
    Поощряет expected_atr_move, trend_r2, положительный forecast_sharpe и directional_consensus;
    штрафует за mae_atr_ratio, разброс ансамбля (iqr_atr_ratio) и стоимость спреда (spread_cost_atr).
    """
    move = max(0.0, _safe_float(expected_atr_move, default=0.0))
    r2 = max(0.0, min(1.0, _safe_float(trend_r2, default=0.0)))
    pos_sharpe = max(0.0, _safe_float(forecast_sharpe, default=0.0))
    consensus = max(0.0, min(1.0, _safe_float(directional_consensus, default=1.0)))

    mae_pen = max(0.0, _safe_float(mae_atr_ratio, default=0.0))
    iqr_pen = max(0.0, _safe_float(iqr_atr_ratio, default=0.0))
    spread_pen = max(0.0, _safe_float(spread_cost_atr, default=0.0))

    reward = (22.0 * move + 15.0 * r2 + 2.5 * pos_sharpe) * consensus
    penalty = 12.0 * mae_pen + 10.0 * iqr_pen + 15.0 * spread_pen
    return float(max(0.0, reward - penalty))


def _compute_spread_adjusted_rrr(
    dir_label: str,
    entry: float,
    stop_loss: Optional[float],
    take_profit: Optional[float],
    safe_spread: float,
) -> Tuple[float, float, float, float, float]:
    """Вычисляет сырые и скорректированные на спред риск, профит и R:R."""
    sl = _safe_float(stop_loss, default=float("nan"))
    tp = _safe_float(take_profit, default=float("nan"))

    if dir_label == "LONG" and entry > 0.0 and math.isfinite(sl) and math.isfinite(tp):
        raw_risk = max(entry - sl, 0.0)
        raw_reward = max(tp - entry, 0.0)
    elif dir_label == "SHORT" and entry > 0.0 and math.isfinite(sl) and math.isfinite(tp):
        raw_risk = max(sl - entry, 0.0)
        raw_reward = max(entry - tp, 0.0)
    else:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    if raw_risk <= 0.0:
        effective_risk = max(safe_spread, 1e-12)
        effective_reward = max(raw_reward - safe_spread, 0.0)
        return raw_risk, raw_reward, effective_risk, effective_reward, 0.0

    effective_risk = max(raw_risk + safe_spread, 1e-12)
    effective_reward = max(raw_reward - safe_spread, 0.0)
    effective_rrr = round(effective_reward / effective_risk, 2)
    return raw_risk, raw_reward, effective_risk, effective_reward, float(effective_rrr)


def _compute_pullback_entry(
    dir_label: str,
    entry: float,
    sl: float,
    pred_high: np.ndarray,
    pred_low: np.ndarray,
    safe_atr_5m: float,
) -> Optional[float]:
    """
    Вычисляет точку снайперского отката строго внутри интервала (SL, entry) / (entry, SL),
    не позволяя сжать реальный стоп лимитки ниже 65% исходного sl_dist (защита от 2.5–3x раздувания лота).
    """
    if not (entry > 0.0 and math.isfinite(sl)):
        return None

    if dir_label == "LONG" and sl < entry:
        sl_dist = entry - sl
        low_q25 = float(np.quantile(pred_low, 0.25))
        lower_bound = sl + 0.65 * sl_dist
        upper_bound = entry - 0.25 * safe_atr_5m if safe_atr_5m > 0.0 else entry - 0.10 * sl_dist
        if upper_bound < lower_bound:
            upper_bound = lower_bound
        return float(np.clip(low_q25, lower_bound, upper_bound))

    if dir_label == "SHORT" and sl > entry:
        sl_dist = sl - entry
        high_q75 = float(np.quantile(pred_high, 0.75))
        upper_bound = sl - 0.65 * sl_dist
        lower_bound = entry + 0.25 * safe_atr_5m if safe_atr_5m > 0.0 else entry + 0.10 * sl_dist
        if lower_bound > upper_bound:
            lower_bound = upper_bound
        return float(np.clip(high_q75, lower_bound, upper_bound))

    return None


def analyze_micro_ohlc(
    direction: str,
    entry_price: float,
    stop_loss: Optional[float],
    take_profit: Optional[float],
    pred_5m_df: pd.DataFrame,
    atr_5m: float,
    spread_price: float = 0.0,
) -> Dict[str, Any]:
    """
    Анализирует полный 24-свечной 5m OHLC-прогноз для снайперского входа:
    - micro_slope_atr: нормированный наклон по [entry_price, *pred_5m_close]
    - predicted_stop_hit: проверка касания зоны стопа в 5m прогнозе (±0.25 * atr_5m)
    - pullback_entry: квантильный уровень отката (q25 low / q75 high) строго внутри (SL, entry)
    - effective_risk, effective_reward, effective_rrr: R:R с учетом стоимости спреда
    """
    dir_label, _ = _normalize_direction(direction)
    entry = _safe_float(entry_price, default=0.0)
    safe_atr_5m = max(0.0, _safe_float(atr_5m, default=0.0))
    safe_spread = max(0.0, _safe_float(spread_price, default=0.0))

    raw_risk, raw_reward, eff_risk, eff_reward, eff_rrr = _compute_spread_adjusted_rrr(
        dir_label, entry, stop_loss, take_profit, safe_spread
    )
    raw_rrr = round(raw_reward / raw_risk, 2) if (raw_risk > 0.0 and raw_reward > 0.0) else 0.0
    spread_denom = max(safe_atr_5m, entry * 1e-6, 1e-12) if entry > 0.0 else max(safe_atr_5m, 1e-12)
    spread_cost_atr = safe_spread / spread_denom

    ohlc = _extract_ohlc(pred_5m_df)
    if ohlc is None or entry <= 0.0:
        return {
            "valid": False,
            "micro_slope_atr": 0.0,
            "micro_aligned": False,
            "predicted_stop_hit": False,
            "pullback_entry": None,
            "raw_risk": float(raw_risk),
            "raw_reward": float(raw_reward),
            "raw_rrr": float(raw_rrr),
            "effective_risk": float(eff_risk),
            "effective_reward": float(eff_reward),
            "effective_rrr": float(eff_rrr),
            "spread_price": float(safe_spread),
            "spread_cost_atr": float(spread_cost_atr),
            "pred_5m_high": float(entry),
            "pred_5m_low": float(entry),
            "pred_5m_close": float(entry),
        }

    pred_close, pred_high, pred_low = ohlc

    micro_series = np.concatenate(([entry], pred_close))
    x_axis = np.arange(micro_series.size, dtype=np.float64)
    raw_slope = float(np.polyfit(x_axis, micro_series, 1)[0])
    micro_slope_atr = raw_slope / max(safe_atr_5m, entry * 1e-4)

    if dir_label == "LONG":
        micro_aligned = micro_slope_atr > DEFAULT_MICRO_SLOPE_THRESHOLD
    elif dir_label == "SHORT":
        micro_aligned = micro_slope_atr < -DEFAULT_MICRO_SLOPE_THRESHOLD
    else:
        micro_aligned = False

    sl = _safe_float(stop_loss, default=float("nan"))
    min_low = float(np.min(pred_low))
    max_high = float(np.max(pred_high))

    if dir_label == "LONG" and math.isfinite(sl):
        predicted_stop_hit = bool(min_low <= sl + 0.25 * safe_atr_5m)
    elif dir_label == "SHORT" and math.isfinite(sl):
        # На Bid-свечах SHORT стоп срабатывает по Ask = Bid + spread
        short_buffer = max(0.25 * safe_atr_5m, safe_spread)
        predicted_stop_hit = bool(max_high >= sl - short_buffer)
    else:
        predicted_stop_hit = False

    pullback_entry = _compute_pullback_entry(dir_label, entry, sl, pred_high, pred_low, safe_atr_5m)

    return {
        "valid": True,
        "micro_slope_atr": float(micro_slope_atr),
        "micro_aligned": bool(micro_aligned),
        "predicted_stop_hit": bool(predicted_stop_hit),
        "pullback_entry": pullback_entry,
        "raw_risk": float(raw_risk),
        "raw_reward": float(raw_reward),
        "raw_rrr": float(raw_rrr),
        "effective_risk": float(eff_risk),
        "effective_reward": float(eff_reward),
        "effective_rrr": float(eff_rrr),
        "spread_price": float(safe_spread),
        "spread_cost_atr": float(spread_cost_atr),
        "pred_5m_high": max_high,
        "pred_5m_low": min_low,
        "pred_5m_close": float(pred_close[-1]),
    }


def compute_calibrated_confidence(
    directional_consensus: float,
    trend_r2: float,
    forecast_sharpe: float,
    mae_atr_ratio: float,
    small_base_ratio: float,
    micro_aligned: bool,
    predicted_stop_hit: bool,
    effective_rrr: float,
    min_rrr: float = 2.0,
) -> float:
    """
    Непрерывная калиброванная оценка уверенности в диапазоне [0.0, 100.0], объединяющая 5 факторов:
    1. Ансамблевый консенсус и согласованность Kronos-small / Kronos-base (до 25 б.)
    2. Качество макро-траектории: R^2, направленный Sharpe и штраф за MAE (до 35 б.)
    3. Согласованность микро-импульса 5m (+15 б.)
    4. Выживаемость стоп-лосса в 5m прогнозе (-22 б. при predicted_stop_hit)
    5. Скорректированный на спред R:R относительно min_rrr (до 25 б.)
    """
    consensus = max(0.0, min(1.0, _safe_float(directional_consensus, default=0.0)))
    sb_ratio = max(0.0, min(1.0, _safe_float(small_base_ratio, default=0.0)))
    r2 = max(0.0, min(1.0, _safe_float(trend_r2, default=0.0)))
    sharpe = max(-MAX_FORECAST_SHARPE, min(MAX_FORECAST_SHARPE, _safe_float(forecast_sharpe, default=0.0)))
    mae = max(0.0, _safe_float(mae_atr_ratio, default=0.0))
    eff_rrr = max(0.0, _safe_float(effective_rrr, default=0.0))
    min_rrr_safe = max(0.1, _safe_float(min_rrr, default=2.0))

    # 1. Консенсус и межуровневая согласованность (0 .. 25)
    consensus_factor = 13.0 * consensus + 12.0 * sb_ratio

    # 2. Чистота и стабильность траектории (<= 35, с вычетом MAE-штрафа)
    r2_pts = 18.0 * r2
    if sharpe >= 0.0:
        sharpe_pts = 17.0 * math.tanh(sharpe / 2.5)
    else:
        sharpe_pts = -8.0 * math.tanh((-sharpe) / 2.0)
    mae_penalty = 18.0 * math.tanh(mae)
    trajectory_factor = r2_pts + sharpe_pts - mae_penalty

    # 3. Подтверждение микро-импульса 5m (0 или 15)
    micro_factor = 15.0 if bool(micro_aligned) else 0.0

    # 4. Штраф за прогнозируемое выбивание стоп-лосса на 5m (0 или -22)
    stop_penalty = 22.0 if bool(predicted_stop_hit) else 0.0

    # 5. Качество spread-adjusted R:R относительно порога min_rrr (0 .. 25)
    if eff_rrr < min_rrr_safe:
        rrr_factor = 12.0 * (eff_rrr / min_rrr_safe)
    else:
        rrr_factor = 12.0 + 13.0 * math.tanh((eff_rrr - min_rrr_safe) / max(min_rrr_safe, 1.0))

    total = consensus_factor + trajectory_factor + micro_factor - stop_penalty + rrr_factor
    return float(max(0.0, min(100.0, total)))
