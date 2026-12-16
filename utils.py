import math
from datetime import date, datetime
from pathlib import Path
from typing import Any
import numpy as np

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None


def sanitize_for_json(obj: Any) -> Any:
    """
    Рекурсивно преобразует numpy/pandas/datetime/Path-типы и невалидные float (NaN/Inf)
    в JSON-совместимые Python-объекты.
    """
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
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
    if pd is not None:
        if isinstance(obj, pd.DataFrame):
            return sanitize_for_json(obj.to_dict(orient="records"))
        if isinstance(obj, pd.Series):
            return sanitize_for_json(obj.tolist())
        if isinstance(obj, pd.Timestamp):
            return None if pd.isna(obj) else obj.isoformat()
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    return obj
