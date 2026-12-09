import math
from typing import Any
import numpy as np


def sanitize_for_json(obj: Any) -> Any:
    """
    Рекурсивно преобразует numpy-типы и невалидные float (NaN/Inf)
    в JSON-совместимые Python-объекты.
    """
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
