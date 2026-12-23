import importlib.machinery
import importlib.util
import sys
import types


def _ensure_yfinance_stub() -> None:
    """Install a lightweight yfinance stub with a valid __spec__ when yfinance is absent."""
    if "yfinance" in sys.modules:
        mod = sys.modules["yfinance"]
        if getattr(mod, "__spec__", None) is None:
            mod.__spec__ = importlib.machinery.ModuleSpec("yfinance", loader=None)
        return
    if importlib.util.find_spec("yfinance") is None:
        stub = types.ModuleType("yfinance")
        stub.__spec__ = importlib.machinery.ModuleSpec("yfinance", loader=None)
        sys.modules["yfinance"] = stub


_ensure_yfinance_stub()
