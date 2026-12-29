"""Small helpers shared by every module."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

SEED = 42


def jsonable(value: Any) -> Any:
    """Convert numpy/pandas values to plain JSON types. NaN and inf become None."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(value))
    return value if isinstance(value, str) else str(value)


def fmt(value: Any, digits: int = 3) -> str:
    """Format a number for a sentence."""
    if value is None:
        return "n/a"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return f"{value:,}"
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(value):
            return "n/a"
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        if float(value).is_integer():
            return f"{value:.0f}"
        return f"{value:.{digits}g}" if abs(value) < 0.001 else f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return str(value)


def pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def is_textual(series: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


class AgentError(ValueError):
    """A problem the user can fix. The message is shown to them as written."""
