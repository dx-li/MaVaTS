"""Structured JSON serialization and compact summaries for MaVaTS results.

Provides uniform conversion of every ``*Result`` dataclass into JSON-safe
dictionaries, JSON strings, and compact human/agent summaries. By default
(``include_arrays=False``), NumPy arrays are summarized by shape, dtype,
extrema, and Frobenius norm so diagnostic output stays concise.
"""

from __future__ import annotations

import dataclasses
import json
from abc import ABC
from typing import Any

import numpy as np

_SCALAR_DIAGNOSTIC_PROPERTIES = (
    "order",
    "ar_order",
    "ma_order",
    "difference_lags",
    "ranks",
    "rank",
    "cointegration_rank",
    "orders",
    "converged",
    "n_iter",
    "objective",
    "log_likelihood",
    "spectral_radius",
    "is_stable",
    "mse",
    "mean_entrywise_coverage",
    "mean_frobenius_coverage",
    "complete",
    "active_bounds",
    "covariance_regularized",
)

_PRIORITY_SUMMARY_KEYS = (
    "method",
    "criterion",
    "dynamics",
    "order",
    "ar_order",
    "ma_order",
    "ranks",
    "rank",
    "envelope_dims",
    "cointegration_rank",
    "converged",
    "n_iter",
    "stop_reason",
    "stopping_reason",
    "spectral_radius",
    "is_stable",
    "objective",
    "log_likelihood",
    "mse",
    "threshold",
    "statistic",
    "pvalue",
    "degrees_of_freedom",
    "alpha",
    "horizon",
    "mean_entrywise_coverage",
    "mean_frobenius_coverage",
    "critical_value",
    "alarm",
    "compatible",
    "complete",
)


def _clean_float(value: float) -> float | str:
    if np.isfinite(value):
        return float(value)
    if np.isnan(value):
        return "nan"
    return "inf" if value > 0 else "-inf"


def _array_descriptor(arr: np.ndarray) -> dict[str, Any]:
    desc: dict[str, Any] = {
        "shape": [int(dim) for dim in arr.shape],
        "dtype": str(arr.dtype),
    }
    if arr.size == 0 or arr.dtype.kind not in "biuf":
        return desc
    if arr.dtype.kind == "b":
        flat = arr.astype(float, copy=False).ravel()
        desc["min"] = int(np.min(arr))
        desc["max"] = int(np.max(arr))
        desc["frobenius_norm"] = float(np.linalg.norm(flat))
        desc["true_count"] = int(np.sum(arr))
        return desc
    finite_mask = np.isfinite(arr)
    if np.any(finite_mask):
        finite = arr[finite_mask].astype(float, copy=False)
        desc["min"] = _clean_float(float(np.min(finite)))
        desc["max"] = _clean_float(float(np.max(finite)))
        desc["frobenius_norm"] = _clean_float(float(np.linalg.norm(finite.ravel())))
    else:
        desc["min"] = None
        desc["max"] = None
        desc["frobenius_norm"] = None
    nonfinite = int(arr.size - int(np.sum(finite_mask)))
    if nonfinite:
        desc["n_nonfinite"] = nonfinite
    return desc


def _sanitize_nested_list(value: Any) -> Any:
    if isinstance(value, list):
        return [_sanitize_nested_list(item) for item in value]
    if isinstance(value, float):
        return _clean_float(value)
    if isinstance(value, np.floating):
        return _clean_float(float(value))
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


def _serialize_value(value: Any, *, include_arrays: bool, depth: int = 0) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return _clean_float(value)
    if isinstance(value, np.generic):
        return _serialize_value(
            value.item(), include_arrays=include_arrays, depth=depth
        )
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _serialize_value(
                value.item(), include_arrays=include_arrays, depth=depth
            )
        if include_arrays:
            return _sanitize_nested_list(value.tolist())
        return _array_descriptor(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        if depth >= 4:
            return {"result_type": type(value).__name__}
        return _serialize_dataclass(
            value, include_arrays=include_arrays, depth=depth + 1
        )
    if isinstance(value, dict):
        return {
            str(k): _serialize_value(v, include_arrays=include_arrays, depth=depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _serialize_value(v, include_arrays=include_arrays, depth=depth + 1)
            for v in value
        ]
    return repr(value)


def _is_scalar_json(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, np.generic):
        return True
    if isinstance(value, (list, tuple)) and len(value) <= 8:
        return all(
            isinstance(x, (bool, int, float, str, type(None), np.generic))
            for x in value
        )
    return False


def _serialize_dataclass(
    result: Any, *, include_arrays: bool, depth: int = 0
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "result_type": type(result).__name__,
        "module": type(result).__module__,
    }
    field_names: set[str] = set()
    for field in dataclasses.fields(result):
        if field.name.startswith("_"):
            continue
        field_names.add(field.name)
        payload[field.name] = _serialize_value(
            getattr(result, field.name),
            include_arrays=include_arrays,
            depth=depth,
        )
    for prop in _SCALAR_DIAGNOSTIC_PROPERTIES:
        if prop in field_names:
            continue
        if not hasattr(type(result), prop):
            continue
        try:
            val = getattr(result, prop)
        except Exception:
            continue
        if callable(val):
            continue
        if isinstance(val, np.ndarray) and val.ndim > 0 and not include_arrays:
            if val.size <= 8 and val.ndim == 1:
                payload[prop] = _sanitize_nested_list(val.tolist())
            continue
        if _is_scalar_json(val):
            payload[prop] = _serialize_value(
                val, include_arrays=include_arrays, depth=depth
            )
    return payload


def _format_scalar(value: Any) -> str:
    if isinstance(value, float):
        if not np.isfinite(value):
            return str(value)
        return f"{value:.4g}"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(_format_scalar(v) for v in value) + ")"
    return repr(value) if isinstance(value, str) else str(value)


def _short_repr_value(value: Any) -> str:
    if isinstance(value, np.ndarray):
        shape = ",".join(str(d) for d in value.shape)
        return f"ndarray({shape})"
    if isinstance(value, np.generic):
        return _format_scalar(value.item())
    if isinstance(value, (list, tuple)):
        if not value:
            return "[]" if isinstance(value, list) else "()"
        if all(isinstance(x, np.ndarray) for x in value):
            shapes = ", ".join(_short_repr_value(x) for x in value[:3])
            suffix = ", ..." if len(value) > 3 else ""
            return f"[{shapes}{suffix}]"
        if len(value) <= 4 and all(
            isinstance(x, (int, float, bool, str, type(None), np.generic))
            for x in value
        ):
            return _format_scalar(value)
        return f"{type(value).__name__}(len={len(value)})"
    if isinstance(value, dict):
        return f"dict(len={len(value)})"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return f"{type(value).__name__}(...)"
    return _format_scalar(value)


def _compact_repr(result: Any) -> str:
    if not dataclasses.is_dataclass(result) or isinstance(result, type):
        return object.__repr__(result)
    parts: list[str] = []
    seen: set[str] = set()
    # First include high-signal scalar diagnostics (fields or safe properties).
    for key in _PRIORITY_SUMMARY_KEYS:
        if len(parts) >= 6:
            break
        if not hasattr(result, key):
            continue
        try:
            val = getattr(result, key)
        except Exception:
            continue
        if callable(val) or isinstance(val, np.ndarray):
            continue
        if _is_scalar_json(val) and val is not None:
            parts.append(f"{key}={_short_repr_value(val)}")
            seen.add(key)
    # Then show shapes of the first few public array / dataclass fields.
    array_parts: list[str] = []
    for field in dataclasses.fields(result):
        if field.name.startswith("_") or field.name in seen:
            continue
        val = getattr(result, field.name)
        if isinstance(val, np.ndarray) or (
            isinstance(val, (list, tuple)) and val and isinstance(val[0], np.ndarray)
        ):
            array_parts.append(f"{field.name}={_short_repr_value(val)}")
        elif dataclasses.is_dataclass(val) and not isinstance(val, type):
            array_parts.append(f"{field.name}={type(val).__name__}(...)")
        elif len(parts) + len(array_parts) < 5 and val is not None:
            array_parts.append(f"{field.name}={_short_repr_value(val)}")
        if len(array_parts) >= 3:
            break
    parts.extend(array_parts)
    return f"{type(result).__name__}({', '.join(parts)})"


def result_to_dict(result: Any, include_arrays: bool = False) -> dict[str, Any]:
    """Convert a MaVaTS result dataclass to a JSON-serializable dictionary.

    Parameters
    ----------
    result : dataclass
        Any fitted, selection, inference, monitoring, or uncertainty result
        returned by ``mavats``.
    include_arrays : bool, default False
        When False, NumPy arrays are encoded as compact descriptors containing
        ``shape``, ``dtype``, ``min``, ``max``, and ``frobenius_norm``. When
        True, arrays are expanded via ``.tolist()``.

    Returns
    -------
    dict
        JSON-serializable dictionary with ``result_type``, ``module``, public
        fields, and safe scalar diagnostic properties.

    References
    ----------
    Software serialization utility for results returned by estimators indexed
    in ``docs/citations.md`` (e.g. Chen, Xiao and Yang 2021,
    https://doi.org/10.1016/j.jeconom.2020.07.015). Cite the underlying
    estimator that produced ``result``.
    """
    if dataclasses.is_dataclass(result) and not isinstance(result, type):
        return _serialize_dataclass(result, include_arrays=include_arrays)
    if hasattr(result, "state_dict") and callable(result.state_dict):
        return {
            "result_type": type(result).__name__,
            "module": type(result).__module__,
            "state": _serialize_value(
                result.state_dict(), include_arrays=include_arrays
            ),
        }
    raise TypeError(
        f"result_to_dict expects a MaVaTS result dataclass, got {type(result).__name__}"
    )


def result_to_json(
    result: Any, include_arrays: bool = False, indent: int | None = None
) -> str:
    """Serialize a MaVaTS result dataclass to a strict RFC-8259 JSON string.

    Parameters
    ----------
    result : dataclass
        Any result object returned by ``mavats``.
    include_arrays : bool, default False
        If False, NumPy arrays are represented as compact shape/norm
        descriptors; if True, arrays are serialized as nested JSON lists.
    indent : int, optional
        Indentation passed to :func:`json.dumps`.

    Returns
    -------
    str
        Strict JSON string (``allow_nan=False``).

    References
    ----------
    Software serialization utility for results returned by estimators indexed
    in ``docs/citations.md`` (e.g. Chen, Xiao and Yang 2021,
    https://doi.org/10.1016/j.jeconom.2020.07.015). Cite the underlying
    estimator that produced ``result``.
    """
    payload = result_to_dict(result, include_arrays=include_arrays)
    return json.dumps(payload, indent=indent, allow_nan=False)


def summarize_result(result: Any) -> str:
    """Return a concise multi-line text summary of a MaVaTS result object.

    Parameters
    ----------
    result : dataclass
        Any result object returned by ``mavats``.

    Returns
    -------
    str
        Human- and agent-readable diagnostic summary without raw array dumps.

    References
    ----------
    Software diagnostic summary utility for results returned by estimators
    indexed in ``docs/citations.md`` (e.g. Chen, Xiao and Yang 2021,
    https://doi.org/10.1016/j.jeconom.2020.07.015). Cite the underlying
    estimator that produced ``result``.
    """
    data = result_to_dict(result, include_arrays=False)
    title = data.get("result_type", type(result).__name__)
    header_extras = []
    for k in ("method", "criterion", "dynamics"):
        if k in data and data[k] is not None:
            header_extras.append(f"{k}={data[k]}")
    lines = [f"{title} ({', '.join(header_extras)})" if header_extras else title]
    shown = {"result_type", "module", "method", "criterion", "dynamics"}
    scalars: list[str] = []
    for key in _PRIORITY_SUMMARY_KEYS:
        if key in shown or key not in data:
            continue
        val = data[key]
        if val is None or isinstance(val, dict):
            continue
        scalars.append(f"{key}={_format_scalar(val)}")
        shown.add(key)
    if scalars:
        lines.append("  diagnostics: " + ", ".join(scalars))

    array_lines: list[str] = []
    for key, val in data.items():
        if key in shown:
            continue
        if isinstance(val, dict) and "shape" in val and "dtype" in val:
            norm = val.get("frobenius_norm")
            norm_str = f", ||.||_F={norm:.4g}" if isinstance(norm, (int, float)) else ""
            array_lines.append(
                f"  {key}: shape={tuple(val['shape'])}, dtype={val['dtype']}{norm_str}"
            )
        elif (
            isinstance(val, list)
            and val
            and all(isinstance(x, dict) and "shape" in x for x in val)
        ):
            shapes = ", ".join(str(tuple(x["shape"])) for x in val[:4])
            suffix = ", ..." if len(val) > 4 else ""
            array_lines.append(f"  {key}: [{shapes}{suffix}]")
    lines.extend(array_lines[:6])
    if len(array_lines) > 6:
        lines.append(f"  ... ({len(array_lines) - 6} more array fields)")

    nested = getattr(result, "result", None)
    if nested is not None and dataclasses.is_dataclass(nested):
        nested_lines = summarize_result(nested).splitlines()
        lines.append("  selected_fit:")
        lines.extend("    " + ln for ln in nested_lines[:4])
    return "\n".join(lines)


class MaVaTSResult(ABC):
    """Mixin and abstract base interface shared by MaVaTS result dataclasses.

    Provides uniform ``to_dict()``, ``to_json()``, ``summary()``, and concise
    ``__repr__()`` methods without altering dataclass initialization signatures.
    """

    def to_dict(self, include_arrays: bool = False) -> dict[str, Any]:
        """Serialize this result to a JSON-compatible dictionary."""
        return result_to_dict(self, include_arrays=include_arrays)

    def to_json(self, include_arrays: bool = False, indent: int | None = None) -> str:
        """Serialize this result to a strict JSON string."""
        return result_to_json(self, include_arrays=include_arrays, indent=indent)

    def summary(self) -> str:
        """Return a concise plain-text diagnostic summary of this result."""
        return summarize_result(self)

    def __repr__(self) -> str:
        return _compact_repr(self)


def _attach_result_interface(classes: tuple[type, ...] | list[type]) -> None:
    """Attach MaVaTSResult serialization and compact repr to result dataclasses."""
    for cls in classes:
        if not dataclasses.is_dataclass(cls):
            continue
        cls.to_dict = MaVaTSResult.to_dict
        cls.to_json = MaVaTSResult.to_json
        cls.summary = MaVaTSResult.summary
        cls.__repr__ = MaVaTSResult.__repr__
        MaVaTSResult.register(cls)
