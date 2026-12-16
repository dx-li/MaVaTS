"""Command-line interface for discovering, inspecting, and fitting MaVaTS models.

Subcommands:
    mavats methods [--task ...] [--data-kind ...] [--robust] [--json]
    mavats describe <method> [--json]
    mavats fit <method> <input_path> [--key KEY] [--params JSON] [--horizon N] [--output PATH] [--json]
    mavats doctor [--json]
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy

from . import __version__
from .registry import _BY_NAME, _resolve_callable, describe_method, list_methods
from .serialization import (
    _array_descriptor,
    _sanitize_nested_list,
    result_to_dict,
    summarize_result,
)


def _load_array(path: Path, key: str | None = None) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.asarray(np.load(path, allow_pickle=False), dtype=float)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if not archive.files:
                raise ValueError(f"NPZ archive {path} contains no arrays")
            selected = key if key is not None else archive.files[0]
            if selected not in archive.files:
                raise KeyError(
                    f"Key {selected!r} not found in {path}; available keys: {archive.files}"
                )
            return np.asarray(archive[selected], dtype=float)
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            if key is not None:
                if key not in payload:
                    raise KeyError(
                        f"Key {key!r} not found in {path}; available keys: {sorted(payload)}"
                    )
                payload = payload[key]
            elif "observations" in payload:
                payload = payload["observations"]
            elif "data" in payload:
                payload = payload["data"]
            else:
                raise ValueError(
                    f"JSON object in {path} requires --key or an 'observations'/'data' field"
                )
        return np.asarray(payload, dtype=float)
    raise ValueError(
        f"Unsupported input format {suffix!r} for {path}; expected .npy, .npz, or .json"
    )


def _compute_forecast(result: Any, horizon: int) -> np.ndarray:
    target = result
    if not hasattr(target, "forecast") and hasattr(target, "result"):
        target = target.result
    if hasattr(target, "forecast") and callable(target.forecast):
        return np.asarray(target.forecast(horizon), dtype=float)
    if (
        horizon == 1
        and hasattr(target, "forecast_one")
        and callable(target.forecast_one)
    ):
        fc = target.forecast_one()
        if hasattr(fc, "row_covariance"):
            return np.asarray(fc.row_covariance, dtype=float)
    raise ValueError(
        f"Result type {type(result).__name__} does not support forecasting"
    )


def _formal_summary() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    formal_dir = repo_root / "formal" / "MaVaTSFormal"
    if not formal_dir.is_dir():
        return {
            "available": False,
            "module_count": 0,
            "modules": [],
            "theorem_count": 0,
        }
    modules = sorted(p.stem for p in formal_dir.glob("*.lean"))
    theorem_count = 0
    for lean_file in sorted(formal_dir.glob("*.lean")):
        text = lean_file.read_text(encoding="utf-8")
        theorem_count += len(re.findall(r"^\s*theorem\s+", text, flags=re.MULTILINE))
    return {
        "available": True,
        "module_count": len(modules),
        "modules": modules,
        "theorem_count": theorem_count,
    }


def _cmd_methods(args: argparse.Namespace) -> int:
    robust_filter = True if args.robust else None
    methods = list_methods(
        task=args.task, data_kind=args.data_kind, robust=robust_filter
    )
    if args.json:
        print(json.dumps(methods, indent=2, allow_nan=False))
        return 0
    if not methods:
        print("No matching methods found.")
        return 0
    name_w = max(len(m["name"]) for m in methods)
    task_w = max(len(m["task"]) for m in methods)
    kind_w = max(len(m["data_kind"]) for m in methods)
    header = (
        f"{'METHOD':<{name_w}}  {'TASK':<{task_w}}  {'DATA':<{kind_w}}  "
        f"{'ROBUST':<6}  SUMMARY"
    )
    print(header)
    print("-" * min(len(header) + 30, 110))
    for m in methods:
        rob = "yes" if m["robust"] else "no"
        print(
            f"{m['name']:<{name_w}}  {m['task']:<{task_w}}  {m['data_kind']:<{kind_w}}  "
            f"{rob:<6}  {m['summary']}"
        )
    return 0


def _cmd_describe(args: argparse.Namespace) -> int:
    try:
        info = describe_method(args.method)
    except KeyError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(info, indent=2, allow_nan=False))
        return 0
    print(f"{info['name']} ({info['canonical_name']})")
    print(
        f"  task:       {info['task']} | data_kind: {info['data_kind']} | robust: {info['robust']}"
    )
    print(f"  equation:   {info['equation']}")
    print(f"  summary:    {info['summary']}")
    print(f"  citations:  {', '.join(info['citation_keys'])}")
    print(f"  signature:  {info['signature']}")
    print("  parameters:")
    for p in info["parameters"]:
        if p["has_default"]:
            default_str = f" = {p['default']!r}"
        elif p["required"]:
            default_str = " (required)"
        else:
            default_str = ""
        print(f"    - {p['name']}{default_str}")
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    spec = _BY_NAME.get(args.method)
    if spec is None:
        print(
            f"Unknown method {args.method!r}. Run 'mavats methods' to list registered methods.",
            file=sys.stderr,
        )
        return 2
    input_path = Path(args.input_path)
    if not input_path.is_file():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 2
    try:
        data = _load_array(input_path, key=args.key)
    except Exception as exc:
        print(f"Failed to load input {input_path}: {exc}", file=sys.stderr)
        return 2
    try:
        params = json.loads(args.params) if args.params else {}
        if not isinstance(params, dict):
            raise ValueError("--params must decode to a JSON object")
    except Exception as exc:
        print(f"Invalid --params JSON: {exc}", file=sys.stderr)
        return 2

    target = _resolve_callable(spec)
    try:
        result = target(data, **params)
    except Exception as exc:
        print(f"Estimation failed for {args.method}: {exc}", file=sys.stderr)
        return 1

    forecast_arr = None
    if args.horizon is not None:
        if args.horizon <= 0:
            print("--horizon must be a positive integer", file=sys.stderr)
            return 2
        try:
            forecast_arr = _compute_forecast(result, args.horizon)
        except Exception as exc:
            print(f"Forecast failed for {args.method}: {exc}", file=sys.stderr)
            return 1

    payload: dict[str, Any] = {
        "method": args.method,
        "input_shape": [int(d) for d in data.shape],
        "params": params,
        "result": result_to_dict(result, include_arrays=args.include_arrays),
    }
    if forecast_arr is not None:
        payload["forecast"] = {
            **_array_descriptor(forecast_arr),
            "values": _sanitize_nested_list(forecast_arr.tolist()),
        }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".npz":
            arrays: dict[str, np.ndarray] = {}
            for attr in ("fitted_values", "residuals", "signal", "factors", "mean"):
                val = getattr(result, attr, None)
                if isinstance(val, np.ndarray):
                    arrays[attr] = val
            if forecast_arr is not None:
                arrays["forecast"] = forecast_arr
            np.savez_compressed(out_path, **arrays)
        else:
            out_path.write_text(
                json.dumps(payload, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

    if args.json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(summarize_result(result))
        if forecast_arr is not None:
            desc = _array_descriptor(forecast_arr)
            print(
                f"  forecast: shape={tuple(desc['shape'])}, "
                f"min={desc.get('min')}, max={desc.get('max')}"
            )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    formal = _formal_summary()
    info = {
        "mavats_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "registered_methods": len(list_methods()),
        "formal_modules": formal["module_count"],
        "formal_theorems": formal["theorem_count"],
        "formal_module_names": formal["modules"],
    }
    if args.json:
        print(json.dumps(info, indent=2, allow_nan=False))
        return 0
    print(f"MaVaTS {info['mavats_version']}")
    print(f"  Python:             {info['python_version']}")
    print(f"  NumPy:              {info['numpy_version']}")
    print(f"  SciPy:              {info['scipy_version']}")
    print(f"  Registered methods: {info['registered_methods']}")
    if formal["available"]:
        print(
            f"  Lean 4 formal:      {info['formal_modules']} modules "
            f"({info['formal_theorems']} theorems)"
        )
    else:
        print("  Lean 4 formal:      not bundled in wheel")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mavats",
        description="MaVaTS: matrix- and tensor-valued time series CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_methods = sub.add_parser("methods", help="List registered MaVaTS methods")
    p_methods.add_argument("--task", help="Filter by task category")
    p_methods.add_argument(
        "--data-kind",
        choices=("matrix", "tensor", "matrix_or_tensor"),
        help="Filter by data modality",
    )
    p_methods.add_argument(
        "--robust", action="store_true", help="Show only outlier-robust methods"
    )
    p_methods.add_argument(
        "--json", action="store_true", help="Emit structured JSON output"
    )
    p_methods.set_defaults(func=_cmd_methods)

    p_desc = sub.add_parser("describe", help="Show schema and signature of a method")
    p_desc.add_argument("method", help="Registered method name (e.g. fit_mar)")
    p_desc.add_argument(
        "--json", action="store_true", help="Emit structured JSON output"
    )
    p_desc.set_defaults(func=_cmd_describe)

    p_fit = sub.add_parser("fit", help="Fit a registered method on a data file")
    p_fit.add_argument("method", help="Registered method name (e.g. fit_mar)")
    p_fit.add_argument(
        "input_path", help="Path to .npy, .npz, or .json time-series array"
    )
    p_fit.add_argument("--key", help="Array key for .npz or JSON object inputs")
    p_fit.add_argument(
        "--params", help="JSON object of keyword arguments passed to the method"
    )
    p_fit.add_argument(
        "--horizon",
        type=int,
        help="Optional forecast horizon (calls .forecast(horizon) when supported)",
    )
    p_fit.add_argument(
        "--output", help="Optional output path (.json or .npz) to write results"
    )
    p_fit.add_argument(
        "--include-arrays",
        action="store_true",
        help="Include full array values instead of compact descriptors in JSON",
    )
    p_fit.add_argument(
        "--json", action="store_true", help="Emit structured JSON output"
    )
    p_fit.set_defaults(func=_cmd_fit)

    p_doc = sub.add_parser("doctor", help="Print environment and package diagnostics")
    p_doc.add_argument(
        "--json", action="store_true", help="Emit structured JSON output"
    )
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``mavats`` command-line interface.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code (0 on success).

    References
    ----------
    Command-line entrypoint for estimators indexed in ``docs/citations.md``
    (e.g. Chen, Xiao and Yang 2021,
    https://doi.org/10.1016/j.jeconom.2020.07.015). Cite the underlying
    estimator invoked via ``mavats fit``.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
