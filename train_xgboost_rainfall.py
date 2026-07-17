"""Reusable XGBoost rainfall workflow used by the notebook and command line.

The module owns preprocessing, lag construction, fold-based scaling,
TimeSeriesSplit evaluation, hyperparameter search, and artifact writing.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import random
import subprocess
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).with_name(".matplotlib_cache")))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# 0. Imports, constants, and global settings
# =============================================================================

DEFAULT_DATA_PATH = Path(__file__).with_name("sample_weather_data.csv")
DEFAULT_DATE_COL = "DATA TIMESTAMP"
DEFAULT_TARGET_COL = "RAINFALL 24H MM"
DEFAULT_N_SPLITS = 10
DEFAULT_XGBOOST_OBJECTIVE = "reg:squarederror"
NORMALIZED_MAAPE_PERCENT_SCALE = 100.0 / (np.pi / 2.0)
METRIC_DISPLAY_DECIMALS = 4
NORMALIZED_DISPLAY_DECIMALS = 4
SOURCE_DECIMAL_PLACES = {
    "TEMPERATURE AVG C": 3,
    "RAINFALL 24H MM": 1,
    "SUNSHINE 24H H": 1,
    "QFF 24H MEAN MB": 1,
    "REL HUMIDITY AVG PC": 2,
    "WIND SPEED 24H MEAN MS": 1,
    "EVAPORATION MM": 1,
}
DEFAULT_KEEP_RUNS = 1
BASE_SCORE_TRAIN_MEAN = "train_mean"
DEFAULT_DEVICE = "cpu"
DEFAULT_SEARCH_WORKERS = -1


# =============================================================================
# 1. Runtime bootstrap and warning handling
# =============================================================================

def configure_warning_filters() -> None:
    """Hide known non-critical noise after the code handles the cause."""
    warnings.filterwarnings(
        "ignore",
        message=".*Falling back to prediction using DMatrix due to mismatched devices.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=".*CUDA path could not be detected.*",
        category=UserWarning,
    )


configure_warning_filters()


# =============================================================================
# 2. CLI configuration and validation
# =============================================================================

def parse_base_score(value: str) -> float | str | None:
    normalized = str(value).strip().lower()
    if normalized in {"none", "default", "xgboost_default"}:
        return None
    if normalized in {BASE_SCORE_TRAIN_MEAN, "mean_train"}:
        return BASE_SCORE_TRAIN_MEAN
    try:
        return float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--base-score must be a number, 'none', or 'train_mean'."
        ) from exc


def parse_args() -> argparse.Namespace:
    """Build the command-line interface for the XGBoost rainfall workflow."""
    parser = argparse.ArgumentParser(
        description=(
            "Rainfall prediction with XGBoost regression, lag 1, "
            "TimeSeriesSplit cross-validation, Normalized MAAPE (%), "
            "and XGBoost hyperparameter grid search."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--date-col", default=DEFAULT_DATE_COL)
    parser.add_argument("--target-col", default=DEFAULT_TARGET_COL)
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS)
    parser.add_argument(
        "--colsample-bytree",
        nargs="+",
        type=float,
        default=[0.6, 0.8, 1.0],
        help="Column subsampling ratio for each tree.",
    )
    parser.add_argument(
        "--learning-rates",
        nargs="+",
        type=float,
        default=[0.05, 0.1, 0.3],
        help="Boosting learning rates to test.",
    )
    parser.add_argument(
        "--max-depths",
        nargs="+",
        type=int,
        default=[4, 6, 8],
        help="Maximum tree depths to test.",
    )
    parser.add_argument(
        "--n-estimators",
        nargs="+",
        type=int,
        default=[100, 300, 500],
        help="Number of boosted trees to test.",
    )
    parser.add_argument(
        "--subsamples",
        nargs="+",
        type=float,
        default=[0.6, 0.8, 1.0],
        help="Row subsampling ratios to test.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help=(
            "Number of CPU threads used by XGBoost. Leave unset for the "
            "XGBoost default, or use -1 to request all available threads."
        ),
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu"],
        default=DEFAULT_DEVICE,
        help=(
            "Compute device. 'auto' keeps the public default on CPU, 'cpu' "
            "explicitly requests CPU, and 'gpu' requests CUDA through "
            "XGBoost's device='cuda' setting."
        ),
    )
    parser.add_argument(
        "--search-workers",
        type=int,
        default=DEFAULT_SEARCH_WORKERS,
        help=(
            "Independent grid combinations evaluated in parallel. Use -1 "
            "to use every logical CPU thread."
        ),
    )
    parser.add_argument(
        "--tree-method",
        choices=["auto", "exact", "approx", "hist"],
        default="auto",
        help=(
            "XGBoost tree construction method. Use 'exact' for small manual "
            "calculation checks, 'hist' for histogram-based training, or "
            "'auto' for XGBoost's default behavior. GPU mode in this workflow "
            "requires 'hist'."
        ),
    )
    parser.add_argument(
        "--base-score",
        type=parse_base_score,
        default=None,
        help=(
            "Initial prediction score before boosted trees. Use a number for a "
            "fixed value, 'train_mean' to use each TimeSeriesSplit fold's "
            "mean normalized training target, or leave unset to use XGBoost's "
            "default/automatic base score."
        ),
    )
    parser.add_argument(
        "--reg-lambda",
        type=float,
        default=None,
        help="L2 regularization term on leaf weights. Leave unset for XGBoost default.",
    )
    parser.add_argument(
        "--reg-alpha",
        type=float,
        default=None,
        help="L1 regularization term on leaf weights. Leave unset for XGBoost default.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Minimum split loss. Leave unset for XGBoost default.",
    )
    parser.add_argument(
        "--min-child-weight",
        type=float,
        default=None,
        help="Minimum child weight. Leave unset for XGBoost default.",
    )
    parser.add_argument(
        "--max-bin",
        type=int,
        default=None,
        help="Maximum number of histogram bins used by hist/approx methods.",
    )
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--keep-runs",
        type=int,
        default=DEFAULT_KEEP_RUNS,
        help="Number of latest completed output run folders to keep.",
    )
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Show the actual vs predicted plot for the best model after training.",
    )
    parser.add_argument(
        "--zero-codes",
        "--missing-codes",
        dest="zero_codes",
        nargs="+",
        type=float,
        default=[8888.0, 9999.0],
        help=(
            "Special missing/unmeasured codes. In X variables these codes are "
            "treated as missing values and linearly interpolated; in the "
            "rainfall target they are replaced with 0."
        ),
    )
    parser.add_argument(
        "--no-target-history",
        dest="include_target_history",
        action="store_false",
        help=(
            "Use only X variables except rainfall in the previous day. "
            "By default, historical rainfall is also included as a lag feature."
        ),
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Check preprocessing and data shapes without running XGBoost.",
    )
    parser.set_defaults(include_target_history=True)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.lag < 1:
        raise ValueError("--lag must be at least 1.")
    if args.n_splits < 2:
        raise ValueError("--n-splits must be at least 2.")
    if any(value <= 0 or value > 1 for value in args.colsample_bytree):
        raise ValueError("--colsample-bytree values must be in the range (0, 1].")
    if any(value <= 0 for value in args.learning_rates):
        raise ValueError("--learning-rates must contain positive values.")
    if any(value < 1 for value in args.max_depths):
        raise ValueError("--max-depths must contain positive values.")
    if any(value < 1 for value in args.n_estimators):
        raise ValueError("--n-estimators must contain positive values.")
    if any(value <= 0 or value > 1 for value in args.subsamples):
        raise ValueError("--subsamples values must be in the range (0, 1].")
    if getattr(args, "n_jobs", -1) == 0:
        raise ValueError("--n-jobs must not be 0. Use -1 for all available threads.")
    if getattr(args, "search_workers", DEFAULT_SEARCH_WORKERS) == 0 or getattr(
        args, "search_workers", DEFAULT_SEARCH_WORKERS
    ) < -1:
        raise ValueError("--search-workers must be -1 or a positive integer.")
    if getattr(args, "device", "auto") not in {"auto", "cpu", "gpu"}:
        raise ValueError("--device must be one of: auto, cpu, gpu.")
    if getattr(args, "tree_method", "auto") not in {"auto", "exact", "approx", "hist"}:
        raise ValueError("--tree-method must be one of: auto, exact, approx, hist.")
    if getattr(args, "device", "auto") == "gpu" and args.tree_method != "hist":
        raise ValueError(
            "device='gpu' requires tree_method='hist' in this workflow so "
            "XGBoost can use CUDA/CuPy consistently. Use device='cpu' for "
            "manual checks with tree_method='exact'."
        )
    if getattr(args, "device", DEFAULT_DEVICE) == "gpu" and getattr(
        args, "search_workers", 1
    ) not in {-1, 1}:
        raise ValueError(
            "GPU mode accepts --search-workers -1 (automatic) or 1."
        )
    base_score = getattr(args, "base_score", None)
    if isinstance(base_score, str) and base_score != BASE_SCORE_TRAIN_MEAN:
        raise ValueError("--base-score must be a number, None, or 'train_mean'.")
    if isinstance(base_score, (int, float)) and not np.isfinite(float(base_score)):
        raise ValueError("--base-score must be finite when set to a number.")
    optional_non_negative = {
        "--reg-lambda": getattr(args, "reg_lambda", None),
        "--reg-alpha": getattr(args, "reg_alpha", None),
        "--gamma": getattr(args, "gamma", None),
        "--min-child-weight": getattr(args, "min_child_weight", None),
    }
    for option_name, option_value in optional_non_negative.items():
        if option_value is not None and option_value < 0:
            raise ValueError(f"{option_name} must be non-negative when set.")
    if getattr(args, "max_bin", None) is not None and args.max_bin < 2:
        raise ValueError("--max-bin must be at least 2 when set.")
    if args.keep_runs < 1:
        raise ValueError("--keep-runs must be at least 1.")


# =============================================================================
# 3. Reproducibility and compute-device helpers
# =============================================================================

def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def xgboost_device_params(
    device: str = "auto",
    tree_method: str = "auto",
) -> dict[str, str]:
    requested_device = str(device).lower()
    if requested_device not in {"auto", "cpu", "gpu"}:
        raise ValueError("device must be one of: auto, cpu, gpu.")
    selected_tree_method = str(tree_method).lower()
    if selected_tree_method not in {"auto", "exact", "approx", "hist"}:
        raise ValueError("tree_method must be one of: auto, exact, approx, hist.")

    params = {"tree_method": selected_tree_method}
    if requested_device == "gpu":
        if selected_tree_method != "hist":
            raise ValueError("device='gpu' requires tree_method='hist'.")
        params["device"] = "cuda"
        return params
    if requested_device == "cpu":
        params["device"] = "cpu"
        return params
    return params


def effective_xgboost_device(device: str = "auto") -> str:
    requested_device = str(device).lower()
    if requested_device not in {"auto", "cpu", "gpu"}:
        raise ValueError("device must be one of: auto, cpu, gpu.")
    if requested_device == "auto":
        return "cpu"
    return requested_device


@lru_cache(maxsize=1)
def query_nvidia_gpus() -> tuple[dict[str, str], ...]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return tuple()

    gpus: list[dict[str, str]] = []
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            continue
        gpus.append(
            {
                "index": parts[0],
                "name": parts[1],
                "driver_version": parts[2],
                "memory_total_mb": parts[3],
            }
        )
    return tuple(gpus)


def query_cpu_info() -> dict[str, str]:
    processor = platform.processor().strip()
    machine = platform.machine().strip()
    system = platform.system().strip()

    generic_processor = (
        not processor
        or "family" in processor.lower()
        or processor.upper() in {"AMD64", "X86_64"}
    )
    if generic_processor and system.lower() == "windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                registry_processor, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            processor = str(registry_processor).strip()
        except (ImportError, FileNotFoundError, OSError):
            processor = ""

    generic_processor = (
        not processor
        or "family" in processor.lower()
        or processor.upper() in {"AMD64", "X86_64"}
    )
    if generic_processor and system.lower() == "windows":
        try:
            completed = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            processor = completed.stdout.strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            processor = ""

    return {
        "processor": processor or "unknown",
        "machine": machine or "unknown",
        "system": system or "unknown",
    }


@lru_cache(maxsize=1)
def logical_cpu_count() -> int:
    return max(1, int(os.cpu_count() or 1))


def resolve_search_workers(
    search_workers: int,
    device: str = DEFAULT_DEVICE,
) -> int:
    if effective_xgboost_device(device) == "gpu":
        return 1
    if int(search_workers) == -1:
        return logical_cpu_count()
    return max(1, int(search_workers))


def resolve_parallel_fit_threads(n_jobs: int, worker_count: int) -> int:
    if int(n_jobs) == -1:
        return max(1, logical_cpu_count() // max(1, int(worker_count)))
    return max(1, int(n_jobs))


def xgboost_device_info(
    device: str = "auto",
    tree_method: str = "auto",
) -> dict[str, object]:
    requested_device = str(device).lower()
    selected_tree_method = str(tree_method).lower()
    nvidia_gpus = query_nvidia_gpus() if requested_device == "gpu" else tuple()
    effective_device = effective_xgboost_device(requested_device)
    params = xgboost_device_params(requested_device, selected_tree_method)
    training_device = "cuda:0" if effective_device == "gpu" else "cpu"
    array_backend = (
        "cupy_gpu_arrays_for_fit_and_predict"
        if effective_device == "gpu"
        else "numpy_cpu_arrays_for_fit_and_predict"
    )
    return {
        "requested_device": requested_device,
        "effective_device": effective_device,
        "xgboost_device_parameter": params.get("device", "xgboost_default_cpu"),
        "xgboost_tree_method_parameter": params["tree_method"],
        "xgboost_training_device": training_device,
        "array_backend": array_backend,
        "cpu_info": query_cpu_info() if effective_device == "cpu" else {},
        "nvidia_smi_available": bool(nvidia_gpus),
        "nvidia_smi_checked": requested_device == "gpu",
        "cuda_discrete_gpu_required": requested_device == "gpu",
        "nvidia_gpus": nvidia_gpus,
        "note": (
            "GPU training is requested only when device='gpu'. GPU mode checks "
            "NVIDIA/CUDA availability through nvidia-smi and uses CuPy arrays "
            "for fit and predict. CPU and auto modes use NumPy arrays and do "
            "not inspect local GPU hardware. Tree method is selected separately "
            "through the tree_method setting."
        ),
    }


def format_xgboost_device_report(device_info: dict[str, object]) -> str:
    lines = [
        "XGBoost runtime:",
        f"- requested_device: {device_info['requested_device']}",
        f"- effective_device: {device_info['effective_device']}",
        f"- xgboost_device_parameter: {device_info['xgboost_device_parameter']}",
        f"- xgboost_tree_method_parameter: {device_info['xgboost_tree_method_parameter']}",
        f"- xgboost_training_device: {device_info['xgboost_training_device']}",
        f"- array_backend: {device_info['array_backend']}",
    ]
    nvidia_gpus = device_info.get("nvidia_gpus", [])
    if nvidia_gpus:
        lines.append("- NVIDIA GPUs from nvidia-smi:")
        for gpu in nvidia_gpus:
            lines.append(
                "  "
                f"GPU {gpu['index']}: {gpu['name']} | "
                f"driver {gpu['driver_version']} | "
                f"memory_total {gpu['memory_total_mb']} MB"
            )
    elif device_info.get("nvidia_smi_checked"):
        lines.append("- nvidia-smi: not available or no NVIDIA GPU was reported")
    if device_info["effective_device"] == "cpu":
        cpu_info = device_info.get("cpu_info", {})
        lines.append("- CPU runtime:")
        lines.append(f"  processor: {cpu_info.get('processor', 'unknown')}")
        lines.append(f"  machine: {cpu_info.get('machine', 'unknown')}")
        lines.append(f"  system: {cpu_info.get('system', 'unknown')}")
    if device_info["requested_device"] == "gpu" and not device_info["nvidia_smi_available"]:
        lines.append(
            "- gpu_runtime_check: NVIDIA/CUDA GPU was requested, but nvidia-smi did not report one"
        )
    return "\n".join(lines)


# =============================================================================
# 4. Data loading, audit, and preprocessing
# =============================================================================

def load_and_prepare_dataframe(
    data_path: Path,
    date_col: str,
    target_col: str,
    zero_codes: list[float],
    include_target_history: bool,
) -> tuple[pd.DataFrame, dict[str, object], list[str], list[str]]:
    """Load weather data and apply the rainfall-specific cleaning rules.

    Input-feature special codes are interpolated as missing observations;
    rainfall special codes and missing values are treated as zero rainfall.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"Data file was not found: {data_path}")

    df = pd.read_csv(data_path)
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' was not found in the CSV.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' was not found in the CSV.")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    if df[date_col].isna().any():
        bad_rows = int(df[date_col].isna().sum())
        raise ValueError(f"There are {bad_rows} rows with invalid dates.")

    df = df.sort_values(date_col).drop_duplicates(subset=[date_col])
    df = df.set_index(date_col)
    full_daily_index = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="D",
        name=date_col,
    )
    missing_daily_rows_inserted = int(len(full_daily_index.difference(df.index)))
    df = df.reindex(full_daily_index)

    numeric_cols = list(df.columns)
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    null_counts_before_fill = {
        col: int(df[col].isna().sum()) for col in numeric_cols
    }
    zero_code_counts = {
        str(code): int((df[numeric_cols] == code).sum().sum())
        for code in zero_codes
    }

    exogenous_cols = [col for col in numeric_cols if col != target_col]
    x_zero_code_counts = {
        str(code): int((df[exogenous_cols] == code).sum().sum())
        for code in zero_codes
    }
    y_zero_code_counts = {
        str(code): int((df[target_col] == code).sum())
        for code in zero_codes
    }
    if zero_codes:
        df[exogenous_cols] = df[exogenous_cols].replace(zero_codes, np.nan)
        df[target_col] = df[target_col].replace(zero_codes, 0.0)

    df_prepared = df[numeric_cols].copy()
    df_prepared[exogenous_cols] = df_prepared[exogenous_cols].interpolate(
        method="linear",
        limit_direction="both",
    )
    remaining_x_missing_after_interpolation = {
        col: int(df_prepared[col].isna().sum()) for col in exogenous_cols
    }
    unresolved_x_missing = {
        col: count
        for col, count in remaining_x_missing_after_interpolation.items()
        if count > 0
    }
    if unresolved_x_missing:
        raise ValueError(
            "Some X columns still contain missing values after linear interpolation. "
            "They were not filled with 0 because X special codes must be interpolated. "
            f"Unresolved missing counts: {unresolved_x_missing}"
        )
    df_prepared[target_col] = df_prepared[target_col].fillna(0.0)

    for col, decimal_places in SOURCE_DECIMAL_PLACES.items():
        if col in df_prepared.columns:
            df_prepared[col] = df_prepared[col].round(decimal_places)

    if df_prepared[target_col].isna().all():
        raise ValueError("The target column is still fully empty after preprocessing.")

    model_order_cols = exogenous_cols + [target_col]
    df_prepared = df_prepared[model_order_cols]

    if include_target_history:
        feature_cols = exogenous_cols + [target_col]
    else:
        feature_cols = exogenous_cols

    preprocessing_stats = {
        "missing_daily_rows_inserted": missing_daily_rows_inserted,
        "zero_code_counts_before_preprocessing": zero_code_counts,
        "x_zero_codes_treated_as_missing": x_zero_code_counts,
        "y_zero_codes_replaced_with_zero": y_zero_code_counts,
        "empty_values_before_fill": null_counts_before_fill,
        "x_empty_fill_method": "special codes and missing values use linear interpolation",
        "y_empty_fill_method": "special codes and missing values fill with 0",
        "remaining_x_empty_after_interpolation": remaining_x_missing_after_interpolation,
        "decimal_rounding_after_fill": SOURCE_DECIMAL_PLACES,
        "remaining_empty_values_after_fill": {
            col: int(df_prepared[col].isna().sum()) for col in numeric_cols
        },
    }

    return df_prepared, preprocessing_stats, feature_cols, exogenous_cols


# =============================================================================
# 5. Feature construction and model-data preparation
# =============================================================================

def make_lagged_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    lag: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    feature_values = df[feature_cols].to_numpy(dtype=np.float32)
    target_values = df[target_col].to_numpy(dtype=np.float32)
    dates = df.index.to_numpy()

    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    y_dates: list[np.datetime64] = []
    skipped_nan_input = 0

    for target_idx in range(lag, len(df)):
        x_seq = feature_values[target_idx - lag : target_idx]
        y_value = target_values[target_idx]

        if np.isnan(x_seq).any() or np.isnan(y_value):
            skipped_nan_input += 1
            continue

        x_rows.append(x_seq)
        y_rows.append(float(y_value))
        y_dates.append(dates[target_idx])

    if not x_rows:
        raise ValueError("No valid sequence was found after preprocessing.")

    stats = {
        "skipped_nan_input": skipped_nan_input,
    }
    return (
        np.asarray(x_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.float32).reshape(-1, 1),
        np.asarray(y_dates),
        stats,
    )


def build_lagged_dataframe(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    lag: int,
) -> pd.DataFrame:
    feature_values = df[feature_cols].to_numpy(dtype=np.float32)
    target_values = df[target_col].to_numpy(dtype=np.float32)
    dates = df.index.to_numpy()

    rows: list[dict[str, object]] = []
    for target_idx in range(lag, len(df)):
        x_seq = feature_values[target_idx - lag : target_idx]
        y_value = target_values[target_idx]

        if np.isnan(x_seq).any() or np.isnan(y_value):
            continue

        row: dict[str, object] = {}
        for lag_offset in range(lag, 0, -1):
            input_idx = target_idx - lag_offset
            row[f"t_minus_{lag_offset}_date"] = pd.to_datetime(dates[input_idx])
            for feature_index, feature_col in enumerate(feature_cols):
                row[f"t_minus_{lag_offset}_{feature_col}"] = float(
                    feature_values[input_idx, feature_index]
                )

        row["target_date"] = pd.to_datetime(dates[target_idx])
        row["rainfall_target_mm"] = float(y_value)
        rows.append(row)

    if not rows:
        raise ValueError("No valid lagged rows were found after preprocessing.")
    return pd.DataFrame(rows)


def fit_minmax_2d(values: np.ndarray) -> dict[str, list[float]]:
    arr = np.asarray(values, dtype=np.float32)
    data_min = np.nanmin(arr, axis=0)
    data_max = np.nanmax(arr, axis=0)
    return {"min": data_min.tolist(), "max": data_max.tolist()}


def transform_minmax(values: np.ndarray, scaler: dict[str, list[float]]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    data_min = np.asarray(scaler["min"], dtype=np.float32)
    data_max = np.asarray(scaler["max"], dtype=np.float32)
    denom = np.where((data_max - data_min) == 0, 1.0, data_max - data_min)
    return (arr - data_min) / denom


def fit_target_scale(y_train: np.ndarray) -> float:
    max_abs = float(np.nanmax(np.abs(y_train)))
    return max_abs if max_abs > 0 else 1.0


def scale_split_data(
    split_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], dict[str, object]]:
    x_train, y_train, _ = split_data["train"]
    n_features = x_train.shape[-1]

    x_scaler = fit_minmax_2d(x_train.reshape(-1, n_features))
    y_scale = fit_target_scale(y_train)

    scaled: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for split_name, (x_part, y_part, date_part) in split_data.items():
        x_shape = x_part.shape
        x_scaled = transform_minmax(x_part.reshape(-1, n_features), x_scaler).reshape(
            x_shape
        )
        y_scaled = y_part / y_scale
        scaled[split_name] = (
            x_scaled.astype(np.float32),
            y_scaled.astype(np.float32),
            date_part,
        )

    scalers = {"x_scaler": x_scaler, "y_scale": y_scale}
    return scaled, scalers


def inverse_target_scale(y_scaled: np.ndarray, y_scale: float) -> np.ndarray:
    return np.asarray(y_scaled, dtype=np.float32) * float(y_scale)


def flatten_x_for_xgboost(x_data: np.ndarray) -> np.ndarray:
    return np.asarray(x_data, dtype=np.float32).reshape(len(x_data), -1)


def scale_fold_data(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    n_features = x_train.shape[-1]
    x_scaler = fit_minmax_2d(x_train.reshape(-1, n_features))
    y_scale = fit_target_scale(y_train)

    x_train_scaled = transform_minmax(
        x_train.reshape(-1, n_features),
        x_scaler,
    ).reshape(x_train.shape)
    x_test_scaled = transform_minmax(
        x_test.reshape(-1, n_features),
        x_scaler,
    ).reshape(x_test.shape)
    y_train_scaled = y_train / y_scale
    y_test_scaled = y_test / y_scale

    scalers = {"x_scaler": x_scaler, "y_scale": y_scale}
    return (
        x_train_scaled.astype(np.float32),
        y_train_scaled.astype(np.float32),
        x_test_scaled.astype(np.float32),
        y_test_scaled.astype(np.float32),
        scalers,
    )


# =============================================================================
# 6. Metrics and result formatting
# =============================================================================

def maape_angle_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float32).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float32).reshape(-1)
    return float(np.mean(np.arctan2(np.abs(y_true - y_pred), np.abs(y_true))))


def normalized_maape_percent_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return maape_angle_np(y_true, y_pred) * NORMALIZED_MAAPE_PERCENT_SCALE


def regression_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float32).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float32).reshape(-1)
    error = y_true - y_pred
    return {
        "maape": maape_angle_np(y_true, y_pred),
        "normalized_maape_percent": normalized_maape_percent_np(y_true, y_pred),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
    }


def format_decimal(value: float, decimals: int = METRIC_DISPLAY_DECIMALS) -> str:
    """Format a displayed number with at most ``decimals`` decimal places."""
    rounded_value = round(float(value), decimals)
    if rounded_value == 0:
        rounded_value = 0.0
    return f"{rounded_value:.{decimals}f}".rstrip("0").rstrip(".")


def round_metric_columns(
    df: pd.DataFrame,
    decimals: int = METRIC_DISPLAY_DECIMALS,
) -> pd.DataFrame:
    rounded = df.copy()
    metric_cols = [
        col
        for col in rounded.columns
        if col.endswith("_maape_percent")
        or col.endswith("_maape")
        or col.endswith("_mae")
        or col.endswith("_rmse")
        or col == "mean_cv_maape"
        or col == "mean_cv_mae"
        or col == "mean_cv_rmse"
        or col == "mean_train_cv_maape"
        or col == "mean_train_cv_mae"
        or col == "mean_train_cv_rmse"
    ]
    if metric_cols:
        rounded[metric_cols] = rounded[metric_cols].round(decimals)
    return rounded


def build_ranked_results(rows: list[dict[str, object]]) -> pd.DataFrame:
    results_df = pd.DataFrame(rows).sort_values(
        [
            "mean_cv_normalized_maape_percent",
            "colsample_bytree",
            "learning_rate",
            "max_depth",
            "n_estimators",
            "subsample",
        ],
        ascending=[True, True, True, True, True, True],
    )
    results_df = results_df.reset_index(drop=True)
    results_df.insert(0, "rank", np.arange(1, len(results_df) + 1))
    results_df.insert(1, "is_best", results_df["rank"].eq(1))
    return round_metric_columns(results_df)


def cleanup_old_output_runs(
    output_root: Path,
    current_output_dir: Path,
    keep_runs: int = DEFAULT_KEEP_RUNS,
) -> list[Path]:
    output_root = output_root.resolve()
    current_output_dir = current_output_dir.resolve()
    if not output_root.exists():
        return []

    run_dirs = [
        path
        for path in output_root.iterdir()
        if path.is_dir()
        and (
            path.name.startswith("xgboost_run_")
            or path.name.startswith("notebook_xgboost_run_")
        )
    ]
    completed_run_dirs = [
        path
        for path in run_dirs
        if (path / "hyperparameter_results.csv").exists()
        or (path / "best_cv_predictions.csv").exists()
    ]

    completed_run_dirs = sorted(
        completed_run_dirs,
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    keep = {current_output_dir}
    for path in completed_run_dirs:
        if len(keep) >= keep_runs:
            break
        keep.add(path.resolve())

    removed: list[Path] = []
    for path in run_dirs:
        resolved = path.resolve()
        if output_root not in resolved.parents:
            continue
        if resolved in keep:
            continue
        for child in sorted(resolved.rglob("*"), key=lambda item: len(item.parts), reverse=True):
            if child.is_file():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
        resolved.rmdir()
        removed.append(path)
    return removed


# =============================================================================
# 7. Model building, validation, and search
# =============================================================================

def build_xgboost_model(
    seed: int,
    device: str = "auto",
    tree_method: str = "auto",
    fixed_params: dict[str, Any] | None = None,
    **params: Any,
):
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "XGBoost is not installed. Run: pip install -r requirements.txt"
        ) from exc

    model_params = {
        "random_state": seed,
        **xgboost_device_params(device, tree_method),
        **(fixed_params or {}),
        **params,
    }
    return XGBRegressor(**model_params)


@lru_cache(maxsize=1)
def require_cupy_for_gpu_mode():
    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError(
            "device='gpu' requires CuPy so XGBoost fit and predict can use "
            "GPU arrays end to end. Install the project requirements with: "
            "pip install -r requirements.txt"
        ) from exc

    try:
        gpu_count = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:
        raise RuntimeError(
            "device='gpu' was selected, but CuPy could not access a CUDA GPU. "
            "Use device='cpu' or fix the local NVIDIA/CUDA setup."
        ) from exc

    if gpu_count < 1:
        raise RuntimeError(
            "device='gpu' was selected, but CuPy reported zero CUDA GPUs. "
            "Use device='cpu' on this machine."
        )

    try:
        probe = cp.asarray([0.0], dtype=cp.float32).astype(cp.float64)
        cp.cuda.Stream.null.synchronize()
        del probe
    except Exception as exc:
        raise RuntimeError(
            "CuPy detected a CUDA GPU, but its CUDA runtime/header components "
            "are incomplete. Reinstall the project requirements so "
            "cupy-cuda12x[ctk] is installed, or use device='cpu'."
        ) from exc
    return cp


def prepare_xgboost_model_arrays(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    device: str,
) -> tuple[Any, Any, Any, str]:
    effective_device = effective_xgboost_device(device)
    if effective_device == "gpu":
        if not query_nvidia_gpus():
            raise RuntimeError(
                "device='gpu' was selected, but nvidia-smi did not report an "
                "NVIDIA GPU. This project supports NVIDIA/CUDA GPU mode only; "
                "use device='cpu' on AMD, Intel, or integrated GPUs."
            )
        cp = require_cupy_for_gpu_mode()
        return (
            cp.asarray(x_train),
            cp.asarray(y_train.reshape(-1)),
            cp.asarray(x_test),
            "cupy_gpu_arrays",
        )

    return x_train, y_train.reshape(-1), x_test, "numpy_cpu_arrays"


def prediction_to_numpy(values: Any) -> np.ndarray:
    if hasattr(values, "get"):
        return np.asarray(values.get())
    return np.asarray(values)


def predict_xgboost_model(model: Any, x_values: Any) -> np.ndarray:
    return prediction_to_numpy(model.predict(x_values))


def get_xgboost_booster_device(model: Any) -> str:
    try:
        config = json.loads(model.get_booster().save_config())
        return str(
            config.get("learner", {})
            .get("generic_param", {})
            .get("device", "unknown")
        )
    except Exception:
        return "unknown"


def xgboost_param_grid(args: argparse.Namespace) -> dict[str, list[float | int]]:
    return {
        "colsample_bytree": args.colsample_bytree,
        "learning_rate": args.learning_rates,
        "max_depth": args.max_depths,
        "n_estimators": args.n_estimators,
        "subsample": args.subsamples,
    }


def xgboost_fixed_model_params(args: argparse.Namespace) -> dict[str, Any]:
    params: dict[str, Any] = {
        "objective": DEFAULT_XGBOOST_OBJECTIVE,
    }
    if getattr(args, "n_jobs", None) is not None:
        params["n_jobs"] = args.n_jobs
    base_score = getattr(args, "base_score", None)
    if base_score == BASE_SCORE_TRAIN_MEAN:
        params["_base_score_strategy"] = BASE_SCORE_TRAIN_MEAN
    elif base_score is not None:
        params["base_score"] = base_score
    optional_param_names = [
        "reg_lambda",
        "reg_alpha",
        "gamma",
        "min_child_weight",
        "max_bin",
    ]
    for name in optional_param_names:
        value = getattr(args, name, None)
        if value is not None:
            params[name] = value
    return params


def xgboost_fixed_params_for_display(args: argparse.Namespace) -> dict[str, object]:
    row: dict[str, object] = {
        "objective": DEFAULT_XGBOOST_OBJECTIVE,
        "tree_method": args.tree_method,
        "n_jobs": "xgboost_default" if getattr(args, "n_jobs", None) is None else args.n_jobs,
    }
    optional_param_names = [
        "base_score",
        "reg_lambda",
        "reg_alpha",
        "gamma",
        "min_child_weight",
        "max_bin",
    ]
    for name in optional_param_names:
        value = getattr(args, name, None)
        row[name] = "xgboost_default" if value is None else value
    return row


def resolve_fold_fixed_model_params(
    fixed_model_params: dict[str, Any] | None,
    y_train_scaled: np.ndarray,
) -> tuple[dict[str, Any], object]:
    params = dict(fixed_model_params or {})
    base_score_strategy = params.pop("_base_score_strategy", None)
    if base_score_strategy == BASE_SCORE_TRAIN_MEAN:
        base_score_used = float(np.mean(np.asarray(y_train_scaled).reshape(-1)))
        params["base_score"] = base_score_used
        return params, base_score_used
    if "base_score" in params:
        return params, float(params["base_score"])
    return params, "xgboost_default"


def validate_time_series_cv(train_size: int, n_splits: int) -> None:
    if train_size <= n_splits:
        raise ValueError(
            "TimeSeriesSplit requires the training set to contain more samples "
            f"than n_splits. Got train_size={train_size}, n_splits={n_splits}."
        )


# =============================================================================
# 8. Output, plotting, and artifact management
# =============================================================================

def save_prediction_plot(
    dates: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str,
    show_plot: bool = False,
) -> None:
    plt.figure(figsize=(15, 6))
    plt.plot(pd.to_datetime(dates), y_true.reshape(-1), label="Actual", linewidth=2.0)
    plt.plot(pd.to_datetime(dates), y_pred.reshape(-1), label="Predicted", linewidth=2.0)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("24-hour rainfall (mm)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    if show_plot:
        plt.show()
    plt.close()


def build_xgboost_cv_fold_cache(
    x_data: np.ndarray,
    y_data: np.ndarray,
    dates: np.ndarray,
    n_splits: int,
    device: str,
    fixed_model_params: dict[str, Any] | None,
) -> list[dict[str, object]]:
    """Prepare fold-local scaling and model arrays once for repeated fits."""
    try:
        from sklearn.model_selection import TimeSeriesSplit
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is not installed. Run: pip install -r requirements.txt"
        ) from exc

    validate_time_series_cv(len(x_data), n_splits)
    fold_cache: list[dict[str, object]] = []
    cv = TimeSeriesSplit(n_splits=n_splits)
    for fold_index, (train_idx, test_idx) in enumerate(cv.split(x_data), start=1):
        x_train = x_data[train_idx]
        y_train = y_data[train_idx]
        x_test = x_data[test_idx]
        y_test = y_data[test_idx]

        (
            x_train_scaled,
            y_train_scaled,
            x_test_scaled,
            _,
            fold_scalers,
        ) = scale_fold_data(
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
        )
        (
            x_train_model,
            y_train_model,
            x_test_model,
            model_array_backend,
        ) = prepare_xgboost_model_arrays(
            x_train=flatten_x_for_xgboost(x_train_scaled),
            y_train=y_train_scaled,
            x_test=flatten_x_for_xgboost(x_test_scaled),
            device=device,
        )
        fold_fixed_model_params, base_score_used = resolve_fold_fixed_model_params(
            fixed_model_params,
            y_train_scaled,
        )
        fold_cache.append(
            {
                "fold": fold_index,
                "train_idx": train_idx,
                "test_idx": test_idx,
                "x_train_model": x_train_model,
                "y_train_model": y_train_model,
                "x_test_model": x_test_model,
                "y_train_original": y_train,
                "y_test_original": y_test,
                "test_dates": dates[test_idx],
                "y_scale": float(fold_scalers["y_scale"]),
                "fixed_model_params": fold_fixed_model_params,
                "base_score_used": base_score_used,
                "model_array_backend": model_array_backend,
            }
        )
    return fold_cache


def evaluate_xgboost_cv(
    params: dict[str, float | int],
    x_data: np.ndarray,
    y_data: np.ndarray,
    dates: np.ndarray,
    n_splits: int,
    seed: int,
    device: str = "auto",
    tree_method: str = "auto",
    fixed_model_params: dict[str, Any] | None = None,
    verbose: int = 0,
    include_train_metrics: bool = True,
    collect_predictions: bool = True,
    fold_cache: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Evaluate one XGBoost setup across chronological TimeSeriesSplit folds.

    Scaling is fitted inside each training fold. Returned predictions are
    denormalized, clipped at zero, and aligned to their out-of-fold dates.
    """
    validate_time_series_cv(len(x_data), n_splits)
    if fold_cache is None:
        fold_cache = build_xgboost_cv_fold_cache(
            x_data=x_data,
            y_data=y_data,
            dates=dates,
            n_splits=n_splits,
            device=device,
            fixed_model_params=fixed_model_params,
        )

    fold_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    train_scores: list[dict[str, float]] = []
    test_scores: list[dict[str, float]] = []

    # Fold-local preprocessing is cached, while every model is still fitted independently.
    for fold_data in fold_cache:
        fold_index = int(fold_data["fold"])
        train_idx = np.asarray(fold_data["train_idx"])
        test_idx = np.asarray(fold_data["test_idx"])
        x_train_model = fold_data["x_train_model"]
        y_train_model = fold_data["y_train_model"]
        x_test_model = fold_data["x_test_model"]
        y_train = np.asarray(fold_data["y_train_original"])
        y_test = np.asarray(fold_data["y_test_original"])
        test_dates = np.asarray(fold_data["test_dates"])
        y_scale = float(fold_data["y_scale"])
        fold_fixed_model_params = dict(fold_data["fixed_model_params"])
        base_score_used = fold_data["base_score_used"]
        model_array_backend = str(fold_data["model_array_backend"])
        model = build_xgboost_model(
            seed,
            device=device,
            tree_method=tree_method,
            fixed_params=fold_fixed_model_params,
            **params,
        )
        model.fit(
            x_train_model,
            y_train_model,
        )
        booster_device_after_fit = get_xgboost_booster_device(model)

        y_test_pred = inverse_target_scale(
            predict_xgboost_model(model, x_test_model).reshape(-1, 1),
            y_scale,
        )
        y_test_pred = np.clip(y_test_pred, 0, None)

        fold_train_scores = None
        if include_train_metrics:
            y_train_pred = inverse_target_scale(
                predict_xgboost_model(model, x_train_model).reshape(-1, 1),
                y_scale,
            )
            y_train_pred = np.clip(y_train_pred, 0, None)
            fold_train_scores = regression_scores(y_train, y_train_pred)
            train_scores.append(fold_train_scores)
        fold_test_scores = regression_scores(y_test, y_test_pred)
        test_scores.append(fold_test_scores)

        fold_rows.append(
            {
                "fold": fold_index,
                "train_samples": len(train_idx),
                "test_samples": len(test_idx),
                "train_start_date": pd.to_datetime(dates[train_idx][0]).date(),
                "train_end_date": pd.to_datetime(dates[train_idx][-1]).date(),
                "test_start_date": pd.to_datetime(test_dates[0]).date(),
                "test_end_date": pd.to_datetime(test_dates[-1]).date(),
                "train_normalized_maape_percent": (
                    fold_train_scores["normalized_maape_percent"]
                    if fold_train_scores is not None
                    else np.nan
                ),
                "train_maape": (
                    fold_train_scores["maape"] if fold_train_scores is not None else np.nan
                ),
                "train_mae": (
                    fold_train_scores["mae"] if fold_train_scores is not None else np.nan
                ),
                "train_rmse": (
                    fold_train_scores["rmse"] if fold_train_scores is not None else np.nan
                ),
                "test_normalized_maape_percent": fold_test_scores[
                    "normalized_maape_percent"
                ],
                "test_maape": fold_test_scores["maape"],
                "test_mae": fold_test_scores["mae"],
                "test_rmse": fold_test_scores["rmse"],
                "base_score_used": base_score_used,
                "booster_device_after_fit": booster_device_after_fit,
                "model_array_backend": model_array_backend,
            }
        )

        if collect_predictions:
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "date": pd.to_datetime(test_dates),
                        "fold": fold_index,
                        "actual_rainfall_mm": y_test.reshape(-1),
                        "predicted_rainfall_mm": y_test_pred.reshape(-1),
                    }
                )
            )

        if verbose >= 2:
            print(
                f"  Fold {fold_index}/{n_splits}: "
                "evaluation Normalized MAAPE (%)="
                f"{format_decimal(fold_test_scores['normalized_maape_percent'])}"
            )

    # Aggregate fold metrics and preserve date-aligned out-of-fold predictions.
    train_maape_values = [item["normalized_maape_percent"] for item in train_scores]
    train_raw_maape_values = [item["maape"] for item in train_scores]
    train_mae_values = [item["mae"] for item in train_scores]
    train_rmse_values = [item["rmse"] for item in train_scores]
    test_maape_values = [
        item["normalized_maape_percent"] for item in test_scores
    ]
    test_raw_maape_values = [item["maape"] for item in test_scores]
    test_mae_values = [item["mae"] for item in test_scores]
    test_rmse_values = [item["rmse"] for item in test_scores]

    predictions_df = (
        pd.concat(prediction_frames, ignore_index=True).sort_values("date")
        if prediction_frames
        else pd.DataFrame()
    )
    fold_metrics_df = pd.DataFrame(fold_rows)
    booster_devices = sorted(
        {
            str(row["booster_device_after_fit"])
            for row in fold_rows
            if row.get("booster_device_after_fit")
        }
    )
    model_array_backends = sorted(
        {
            str(row["model_array_backend"])
            for row in fold_rows
            if row.get("model_array_backend")
        }
    )
    return {
        "mean_train_cv_normalized_maape_percent": (
            float(np.mean(train_maape_values)) if train_maape_values else np.nan
        ),
        "mean_train_cv_maape": (
            float(np.mean(train_raw_maape_values)) if train_raw_maape_values else np.nan
        ),
        "mean_train_cv_mae": (
            float(np.mean(train_mae_values)) if train_mae_values else np.nan
        ),
        "mean_train_cv_rmse": (
            float(np.mean(train_rmse_values)) if train_rmse_values else np.nan
        ),
        "mean_cv_normalized_maape_percent": float(np.mean(test_maape_values)),
        "mean_cv_maape": float(np.mean(test_raw_maape_values)),
        "mean_cv_mae": float(np.mean(test_mae_values)),
        "mean_cv_rmse": float(np.mean(test_rmse_values)),
        "fold_metrics": fold_metrics_df,
        "predictions": predictions_df,
        "booster_devices_after_fit": ", ".join(booster_devices),
        "model_array_backends": ", ".join(model_array_backends),
    }


def run_grid_search(
    args: argparse.Namespace,
    x_data: np.ndarray,
    y_data: np.ndarray,
    dates: np.ndarray,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Evaluate the configured hyperparameter grid and return its best CV setup."""
    set_reproducible_seed(args.seed)
    validate_time_series_cv(len(x_data), args.n_splits)
    output_dir.mkdir(parents=True, exist_ok=True)
    device_info = xgboost_device_info(args.device, args.tree_method)
    effective_device = str(device_info["effective_device"])
    fixed_model_params = xgboost_fixed_model_params(args)
    fixed_display_params = xgboost_fixed_params_for_display(args)
    requested_search_workers = resolve_search_workers(
        getattr(args, "search_workers", DEFAULT_SEARCH_WORKERS),
        effective_device,
    )

    rows: list[dict[str, object]] = []
    # Keep grid construction explicit so each output row maps to one hyperparameter setup.
    param_names = [
        "colsample_bytree",
        "learning_rate",
        "max_depth",
        "n_estimators",
        "subsample",
    ]
    param_combinations = [
        dict(zip(param_names, values))
        for values in itertools.product(
            args.colsample_bytree,
            args.learning_rates,
            args.max_depths,
            args.n_estimators,
            args.subsamples,
        )
    ]
    total_combinations = len(param_combinations)
    search_workers = min(requested_search_workers, max(1, total_combinations))
    model_n_jobs = resolve_parallel_fit_threads(args.n_jobs, search_workers)
    grid_fixed_model_params = dict(fixed_model_params)
    grid_fixed_model_params["n_jobs"] = model_n_jobs
    grid_display_params = dict(fixed_display_params)
    grid_display_params["n_jobs"] = model_n_jobs
    grid_fold_cache = build_xgboost_cv_fold_cache(
        x_data=x_data,
        y_data=y_data,
        dates=dates,
        n_splits=args.n_splits,
        device=effective_device,
        fixed_model_params=grid_fixed_model_params,
    )

    def evaluate_one(params: dict[str, float | int]) -> tuple[dict[str, object], float]:
        cv_result = evaluate_xgboost_cv(
            params=params,
            x_data=x_data,
            y_data=y_data,
            dates=dates,
            n_splits=args.n_splits,
            seed=args.seed,
            device=effective_device,
            tree_method=args.tree_method,
            fixed_model_params=grid_fixed_model_params,
            verbose=args.verbose,
            include_train_metrics=False,
            collect_predictions=False,
            fold_cache=grid_fold_cache,
        )
        mean_cv_score = float(cv_result["mean_cv_normalized_maape_percent"])

        row: dict[str, object] = {
            "colsample_bytree": float(params["colsample_bytree"]),
            "learning_rate": float(params["learning_rate"]),
            "max_depth": int(params["max_depth"]),
            "n_estimators": int(params["n_estimators"]),
            "subsample": float(params["subsample"]),
            **grid_display_params,
            "time_series_cv_splits": int(args.n_splits),
            "mean_cv_normalized_maape_percent": mean_cv_score,
            "mean_cv_maape": cv_result["mean_cv_maape"],
            "mean_cv_mae": cv_result["mean_cv_mae"],
            "mean_cv_rmse": cv_result["mean_cv_rmse"],
            "booster_devices_after_fit": cv_result["booster_devices_after_fit"],
            "model_array_backends": cv_result["model_array_backends"],
        }
        return row, mean_cv_score

    progress_interval = max(1, total_combinations // 20)
    if args.verbose:
        print(
            "\nParallel XGBoost grid search"
            f"\n- combinations: {total_combinations}"
            f"\n- search workers: {search_workers}"
            f"\n- XGBoost threads per grid fit: {model_n_jobs}"
        )

    executor = ThreadPoolExecutor(max_workers=search_workers) if search_workers > 1 else None
    try:
        if executor is None:
            completed_results = (
                (params, evaluate_one(params))
                for params in param_combinations
            )
            for combination_index, (params, (row, mean_cv_score)) in enumerate(
                completed_results,
                start=1,
            ):
                rows.append(row)
                if combination_index % progress_interval == 0 or combination_index == total_combinations:
                    build_ranked_results(rows).to_csv(
                        output_dir / "hyperparameter_results.csv",
                        index=False,
                    )
                    if args.verbose:
                        print(
                            f"[{combination_index}/{total_combinations}] completed; "
                            f"latest CV Normalized MAAPE={format_decimal(mean_cv_score)}%"
                        )
        else:
            futures = {
                executor.submit(evaluate_one, params): params
                for params in param_combinations
            }
            for combination_index, future in enumerate(as_completed(futures), start=1):
                params = futures[future]
                row, mean_cv_score = future.result()
                rows.append(row)
                if combination_index % progress_interval == 0 or combination_index == total_combinations:
                    build_ranked_results(rows).to_csv(
                        output_dir / "hyperparameter_results.csv",
                        index=False,
                    )
                    if args.verbose:
                        print(
                            f"[{combination_index}/{total_combinations}] completed; "
                            f"latest CV Normalized MAAPE={format_decimal(mean_cv_score)}%"
                        )
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)

    results_df = build_ranked_results(rows)
    best_grid_row = results_df.iloc[0]
    best_params = {
        "colsample_bytree": float(best_grid_row["colsample_bytree"]),
        "learning_rate": float(best_grid_row["learning_rate"]),
        "max_depth": int(best_grid_row["max_depth"]),
        "n_estimators": int(best_grid_row["n_estimators"]),
        "subsample": float(best_grid_row["subsample"]),
    }

    # Refit only the selected combination with train metrics and OOF output.
    # The exhaustive search itself needs test-fold predictions only.
    best_cv_result = evaluate_xgboost_cv(
        params=best_params,
        x_data=x_data,
        y_data=y_data,
        dates=dates,
        n_splits=args.n_splits,
        seed=args.seed,
        device=effective_device,
        tree_method=args.tree_method,
        fixed_model_params=fixed_model_params,
        verbose=args.verbose,
        include_train_metrics=True,
        collect_predictions=True,
    )
    best = {
        "mean_cv_normalized_maape_percent": best_cv_result[
            "mean_cv_normalized_maape_percent"
        ],
        "mean_cv_maape": best_cv_result["mean_cv_maape"],
        "mean_cv_mae": best_cv_result["mean_cv_mae"],
        "mean_cv_rmse": best_cv_result["mean_cv_rmse"],
        "mean_train_cv_normalized_maape_percent": best_cv_result[
            "mean_train_cv_normalized_maape_percent"
        ],
        "mean_train_cv_maape": best_cv_result["mean_train_cv_maape"],
        "mean_train_cv_mae": best_cv_result["mean_train_cv_mae"],
        "mean_train_cv_rmse": best_cv_result["mean_train_cv_rmse"],
        **best_params,
        **fixed_display_params,
        "time_series_cv_splits": int(args.n_splits),
        "booster_devices_after_fit": best_cv_result["booster_devices_after_fit"],
        "model_array_backends": best_cv_result["model_array_backends"],
        "fold_metrics": best_cv_result["fold_metrics"],
        "predictions": best_cv_result["predictions"],
    }

    return results_df, best


def run_default_xgboost_model(
    args: argparse.Namespace,
    x_data: np.ndarray,
    y_data: np.ndarray,
    dates: np.ndarray,
    output_dir: Path,
) -> dict[str, object]:
    set_reproducible_seed(args.seed)
    device_info = xgboost_device_info(args.device, args.tree_method)
    effective_device = str(device_info["effective_device"])
    fixed_model_params = xgboost_fixed_model_params(args)
    fixed_display_params = xgboost_fixed_params_for_display(args)

    print("\nTraining default comparison model")
    print(
        "Using XGBRegressor defaults for tuned hyperparameters with the same "
        "TimeSeriesSplit folds and fixed manual-calculation settings"
    )

    cv_result = evaluate_xgboost_cv(
        params={},
        x_data=x_data,
        y_data=y_data,
        dates=dates,
        n_splits=args.n_splits,
        seed=args.seed,
        device=effective_device,
        tree_method=args.tree_method,
        fixed_model_params=fixed_model_params,
        verbose=args.verbose,
    )

    cv_result["fold_metrics"].to_csv(
        output_dir / "default_cv_fold_metrics.csv",
        index=False,
    )
    cv_result["predictions"].to_csv(
        output_dir / "default_cv_predictions.csv",
        index=False,
    )
    save_prediction_plot(
        cv_result["predictions"]["date"].to_numpy(),
        cv_result["predictions"]["actual_rainfall_mm"].to_numpy(),
        cv_result["predictions"]["predicted_rainfall_mm"].to_numpy(),
        output_dir / "default_cv_prediction_plot.png",
        "Rainfall Prediction",
    )

    return {
        "model_type": "default_xgboost",
        "mean_cv_normalized_maape_percent": cv_result[
            "mean_cv_normalized_maape_percent"
        ],
        "mean_cv_maape": cv_result["mean_cv_maape"],
        "mean_cv_mae": cv_result["mean_cv_mae"],
        "mean_cv_rmse": cv_result["mean_cv_rmse"],
        "mean_train_cv_normalized_maape_percent": cv_result[
            "mean_train_cv_normalized_maape_percent"
        ],
        "mean_train_cv_maape": cv_result["mean_train_cv_maape"],
        "mean_train_cv_mae": cv_result["mean_train_cv_mae"],
        "mean_train_cv_rmse": cv_result["mean_train_cv_rmse"],
        "colsample_bytree": "xgboost_default",
        "learning_rate": "xgboost_default",
        "max_depth": "xgboost_default",
        "n_estimators": "xgboost_default",
        "subsample": "xgboost_default",
        **fixed_display_params,
        "time_series_cv_splits": args.n_splits,
        "compute_device": device_info,
        "booster_devices_after_fit": cv_result["booster_devices_after_fit"],
        "model_array_backends": cv_result["model_array_backends"],
        "fold_metrics": cv_result["fold_metrics"],
        "predictions": cv_result["predictions"],
    }


def save_best_overall_artifacts(
    model_result: dict[str, object],
    output_dir: Path,
    show_plot: bool = False,
) -> None:
    """Save fold metrics and predictions for the actual comparison winner."""
    fold_metrics = model_result.get("fold_metrics")
    predictions = model_result.get("predictions")
    if not isinstance(fold_metrics, pd.DataFrame) or not isinstance(predictions, pd.DataFrame):
        raise ValueError("The selected best model is missing fold metrics or predictions.")

    fold_metrics.to_csv(output_dir / "best_cv_fold_metrics.csv", index=False)
    predictions.to_csv(output_dir / "best_cv_predictions.csv", index=False)
    save_prediction_plot(
        predictions["date"].to_numpy(),
        predictions["actual_rainfall_mm"].to_numpy(),
        predictions["predicted_rainfall_mm"].to_numpy(),
        output_dir / "best_cv_prediction_plot.png",
        "Rainfall Prediction",
        show_plot=show_plot,
    )


def build_best_vs_default_comparison(
    best_grid: dict[str, object],
    default_model: dict[str, object],
) -> pd.DataFrame:
    best_row = {
        "model_type": "best_grid_search",
        "is_best_overall": True,
        "selection_metric": "mean_cv_normalized_maape_percent",
        "mean_cv_normalized_maape_percent": best_grid["mean_cv_normalized_maape_percent"],
        "mean_cv_maape": best_grid["mean_cv_maape"],
        "mean_cv_mae": best_grid["mean_cv_mae"],
        "mean_cv_rmse": best_grid["mean_cv_rmse"],
        "mean_train_cv_normalized_maape_percent": best_grid[
            "mean_train_cv_normalized_maape_percent"
        ],
        "mean_train_cv_maape": best_grid["mean_train_cv_maape"],
        "mean_train_cv_mae": best_grid["mean_train_cv_mae"],
        "mean_train_cv_rmse": best_grid["mean_train_cv_rmse"],
        "colsample_bytree": best_grid["colsample_bytree"],
        "learning_rate": best_grid["learning_rate"],
        "max_depth": best_grid["max_depth"],
        "n_estimators": best_grid["n_estimators"],
        "subsample": best_grid["subsample"],
        "objective": best_grid["objective"],
        "tree_method": best_grid["tree_method"],
        "n_jobs": best_grid["n_jobs"],
        "base_score": best_grid["base_score"],
        "reg_lambda": best_grid["reg_lambda"],
        "reg_alpha": best_grid["reg_alpha"],
        "gamma": best_grid["gamma"],
        "min_child_weight": best_grid["min_child_weight"],
        "max_bin": best_grid["max_bin"],
        "time_series_cv_splits": best_grid["time_series_cv_splits"],
        "booster_devices_after_fit": best_grid["booster_devices_after_fit"],
        "model_array_backends": best_grid["model_array_backends"],
    }
    default_row = {
        key: default_model[key]
        for key in [
            "model_type",
            "mean_cv_normalized_maape_percent",
            "mean_cv_maape",
            "mean_cv_mae",
            "mean_cv_rmse",
            "mean_train_cv_normalized_maape_percent",
            "mean_train_cv_maape",
            "mean_train_cv_mae",
            "mean_train_cv_rmse",
            "colsample_bytree",
            "learning_rate",
            "max_depth",
            "n_estimators",
            "subsample",
            "objective",
            "tree_method",
            "n_jobs",
            "base_score",
            "reg_lambda",
            "reg_alpha",
            "gamma",
            "min_child_weight",
            "max_bin",
            "time_series_cv_splits",
            "booster_devices_after_fit",
            "model_array_backends",
        ]
    }
    default_row["is_best_overall"] = (
        float(default_row["mean_cv_normalized_maape_percent"])
        < float(best_row["mean_cv_normalized_maape_percent"])
    )
    default_row["selection_metric"] = "mean_cv_normalized_maape_percent"
    comparison = pd.DataFrame([best_row, default_row])
    comparison = comparison.sort_values("mean_cv_normalized_maape_percent", ascending=True).reset_index(drop=True)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    comparison["is_best_overall"] = comparison["rank"].eq(1)
    return round_metric_columns(comparison)


# =============================================================================
# 9. Main workflow
# =============================================================================

def main() -> None:
    """Run the command-line workflow from raw CSV data to saved artifacts."""
    args = parse_args()
    validate_args(args)
    set_reproducible_seed(args.seed)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_root = args.output_dir
    output_dir = output_root / f"xgboost_run_{timestamp}"

    df, preprocessing_stats, feature_cols, exogenous_cols = load_and_prepare_dataframe(
        data_path=args.data,
        date_col=args.date_col,
        target_col=args.target_col,
        zero_codes=args.zero_codes,
        include_target_history=args.include_target_history,
    )
    x_data, y_data, dates, sequence_stats = make_lagged_sequences(
        df=df,
        feature_cols=feature_cols,
        target_col=args.target_col,
        lag=args.lag,
    )
    lagged_df = build_lagged_dataframe(
        df=df,
        feature_cols=feature_cols,
        target_col=args.target_col,
        lag=args.lag,
    )
    validate_time_series_cv(len(x_data), args.n_splits)

    metadata = {
        "data_path": str(args.data),
        "date_col": args.date_col,
        "target_col": args.target_col,
        "lag": args.lag,
        "feature_cols": feature_cols,
        "exogenous_cols": exogenous_cols,
        "include_target_history": args.include_target_history,
        "zero_codes": args.zero_codes,
        "preprocessing_stats": preprocessing_stats,
        "sequence_stats": sequence_stats,
        "time_series_cv_splits": args.n_splits,
        "search_workers": getattr(args, "search_workers", DEFAULT_SEARCH_WORKERS),
        "effective_search_workers": resolve_search_workers(
            getattr(args, "search_workers", DEFAULT_SEARCH_WORKERS),
            args.device,
        ),
        "param_grid": xgboost_param_grid(args),
        "fixed_manual_calculation_params": xgboost_fixed_params_for_display(args),
        "cv_evaluation": "pure TimeSeriesSplit on all lagged samples",
        "sample_count": int(len(x_data)),
        "date_range": {
            "start": str(pd.to_datetime(dates[0]).date()),
            "end": str(pd.to_datetime(dates[-1]).date()),
        },
        "compute_device": xgboost_device_info(args.device, args.tree_method),
    }
    print("\nData summary")
    print(f"Daily rows after sorting: {len(df)}")
    print(f"Input features: {feature_cols}")
    print(f"X shape: {x_data.shape} | y shape: {y_data.shape}")
    print(f"TimeSeriesSplit folds: {args.n_splits}")
    print(format_xgboost_device_report(metadata["compute_device"]))
    print(
        f"Codes {args.zero_codes} in X variables were treated as missing values "
        "and filled by linear interpolation."
    )
    print(
        f"Codes {args.zero_codes} and missing values in the rainfall target "
        "were filled with 0."
    )
    print(f"Sequences skipped because they still contained NaN: {sequence_stats['skipped_nan_input']}")
    print(
        f"CV samples: {len(x_data)} "
        f"({pd.to_datetime(dates[0]).date()} to {pd.to_datetime(dates[-1]).date()})"
    )

    if args.prepare_only:
        print("\n--prepare-only is active; XGBoost training was not run.")
        print("No new output folder is created in prepare-only mode.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    lagged_df.to_csv(output_dir / "lagged_dataset.csv", index=False)
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print(f"Output folder: {output_dir}")

    results_df, best = run_grid_search(
        args=args,
        x_data=x_data,
        y_data=y_data,
        dates=dates,
        output_dir=output_dir,
    )

    print("\nTop results by CV Normalized MAAPE (%)")
    grid_summary_columns = [
        "rank",
        "learning_rate",
        "max_depth",
        "n_estimators",
        "subsample",
        "colsample_bytree",
        "mean_cv_normalized_maape_percent",
        "mean_cv_maape",
        "mean_cv_mae",
        "mean_cv_rmse",
    ]
    print(
        results_df[grid_summary_columns]
        .head(10)
        .to_string(index=False, float_format=format_decimal)
    )

    default_model = run_default_xgboost_model(
        args=args,
        x_data=x_data,
        y_data=y_data,
        dates=dates,
        output_dir=output_dir,
    )
    comparison_df = build_best_vs_default_comparison(best, default_model)
    comparison_df.to_csv(output_dir / "best_vs_default_comparison.csv", index=False)
    print("\nBest model vs default model comparison")
    comparison_columns = [
        "rank",
        "model_type",
        "mean_cv_normalized_maape_percent",
        "mean_cv_maape",
        "mean_cv_mae",
        "mean_cv_rmse",
    ]
    print(comparison_df[comparison_columns].to_string(index=False, float_format=format_decimal))

    best_overall = comparison_df.iloc[0]
    tuned_row = comparison_df.loc[
        comparison_df["model_type"].eq("best_grid_search")
    ].iloc[0]
    default_row = comparison_df.loc[
        comparison_df["model_type"].eq("default_xgboost")
    ].iloc[0]
    best_overall_result = (
        best
        if best_overall["model_type"] == "best_grid_search"
        else default_model
    )
    save_best_overall_artifacts(
        model_result=best_overall_result,
        output_dir=output_dir,
        show_plot=args.show_plot,
    )
    print("\nFinal result summary")
    print(
        "Best model Normalized MAAPE (%): "
        f"{format_decimal(best_overall['mean_cv_normalized_maape_percent'])}"
    )
    print(f"Best model MAAPE: {format_decimal(best_overall['mean_cv_maape'])}")
    print(f"Best model MAE: {format_decimal(best_overall['mean_cv_mae'])}")
    print(f"Best model RMSE: {format_decimal(best_overall['mean_cv_rmse'])}")
    print(
        "Default model vs tuned model: "
        "default CV Normalized MAAPE (%)="
        f"{format_decimal(default_row['mean_cv_normalized_maape_percent'])}, "
        "tuned CV Normalized MAAPE (%)="
        f"{format_decimal(tuned_row['mean_cv_normalized_maape_percent'])} "
        "(lower is better)"
    )

    removed_dirs = cleanup_old_output_runs(output_root, output_dir, args.keep_runs)
    if removed_dirs:
        print("\nOld output folders removed:")
        for path in removed_dirs:
            print(f"- {path}")

if __name__ == "__main__":
    main()
