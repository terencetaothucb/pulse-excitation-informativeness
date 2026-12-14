#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared plotting styles and CSV input for Figure 4."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, MutableMapping, Sequence


FIGURE4_ROOT = Path(__file__).resolve().parent
DPI = 600

MATERIAL_ORDER: Sequence[str] = ("20Ah LFP", "35Ah LFP", "68Ah LFP")
MATERIAL_SHORT: Mapping[str, str] = {
    "20Ah LFP": "20Ah",
    "35Ah LFP": "35Ah",
    "68Ah LFP": "68Ah",
}
FEATURE_ORDER: Sequence[str] = ("Comb.-C", "Comb.-W", "Comb.-SOC")
FEATURE_COLORS: Mapping[str, str] = {
    "Single": "#9DB6CC",
    "Comb.-C": "#6BB7B2",
    "Comb.-W": "#F28E2B",
    "Comb.-SOC": "#73B66B",
}
MODEL_ORDER: Sequence[str] = ("linear", "rf", "xgb", "gpr", "mlp", "transformer", "informer")
SCORE_COLUMNS: Sequence[Tuple[str, str]] = (
    ("Accuracy_score", "Accuracy"),
    ("Stability_score", "Stability"),
    ("Inference_score", "Inference"),
    ("Fit_score", "Fit"),
)

NUMERIC_COLUMNS = {
    "mae_test_median",
    "mae_test_std",
    "combo_mae",
    "combo_mae_std",
    "single_baseline_mae",
    "mae_improvement_pct",
    "mae",
    "mae_std",
    "fit_time_s",
    "pred_time_us",
    "pred_time_s",
    "total_time_s",
    "rank",
    "rank_within_type",
    "pred_us",
    "fit_s",
    "Accuracy_score",
    "Stability_score",
    "Inference_score",
    "Fit_score",
    "Composite_score",
    "Composite_equal_weight_score",
}

def cm_to_in(cm: float) -> float:
    return cm / 2.54


def setup_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.75,
        "axes.labelsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "axes.unicode_minus": False,
    })


def zero_trim(value: float, _pos: int | None = None) -> str:
    if abs(value) < 1e-12:
        return "0"
    if abs(value) >= 1:
        return f"{value:.0f}"
    return f"{value:.2f}"


def _to_number(value: str) -> str | float:
    if value == "":
        return value
    try:
        number = float(value)
    except ValueError:
        return value
    if math.isfinite(number) and abs(number - round(number)) < 1e-12:
        return int(round(number))
    return number


def _coerce_row(row: MutableMapping[str, str | float]) -> Dict[str, str | float]:
    out: Dict[str, str | float] = {}
    for key, value in row.items():
        out[key] = _to_number(str(value)) if key in NUMERIC_COLUMNS else value
    return out


def read_table(root: Path, panel: str, table: str) -> List[Dict[str, str | float]]:
    path = root / panel / f"{panel}_{table}.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [_coerce_row(row) for row in csv.DictReader(stream)]
