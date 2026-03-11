import json
from pathlib import Path

import numpy as np
import pandas as pd


def resolve_feature_mapping(df, aliases):
    mapping = {}
    for canonical, options in aliases.items():
        found = None
        for col in options:
            if col in df.columns:
                found = col
                break
        mapping[canonical] = found
    return mapping


def build_feature_frame(df, mapping):
    data = {}
    for canonical, col in mapping.items():
        if col is None:
            data[canonical] = "Unknown"
        else:
            data[canonical] = df[col]
    return pd.DataFrame(data)


def infer_label_mapping(series):
    unique = pd.Series(series).dropna().unique().tolist()
    if len(unique) == 0:
        return {}
    if series.dtype == object:
        mapping = {}
        for value in unique:
            lower = str(value).lower()
            if "hyper" in lower:
                mapping[value] = "Hyperthyroid"
            elif "hypo" in lower:
                mapping[value] = "Hypothyroid"
            elif "normal" in lower:
                mapping[value] = "Normal"
        if len(mapping) == len(unique):
            return mapping
    unique_sorted = sorted(unique)
    target_order = ["Normal", "Hypothyroid", "Hyperthyroid"]
    mapping = {}
    for idx, value in enumerate(unique_sorted[:3]):
        mapping[value] = target_order[idx]
    return mapping


def apply_label_mapping(series, mapping):
    return series.map(mapping).fillna(series)


def detect_columns(df):
    cat_cols = []
    num_cols = []
    for col in df.columns:
        if df[col].dtype == object:
            cat_cols.append(col)
        else:
            num_cols.append(col)
    return cat_cols, num_cols


def compute_bin_edges(series, n_bins):
    clean = series.dropna()
    if clean.nunique() < 2:
        min_val = clean.min() if len(clean) else 0
        max_val = clean.max() if len(clean) else 1
        return np.array([min_val - 1e-6, max_val + 1e-6])
    quantiles = np.linspace(0, 1, n_bins + 1)
    bins = clean.quantile(quantiles).unique()
    if len(bins) < 2:
        min_val = clean.min()
        max_val = clean.max()
        return np.array([min_val - 1e-6, max_val + 1e-6])
    bins = np.sort(bins)
    bins[0] -= 1e-6
    bins[-1] += 1e-6
    return bins


def fit_preprocessor(df):
    cat_cols, num_cols = detect_columns(df)
    fill_values = {}
    cat_levels = {}
    for col in cat_cols:
        mode = df[col].mode(dropna=True)
        fill = mode.iloc[0] if not mode.empty else "Unknown"
        fill_values[col] = fill
        levels = sorted(df[col].dropna().astype(str).unique().tolist())
        if "Unknown" not in levels:
            levels.append("Unknown")
        cat_levels[col] = levels
    bin_edges = {}
    for col in num_cols:
        median = df[col].median()
        fill_values[col] = median
        bin_edges[col] = compute_bin_edges(df[col], n_bins=4)
    return {
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "fill_values": fill_values,
        "cat_levels": cat_levels,
        "bin_edges": bin_edges,
    }


def transform_features(df, preproc):
    df = df.copy()
    for col, fill in preproc["fill_values"].items():
        if col in df.columns:
            df[col] = df[col].fillna(fill)
    for col in preproc["cat_cols"]:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].astype(str)
        levels = preproc["cat_levels"][col]
        df[col] = df[col].where(df[col].isin(levels), "Unknown")
    for col in preproc["num_cols"]:
        if col not in df.columns:
            df[col] = 0
        bins = preproc["bin_edges"][col]
        labels = [f"bin_{i}" for i in range(len(bins) - 1)]
        df[col] = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True).astype(str)
    return df


def save_pipeline(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_pipeline(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
