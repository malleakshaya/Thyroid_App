import base64
import io
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pgmpy.inference import VariableElimination


def load_artifacts(artifacts_dir):
    artifacts_dir = Path(artifacts_dir)
    with open(artifacts_dir / "bayes_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(artifacts_dir / "pipeline.json", "r", encoding="utf-8") as f:
        pipeline = json.load(f)
    return model, pipeline


def _transform_features(df, pipeline):
    df = df.copy()
    for col, fill in pipeline["fill_values"].items():
        if col in df.columns:
            df[col] = df[col].fillna(fill)
    for col in pipeline["cat_cols"]:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].astype(str)
        levels = pipeline["cat_levels"][col]
        df[col] = df[col].where(df[col].isin(levels), "Unknown")
    for col in pipeline["num_cols"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bins = np.array(pipeline["bin_edges"][col])
        labels = [f"bin_{i}" for i in range(len(bins) - 1)]
        df[col] = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True).astype(str)
    return df


def prepare_input(payload, pipeline):
    features = pipeline["features"]
    data = {}
    for feature in features:
        if feature in payload:
            data[feature] = [payload[feature]]
        else:
            data[feature] = ["Unknown"]
    if "TSH" in pipeline.get("cat_cols", []) and "TSH" in data:
        tsh_val = data["TSH"][0]
        if isinstance(tsh_val, (int, float)):
            data["TSH"] = [map_tsh_value(tsh_val)]
    df = pd.DataFrame(data)
    return _transform_features(df, pipeline)


def build_features_from_df(df, pipeline):
    data = {}
    feature_map = pipeline.get("feature_map", {})
    for feature in pipeline["features"]:
        source = feature_map.get(feature)
        if source and source in df.columns:
            if feature == "TSH" and feature in pipeline.get("cat_cols", []) and pd.api.types.is_numeric_dtype(df[source]):
                data[feature] = df[source].apply(map_tsh_value)
            else:
                data[feature] = df[source]
        elif feature in df.columns:
            if feature == "TSH" and feature in pipeline.get("cat_cols", []) and pd.api.types.is_numeric_dtype(df[feature]):
                data[feature] = df[feature].apply(map_tsh_value)
            else:
                data[feature] = df[feature]
        else:
            data[feature] = "Unknown"
    return pd.DataFrame(data)


def map_tsh_value(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Unknown"
    if value < 0.4:
        return "Low"
    if value <= 4.0:
        return "Normal"
    return "High"


def run_inference(model, pipeline, payload):
    inference = VariableElimination(model)
    processed = prepare_input(payload, pipeline)
    evidence = processed.iloc[0].to_dict()
    target = pipeline["target_col"]
    query = inference.query([target], evidence=evidence, show_progress=False)
    labels = list(query.state_names[target])
    probabilities = {labels[i]: float(query.values[i]) for i in range(len(labels))}
    return probabilities


def risk_level(probabilities):
    max_prob = max(probabilities.values())
    if max_prob >= 0.75:
        return "High Risk"
    if max_prob >= 0.5:
        return "Medium Risk"
    return "Low Risk"


def factor_contributions(model, pipeline, payload):
    base = run_inference(model, pipeline, payload)
    predicted = max(base, key=base.get)
    contributions = {}
    for feature in pipeline["features"]:
        reduced_payload = {k: v for k, v in payload.items() if k != feature}
        reduced = run_inference(model, pipeline, reduced_payload)
        contributions[feature] = base[predicted] - reduced.get(predicted, 0)
    total = sum(abs(v) for v in contributions.values()) or 1
    normalized = {k: v / total for k, v in contributions.items()}
    return predicted, base, normalized


def plot_probability_chart(probabilities):
    labels = list(probabilities.keys())
    values = list(probabilities.values())
    plt.figure(figsize=(5, 3))
    plt.bar(labels, values, color=["#2a9d8f", "#e9c46a", "#f4a261"])
    plt.ylim(0, 1)
    plt.ylabel("Probability")
    plt.tight_layout()
    buffer = io.BytesIO()
    plt.savefig(buffer, format="png")
    plt.close()
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def plot_contribution_chart(contributions):
    labels = list(contributions.keys())
    values = [contributions[k] for k in labels]
    colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in values]
    plt.figure(figsize=(6, 3))
    plt.bar(labels, values, color=colors)
    plt.axhline(0, color="gray", linewidth=1)
    plt.ylabel("Contribution")
    plt.tight_layout()
    buffer = io.BytesIO()
    plt.savefig(buffer, format="png")
    plt.close()
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def batch_predict(model, pipeline, df):
    df_features = build_features_from_df(df, pipeline)
    processed = _transform_features(df_features, pipeline)
    inference = VariableElimination(model)
    results = []
    target = pipeline["target_col"]
    for _, row in processed.iterrows():
        evidence = row.to_dict()
        query = inference.query([target], evidence=evidence, show_progress=False)
        labels = list(query.state_names[target])
        probs = {labels[i]: float(query.values[i]) for i in range(len(labels))}
        predicted = max(probs, key=probs.get)
        results.append({**probs, "prediction": predicted, "risk_level": risk_level(probs)})
    return pd.DataFrame(results)
