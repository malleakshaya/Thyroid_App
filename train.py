import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination
from pgmpy.models import BayesianNetwork
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

from pipeline import (
    apply_label_mapping,
    build_feature_frame,
    fit_preprocessor,
    infer_label_mapping,
    load_pipeline,
    resolve_feature_mapping,
    save_pipeline,
    transform_features,
)


def load_dataset(path, limit=None):
    df = pd.read_csv(path)
    if limit is not None and limit > 0:
        df = df.head(limit)
    return df


def generate_eda(df, output_dir, target_col):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        plt.figure(figsize=(10, 6))
        df[numeric_cols].hist(bins=20, figsize=(14, 10))
        plt.tight_layout()
        plt.savefig(output_dir / "numeric_distributions.png")
        plt.close()
        plt.figure(figsize=(10, 8))
        sns.heatmap(df[numeric_cols].corr(), cmap="viridis", annot=False)
        plt.tight_layout()
        plt.savefig(output_dir / "correlation_heatmap.png")
        plt.close()
    if target_col in df.columns:
        plt.figure(figsize=(6, 4))
        df[target_col].value_counts().plot(kind="bar")
        plt.tight_layout()
        plt.savefig(output_dir / "target_distribution.png")
        plt.close()


def build_network(features, target):
    edges = []
    if "Gender" in features and "Pregnancy_Status" in features:
        edges.append(("Gender", "Pregnancy_Status"))
    for feature in features:
        edges.append((feature, target))
    return BayesianNetwork(edges)


def evaluate_model(model, test_df, target_col, labels, output_dir):
    inference = VariableElimination(model)
    y_true = test_df[target_col].tolist()
    y_pred = []
    y_prob = []
    for _, row in test_df.iterrows():
        evidence = row.drop(target_col).to_dict()
        query = inference.query([target_col], evidence=evidence, show_progress=False)
        prob = query.values
        y_prob.append(prob)
        y_pred.append(labels[int(np.argmax(prob))])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "labels": labels,
        "confusion_matrix": cm.tolist(),
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png")
    plt.close()
    y_true_bin = label_binarize(y_true, classes=labels)
    y_prob = np.array(y_prob)
    if y_prob.shape[1] == len(labels):
        auc = roc_auc_score(y_true_bin, y_prob, multi_class="ovr")
        with open(output_dir / "roc_auc.txt", "w", encoding="utf-8") as f:
            f.write(str(auc))
        plt.figure(figsize=(6, 5))
        for idx, label in enumerate(labels):
            fpr, tpr, _ = roc_curve(y_true_bin[:, idx], y_prob[:, idx])
            plt.plot(fpr, tpr, label=label)
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "roc_curve.png")
        plt.close()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    default_data = Path("ThyroTrack-MV Processed Dataset.csv")
    parser.add_argument("--data", default=str(default_data))
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--eda", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    df = load_dataset(data_path, limit=args.limit if args.limit > 0 else None)
    aliases = {
        "Age": ["Age"],
        "Gender": ["Gender"],
        "TSH": ["TSH", "TSH_Risk_Level"],
        "T3": ["T3", "Reverse_T3_Index"],
        "T4": ["T4", "Thyroglobulin_Level_Predicted", "Calcitonin_Level_Predicted"],
        "Pregnancy_Status": ["Pregnancy_Status"],
        "Family_History": ["Family_History"],
    }
    feature_map = resolve_feature_mapping(df, aliases)
    features = [key for key, col in feature_map.items() if col is not None or key == "Pregnancy_Status"]
    df_features = build_feature_frame(df, feature_map)
    target_col = "Diagnosis_Label"
    if target_col not in df.columns:
        raise ValueError("Diagnosis_Label column not found in dataset.")
    label_mapping = infer_label_mapping(df[target_col])
    df_target = apply_label_mapping(df[target_col], label_mapping)
    df_model = pd.concat([df_features, df_target.rename(target_col)], axis=1)
    if args.eda:
        generate_eda(df_model, Path(args.output) / "eda", target_col)
    train_df, test_df = train_test_split(df_model, test_size=0.2, random_state=42, stratify=df_model[target_col])
    preproc = fit_preprocessor(train_df[features])
    train_proc = transform_features(train_df[features], preproc)
    test_proc = transform_features(test_df[features], preproc)
    train_final = pd.concat([train_proc, train_df[target_col].reset_index(drop=True)], axis=1)
    test_final = pd.concat([test_proc, test_df[target_col].reset_index(drop=True)], axis=1)
    model = build_network(features, target_col)
    model.fit(train_final, estimator=BayesianEstimator, prior_type="BDeu", equivalent_sample_size=5)
    labels = sorted(train_final[target_col].unique().tolist())
    metrics = evaluate_model(model, test_final, target_col, labels, Path(args.output) / "metrics")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "bayes_model.pkl"
    with open(model_path, "wb") as f:
        import pickle

        pickle.dump(model, f)
    fill_values = {}
    for key, value in preproc["fill_values"].items():
        if isinstance(value, (np.integer, np.floating)):
            fill_values[key] = float(value)
        else:
            fill_values[key] = value
    pipeline_payload = {
        "feature_map": feature_map,
        "features": features,
        "target_col": target_col,
        "label_mapping": label_mapping,
        "cat_cols": preproc["cat_cols"],
        "num_cols": preproc["num_cols"],
        "fill_values": fill_values,
        "cat_levels": preproc["cat_levels"],
        "bin_edges": {k: v.tolist() for k, v in preproc["bin_edges"].items()},
        "metrics": metrics,
    }
    save_pipeline(output_dir / "pipeline.json", pipeline_payload)


if __name__ == "__main__":
    main()
