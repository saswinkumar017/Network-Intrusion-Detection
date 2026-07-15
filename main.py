#!/usr/bin/env python3
"""
Network Intrusion Detection using Machine Learning

A complete pipeline for detecting malicious network traffic using
classical Machine Learning (Random Forest).

Author: CodTech Intern (CITS5452)
Organization: CodTech IT Solutions
"""

import os
import sys
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from src.utils import colored, setup_logger, ensure_dir, timestamp
from src.data_loader import load_dataset, display_info, class_distribution
from src.preprocessing import (
    clean_data,
    detect_label_column,
    encode_labels,
    encode_categorical_features,
    scale_features,
    split_data,
)
from src.train import train_random_forest, save_model
from src.evaluation import (
    evaluate_model,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_class_distribution,
    plot_feature_importance,
    plot_correlation_heatmap,
    save_metrics_to_file,
)
from src.predict import predict_sample, predict_batch, display_prediction


logger = setup_logger("main")


def main():
    """Run the complete Network Intrusion Detection pipeline."""
    print("\n" + "=" * 70)
    print(colored(" NETWORK INTRUSION DETECTION SYSTEM ", "HEADER"))
    print(colored("     Using Machine Learning (Random Forest)     ", "CYAN"))
    print("=" * 70)

    # ---- CONFIGURATION ----
    DATASET_PATH = "dataset/KDDTrain+.csv"
    OUTPUT_DIR = "output"
    PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
    REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")
    MODEL_DIR = "model"

    for d in [OUTPUT_DIR, PLOTS_DIR, REPORTS_DIR, MODEL_DIR]:
        ensure_dir(d)

    ts = timestamp()

    # ---- STEP 1: LOAD DATASET ----
    print("\n" + colored("=" * 60, "YELLOW"))
    print(colored(" STEP 1: Loading Dataset ", "YELLOW"))
    print(colored("=" * 60, "YELLOW"))

    if not os.path.exists(DATASET_PATH):
        logger.error(f"Dataset not found at: {DATASET_PATH}")
        print(colored(
            f"\n[!] Dataset not found. Please place a CSV file at: {DATASET_PATH}",
            "RED"
        ))
        print(colored(
            "     Alternatively, update DATASET_PATH in main.py",
            "YELLOW"
        ))
        sys.exit(1)

    df = load_dataset(DATASET_PATH)
    display_info(df)

    # ---- STEP 2: DATA CLEANING ----
    print(colored("=" * 60, "YELLOW"))
    print(colored(" STEP 2: Data Cleaning ", "YELLOW"))
    print(colored("=" * 60, "YELLOW"))

    df_clean = clean_data(df)

    # ---- STEP 3: EXPLORATORY DATA ANALYSIS ----
    print(colored("=" * 60, "YELLOW"))
    print(colored(" STEP 3: Exploratory Data Analysis ", "YELLOW"))
    print(colored("=" * 60, "YELLOW"))

    label_col = detect_label_column(df_clean)

    print(colored(f"\nDetected label column: '{label_col}'", "CYAN"))

    class_distribution(df_clean, label_col)

    plot_correlation_heatmap(
        df_clean,
        save_path=os.path.join(PLOTS_DIR, f"correlation_heatmap_{ts}.png")
    )

    # ---- STEP 4: SEPARATE FEATURES & TARGET ----
    print(colored("=" * 60, "YELLOW"))
    print(colored(" STEP 4: Feature/Target Separation & Encoding ", "YELLOW"))
    print(colored("=" * 60, "YELLOW"))

    X = df_clean.drop(columns=[label_col])
    y = df_clean[label_col]

    y_encoded, label_encoder = encode_labels(y)
    class_names = label_encoder.classes_
    print(colored(f"Classes: {list(class_names)}", "GREEN"))

    X_encoded, feature_encoders = encode_categorical_features(X, exclude_cols=[])
    feature_names = X_encoded.columns.tolist()
    print(colored(f"Feature columns ({len(feature_names)}):", "CYAN"))
    for fn in feature_names:
        print(f"    - {fn}")

    # ---- STEP 5: TRAIN-TEST SPLIT ----
    print("\n" + colored("=" * 60, "YELLOW"))
    print(colored(" STEP 5: Train-Test Split ", "YELLOW"))
    print(colored("=" * 60, "YELLOW"))

    X_train, X_test, y_train, y_test = split_data(
        X_encoded, y_encoded, test_size=0.2, random_state=42
    )

    # ---- STEP 6: FEATURE SCALING ----
    print("\n" + colored("=" * 60, "YELLOW"))
    print(colored(" STEP 6: Feature Scaling ", "YELLOW"))
    print(colored("=" * 60, "YELLOW"))

    X_train_scaled, scaler = scale_features(X_train, method="standard")
    X_test_scaled = scaler.transform(X_test)

    # ---- STEP 7: TRAIN MODEL ----
    print("\n" + colored("=" * 60, "YELLOW"))
    print(colored(" STEP 7: Model Training ", "YELLOW"))
    print(colored("=" * 60, "YELLOW"))

    model = train_random_forest(X_train_scaled, y_train)

    model_path = os.path.join(MODEL_DIR, f"random_forest_model_{ts}.pkl")
    save_model(model, model_path)

    scaler_path = os.path.join(MODEL_DIR, f"scaler_{ts}.pkl")
    ensure_dir(MODEL_DIR)
    joblib.dump(scaler, scaler_path)
    logger.info(f"Scaler saved to: {scaler_path}")

    enc_path = os.path.join(MODEL_DIR, f"label_encoder_{ts}.pkl")
    joblib.dump(label_encoder, enc_path)
    logger.info(f"Label encoder saved to: {enc_path}")

    # ---- STEP 8: PREDICTION ----
    print("\n" + colored("=" * 60, "YELLOW"))
    print(colored(" STEP 8: Prediction on Test Set ", "YELLOW"))
    print(colored("=" * 60, "YELLOW"))

    y_pred = model.predict(X_test_scaled)

    y_prob = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_scaled)

    # ---- STEP 9: EVALUATION ----
    print("\n" + colored("=" * 60, "YELLOW"))
    print(colored(" STEP 9: Model Evaluation ", "YELLOW"))
    print(colored("=" * 60, "YELLOW"))

    metrics = evaluate_model(y_test, y_pred, y_prob, class_names=class_names)

    # ---- STEP 10: VISUALIZATIONS ----
    print("\n" + colored("=" * 60, "YELLOW"))
    print(colored(" STEP 10: Generating Visualizations ", "YELLOW"))
    print(colored("=" * 60, "YELLOW"))

    plot_confusion_matrix(
        y_test, y_pred, class_names,
        save_path=os.path.join(PLOTS_DIR, f"confusion_matrix_{ts}.png")
    )

    if metrics.get("n_classes", 2) == 2 and "fpr" in metrics:
        plot_roc_curve(
            metrics["fpr"], metrics["tpr"], metrics["roc_auc"],
            save_path=os.path.join(PLOTS_DIR, f"roc_curve_{ts}.png")
        )

    plot_class_distribution(
        y_test, class_names,
        save_path=os.path.join(PLOTS_DIR, f"class_distribution_{ts}.png")
    )

    plot_feature_importance(
        model, feature_names, top_n=20,
        save_path=os.path.join(PLOTS_DIR, f"feature_importance_{ts}.png")
    )

    # ---- SAVE METRICS ----
    metrics_path = os.path.join(REPORTS_DIR, f"evaluation_metrics_{ts}.txt")
    save_metrics_to_file(metrics, metrics_path)

    # ---- SAMPLE PREDICTION ----
    print("\n" + colored("=" * 60, "YELLOW"))
    print(colored(" SAMPLE PREDICTION DEMONSTRATION ", "YELLOW"))
    print(colored("=" * 60, "YELLOW"))

    sample = X_test_scaled[0]
    result = {}
    pred = model.predict(sample.reshape(1, -1))[0]
    result["prediction_numeric"] = int(pred)
    result["prediction_label"] = str(label_encoder.inverse_transform([pred])[0])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(sample.reshape(1, -1))[0]
        result["probabilities"] = probs.tolist()
        for i, p in enumerate(probs):
            cls_name = label_encoder.inverse_transform([i])[0]
            result[f"prob_{cls_name}"] = float(p)

    display_prediction(result)

    # ---- SUMMARY ----
    print("\n" + colored("=" * 70, "GREEN"))
    print(colored(" PIPELINE COMPLETE ", "GREEN"))
    print(colored("=" * 70, "GREEN"))
    print(f"  Model:              {model_path}")
    print(f"  Scaler:             {scaler_path}")
    print(f"  Label Encoder:      {enc_path}")
    print(f"  Evaluation Metrics: {metrics_path}")
    print(f"  Plots:              {PLOTS_DIR}/")
    print(colored("=" * 70, "GREEN") + "\n")


if __name__ == "__main__":
    import joblib
    main()
