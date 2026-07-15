"""
Prediction module for Network Intrusion Detection.
Makes predictions on new network traffic data using a trained model.
"""

import numpy as np
import pandas as pd
from src.utils import colored, setup_logger


logger = setup_logger("predict")


def predict_sample(model, scaler, label_encoder, sample, feature_names=None):
    """Predict the class of a single network traffic sample.

    Args:
        model: Trained classifier
        scaler: Fitted StandardScaler or MinMaxScaler
        label_encoder: Fitted LabelEncoder for decoding predictions
        sample: List, numpy array, or dict representing one sample
        feature_names: Optional list of feature names (required if sample is dict)

    Returns:
        Dictionary with prediction results
    """
    if isinstance(sample, dict):
        if feature_names is None:
            feature_names = list(sample.keys())
        sample_array = np.array([sample[f] for f in feature_names]).reshape(1, -1)
    else:
        sample_array = np.array(sample).reshape(1, -1)

    sample_scaled = scaler.transform(sample_array)

    pred_numeric = model.predict(sample_scaled)[0]
    pred_label = label_encoder.inverse_transform([pred_numeric])[0]

    result = {
        "prediction_numeric": int(pred_numeric),
        "prediction_label": str(pred_label),
    }

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(sample_scaled)[0]
        result["probabilities"] = probs.tolist()
        for i, prob in enumerate(probs):
            cls_name = label_encoder.inverse_transform([i])[0]
            result[f"prob_{cls_name}"] = float(prob)

    return result


def predict_batch(model, scaler, label_encoder, X):
    """Predict classes for a batch of samples.

    Args:
        model: Trained classifier
        scaler: Fitted scaler
        label_encoder: Fitted LabelEncoder
        X: Feature matrix (numpy array or DataFrame)

    Returns:
        Tuple of (numeric_predictions, label_predictions, probabilities or None)
    """
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)
    labels = label_encoder.inverse_transform(preds)

    probs = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_scaled)

    return preds, labels, probs


def display_prediction(result):
    """Pretty-print prediction results to console.

    Args:
        result: Dictionary from predict_sample()
    """
    print("\n" + "=" * 50)
    print(colored(" PREDICTION RESULT ", "HEADER"))
    print("=" * 50)
    label = result["prediction_label"].upper()
    if label in ("NORMAL", "BENIGN", "0"):
        print(f"  Traffic Type: {colored(label, 'GREEN')}")
    else:
        print(f"  Traffic Type: {colored(label, 'RED')}")

    if "probabilities" in result:
        print(f"\n  {colored('Prediction Probabilities:', 'BOLD')}")
        for key, val in result.items():
            if key.startswith("prob_"):
                cls_name = key.replace("prob_", "")
                bar_len = int(val * 30)
                bar = "#" * bar_len
                print(f"    {cls_name:<15} {val:6.2%}  {bar}")
    print("=" * 50 + "\n")
