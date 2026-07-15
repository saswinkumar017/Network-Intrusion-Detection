"""
Training module for Network Intrusion Detection.
Trains a Random Forest classifier and saves the trained model.
"""

import joblib
from sklearn.ensemble import RandomForestClassifier
from src.utils import colored, setup_logger, ensure_dir


logger = setup_logger("train")


def train_random_forest(X_train, y_train, **kwargs):
    """Train a Random Forest Classifier.

    Default hyperparameters are set for intrusion detection tasks.
    Override any parameter via kwargs.

    Args:
        X_train: Training feature matrix
        y_train: Training labels
        **kwargs: Additional parameters for RandomForestClassifier

    Returns:
        Trained RandomForestClassifier instance
    """
    params = {
        "n_estimators": 100,
        "max_depth": 20,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": 42,
        "n_jobs": -1,
        "class_weight": "balanced",
    }
    params.update(kwargs)

    logger.info("Training Random Forest Classifier...")
    logger.info(f"Parameters: {params}")

    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    logger.info(f"Training complete. Model: {type(model).__name__}")
    logger.info(f"Number of estimators used: {model.n_estimators}")

    return model


def save_model(model, filepath):
    """Save trained model to disk using joblib.

    Args:
        model: Trained sklearn model
        filepath: Path to save the model file
    """
    ensure_dir(os.path.dirname(filepath))
    joblib.dump(model, filepath)
    logger.info(f"Model saved to: {filepath}")


def load_model(filepath):
    """Load a trained model from disk.

    Args:
        filepath: Path to the saved model file

    Returns:
        Loaded sklearn model
    """
    if not os.path.exists(filepath):
        logger.error(f"Model file not found: {filepath}")
        raise FileNotFoundError(f"Model file not found: {filepath}")
    model = joblib.load(filepath)
    logger.info(f"Model loaded from: {filepath}")
    return model


# Required import for path operations
import os
