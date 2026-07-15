"""
Preprocessing pipeline for Network Intrusion Detection.
Handles data cleaning, encoding, scaling, and train-test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from src.utils import colored, setup_logger


logger = setup_logger("preprocessing")


def clean_data(df):
    """Clean the dataset by handling missing values and duplicates.

    - Drops columns that are all NaN
    - Fills numeric NaN with median
    - Fills categorical NaN with mode
    - Removes duplicate rows
    - Removes rows with infinite values

    Args:
        df: Raw pandas DataFrame

    Returns:
        Cleaned pandas DataFrame
    """
    logger.info("Starting data cleaning...")

    before = df.shape

    df = df.dropna(axis=1, how="all")
    logger.info(f"Dropped all-NaN columns. Shape: {df.shape}")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=["object"]).columns

    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            logger.info(f"Filled NaN in numeric column '{col}' with median ({median_val:.4f})")

    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            logger.info(f"Filled NaN in categorical column '{col}' with mode ('{mode_val}')")

    dup_before = df.duplicated().sum()
    if dup_before > 0:
        df.drop_duplicates(inplace=True)
        logger.info(f"Removed {dup_before} duplicate rows. Shape: {df.shape}")
    else:
        logger.info("No duplicate rows found.")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    logger.info(f"Final shape after cleaning: {df.shape} (was {before})")

    return df


def detect_label_column(df):
    """Detect the label/target column by common names or last position.

    Common label column names: label, class, attack, target, y

    Args:
        df: pandas DataFrame

    Returns:
        Name of the detected label column
    """
    candidates = ["label", "class", "attack", "target", "y",
                   "Label", "Class", "Attack", "Target",
                   "outcome", "Outcome"]
    for col in df.columns:
        if col.lower() in [c.lower() for c in candidates]:
            logger.info(f"Detected label column: '{col}'")
            return col
    logger.warning("No standard label column found. Using last column: '%s'", df.columns[-1])
    return df.columns[-1]


def encode_labels(y):
    """Encode string labels into numeric values.

    Maps: 'normal'/'benign' -> 0, any attack label -> 1 for binary.
    For multiclass, each category gets a unique integer.

    Args:
        y: pandas Series of labels

    Returns:
        (encoded_y, label_encoder) tuple
    """
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    logger.info(f"Label encoding mapping: {mapping}")
    return y_encoded, le


def encode_categorical_features(df, exclude_cols=None):
    """Encode categorical features using Label Encoding.

    Args:
        df: pandas DataFrame
        exclude_cols: List of column names to exclude (e.g., label column)

    Returns:
        (encoded_df, encoders_dict) tuple
    """
    if exclude_cols is None:
        exclude_cols = []

    df_copy = df.copy()
    encoders = {}

    for col in df_copy.columns:
        if col in exclude_cols:
            continue
        if df_copy[col].dtype == "object":
            le = LabelEncoder()
            df_copy[col] = le.fit_transform(df_copy[col].astype(str))
            encoders[col] = le
            logger.info(f"Encoded categorical column: '{col}'")

    return df_copy, encoders


def scale_features(X, method="standard"):
    """Scale numeric features using standardization or normalization.

    Args:
        X: Feature matrix (numpy array or DataFrame)
        method: 'standard' for StandardScaler, 'minmax' for MinMaxScaler

    Returns:
        (scaled_X, scaler) tuple
    """
    if method == "minmax":
        scaler = MinMaxScaler()
        logger.info("Applying MinMaxScaler (normalization)...")
    else:
        scaler = StandardScaler()
        logger.info("Applying StandardScaler (standardization)...")

    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def split_data(X, y, test_size=0.2, val_size=0.0, random_state=42):
    """Split dataset into train, optional validation, and test sets.

    Args:
        X: Feature matrix
        y: Target labels
        test_size: Proportion for test set
        val_size: Proportion for validation set (0.0 means no val set)
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (X_train, X_test, y_train, y_test) or
        (X_train, X_val, X_test, y_train, y_val, y_test) if val_size > 0
    """
    if val_size > 0:
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=(test_size + val_size), random_state=random_state, stratify=y
        )
        val_ratio = val_size / (test_size + val_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=(test_size / (test_size + val_size)),
            random_state=random_state, stratify=y_temp
        )
        logger.info(
            f"Data split: train={X_train.shape[0]}, val={X_val.shape[0]}, "
            f"test={X_test.shape[0]}"
        )
        return X_train, X_val, X_test, y_train, y_val, y_test
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        logger.info(f"Data split: train={X_train.shape[0]}, test={X_test.shape[0]}")
        return X_train, X_test, y_train, y_test
