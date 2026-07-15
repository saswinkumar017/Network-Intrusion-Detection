"""
Dataset loader for Network Intrusion Detection.
Loads CSV data, displays summary information, and returns a pandas DataFrame.
"""

import pandas as pd
import numpy as np
from src.utils import colored, setup_logger


logger = setup_logger("data_loader")


def load_dataset(filepath, header="infer", names=None, sep=","):
    """Load a CSV dataset and display basic information.

    Args:
        filepath: Path to the CSV file
        header: Row to use as column names (default: infer)
        names: List of column names if header is None
        sep: Delimiter (default: comma)

    Returns:
        pandas DataFrame containing the dataset
    """
    try:
        logger.info(f"Loading dataset from: {filepath}")
        df = pd.read_csv(filepath, header=header, names=names, sep=sep)
        logger.info(f"Dataset loaded successfully with shape: {df.shape}")
        return df
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}")
        raise
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        raise


def display_info(df):
    """Print comprehensive dataset summary to console.

    Args:
        df: pandas DataFrame to describe
    """
    print("\n" + "=" * 60)
    print(colored(" DATASET INFORMATION ", "HEADER"))
    print("=" * 60)

    print(colored(f"\n[1] Shape: {df.shape[0]} rows x {df.shape[1]} columns", "CYAN"))

    print(colored("\n[2] Column Names and Data Types:", "CYAN"))
    dtypes = pd.DataFrame({
        "Column": df.columns,
        "Dtype": [str(df[c].dtype) for c in df.columns],
        "Non-Null Count": df.count().values,
        "Null Count": df.isnull().sum().values,
    })
    print(dtypes.to_string(index=False))

    print(colored("\n[3] Missing Values Per Column:", "CYAN"))
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        print(missing.to_string())
    else:
        print("No missing values found.")

    print(colored("\n[4] Duplicate Records:", "CYAN"))
    dup_count = df.duplicated().sum()
    print(f"Total duplicate rows: {dup_count} ({dup_count/len(df)*100:.2f}%)")

    print(colored("\n[5] Descriptive Statistics (Numeric):", "CYAN"))
    print(df.describe().to_string())

    print("\n" + "=" * 60 + "\n")


def class_distribution(df, target_col=None):
    """Display class distribution for the target column.

    Automatically detects the target column if not specified by looking
    for common label column names.

    Args:
        df: pandas DataFrame
        target_col: Name of the label/target column

    Returns:
        Name of the detected target column
    """
    if target_col is None:
        target_col = df.columns[-1]

    print(colored(" CLASS DISTRIBUTION ", "HEADER"))
    print("=" * 60)

    counts = df[target_col].value_counts()
    total = len(df)

    for cls, cnt in counts.items():
        pct = cnt / total * 100
        bar = "#" * int(pct / 2)
        print(f"  {str(cls):<15} {cnt:<8} ({pct:5.2f}%) {bar}")

    print("=" * 60 + "\n")
    return target_col
