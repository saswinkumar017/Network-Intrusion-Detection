"""
Evaluation module for Network Intrusion Detection.
Computes metrics, generates plots, and saves results.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)
from src.utils import colored, setup_logger, ensure_dir


logger = setup_logger("evaluation")

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)


def evaluate_model(y_true, y_pred, y_prob=None, class_names=None):
    """Compute all evaluation metrics and display them.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Prediction probabilities (optional, binary only)
        class_names: Names of classes (e.g., ['Normal', 'Attack'])

    Returns:
        Dictionary of computed metrics
    """
    if class_names is None:
        class_names = ["Class 0", "Class 1"]

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print("\n" + "=" * 60)
    print(colored(" EVALUATION METRICS ", "HEADER"))
    print("=" * 60)
    print(f"  {colored('Accuracy :', 'BOLD'):<20} {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  {colored('Precision:', 'BOLD'):<20} {precision:.4f}")
    print(f"  {colored('Recall   :', 'BOLD'):<20} {recall:.4f}")
    print(f"  {colored('F1 Score :', 'BOLD'):<20} {f1:.4f}")
    print("=" * 60)

    print("\n" + colored(" CLASSIFICATION REPORT ", "HEADER"))
    print("=" * 60)
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    print(report)

    n_classes = len(np.unique(y_true))

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "classification_report": report,
        "n_classes": n_classes,
    }

    if y_prob is not None and n_classes == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
        roc_auc = auc(fpr, tpr)
        metrics["roc_auc"] = roc_auc
        metrics["fpr"] = fpr
        metrics["tpr"] = tpr
        print(f"\n  {colored('ROC-AUC Score:', 'BOLD')} {roc_auc:.4f}")
    elif y_prob is not None and n_classes > 2:
        roc_auc = roc_auc_score_multiclass(y_true, y_prob)
        metrics["roc_auc"] = roc_auc
        print(f"\n  {colored('ROC-AUC Score (OvR):', 'BOLD')} {roc_auc:.4f}")

    return metrics


def roc_auc_score_multiclass(y_true, y_prob):
    """Compute ROC-AUC for multiclass using One-vs-Rest.

    Args:
        y_true: Ground truth labels
        y_prob: Prediction probability matrix (n_samples, n_classes)

    Returns:
        Mean ROC-AUC across all classes
    """
    from sklearn.metrics import roc_auc_score
    n_classes = y_prob.shape[1]
    y_true_bin = np.zeros((len(y_true), n_classes))
    for i in range(n_classes):
        y_true_bin[:, i] = (y_true == i).astype(int)
    try:
        return roc_auc_score(y_true_bin, y_prob, average="macro")
    except ValueError:
        return None


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Plot and save confusion matrix heatmap.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: File path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrix saved to: {save_path}")


def plot_roc_curve(fpr, tpr, roc_auc, save_path):
    """Plot and save ROC curve for binary classification.

    Args:
        fpr: False positive rates
        tpr: True positive rates
        roc_auc: Area under the ROC curve
        save_path: File path to save the plot
    """
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2,
             label=f"ROC Curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Classifier")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("Receiver Operating Characteristic (ROC) Curve", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"ROC curve saved to: {save_path}")


def plot_class_distribution(y, class_names, save_path):
    """Plot and save class distribution bar chart.

    Args:
        y: Labels array
        class_names: List of class names
        save_path: File path to save the plot
    """
    counts = pd.Series(y).value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    colors = sns.color_palette("viridis", len(counts))
    bars = plt.bar(range(len(counts)), counts.values, color=colors)
    for bar, count in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
                 str(count), ha="center", fontsize=10)
    plt.xticks(range(len(counts)), class_names, rotation=45)
    plt.title("Class Distribution", fontsize=14, fontweight="bold")
    plt.xlabel("Class", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Class distribution saved to: {save_path}")


def plot_feature_importance(model, feature_names, top_n=20, save_path=None):
    """Plot and save feature importance from a trained model.

    Works with Random Forest, Extra Trees, Decision Tree, etc.

    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature column names
        top_n: Number of top features to display
        save_path: Optional file path to save the plot
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]

        plt.figure(figsize=(10, 8))
        names = [feature_names[i] if i < len(feature_names) else f"Feature {i}"
                 for i in indices]
        plt.barh(range(len(indices)), importances[indices][::-1], color="teal")
        plt.yticks(range(len(indices)), names[::-1])
        plt.xlabel("Importance", fontsize=12)
        plt.title(f"Top {top_n} Feature Importances", fontsize=14, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150)
            plt.close()
            logger.info(f"Feature importance plot saved to: {save_path}")

        print("\n" + colored(f" TOP {top_n} FEATURE IMPORTANCES ", "HEADER"))
        print("=" * 60)
        for rank, idx in enumerate(indices[:top_n], 1):
            name = feature_names[idx] if idx < len(feature_names) else f"Feature_{idx}"
            print(f"  {rank:2d}. {name:<35} {importances[idx]:.4f}")
        print("=" * 60 + "\n")
    else:
        logger.warning("Model does not have feature_importances_ attribute.")


def plot_correlation_heatmap(df, save_path, figsize=(16, 12)):
    """Plot and save correlation heatmap for numeric features.

    Args:
        df: pandas DataFrame
        save_path: File path to save the plot
        figsize: Figure dimensions
    """
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    plt.figure(figsize=figsize)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, cmap="RdBu_r", center=0,
        square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.8}
    )
    plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Correlation heatmap saved to: {save_path}")


def save_metrics_to_file(metrics, save_path):
    """Save evaluation metrics dictionary to a text file.

    Args:
        metrics: Dictionary of metric names and values
        save_path: File path to save
    """
    with open(save_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write(" NETWORK INTRUSION DETECTION - EVALUATION REPORT\n")
        f.write("=" * 60 + "\n\n")

        for key, value in metrics.items():
            if key in ("fpr", "tpr", "classification_report"):
                continue
            f.write(f"{key.replace('_', ' ').title():30s}: {value}\n")

        if "classification_report" in metrics:
            f.write("\nClassification Report:\n")
            f.write("-" * 60 + "\n")
            f.write(metrics["classification_report"])

        f.write("\n" + "=" * 60 + "\n")
    logger.info(f"Metrics saved to: {save_path}")
