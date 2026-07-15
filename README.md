# Network Intrusion Detection using Machine Learning

A production-quality machine learning project that detects malicious network traffic using classical ML algorithms. Built as part of the **CodTech IT Solutions** internship program.

---
<p align="center">
  <strong>Intern ID:</strong> CITS5452
</p>

---
## Project Overview

This system analyzes network connection features and classifies traffic as **Normal** or **Attack** (with optional multiclass support for DoS, Probe, R2L, and U2R attack categories). It uses a **Random Forest** classifier trained on benchmark intrusion detection datasets.

## Objectives

- Detect malicious network traffic in real-time
- Build a modular, reusable ML pipeline
- Provide educational documentation for learning ML & cybersecurity
- Generate comprehensive evaluation metrics and visualizations
- Serve as a portfolio-ready internship submission

## Supported Datasets

| Dataset | Description |
|---------|-------------|
| **NSL-KDD** | Improved version of KDD Cup 99, reduced redundancy |
| **KDD Cup 99** | Classic intrusion detection benchmark |
| **CICIDS2017** | Modern dataset with real-world attack patterns |
| **UNSW-NB15** | Hybrid of real and synthetic network traffic |

Place your CSV dataset in the `dataset/` folder and update `DATASET_PATH` in `main.py`.

## Folder Structure

```
Network-Intrusion-Detection/
│
├── dataset/            # Place your CSV datasets here
├── model/              # Saved models, scalers, encoders
├── output/             # Generated outputs
│   ├── plots/          # All visualizations (PNG)
│   └── reports/        # Evaluation metrics (TXT)
│
├── src/                # Source code
│   ├── data_loader.py  # Dataset loading & inspection
│   ├── preprocessing.py# Cleaning, encoding, splitting
│   ├── train.py        # Model training
│   ├── predict.py      # Inference on new data
│   ├── evaluation.py   # Metrics & visualizations
│   └── utils.py        # Helper functions
│
├── main.py             # Pipeline orchestrator
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── report.md           # Full project report
└── LEARNING_GUIDE.md   # Complete learning documentation
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Network-Intrusion-Detection.git
cd Network-Intrusion-Detection

# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# 1. Place your dataset in the dataset/ folder
# 2. Update DATASET_PATH in main.py if needed (default: dataset/KDDTrain+.csv)
# 3. Run the pipeline
python main.py
```

## Sample Output

```
============================================================
            NETWORK INTRUSION DETECTION SYSTEM
============================================================

 STEP 1: Loading Dataset
Loaded dataset with shape: (125973, 42)

 STEP 2: Data Cleaning
Removed 0 duplicate rows. Final shape: (125973, 42)

 STEP 7: Model Training
Training Random Forest Classifier...
Training complete.

 STEP 9: Model Evaluation
  Accuracy :  0.9977 (99.77%)
  Precision:  0.9977
  Recall   :  0.9977
  F1 Score :  0.9977
  ROC-AUC  :  0.9998
```

## Evaluation Metrics

| Metric      | Description                                    |
|-------------|------------------------------------------------|
| Accuracy    | Overall correct predictions / total predictions |
| Precision   | True Positives / (True Positives + False Positives) |
| Recall      | True Positives / (True Positives + False Negatives) |
| F1 Score    | Harmonic mean of Precision and Recall           |
| ROC-AUC     | Area Under the ROC Curve (binary classification) |

## Results

On the NSL-KDD dataset (KDDTrain+.csv), the Random Forest classifier achieves:

- **Accuracy**: ~99.7%
- **Precision**: ~99.7%
- **Recall**: ~99.7%
- **F1 Score**: ~99.7%
- **ROC-AUC**: ~0.999

## Future Improvements

- Implement deep learning models (CNNs, LSTMs)
- Real-time packet capture and prediction
- Web dashboard for live monitoring
- API endpoint for integration
- Automated hyperparameter tuning
- Support for additional datasets

## Acknowledgements

- **CodTech IT Solutions** for the internship opportunity
- NSL-KDD dataset creators (University of New Brunswick)
- scikit-learn developers

## Internship Information

| Detail | Value |
|--------|-------|
| Organization | CodTech IT Solutions |
| Intern ID | CITS5452 |
| Project | Network Intrusion Detection using ML |

## Author

**Intern Name** — CodTech IT Solutions Intern
Email: your-email@example.com
GitHub: https://github.com/yourusername

---

*This project was developed as part of the CodTech Internship Program.*
