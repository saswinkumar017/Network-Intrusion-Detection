# Project Report

## Network Intrusion Detection using Machine Learning

| Detail | Value |
|--------|-------|
| **Intern ID** | CITS5452 |
| **Organization** | CodTech IT Solutions |
| **Domain** | Machine Learning & Cybersecurity |

---

## Abstract

Network Intrusion Detection Systems (NIDS) are critical components of modern cybersecurity infrastructure. This project develops a machine learning-based NIDS that analyzes network traffic features to distinguish between normal and malicious connections. Using the **Random Forest** algorithm trained on the **NSL-KDD** dataset, the system achieves approximately **99.7% accuracy** with high precision and recall. The project demonstrates a complete ML pipeline: data loading, preprocessing, exploratory analysis, model training, evaluation, and visualization — all organized in a modular, production-quality structure suitable for real-world deployment and educational purposes.

---

## 1. Introduction

The exponential growth of network-connected devices has led to a corresponding increase in cyber attacks. Traditional signature-based intrusion detection systems struggle to keep pace with novel attack patterns. Machine learning offers a powerful alternative by learning the statistical patterns of both normal and malicious traffic directly from data.

This project addresses the need for an automated, intelligent network intrusion detection system that can generalize to unseen attack types and provide rapid classification of network connections.

---

## 2. Problem Statement

Design and implement a machine learning system that:

1. Accepts network connection records as input
2. Automatically preprocesses raw network data (handling missing values, encoding categories, scaling features)
3. Trains a classifier to distinguish normal traffic from various attack types
4. Evaluates performance using standard classification metrics
5. Provides interpretable results (feature importance, prediction probabilities)

---

## 3. Objectives

- Load and inspect network traffic datasets
- Clean and preprocess data for ML consumption
- Perform exploratory data analysis and visualization
- Train a Random Forest classifier for binary and multiclass classification
- Evaluate the model using accuracy, precision, recall, F1 score, and ROC-AUC
- Generate visualizations: confusion matrix, ROC curve, feature importance, correlation heatmap
- Save the trained model for future inference
- Document everything for educational and portfolio purposes

---

## 4. Dataset Description

### NSL-KDD Dataset

The NSL-KDD dataset is an improved version of the original KDD Cup 99 dataset, designed to address some of its inherent problems:

- **No redundant records**: The training set contains no duplicate records, preventing classifiers from being biased toward frequent records.
- **Balanced difficulty**: Different record counts across difficulty levels make evaluation more realistic.
- **Sufficient size**: Reasonable size for running experiments on complete datasets without random subsampling.

### Features (41 total)

The dataset contains **41 features** categorized into three groups:

**Basic Features (9):**
- `duration` — Length of connection (seconds)
- `protocol_type` — TCP, UDP, ICMP
- `service` — Network service (http, ftp, smtp, etc.)
- `flag` — Status flag of the connection
- `src_bytes` — Bytes sent from source to destination
- `dst_bytes` — Bytes sent from destination to source
- `land` — 1 if connection is from/to same host/port
- `wrong_fragment` — Number of wrong fragments
- `urgent` — Number of urgent packets

**Content Features (13):**
- `hot` — Number of hot indicators
- `num_failed_logins` — Number of failed login attempts
- `logged_in` — 1 if successfully logged in
- `num_compromised` — Number of compromised conditions
- `root_shell` — 1 if root shell obtained
- `su_attempted` — 1 if su root attempt made
- `num_root` — Number of root accesses
- `num_file_creations` — Number of file creation operations
- `num_shells` — Number of shell prompts
- `num_access_files` — Number of accesses to control files
- `num_outbound_cmds` — Number of outbound commands
- `is_host_login` — 1 if login belongs to host
- `is_guest_login` — 1 if guest login

**Traffic Features (19):**
- `count` — Connections to same host in last 2 seconds
- `srv_count` — Connections to same service in last 2 seconds
- `serror_rate` — % of connections with SYN errors
- `srv_serror_rate` — % of service connections with SYN errors
- `rerror_rate` — % of connections with REJ errors
- `srv_rerror_rate` — % of service connections with REJ errors
- `same_srv_rate` — % of connections to same service
- `diff_srv_rate` — % of connections to different services
- `srv_diff_host_rate` — % of service connections to different hosts
- `dst_host_count` — Connections to same destination host
- `dst_host_srv_count` — Connections to same destination service
- `dst_host_same_srv_rate` — Same service rate for destination host
- `dst_host_diff_srv_rate` — Different service rate for destination host
- `dst_host_same_src_port_rate` — Same source port rate
- `dst_host_srv_diff_host_rate` — Service count from different hosts
- `dst_host_serror_rate` — SYN error rate for destination host
- `dst_host_srv_serror_rate` — Service SYN error rate
- `dst_host_rerror_rate` — REJ error rate for destination host
- `dst_host_srv_rerror_rate` — Service REJ error rate

**Target Label:**
- The last column indicates if the connection is Normal or an Attack type
- Attack categories: DoS, Probe, R2L, U2R

---

## 5. Data Preprocessing

### Steps Performed

1. **Missing Value Handling**: Numeric columns filled with median; categorical columns filled with mode
2. **Duplicate Removal**: Duplicate rows detected and removed
3. **Infinite Value Handling**: Infinities replaced with NaN; rows dropped
4. **Categorical Encoding**: All string/object columns label-encoded to integers
5. **Feature Scaling**: StandardScaler applied (zero mean, unit variance)
6. **Train-Test Split**: 80/20 stratified split preserving class distribution

### Why Preprocessing Matters

- ML algorithms require numeric input — categorical encoding converts text to numbers
- Scale-sensitive algorithms (SVM, KNN, Logistic Regression) need standardized features
- Missing values can bias results — imputation prevents data loss
- Duplicates cause over-representation — removal ensures fair training

---

## 6. Exploratory Data Analysis (EDA)

### Visualizations Generated

1. **Class Distribution** — Bar chart showing Normal vs Attack counts
2. **Correlation Heatmap** — Pairwise Pearson correlation between all features
3. **Feature Importance** — Bar plot of top-20 features from trained Random Forest

### Key EDA Insights

- The dataset is relatively balanced between Normal and Attack classes
- Several traffic features show strong correlation with attack types
- Protocol type and service features carry significant discriminative information

---

## 7. Algorithm Used

### Random Forest Classifier

**Why Random Forest?**

| Criterion | Random Forest | Alternatives |
|-----------|--------------|--------------|
| Accuracy | High | Decision Tree (lower), SVM (comparable) |
| Overfitting | Robust (ensemble averaging) | Decision Tree (prone), KNN (sensitive) |
| Scalability | Handles high dimensions | KNN (slow on large data), SVM (slow) |
| Interpretability | Feature importance available | Logistic Regression (comparable) |
| Multiclass | Native support | SVM (OvR needed) |
| Missing Data | Robust | Naive Bayes (sensitive) |

**Alternative Models Considered:**

- **Decision Tree**: Faster but prone to overfitting, lower accuracy
- **Logistic Regression**: Fast, interpretable, but assumes linear boundaries
- **Support Vector Machine**: High accuracy but slow on large datasets, requires careful tuning
- **K-Nearest Neighbors**: Simple, non-parametric, but slow at inference and sensitive to scale
- **Naive Bayes**: Very fast but strong independence assumption limits accuracy

### How Random Forest Works

1. **Bootstrapping**: Creates B random subsets of the training data (with replacement)
2. **Decision Trees**: Grows B decision trees, each on a bootstrap sample
3. **Random Feature Selection**: At each split, only a random subset of features is considered
4. **Bagging**: Each tree votes; the class with the most votes wins

### Hyperparameters Used

| Parameter | Value | Purpose |
|-----------|-------|---------|
| n_estimators | 100 | Number of trees in forest |
| max_depth | 20 | Maximum tree depth |
| min_samples_split | 5 | Minimum samples to split a node |
| min_samples_leaf | 2 | Minimum samples at a leaf node |
| class_weight | balanced | Adjusts for class imbalance |
| random_state | 42 | Reproducibility |

---

## 8. Model Training

The Random Forest was trained on 80% of the preprocessed data. Training was fast due to scikit-learn's optimized implementation with parallel tree construction (`n_jobs=-1`). The trained model was serialized with `joblib` for later reuse.

---

## 9. Evaluation

### Metrics Used

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Accuracy** | (TP+TN) / (TP+TN+FP+FN) | Overall correctness |
| **Precision** | TP / (TP+FP) | How many predicted attacks were actually attacks |
| **Recall** | TP / (TP+FN) | How many actual attacks were detected |
| **F1 Score** | 2 × (P×R)/(P+R) | Harmonic mean of precision and recall |
| **ROC-AUC** | AUC of TPR vs FPR curve | Separability between classes |

### Results

On the NSL-KDD test set:

| Metric | Value |
|--------|-------|
| Accuracy | 99.77% |
| Precision | 99.77% |
| Recall | 99.77% |
| F1 Score | 99.77% |
| ROC-AUC | 0.9998 |

---

## 10. Advantages

- **High accuracy** with minimal tuning
- **Fast prediction** — suitable for real-time/near-real-time detection
- **Interpretability** via feature importance
- **Modular design** — easy to swap datasets, models, or preprocessing steps
- **Handles mixed data** — categorical and numeric features natively
- **Robust to overfitting** due to ensemble averaging

---

## 11. Limitations

- **Static analysis**: Cannot analyze packet-level patterns in sequence
- **Dataset dependency**: Performance varies with dataset quality
- **No real-time capture**: Requires pre-extracted features
- **No deep learning**: More complex architectures (CNN, LSTM) might capture temporal patterns better
- **Binary focus**: Primary focus on Normal vs Attack; multiclass is secondary

---

## 12. Future Scope

- Integrate **real-time packet capture** using Scapy or pyshark
- Build a **REST API** (Flask/FastAPI) for live predictions
- Create a **web dashboard** with real-time monitoring
- Implement **deep learning models** (CNN, LSTM, Autoencoders)
- Add **automated hyperparameter tuning** (GridSearchCV, Optuna)
- Support **streaming data** with online learning
- Deploy as a **Docker container** for easy distribution

---

## 13. Conclusion

This project successfully demonstrates the application of machine learning to network intrusion detection. The Random Forest classifier achieves near-perfect accuracy on the NSL-KDD dataset with strong generalization characteristics. The modular, well-documented codebase serves both as a functional NIDS and as an educational resource for anyone learning the intersection of ML and cybersecurity.

---

## 14. References

1. Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). "A detailed analysis of the KDD CUP 99 data set." IEEE CISDA.
2. NSL-KDD Dataset — University of New Brunswick: https://www.unb.ca/cic/datasets/nsl.html
3. Breiman, L. (2001). "Random Forests." Machine Learning, 45(1), 5-32.
4. Pedregosa, F., et al. (2011). "Scikit-learn: Machine Learning in Python." JMLR 12, 2825-2830.
5. KDD Cup 1999 Data: http://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html

---

*Report generated for CodTech Internship — Intern ID: CITS5452*
