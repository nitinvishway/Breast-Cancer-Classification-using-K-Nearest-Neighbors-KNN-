# AI-ML Assignment 4: Breast Cancer Classification using K-Nearest Neighbors (KNN)

A machine learning classification model to diagnose breast cancer tumors as **Malignant (M)** or **Benign (B)** using the **K-Nearest Neighbors (KNN)** algorithm.

---

## 📌 Objective
Develop a machine learning model using **K-Nearest Neighbors (KNN)** ($K = 5$) on the **Breast Cancer Wisconsin Diagnostic Dataset** to accurately classify tumors into Malignant or Benign based on diagnostic measurements.

---

## 📊 Dataset Link
- **Dataset Name:** Breast Cancer Wisconsin Diagnostic Dataset
- **Kaggle Link:** [Breast Cancer Wisconsin Dataset on Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)

*(Note: Per submission guidelines, the dataset is linked above rather than committed directly to GitHub).*

---

## 🛠️ Libraries Used
- **Python 3.12+**
- **Pandas:** Data loading, structure exploration, and summary statistics.
- **NumPy:** Numerical arrays and mathematical operations.
- **scikit-learn:** 
  - `KNeighborsClassifier` (KNN Model implementation)
  - `StandardScaler` (Feature standardization)
  - `LabelEncoder` (Target variable encoding)
  - `train_test_split` (80/20 dataset partitioning)
  - Evaluation metrics: `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `classification_report`

---

## ⚙️ Methodology

1. **Data Understanding (Task 1):**
   - Loaded the dataset containing 569 instances and 30 continuous numerical features.
   - Identified **Numerical Features (30):** `radius_mean`, `texture_mean`, `perimeter_mean`, `area_mean`, `smoothness_mean`, `compactness_mean`, `concavity_mean`, `concave_points_mean`, `symmetry_mean`, `fractal_dimension_mean`, and their corresponding standard errors (`_se`) and worst values (`_worst`).
   - Identified **Target Variable:** `diagnosis` (`'M'` = Malignant: 212 samples, `'B'` = Benign: 357 samples).

2. **Data Preprocessing (Task 2):**
   - Verified **0 missing values** across all columns.
   - Removed unnecessary non-predictive columns (`id`).
   - Encoded target variable using `LabelEncoder()` (`'B'` $\rightarrow$ 0, `'M'` $\rightarrow$ 1).
   - Split dataset into **80% Training** (455 samples) and **20% Testing** (114 samples) using `random_state=42`.
   - Applied **StandardScaler** to normalize feature scales ($\mu = 0, \sigma = 1$), preventing features with large values (e.g., `area`) from dominating distance calculations.

3. **Model Development (Task 3):**
   - Initialized `KNeighborsClassifier(n_neighbors=5)` with Euclidean distance metric.
   - Trained the model on `X_train_scaled` and `y_train`.
   - Generated predictions `y_pred` on `X_test_scaled`.

---

## 📈 Results & Evaluation

### Classification Metrics (Test Set, $K = 5$)

| Metric | Score | Percentage |
| :--- | :---: | :---: |
| **Accuracy Score** | **0.9474** | **94.74%** |
| **Precision Score** | **0.9302** | **93.02%** |
| **Recall Score** | **0.9302** | **93.02%** |
| **F1-Score** | **0.9302** | **93.02%** |

### Confusion Matrix

| | Predicted Benign (0) | Predicted Malignant (1) |
| :--- | :---: | :---: |
| **Actual Benign (0)** | **68** (TN) | 3 (FP) |
| **Actual Malignant (1)** | 3 (FN) | **40** (TP) |

### Key Observations:
1. **High Diagnostic Accuracy:** The KNN classifier ($K=5$) achieved an accuracy of **94.74%**, correctly identifying 108 out of 114 test samples.
2. **Balanced Precision & Recall:** Both Precision (93.02%) and Recall (93.02%) are high, resulting in an F1-Score of 93.02%.
3. **Low False Negatives:** Only 3 False Negatives occurred out of 43 malignant test cases, which is critical in healthcare applications to minimize undetected cancer.

---

## 📝 Conclusion

This assignment implemented a **K-Nearest Neighbors (KNN)** classifier to diagnose breast cancer tumors as Malignant or Benign using the Wisconsin Diagnostic dataset. The trained KNN model ($K=5$) achieved an accuracy of **94.74%** with a balanced $F1$-score of 0.9302.

**Importance of Feature Scaling in KNN:** Feature scaling (e.g., `StandardScaler`) is critical for distance-based algorithms like KNN, which calculate Euclidean distances $\sqrt{\sum (x_i - y_i)^2}$. Without standardization, features with larger magnitudes (like `area` $\approx 1000$) completely dominate features with smaller scales (like `smoothness` $\approx 0.10$), severely skewing distance calculations.

**Limitation of the KNN Algorithm:** A main limitation of KNN is its **high computational complexity during inference ($O(n \cdot d)$)**. Since KNN is a non-parametric lazy learner, it stores all training instances and calculates pairwise distances to every training sample for each new query, leading to high latency and memory consumption on large-scale datasets.

---

## 🚀 How to Run

### Option 1: Run Python Script
```bash
python Assignment-4.py
```

### Option 2: Open Jupyter Notebook
```bash
jupyter notebook Assignment-4.ipynb
```
