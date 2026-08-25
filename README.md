# 🤖 Machine Learning & Unsupervised Learning Implementations

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-EB5424.svg)](https://xgboost.readthedocs.io/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](http://makeapullrequest.com)

A comprehensive repository containing Python implementations of core machine learning paradigms, including unsupervised clustering (K-Means, DBSCAN), dimensionality reduction (PCA), ensemble methods (Stacking, Boosting, Bagging), and hyperparameter tuning workflows.

---

## 📌 Repository Overview

This repository demonstrates hands-on implementation of machine learning workflows using **Scikit-Learn**, **XGBoost**, **Pandas**, and **Seaborn**. It covers data preprocessing, feature scaling, clustering evaluation, dimensionality reduction, and ensemble classification.

---

## 📁 Notebooks & Key Implementations

| Notebook / Module | Primary Topics & Algorithms | Dataset / Input | Key Highlights |
| :--- | :--- | :--- | :--- |
| **`clustering.ipynb`** | K-Means, DBSCAN, Elbow Method | Synthetic Blobs, Two Moons | • Optimal $K$ determination using Inertia/Elbow curve.<br>• Density-based clustering (DBSCAN) on non-linear geometries. |
| **`EnsembleLearning.ipynb`** | Stacking, Random Forest, AdaBoost, Gradient Boosting, XGBoost | Fisher's Iris Dataset | • Multi-model stacking with Meta-Learner.<br>• Comparison of Bagging vs. Boosting architectures.<br>• Label encoding and multi-class classification. |
| **`GridSearch.ipynb`** | KNN, SVC, GridSearchCV, RandomizedSearchCV | Fisher's Iris Dataset | • Hyperparameter optimization over parameter grids.<br>• Cross-validation performance analysis and model selection. |
| **`PCAdimensions.ipynb`** | Principal Component Analysis (PCA), Feature Scaling | High-Dimensional Blobs ($d=5$) | • Variance preservation via 2D projection ($PC_1, PC_2$).<br>• Standardized data transformation pipeline. |

---

## 🔬 Detailed Technical Breakdown

### 1. Clustering & Density Analysis
* **K-Means Clustering:** Iterative centroid assignment with evaluation across $K \in [1, 10]$ using inertia metrics to detect optimal cluster counts.
* **DBSCAN:** Overcame spherical clustering limitations of K-Means on arbitrary non-convex manifolds (e.g., `make_moons`) using radius ($\varepsilon$) and core-point density thresholds[cite: 1].

### 2. Ensemble Methods
* **Stacking Classifier:** Combines heterogeneous base estimators (Decision Tree, Support Vector Machine, Logistic Regression) with a Logistic Regression meta-learner using 5-fold cross-validation.
* **Tree-Based Ensembles:** Benchmarked Random Forest against sequential boosting frameworks (**AdaBoost**, **GradientBoosting**, and **XGBoost**)[cite: 2].

### 3. Dimensionality Reduction (PCA)
* Extracted principal orthogonal components from standardized 5-dimensional feature spaces, reducing dimensions to 2D while maximizing explained variance for visualization.

### 4. Hyperparameter Optimization
* Implemented **GridSearchCV** and **RandomizedSearchCV** to explore regularization strength ($C$) and kernel configurations (`rbf`, `linear`) for Support Vector Classifiers[cite: 3].

---

## 🛠️ Tech Stack & Dependencies

* **Language:** Python 3.10+
* **Libraries:**
  * **Machine Learning:** `scikit-learn`, `xgboost`[cite: 1, 2, 4]
  * **Data Manipulation:** `numpy`, `pandas`[cite: 1, 3, 4]
  * **Data Visualization:** `matplotlib`, `seaborn`[cite: 1, 2, 3, 4]

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/Nischay2006/ML_implementations-2-.git](https://github.com/Nischay2006/ML_implementations-2-.git)
cd ML_implementations-2-
