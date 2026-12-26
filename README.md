# Machine Learning Portfolio

**Leak-free, end-to-end machine learning notebooks covering regression, classification, ensembles, unsupervised clustering, business risk modeling, and NLP sentiment baselines.**

Every notebook uses `scikit-learn` `Pipeline` / `ColumnTransformer` preprocessing fitted **strictly on training splits** to prevent data leakage, and evaluates on appropriate task-specific metrics (`MAE`, `MSE`, `RMSE`, `R²` for regression; `Accuracy`, `Precision`, `Recall`, `F1`, `Confusion Matrix`, `ROC-AUC` for classification; `Silhouette Score` for clustering).

---

## Projects

| # | Project | Task | Dataset Attribution | Core Methods |
| :-: | :--- | :--- | :--- | :--- |
| 01 | [`01_linear_regression.ipynb`](./01-Linear-Regression/01_linear_regression.ipynb) | Regression | Real bundled **Diabetes** (`load_diabetes`) | `LinearRegression`, `Ridge`, `Lasso`, residual diagnostics |
| 02 | [`02_logistic_regression.ipynb`](./02-Logistic-Regression/02_logistic_regression.ipynb) | Binary Classification | Real bundled **Breast Cancer** (`load_breast_cancer`) | `StandardScaler` + `LogisticRegression`, ROC curve |
| 03 | [`03_decision_trees.ipynb`](./03-Decision-Trees/03_decision_trees.ipynb) | Multi-Class Classification | Real bundled **UCI Wine** (`load_wine`) | 5-fold stratified CV `max_depth` tuning, importances |
| 04 | [`04_random_forest.ipynb`](./04-Random-Forest/04_random_forest.ipynb) | Ensemble Classification | Real bundled **Breast Cancer** (`load_breast_cancer`) | `DecisionTree` vs 300-tree `RandomForest`, CV ROC-AUC |
| 05 | [`05_kmeans_clustering.ipynb`](./05-KMeans-Clustering/05_kmeans_clustering.ipynb) | Clustering | Real bundled **UCI Wine** (`load_wine`) | Scaled `KMeans`, Elbow, Silhouette `k=2..8`, PCA 2D |
| 06 | [`06_customer_churn.ipynb`](./06-Customer-Churn-Prediction/06_customer_churn.ipynb) | Binary Classification | Seeded synthetic telecom *(clearly labeled)* | `ColumnTransformer`, balanced LR / DT / RF comparison |
| 07 | [`07_credit_risk.ipynb`](./07-Credit-Risk-Prediction/07_credit_risk.ipynb) | Imbalanced Classification | Seeded synthetic underwriting *(clearly labeled)* | Balanced LR / RF optimizing default Recall & ROC-AUC |
| 08 | [`08_sentiment_analysis.ipynb`](./08-Sentiment-Analysis/08_sentiment_analysis.ipynb) | NLP Baseline | Seeded synthetic review corpus *(8% noise; see caveat)* | TF-IDF + `ComplementNB` / `LinearSVC` / `LogisticRegression` |

## Verified Execution Results

All 8 notebooks were executed end-to-end with embedded Matplotlib/Seaborn PNG plots (`nbformat v4` validated, zero leakage):

| # | Project | Best Model | Verified Key Metrics (Held-Out Test Split) |
| :-: | :--- | :--- | :--- |
| 01 | Linear Regression (`load_diabetes`) | `Lasso (alpha=0.5)` | `MAE 42.84` · `MSE 2857.50` · `RMSE 53.46` · `R² 0.4607` *(vs OLS `R² 0.4526`)* |
| 02 | Logistic Regression (`load_breast_cancer`) | `StandardScaler + LogReg` | `Acc 0.9825` · `Prec 0.9861` · `Rec 0.9861` · `F1 0.9861` · `ROC-AUC 0.9954` |
| 03 | Decision Tree (`load_wine`) | `DecisionTree (max_depth=3)` | `CV Macro F1 0.9130` · `Test Acc 0.9556` · `Macro F1 0.9565` |
| 04 | Random Forest (`load_breast_cancer`) | `RandomForest (300 trees)` | `CV ROC-AUC 0.9866` · `Test Acc 0.9474` · `F1 0.9583` · `ROC-AUC 0.9937` *(vs DT `0.9163`)* |
| 05 | K-Means Clustering (`load_wine`) | `KMeans (k=3, scaled)` | `Silhouette Score 0.2849` *(peak across `k=2..8`)* · `Inertia 1277.9` |
| 06 | Customer Churn *(synthetic, n=1500)* | `Logistic Regression` / `RF` | `LR ROC-AUC 0.7904` (`F1 0.6124`) · `RF Acc 0.7400` (`ROC-AUC 0.7870`, `F1 0.6286`) |
| 07 | Credit Risk *(synthetic, n=1600)* | `Balanced Logistic Regression` | `ROC-AUC 0.7365` · `Default Recall 0.6417` · `F1 0.5746` *(vs RF `ROC-AUC 0.7301`)* |
| 08 | Sentiment Analysis *(synthetic, n=240, 8% noise)* | `ComplementNB / LinearSVC / LR` | `Acc 0.9167` · `Prec 0.9655` · `Rec 0.8750` · `F1 0.9180` *(demo corpus only)* |

> **Flagship NLP Comparison:** For large-scale Amazon review sentiment analysis, ABSA, PySpark preprocessing, and optional PyTorch BiLSTM/DistilBERT fine-tuning, see [`Amazon-Review-Intelligence`](https://github.com/Rajvardhan-21/Amazon-Review-Intelligence).

## Installation & Execution

```bash
git clone https://github.com/Rajvardhan-21/Machine-Learning-Portfolio.git
cd Machine-Learning-Portfolio
python -m venv .venv
pip install -r requirements.txt
jupyter notebook
```

## Author & License

**Rajvardhan Yadav** · B.Sc. Data Science Student, VSIT Mumbai  
[GitHub](https://github.com/Rajvardhan-21) · [LinkedIn](https://www.linkedin.com/in/rajvardhan-yadav-496926370/) · [Portfolio](https://rajvardhan-phi.vercel.app/)  
Licensed under the [MIT License](./LICENSE).
