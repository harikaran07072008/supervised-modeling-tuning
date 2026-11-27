# Supervised Classification Modeling & Hyperparameter Tuning

Compares **4 distinct model architectures** on the Credit Default Risk (`credit-g`) dataset (`1,000` rows × `21` columns), tunes hyperparameters via `GridSearchCV` (5-fold `StratifiedKFold`), selects the champion model, and serializes it with `joblib`.

## Deliverables (`supervised_modeling_tuning/`)
- [`supervised_modeling_tuning.ipynb`](supervised_modeling_tuning/supervised_modeling_tuning.ipynb) — Executed Jupyter Notebook with comparison table, ROC-AUC curves, Confusion Matrix, and reload verification.
- [`train_and_tune.py`](supervised_modeling_tuning/train_and_tune.py) — Standalone training, `GridSearchCV` tuning, evaluation, and serialization script.
- [`champion_model.joblib`](supervised_modeling_tuning/champion_model.joblib) — Serialized champion `Pipeline` (`Random Forest (Tuned)`).
- [`model_comparison.csv`](supervised_modeling_tuning/model_comparison.csv) — Cross-validated & test metrics across all 7 baseline/tuned runs.

## Model Comparison Results
| Model | CV ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Tuned — Champion)** | **0.7986** | **0.8058** | 0.7650 | 0.6857 | 0.4000 | 0.5053 |
| SVM-RBF (Baseline) | 0.7965 | 0.8002 | 0.7750 | 0.6923 | 0.4500 | 0.5455 |
| Random Forest (Baseline) | 0.7909 | 0.8020 | 0.7750 | 0.6829 | 0.4667 | 0.5545 |
| Gradient Boosting (Tuned) | 0.7862 | 0.8014 | 0.7950 | 0.7021 | 0.5500 | 0.6168 |
| Logistic Regression (Tuned) | 0.7813 | 0.8055 | 0.7250 | 0.5275 | 0.8000 | 0.6358 |
| Gradient Boosting (Baseline) | 0.7782 | 0.7946 | 0.7800 | 0.6667 | 0.5333 | 0.5926 |
| Logistic Regression (Baseline) | 0.7678 | 0.8064 | 0.7900 | 0.6800 | 0.5667 | 0.6182 |

## Visualizations
![ROC-AUC Curve Comparison](supervised_modeling_tuning/outputs/roc_auc_comparison.png)
![Champion Confusion Matrix](supervised_modeling_tuning/outputs/champion_confusion_matrix.png)

## How to Run
```bash
cd supervised_modeling_tuning
pip install pandas numpy scikit-learn matplotlib joblib jupyter
python train_and_tune.py
```
