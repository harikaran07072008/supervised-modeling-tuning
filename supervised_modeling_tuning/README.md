# Supervised Classification Modeling & Hyperparameter Tuning

Trains, tunes, and evaluates **4 distinct model architectures** on the Credit Default Risk (`credit-g`) dataset using a leak-free Scikit-Learn `Pipeline` and 5-fold Stratified Cross-Validation.

## Models Compared
1. **Logistic Regression** (Baseline + `GridSearchCV` tuned)
2. **Random Forest** (Baseline + `GridSearchCV` tuned)
3. **Gradient Boosting** (Baseline + `GridSearchCV` tuned)
4. **SVM-RBF** (`SVC(probability=True)`)

## Files
- `supervised_modeling_tuning.ipynb` — Executed Jupyter Notebook with full model comparison table, ROC-AUC curves, Confusion Matrix, and reload verification.
- `train_and_tune.py` — Standalone training, `GridSearchCV` tuning, evaluation, and model serialization script.
- `champion_model.joblib` — Serialized winning `Pipeline` (preprocessing + champion classifier).
- `model_comparison.csv` — CV ROC-AUC and test metrics (`ROC-AUC`, `Accuracy`, `Precision`, `Recall`, `F1_Score`).
- `credit_default_risk.csv` — Dataset (`1,000` rows × `21` columns).
- `outputs/` — Saved `roc_auc_comparison.png` and `champion_confusion_matrix.png`.

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib joblib jupyter
python train_and_tune.py
```
Or open the notebook:
```bash
jupyter notebook supervised_modeling_tuning.ipynb
```
