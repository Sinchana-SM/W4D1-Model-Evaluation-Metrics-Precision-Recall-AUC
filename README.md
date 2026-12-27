# W4D1 — Model Evaluation Metrics

Practical on precision, recall, F1, ROC-AUC, average precision, K-fold vs Stratified K-fold cross-validation, and learning curves for overfitting/underfitting.

## Setup (Windows)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
## Run and test
```bash
python -m src.evaluate_model
python -m pytest -q
```

Dataset: Scikit-learn Breast Cancer Wisconsin Diagnostic (no download required). The script exports `data/breast_cancer.csv`; malignant is encoded as positive class 1.

## Workflow
- Stratified 80/20 holdout split; test data is not used for tuning.
- Compare shuffled KFold and StratifiedKFold on training data.
- Evaluate a StandardScaler + LogisticRegression pipeline using 5-fold stratified CV.
- Report accuracy, precision, recall, F1, ROC-AUC and average precision.
- Save ROC, precision-recall and learning-curve plots, metrics, CV scores and fitted model.
- Learning curve diagnosis: low train and validation scores suggest underfitting; a large train-validation gap suggests overfitting.

Scaling is inside the pipeline to avoid preprocessing leakage across CV folds. MLflow tracking is optional:
```powershell
$env:ENABLE_MLFLOW="1"
python -m src.evaluate_model
mlflow ui
```
CrewAI, LangGraph and Ragas are not needed for this classical tabular evaluation task; MLflow supports experiment tracking.

## Git tasks
```bash
git checkout -b feat/aiml-W4-sinchana
git add .
git commit -m "feat: implement classification evaluation and cross-validation"
git add README.md outputs
git commit -m "docs: add evaluation results and learning curve plots"
git push -u origin feat/aiml-W4-sinchana
```
Use `git switch` if the branch already exists. Replace `sinchana` if your assigned suffix differs.
