# Breast-Cancer-Classification
# Breast Cancer Classification (Random Forest)

**Project:** Binary classification to predict whether a tumor is malignant or benign using the Breast Cancer Wisconsin dataset (scikit-learn).

**Language:** Python 3.9+  
**Libraries:** scikit-learn, pandas, numpy, joblib

## Project structure

breast-cancer-ml/
├── main.py
├── requirements.txt
└── README.md

bash
Copy code

## Setup

1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate   # on macOS / Linux
venv\Scripts\activate      # on Windows
Install dependencies:

bash
Copy code
pip install -r requirements.txt
requirements.txt (example):

shell
Copy code
scikit-learn>=1.2
pandas
numpy
joblib
Run
bash
Copy code
python main.py
This will:

Load the dataset

Preprocess features (train/test split + scaling)

Run a small hyperparameter search (GridSearchCV) for RandomForestClassifier

Train the best model

Print classification metrics (accuracy, precision, recall, f1)

Save the trained model as best_model.joblib

Files
main.py: The full pipeline and utilities (data loading, training, evaluation, saving).

How it works (summary)
Load sklearn.datasets.load_breast_cancer.

Convert to pandas.DataFrame for easy exploratory checks.

Split into train/test, scale features with StandardScaler.

Perform GridSearchCV on a RandomForestClassifier with 3-fold CV.

Evaluate model on held-out test set.

Save the best model to disk.

Data Structures used
pandas.DataFrame — tabular data and easy column operations

numpy.ndarray — numeric arrays passed to scikit-learn

Python list / dict — parameter grids, results, feature names

scikit-learn estimator objects — model & pipeline abstractions

Time Complexity (high-level)
Training Random Forest:

Roughly O(n_estimators * n_samples * n_features * log(n_samples))

Grid search multiplies by number of parameter combinations and CV folds.

Prediction:

O(n_estimators * tree_depth) per sample.

Preprocessing (scaling, splitting): linear in n_samples * n_features.

More details are provided inline in main.py.

Notes & Next steps
Replace RandomForest with XGBoost/LightGBM for larger datasets.

Extend to cross-validated feature selection or more exhaustive hyperparameter tuning.

Add model explainability (SHAP, LIME) or a small Flask API to serve predictions.