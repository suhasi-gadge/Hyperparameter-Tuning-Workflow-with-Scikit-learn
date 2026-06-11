# Hyperparameter Tuning Workflow with Scikit-learn

This repository contains a complete Jupyter notebook implementation for an automated hyperparameter tuning workflow using scikit-learn.

## Project Objective

The goal of this project is to demonstrate how to optimize machine learning model hyperparameters using cross-validation and evaluate the tuned model on a held-out test set.

## Dataset

The project uses the **Breast Cancer Wisconsin Diagnostic Dataset**, available directly through `sklearn.datasets.load_breast_cancer`.

- Task type: Binary classification
- Target classes: malignant and benign
- Features: 30 numeric diagnostic measurements
- Source: scikit-learn built-in public dataset derived from the UCI Machine Learning Repository

## Model Used

The notebook uses a **Support Vector Classifier (SVC)** because SVC performance is highly sensitive to hyperparameters such as:

- `C`
- `kernel`
- `gamma`
- `degree`
- `coef0`
- `class_weight`

## Tuning Strategy

The workflow uses `RandomizedSearchCV` with stratified 5-fold cross-validation.

The search optimizes for `f1` score and evaluates the final tuned model using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
- Classification report

## Repository Contents

```text
.
├── hyperparameter_tuning_workflow.ipynb
├── README.md
├── requirements.txt
└── task_comment.txt
```

## How to Run

1. Clone the repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Open the notebook:

```bash
jupyter notebook hyperparameter_tuning_workflow.ipynb
```

4. Run all cells from top to bottom.

## Expected Output

The notebook will display:

- Dataset shape and class distribution
- Train/test split information
- Hyperparameter search space
- Best cross-validation score
- Best hyperparameters
- Held-out test set metrics
- Confusion matrix
- Cross-validation results table

## Notes

A fixed `random_state` is used to make the results reproducible.
