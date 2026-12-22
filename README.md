# Week 4 — Evaluation and Decision Tree

## Contents
- `walkthrough/`: Sheet 3 worked examples and formula checks.
- `independent_task/`: independent Wine-dataset decision-tree experiment.
- `independent_task/outputs/`: generated metrics, confusion matrix, tree plot and error review.

## Requirements
Python 3.10+; install dependencies:
```bash
pip install numpy pandas matplotlib scikit-learn
```

## Run order
From this folder:
```bash
python walkthrough/walkthrough.py
python independent_task/decision_tree_evaluation.py
```

## Method
The walkthrough implements the Sheet 3 Gini, F1, scaling, threshold, and regression examples. The independent task uses scikit-learn's built-in Wine dataset. It makes stratified train/development/test partitions (60/20/20 overall). Tree depths 1, 3, 5 and unrestricted are compared on training and validation data. A small grid over `max_depth` and `min_samples_leaf` is selected with five-fold stratified CV on development data. The selected model is then evaluated once on the held-out test set.

## Data provenance
Wine data comes from `sklearn.datasets.load_wine`; no external download or personal data is used.

## Outputs
The independent script writes:
- `depth_comparison.csv`
- `evaluation_results.json`
- `confusion_matrix.csv` and `confusion_matrix.png`
- `selected_tree.png`
- `error_review.json`
- `regression_example.json`

## Interpretation and limitations
The confusion matrix uses actual classes as rows and predicted classes as columns. Macro F1 weights each class equally. Review `error_review.json` for one real misclassification when one occurs. If no error occurs, the script explicitly reports that fact. The numeric regression example is separate from the classification experiment.

The final test set is not used for choosing depth, leaf size, or any other setting. Repeatedly tuning against test results would make it a development set and produce an optimistic estimate. This is a small built-in educational dataset; results do not establish real-world performance. A tree's split rules are greedy, and a pure leaf with very few training examples may memorize noise.
