"""
Week 4 independent task: Decision-tree evaluation on sklearn Wine data.
Run: python decision_tree_evaluation.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    data = load_wine()
    X, y = data.data, data.target
    # Stratified 60/20/20 split: test is isolated before model selection.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev)

    rows = []
    for depth in [1, 3, 5, None]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        model.fit(X_train, y_train)
        rows.append({
            "max_depth": "unrestricted" if depth is None else depth,
            "train_accuracy": accuracy_score(y_train, model.predict(X_train)),
            "development_accuracy": accuracy_score(y_val, model.predict(X_val))
        })
    pd.DataFrame(rows).to_csv(OUT/"depth_comparison.csv", index=False)

    # Small grid evaluated only on development folds.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        {"max_depth":[1,3,5,None], "min_samples_leaf":[1,2,4]},
        scoring="f1_macro", cv=cv, n_jobs=None, refit=True
    )
    grid.fit(X_dev, y_dev)
    best = grid.best_estimator_
    pred = best.predict(X_test)

    labels = list(range(len(data.target_names)))
    cm = confusion_matrix(y_test, pred, labels=labels)
    report = classification_report(y_test, pred, target_names=data.target_names,
                                   output_dict=True, zero_division=0)
    metrics = {
        "best_params": grid.best_params_,
        "best_development_cv_macro_f1": float(grid.best_score_),
        "held_out_test_accuracy": float(accuracy_score(y_test,pred)),
        "held_out_test_macro_f1": float(f1_score(y_test,pred,average="macro")),
        "confusion_matrix_labels_order": data.target_names.tolist(),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "split_sizes": {"train":len(y_train),"development":len(y_val),
                        "development_total":len(y_dev),"test":len(y_test)}
    }
    (OUT/"evaluation_results.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(cm, index=data.target_names, columns=data.target_names).to_csv(OUT/"confusion_matrix.csv")

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=data.target_names)
    disp.plot(cmap="Blues", xticks_rotation=30)
    plt.title("Held-out test confusion matrix")
    plt.tight_layout()
    plt.savefig(OUT/"confusion_matrix.png", dpi=160)
    plt.close()

    # Save a readable tree visualization from the selected fitted estimator.
    plt.figure(figsize=(18,10))
    plot_tree(best, feature_names=data.feature_names, class_names=data.target_names,
              filled=True, rounded=True, fontsize=7)
    plt.tight_layout()
    plt.savefig(OUT/"selected_tree.png", dpi=160)
    plt.close()

    # One actual error, if present, with true/predicted class and feature values.
    mistakes = np.flatnonzero(pred != y_test)
    if len(mistakes):
        i = int(mistakes[0])
        error = {"test_row_index":i, "actual_class":data.target_names[y_test[i]],
                 "predicted_class":data.target_names[pred[i]],
                 "features":dict(zip(data.feature_names, X_test[i].astype(float).tolist()))}
    else:
        error = {"message":"No test classification error occurred in this run; inspect the confusion matrix."}
    (OUT/"error_review.json").write_text(json.dumps(error, indent=2))

    # Separate numeric regression metric illustration, matching Sheet 3.
    actual = np.array([10,20,30]); predicted = np.array([12,18,36])
    residual = predicted-actual
    regression = {"actual":actual.tolist(),"predicted":predicted.tolist(),
                  "MAE":float(np.mean(np.abs(residual))),
                  "MSE":float(np.mean(residual**2)),
                  "RMSE":float(np.sqrt(np.mean(residual**2))),
                  "R2":float(1-np.sum(residual**2)/np.sum((actual-actual.mean())**2))}
    (OUT/"regression_example.json").write_text(json.dumps(regression, indent=2))

    print("Selected parameters:", grid.best_params_)
    print("CV macro F1:", round(grid.best_score_,4))
    print("Held-out test accuracy:", round(metrics["held_out_test_accuracy"],4))
    print("Held-out test macro F1:", round(metrics["held_out_test_macro_f1"],4))
    print("Confusion matrix (actual rows, predicted columns):")
    print(cm)
    print("Error review:", error)
    print("Regression example:", regression)

if __name__ == "__main__":
    main()
