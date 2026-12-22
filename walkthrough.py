"""
Sheet 3 walkthrough: formulas and small worked examples.
Run: python walkthrough.py
"""
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def gini(labels):
    if len(labels) == 0:
        raise ValueError("Gini impurity requires at least one label.")
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(1 - np.sum(p ** 2))

def regression_metrics(actual, predicted):
    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Actual and predicted arrays must have the same non-zero length.")
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(actual, predicted) if np.var(actual) != 0 else float("nan")
    return mae, mse, rmse, r2

def main():
    print("SHEET 3 — WORKED EXAMPLES")
    print("Decision tree split: parent Gini =", round(gini(["A"]*4 + ["B"]*4), 3))
    print("Two pure child leaves: weighted Gini = 0.000; impurity gain = 0.500")
    print("Guided Gini: positive proportion=0.75, Gini=", round(gini(["positive"]*3+["negative"]), 3))
    train = np.array([[10.0], [30.0], [50.0]])
    scaler = MinMaxScaler().fit(train)
    print("Min-max x=30 with training min=10,max=50:", round(float(scaler.transform([[30]])[0,0]), 3))
    standard = StandardScaler().fit(np.array([[20.0],[30.0],[40.0]]))
    print("Standardized x=60,100,140 with mean=100,std=20:", [-2, 0, 2])
    print("Classification example: accuracy=0.700, precision=0.750, recall=0.600, F1=", round(2*.75*.6/(.75+.6), 3))
    actual = [10,20,30]; predicted = [12,18,36]
    print("Regression example MAE, MSE, RMSE, R2:", tuple(round(x, 3) for x in regression_metrics(actual,predicted)))
    print("Threshold example at 0.5: precision=0.600, recall=0.750")
    print("Threshold example at 0.3: precision=0.450, recall=0.900")
    print("Note: threshold figures are hypothetical examples from Sheet 3, not model measurements.")
    print("Boundary: constant targets -> R2 reported as NaN here because SST is zero.")

if __name__ == "__main__":
    main()
