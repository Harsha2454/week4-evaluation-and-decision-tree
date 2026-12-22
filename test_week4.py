import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "walkthrough"))
from walkthrough import gini, regression_metrics

def test_gini_balanced():
    assert abs(gini(["A"]*4+["B"]*4)-0.5) < 1e-9

def test_gini_pure():
    assert gini(["A","A","A"]) == 0.0

def test_gini_empty_rejected():
    try:
        gini([])
    except ValueError:
        return
    raise AssertionError("empty labels should be rejected")

def test_regression_values():
    mae,mse,rmse,r2 = regression_metrics([10,20,30],[12,18,36])
    assert abs(mae-3.3333333)<1e-5 and abs(mse-14.6666667)<1e-5
    assert abs(rmse-3.8297084)<1e-5 and abs(r2-0.78)<1e-8

def test_regression_length_mismatch():
    try:
        regression_metrics([1,2],[1])
    except ValueError:
        return
    raise AssertionError("length mismatch should be rejected")

def test_generated_test_metrics():
    result=json.loads((Path(__file__).parent.parent/"independent_task"/"outputs"/"evaluation_results.json").read_text())
    assert result["best_params"] == {"max_depth":5,"min_samples_leaf":2}
    assert sum(sum(row) for row in result["confusion_matrix"]) == result["split_sizes"]["test"]
    assert 0 <= result["held_out_test_macro_f1"] <= 1

if __name__ == "__main__":
    checks=[test_gini_balanced,test_gini_pure,test_gini_empty_rejected,
            test_regression_values,test_regression_length_mismatch,test_generated_test_metrics]
    for fn in checks: fn()
    print(f"All {len(checks)} tests passed.")
