"""
Diabetic Retinopathy Classification
=====================================
Trains and evaluates three classifiers (SVM, Random Forest, Logistic Regression)
on the combined LBP+GLCM feature vectors produced by feature_extraction.py.

Mirrors the experimental setup of the original paper:
    - Same three classifiers
    - Same metrics: Accuracy, Precision, Recall, F1-score
    - Three scenarios:
        Scenario 1 : GLCM features only     (4-d)
        Scenario 2 : LBP features only      (10-d)
        Scenario 3 : Combined LBP + GLCM    (14-d)  <-- novel contribution

Usage:
    python classify.py \
        --train  train_features.csv \
        --val    val_features.csv \
        --test   test_features.csv

    # Omit --val if you have no validation split
    python classify.py --train train_features.csv --test test_features.csv
"""

import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, classification_report)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────────
# Column definitions (must match your CSV headers exactly)
# ──────────────────────────────────────────────────────────────
LBP_COLS  = [f'lbp_{i}' for i in range(10)]
GLCM_COLS = ['glcm_contrast', 'glcm_homogeneity', 'glcm_energy', 'glcm_correlation']
LABEL_COL = 'label'

SCENARIOS = {
    'Scenario 1 — GLCM only'         : GLCM_COLS,
    'Scenario 2 — LBP only'          : LBP_COLS,
    'Scenario 3 — Combined LBP+GLCM' : LBP_COLS + GLCM_COLS,
}


# ──────────────────────────────────────────────────────────────
# Classifiers  (hyperparameters kept close to sklearn defaults
# to remain comparable with the paper's setup)
# ──────────────────────────────────────────────────────────────
def get_classifiers():
    return {
        'SVM': SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            decision_function_shape='ovr',
            class_weight='balanced',
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        ),
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            multi_class='ovr',
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        ),
    }


# ──────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────
def load_split(csv_path: str, feature_cols: list) -> tuple:
    """
    Load a feature CSV and return (X, y) numpy arrays.
    Drops rows where label is NaN.
    """
    df = pd.read_csv(csv_path)

    missing = [c for c in feature_cols + [LABEL_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from '{csv_path}': {missing}")

    df = df.dropna(subset=[LABEL_COL])
    X = df[feature_cols].values.astype(np.float32)
    y = df[LABEL_COL].values.astype(int)
    return X, y


# ──────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred) -> dict:
    return {
        'Accuracy'  : round(accuracy_score(y_true, y_pred), 4),
        'Precision' : round(precision_score(y_true, y_pred,
                                            average='macro',
                                            zero_division=0), 4),
        'Recall'    : round(recall_score(y_true, y_pred,
                                         average='macro',
                                         zero_division=0), 4),
        'F1-score'  : round(f1_score(y_true, y_pred,
                                     average='macro',
                                     zero_division=0), 4),
    }


# ──────────────────────────────────────────────────────────────
# Pretty-print results table
# ──────────────────────────────────────────────────────────────
def print_results_table(scenario_name: str, results: dict, split_name: str):
    print(f"\n  {'─' * 62}")
    print(f"  {scenario_name}")
    print(f"  Evaluated on: {split_name}")
    print(f"  {'─' * 62}")
    header = f"  {'Classifier':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1-score':>9}"
    print(header)
    print(f"  {'─' * 62}")
    for clf_name, metrics in results.items():
        row = (f"  {clf_name:<22}"
               f" {metrics['Accuracy']:>9.4f}"
               f" {metrics['Precision']:>10.4f}"
               f" {metrics['Recall']:>8.4f}"
               f" {metrics['F1-score']:>9.4f}")
        print(row)
    print(f"  {'─' * 62}")


# ──────────────────────────────────────────────────────────────
# Run one scenario
# ──────────────────────────────────────────────────────────────
def run_scenario(scenario_name: str,
                 feature_cols: list,
                 train_csv: str,
                 eval_csv: str,
                 eval_name: str,
                 save_reports: bool = True) -> dict:
    """
    Train all classifiers on train_csv, evaluate on eval_csv.
    Returns dict of { classifier_name : metrics_dict }
    """
    X_train, y_train = load_split(train_csv, feature_cols)
    X_eval,  y_eval  = load_split(eval_csv,  feature_cols)

    # StandardScaler fitted on train only, applied to both
    # Important for SVM and Logistic Regression which are sensitive to scale
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_eval  = scaler.transform(X_eval)

    classifiers = get_classifiers()
    results     = {}

    for clf_name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_eval)
        results[clf_name] = compute_metrics(y_eval, y_pred)

        if save_reports:
            report = classification_report(
                y_eval, y_pred,
                target_names=[f'Grade {i}' for i in range(5)],
                zero_division=0
            )
            safe_scenario = scenario_name.replace(' ', '_').replace('—', '-')
            safe_clf      = clf_name.replace(' ', '_')
            report_path   = f"report_{safe_scenario}_{safe_clf}_{eval_name}.txt"
            with open(report_path, 'w') as f:
                f.write(f"Scenario : {scenario_name}\n")
                f.write(f"Classifier: {clf_name}\n")
                f.write(f"Evaluated on: {eval_name}\n\n")
                f.write(report)

    print_results_table(scenario_name, results, eval_name)
    return results


# ──────────────────────────────────────────────────────────────
# Aggregate all results into a summary DataFrame
# ──────────────────────────────────────────────────────────────
def build_summary_df(all_results: dict) -> pd.DataFrame:
    """
    all_results: { (scenario, eval_split) : { clf : metrics } }
    Returns a tidy DataFrame suitable for saving to CSV.
    """
    rows = []
    for (scenario, split), clf_results in all_results.items():
        for clf_name, metrics in clf_results.items():
            rows.append({
                'Scenario'   : scenario,
                'Split'      : split,
                'Classifier' : clf_name,
                **metrics
            })
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main(train_csv: str, test_csv: str, val_csv: str = None):

    # Determine which splits to evaluate on
    eval_splits = {}
    if val_csv:
        eval_splits['Validation'] = val_csv
    eval_splits['Test'] = test_csv

    print("\n" + "=" * 66)
    print("  Diabetic Retinopathy Classification")
    print(f"  Train : {train_csv}")
    if val_csv:
        print(f"  Val   : {val_csv}")
    print(f"  Test  : {test_csv}")
    print(f"  Scenarios : {len(SCENARIOS)}")
    print(f"  Classifiers : SVM, Random Forest, Logistic Regression")
    print("=" * 66)

    all_results = {}

    for scenario_name, feature_cols in SCENARIOS.items():
        print(f"\n{'━' * 66}")
        print(f"  Running: {scenario_name}  ({len(feature_cols)}-d features)")
        print(f"{'━' * 66}")

        for split_name, split_csv in eval_splits.items():
            results = run_scenario(
                scenario_name=scenario_name,
                feature_cols=feature_cols,
                train_csv=train_csv,
                eval_csv=split_csv,
                eval_name=split_name,
            )
            all_results[(scenario_name, split_name)] = results

    # Save summary
    summary_df = build_summary_df(all_results)
    summary_path = 'classification_results.csv'
    summary_df.to_csv(summary_path, index=False)

    print(f"\n{'=' * 66}")
    print(f"  All results saved to '{summary_path}'")
    print(f"  Per-class reports saved as report_*.txt files")
    print(f"{'=' * 66}\n")


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='DR Classification: SVM / Random Forest / Logistic Regression'
    )
    parser.add_argument('--train', required=True,
                        help='Path to training features CSV')
    parser.add_argument('--test',  required=True,
                        help='Path to test features CSV')
    parser.add_argument('--val',   default=None,
                        help='Path to validation features CSV (optional)')

    args = parser.parse_args()
    main(train_csv=args.train, test_csv=args.test, val_csv=args.val)