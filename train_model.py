import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, RobustScaler, StandardScaler

DATA_PATH = Path(__file__).with_name("Pima_1.csv")
MODEL_PATH = Path(__file__).with_name("diabetes_model.joblib")
FEATURES_PATH = Path(__file__).with_name("feature_names.json")
COMPARISON_PATH = Path(__file__).with_name("comparison_results.json")


def build_preprocessing_variants():
    return [
        {
            "name": "median_imputer",
            "preprocessing": "Median imputation",
            "pipeline": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", GradientBoostingClassifier(random_state=42)),
            ]),
        },
        {
            "name": "median_standard_scaler",
            "preprocessing": "Median imputation + StandardScaler",
            "pipeline": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", GradientBoostingClassifier(random_state=42)),
            ]),
        },
        {
            "name": "median_robust_scaler",
            "preprocessing": "Median imputation + RobustScaler",
            "pipeline": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                ("model", GradientBoostingClassifier(random_state=42)),
            ]),
        },
        {
            "name": "median_minmax_scaler",
            "preprocessing": "Median imputation + MinMaxScaler",
            "pipeline": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", MinMaxScaler()),
                ("model", GradientBoostingClassifier(random_state=42)),
            ]),
        },
        {
            "name": "median_quantile_transformer",
            "preprocessing": "Median imputation + QuantileTransformer",
            "pipeline": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", QuantileTransformer(output_distribution="normal", random_state=42)),
                ("model", GradientBoostingClassifier(random_state=42)),
            ]),
        },
        {
            "name": "smote_gb",
            "preprocessing": "SMOTE + Median imputation + GradientBoosting",
            "pipeline": ImbPipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("sampler", SMOTE(random_state=42)),
                ("model", GradientBoostingClassifier(random_state=42)),
            ]),
        },
        {
            "name": "ros_gb",
            "preprocessing": "RandomOverSampler + Median imputation + GradientBoosting",
            "pipeline": ImbPipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("sampler", RandomOverSampler(random_state=42)),
                ("model", GradientBoostingClassifier(random_state=42)),
            ]),
        },
    ]


def main():
    df = pd.read_csv(DATA_PATH)
    feature_columns = [
        "preg_count",
        "glucose_concentration",
        "diastolic_bp",
        "triceps_skin_fold_thickness",
        "two_hr_serum_insulin",
        "bmi",
        "diabetes_pedi",
        "age",
    ]

    X = df[feature_columns].copy()
    y = df["diabetes_class"]

    for col in ["glucose_concentration", "diastolic_bp", "triceps_skin_fold_thickness", "two_hr_serum_insulin", "bmi"]:
        X[col] = X[col].replace(0, np.nan)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    variants = build_preprocessing_variants()
    comparison_results = []

    for variant in variants:
        model = variant["pipeline"]
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        score = accuracy_score(y_test, preds)
        cm = confusion_matrix(y_test, preds)
        comparison_results.append(
            {
                "name": variant["name"],
                "preprocessing": variant["preprocessing"],
                "accuracy": round(float(score), 4),
                "confusion_matrix": cm.tolist(),
            }
        )
        print(f"{variant['name']}: {score:.4f}")

    best_entry = max(comparison_results, key=lambda item: item["accuracy"])
    best_name = best_entry["name"]
    best_score = best_entry["accuracy"]
    best_model = next(item["pipeline"] for item in variants if item["name"] == best_name)

    bundle = {
        "model": best_model,
        "feature_columns": feature_columns,
        "accuracy": best_score,
        "model_name": best_name,
        "comparison": comparison_results,
        "models": {item["name"]: item["pipeline"] for item in variants},
        "confusion_matrix": next(item["confusion_matrix"] for item in comparison_results if item["name"] == best_name),
    }

    joblib.dump(bundle, MODEL_PATH)
    FEATURES_PATH.write_text(json.dumps(feature_columns), encoding="utf-8")
    COMPARISON_PATH.write_text(json.dumps(comparison_results, indent=2), encoding="utf-8")
    print(f"Best preprocessing: {best_name} with accuracy {best_score:.4f}")


if __name__ == "__main__":
    main()
