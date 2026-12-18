
import pandas as pd
import numpy as np
import os
import joblib
import random

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor

from xgboost import XGBRegressor

from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.base import clone


# 1. Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)


# 2. Load raw dataset
df = pd.read_csv("data/raw/train.csv")

print("Dataset loaded successfully!")
print("Original shape:", df.shape)


# 3. Check required columns
required_columns = [
    "age", "gender", "course", "study_hours",
    "class_attendance", "internet_access",
    "sleep_hours", "sleep_quality", "study_method",
    "facility_rating", "exam_difficulty", "exam_score"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")


# 4. Check and convert numerical data types
numeric_columns = [
    "age", "study_hours", "class_attendance",
    "sleep_hours", "exam_score"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("\nData types after checking:")
print(df.dtypes)

print("\nMissing values after type conversion:")
print(df.isnull().sum())


# 5. Check and remove duplicate rows
duplicate_count = df.duplicated().sum()

print("\nDuplicate rows found:", duplicate_count)

if duplicate_count > 0:
    df = df.drop_duplicates()
    print("Duplicate rows removed:", duplicate_count)
else:
    print("No duplicate rows found. Dataset remains unchanged.")


# 6. Remove rows where target value is missing
df = df.dropna(subset=["exam_score"])

if df["exam_score"].isnull().any():
    raise ValueError("Target column contains missing values.")


# 7. Separate features and target
X = df.drop(columns=["exam_score", "id"], errors="ignore")
y = df["exam_score"]


# 8. Split data into training, validation and testing sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)

print("\nData Split:")
print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)


# 9. Identify numerical and categorical features
numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = [
    col for col in X_train.columns
    if col not in numeric_features
]

print("\nNumerical Features:", numeric_features)
print("Categorical Features:", categorical_features)


# 10. Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# 11. Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# 12. Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# 13. Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

print("\nPreprocessing completed!")
print("Processed training data:", X_train_processed.shape)
print("Processed validation data:", X_val_processed.shape)


# 14. Define one baseline and two stronger models
models = {

    # Baseline Model
    "Linear Regression": LinearRegression(),

    # Stronger Model 1
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    ),

    # Stronger Model 2
    "XGBoost": XGBRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=42,
        n_jobs=2,
        tree_method="hist"
    )
}


# 15. Train and compare models using validation data
results = []

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train_processed, y_train)

    predictions = model.predict(X_val_processed)

    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    mae = mean_absolute_error(y_val, predictions)

    results.append({
        "Model": name,
        "Validation RMSE": rmse,
        "Validation MAE": mae
    })

    print("Validation RMSE:", round(rmse, 4))
    print("Validation MAE:", round(mae, 4))


# 16. Save model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Validation RMSE"
)

os.makedirs("reports", exist_ok=True)

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nFinal Model Comparison:")
print(results_df.to_string(index=False))


# 17. Select the best model using validation RMSE
best_model_name = results_df.iloc[0]["Model"]

print("\nSelected Best Model:", best_model_name)


# 18. Retrain the best model using training + validation data
X_train_full = pd.concat([X_train, X_val])
y_train_full = pd.concat([y_train, y_val])

final_preprocessor = clone(preprocessor)

X_train_full_processed = final_preprocessor.fit_transform(
    X_train_full
)

X_test_final = final_preprocessor.transform(X_test)

best_model = clone(models[best_model_name])

best_model.fit(
    X_train_full_processed,
    y_train_full
)


# 19. Evaluate once on the untouched test set
test_predictions = best_model.predict(X_test_final)

test_rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

test_mae = mean_absolute_error(
    y_test, test_predictions
)

print("\nFinal Test RMSE:", round(test_rmse, 4))
print("Final Test MAE:", round(test_mae, 4))


# 20. Save the final trained model
os.makedirs("models", exist_ok=True)

model_bundle = {
    "preprocessor": final_preprocessor,
    "model": best_model,
    "model_name": best_model_name,
    "test_rmse": test_rmse,
    "test_mae": test_mae,
    "feature_columns": X.columns.tolist()
}

joblib.dump(
    model_bundle,
    "models/best_model.joblib"
)

print("\nBest model saved successfully!")
print("Selected model:", best_model_name)
print("Saved location: models/best_model.joblib")
