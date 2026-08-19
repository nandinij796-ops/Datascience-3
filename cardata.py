# PROJECT 3: Car Price Prediction with Machine Learning

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv("car data.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())


# --------------------------------------------------
# 2. DATA CLEANING
# --------------------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Remove columns which are generally not useful for prediction
columns_to_drop = []

for col in ["car_ID", "Car_ID", "car_id"]:
    if col in df.columns:
        columns_to_drop.append(col)

df = df.drop(columns=columns_to_drop, errors="ignore")


# --------------------------------------------------
# 3. FIND TARGET COLUMN
# --------------------------------------------------

# Most car price datasets use 'price'
target_column = "price"

if target_column not in df.columns:
    raise ValueError(
        "Target column 'price' not found. "
        "Check your CSV and change target_column accordingly."
    )

X = df.drop(target_column, axis=1)
y = df[target_column]


# --------------------------------------------------
# 4. FEATURE ENGINEERING
# --------------------------------------------------

# Convert CarName into brand if available
if "CarName" in X.columns:
    X["brand"] = X["CarName"].str.split().str[0]
    X = X.drop("CarName", axis=1)

# Convert horsepower to numeric if available
if "horsepower" in X.columns:
    X["horsepower"] = pd.to_numeric(
        X["horsepower"], errors="coerce"
    )


# --------------------------------------------------
# 5. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# --------------------------------------------------

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical Features:")
print(numeric_features)

print("\nCategorical Features:")
print(categorical_features)


# --------------------------------------------------
# 6. PREPROCESSING
# --------------------------------------------------

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# --------------------------------------------------
# 7. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# --------------------------------------------------
# 8. CREATE REGRESSION MODEL
# --------------------------------------------------

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# --------------------------------------------------
# 9. TRAIN MODEL
# --------------------------------------------------

print("\nTraining model...")

pipeline.fit