import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import warnings
warnings.filterwarnings("ignore")


# =========================
# CONFIG
# =========================
TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
TARGET_COL = "Irrigation_Need"   # CHANGE THIS
ID_COL = "id"
OUTPUT_PATH = "submission.csv"


# =========================
# FEATURE ENGINEERING
# =========================
'''def feature_engineering(df):
    df = df.copy()

    # Example: DOB → Age
    if "date_of_birth" in df.columns:
        df["date_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce")
        df["age"] = 2026 - df["date_of_birth"].dt.year
        df.drop("date_of_birth", axis=1, inplace=True)

    # Capital loss feature
    if "capital_loss" in df.columns:
        df["has_capital_loss"] = (df["capital_loss"] > 0).astype(int)
        df.drop("capital_loss", axis=1, inplace=True)

    # Log transforms (safe only if column exists)
    for col in ["hours_per_week", "inquiry_purpose_code", "account_type"]:
        if col in df.columns:
            df[col + "_log"] = np.log1p(df[col])
            df.drop(col, axis=1, inplace=True)

    return df'''


# =========================
# LOAD DATA
# =========================
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

test_ids = test[ID_COL]

# Apply feature engineering (SAFE: same function on both)
#train = feature_engineering(train)
#test = feature_engineering(test)

# =========================
# SPLIT FEATURES/TARGET
# =========================
X = train.drop(columns=[TARGET_COL, ID_COL], errors="ignore")
y = train[TARGET_COL]

X_test = test.drop(columns=[ID_COL], errors="ignore")


# =========================
# COLUMN TYPES
# =========================
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object", "category"]).columns


# =========================
# PREPROCESSING PIPELINE
# =========================
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# =========================
# MODEL (Strong baseline)
# =========================
model = ExtraTreesClassifier(
    n_estimators=800,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    class_weight=None,
    random_state=42,
    n_jobs=-1
)

clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])


# =========================
# VALIDATION (IMPORTANT)
# =========================
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

clf.fit(X_train, y_train)

val_pred = clf.predict(X_val)

print("\n================ VALIDATION ================")
print("Accuracy:", accuracy_score(y_val, val_pred))
print(classification_report(y_val, val_pred))
print(confusion_matrix(y_val, val_pred))
print("\nCLASS DISTRIBUTION:")
print(train['Irrigation_Need'].value_counts(normalize=True))



# =========================
# CROSS VALIDATION
# =========================
# =========================
# STRATIFIED K-FOLD CV
# =========================

cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    clf,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("\n================ STRATIFIED CV ================")
print("CV Accuracy:", cv_scores.mean(), "+/-", cv_scores.std())


# =========================
# FINAL TRAIN
# =========================
clf.fit(X, y)


# =========================
# PREDICT TEST
# =========================
predictions = clf.predict(X_test)


# =========================
# SUBMISSION
# =========================
submission = pd.DataFrame({
    ID_COL: test_ids,
    TARGET_COL: predictions
})

submission.to_csv(OUTPUT_PATH, index=False)

print("\n================ DONE ================")
print("Submission saved:", OUTPUT_PATH)
print(submission.head())