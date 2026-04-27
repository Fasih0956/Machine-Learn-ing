import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import warnings
warnings.filterwarnings("ignore")


# =========================
# CONFIG
# =========================
TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
TARGET_COL = "Irrigation_Need"
ID_COL = "id"
OUTPUT_PATH = "submission.csv"


# =========================
# SAFE FEATURE ENGINEERING (SIMPLIFIED)
# =========================
def feature_engineering(df):
    df = df.copy()

    # keep only VERY stable signals
    df["Water_Stress"] = df["Temperature_C"] / (df["Humidity"] + 1)
    df["Rainfall_Net"] = df["Rainfall_mm"] - df["Previous_Irrigation_mm"]

    return df


# =========================
# LOAD DATA
# =========================
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

test_ids = test[ID_COL]

train = feature_engineering(train)
test = feature_engineering(test)


# =========================
# SPLIT
# =========================
X = train.drop(columns=[TARGET_COL, ID_COL], errors="ignore")
y = train[TARGET_COL]

X_test = test.drop(columns=[ID_COL], errors="ignore")


# =========================
# COLUMN TYPES
# =========================
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object", "category"]).columns


# =========================
# PREPROCESSING
# =========================
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, num_cols),
    ("cat", categorical_pipe, cat_cols)
])


# =========================
# OPTIMIZED RANDOM FOREST
# =========================
model = RandomForestClassifier(
    n_estimators=500,          # reduced from 800 (less overfit)
    max_depth=None,
    min_samples_split=10,      # more generalization
    min_samples_leaf=3,        # reduces noise fitting
    max_features="sqrt",
    class_weight=None,
    n_jobs=-1,
    random_state=42
)


clf = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])


# =========================
# VALIDATION
# =========================
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

clf.fit(X_train, y_train)
val_pred = clf.predict(X_val)

print("\n================ VALIDATION ================")
print("Accuracy:", accuracy_score(y_val, val_pred))
print(classification_report(y_val, val_pred))
print(confusion_matrix(y_val, val_pred))


# =========================
# STRATIFIED CV (RELIABLE)
# =========================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")

print("\n================ CV ================")
print("Mean:", cv_scores.mean())
print("Std:", cv_scores.std())


# =========================
# FINAL TRAIN
# =========================
clf.fit(X, y)


# =========================
# FEATURE IMPORTANCE
# =========================
feature_names = clf.named_steps["preprocessor"].get_feature_names_out()
importances = clf.named_steps["model"].feature_importances_

fi_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print("\nTOP FEATURES:\n", fi_df.head(20))


plt.figure(figsize=(10,5))
plt.barh(fi_df["feature"].head(20)[::-1], fi_df["importance"].head(20)[::-1])
plt.title("Top Feature Importance")
plt.show()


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

print("\nDONE:", OUTPUT_PATH)