import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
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
# FEATURE ENGINEERING
# =========================
def feature_engineering(df):
    df = df.copy()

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
# SPLIT FEATURES / TARGET
# =========================
X = train.drop(columns=[TARGET_COL, ID_COL], errors="ignore")
y = train[TARGET_COL]

X_test = test.drop(columns=[ID_COL], errors="ignore")


# =========================
# LABEL ENCODING TARGET
# =========================
label_map = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

reverse_map = {
    0: "Low",
    1: "Medium",
    2: "High"
}

y_encoded = y.map(label_map)


# =========================
# COLUMN TYPES
# =========================
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object", "category"]).columns


# =========================
# PREPROCESSING
# =========================
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols)
    ]
)


# =========================
# TRAIN / VALIDATION SPLIT
# =========================
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)


# =========================
# PREPROCESS DATA
# =========================
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)


# =========================
# MODEL 1 — RANDOM FOREST
# =========================
rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_split=10,
    min_samples_leaf=3,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train_processed, y_train)


# =========================
# MODEL 2 — XGBOOST
# =========================
xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    random_state=42,
    device = 'cuda',
    gpu_platform_id = 0,
    gpu_device_id = 0
)

xgb.fit(X_train_processed, y_train)


# =========================
# MODEL 3 — CATBOOST
# =========================
cat = CatBoostClassifier(
    iterations=300,
    depth=6,
    learning_rate=0.05,
    loss_function="MultiClass",
    verbose=0,
    random_state=42,
    task_type = "GPU",
    devices = "0"
)

cat.fit(X_train_processed, y_train)


# =========================
# WEIGHTED ENSEMBLE
# =========================
rf_probs = rf.predict_proba(X_val_processed)
xgb_probs = xgb.predict_proba(X_val_processed)
cat_probs = cat.predict_proba(X_val_processed)

final_probs = (
    0.4 * rf_probs +
    0.3 * xgb_probs +
    0.3 * cat_probs
)

val_pred = np.argmax(final_probs, axis=1)


# =========================
# VALIDATION RESULTS
# =========================
print("\n================ ENSEMBLE VALIDATION ================")
print("Accuracy:", accuracy_score(y_val, val_pred))
print(classification_report(y_val, val_pred))
cm = confusion_matrix(y_val, val_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.savefig("cm.png" , dpi = 300, bbox_inches = 'tight')
plt.show()



# =========================
# FINAL TRAIN ON FULL DATA
# =========================
X_full_processed = preprocessor.fit_transform(X)
X_test_processed = preprocessor.transform(X_test)

rf.fit(X_full_processed, y_encoded)
xgb.fit(X_full_processed, y_encoded)
cat.fit(X_full_processed, y_encoded)


# =========================
# TEST PREDICTIONS
# =========================
rf_test_probs = rf.predict_proba(X_test_processed)
xgb_test_probs = xgb.predict_proba(X_test_processed)
cat_test_probs = cat.predict_proba(X_test_processed)

final_test_probs = (
    0.4 * rf_test_probs +
    0.3 * xgb_test_probs +
    0.3 * cat_test_probs
)

test_pred_encoded = np.argmax(final_test_probs, axis=1)

test_predictions = pd.Series(test_pred_encoded).map(reverse_map)


# =========================
# SUBMISSION
# =========================
submission = pd.DataFrame({
    ID_COL: test_ids,
    TARGET_COL: test_predictions
})

submission.to_csv(OUTPUT_PATH, index=False)

print("\n================ DONE ================")
print("Submission saved:", OUTPUT_PATH)
print(submission.head())