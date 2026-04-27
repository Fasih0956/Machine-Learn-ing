import pandas as pd
import numpy as np
import optuna
import warnings
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

import category_encoders as ce

warnings.filterwarnings("ignore")


# =========================
# CONFIG
# =========================
TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"

TARGET_COL = "Irrigation_Need"
ID_COL = "id"
GROUP_COL = "Region"

N_SPLITS = 5
SEEDS = [42]

# =========================
# LOAD DATA
# =========================
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

test_ids = test[ID_COL]

label_map = {"Low": 0, "Medium": 1, "High": 2}
reverse_map = {0: "Low", 1: "Medium", 2: "High"}

train[TARGET_COL] = train[TARGET_COL].map(label_map)

X = train.drop(columns=[TARGET_COL, ID_COL])
y = train[TARGET_COL]
groups = train[GROUP_COL]

X_test = test.drop(columns=[ID_COL])

num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()


# =========================
# MODELS
# =========================
def get_models(seed, xgb_params):
    rf = RandomForestClassifier(
        n_estimators=700,
        max_depth=None,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1
    )

    xgb = XGBClassifier(
        **xgb_params,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=seed,
        tree_method="hist"
    )

    cat = CatBoostClassifier(
        iterations=1000,
        depth=6,
        learning_rate=0.03,
        loss_function="MultiClass",
        verbose=0,
        random_state=seed
    )

    return rf, xgb, cat


# =========================
# OPTUNA (XGBOOST ONLY)
# =========================
def objective(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 400, 1200),
        "max_depth": trial.suggest_int("max_depth", 3, 9),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0)
    }

    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

    scores = []

    for train_idx, val_idx in sgkf.split(X, y, groups):

        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # TARGET ENCODING (INSIDE FOLD ONLY)
        te = ce.TargetEncoder(cols=cat_cols)
        X_train_te = te.fit_transform(X_train, y_train)
        X_val_te = te.transform(X_val)

        model = XGBClassifier(**params,
                              objective="multi:softprob",
                              num_class=3,
                              eval_metric="mlogloss",
                              random_state=42,
                              tree_method="hist")

        model.fit(X_train_te, y_train)
        preds = model.predict(X_val_te)

        scores.append(accuracy_score(y_val, preds))

    return np.mean(scores)


study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=25)

best_xgb_params = study.best_params
print("Best XGB Params:", best_xgb_params)


# =========================
# FINAL TRAINING
# =========================
sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

oof_preds = np.zeros((len(X), 3))
test_preds = np.zeros((len(X_test), 3))


for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups), 1):
    print(f"\nFOLD {fold}")

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    # -------------------------
    # TARGET ENCODING
    # -------------------------
    te = ce.TargetEncoder(cols=cat_cols)
    X_train_te = te.fit_transform(X_train, y_train)
    X_val_te = te.transform(X_val)
    X_test_te = te.transform(X_test)

    fold_test = np.zeros((len(X_test), 3))
    fold_val = np.zeros((len(X_val), 3))

    for seed in SEEDS:

        rf, xgb, cat = get_models(seed, best_xgb_params)

        # RF (uses encoded data)
        rf.fit(X_train_te, y_train)

        # XGB (uses encoded data)
        xgb.fit(X_train_te, y_train)

        # CATBOOST (RAW DATA ONLY)
        cat_cols_idx = [X.columns.get_loc(c) for c in cat_cols]

        cat.fit(
            X_train, y_train,
            cat_features=cat_cols_idx,
            verbose=0
        )

        # predictions
        rf_val = rf.predict_proba(X_val_te)
        xgb_val = xgb.predict_proba(X_val_te)
        cat_val = cat.predict_proba(X_val)

        rf_test = rf.predict_proba(X_test_te)
        xgb_test = xgb.predict_proba(X_test_te)
        cat_test = cat.predict_proba(X_test)

        # weighted ensemble
        val_pred = 0.35*rf_val + 0.40*xgb_val + 0.25*cat_val
        test_pred = 0.35*rf_test + 0.40*xgb_test + 0.25*cat_test

        fold_val += val_pred / len(SEEDS)
        fold_test += test_pred / len(SEEDS)

    oof_preds[val_idx] = fold_val
    test_preds += fold_test / N_SPLITS

    acc = accuracy_score(y_val, np.argmax(fold_val, axis=1))
    print("Fold Accuracy:", acc)


# =========================
# FINAL SCORE
# =========================
final_acc = accuracy_score(y, np.argmax(oof_preds, axis=1))
print("\nOOF Accuracy:", final_acc)


# =========================
# META MODEL (STACKING)
# =========================
meta = LogisticRegression(max_iter=2000,solver='lbfgs')
meta.fit(oof_preds, y)

final_test = meta.predict(test_preds)

submission = pd.DataFrame({
    ID_COL: test_ids,
    TARGET_COL: pd.Series(final_test).map(reverse_map)
})

submission.to_csv("submission.csv", index=False)

print("\nDONE - file saved")