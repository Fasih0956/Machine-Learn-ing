"""
Irrigation Need Prediction — Clean Final Version (No FE, No Pseudo-labeling)
=============================================================================
Target runtime : ~15-18 min on RTX 4060/4070
Target LB      : 0.9810+

Key decisions vs previous runs:
  - Pseudo-labeling REMOVED: hurt LB in both runs (96.12 → 96.06)
  - CatBoost REMOVED: optimizer gave it 0% weight, lower CV than peers
  - ExtraTreesClassifier ADDED: maximally random splits, very different
    errors from RF → adds genuine ensemble diversity at zero tuning cost
  - LGB extra_trees param added to Optuna search space
  - Weight optimizer BOUNDED [0.05, 0.60]: prevents single-model collapse
  - LightGBM CPU: Windows GPU backend split-check bug
  - Wider Optuna search ranges: catches better params than previous runs
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import pandas as pd
import numpy as np
import optuna
import warnings
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import category_encoders as ce

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG
# =============================================================================
TRAIN_PATH      = "train.csv"
TEST_PATH       = "test.csv"
TARGET_COL      = "Irrigation_Need"
ID_COL          = "id"
GROUP_COL       = "Region"

N_SPLITS        = 5
N_SPLITS_OPTUNA = 3
SEEDS_TUNING    = [42]
SEEDS_FINAL     = [42, 123, 456, 2024]
N_TRIALS        = 20


# =============================================================================
# LOAD
# =============================================================================
train    = pd.read_csv(TRAIN_PATH)
test     = pd.read_csv(TEST_PATH)
test_ids = test[ID_COL]

label_map   = {"Low": 0, "Medium": 1, "High": 2}
reverse_map = {0: "Low", 1: "Medium", 2: "High"}
train[TARGET_COL] = train[TARGET_COL].map(label_map)

X      = train.drop(columns=[TARGET_COL, ID_COL])
y      = train[TARGET_COL].values
groups = train[GROUP_COL].values
X_test = test.drop(columns=[ID_COL])

num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

print(f"Features : {X.shape[1]}  |  num: {len(num_cols)}  |  cat: {len(cat_cols)}")
print(f"Train    : {X.shape[0]} rows")
print(f"Test     : {X_test.shape[0]} rows")
print(f"Regions  : {sorted(np.unique(groups).tolist())}")


# =============================================================================
# BOUNDED WEIGHT OPTIMIZER
# L-BFGS-B [0.05, 0.60] per model — prevents collapse to single model
# =============================================================================
def optimize_weights(oof_list, y_true, n_restarts=40):
    n      = len(oof_list)
    bounds = [(0.05, 0.60)] * n
    rng    = np.random.default_rng(42)

    def neg_acc(w):
        w = np.clip(w, 0.05, 0.60)
        w = w / w.sum()
        blend = sum(w[i] * oof_list[i] for i in range(n))
        return -accuracy_score(y_true, np.argmax(blend, axis=1))

    best_res, best_val = None, 1.0
    for _ in range(n_restarts):
        w0 = rng.dirichlet(np.ones(n))
        w0 = np.clip(w0, 0.05, 0.60)
        w0 /= w0.sum()
        r = minimize(neg_acc, w0, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-7})
        if r.fun < best_val:
            best_val, best_res = r.fun, r

    w = np.clip(best_res.x, 0.05, 0.60)
    w /= w.sum()
    return w


# =============================================================================
# MODEL FACTORY — RF + ExtraTrees + XGB + LGB
# ExtraTrees: same structure as RF but fully random splits at each node.
# Errors are much less correlated with RF than XGB/LGB are with each other.
# =============================================================================
def get_models(seed, xgb_p, lgb_p):
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )
    et = ExtraTreesClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )
    xgb = XGBClassifier(
        **xgb_p,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=seed,
        tree_method="hist",
        device="cuda",       # XGB GPU works fine on Windows
        n_jobs=-1,
    )
    lgb = LGBMClassifier(
        **lgb_p,
        objective="multiclass",
        num_class=3,
        random_state=seed,
        device="cpu",        # LGB CPU: Windows GPU backend split-check bug
        n_jobs=-1,
        verbose=-1,
    )
    return rf, et, xgb, lgb


# =============================================================================
# OPTUNA OBJECTIVES  (3-fold, 1 seed — fast tuning)
# Wider search ranges than previous runs to escape local optima
# =============================================================================
def te_encode(X_tr, X_va, y_tr):
    te = ce.TargetEncoder(cols=cat_cols)
    return te.fit_transform(X_tr, y_tr), te.transform(X_va)


def xgb_objective(trial):
    p = {
        "n_estimators":     trial.suggest_int("n_estimators", 400, 1400),
        "max_depth":        trial.suggest_int("max_depth", 3, 8),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.1),
        "subsample":        trial.suggest_float("subsample", 0.60, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 1.0),
        "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 8.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 3.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
        "gamma":            trial.suggest_float("gamma", 0.0, 2.0),
        "max_delta_step":   trial.suggest_int("max_delta_step", 0, 5),
    }
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS_OPTUNA, shuffle=True, random_state=42)
    scores = []
    for tr_idx, va_idx in sgkf.split(X, y, groups):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr_e, X_va_e = te_encode(X_tr, X_va, y_tr)
        m = XGBClassifier(**p, objective="multi:softprob", num_class=3,
                          eval_metric="mlogloss", random_state=42,
                          tree_method="hist", device="cuda", n_jobs=-1)
        m.fit(X_tr_e, y_tr)
        scores.append(accuracy_score(y_va, m.predict(X_va_e)))
    return np.mean(scores)


def lgb_objective(trial):
    p = {
        "n_estimators":      trial.suggest_int("n_estimators", 400, 1400),
        "num_leaves":        trial.suggest_int("num_leaves", 20, 150),
        "max_depth":         trial.suggest_int("max_depth", 3, 10),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1),
        "subsample":         trial.suggest_float("subsample", 0.60, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.50, 1.0),
        "reg_lambda":        trial.suggest_float("reg_lambda", 0.5, 8.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 0.0, 3.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 120),
        "extra_trees":       trial.suggest_categorical("extra_trees", [True, False]),
    }
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS_OPTUNA, shuffle=True, random_state=42)
    scores = []
    for tr_idx, va_idx in sgkf.split(X, y, groups):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr_e, X_va_e = te_encode(X_tr, X_va, y_tr)
        m = LGBMClassifier(**p, objective="multiclass", num_class=3,
                           random_state=42, device="cpu", n_jobs=-1, verbose=-1)
        m.fit(X_tr_e, y_tr)
        scores.append(accuracy_score(y_va, m.predict(X_va_e)))
    return np.mean(scores)


# =============================================================================
# RUN OPTUNA
# =============================================================================
sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=5)
pruner  = optuna.pruners.MedianPruner(n_warmup_steps=5)

print("\n─── Tuning XGBoost ───")
xgb_study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
xgb_study.optimize(xgb_objective, n_trials=N_TRIALS, show_progress_bar=True)
best_xgb = xgb_study.best_params
print(f"Best XGB CV: {xgb_study.best_value:.5f}")
print(f"Best XGB params: {best_xgb}")

print("\n─── Tuning LightGBM ───")
lgb_study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
lgb_study.optimize(lgb_objective, n_trials=N_TRIALS, show_progress_bar=True,
                   catch=(Exception,))
best_lgb = lgb_study.best_params
print(f"Best LGB CV: {lgb_study.best_value:.5f}")
print(f"Best LGB params: {best_lgb}")


# =============================================================================
# FINAL CV  (5-fold, 4 seeds — RF + ET + XGB + LGB)
# =============================================================================
print("\n════════════ Final CV ════════════")

sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

oof_rf  = np.zeros((len(X), 3));  test_rf  = np.zeros((len(X_test), 3))
oof_et  = np.zeros((len(X), 3));  test_et  = np.zeros((len(X_test), 3))
oof_xgb = np.zeros((len(X), 3));  test_xgb = np.zeros((len(X_test), 3))
oof_lgb = np.zeros((len(X), 3));  test_lgb = np.zeros((len(X_test), 3))

for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups), 1):
    print(f"\n  Fold {fold}")
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y[tr_idx], y[va_idx]

    te       = ce.TargetEncoder(cols=cat_cols)
    X_tr_enc = te.fit_transform(X_tr, y_tr)
    X_va_enc = te.transform(X_va)
    X_te_enc = te.transform(X_test)

    f_rf=np.zeros((len(X_va),3));  f_rf_t=np.zeros((len(X_test),3))
    f_et=np.zeros((len(X_va),3));  f_et_t=np.zeros((len(X_test),3))
    f_xgb=np.zeros((len(X_va),3)); f_xgb_t=np.zeros((len(X_test),3))
    f_lgb=np.zeros((len(X_va),3)); f_lgb_t=np.zeros((len(X_test),3))

    for seed in SEEDS_FINAL:
        rf, et, xgb, lgb = get_models(seed, best_xgb, best_lgb)

        rf.fit(X_tr_enc, y_tr)
        f_rf   += rf.predict_proba(X_va_enc)  / len(SEEDS_FINAL)
        f_rf_t += rf.predict_proba(X_te_enc)  / len(SEEDS_FINAL)

        et.fit(X_tr_enc, y_tr)
        f_et   += et.predict_proba(X_va_enc)  / len(SEEDS_FINAL)
        f_et_t += et.predict_proba(X_te_enc)  / len(SEEDS_FINAL)

        xgb.fit(X_tr_enc, y_tr)
        f_xgb   += xgb.predict_proba(X_va_enc) / len(SEEDS_FINAL)
        f_xgb_t += xgb.predict_proba(X_te_enc) / len(SEEDS_FINAL)

        lgb.fit(X_tr_enc, y_tr)
        f_lgb   += lgb.predict_proba(X_va_enc) / len(SEEDS_FINAL)
        f_lgb_t += lgb.predict_proba(X_te_enc) / len(SEEDS_FINAL)

    oof_rf[va_idx]  = f_rf
    oof_et[va_idx]  = f_et
    oof_xgb[va_idx] = f_xgb
    oof_lgb[va_idx] = f_lgb

    test_rf  += f_rf_t  / N_SPLITS
    test_et  += f_et_t  / N_SPLITS
    test_xgb += f_xgb_t / N_SPLITS
    test_lgb += f_lgb_t / N_SPLITS

    eq = accuracy_score(y_va, np.argmax((f_rf+f_et+f_xgb+f_lgb)/4, axis=1))
    print(f"    Equal-weight acc: {eq:.5f}")

print("\n── Per-model OOF ──")
for name, o in [("RF",oof_rf),("ET",oof_et),("XGB",oof_xgb),("LGB",oof_lgb)]:
    print(f"  {name}: {accuracy_score(y, np.argmax(o, axis=1)):.5f}")


# =============================================================================
# OPTIMIZE BLEND WEIGHTS
# =============================================================================
print("\n── Optimizing blend weights ──")
opt_w = optimize_weights([oof_rf, oof_et, oof_xgb, oof_lgb], y)
print(f"Weights — RF:{opt_w[0]:.3f}  ET:{opt_w[1]:.3f}  XGB:{opt_w[2]:.3f}  LGB:{opt_w[3]:.3f}")

oof_blend  = (opt_w[0]*oof_rf  + opt_w[1]*oof_et  +
              opt_w[2]*oof_xgb + opt_w[3]*oof_lgb)
test_blend = (opt_w[0]*test_rf + opt_w[1]*test_et +
              opt_w[2]*test_xgb + opt_w[3]*test_lgb)

oof_acc = accuracy_score(y, np.argmax(oof_blend, axis=1))
print(f"OOF accuracy (optimized blend): {oof_acc:.5f}")

# Per-class report — High recall is the key metric to watch
print("\n── OOF classification report ──")
print(classification_report(
    y, np.argmax(oof_blend, axis=1),
    target_names=["High", "Low", "Medium"],
))


# =============================================================================
# LGB META-LEARNER
# 16 OOF prob cols (4 models × 3 classes) + raw numeric features
# Lets stacker learn when each base model is right per-sample
# =============================================================================
print("── Fitting meta-learner ──")
meta_train = np.hstack([oof_rf, oof_et, oof_xgb, oof_lgb, X[num_cols].values])
meta_test  = np.hstack([test_rf, test_et, test_xgb, test_lgb, X_test[num_cols].values])

meta = LGBMClassifier(
    n_estimators=500,
    num_leaves=31,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=3.0,
    reg_alpha=0.5,
    min_child_samples=30,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
    objective="multiclass",
    num_class=3,
)
meta.fit(meta_train, y)
meta_proba = meta.predict_proba(meta_test)

meta_cv = cross_val_score(meta, meta_train, y, cv=5, scoring="accuracy", n_jobs=-1)
print(f"Meta-learner CV: {meta_cv.mean():.5f} ± {meta_cv.std():.5f}")

# 60% stacker + 40% direct optimized blend
final_proba  = 0.6 * meta_proba + 0.4 * test_blend
final_labels = np.argmax(final_proba, axis=1)


# =============================================================================
# SUBMISSION
# =============================================================================
submission = pd.DataFrame({
    ID_COL:     test_ids,
    TARGET_COL: pd.Series(final_labels).map(reverse_map),
})
submission.to_csv("submission.csv", index=False)

print(f"\n{'='*55}")
print(f"  FINAL OOF  : {oof_acc:.5f}")
print(f"  META CV    : {meta_cv.mean():.5f} ± {meta_cv.std():.5f}")
print(f"  Submission : submission.csv  ({submission.shape[0]} rows)")
print(f"  Class dist : {dict(submission[TARGET_COL].value_counts())}")
print(f"{'='*55}")
print("DONE")