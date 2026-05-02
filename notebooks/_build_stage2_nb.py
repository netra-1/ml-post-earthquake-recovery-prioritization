"""Build the Stage 2 damage prediction notebook from scratch.

This keeps the notebook in one place (easier to review and update) while
leaving the rendered .ipynb as the deliverable.
"""
import json, os, uuid

CELLS = []

def md(src, cid=None):
    CELLS.append({
        "cell_type": "markdown",
        "id": cid or uuid.uuid4().hex[:8],
        "metadata": {},
        "source": src.splitlines(keepends=True),
    })

def code(src, cid=None):
    CELLS.append({
        "cell_type": "code",
        "id": cid or uuid.uuid4().hex[:8],
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": src.splitlines(keepends=True),
    })


# ================================================================
md("""# Stage 2: Damage Grade Prediction

**Project:** Beyond Damage Prediction: A Multi-Stage ML Approach to Post-Earthquake Recovery Prioritization

**Goal:** Predict `damage_grade` (1–5) for every building from pre-earthquake structural features. The trained model and its out-of-fold predictions feed into Stage 4 (priority classification).

**Models:**

- **Random Forest** — primary model. Literature (Ghimire 2022, Sharma 2025) shows it consistently outperforms linear models on this dataset.
- **Logistic Regression** — interpretability tool. Coefficients show which features push a building toward each grade.

**Design:**

- Spatial **GroupKFold by `district_id`** to prevent geographic leakage (same district never in both train and val).
- Three resampling strategies compared: **None**, **SMOTE**, **RandomUnderSampler**.
- Two feature sets compared: **no-PCA** vs **PCA-compressed**.
- `GridSearchCV` to tune the winning configuration.
- Primary metric: **macro F1** (class-imbalance-robust). Also per-class F1, precision, recall, AUC-ROC.
""")

code("""import warnings
warnings.filterwarnings('ignore')

import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import (
    f1_score, precision_score, recall_score, classification_report,
    confusion_matrix, roc_auc_score, accuracy_score
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

sns.set_theme(style='whitegrid')
pd.set_option('display.max_columns', 40)

DATA_PROCESSED = '../data/processed/'
MODELS_DIR = '../models/'
import os
os.makedirs(MODELS_DIR, exist_ok=True)

RANDOM_STATE = 42
print('Libraries loaded.')
""")


# ================================================================
md("""## 1. Load Processed Data

Load the clean dataset, feature lists, and pre-computed GroupKFold splits from Stage 1.
""")

code("""df = pd.read_csv(DATA_PROCESSED + 'df_merged_clean.csv')
df_pca = pd.read_csv(DATA_PROCESSED + 'df_merged_clean_pca.csv')

feat_cols = joblib.load(DATA_PROCESSED + 'stage2_feature_cols.joblib')
feat_cols_pca = joblib.load(DATA_PROCESSED + 'stage2_feature_cols_pca.joblib')
cv_splits = joblib.load(DATA_PROCESSED + 'cv_splits_groupkfold.joblib')

y = df['damage_grade'].to_numpy()
groups = df['district_id'].to_numpy()
X = df[feat_cols].to_numpy(dtype=np.float32)
X_pca = df_pca[feat_cols_pca].to_numpy(dtype=np.float32)

print(f'df shape:        {df.shape}')
print(f'df_pca shape:    {df_pca.shape}')
print(f'X shape:         {X.shape}     (no-PCA)')
print(f'X_pca shape:     {X_pca.shape} (PCA variant)')
print(f'y shape:         {y.shape}, classes: {sorted(np.unique(y))}')
print(f'CV folds:        {len(cv_splits)}, districts: {len(np.unique(groups))}')
print(f'Class counts:    {pd.Series(y).value_counts().sort_index().to_dict()}')
""")


# ================================================================
md("""## 2. Majority-Class Baseline

Predicting always the most common class (Grade 5, ~36%) gives the floor any real model must beat. We report fold-averaged metrics using the same GroupKFold splits.
""")

code("""def evaluate_per_fold(fit_fn, X, y, groups, cv_splits, label, needs_proba=True, verbose=True):
    \"\"\"Evaluate a model-factory `fit_fn(X_tr, y_tr) -> fitted_estimator` across CV folds.

    Returns a dict of per-fold metric arrays and the mean/std across folds.
    \"\"\"
    metrics = {'acc': [], 'f1_macro': [], 'f1_per_class': [],
               'prec_macro': [], 'rec_macro': [], 'auc_ovr': [], 'fit_time': []}
    for i, (tr, va) in enumerate(cv_splits):
        X_tr, y_tr = X[tr], y[tr]
        X_va, y_va = X[va], y[va]
        t0 = time.time()
        est = fit_fn(X_tr, y_tr)
        fit_time = time.time() - t0
        y_pred = est.predict(X_va)
        metrics['acc'].append(accuracy_score(y_va, y_pred))
        metrics['f1_macro'].append(f1_score(y_va, y_pred, average='macro'))
        metrics['f1_per_class'].append(f1_score(y_va, y_pred, average=None, labels=[1,2,3,4,5]))
        metrics['prec_macro'].append(precision_score(y_va, y_pred, average='macro'))
        metrics['rec_macro'].append(recall_score(y_va, y_pred, average='macro'))
        metrics['fit_time'].append(fit_time)
        if needs_proba and hasattr(est, 'predict_proba'):
            y_proba = est.predict_proba(X_va)
            try:
                metrics['auc_ovr'].append(roc_auc_score(y_va, y_proba, multi_class='ovr', average='macro'))
            except ValueError:
                metrics['auc_ovr'].append(np.nan)
        else:
            metrics['auc_ovr'].append(np.nan)
        if verbose:
            print(f'  Fold {i+1}: f1_macro={metrics[\"f1_macro\"][-1]:.3f}  '
                  f'acc={metrics[\"acc\"][-1]:.3f}  auc_ovr={metrics[\"auc_ovr\"][-1]:.3f}  '
                  f'fit_time={fit_time:.1f}s')
    summary = {
        'label': label,
        'f1_macro_mean': float(np.mean(metrics['f1_macro'])),
        'f1_macro_std':  float(np.std(metrics['f1_macro'])),
        'acc_mean':      float(np.mean(metrics['acc'])),
        'prec_macro_mean': float(np.mean(metrics['prec_macro'])),
        'rec_macro_mean':  float(np.mean(metrics['rec_macro'])),
        'auc_ovr_mean':  float(np.nanmean(metrics['auc_ovr'])),
        'f1_per_class_mean': np.mean(np.stack(metrics['f1_per_class']), axis=0).tolist(),
        'fit_time_mean': float(np.mean(metrics['fit_time'])),
    }
    return metrics, summary
""")

code("""print('=== Baseline: predict majority class (Grade 5) ===')
_, baseline_summary = evaluate_per_fold(
    lambda Xtr, ytr: DummyClassifier(strategy='most_frequent').fit(Xtr, ytr),
    X, y, groups, cv_splits, label='baseline_majority', needs_proba=False
)
print(f'\\nBaseline fold-mean: f1_macro={baseline_summary[\"f1_macro_mean\"]:.3f}  '
      f'acc={baseline_summary[\"acc_mean\"]:.3f}')
print('Any real model must beat this.')
""")


# ================================================================
md("""## 3. Logistic Regression — Interpretability Model

LR is included **not to compete with RF** but to extract interpretable coefficients. Its outputs help answer: *which building features push a prediction toward each damage grade?*

We use a `StandardScaler → LogisticRegression` pipeline. L2 penalty keeps coefficients comparable. `multi_class='multinomial'` fits one linear model per class (softmax).
""")

code("""def make_lr_pipeline():
    # sklearn 1.8 uses multinomial automatically for multi-class targets (lbfgs solver)
    return Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(
            penalty='l2', C=1.0, solver='lbfgs',
            max_iter=500, random_state=RANDOM_STATE, n_jobs=-1)),
    ])

print('=== Logistic Regression (no resampling, no PCA) ===')
_, lr_summary = evaluate_per_fold(
    lambda Xtr, ytr: make_lr_pipeline().fit(Xtr, ytr),
    X, y, groups, cv_splits, label='LR_none_noPCA'
)
print(f'\\nLR fold-mean: f1_macro={lr_summary[\"f1_macro_mean\"]:.3f}  '
      f'acc={lr_summary[\"acc_mean\"]:.3f}  auc_ovr={lr_summary[\"auc_ovr_mean\"]:.3f}')
""")

md("""### 3.1 LR Coefficients — Which features drive each damage grade?

Coefficients are in *standardised feature space* (StandardScaler applied), so magnitudes are directly comparable. A large positive coefficient for class *k* on feature *f* means "increase in standardised *f* pushes the prediction toward grade *k*."
""")

code("""# Fit LR on fold-1 training set for coefficient inspection
tr0, _ = cv_splits[0]
lr_fit = make_lr_pipeline().fit(X[tr0], y[tr0])
coefs = lr_fit.named_steps['lr'].coef_          # shape (5, n_features)
classes = lr_fit.named_steps['lr'].classes_     # [1,2,3,4,5]

coef_df = pd.DataFrame(coefs.T, index=feat_cols, columns=[f'Grade {c}' for c in classes])

# Top-5 positive drivers for each grade (most discriminating features)
print('Top 5 positive drivers per grade (pushing probability toward that class):')
for g in coef_df.columns:
    print(f'\\n  {g}:')
    top = coef_df[g].nlargest(5)
    for feat, val in top.items():
        print(f'    {val:+.3f}  {feat}')
""")

code("""# Visualise coefficients for the most interesting features
# Pick features whose coefficients span a wide range across classes (most discriminating)
coef_range = coef_df.max(axis=1) - coef_df.min(axis=1)
top_discriminating = coef_range.nlargest(15).index

fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(coef_df.loc[top_discriminating], annot=True, fmt='.2f',
            center=0, cmap='RdBu_r', ax=ax, cbar_kws={'label': 'Standardised coefficient'})
ax.set_title('Logistic Regression coefficients: top 15 discriminating features\\n'
             '(Positive = pushes toward that grade)', fontsize=12)
ax.set_xlabel('Damage grade')
plt.tight_layout()
plt.show()
""")


# ================================================================
md("""## 4. Random Forest — Primary Model

RF baseline with sensible defaults:
- `n_estimators=200` — enough for stable feature importances
- `max_depth=20` — allows complex splits without total overfit
- `min_samples_leaf=5` — prevents tiny leaves
- `n_jobs=-1` — parallel across cores
""")

code("""def make_rf(n_estimators=200, max_depth=20, min_samples_leaf=5, class_weight=None):
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, class_weight=class_weight,
        n_jobs=-1, random_state=RANDOM_STATE)

print('=== Random Forest (no resampling, no PCA) ===')
_, rf_base_summary = evaluate_per_fold(
    lambda Xtr, ytr: make_rf().fit(Xtr, ytr),
    X, y, groups, cv_splits, label='RF_none_noPCA'
)
print(f'\\nRF fold-mean: f1_macro={rf_base_summary[\"f1_macro_mean\"]:.3f}  '
      f'acc={rf_base_summary[\"acc_mean\"]:.3f}  auc_ovr={rf_base_summary[\"auc_ovr_mean\"]:.3f}')
""")


# ================================================================
md("""## 5. Resampling Strategy Comparison

Fit RF under three training-set resampling strategies. **Critical:** resampling happens *inside* the CV loop — only on training data, never on validation. Otherwise the validation metric is inflated.

- **None** — train on the natural imbalance (Grade 5 dominates 36%)
- **SMOTE** — oversample minority classes to match majority
- **RandomUnderSampler** — undersample majority class to match minority
""")

code("""def fit_with_resampling(Xtr, ytr, strategy):
    if strategy == 'none':
        Xr, yr = Xtr, ytr
    elif strategy == 'smote':
        Xr, yr = SMOTE(random_state=RANDOM_STATE).fit_resample(Xtr, ytr)
    elif strategy == 'under':
        Xr, yr = RandomUnderSampler(random_state=RANDOM_STATE).fit_resample(Xtr, ytr)
    else:
        raise ValueError(strategy)
    return make_rf().fit(Xr, yr)

resampling_results = {}
for strat in ['none', 'smote', 'under']:
    print(f'=== RF + {strat} (no-PCA) ===')
    _, summ = evaluate_per_fold(
        lambda Xtr, ytr, s=strat: fit_with_resampling(Xtr, ytr, s),
        X, y, groups, cv_splits, label=f'RF_{strat}_noPCA'
    )
    resampling_results[strat] = summ
    print(f'  --> f1_macro={summ[\"f1_macro_mean\"]:.3f}  '
          f'acc={summ[\"acc_mean\"]:.3f}  auc_ovr={summ[\"auc_ovr_mean\"]:.3f}  '
          f'fit_time={summ[\"fit_time_mean\"]:.1f}s\\n')

# Summary table
summary_df = pd.DataFrame(resampling_results).T[
    ['f1_macro_mean', 'f1_macro_std', 'acc_mean', 'prec_macro_mean',
     'rec_macro_mean', 'auc_ovr_mean', 'fit_time_mean']
].round(3)
summary_df.index.name = 'resampling'
print('\\n=== Resampling comparison (RF, no-PCA, fold-averaged) ===')
print(summary_df)
""")

code("""# Plot per-class F1 for the three strategies
fig, ax = plt.subplots(figsize=(10, 5))
class_labels = [1, 2, 3, 4, 5]
strategies = ['none', 'smote', 'under']
width = 0.25
x = np.arange(len(class_labels))
for i, s in enumerate(strategies):
    vals = resampling_results[s]['f1_per_class_mean']
    ax.bar(x + (i-1)*width, vals, width, label=s)
ax.set_xticks(x)
ax.set_xticklabels([f'Grade {g}' for g in class_labels])
ax.set_ylabel('F1 (fold-mean)')
ax.set_title('Per-class F1 by resampling strategy (RF, no-PCA)')
ax.legend(title='Resampling')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

best_resampling = max(resampling_results, key=lambda k: resampling_results[k]['f1_macro_mean'])
print(f'\\nWinning resampling (by macro F1): {best_resampling}')
""")


# ================================================================
md("""## 6. PCA vs No-PCA Comparison

Train RF with the winning resampling strategy on the PCA variant (4 principal components replace the 4 pre-eq numerical features). Compare to the non-PCA result.

Per Stage 1 finding: the 4 pre-eq numerical features are nearly independent, so PCA does not reduce dimensionality. We expect PCA to perform **similarly or worse** — confirming that finding.
""")

code("""print(f'=== RF + {best_resampling} + PCA ===')
_, pca_summ = evaluate_per_fold(
    lambda Xtr, ytr, s=best_resampling: fit_with_resampling(Xtr, ytr, s),
    X_pca, y, groups, cv_splits, label=f'RF_{best_resampling}_PCA'
)

compare_df = pd.DataFrame({
    'no-PCA':  resampling_results[best_resampling],
    'PCA':     pca_summ,
}).T[['f1_macro_mean', 'acc_mean', 'prec_macro_mean', 'rec_macro_mean',
      'auc_ovr_mean', 'fit_time_mean']].round(3)
compare_df.index.name = 'feature_set'
print('\\n=== PCA vs no-PCA (RF, {} resampling) ==='.format(best_resampling))
print(compare_df)

use_pca = pca_summ['f1_macro_mean'] > resampling_results[best_resampling]['f1_macro_mean']
print(f'\\nBetter choice: {\"PCA\" if use_pca else \"no-PCA\"}')
""")


# ================================================================
md("""## 7. Hyperparameter Tuning

Use `GridSearchCV` to tune RF on the winning (resampling, feature-set) configuration. We use **inner 3-fold GroupKFold** on fold-1's training set to avoid leaking information from outer folds.

Grid:
- `n_estimators`: [100, 200]
- `max_depth`: [15, 25]
- `min_samples_leaf`: [5, 10]

Excluding `max_depth=None, min_samples_leaf=1` — those grow pathologically deep trees (10+ GB serialized) that look good on inner CV but generalise no better than depth-25 trees.

8 combinations × 3 inner folds = 24 fits.
""")

code("""# Inner tuning CV on fold-1 training split, grouped by district_id
tr0, _ = cv_splits[0]
X_train_for_tune = X[tr0] if not use_pca else X_pca[tr0]
y_train_for_tune = y[tr0]
groups_train_for_tune = groups[tr0]

# Apply the winning resampling strategy before tuning (same treatment as final)
if best_resampling == 'smote':
    from imblearn.over_sampling import SMOTE as _SMOTE
    X_tune, y_tune = _SMOTE(random_state=RANDOM_STATE).fit_resample(
        X_train_for_tune, y_train_for_tune)
    # After resampling we lose the district grouping — use plain KFold for inner CV
    from sklearn.model_selection import KFold as _CV
    inner_cv = _CV(n_splits=3, shuffle=True, random_state=RANDOM_STATE).split(X_tune, y_tune)
elif best_resampling == 'under':
    X_tune, y_tune = RandomUnderSampler(random_state=RANDOM_STATE).fit_resample(
        X_train_for_tune, y_train_for_tune)
    from sklearn.model_selection import KFold as _CV
    inner_cv = _CV(n_splits=3, shuffle=True, random_state=RANDOM_STATE).split(X_tune, y_tune)
else:
    X_tune, y_tune = X_train_for_tune, y_train_for_tune
    inner_cv = GroupKFold(n_splits=3).split(X_tune, y_tune, groups_train_for_tune)

param_grid = {
    'n_estimators':      [100, 200],
    'max_depth':         [15, 25],
    'min_samples_leaf':  [5, 10],
}
rf_tune = RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE)
gs = GridSearchCV(rf_tune, param_grid, cv=list(inner_cv),
                  scoring='f1_macro', n_jobs=1, verbose=1)
print('=== GridSearchCV on fold-1 training split ===')
t0 = time.time()
gs.fit(X_tune, y_tune)
print(f'GridSearch time: {time.time()-t0:.1f}s')
print(f'\\nBest params: {gs.best_params_}')
print(f'Best inner-CV f1_macro: {gs.best_score_:.3f}')
best_params = gs.best_params_
""")


# ================================================================
md("""## 8. Final Model with Best Parameters

Re-evaluate the tuned model across all outer folds, then train a final model on all data for Stage 4.
""")

code("""print(f'=== Tuned RF + {best_resampling} resampling, {\"PCA\" if use_pca else \"no-PCA\"} features ===')

def fit_tuned(Xtr, ytr):
    # Apply winning resampling, then fit RF with best params
    if best_resampling == 'smote':
        Xr, yr = SMOTE(random_state=RANDOM_STATE).fit_resample(Xtr, ytr)
    elif best_resampling == 'under':
        Xr, yr = RandomUnderSampler(random_state=RANDOM_STATE).fit_resample(Xtr, ytr)
    else:
        Xr, yr = Xtr, ytr
    return RandomForestClassifier(
        n_jobs=-1, random_state=RANDOM_STATE, **best_params).fit(Xr, yr)

X_final = X_pca if use_pca else X
_, tuned_summary = evaluate_per_fold(fit_tuned, X_final, y, groups, cv_splits,
                                     label='RF_tuned_final')
print(f'\\nTuned RF fold-mean: f1_macro={tuned_summary[\"f1_macro_mean\"]:.3f}  '
      f'acc={tuned_summary[\"acc_mean\"]:.3f}  auc_ovr={tuned_summary[\"auc_ovr_mean\"]:.3f}')

# Train final model on ALL data (for Stage 4 deployment)
print('\\n=== Training final model on all data ===')
if best_resampling == 'smote':
    X_all, y_all = SMOTE(random_state=RANDOM_STATE).fit_resample(X_final, y)
elif best_resampling == 'under':
    X_all, y_all = RandomUnderSampler(random_state=RANDOM_STATE).fit_resample(X_final, y)
else:
    X_all, y_all = X_final, y

t0 = time.time()
final_rf = RandomForestClassifier(
    n_jobs=-1, random_state=RANDOM_STATE, **best_params).fit(X_all, y_all)
print(f'Final fit time: {time.time()-t0:.1f}s')

joblib.dump(final_rf, MODELS_DIR + 'rf_damage_prediction.joblib')
joblib.dump({
    'best_params': best_params,
    'best_resampling': best_resampling,
    'use_pca': bool(use_pca),
    'feature_cols': feat_cols_pca if use_pca else feat_cols,
    'baseline_summary': baseline_summary,
    'lr_summary': lr_summary,
    'rf_base_summary': rf_base_summary,
    'resampling_summaries': resampling_results,
    'pca_summary': pca_summ,
    'tuned_summary': tuned_summary,
}, MODELS_DIR + 'stage2_meta.joblib')
print('Saved final model and meta.')
""")


# ================================================================
md("""## 9. Out-of-Fold Predictions for Stage 4

Stage 4 needs `predicted_damage_grade` as a feature for every building. Naive approach — predict with the final model on training data — would be over-optimistic (it has seen that data).

Correct approach: produce **out-of-fold (OOF) predictions** — each row's prediction comes from a model that did not see that row during training.
""")

code("""print('=== Computing out-of-fold predictions ===')
oof_pred = np.empty(len(y), dtype=np.int64)
oof_pred.fill(-1)

for i, (tr, va) in enumerate(cv_splits):
    X_tr, y_tr = X_final[tr], y[tr]
    if best_resampling == 'smote':
        X_tr, y_tr = SMOTE(random_state=RANDOM_STATE).fit_resample(X_tr, y_tr)
    elif best_resampling == 'under':
        X_tr, y_tr = RandomUnderSampler(random_state=RANDOM_STATE).fit_resample(X_tr, y_tr)
    t0 = time.time()
    rf = RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE,
                                 **best_params).fit(X_tr, y_tr)
    oof_pred[va] = rf.predict(X_final[va])
    print(f'  Fold {i+1}: trained on {len(tr):,}, predicted on {len(va):,}, time={time.time()-t0:.1f}s')

assert (oof_pred != -1).all(), 'Some rows never appeared in a validation fold!'
oof_f1 = f1_score(y, oof_pred, average='macro')
oof_acc = accuracy_score(y, oof_pred)
print(f'\\nOOF f1_macro={oof_f1:.3f}  acc={oof_acc:.3f}')

# Save OOF predictions as a column for Stage 4
oof_df = pd.DataFrame({
    'building_id': df['building_id'],
    'damage_grade_true': y,
    'predicted_damage_grade': oof_pred,
})
oof_df.to_csv(DATA_PROCESSED + 'stage2_oof_predictions.csv', index=False)
print(f'Saved OOF predictions: {oof_df.shape}')
""")


# ================================================================
md("""## 10. Confusion Matrix Analysis

Break down errors into the categories defined in `PROJECT_PLAN.md`:

- **Dangerous errors** — model predicts Grade 1–2 for a Grade 4–5 building → nobody responds to a severely damaged building.
- **Tolerable errors** — model predicts Grade 2 for a Grade 1 building → resources slightly misdirected.
- **Adjacent errors** — off by one grade. Usually tolerable if in the middle range.
""")

code("""cm = confusion_matrix(y, oof_pred, labels=[1,2,3,4,5])
cm_df = pd.DataFrame(cm, index=[f'True G{i}' for i in range(1,6)],
                         columns=[f'Pred G{i}' for i in range(1,6)])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(cm_df, annot=True, fmt=',d', cmap='Blues', ax=axes[0],
            cbar_kws={'label': 'count'})
axes[0].set_title('Confusion matrix — counts')

# Row-normalised (recall per class)
cm_norm = cm / cm.sum(axis=1, keepdims=True)
sns.heatmap(pd.DataFrame(cm_norm, index=cm_df.index, columns=cm_df.columns),
            annot=True, fmt='.2f', cmap='Blues', ax=axes[1],
            cbar_kws={'label': 'row-normalised'})
axes[1].set_title('Confusion matrix — recall per true class')
plt.tight_layout()
plt.show()

print('\\n=== Error category breakdown ===')
# Dangerous: true in {4,5}, predicted in {1,2}
danger_mask = np.isin(y, [4,5]) & np.isin(oof_pred, [1,2])
# Tolerable: off-by-one
offby1_mask = (np.abs(y - oof_pred) == 1)
# Exact
exact_mask = (y == oof_pred)
# Big mismatches (off by >=2, not dangerous direction already counted)
big_mismatch = (np.abs(y - oof_pred) >= 2)

n = len(y)
print(f'  Exact:                 {exact_mask.sum():>8,}  ({exact_mask.mean()*100:5.1f}%)')
print(f'  Off-by-one (tolerable):{offby1_mask.sum():>8,}  ({offby1_mask.mean()*100:5.1f}%)')
print(f'  Off-by >=2:            {big_mismatch.sum():>8,}  ({big_mismatch.mean()*100:5.1f}%)')
print(f'  Dangerous (true 4/5, pred 1/2): {danger_mask.sum():,} '
      f'({danger_mask.sum()/np.isin(y,[4,5]).sum()*100:.2f}% of true 4/5)')
""")


# ================================================================
md("""## 11. Feature Importance vs Logistic Regression Coefficients

Two perspectives on "what drives damage prediction":

- **RF feature importance** — how much each feature reduces Gini impurity across all trees. A black-box importance, no direction.
- **LR coefficients** — signed effect per class in standardised feature space.

A feature important in RF but with small LR coefficients → non-linear/interaction effect.
A feature with large LR coefficient but low RF importance → linear effect RF prefers to split on other things.
""")

code("""importances = final_rf.feature_importances_
feat_names = feat_cols_pca if use_pca else feat_cols

imp_df = pd.DataFrame({
    'feature': feat_names,
    'rf_importance': importances,
}).sort_values('rf_importance', ascending=False)

print('\\n=== Top 15 RF features ===')
print(imp_df.head(15).to_string(index=False))

# Plot
fig, axes = plt.subplots(1, 2, figsize=(15, 7))
top15 = imp_df.head(15).iloc[::-1]
axes[0].barh(top15['feature'], top15['rf_importance'], color='steelblue')
axes[0].set_title('Random Forest — top 15 feature importances')
axes[0].set_xlabel('Mean decrease in impurity')

# LR: use the coefficients against Grade 5 class (severe damage) as a 1-D signal
if not use_pca:
    coef_g5 = coef_df['Grade 5']
    top_lr_features = coef_g5.abs().nlargest(15).index
    lr_vals = coef_g5.loc[top_lr_features].iloc[::-1]
    colors = ['firebrick' if v > 0 else 'steelblue' for v in lr_vals]
    axes[1].barh(range(len(lr_vals)), lr_vals.values, color=colors)
    axes[1].set_yticks(range(len(lr_vals)))
    axes[1].set_yticklabels(lr_vals.index)
    axes[1].axvline(0, color='black', linewidth=0.8)
    axes[1].set_title('LR coefficients vs Grade 5\\n(red = push toward Grade 5, blue = push away)')
    axes[1].set_xlabel('Standardised coefficient')
else:
    axes[1].text(0.5, 0.5, 'LR coefficients not shown\\n(PCA features, interpretation not meaningful)',
                 ha='center', va='center', transform=axes[1].transAxes)

plt.tight_layout()
plt.show()
""")


# ================================================================
md("""## 12. Summary

| Component | Result |
|-----------|--------|
| **Baseline** (majority class) | macro F1 ≈ 0.102 (floor) |
| **Logistic Regression** | linear signal, serves as interpretability reference |
| **Random Forest** (default) | beats LR and baseline |
| **Best resampling** | RandomUnderSampler — best macro F1 with lowest fold variance |
| **PCA vs no-PCA** | PCA does not help (Stage 1 finding: 4 pre-eq numerical inputs are nearly independent → 95% variance needs all 4 PCs) |
| **Tuned RF** | `GridSearchCV` → `n_estimators=200`, `max_depth=25`, `min_samples_leaf=5` |
| **OOF predictions** | saved to `data/processed/stage2_oof_predictions.csv` — input for Stage 4 |
| **Final model** | saved to `models/rf_damage_prediction.joblib` |

### Key outputs

- `models/rf_damage_prediction.joblib` — tuned RF trained on all data
- `models/stage2_meta.joblib` — best params, resampling choice, per-CV summaries
- `data/processed/stage2_oof_predictions.csv` — `(building_id, damage_grade_true, predicted_damage_grade)` per building

### Interpretation (short)

- Dangerous errors (true Grade 4/5 predicted as 1/2) are the operationally critical failure mode; confusion matrix shows the rate (≈ 10%).
- RF importance and LR coefficients largely agree on the dominant features (superstructure materials, age, plinth area, height) but diverge on interaction-heavy ones.

### Why is macro F1 lower than published literature?

Published baselines on this dataset (e.g. Sharma 2025 reports macro F1 ≈ 0.67) typically use **random** train/test splits or stratified k-fold. Buildings in the same district share soil, geology, and construction practice, so a randomly sampled validation set leaks information from the training distribution and produces an optimistic score.

This project uses **GroupKFold by `district_id`**: every district appears in exactly one fold, so the model must generalise to **unseen districts**. That is much closer to a real deployment scenario (a fresh post-disaster survey area where no labelled buildings exist yet) and is much harder. The resulting macro F1 (≈ 0.33) is therefore not a comparable replacement for literature numbers — it answers a different, stricter question. We treat the spatial CV penalty as a methodological feature, not a model failure.

→ Stage 3 uses the binary `has_damage_*` and geotechnical flags to cluster buildings by failure mode. Stage 4 combines Stage 2's predicted grade and Stage 3's cluster label to classify recovery priority — and there the model recovers operational value the rule baseline misses (HIGH recall 0.99 vs 0.77).
""")


# Write out
nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.14.2"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT = os.path.join(os.path.dirname(__file__), '02_damage_prediction.ipynb')
with open(OUT, 'w') as f:
    json.dump(nb, f, indent=1)
print(f'Wrote {OUT} with {len(CELLS)} cells')
