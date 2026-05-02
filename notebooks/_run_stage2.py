"""Stage 2 runner: mirror of 02_damage_prediction.ipynb.

Produces:
  - models/rf_damage_prediction.joblib
  - models/stage2_meta.joblib
  - data/processed/stage2_oof_predictions.csv
  - figures saved to notebooks/figures/ (used by the notebook)

Run once; artifacts are reused by the notebook.
"""
import os, sys, time, json, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(__file__))

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.metrics import (
    f1_score, precision_score, recall_score, classification_report,
    confusion_matrix, roc_auc_score, accuracy_score
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

sns.set_theme(style='whitegrid')

DATA_PROCESSED = '../data/processed/'
MODELS_DIR = '../models/'
FIG_DIR = './figures/'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
RANDOM_STATE = 42


# ================================================================
# 1. Load
print('=== 1. Load processed data ===')
df = pd.read_csv(DATA_PROCESSED + 'df_merged_clean.csv')
df_pca = pd.read_csv(DATA_PROCESSED + 'df_merged_clean_pca.csv')
feat_cols = joblib.load(DATA_PROCESSED + 'stage2_feature_cols.joblib')
feat_cols_pca = joblib.load(DATA_PROCESSED + 'stage2_feature_cols_pca.joblib')
cv_splits = joblib.load(DATA_PROCESSED + 'cv_splits_groupkfold.joblib')
y = df['damage_grade'].to_numpy()
groups = df['district_id'].to_numpy()
X = df[feat_cols].to_numpy(dtype=np.float32)
X_pca = df_pca[feat_cols_pca].to_numpy(dtype=np.float32)
print(f'df={df.shape}, X={X.shape}, X_pca={X_pca.shape}')
print(f'classes: {sorted(np.unique(y))}')
print(f'Class counts: {pd.Series(y).value_counts().sort_index().to_dict()}')


# ================================================================
# helper
def evaluate_per_fold(fit_fn, X, y, groups, cv_splits, label, needs_proba=True):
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
            try:
                metrics['auc_ovr'].append(roc_auc_score(y_va, est.predict_proba(X_va),
                                                        multi_class='ovr', average='macro'))
            except ValueError:
                metrics['auc_ovr'].append(np.nan)
        else:
            metrics['auc_ovr'].append(np.nan)
        print(f'  [{label}] fold {i+1}: f1_macro={metrics["f1_macro"][-1]:.3f}  '
              f'acc={metrics["acc"][-1]:.3f}  auc_ovr={metrics["auc_ovr"][-1]:.3f}  t={fit_time:.1f}s')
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


# ================================================================
# 2. Baseline
print('\n=== 2. Baseline (majority class) ===')
_, baseline_summary = evaluate_per_fold(
    lambda Xtr, ytr: DummyClassifier(strategy='most_frequent').fit(Xtr, ytr),
    X, y, groups, cv_splits, 'baseline', needs_proba=False)
print(f'Baseline: f1_macro={baseline_summary["f1_macro_mean"]:.3f}  acc={baseline_summary["acc_mean"]:.3f}')


# ================================================================
# 3. Logistic Regression
print('\n=== 3. Logistic Regression (interpretability) ===')
def make_lr_pipeline():
    # sklearn 1.8 uses multinomial automatically for multi-class targets (lbfgs solver)
    return Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(
            penalty='l2', C=1.0, solver='lbfgs',
            max_iter=500, random_state=RANDOM_STATE, n_jobs=-1)),
    ])

_, lr_summary = evaluate_per_fold(
    lambda Xtr, ytr: make_lr_pipeline().fit(Xtr, ytr),
    X, y, groups, cv_splits, 'LR_none_noPCA')
print(f'LR: f1_macro={lr_summary["f1_macro_mean"]:.3f}  '
      f'acc={lr_summary["acc_mean"]:.3f}  auc_ovr={lr_summary["auc_ovr_mean"]:.3f}')

# Fit on fold-1 for coefficients
tr0, _ = cv_splits[0]
lr_fit = make_lr_pipeline().fit(X[tr0], y[tr0])
coefs = lr_fit.named_steps['lr'].coef_
classes = lr_fit.named_steps['lr'].classes_
coef_df = pd.DataFrame(coefs.T, index=feat_cols, columns=[f'Grade {c}' for c in classes])
coef_df.to_csv(FIG_DIR + 'lr_coefficients.csv')

print('\nTop 5 positive drivers per grade:')
for g in coef_df.columns:
    print(f'\n  {g}:')
    for feat, val in coef_df[g].nlargest(5).items():
        print(f'    {val:+.3f}  {feat}')

# Heatmap
coef_range = coef_df.max(axis=1) - coef_df.min(axis=1)
top_discriminating = coef_range.nlargest(15).index
fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(coef_df.loc[top_discriminating], annot=True, fmt='.2f',
            center=0, cmap='RdBu_r', ax=ax, cbar_kws={'label': 'Standardised coefficient'})
ax.set_title('LR coefficients: top 15 discriminating features\n(positive = pushes toward that grade)')
ax.set_xlabel('Damage grade')
plt.tight_layout()
plt.savefig(FIG_DIR + 'lr_coefficients_heatmap.png', dpi=120, bbox_inches='tight')
plt.close()
print('saved lr_coefficients_heatmap.png')


# ================================================================
# 4. RF baseline
print('\n=== 4. RF baseline ===')
def make_rf(n_estimators=200, max_depth=20, min_samples_leaf=5):
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        n_jobs=-1, random_state=RANDOM_STATE)

_, rf_base_summary = evaluate_per_fold(
    lambda Xtr, ytr: make_rf().fit(Xtr, ytr),
    X, y, groups, cv_splits, 'RF_none_noPCA')
print(f'RF baseline: f1_macro={rf_base_summary["f1_macro_mean"]:.3f}  '
      f'acc={rf_base_summary["acc_mean"]:.3f}  auc_ovr={rf_base_summary["auc_ovr_mean"]:.3f}')


# ================================================================
# 5. Resampling comparison
print('\n=== 5. Resampling comparison ===')
def fit_with_resampling(Xtr, ytr, strategy):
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
resampling_results['none'] = rf_base_summary  # reuse

for strat in ['smote', 'under']:
    print(f'\n-- RF + {strat} --')
    _, summ = evaluate_per_fold(
        lambda Xtr, ytr, s=strat: fit_with_resampling(Xtr, ytr, s),
        X, y, groups, cv_splits, f'RF_{strat}_noPCA')
    resampling_results[strat] = summ

print('\n=== Resampling comparison summary ===')
sdf = pd.DataFrame(resampling_results).T[
    ['f1_macro_mean','f1_macro_std','acc_mean','prec_macro_mean',
     'rec_macro_mean','auc_ovr_mean','fit_time_mean']].round(3)
sdf.index.name = 'resampling'
print(sdf)

# Per-class F1 plot
fig, ax = plt.subplots(figsize=(10, 5))
class_labels = [1,2,3,4,5]
strategies = ['none','smote','under']
width = 0.25
x = np.arange(len(class_labels))
for i, s in enumerate(strategies):
    vals = resampling_results[s]['f1_per_class_mean']
    ax.bar(x+(i-1)*width, vals, width, label=s)
ax.set_xticks(x)
ax.set_xticklabels([f'Grade {g}' for g in class_labels])
ax.set_ylabel('F1 (fold-mean)')
ax.set_title('Per-class F1 by resampling strategy (RF, no-PCA)')
ax.legend(title='Resampling')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR + 'resampling_per_class_f1.png', dpi=120, bbox_inches='tight')
plt.close()

best_resampling = max(resampling_results, key=lambda k: resampling_results[k]['f1_macro_mean'])
print(f'\nWinning resampling: {best_resampling}')


# ================================================================
# 6. PCA comparison
print(f'\n=== 6. PCA vs no-PCA (RF + {best_resampling}) ===')
_, pca_summ = evaluate_per_fold(
    lambda Xtr, ytr, s=best_resampling: fit_with_resampling(Xtr, ytr, s),
    X_pca, y, groups, cv_splits, f'RF_{best_resampling}_PCA')

compare_df = pd.DataFrame({
    'no-PCA': resampling_results[best_resampling],
    'PCA':    pca_summ,
}).T[['f1_macro_mean','acc_mean','prec_macro_mean','rec_macro_mean','auc_ovr_mean','fit_time_mean']].round(3)
compare_df.index.name = 'feature_set'
print(compare_df)

use_pca = pca_summ['f1_macro_mean'] > resampling_results[best_resampling]['f1_macro_mean']
print(f'Better: {"PCA" if use_pca else "no-PCA"}')


# ================================================================
# 7. GridSearchCV
print(f'\n=== 7. GridSearchCV (winner: {best_resampling}, {"PCA" if use_pca else "no-PCA"}) ===')
tr0, _ = cv_splits[0]
X_train_tune = X_pca[tr0] if use_pca else X[tr0]
y_train_tune = y[tr0]
g_train_tune = groups[tr0]

if best_resampling == 'smote':
    X_tune, y_tune = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train_tune, y_train_tune)
    inner_cv = list(KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE).split(X_tune, y_tune))
elif best_resampling == 'under':
    X_tune, y_tune = RandomUnderSampler(random_state=RANDOM_STATE).fit_resample(X_train_tune, y_train_tune)
    inner_cv = list(KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE).split(X_tune, y_tune))
else:
    X_tune, y_tune = X_train_tune, y_train_tune
    inner_cv = list(GroupKFold(n_splits=3).split(X_tune, y_tune, g_train_tune))

param_grid = {
    'n_estimators':     [100, 200],
    'max_depth':        [15, 25],
    'min_samples_leaf': [5, 10],
}
gs = GridSearchCV(
    RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE),
    param_grid, cv=inner_cv, scoring='f1_macro', n_jobs=1, verbose=0)
t0 = time.time()
gs.fit(X_tune, y_tune)
print(f'GridSearch time: {time.time()-t0:.1f}s')
print(f'Best params: {gs.best_params_}')
print(f'Best inner-CV f1_macro: {gs.best_score_:.3f}')
best_params = gs.best_params_


# ================================================================
# 8. Tuned RF outer eval + final fit
print(f'\n=== 8. Tuned RF outer CV + final model ===')
def fit_tuned(Xtr, ytr):
    if best_resampling == 'smote':
        Xr, yr = SMOTE(random_state=RANDOM_STATE).fit_resample(Xtr, ytr)
    elif best_resampling == 'under':
        Xr, yr = RandomUnderSampler(random_state=RANDOM_STATE).fit_resample(Xtr, ytr)
    else:
        Xr, yr = Xtr, ytr
    return RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE, **best_params).fit(Xr, yr)

X_final = X_pca if use_pca else X
_, tuned_summary = evaluate_per_fold(fit_tuned, X_final, y, groups, cv_splits, 'RF_tuned')
print(f'Tuned RF: f1_macro={tuned_summary["f1_macro_mean"]:.3f}  '
      f'acc={tuned_summary["acc_mean"]:.3f}  auc_ovr={tuned_summary["auc_ovr_mean"]:.3f}')

# Final fit on all data
if best_resampling == 'smote':
    Xa, ya = SMOTE(random_state=RANDOM_STATE).fit_resample(X_final, y)
elif best_resampling == 'under':
    Xa, ya = RandomUnderSampler(random_state=RANDOM_STATE).fit_resample(X_final, y)
else:
    Xa, ya = X_final, y

print(f'Training final model on {Xa.shape[0]:,} rows...')
t0 = time.time()
final_rf = RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE, **best_params).fit(Xa, ya)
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
print('Saved model + meta.')


# ================================================================
# 9. OOF predictions
print('\n=== 9. Out-of-fold predictions ===')
oof_pred = np.full(len(y), -1, dtype=np.int64)
for i, (tr, va) in enumerate(cv_splits):
    X_tr, y_tr = X_final[tr], y[tr]
    if best_resampling == 'smote':
        X_tr, y_tr = SMOTE(random_state=RANDOM_STATE).fit_resample(X_tr, y_tr)
    elif best_resampling == 'under':
        X_tr, y_tr = RandomUnderSampler(random_state=RANDOM_STATE).fit_resample(X_tr, y_tr)
    t0 = time.time()
    rf = RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE, **best_params).fit(X_tr, y_tr)
    oof_pred[va] = rf.predict(X_final[va])
    print(f'  fold {i+1}: train={len(tr):,} val={len(va):,} t={time.time()-t0:.1f}s')

assert (oof_pred != -1).all()
oof_f1 = f1_score(y, oof_pred, average='macro')
oof_acc = accuracy_score(y, oof_pred)
print(f'OOF: f1_macro={oof_f1:.3f}  acc={oof_acc:.3f}')

oof_df = pd.DataFrame({
    'building_id': df['building_id'],
    'damage_grade_true': y,
    'predicted_damage_grade': oof_pred,
})
oof_df.to_csv(DATA_PROCESSED + 'stage2_oof_predictions.csv', index=False)
print(f'Saved OOF: {oof_df.shape}')


# ================================================================
# 10. Confusion matrix
print('\n=== 10. Confusion matrix ===')
cm = confusion_matrix(y, oof_pred, labels=[1,2,3,4,5])
cm_df = pd.DataFrame(cm, index=[f'True G{i}' for i in range(1,6)],
                         columns=[f'Pred G{i}' for i in range(1,6)])
print(cm_df)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(cm_df, annot=True, fmt=',d', cmap='Blues', ax=axes[0])
axes[0].set_title('Confusion matrix — counts')
cm_norm = cm / cm.sum(axis=1, keepdims=True)
sns.heatmap(pd.DataFrame(cm_norm, index=cm_df.index, columns=cm_df.columns),
            annot=True, fmt='.2f', cmap='Blues', ax=axes[1])
axes[1].set_title('Row-normalised (recall per true class)')
plt.tight_layout()
plt.savefig(FIG_DIR + 'confusion_matrix.png', dpi=120, bbox_inches='tight')
plt.close()

danger = np.isin(y,[4,5]) & np.isin(oof_pred,[1,2])
offby1 = (np.abs(y - oof_pred) == 1)
exact  = (y == oof_pred)
bigmm  = (np.abs(y - oof_pred) >= 2)
print(f'  exact:              {exact.sum():>8,} ({exact.mean()*100:.1f}%)')
print(f'  off-by-one:         {offby1.sum():>8,} ({offby1.mean()*100:.1f}%)')
print(f'  off-by>=2:          {bigmm.sum():>8,} ({bigmm.mean()*100:.1f}%)')
print(f'  dangerous (4/5→1/2):{danger.sum():>8,} '
      f'({danger.sum()/np.isin(y,[4,5]).sum()*100:.2f}% of true 4/5)')


# ================================================================
# 11. Feature importance
print('\n=== 11. Feature importance vs LR coefficients ===')
importances = final_rf.feature_importances_
feat_names = feat_cols_pca if use_pca else feat_cols
imp_df = pd.DataFrame({'feature': feat_names, 'rf_importance': importances}) \
           .sort_values('rf_importance', ascending=False)
imp_df.to_csv(FIG_DIR + 'rf_feature_importance.csv', index=False)
print('Top 15 RF features:')
print(imp_df.head(15).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(15, 7))
top15 = imp_df.head(15).iloc[::-1]
axes[0].barh(top15['feature'], top15['rf_importance'], color='steelblue')
axes[0].set_title('Random Forest — top 15 feature importances')
axes[0].set_xlabel('Mean decrease in impurity')

if not use_pca:
    coef_g5 = coef_df['Grade 5']
    top_lr = coef_g5.abs().nlargest(15).index
    lr_vals = coef_g5.loc[top_lr].iloc[::-1]
    colors = ['firebrick' if v>0 else 'steelblue' for v in lr_vals]
    axes[1].barh(range(len(lr_vals)), lr_vals.values, color=colors)
    axes[1].set_yticks(range(len(lr_vals)))
    axes[1].set_yticklabels(lr_vals.index)
    axes[1].axvline(0, color='black', linewidth=0.8)
    axes[1].set_title('LR coefficients vs Grade 5\n(red=push toward Grade 5, blue=push away)')
    axes[1].set_xlabel('Standardised coefficient')
else:
    axes[1].text(0.5, 0.5, 'LR not shown (PCA features)', ha='center', va='center',
                 transform=axes[1].transAxes)

plt.tight_layout()
plt.savefig(FIG_DIR + 'feature_importance_vs_lr.png', dpi=120, bbox_inches='tight')
plt.close()

print('\n=== Stage 2 runner complete ===')
print(f'Best config: {best_resampling} resampling, {"PCA" if use_pca else "no-PCA"}, params={best_params}')
print(f'Tuned OOF f1_macro={oof_f1:.3f}, acc={oof_acc:.3f}')
