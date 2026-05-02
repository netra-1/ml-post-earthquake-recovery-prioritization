"""Stage 1 Data Preparation — standalone runner (same logic as 01_data_preparation.ipynb)"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(__file__))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import joblib
import warnings
warnings.filterwarnings('ignore')

DATA_RAW = '../data/raw/'
DATA_PROCESSED = '../data/processed/'

# ---- 1. Load ----
print("=== 1. Loading raw CSVs ===")
df_structure = pd.read_csv(DATA_RAW + 'csv_building_structure.csv')
df_damage = pd.read_csv(DATA_RAW + 'csv_building_damage_assessment.csv')
df_ownership = pd.read_csv(DATA_RAW + 'csv_building_ownership_and_use.csv')
print(f"Structure:  {df_structure.shape}")
print(f"Damage:     {df_damage.shape}")
print(f"Ownership:  {df_ownership.shape}")

# ---- 2. Merge ----
print("\n=== 2. Merging on building_id ===")
assert set(df_structure['building_id']) == set(df_damage['building_id']) == set(df_ownership['building_id'])
geo_cols = ['district_id', 'vdcmun_id', 'ward_id']
dmg_drop_cols = geo_cols + ['damage_grade', 'technical_solution_proposed']
df_damage_trimmed = df_damage.drop(columns=dmg_drop_cols)
df = df_structure.merge(df_damage_trimmed, on='building_id', how='inner') \
                 .merge(df_ownership.drop(columns=geo_cols), on='building_id', how='inner')
print(f"Merged: {df.shape}")

# ---- 3. EDA prints ----
print("\n=== 3. Numerical feature stats ===")
numerical_cols = ['count_floors_pre_eq', 'count_floors_post_eq', 'age_building',
                  'plinth_area_sq_ft', 'height_ft_pre_eq', 'height_ft_post_eq']
print(df[numerical_cols].describe().round(2))

print("\n=== Target: damage_grade ===")
print(df['damage_grade'].value_counts().sort_index())
print(f"Missing damage_grade: {df['damage_grade'].isna().sum()}")

# ---- 4. Missing values ----
print("\n=== 4. Missing value analysis ===")
struct_miss = df_structure.isnull().sum()
print("Structure missing:")
print(struct_miss[struct_miss > 0])

dmg_miss_pct = (df_damage.isnull().mean() * 100).round(1)
high_miss_dmg = dmg_miss_pct[dmg_miss_pct > 90]
low_miss_dmg = dmg_miss_pct[dmg_miss_pct <= 90]
print(f"\nDamage assessment: {len(high_miss_dmg)} cols >90% missing (structural), {len(low_miss_dmg)} usable cols")

# Drop rows missing damage_grade
df = df.dropna(subset=['damage_grade'])
print(f"\nAfter dropping missing damage_grade: {len(df):,} rows")

# Fill position, plan_configuration
for col in ['position', 'plan_configuration']:
    n = df[col].isna().sum()
    if n > 0:
        df[col] = df[col].fillna(df[col].mode()[0])
        print(f"Filled {n} missing '{col}' with mode")

# ---- 4b. Identify high-missingness columns from merged df ----
dmg_cols_in_merged = [c for c in df_damage_trimmed.columns if c != 'building_id']
dmg_miss_merged = df[dmg_cols_in_merged].isnull().mean() * 100
high_miss = dmg_miss_merged[dmg_miss_merged > 90]
print(f"High-missingness columns to drop from final save: {len(high_miss)}")

# ---- 5. Encoding ----
print("\n=== 5. Encoding ===")
df['damage_grade'] = df['damage_grade'].str.extract(r'(\d)').astype(int)
print(f"damage_grade values: {sorted(df['damage_grade'].unique())}")

for col, order in [('damage_overall_collapse', ['Insignificant/light', 'Moderate-Heavy', 'Severe-Extreme']),
                   ('damage_overall_leaning', ['Insignificant/light', 'Moderate-Heavy', 'Severe-Extreme'])]:
    df[col] = pd.Categorical(df[col], categories=order, ordered=True).codes
    print(f"{col} values: {sorted(df[col].unique())}")

nominal_cols = ['land_surface_condition', 'foundation_type', 'roof_type',
                'ground_floor_type', 'other_floor_type', 'position',
                'plan_configuration', 'legal_ownership_status', 'area_assesed']
print(f"Before OHE: {df.shape[1]} cols")
df = pd.get_dummies(df, columns=nominal_cols, drop_first=False, dtype=int)
print(f"After OHE:  {df.shape[1]} cols")

# Drop leakage
leak_found = [c for c in df.columns if 'condition_post_eq' in c or 'technical_solution_proposed' in c]
df = df.drop(columns=leak_found, errors='ignore')
print(f"Dropped leakage: {leak_found}")
print(f"Shape: {df.shape}")

# Drop unused string damage severity columns (74-90% missing, not used by any stage per plan)
obj_cols = df.select_dtypes(include='object').columns.tolist()
print(f"Dropping {len(obj_cols)} unused string damage detail columns")
df = df.drop(columns=obj_cols)
assert len(df.select_dtypes(include='object').columns) == 0

# ---- 6. Feature engineering ----
print("\n=== 6. Feature engineering ===")
df['ward_building_density'] = df.groupby('ward_id')['building_id'].transform('count')
print(f"ward_building_density: min={df['ward_building_density'].min()}, max={df['ward_building_density'].max()}")

superstructure_cols = [c for c in df.columns if c.startswith('has_superstructure_')]
df['total_superstructure_materials'] = df[superstructure_cols].sum(axis=1)
print(f"total_superstructure_materials: {df['total_superstructure_materials'].value_counts().sort_index().to_dict()}")

# ---- 7. PCA ----
print("\n=== 7. PCA experiment ===")
# Pre-earthquake cols only — post_eq columns leak the target (a collapsed
# building has near-zero post-eq floors/height).
pca_input_cols = ['count_floors_pre_eq', 'age_building',
                  'plinth_area_sq_ft', 'height_ft_pre_eq']
scaler = StandardScaler()
X_pca_scaled = scaler.fit_transform(df[pca_input_cols])
pca_full = PCA(n_components=len(pca_input_cols))
pca_full.fit(X_pca_scaled)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)
for i, (v, c) in enumerate(zip(pca_full.explained_variance_ratio_, cum_var)):
    print(f"  PC{i+1}: {v:.4f} (cumulative: {c:.4f})")
n_components_95 = int(np.argmax(cum_var >= 0.95) + 1)
print(f"Components for 95% variance: {n_components_95}")

pca_95 = PCA(n_components=n_components_95)
X_pca_reduced = pca_95.fit_transform(X_pca_scaled)
pca_col_names = [f'PC{i+1}' for i in range(n_components_95)]

df_pca = df.drop(columns=pca_input_cols).copy()
for i, name in enumerate(pca_col_names):
    df_pca[name] = X_pca_reduced[:, i]
print(f"PCA dataset: {df_pca.shape}, Original: {df.shape}")

joblib.dump(scaler, DATA_PROCESSED + 'pca_scaler.joblib')
joblib.dump(pca_95, DATA_PROCESSED + 'pca_transformer.joblib')

# ---- 8. Feature sets ----
print("\n=== 8. Feature sets ===")
ohe_prefixes = ['land_surface_condition_', 'foundation_type_', 'roof_type_',
                'ground_floor_type_', 'other_floor_type_', 'position_', 'plan_configuration_']
ohe_cols = [c for c in df.columns if any(c.startswith(p) for p in ohe_prefixes)]

stage2_feature_cols = (
    ['count_floors_pre_eq', 'age_building', 'plinth_area_sq_ft', 'height_ft_pre_eq']
    + superstructure_cols + ohe_cols
    + ['ward_building_density', 'total_superstructure_materials']
)
stage2_feature_cols_pca = (
    pca_col_names + superstructure_cols + ohe_cols
    + ['ward_building_density', 'total_superstructure_materials']
)

y = df['damage_grade']
X = df[stage2_feature_cols]
groups = df['district_id']
print(f"Stage 2 features (no PCA): {X.shape[1]}")
print(f"Stage 2 features (PCA):    {len(stage2_feature_cols_pca)}")

# ---- 9. GroupKFold ----
print("\n=== 9. GroupKFold CV ===")
gkf = GroupKFold(n_splits=5)
print(f"Unique districts: {groups.nunique()}")
cv_splits = list(gkf.split(X, y, groups))
for fold, (tr, va) in enumerate(cv_splits):
    print(f"  Fold {fold+1}: train={len(tr):,} | val={len(va):,}")
joblib.dump(cv_splits, DATA_PROCESSED + 'cv_splits_groupkfold.joblib')

# ---- 10. Resampling demo ----
print("\n=== 10. Resampling strategies ===")
tr0, _ = cv_splits[0]
X_tr, y_tr = X.iloc[tr0], y.iloc[tr0]
print(f"Original (fold 1): {len(y_tr):,}")

X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_tr, y_tr)
print(f"SMOTE:             {len(y_sm):,}")

X_un, y_un = RandomUnderSampler(random_state=42).fit_resample(X_tr, y_tr)
print(f"Undersampling:     {len(y_un):,}")

# ---- 11. Save ----
print("\n=== 11. Saving outputs ===")
high_miss_cols = list(high_miss.index)
df_save = df.drop(columns=[c for c in high_miss_cols if c in df.columns])
df_pca_save = df_pca.drop(columns=[c for c in high_miss_cols if c in df_pca.columns])

df_save.to_csv(DATA_PROCESSED + 'df_merged_clean.csv', index=False)
df_pca_save.to_csv(DATA_PROCESSED + 'df_merged_clean_pca.csv', index=False)
joblib.dump(stage2_feature_cols, DATA_PROCESSED + 'stage2_feature_cols.joblib')
joblib.dump(stage2_feature_cols_pca, DATA_PROCESSED + 'stage2_feature_cols_pca.joblib')

print(f"df_merged_clean.csv:     {df_save.shape}")
print(f"df_merged_clean_pca.csv: {df_pca_save.shape}")
print("\nStage 1 complete!")
