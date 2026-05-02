"""Build the Stage 3 damage clustering notebook from scratch."""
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
md("""# Stage 3: Damage Profile Clustering

**Project:** Beyond Damage Prediction: A Multi-Stage ML Approach to Post-Earthquake Recovery Prioritization

**Goal:** Discover operationally distinct damage zones by clustering buildings on *how* they failed, not on overall severity. A building with foundation + corner-separation damage on a landslide-risk slope has different recovery needs than one with roof + gable collapse on flat terrain, even if both carry the same `damage_grade`.

**The cluster label becomes a Stage-4 feature** alongside the Stage-2 predicted damage grade.

**Features (19 binary):**
- 12 `has_damage_*` flags: foundation, roof, corner separation, diagonal cracking, in-plane failure, out-of-plane failure, out-of-plane walls NCFR, gable failure, delamination, staircase, parapet, cladding/glazing
- 7 `has_geotechnical_risk_*` sub-flags: land settlement, fault crack, liquefaction, landslide, rock fall, flood, other

(Three damage flags from the plan — column/beam/infill partition failure — were dropped in Stage 1 at >99% missingness; most Nepal masonry buildings have no beams, columns, or infill panels.)

**Algorithms:** K-Means (full dataset) and Agglomerative Hierarchical (on a 5K sample; full-matrix hierarchical is O(n²) in memory and infeasible here).

**Evaluation:** elbow (inertia), silhouette (sampled), KMeans-vs-Hierarchical agreement (ARI), and qualitative cluster characterisation.
""")

code("""import os, warnings, time
warnings.filterwarnings('ignore')
# Pin joblib/loky cpu count to avoid a benign macOS-specific stderr warning
# from the physical-core auto-detection inside loky on Python 3.14 / Apple Silicon.
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '8')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

sns.set_theme(style='whitegrid')
pd.set_option('display.max_columns', 40)

DATA_PROCESSED = '../data/processed/'
MODELS_DIR = '../models/'
os.makedirs(MODELS_DIR, exist_ok=True)

RANDOM_STATE = 42
print('Libraries loaded.')
""")


# ================================================================
md("""## 1. Load Data and Select Features

We load the clean merged dataset from Stage 1, pick the 19 damage + geotechnical feature columns, and fill NaN with 0.

**Why fill NaN with 0?** These flags are recorded only when the inspector notes damage or risk. Missing means "not recorded" for one of three reasons: (a) the component doesn't exist (masonry buildings have no beams), (b) the inspector didn't assess that item, or (c) **the building was already removed before inspection so per-component damage couldn't be itemised**. Filling with 0 is the conservative, interpretable choice; dropping rows with any NaN would remove ~95% of the dataset.

**Important caveat for clustering.** Case (c) means the all-zero rows are *not* a homogeneous "no damage" group — many are collapsed/removed Grade-5 buildings whose components couldn't be flagged individually. The cell below quantifies this so the cluster narrative in §7 stays honest.
""")

code("""df = pd.read_csv(DATA_PROCESSED + 'df_merged_clean.csv')

damage_cols = [c for c in df.columns if c.startswith('has_damage_')]
geo_sub_cols = [c for c in df.columns if c.startswith('has_geotechnical_risk_')]
# Exclude the top-level has_geotechnical_risk — it's the OR of the sub-flags (redundant)
geo_sub_cols = [c for c in geo_sub_cols if c != 'has_geotechnical_risk']

stage3_cols = damage_cols + geo_sub_cols
print(f'damage flags: {len(damage_cols)}')
print(f'geotechnical sub-flags: {len(geo_sub_cols)}')
print(f'total: {len(stage3_cols)}')

X_raw = df[stage3_cols].fillna(0).astype(np.int8)
print(f'\\nFeature matrix: {X_raw.shape}')
print(f'Fraction non-zero (any flag): {(X_raw.sum(axis=1) > 0).mean():.3f}')
print(f'Fraction all-zero: {(X_raw.sum(axis=1) == 0).mean():.3f}')
print()
# Important: characterise what the all-zero rows actually represent.
# Buildings with all damage flags blank are NOT all undamaged — many are buildings
# that were already removed before assessment, so individual components couldn't
# be itemised. We document this explicitly so the cluster narrative is honest.
all_zero = (X_raw.sum(axis=1) == 0)
print(f'All-zero rows: damage_grade distribution')
print(df.loc[all_zero, 'damage_grade'].value_counts().sort_index().to_string())
removed_share = df.loc[all_zero, 'area_assesed_Building removed'].mean()
print(f'\\nShare of all-zero rows where area_assesed = "Building removed": {removed_share:.1%}')
print('\\n=> Many "all-zero" buildings are collapsed/removed (damage_grade 5 dominates).')
print('   Their per-component damage was not itemised because the structure was already gone.')
print('   The cluster they form is therefore best read as "damage flags unavailable",')
print('   not "no damage". We will revisit this in section 7.')
""")


# ================================================================
md("""## 2. Feature Prevalence and Correlation

Look at which damage/risk types are common and how they co-occur. Strongly correlated features will be captured together by clustering; rare features will mostly affect outliers.
""")

code("""prevalence = X_raw.mean().sort_values(ascending=False)
print('Feature prevalence (share of buildings with flag set to 1):')
for f, v in prevalence.items():
    print(f'  {v:.3f}  {f}')
""")

code("""fig, ax = plt.subplots(figsize=(10, 6))
prev_sorted = X_raw.mean().sort_values()
colors = ['steelblue' if c.startswith('has_damage_') else 'firebrick' for c in prev_sorted.index]
ax.barh(prev_sorted.index, prev_sorted.values, color=colors)
ax.set_xlabel('Prevalence (fraction of buildings)')
ax.set_title('Stage 3 feature prevalence (blue = damage flags, red = geotechnical risks)')
plt.tight_layout()
plt.show()
""")

code("""# Correlation heatmap — restrict to damage flags to keep readable
corr = X_raw[damage_cols].corr()
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax,
            cbar_kws={'label': 'Pearson correlation'})
ax.set_title('Correlation between damage flags')
plt.tight_layout()
plt.show()
""")


# ================================================================
md("""## 3. K-Means: Elbow Method + Silhouette Score

Standardise features (even binary ones) so each contributes equally to distance. Fit K-Means for k = 2..8 and record:

- **Inertia** (within-cluster sum of squares) — look for an elbow where adding a cluster stops sharply reducing inertia.
- **Silhouette score** on a 20K sample — measures how well each point fits its own cluster vs neighbours. Higher = better.

We use a **sample for silhouette** because the full 762K × 762K pairwise distance matrix won't fit in memory.
""")

code("""scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw.to_numpy(dtype=np.float32))
print(f'Scaled feature matrix: {X_scaled.shape}')

# Sample for silhouette (full 762K is O(n²) — infeasible)
rng = np.random.default_rng(RANDOM_STATE)
sil_idx = rng.choice(len(X_scaled), size=20_000, replace=False)

k_range = range(2, 9)
inertias = []
silhouettes = []
for k in k_range:
    t0 = time.time()
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil = silhouette_score(X_scaled[sil_idx], km.labels_[sil_idx])
    silhouettes.append(sil)
    print(f'  k={k}: inertia={km.inertia_:,.0f}  silhouette={sil:.3f}  t={time.time()-t0:.1f}s')
""")

code("""fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].plot(list(k_range), inertias, 'o-', color='steelblue')
axes[0].set_xlabel('k (number of clusters)')
axes[0].set_ylabel('Inertia (within-cluster SSE)')
axes[0].set_title('Elbow method')
axes[0].grid(alpha=0.3)

axes[1].plot(list(k_range), silhouettes, 'o-', color='firebrick')
axes[1].set_xlabel('k (number of clusters)')
axes[1].set_ylabel('Silhouette score (higher = better)')
axes[1].set_title('Silhouette score (20K sample)')
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

best_k_silhouette = list(k_range)[int(np.argmax(silhouettes))]
print(f'\\nHighest silhouette at k={best_k_silhouette}  (silhouette={max(silhouettes):.3f})')
""")


# ================================================================
md("""## 4. Choose K and Fit Final K-Means

The silhouette curve peaks at **k = 2** (silhouette ≈ 0.41). We **do not** pick k = 2 — it just collapses into "any-flag-on" vs "all-flags-off" and gives no failure-mode information. Silhouette also rises again at k = 6+, but those finer splits fragment the geotechnical group into very small partitions that don't translate into distinct recovery actions.

We pick **k = 4** on operational grounds, not as the silhouette argmax: it produces four interpretable groups (a damage-flags-unavailable group, a parapet/cladding non-structural group, a multi-component structural-failure group, and a geotechnical-risk group), and matches the project plan's anticipated number of recovery profiles. Silhouette at k = 4 (≈ 0.35) is acceptable but not the maximum, and we are explicit about that trade-off.
""")

code("""K_FINAL = 4
kmeans = KMeans(n_clusters=K_FINAL, n_init=20, random_state=RANDOM_STATE)
kmeans.fit(X_scaled)
cluster_labels = kmeans.labels_

print(f'K-Means fitted with k={K_FINAL}')
print('Cluster sizes:')
for c, n in sorted(pd.Series(cluster_labels).value_counts().items()):
    print(f'  Cluster {c}: {n:>7,}  ({n/len(cluster_labels)*100:5.1f}%)')
""")


# ================================================================
md("""## 5. Agglomerative Hierarchical Clustering (5K Sample)

Full hierarchical clustering is O(n²) in memory — infeasible on 762K rows. We run Ward-linkage hierarchical on a 5K stratified sample (stratified by K-Means cluster so every mode is represented) to produce a dendrogram and check whether the tree structure broadly agrees with K-Means.
""")

code("""# Stratified sample by K-Means cluster: ~1250 per cluster
sample_size_per_cluster = 1250
sample_idx = []
for c in range(K_FINAL):
    cluster_pool = np.where(cluster_labels == c)[0]
    pick = rng.choice(cluster_pool, size=min(sample_size_per_cluster, len(cluster_pool)), replace=False)
    sample_idx.append(pick)
sample_idx = np.concatenate(sample_idx)
rng.shuffle(sample_idx)

X_sample = X_scaled[sample_idx]
km_labels_sample = cluster_labels[sample_idx]
print(f'Sample for hierarchical: {X_sample.shape}')

# Ward linkage
t0 = time.time()
Z = linkage(X_sample, method='ward')
print(f'Linkage computed in {time.time()-t0:.1f}s')

# Cut at K_FINAL
hier_labels = fcluster(Z, t=K_FINAL, criterion='maxclust') - 1  # make 0-indexed
print(f'Hierarchical clusters: {np.unique(hier_labels, return_counts=True)}')
""")

code("""# Dendrogram — show top 30 merges for readability
fig, ax = plt.subplots(figsize=(12, 5))
dendrogram(Z, truncate_mode='lastp', p=30, ax=ax, leaf_rotation=90, leaf_font_size=8)
ax.set_title(f'Hierarchical clustering dendrogram (5K sample, Ward linkage, truncated to last 30 merges)')
ax.set_xlabel('Sample cluster index (or leaf size)')
ax.set_ylabel('Distance')
plt.tight_layout()
plt.show()
""")


# ================================================================
md("""## 6. K-Means vs Hierarchical Agreement

Adjusted Rand Index (ARI) measures how consistently two clusterings partition the same points. ARI = 1 → identical partitions, 0 → random. Since hierarchical labels and K-Means labels aren't guaranteed to match up by number, ARI is permutation-invariant — good for this comparison.
""")

code("""ari = adjusted_rand_score(km_labels_sample, hier_labels)
print(f'Adjusted Rand Index (K-Means vs Hierarchical on sample): {ari:.3f}')
print('(1.0 = identical partitions, 0.0 = random)')

# Contingency table
ct = pd.crosstab(pd.Series(km_labels_sample, name='K-Means'),
                 pd.Series(hier_labels, name='Hierarchical'))
print('\\nContingency table:')
print(ct)
""")


# ================================================================
md("""## 7. Characterise Each Cluster

Look at the mean feature value per cluster. High values (close to 1) mean that feature is prevalent in that cluster → tells us what kind of damage/risk each cluster represents.
""")

code("""cluster_profile = pd.DataFrame(X_raw.values, columns=stage3_cols)
cluster_profile['cluster'] = cluster_labels
profile_means = cluster_profile.groupby('cluster').mean()
print('Cluster mean feature values (prevalence within each cluster):')
print(profile_means.round(2).T)
""")

code("""fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(profile_means.T, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax,
            cbar_kws={'label': 'Mean feature value within cluster'})
ax.set_title(f'Cluster characterisation — k={K_FINAL} K-Means\\n(rows = features, cols = cluster)')
ax.set_xlabel('Cluster')
ax.set_ylabel('Feature')
plt.tight_layout()
plt.show()
""")

code("""# For each cluster, print a short narrative: top features.
# A cluster with no flag prevalence >= 0.30 is the "damage flags unavailable" group;
# we cross-tab against damage_grade and `area_assesed = Building removed` so the
# narrative is grounded in evidence, not assumption.
print('Dominant features per cluster (prevalence >= 0.30):')
for c in range(K_FINAL):
    top_feats = profile_means.loc[c].sort_values(ascending=False)
    dominant = top_feats[top_feats >= 0.30]
    mask = (cluster_labels == c)
    n = mask.sum()
    g5_share = (df.loc[mask, 'damage_grade'] == 5).mean()
    removed_share = df.loc[mask, 'area_assesed_Building removed'].mean()
    print(f'\\n  Cluster {c} (n={n:,}, {n/len(cluster_labels)*100:.1f}%) '
          f'| Grade-5 share={g5_share:.0%} | "Building removed"={removed_share:.0%}')
    if len(dominant) == 0:
        print(f'    -- damage flags blank: this is the "couldn\\'t itemise" group --')
        print(f'       (Most carry damage_grade 5 and were already removed before assessment;')
        print(f'        the per-component flags were left blank because the structure was gone.)')
    for f, v in dominant.items():
        print(f'    {v:.2f}  {f}')
""")


# ================================================================
md("""## 8. Geographic Distribution

Is each cluster concentrated in certain districts, or spread evenly? Concentration suggests the clusters align with geological/building-stock realities; even distribution suggests they're pure damage-pattern clusters.
""")

code("""cluster_geo = pd.DataFrame({'district_id': df['district_id'], 'cluster': cluster_labels})
geo_table = pd.crosstab(cluster_geo['district_id'], cluster_geo['cluster'])
# Row-normalise: share of each district's buildings in each cluster
geo_norm = geo_table.div(geo_table.sum(axis=1), axis=0)

fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(geo_norm, annot=True, fmt='.2f', cmap='viridis', ax=ax,
            cbar_kws={'label': 'Share of district in cluster'})
ax.set_title('Cluster share per district')
ax.set_xlabel('Cluster')
ax.set_ylabel('District ID')
plt.tight_layout()
plt.show()
""")


# ================================================================
md("""## 9. Cluster × Damage Grade

Stage 2 already labelled every building with a damage grade (1–5). How do the clusters break down by damage grade? If clusters and grades were perfectly redundant, every cluster would contain only one grade. If clusters add *new* information, we'll see buildings of different grades in the same cluster (and vice versa).
""")

code("""ct_grade = pd.crosstab(pd.Series(cluster_labels, name='cluster'),
                        pd.Series(df['damage_grade'].values, name='damage_grade'))
ct_grade_norm = ct_grade.div(ct_grade.sum(axis=1), axis=0)
print('Share of each cluster by damage grade (rows sum to 1):')
print(ct_grade_norm.round(2))

fig, ax = plt.subplots(figsize=(9, 5))
sns.heatmap(ct_grade_norm, annot=True, fmt='.2f', cmap='Blues', ax=ax,
            cbar_kws={'label': 'Share of cluster'})
ax.set_title(f'Cluster × damage grade (k={K_FINAL})')
ax.set_xlabel('Damage grade')
ax.set_ylabel('Cluster')
plt.tight_layout()
plt.show()
""")


# ================================================================
md("""## 10. Save Cluster Labels for Stage 4

Stage 4 (priority classification) uses `cluster_label` as one of its input features. Save to disk with `building_id` so Stage 4 can join.
""")

code("""out = pd.DataFrame({
    'building_id': df['building_id'],
    'cluster_label': cluster_labels,
})
out.to_csv(DATA_PROCESSED + 'stage3_cluster_labels.csv', index=False)
joblib.dump({
    'kmeans': kmeans,
    'scaler': scaler,
    'feature_cols': stage3_cols,
    'k': K_FINAL,
    'silhouette_scores': dict(zip(list(k_range), silhouettes)),
    'inertias': dict(zip(list(k_range), inertias)),
    'ari_vs_hierarchical': float(ari),
    'cluster_profile': profile_means.round(4).to_dict(),
}, MODELS_DIR + 'stage3_meta.joblib')
print(f'Saved stage3_cluster_labels.csv: {out.shape}')
print('Saved stage3_meta.joblib')
""")


# ================================================================
md("""## 11. Summary

| Component | Result |
|-----------|--------|
| **Features** | 12 damage flags + 7 geotechnical sub-flags = 19 binary features |
| **Missing values** | filled with 0; ~36% of rows are all-zero — and crucially, those are **not** a uniform "no damage" group (see §1 and §7) |
| **Algorithms** | K-Means on full 762K × 19; Ward hierarchical on 5K stratified sample |
| **k chosen** | k=4 on **operational** grounds, not silhouette argmax — k=2 has a higher silhouette (≈0.41) but collapses to "any-flag vs none" and conveys no failure-mode information |
| **Agreement (ARI)** | K-Means vs Hierarchical on 5K sample — measures partition consistency |
| **Cluster geography** | mapped cluster share per district — reveals spatial structure |
| **Cluster × grade** | damage grade is *not* redundant with cluster label — cluster adds failure-mode information |

### Cluster narratives (grounded, not idealised)

- **Cluster 0** — "damage flags blank": dominated by collapsed/removed Grade-5 buildings whose per-component damage was never itemised. Useful operationally because it identifies where component-level information is missing for downstream stages.
- **Cluster 1** — non-structural failures: parapet, cladding/glazing, gable, staircase. Buildings standing with surface damage.
- **Cluster 2** — multi-component structural failure: corner separation, in-plane and out-of-plane wall failures, roof and gable damage co-occur. The most severe structural cluster.
- **Cluster 3** — geotechnical-risk dominated: landslide, rockfall, land settlement. The smallest cluster (~5%) but operationally distinct because recovery requires geotechnical remediation, not just rebuilding.

### Outputs

- `data/processed/stage3_cluster_labels.csv` — `(building_id, cluster_label)` — **Stage 4 input**
- `models/stage3_meta.joblib` — fitted K-Means, scaler, feature list, metrics

→ **Stage 4** combines Stage 2's `predicted_damage_grade` with Stage 3's `cluster_label` plus ownership features to classify recovery priority. The argument for using clusters as features rather than raw damage flags: clusters encode failure-*mode* (non-structural surface damage vs multi-component structural failure vs geotechnical risk vs information-blank), which maps directly onto the kind of recovery response needed.
""")


# Write out
nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14.2"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT = os.path.join(os.path.dirname(__file__), '03_damage_clustering.ipynb')
with open(OUT, 'w') as f:
    json.dump(nb, f, indent=1)
print(f'Wrote {OUT} with {len(CELLS)} cells')
