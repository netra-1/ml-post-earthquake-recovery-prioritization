# Beyond Damage Prediction: A Multi-Stage ML Approach to Post-Earthquake Recovery Prioritization

**Student:** Netra Bahadur Budhathoki Magar
**Module:** ST7072CEM Machine Learning
**Dataset:** 2015 Nepal Gorkha Earthquake Building Damage Survey — 762,106 buildings.

## What this project does

Damage grade alone does not determine recovery priority. A Grade-5 private rural home with no landslide risk and no secondary use can wait; a Grade-4 school in a landslide zone cannot. This project builds a four-stage ML framework that:

1. cleans and joins the raw survey,
2. **predicts damage grade** from pre-earthquake structural features (Random Forest),
3. **clusters buildings by failure mode** (K-Means), and
4. **classifies recovery priority** into `HIGH` / `MEDIUM` / `LOW`, using Stages 2 and 3 as inputs alongside ownership and geotechnical evidence.

## Pipeline

```
Stage 1               Stage 2               Stage 3               Stage 4
DATA PREPARATION  →  DAMAGE PREDICTION  →  DAMAGE CLUSTERING  →  PRIORITY CLASSIFICATION
                             ↓                       ↓                     ↑
                      predicted_damage_grade    cluster_label               │
                                                                            │
                                 + ownership, geotechnical evidence ────────┘
```

Each stage's output is persisted and consumed by the next.

## Headline results

| Stage | Task                         | Metric                                   | Value                                                 |
| ----- | ---------------------------- | ---------------------------------------- | ----------------------------------------------------- |
| 2     | Damage grade (1–5)           | Out-of-fold macro F1                     | **0.330** (baseline 0.102)                            |
| 2     | Damage grade                 | OOF accuracy                             | **0.366** (majority baseline 0.360)                   |
| 2     | Damage grade                 | Dangerous errors (true G4/5 → pred G1/2) | **10.1 %**                                            |
| 3     | Failure-mode clustering      | Silhouette (20 K sample)                 | **0.349** at k = 4                                    |
| 3     | KMeans vs Hierarchical (ARI) | Agreement                                | **0.46**                                              |
| 4     | Recovery priority            | **HIGH recall**                          | **0.99** (rule baseline 0.77)                         |
| 4     | Recovery priority            | Escalations recovered                    | **18,133** HIGH buildings missed by the rule baseline |

The Stage-4 model trades ~6 pp of overall accuracy to raise HIGH recall by 23 pp — the right trade-off for emergency response.

## How to run

Dependencies: Python 3.14 on macOS (Apple Silicon). Install with:

```bash
pip install -r requirements.txt
```

### Data and trained models

The raw/processed CSVs and the trained Random Forest models are too large for GitHub, so they are hosted on Google Drive:

> **Drive link:** https://drive.google.com/drive/folders/1s529gqZaVkSJdAjyIy1rmDx_ydVt4K0N?usp=sharing

Download `data.zip` and `models.zip` from the Drive folder into the project root, then unzip:

```bash
unzip data.zip      # recreates data/raw/ and data/processed/
unzip models.zip    # recreates models/ (RF + meta files)
```

Stage 1 reads from `data/raw/`; Stages 2–4 read from `data/processed/` and write models into `models/`. If you only have `data/`, all four notebooks will regenerate the models from scratch.

Run each stage notebook in order:

```
notebooks/01_data_preparation.ipynb      # ~3 min
notebooks/02_damage_prediction.ipynb     # ~15 min (RF + resampling compare + GridSearch)
notebooks/03_damage_clustering.ipynb     # ~3 min
notebooks/04_priority_classification.ipynb  # ~2 min
```

Each notebook is self-contained and reads only from `data/raw/` (Stage 1) or `data/processed/` (Stages 2–4). A `_run_stage{1,2}.py` standalone runner exists for headless execution.
