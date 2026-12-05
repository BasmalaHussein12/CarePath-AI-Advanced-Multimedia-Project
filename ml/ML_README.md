# Machine Learning Component
## CarePath-AI

### 1. Overview

This directory contains the Machine Learning component of CarePath-AI.

The goal of this component is to identify lifestyle patterns among participants using unsupervised machine learning techniques.

The system analyzes three lifestyle indicators:

- Sleep duration
- Weekly physical activity
- Stress score

Using K-Means clustering, the component groups participants based on similarities in their selected lifestyle features.

The resulting cluster assignments can be used by the main application as one source of information for generating personalized insights.

**Note:** This component focuses exclusively on Machine Learning. Natural Language Processing (NLP) is a separate component of CarePath-AI and will be documented independently.

---

### 2. Dataset

The ML pipeline uses questionnaire data collected at Visit 2.

Three features were extracted:

| Feature | Questionnaire | Description |
|---|---|---|
| `sleep_hours` | OSQ | Sleep duration in hours |
| `activity_met_min_week` | IPAQ | Weekly physical activity in MET-minutes |
| `stress_score` | DASS-21 | Raw stress subscale score (0–21) |

#### Dataset Preparation

- 98 participants had records across the selected questionnaire sources.
- 3 participants had missing values in at least one selected feature.
- Complete-case analysis resulted in 95 participants.
- Missing-value markers included empty values, `NA`, and `\N`.
- Smartwatch data was excluded because of incomplete coverage.

Final dataset shape: **95 participants × 3 features**.

The participant ID is retained only for identification and is never used as a model feature.

---

### 3. Machine Learning Pipeline

The pipeline consists of the following stages:

#### 3.1 Feature Engineering

File: `feature_engineering.py`

Extracts the required lifestyle features from the questionnaire data and creates the processed dataset.

Output:

`Data/processed/lifestyle_features.csv`

#### 3.2 Preprocessing

File: `preprocessing.py`

- Selects the three ML features.
- Applies StandardScaler.
- Saves the fitted scaler for later use.

Artifact:

`ml/scaler.pkl`

The same fitted scaler is reused during inference to ensure consistent transformations.

#### 3.3 Model Training

File: `train_model.py`

K-Means clustering was evaluated using different cluster counts.

| K | Silhouette Score |
|---|---:|
| 2 | 0.2921 |
| 3 | 0.2882 |
| 4 | 0.2787 |

K = 2 achieved the highest Silhouette Score among the tested configurations and was selected for the final model.

#### 3.4 Cluster Evaluation

File: `evaluate_model.py`

The resulting clusters were analyzed using descriptive statistics.

| Metric | Cluster 0 | Cluster 1 |
|---|---:|---:|
| Participants | 31 | 64 |
| Average Sleep Hours | 6.39 | 6.34 |
| Average Activity (MET-min/week) | 3495.11 | 1159.89 |
| Average Stress Score | 4.97 | 3.77 |

Physical activity showed the clearest difference between the two clusters.

These clusters represent statistical patterns, not medical or clinical classifications.

#### 3.5 Stability Analysis

File: `stability_analysis.py`

The model was evaluated using eight random initializations:

`[0, 10, 21, 42, 50, 100, 123, 2026]`

| Metric | Result |
|---|---:|
| Average Silhouette Score | 0.2917 |
| Silhouette Standard Deviation | 0.0019 |
| Average Pairwise ARI | 0.9506 |

The high ARI indicates consistent cluster assignments across the tested initializations.

#### 3.6 Holdout Evaluation

File: `holdout_evaluation.py`

The dataset was divided into:

- Training participants: 76
- Testing participants: 19

The scaler was fitted exclusively on the training data to avoid data leakage.

| Metric | Result |
|---|---:|
| Training Silhouette Score | 0.3071 |
| Testing Silhouette Score | 0.2175 |

The test results indicate weaker cluster separation on unseen participants.

Since K-Means is an unsupervised algorithm, classification accuracy is not applicable without ground-truth labels.

#### 3.7 Final Model

File: `final_model.py`

After evaluation, the final model was trained using all 95 participants.

Configuration:

- Algorithm: K-Means
- Number of clusters: 2
- Random state: 42
- n_init: 10
- Silhouette Score: 0.2921

---

### 4. Prediction Module

File: `predict.py`

This module provides an inference function that allows the backend to assign a new participant to an existing cluster.

The prediction workflow:

1. Receives the participant's lifestyle features.
2. Validates the input values.
3. Loads the saved scaler and trained K-Means model.
4. Applies the previously fitted scaling transformation.
5. Predicts the participant's cluster.
6. Returns the cluster ID.

#### Input Example

```python
user_data = {
    "sleep_hours": 7.0,
    "activity_met_min_week": 2500.0,
    "stress_score": 6.0
}
```

#### Usage

```python
from ml.predict import predict_cluster

result = predict_cluster(user_data)
print(result)
```

#### Output Example

```python
{"cluster": 0}
```

The prediction module uses the saved training artifacts. It does not fit a new scaler for each participant.

---

### 5. Model Artifacts

| Artifact | Purpose |
|---|---|
| `scaler.pkl` | Saved feature scaler |
| `kmeans_model.pkl` | Trained K-Means model |
| `final_cluster_profiles.csv` | Cluster descriptive statistics |
| `final_model_metrics.csv` | Final model metrics |
| `stability_results.csv` | Stability experiment results |
| `holdout_metrics.csv` | Holdout evaluation metrics |
| `cluster_distribution.png` | Cluster visualization |

---

### 6. Backend Integration

The backend can import and call the prediction function directly.

Expected input:

```python
{
    "sleep_hours": 7.0,
    "activity_met_min_week": 2500.0,
    "stress_score": 6.0
}
```

Returned result:

```python
{
    "cluster": 0
}
```

The integration contract requires:

- All three feature values.
- Numeric and finite inputs.
- Consistent feature names.
- The original saved scaler and model artifacts.

---

### 7. Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- K-Means Clustering
- StandardScaler
- Joblib
- Matplotlib

---

### 8. Limitations

- The complete-case dataset contains 95 participants.
- The Silhouette Score indicates modest cluster separation.
- Holdout performance showed weaker separation than training performance.
- Visit 2 is not necessarily a true baseline for both intervention groups.
- The clusters are not clinically validated.
- The model identifies similarities in the available data; it does not establish causation or diagnose health conditions.

---

### 9. Future Work

Potential improvements include:

- Testing additional lifestyle features.
- Exploring alternative clustering algorithms.
- Evaluating the model on larger independent datasets.
- Improving ML integration with the backend.
- Combining structured ML outputs with other application components when the full system integration is implemented.

---

**Component:** Machine Learning  
**Parent Project:** CarePath-AI  
**Approach:** Unsupervised Learning  
**Primary Algorithm:** K-Means Clustering

Kind Regards, Basmala Hussein  

The ML Engineer. 
