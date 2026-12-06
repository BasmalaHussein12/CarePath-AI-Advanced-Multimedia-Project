# CarePath AI

### AI-Powered Lifestyle Assessment & Personalized Recommendations

CarePath AI is a lifestyle assessment system that analyzes users' sleep, physical activity, and stress indicators to provide personalized lifestyle recommendations.

The system combines Natural Language Processing (NLP), Unsupervised Machine Learning (K-Means), individual feature analysis, and a rule-based recommendation engine.

---

## 1. Project Objectives

CarePath AI aims to:

- Collect lifestyle information from users.
- Extract structured lifestyle features from natural-language answers.
- Identify lifestyle patterns using K-Means clustering.
- Analyze sleep, physical activity, and stress individually.
- Generate personalized recommendations based on the assessment results.

**Note:** The system provides lifestyle guidance and screening indicators. It does not provide medical diagnoses.

---

## 2. Main Features

| Component | Description |
|---|---|
| NLP Processing | Extracts sleep, physical activity, and stress information |
| Feature Engineering | Prepares structured features for prediction |
| K-Means Model | Assigns the user to a lifestyle cluster |
| Individual Analysis | Evaluates each lifestyle feature separately |
| Cluster Context | Compares user features with the assigned cluster profile |
| Recommendation Engine | Generates rule-based personalized recommendations |
| FastAPI Backend | Provides API endpoints for frontend integration |

---

## 3. Project Structure

```text
Multimedia_Project/
│
├── backend/
│   ├── main.py
│   ├── prediction.py
│   ├── analysis.py
│   └── recommendations.py
│
├── nlp/
│   └── nlp_processing.py
│
├── ml/
│   ├── predict.py
│   ├── scaler.pkl
│   └── models/
│       ├── kmeans_model.pkl
│       └── final_cluster_profiles.csv
│
├── Data/
├── data_audit/
├── frontend/
│
├── test_ui.html
├── requirements.txt
├── .gitignore
└── README.md
```

The NLP notebook and additional project documentation may also be included in the repository.

---

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- FastAPI
- Pydantic
- Uvicorn
- HTML, CSS, JavaScript (UI integration testing)

---

## 5. Installation & Setup

### Step 1: Clone the Repository

```bash
git clone <REPOSITORY_URL>
cd Multimedia_Project
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run the Backend

From the project root directory:

```bash
python -m uvicorn backend.main:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## 6. System Workflow

1. The user enters sleep information.
2. The user enters weekly physical activity information.
3. The user answers seven stress assessment questions.
4. The frontend sends the answers to the Backend.
5. NLP extracts structured lifestyle features.
6. The K-Means model predicts the user's cluster.
7. Individual analysis evaluates each feature.
8. Cluster context provides statistical comparisons.
9. The Recommendation Engine generates recommendations.
10. The Backend returns the results to the frontend.

---

## 7. API Documentation

### Endpoint 1: Lifestyle Assessment Using Text

**POST** `/analyze-text`

This is the main endpoint for frontend integration.

#### Request Example

```json
{
  "sleep_text": "I sleep 5 hours",
  "walking_text": "3 days per week for 30 minutes",
  "moderate_text": "2 days per week for 30 minutes",
  "vigorous_text": "1 day per week for 20 minutes",
  "stress_answers": [1, 2, 1, 2, 1, 2, 1]
}
```

#### Input Fields

| Field | Description |
|---|---|
| sleep_text | Natural-language sleep information |
| walking_text | Walking frequency and duration |
| moderate_text | Moderate activity frequency and duration |
| vigorous_text | Vigorous activity frequency and duration |
| stress_answers | Exactly 7 integer answers, each from 0 to 3 |

The activity inputs should use clear formats, for example:

`3 days per week for 30 minutes`

For no activity:

`0 days per week for 0 minutes`

#### Response Structure

The endpoint returns:

- `success`: Request status.
- `extracted_features`: Structured features extracted by NLP.
- `cluster`: Predicted cluster ID.
- `analysis`: Individual feature analysis.
- `cluster_context`: Comparison with the assigned cluster profile.
- `recommendations`: Generated recommendation objects.

---

### Endpoint 2: Lifestyle Assessment Using Structured Data

**POST** `/analyze`

This endpoint receives already processed numerical features.

#### Request Example

```json
{
  "sleep_hours": 5,
  "activity_met_min_week": 697,
  "stress_score": 10
}
```

It returns the cluster prediction, individual analysis, cluster context, and recommendations.

---

### Endpoint 3: Health Check

**GET** `/`

Returns the API status.

Example:

```json
{
  "message": "Welcome to CarePath AI API",
  "status": "running"
}
```

---

## 8. Lifestyle Features

The system uses three main features:

| Feature | Description |
|---|---|
| sleep_hours | Average sleep duration in hours |
| activity_met_min_week | Weekly physical activity volume in MET-minutes |
| stress_score | Raw score from the seven stress assessment items |

### Stress Score

The stress score is calculated by summing seven answers.

- Minimum score: 0
- Maximum score: 21
- Each answer ranges from 0 to 3.
- The current implementation uses the raw score without multiplying by 2.

The assessment is a screening indicator, not a clinical diagnosis.

---

## 9. Machine Learning

CarePath AI uses K-Means clustering to identify lifestyle patterns.

The prediction pipeline:

1. Receives structured user features.
2. Applies the saved Scaler.
3. Sends the scaled features to the trained K-Means model.
4. Returns the predicted cluster ID.

The model and Scaler are loaded from the `ml/` directory.

Cluster IDs represent statistical groups, not medical categories or health grades.

---

## 10. Recommendation Engine

The Recommendation Engine combines:

- Individual feature analysis.
- Cluster profile comparisons.
- Rule-based recommendation conditions.

Recommendations may address:

- Sleep duration.
- Physical activity.
- Stress management.

Each recommendation includes its title, priority, and supporting information as returned by the Backend.

The frontend should display recommendations prominently and clearly distinguish their priority levels.

---

## 11. UI Integration

A basic integration test page is available in:

```text
test_ui.html
```

To run the test UI:

```bash
python -m http.server 5500
```

Open:

```text
http://127.0.0.1:5500/test_ui.html
```

Make sure the Backend is running separately on port `8000`.

The frontend should send JSON requests to:

```text
http://127.0.0.1:8000/analyze-text
```

If the frontend runs on another origin, configure CORS in the Backend accordingly.

---

## 12. Error Handling

| Status Code | Description |
|---|---|
| 400 | Invalid or incomplete NLP input |
| 422 | Invalid request structure or field validation |
| 500 | Internal prediction or server error |

The frontend should display understandable error messages and allow users to correct their answers.

---

## 13. Important Notes

- The saved model and Scaler must be available at their expected paths.
- The frontend should not calculate cluster predictions or recommendations independently.
- All analysis and recommendations are generated by the Backend.
- Dataset usage must follow its original research-use-only license.
- DASS-21 stress results are screening indicators, not diagnoses.
- For real-world use, the stress questions should be displayed using a validated Arabic version where applicable.

---

## 14. Team Integration

The Backend exposes the API endpoints required by the frontend.

The UI team is responsible for:

- Building the assessment interface.
- Collecting user answers.
- Sending requests to the Backend.
- Displaying lifestyle metrics and visualizations.
- Displaying cluster comparisons.
- Presenting personalized recommendations.

The Backend is responsible for NLP processing, ML prediction, individual analysis, and recommendation generation.

---

**CarePath AI – Better Data. Better Decisions. Better Care.**