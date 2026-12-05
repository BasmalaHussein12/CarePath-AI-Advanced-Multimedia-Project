from pathlib import Path
import joblib
from sklearn.preprocessing import StandardScaler

FEATURES = ["sleep_hours", "activity_met_min_week", "stress_score"]
SCALER_PATH = Path(__file__).with_name("scaler.pkl")

def clean(df):
    return df.dropna(subset=FEATURES).reset_index(drop=True)

def fit_scaler(df, path=SCALER_PATH):
    scaler = StandardScaler().fit(df[FEATURES])
    joblib.dump(scaler, path)
    return scaler

def transform(df, path=SCALER_PATH):
    return joblib.load(path).transform(df[FEATURES])
