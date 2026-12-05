from pathlib import Path
import pandas as pd
from preprocessing import FEATURES, clean, fit_scaler

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "Data" / "AI4FoodDB"
OUT = ROOT / "Data" / "processed"

def load_visit2(path):
    df = pd.read_csv(RAW / path, sep=None, engine="python",
                     na_values=["NA", "", "\\N"])
    return df[df["visit"] == 2]

ipaq = load_visit2("DS7_PhysicalActivity/IPAQ.csv")
sleep = load_visit2("DS8_SleepActivity/OviedoSleepQuestionnaire.csv")
dass = load_visit2("DS9_EmotionalState/DASS-21.csv")

data = (ipaq[["id", "total_met"]]
        .merge(sleep[["id", "6a_hours_sleep"]], on="id")
        .merge(dass[["id", "stress_score"]], on="id")
        .rename(columns={"6a_hours_sleep": "sleep_hours",
                         "total_met": "activity_met_min_week"}))

final = clean(data)
print("Before:", len(data), "After:", len(final))
print(final[FEATURES].describe())

OUT.mkdir(parents=True, exist_ok=True)
final[["id"] + FEATURES].to_csv(OUT / "lifestyle_features.csv", index=False)
fit_scaler(final)
print("Done")
