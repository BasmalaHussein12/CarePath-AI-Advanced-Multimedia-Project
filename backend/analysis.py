
def analyze_sleep(sleep_hours):
    if sleep_hours < 7:
        return {
            "status": "insufficient",
            "message": "Your sleep duration is below the recommended range."
        }

    elif sleep_hours <= 9:
        return {
            "status": "recommended",
            "message": "Your sleep duration is within the recommended range."
        }

    return {
        "status": "above_typical_range",
        "message": "Your sleep duration is above the typical adult range."
    }


def analyze_activity(activity_met_min_week):
    if activity_met_min_week < 0:
        raise ValueError("Activity value cannot be negative.")

    if activity_met_min_week < 600:
        return {
            "status": "low",
            "message": "Your weekly physical activity is relatively low."
        }

    return {
        "status": "sufficient_volume",
        "message": "Your activity volume reaches the minimum weekly volume proxy."
    }


def analyze_stress(stress_score):
    if not 0 <= stress_score <= 21:
        raise ValueError("Stress score must be between 0 and 21.")

    if stress_score <= 4:
        status = "normal"

    elif stress_score <= 6:
        status = "mild"

    elif stress_score <= 10:
        status = "moderate"

    elif stress_score <= 13:
        status = "severe"

    else:
        status = "extremely_severe"

    return {
        "status": status,
        "score": stress_score,
        "message": f"Your stress assessment falls in the {status} range."
    }


def analyze_user_features(features):
    required_features = [
        "sleep_hours",
        "activity_met_min_week",
        "stress_score"
    ]

    if not isinstance(features, dict):
        raise TypeError("Features must be a dictionary.")

    missing = [
        feature for feature in required_features
        if feature not in features
    ]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    sleep = float(features["sleep_hours"])
    activity = float(features["activity_met_min_week"])
    stress = float(features["stress_score"])

    if not all(map(lambda x: x == x and abs(x) != float("inf"),
                   [sleep, activity, stress])):
        raise ValueError("Feature values must be finite.")

    if sleep <= 0:
        raise ValueError("Sleep hours must be greater than zero.")

    if activity < 0:
        raise ValueError("Activity cannot be negative.")

    if not stress.is_integer():
        raise ValueError("Stress score must be an integer.")

    stress = int(stress)

    return {
        "sleep": analyze_sleep(sleep),
        "activity": analyze_activity(activity),
        "stress": analyze_stress(stress)
    }
