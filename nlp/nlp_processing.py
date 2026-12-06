import re  # Regular expression module
import math


def normalize_text(text):
    """
    Clean and normalize user input text.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Convert text to lowercase
    text = text.lower()

    # Remove spaces from the beginning and end
    text = text.strip()

    # Replace multiple spaces with one space
    text = re.sub(r"\s+", " ", text)

    return text


def extract_sleep_hours(text):

    if not isinstance(text, str) or not text.strip():
        return None

    text = normalize_text(text)

    # Extract sleep duration
    match = re.search(
        r"\b(\d{1,2}(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b",
        text
    )

    if not match:
        return None

    hours = float(match.group(1))

    # Validate sleep duration
    if not 0 <= hours <= 24:
        return None

    return hours


def extract_activity_data(walking_text, moderate_text, vigorous_text):

    def extract_days_minutes(text):

        if not isinstance(text, str) or not text.strip():
            return None

        text = normalize_text(text)

        no_activity_patterns = [
            r"^\s*none\s*$",
            r"^\s*no\s*$",
            r"\bno activity\b",
            r"\bno exercise\b",
            r"\bdon't exercise\b",
            r"\bdo not exercise\b",
            r"\bdidn't exercise\b",
            r"\bdid not exercise\b",
            r"\bdon't walk\b",
            r"\bdo not walk\b",
            r"\bdidn't walk\b",
            r"\bdid not walk\b",
            r"\bno walking\b",
            r"\bno moderate activity\b",
            r"\bno vigorous activity\b",
            r"\bdon't do moderate activity\b",
            r"\bdon't do vigorous activity\b"
        ]

        for pattern in no_activity_patterns:
            if re.search(pattern, text):
                return {
                    "days": 0,
                    "minutes_per_day": 0
                }

        # Extract days
        days_match = re.search(
            r"\b(\d+(?:\.\d+)?)\s*days?\b",
            text
        )

        # Extract minutes
        minutes_match = re.search(
            r"\b(\d+(?:\.\d+)?)\s*(?:minutes?|mins?|min)\b",
            text
        )

        if not days_match or not minutes_match:
            return None

        days = float(days_match.group(1))
        minutes = float(minutes_match.group(1))

        # Validate values
        if not days.is_integer() or not 0 <= days <= 7:
            return None

        if not 0 <= minutes <= 1440:
            return None

        return {
            "days": int(days),
            "minutes_per_day": minutes
        }

    return {
        "walking": extract_days_minutes(walking_text),
        "moderate": extract_days_minutes(moderate_text),
        "vigorous": extract_days_minutes(vigorous_text)
    }


def calculate_activity_met(activity_data):

    MET_VALUES = {
        "walking": 3.3,
        "moderate": 4.0,
        "vigorous": 8.0
    }

    if not isinstance(activity_data, dict):
        return None

    total_met = 0

    for activity, met_value in MET_VALUES.items():

        data = activity_data.get(activity)

        # Missing or invalid activity data
        if not isinstance(data, dict):
            return None

        days = data.get("days")
        minutes = data.get("minutes_per_day")

        if (
            not isinstance(days, (int, float))
            or isinstance(days, bool)
            or not isinstance(minutes, (int, float))
            or isinstance(minutes, bool)
        ):
            return None

        if not (0 <= days <= 7 and float(days).is_integer()):
            return None

        if not (0 <= minutes <= 1440):
            return None

        total_met += days * minutes * met_value

    return round(total_met, 2)


def calculate_stress_score(answers):
    """
    Calculate the raw DASS-21 stress subscale score.
    Expects 7 answers, each ranging from 0 to 3.
    """

    # Check that exactly 7 answers are provided
    if not isinstance(answers, (list, tuple)) or len(answers) != 7:
        return None

    # Validate each answer
    for answer in answers:
        if not isinstance(answer, int) or isinstance(answer, bool):
            return None

        if answer < 0 or answer > 3:
            return None

    # Calculate total stress score
    stress_score = sum(answers)

    return stress_score


def validate_user_data(user_data):
    """
    Validate all required ML features.
    Returns True if data is valid, otherwise False.
    """

    required_features = [
        "sleep_hours",
        "activity_met_min_week",
        "stress_score"
    ]

    # Check input type
    if not isinstance(user_data, dict):
        return False

    # Check required features
    for feature in required_features:
        if feature not in user_data:
            return False

        value = user_data[feature]

        # Check numeric values
        if isinstance(value, bool):
            return False

        if not isinstance(value, (int, float)):
            return False

        # Check finite values
        if not math.isfinite(value):
            return False

    # Validate sleep hours
    if not 0 <= user_data["sleep_hours"] <= 24:
        return False

    # Validate activity
    if user_data["activity_met_min_week"] < 0:
        return False

    # Validate stress score
    if not 0 <= user_data["stress_score"] <= 21:
        return False

    return True


def process_user_answers(
    sleep_text,
    walking_text,
    moderate_text,
    vigorous_text,
    stress_answers
):

    # Extract sleep hours
    sleep_hours = extract_sleep_hours(sleep_text)

    if sleep_hours is None:
        return {
            "success": False,
            "message": "Please provide valid sleep hours."
        }

    # Extract physical activity data
    activity_data = extract_activity_data(
        walking_text,
        moderate_text,
        vigorous_text
    )

    # Check missing activity answers
    for activity, data in activity_data.items():
        if data is None:
            return {
                "success": False,
                "message": f"Please provide valid {activity} activity data."
            }

    # Calculate IPAQ MET
    activity_met = calculate_activity_met(activity_data)

    if activity_met is None:
        return {
            "success": False,
            "message": "Invalid physical activity data."
        }

    # Calculate stress score
    stress_score = calculate_stress_score(stress_answers)

    if stress_score is None:
        return {
            "success": False,
            "message": "Please provide all 7 valid stress answers."
        }

    # Prepare ML features
    user_data = {
        "sleep_hours": sleep_hours,
        "activity_met_min_week": activity_met,
        "stress_score": stress_score
    }

    # Final validation
    if not validate_user_data(user_data):
        return {
            "success": False,
            "message": "User data validation failed."
        }

    return {
        "success": True,
        "features": user_data
    }
