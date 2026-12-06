CLUSTER_PROFILES = {
    0: {
        "sleep_hours": 6.387,
        "activity_met_min_week": 3495.106,
        "stress_score": 4.968
    },
    1: {
        "sleep_hours": 6.339,
        "activity_met_min_week": 1159.891,
        "stress_score": 3.766
    }
}


def analyze_cluster_context(features, cluster_id):

    if cluster_id not in CLUSTER_PROFILES:
        return {"message": "Cluster profile unavailable."}

    profile = CLUSTER_PROFILES[cluster_id]

    return {
        "cluster_id": cluster_id,
        "activity_comparison": (
            "below_cluster_average"
            if features["activity_met_min_week"] < profile["activity_met_min_week"]
            else "at_or_above_cluster_average"
        ),
        "stress_comparison": (
            "above_cluster_average"
            if features["stress_score"] > profile["stress_score"]
            else "at_or_below_cluster_average"
        ),
        "sleep_comparison": (
            "below_cluster_average"
            if features["sleep_hours"] < profile["sleep_hours"]
            else "at_or_above_cluster_average"
        )
    }

def generate_recommendations(analysis_results, cluster_id, features):

    recommendations = []

    # Analyze user's position within their cluster
    cluster_context = analyze_cluster_context(features, cluster_id)

    # Sleep recommendations
    sleep_status = analysis_results["sleep"]["status"]

    if sleep_status == "insufficient":
        recommendations.append({
            "category": "sleep",
            "priority": "high",
            "title": "Improve Sleep Duration",
            "action": (
                "Try to maintain a consistent sleep schedule "
                "and aim for 7-9 hours of sleep."
            ),
            "reason": "Your reported sleep duration is below the recommended range."
        })

    # Activity recommendations
    activity_status = analysis_results["activity"]["status"]

    if activity_status == "low":
        recommendations.append({
            "category": "activity",
            "priority": "high",
            "title": "Increase Physical Activity",
            "action": (
                "Start with manageable activities such as "
                "walking and gradually increase your weekly activity."
            ),
            "reason": "Your weekly activity level is relatively low."
        })

    elif cluster_context.get("activity_comparison") == "below_cluster_average":
        recommendations.append({
            "category": "activity",
            "priority": "low",
            "title": "Increase Your Activity Gradually",
            "action": "Try adding a little more movement to your weekly routine.",
            "reason": "Your activity is below the average of your assigned cluster."
        })

    # Stress recommendations
    stress_status = analysis_results["stress"]["status"]

    if stress_status in ["mild", "moderate"]:
        recommendations.append({
            "category": "stress",
            "priority": "medium",
            "title": "Practice Stress Management",
            "action": (
                "Try daily breathing exercises, relaxation, "
                "or activities that help you unwind."
            ),
            "reason": "Your stress score indicates room for improvement."
        })

    elif stress_status in ["severe", "extremely_severe"]:
        recommendations.append({
            "category": "stress",
            "priority": "high",
            "title": "Pay Attention to Stress",
            "action": (
                "Consider speaking with a qualified mental health "
                "professional for appropriate support."
            ),
            "reason": "Your stress score is in a high severity range."
        })

    return {
        "cluster_id": cluster_id,
        "cluster_context": cluster_context,
        "recommendations_count": len(recommendations),
        "recommendations": recommendations
    }
