
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.prediction import get_user_cluster
from backend.analysis import analyze_user_features
from backend.recommendations import generate_recommendations
from nlp.nlp_processing import process_user_answers
from fastapi.middleware.cors import CORSMiddleware



app = FastAPI(
    title="CarePath AI",
    description="Lifestyle assessment and personalized recommendations API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class UserFeatures(BaseModel):
    sleep_hours: float = Field(gt=0, le=24)
    activity_met_min_week: float = Field(ge=0)
    stress_score: int = Field(ge=0, le=21)


class UserTextAnswers(BaseModel):
    sleep_text: str
    walking_text: str
    moderate_text: str
    vigorous_text: str
    stress_answers: list[int] = Field(min_length=7, max_length=7)


@app.get("/")
def home():
    return {
        "message": "Welcome to CarePath AI API",
        "status": "running"
    }


@app.post("/analyze")
def analyze_user(user: UserFeatures):

    features = user.model_dump()

    # 1. Predict user cluster
    prediction = get_user_cluster(features)

    if not prediction["success"]:
        raise HTTPException(
            status_code=500,
            detail=prediction["message"]
        )

    cluster_id = prediction["cluster"]

    # 2. Analyze individual features
    try:
        analysis = analyze_user_features(features)

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    # 3. Generate recommendations using cluster context
    recommendations = generate_recommendations(
        analysis,
        cluster_id,
        features
    )

    # 4. Return complete result
    return {
        "success": True,
        "input_features": features,
        "cluster": cluster_id,
        "analysis": analysis,
        "cluster_context": recommendations["cluster_context"],
        "recommendations": recommendations["recommendations"]
    }


@app.post("/analyze-text")
def analyze_user_text(user: UserTextAnswers):

    # 1. Process natural language answers
    result = process_user_answers(
        sleep_text=user.sleep_text,
        walking_text=user.walking_text,
        moderate_text=user.moderate_text,
        vigorous_text=user.vigorous_text,
        stress_answers=user.stress_answers
    )

    if not result["success"]:
        raise HTTPException(
            status_code=400,
            detail=result["message"]
        )

    features = result["features"]

    # 2. Predict user cluster
    prediction = get_user_cluster(features)

    if not prediction["success"]:
        raise HTTPException(
            status_code=500,
            detail=prediction["message"]
        )

    cluster_id = prediction["cluster"]

    # 3. Analyze individual features
    try:
        analysis = analyze_user_features(features)

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    # 4. Generate personalized recommendations
    recommendations = generate_recommendations(
        analysis,
        cluster_id,
        features
    )

    # 5. Return complete result
    return {
        "success": True,
        "extracted_features": features,
        "cluster": cluster_id,
        "analysis": analysis,
        "cluster_context": recommendations["cluster_context"],
        "recommendations": recommendations["recommendations"]
    }
