from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend.api.routes.predict import ApplicantFeatures
from backend.api.routes.recourse import RecoursePathItem, evaluate_recourse
from backend.ml.config import TOP_K_PATHS

router = APIRouter()


class ScoreResponse(BaseModel):
    score: float
    conformal_tier: Literal["approve", "grey", "deny"]
    nominal_coverage: float
    recourse_actions: list[RecoursePathItem]


@router.post("/score", response_model=ScoreResponse)
def score(request: Request, applicant: ApplicantFeatures):
    """Return default risk, the conformal tier, and ranked recourse paths."""
    state = request.app.state
    if state.grey_zone is None or not state.feature_names:
        raise HTTPException(status_code=503, detail="Conformal scoring artifacts not loaded.")

    recourse = evaluate_recourse(state, applicant, TOP_K_PATHS)
    return ScoreResponse(
        score=recourse.p_default,
        conformal_tier=recourse.zone,
        nominal_coverage=1.0 - state.grey_zone.alpha,
        recourse_actions=recourse.paths,
    )
