from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.tests.score_fixture import APPLICANT, FEATURE, fixture_lifespan


@pytest.fixture
def client():
    with patch.object(app.router, "lifespan_context", fixture_lifespan), TestClient(app) as client:
        yield client


def test_score_returns_conformal_tier_and_top_ranked_actions(client):
    response = client.post("/score", json=APPLICANT)
    assert response.status_code == 200
    result = response.json()
    assert result["score"] == pytest.approx(0.5)
    assert result["conformal_tier"] == "grey"
    assert result["nominal_coverage"] == pytest.approx(0.9)

    paths = result["recourse_actions"]
    assert [path["rank"] for path in paths] == [1, 2, 3]
    scores = [path["composite_score"] for path in paths]
    assert scores == sorted(scores, reverse=True)
    assert all(path["steps"][0]["feature"] == FEATURE for path in paths)
    assert all(path["steps"][0]["action"] for path in paths)


def test_score_skips_recourse_for_approved_applicant(client):
    with patch.object(app.state.cf_generator, "generate") as generate:
        response = client.post("/score", json={**APPLICANT, FEATURE: 1.0})
    assert response.status_code == 200
    assert response.json()["conformal_tier"] == "approve"
    assert response.json()["recourse_actions"] == []
    generate.assert_not_called()


@pytest.mark.parametrize("artifact", ["classifier", "grey_zone"])
def test_score_requires_scoring_artifacts(client, monkeypatch, artifact):
    monkeypatch.setattr(app.state, artifact, None)
    assert client.post("/score", json=APPLICANT).status_code == 503


def test_score_validates_applicant(client):
    assert client.post("/score", json={}).status_code == 422
