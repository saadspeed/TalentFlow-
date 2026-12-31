"""La route, avec un dépôt de test à la place de PostgreSQL."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import OperationalError

from backend.routers import cv_analysis as module

RESUMES = {
    "cand_00001": "Python, SQL. Aucune expérience Docker.",
    "cand_00002": "",
}
SKILLS = [{"skill_id": "test-py", "preferred_label": "Python (computer programming)", "alternative_labels": None}]


class FakeDatabase:
    """Imite la connexion psycopg : seules les deux lectures de C3 sont permises."""

    def __init__(self, skills=SKILLS, down=False):
        self.skills, self.down, self.queries = skills, down, []

    def __call__(self):
        if self.down:
            raise OperationalError("password=secret host=db")
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    cursor = __call__

    def execute(self, query, params=()):
        assert query.startswith("SELECT ")
        self.queries.append((query, params))

    def fetchall(self):
        return self.skills

    def fetchone(self):
        candidate_id = self.queries[-1][1][0]
        if candidate_id not in RESUMES:
            return None
        return {"candidate_id": candidate_id, "source_dataset": "Resume.csv", "resume_text": RESUMES[candidate_id]}


@pytest.fixture
def client(monkeypatch):
    def build(database):
        monkeypatch.setattr(module, "get_connection", database)
        monkeypatch.setattr(module, "_lexicon", None)
        app = FastAPI()
        app.include_router(module.router)
        return TestClient(app)

    return build


def test_200_returns_every_public_field(client):
    response = client(FakeDatabase()).get("/api/candidates/cand_00001/analysis")
    assert response.status_code == 200
    assert response.json() == {
        "candidate_id": "cand_00001",
        "skills": ["Python"],
        "esco_normalized_skills": ["Python (computer programming)"],
        "experience_years": None,
        "education": [],
        "experience_is_estimated": False,
        "experience_reference_date": None,
        "internships": [],
    }


def test_empty_resume_is_a_success_not_a_failure(client):
    response = client(FakeDatabase()).get("/api/candidates/cand_00002/analysis")
    assert response.status_code == 200
    assert response.json()["experience_years"] is None


def test_404_for_an_unknown_candidate(client):
    assert client(FakeDatabase()).get("/api/candidates/cand_99999/analysis").status_code == 404


@pytest.mark.parametrize("bad_id", ["a b", "cand%00", "x" * 65, "1'; DROP TABLE candidates;--"])
def test_422_before_any_query(client, bad_id):
    database = FakeDatabase()
    assert client(database).get(f"/api/candidates/{bad_id}/analysis").status_code == 422
    assert database.queries == []


@pytest.mark.parametrize("database", [FakeDatabase(down=True), FakeDatabase(skills=[])])
def test_503_without_technical_details(client, database):
    response = client(database).get("/api/candidates/cand_00001/analysis")
    assert response.status_code == 503
    assert response.json() == {"detail": "CV analysis unavailable"}


def test_service_recovers_after_an_outage(client):
    database = FakeDatabase(down=True)
    http = client(database)
    assert http.get("/api/candidates/cand_00001/analysis").status_code == 503
    database.down = False
    assert http.get("/api/candidates/cand_00001/analysis").status_code == 200


def test_lexicon_is_loaded_once(client):
    database = FakeDatabase()
    http = client(database)
    for _ in range(3):
        http.get("/api/candidates/cand_00001/analysis")
    assert sum("FROM skills" in query for query, _ in database.queries) == 1


def test_router_plugs_into_the_team_application():
    """Les deux lignes proposées à C1 suffisent, sans masquer les routes existantes."""
    from backend.main import app

    extended = FastAPI()
    extended.include_router(app.router)
    extended.include_router(module.router)
    paths = set(extended.openapi()["paths"])
    assert {"/api/candidates", "/api/jobs", "/api/candidates/{candidate_id}/analysis"} <= paths
