import json

import pytest
from fastapi.testclient import TestClient
from src import users
from src.api import server


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(users, "USERS_PATH", tmp_path / "users.json")
    monkeypatch.setattr(users, "AUDIT_PATH", tmp_path / "audit.jsonl")
    return TestClient(server.app)


def test_open_until_the_first_user_is_added(client):
    assert client.get("/api/feedback/history").status_code == 200
    users.add_user("หมอเอ", "correct horse")
    assert client.get("/api/feedback/history").status_code == 401
    assert client.get("/health").status_code == 200  # Docker asks without a password
    for wrong in (("หมอเอ", "wrong horse"), ("someone", "correct horse")):
        assert client.get("/api/feedback/history", auth=tuple(x.encode() for x in wrong)).status_code == 401
    assert client.get("/api/feedback/history", headers={"Authorization": "Basic ???"}).status_code == 401
    assert client.get("/api/feedback/history", auth=("หมอเอ".encode(), b"correct horse")).status_code == 200

    lines = [json.loads(x) for x in users.AUDIT_PATH.read_text(encoding="utf-8").splitlines()]
    assert [x["user"] for x in lines] == [None, None, None, None, "หมอเอ"]
    assert "horse" not in users.AUDIT_PATH.read_text() + users.USERS_PATH.read_text()
    assert users.USERS_PATH.stat().st_mode & 0o077 == 0


def test_a_new_password_replaces_the_old_one_at_once(client):
    users.add_user("a", "first-password")
    assert client.get("/api/feedback/history", auth=("a", "first-password")).status_code == 200
    users.USERS_PATH.chmod(0o644)
    users.add_user("a", "second-password")
    assert users.USERS_PATH.stat().st_mode & 0o077 == 0
    assert client.get("/api/feedback/history", auth=("a", "first-password")).status_code == 401
    assert client.get("/api/feedback/history", auth=("a", "second-password")).status_code == 200
    with pytest.raises(ValueError):
        users.add_user("b", "short")


def test_a_saved_review_names_who_saved_it(client, monkeypatch):
    seen = {}
    monkeypatch.setattr(server, "save_feedback", lambda body: seen.update(body) or {})
    users.add_user("a", "first-password")
    client.post("/api/feedback", json={"savedBy": "someone else"}, auth=("a", "first-password"))
    assert seen["savedBy"] == "a"


def test_english_only_when_asked_for(client):
    findings = {"steatosis": "Likely S2", "lesions": ["Malignant"], "fluke": "Negative"}
    english = client.post("/api/v1/report/draft", json=findings, headers={"Accept-Language": "en"}).json()["text"]
    assert english.isascii() or not any("ก" <= c <= "๛" for c in english)
    assert "likely S2 (fat 34–66%)" in english and "Fibrosis: not assessed" in english and "contrast CT" in english
    thai = client.post("/api/v1/report/draft", json=findings, headers={"Accept-Language": "th"}).json()["text"]
    assert "น่าจะ S2" in thai and "งานทดลอง" in thai
