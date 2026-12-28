"""Greeting/small-talk handling: friendly intro, not a refusal —
while real questions and no-answer refusal stay unchanged."""
from fastapi.testclient import TestClient

from app.answers import answer_question, smalltalk_response
from app.main import app

client = TestClient(app)


def test_greetings_get_friendly_intro():
    for q in ("hello", "Hello!", "hi", "hey there", "namaste",
              "good morning", "hello, how are you?", "what's up"):
        r = client.post("/query", json={"question": q}).json()
        assert r["mode"] == "greeting", q
        assert r["sources"] == []
        assert "annual leave" in r["answer"]  # sample questions shown
        assert "enough relevant context" not in r["answer"]


def test_help_questions_get_intro():
    for q in ("who are you", "what can you do?", "help",
              "how does this work", "what can I ask?"):
        r = client.post("/query", json={"question": q}).json()
        assert r["mode"] == "help", q
        assert r["sources"] == []


def test_greeting_plus_real_question_still_retrieves():
    r = client.post("/query", json={
        "question": "Hello, how many days of annual leave do employees get?"
    }).json()
    assert r["mode"] == "extractive"
    assert "24 days" in r["answer"]
    assert r["sources"]


def test_no_answer_refusal_unchanged():
    r = client.post("/query", json={
        "question": "How many days of maternity leave are provided?"
    }).json()
    assert r["mode"] == "insufficient_context"
    assert r["sources"] == []


def test_smalltalk_unit():
    assert smalltalk_response("hello")["mode"] == "greeting"
    assert smalltalk_response(
        "How many days of annual leave do employees get?") is None
    assert answer_question("hi", [])["mode"] == "greeting"
