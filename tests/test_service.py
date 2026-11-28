"""Integration tests: answer cache, usage limits and query log (fake agent, real Postgres)."""

import uuid

import psycopg
import pytest

from f1rag import service
from f1rag.agent import Answer, ToolCall
from f1rag.config import get_database_url


def database_available() -> bool:
    try:
        with psycopg.connect(get_database_url(), connect_timeout=3) as conn:
            conn.execute("SELECT 1 FROM answer_cache LIMIT 1")
        return True
    except Exception:
        return False


pytestmark = [pytest.mark.db,
              pytest.mark.skipif(not database_available(), reason="no f1rag database")]


@pytest.fixture
def isolated(monkeypatch):
    """A unique model name and session per test, a counting fake agent, and cleanup."""
    model, session = f"test-model-{uuid.uuid4().hex}", f"test-{uuid.uuid4().hex}"
    asked = []

    def fake_ask(question, history=None):
        asked.append(question)
        return Answer("19 wins", [ToolCall("query_database", {"sql": "SELECT 19"},
                                           {"columns": ["n"], "rows": [["19"]]})], 1.5, 1234)

    monkeypatch.setattr(service, "model_name", lambda: model)
    monkeypatch.setattr(service, "ask", fake_ask)
    yield session, asked
    with psycopg.connect(get_database_url(), autocommit=True) as conn:
        conn.execute("DELETE FROM answer_cache WHERE model = %s", (model,))
        conn.execute("DELETE FROM query_log WHERE session_id LIKE 'test-%%'")


def test_repeated_question_is_served_from_cache(isolated):
    session, asked = isolated
    first, cached_first = service.answer_question("How many wins in 2023?", session)
    second, cached_second = service.answer_question("  how many WINS in 2023?? ", session)
    assert (cached_first, cached_second) == (False, True)
    assert len(asked) == 1                                  # the agent ran only once
    assert second.text == first.text and second.tool_calls[0].result["rows"] == [["19"]]


def test_daily_budget_blocks_new_questions_but_not_cached_ones(isolated, monkeypatch):
    session, asked = isolated
    service.answer_question("Cached before the budget ran out?", session)
    monkeypatch.setenv("DAILY_TOKEN_BUDGET", "1")
    with pytest.raises(service.LimitReached, match="daily"):
        service.answer_question("A brand new question?", session)
    _, cached = service.answer_question("Cached before the budget ran out?", session)
    assert cached


def test_session_limit(isolated):
    session, asked = isolated
    for i in range(service.SESSION_LIMIT):
        service.answer_question(f"Question number {i}?", session)
    with pytest.raises(service.LimitReached, match="questions in the last"):
        service.answer_question("One too many?", session)


def test_every_question_is_logged(isolated):
    session, _ = isolated
    service.answer_question("Log me?", session)
    service.answer_question("Log me?", session)
    with psycopg.connect(get_database_url()) as conn:
        rows = conn.execute("SELECT tokens, cached FROM query_log WHERE session_id = %s "
                            "ORDER BY id", (session,)).fetchall()
    assert rows == [(1234, False), (0, True)]



def test_follow_up_questions_skip_the_cache(isolated):
    session, asked = isolated
    history = [("How many wins did Verstappen get in 2023?", "19 wins")]
    _, cached_1 = service.answer_question("And in 2024?", session, history)
    _, cached_2 = service.answer_question("And in 2024?", session, history)
    assert (cached_1, cached_2) == (False, False) and len(asked) == 2
