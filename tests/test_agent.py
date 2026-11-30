"""Agent loop behaviour, with a fake LLM client (no network, no tokens)."""

from types import SimpleNamespace as NS

from f1rag import agent


def fake_llm(replies):
    """A stand-in for the OpenAI client. `replies(call_number, kwargs)` returns a message."""
    seen = []

    def create(**kwargs):
        seen.append(kwargs)
        return NS(choices=[NS(message=replies(len(seen), kwargs))], usage=NS(total_tokens=100))

    return NS(chat=NS(completions=NS(create=create))), seen


def tool_call_message(name, arguments):
    call = NS(id="call-1", function=NS(name=name, arguments=arguments))
    return NS(content=None, tool_calls=[call],
              model_dump=lambda **_: {"role": "assistant", "tool_calls": []})


def text_message(text):
    return NS(content=text, tool_calls=None)


def patch(monkeypatch, client, tool_result="rows"):
    monkeypatch.setattr(agent, "client", lambda: client)
    monkeypatch.setattr(agent, "system_prompt", lambda: "system prompt")
    monkeypatch.setattr(agent, "run_tool", lambda name, args: tool_result)


def test_tool_call_then_answer(monkeypatch):
    client, seen = fake_llm(lambda n, _: tool_call_message("query_database", '{"sql": "SELECT 1"}')
                            if n == 1 else text_message("19 wins"))
    patch(monkeypatch, client)
    answer = agent.ask("How many wins?")
    assert answer.text == "19 wins"
    assert answer.tools_used == {"query_database"}
    assert answer.tokens == 200


def test_step_limit_forces_a_final_answer(monkeypatch):
    # The model keeps calling tools forever; the agent must still return a real answer.
    client, seen = fake_llm(lambda n, kw: text_message("best effort answer")
                            if kw.get("tool_choice") == "none"
                            else tool_call_message("query_database", '{"sql": "SELECT 1"}'))
    patch(monkeypatch, client)
    answer = agent.ask("Endless question")
    assert answer.text == "best effort answer"
    assert len(answer.tool_calls) == agent.MAX_STEPS
    assert seen[-1]["tool_choice"] == "none"


def test_search_limit_is_enforced_in_code(monkeypatch):
    # The model ignored the prompt's "search at most twice" on an out-of-scope question; five
    # searches pushed one request past Groq's 8k tokens-per-minute cap (413 error).
    client, seen = fake_llm(lambda n, _: text_message("I don't know") if n == 5
                            else tool_call_message("search_race_reports", '{"query": "sparks"}'))
    patch(monkeypatch, client, tool_result=[{"title": "t", "text": "passage"}])
    answer = agent.ask("Why do cars spark?")
    assert answer.text == "I don't know"
    assert len(answer.tool_calls) == agent.MAX_SEARCHES  # refused searches aren't recorded
    last_tool_reply = seen[-1]["messages"][-1]
    assert "Search limit reached" in last_tool_reply["content"]


def test_malformed_tool_arguments_do_not_crash(monkeypatch):
    client, _ = fake_llm(lambda n, _: tool_call_message("query_database", "{not json")
                         if n == 1 else text_message("recovered"))
    patch(monkeypatch, client)
    assert agent.ask("q").text == "recovered"


def test_search_tool_schema_allows_null_season():
    # Bug 10: the model sends season=null for season-less questions; Groq rejected integer-only.
    search = next(t for t in agent.TOOLS if t["function"]["name"] == "search_race_reports")
    assert "null" in search["function"]["parameters"]["properties"]["season"]["type"]


def test_invalid_tool_call_is_retried_with_a_correction(monkeypatch):
    # The model once called a non-existent tool ('search_race_results'); Groq rejected it with a
    # 400. The agent should retry with a correction note instead of crashing.
    import openai

    state = {"calls": 0}

    def create(**kwargs):
        state["calls"] += 1
        if state["calls"] == 1:
            # Build the SDK's error without a real HTTP response (avoids HTTP-library internals).
            error = openai.BadRequestError.__new__(openai.BadRequestError)
            Exception.__init__(error, "Tool call validation failed: attempted to call tool "
                                      "'search_race_results' which was not in request.tools")
            raise error
        state["last_messages"] = kwargs["messages"]
        return NS(choices=[NS(message=text_message("fixed"))], usage=NS(total_tokens=50))

    patch(monkeypatch, NS(chat=NS(completions=NS(create=create))))
    assert agent.ask("q").text == "fixed"
    assert "The only tools are" in state["last_messages"][-1]["content"]



def test_history_is_sent_before_the_new_question(monkeypatch):
    client, seen = fake_llm(lambda n, _: text_message("8 wins"))
    patch(monkeypatch, client)
    history = [(f"old question {i}", f"old answer {i}") for i in range(5)]
    agent.ask("And in 2024?", history)
    contents = [m["content"] for m in seen[0]["messages"]]
    assert contents[-1] == "And in 2024?"
    assert "old answer 4" in contents and "old question 1" not in contents  # last 3 turns only
