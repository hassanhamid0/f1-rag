"""Streamlit chat UI.  Run with:  streamlit run app.py"""

import uuid

import altair as alt
import openai
import streamlit as st

from f1rag.agent import Answer
from f1rag.service import LimitReached, answer_question

EXAMPLES = [
    "How many wins did Verstappen get in 2023?",
    "Why did Leclerc win the 2024 Italian Grand Prix?",
    "Where did Hamilton finish at the 2021 Abu Dhabi Grand Prix, and why was it controversial?",
]

st.set_page_config(page_title="F1 RAG", page_icon="🏎️")
st.title("🏎️ F1 RAG")
st.caption("Ask about Formula 1 (2018-2025). Stats come from SQL over race results; "
           "explanations come from vector search over Wikipedia race reports.")


BAR_COLOR = "#2a78d6"  # one hue: a ranking is a single series, so no legend is needed


def as_number(value: str | None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def ranking_chart(result: dict) -> alt.Chart | None:
    """A horizontal bar chart for SQL results shaped like a ranking or comparison:
    exactly one label column + one numeric column, 2-25 rows. Otherwise None."""
    columns, rows = result.get("columns", []), result.get("rows", [])
    if len(columns) != 2 or not 2 <= len(rows) <= 25:
        return None
    numeric = [all(as_number(row[i]) is not None for row in rows) for i in range(2)]
    if numeric.count(True) != 1:
        return None
    value_i = numeric.index(True)
    label, value = columns[1 - value_i], columns[value_i]
    data = [{label: row[1 - value_i], value: as_number(row[value_i])} for row in rows]
    return (
        alt.Chart(alt.Data(values=data))
        .mark_bar(color=BAR_COLOR, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=14)
        .encode(
            y=alt.Y(f"{label}:N", sort="-x", title=None),
            x=alt.X(f"{value}:Q", title=value.replace("_", " ")),
            tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q")],
        )
        .properties(height=alt.Step(22))
        .configure_axis(grid=False, domainColor="#d4d3cf", tickColor="#d4d3cf")
        .configure_axisX(grid=True, gridColor="#ecebe8")
        .configure_view(stroke=None)
    )


def show_work(answer: Answer, cached: bool) -> None:
    """Expandable panel showing which tools ran, with what input, and what came back."""
    tools = ", ".join(sorted(answer.tools_used)) or "none"
    cost = ("cached answer, 0 tokens" if cached
            else f"{answer.latency_s:.1f}s · {answer.tokens:,} tokens")
    with st.expander(f"How I answered this: {tools} · {cost}"):
        for call in answer.tool_calls:
            if call.name == "query_database":
                st.markdown("**SQL query**")
                st.code(call.arguments.get("sql", ""), language="sql")
                if isinstance(call.result, dict) and "rows" in call.result:
                    chart = ranking_chart(call.result)
                    if chart is not None:
                        st.altair_chart(chart, use_container_width=True)
                    st.dataframe([dict(zip(call.result["columns"], row, strict=True))
                                  for row in call.result["rows"]])
                else:
                    st.error(call.result)
            else:
                season = call.arguments.get("season")
                st.markdown(f"**Search:** `{call.arguments.get('query', '')}`"
                            + (f" (season {season})" if season else ""))
                for hit in call.result:
                    st.markdown(f"- *{hit['title']}*: {hit['text'][:300]}...")


if "history" not in st.session_state:
    st.session_state.history = []  # list of (question, Answer, cached)
    st.session_state.session_id = uuid.uuid4().hex  # identifies this browser session for limits

for question, answer, cached in st.session_state.history:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        st.write(answer.text)
        show_work(answer, cached)

clicked = None
if not st.session_state.history:
    for example in EXAMPLES:
        if st.button(example):
            clicked = example

question = st.chat_input("Ask a question about F1") or clicked
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"), st.spinner("Thinking..."):
        try:
            history = [(q, a.text) for q, a, _ in st.session_state.history]
            answer, cached = answer_question(question, st.session_state.session_id, history)
        except LimitReached as exc:
            st.warning(str(exc))
            st.stop()
        except openai.APIError as exc:  # rate limits, rejected tool calls, provider outages
            st.error("The language model request failed, please try again. "
                     f"({exc.__class__.__name__})")
            st.stop()
        st.write(answer.text)
        show_work(answer, cached)
    st.session_state.history.append((question, answer, cached))
