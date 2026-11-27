"""Ask a question from the terminal and see which tools were used.

Usage:
    python -m f1rag.ask "How many wins did Verstappen get in 2023?"
"""

import sys

from f1rag.agent import ask


def main() -> None:
    question = " ".join(sys.argv[1:]) or input("Question: ")
    answer = ask(question)
    for call in answer.tool_calls:
        print(f"[{call.name}] {call.arguments}")
    print(f"\n{answer.text}\n\n({answer.latency_s:.1f}s)")


if __name__ == "__main__":
    main()
