from langchain_core.messages import HumanMessage

from src.graph.state import AgentState
from src.graph.graph import graph


def run_query(query: str) -> str:
    """Invoke the graph for a single query and return the final answer."""
    initial_state = AgentState(messages=[HumanMessage(content=query)])
    result: AgentState = graph.invoke(initial_state)
    return result.answer


def main() -> None:
    print("LangGraph Router Agent — type 'quit' to exit\n")
    while True:
        query = input("You: ").strip()
        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            break
        answer = run_query(query)
        print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    main()
