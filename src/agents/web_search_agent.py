"""
Web Search Agent node.

1. Runs a Tavily search with the user query.
2. Passes the search results + question to the LLM to generate an answer.
3. Writes the answer back to state.
"""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.config import settings
from src.graph.state import AgentState
from src.tools.web_search import get_web_search_tool


_WEB_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using
the web search results provided below.

Cite the sources where relevant. If the results don't answer the question, say so.

Search results:
{results}
"""


def web_search_agent_node(state: AgentState) -> dict:
    """Run a Tavily search, then synthesise an answer from the results."""
    last_human = next(
        (m for m in reversed(state.messages) if isinstance(m, HumanMessage)),
        None,
    )
    if last_human is None:
        return {"answer": "No question found in conversation history."}

    query: str = last_human.content  # type: ignore[assignment]

    # ── Search ────────────────────────────────────────────────────────────────
    search_tool = get_web_search_tool(max_results=5)
    raw_results = search_tool.invoke(query)

    # raw_results is a list of dicts: [{"url": ..., "content": ...}, ...]
    formatted = "\n\n".join(
        f"[{i+1}] {r['url']}\n{r['content']}" for i, r in enumerate(raw_results)
    )
    print(f"[Web Agent] Got {len(raw_results)} results for query: {query!r}")

    # ── Generate ──────────────────────────────────────────────────────────────
    llm = ChatOllama(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        base_url=settings.ollama_base_url,
    )

    system = SystemMessage(content=_WEB_SYSTEM_PROMPT.format(results=formatted))
    response = llm.invoke([system, HumanMessage(content=query)])

    answer: str = response.content  # type: ignore[assignment]
    print(f"[Web Agent] Answer generated ({len(answer)} chars)")

    return {
        "messages": [AIMessage(content=answer)],
        "answer": answer,
    }
