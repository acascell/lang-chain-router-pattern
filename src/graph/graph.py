"""
Graph assembly.

Nodes
------
router        → classifies the query → sets state.route
rag_agent     → retrieves from vector store, generates grounded answer
web_agent     → searches Tavily, generates answer from search results

Edges
------
START → router
router → (conditional) → rag_agent | web_agent
rag_agent  → END
web_agent  → END
"""
from langgraph.graph import END, START, StateGraph

from src.agents.rag_agent import rag_agent_node
from src.agents.web_search_agent import web_search_agent_node
from src.graph.router import router_node
from src.graph.state import AgentState, Route


def _route_selector(state: AgentState) -> Route:
    """Conditional edge: read the route written by the router node."""
    return state.route or "web_search"


def build_graph():
    builder = StateGraph(AgentState)

    # ── Nodes ────────────────────────────────────────────────────────────────
    builder.add_node("router", router_node)
    builder.add_node("rag_agent", rag_agent_node)
    builder.add_node("web_agent", web_search_agent_node)

    # ── Edges ────────────────────────────────────────────────────────────────
    builder.add_edge(START, "router")

    builder.add_conditional_edges(
        "router",
        _route_selector,
        {
            "rag": "rag_agent",
            "web_search": "web_agent",
        },
    )

    builder.add_edge("rag_agent", END)
    builder.add_edge("web_agent", END)

    return builder.compile()


# Module-level singleton — import this in your entrypoint
graph = build_graph()
