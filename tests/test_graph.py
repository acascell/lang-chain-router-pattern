"""
Integration-style tests for the compiled graph.

Both agent nodes are mocked so no real API calls are made.
"""
from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage

from src.graph.router import RouterDecision
from src.graph.state import AgentState
from src.graph.graph import build_graph


@patch("src.agents.rag_agent.load_retriever")
@patch("src.agents.rag_agent.ChatOllama")
@patch("src.graph.router.ChatOllama")
def test_graph_routes_to_rag(mock_router_llm, mock_rag_llm, mock_retriever):
    # Router → rag
    rag_decision = RouterDecision(route="rag", reasoning="internal")
    mock_router_llm.return_value.with_structured_output.return_value.invoke.return_value = rag_decision

    # RAG agent → answer
    mock_retriever.return_value.invoke.return_value = []
    mock_rag_llm.return_value.invoke.return_value.content = "RAG answer"

    g = build_graph()
    state = AgentState(messages=[HumanMessage(content="explain our process")])
    result = g.invoke(state)

    assert result["answer"] == "RAG answer"


@patch("src.agents.web_search_agent.get_web_search_tool")
@patch("src.agents.web_search_agent.ChatOllama")
@patch("src.graph.router.ChatOllama")
def test_graph_routes_to_web(mock_router_llm, mock_web_llm, mock_search_tool):
    # Router → web_search
    web_decision = RouterDecision(route="web_search", reasoning="current events")
    mock_router_llm.return_value.with_structured_output.return_value.invoke.return_value = web_decision

    # Web agent → answer
    mock_search_tool.return_value.invoke.return_value = [
        {"url": "https://example.com", "content": "some news"}
    ]
    mock_web_llm.return_value.invoke.return_value.content = "Web answer"

    g = build_graph()
    state = AgentState(messages=[HumanMessage(content="latest python release")])
    result = g.invoke(state)

    assert result["answer"] == "Web answer"
