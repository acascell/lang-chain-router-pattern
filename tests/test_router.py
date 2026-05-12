"""
Unit tests for the router node.

These tests mock the LLM call so they run without real API keys.
"""
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import HumanMessage

from src.graph.router import RouterDecision, router_node
from src.graph.state import AgentState


@pytest.fixture()
def rag_decision():
    return RouterDecision(route="rag", reasoning="internal doc question")


@pytest.fixture()
def web_decision():
    return RouterDecision(route="web_search", reasoning="real-time question")


def _state_with(query: str) -> AgentState:
    return AgentState(messages=[HumanMessage(content=query)])


@patch("src.graph.router.ChatOllama")
def test_router_returns_rag(mock_llm_cls, rag_decision):
    mock_llm_cls.return_value.with_structured_output.return_value.invoke.return_value = rag_decision
    result = router_node(_state_with("What does our SOP say about maintenance?"))
    assert result["route"] == "rag"


@patch("src.graph.router.ChatOllama")
def test_router_returns_web_search(mock_llm_cls, web_decision):
    mock_llm_cls.return_value.with_structured_output.return_value.invoke.return_value = web_decision
    result = router_node(_state_with("What is the latest news about Python 3.14?"))
    assert result["route"] == "web_search"


def test_router_empty_messages_falls_back_to_web():
    """If the state has no HumanMessage, router falls back to web_search."""
    state = AgentState(messages=[])
    result = router_node(state)
    assert result["route"] == "web_search"
