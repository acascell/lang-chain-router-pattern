"""
Router node.

Asks the LLM to classify the user query into one of two routes:
  - "rag"        → answer lives in the vector store (private docs, domain knowledge)
  - "web_search" → answer requires real-time or general internet knowledge
"""
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from src.config import settings
from src.graph.state import AgentState, Route


_ROUTER_SYSTEM_PROMPT = """You are a query router for a semi-autonomous AI agent.

Your only job is to decide where a user question should be answered:

1. **rag**        – Use when the question is about proprietary / internal documents,
                    product knowledge, SOPs, or any topic likely covered in the
                    private knowledge base.

2. **web_search** – Use when the question requires up-to-date information, current
                    events, general world knowledge, or anything NOT likely in the
                    private knowledge base.

Respond ONLY with a JSON object matching the schema you are given. No prose.
"""


class RouterDecision(BaseModel):
    route: Route = Field(description="Either 'rag' or 'web_search'")
    reasoning: str = Field(description="One-sentence explanation of the routing decision")


def router_node(state: AgentState) -> dict:
    """Classify the latest user message and return the chosen route."""
    llm = ChatOllama(
        model=settings.llm_model,
        temperature=0,
        base_url=settings.ollama_base_url,
    ).with_structured_output(RouterDecision)

    last_human = next(
        (m for m in reversed(state.messages) if isinstance(m, HumanMessage)),
        None,
    )
    if last_human is None:
        # Fallback: nothing to route
        return {"route": "web_search"}

    decision: RouterDecision = llm.invoke(
        [
            SystemMessage(content=_ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=last_human.content),
        ]
    )

    print(f"[Router] → {decision.route}  ({decision.reasoning})")
    return {"route": decision.route}
