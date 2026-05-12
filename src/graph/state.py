from typing import Annotated, Literal
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


Route = Literal["rag", "web_search"]


class AgentState(BaseModel):
    """Shared state that flows through every node in the graph."""

    # Full conversation history; new messages are appended via add_messages reducer
    messages: Annotated[list, add_messages] = Field(default_factory=list)

    # Set by the router node; consumed by the conditional edge
    route: Route | None = None

    # Final answer assembled by whichever agent ran
    answer: str = ""
