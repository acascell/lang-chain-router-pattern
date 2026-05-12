"""Shared prompt-building helpers."""
from langchain_core.messages import BaseMessage


def format_message_history(messages: list[BaseMessage], max_turns: int = 6) -> str:
    """
    Format the last `max_turns` messages as a readable string.
    Useful for injecting history into system prompts.
    """
    recent = messages[-max_turns:]
    lines = []
    for msg in recent:
        role = msg.__class__.__name__.replace("Message", "").upper()
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)
