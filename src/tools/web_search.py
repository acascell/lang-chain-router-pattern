"""
Thin wrapper around TavilySearchResults so the rest of the codebase
is decoupled from the underlying implementation.
"""
from langchain_community.tools.tavily_search import TavilySearchResults

from src.config import settings


def get_web_search_tool(max_results: int = 5) -> TavilySearchResults:
    """Return a configured Tavily search tool."""
    return TavilySearchResults(
        max_results=max_results,
        api_key=settings.tavily_api_key,
        include_answer=True,
        include_raw_content=False,
    )
