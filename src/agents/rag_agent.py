"""
RAG Agent node.

1. Retrieves relevant chunks from the FAISS vector store.
2. Passes the context + question to the LLM to generate a grounded answer.
3. Writes the answer back to state.
"""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.config import settings
from src.graph.state import AgentState
from src.tools.rag_retriever import load_retriever


_RAG_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY
the context retrieved from the knowledge base below.

If the context does not contain enough information to answer confidently, say so clearly
rather than guessing.

Context:
{context}
"""


def rag_agent_node(state: AgentState) -> dict:
    """Retrieve relevant documents, then generate a grounded answer."""
    last_human = next(
        (m for m in reversed(state.messages) if isinstance(m, HumanMessage)),
        None,
    )
    if last_human is None:
        return {"answer": "No question found in conversation history."}

    query: str = last_human.content  # type: ignore[assignment]

    try:
        retriever = load_retriever(k=4)
        docs = retriever.invoke(query)
        context = "\n\n---\n\n".join(doc.page_content for doc in docs)
    except FileNotFoundError as exc:
        context = ""
        print(f"[RAG Agent] Warning: {exc}")

    llm = ChatOllama(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        base_url=settings.ollama_base_url,
    )

    system = SystemMessage(content=_RAG_SYSTEM_PROMPT.format(context=context or "No context available."))
    response = llm.invoke([system, HumanMessage(content=query)])

    answer: str = response.content  # type: ignore[assignment]
    print(f"[RAG Agent] Answer generated ({len(answer)} chars)")

    return {
        "messages": [AIMessage(content=answer)],
        "answer": answer,
    }
