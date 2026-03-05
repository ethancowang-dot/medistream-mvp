"""RAG retrieval chain with source grounding.

Ensures answers are grounded in actual clinical documents,
preventing hallucination — a key requirement for medical AI.
"""

from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from src.llm_provider import get_llm
from src.rag.embeddings import get_vector_store


RAG_SYSTEM_PROMPT = """You are a medical claims assistant AI. Your role is to help healthcare 
administrators understand patient records, verify claims eligibility, and provide clinical context.

CRITICAL RULES:
1. ONLY answer based on the provided context. Do NOT make up information.
2. If the context doesn't contain enough information, say so explicitly.
3. Always cite which source document(s) your answer is based on.
4. Use standard medical terminology and be precise.
5. Flag any potential discrepancies between clinical notes and claims data.

Context from clinical notes:
{context}

Question: {question}

Provide a grounded answer with source citations. Format:
- Answer the question clearly
- Under "Sources:", list which clinical notes/chunks informed your answer
- Under "Confidence:", rate HIGH/MEDIUM/LOW based on how well the context supports your answer"""


def format_docs(docs) -> str:
    """Format retrieved documents with metadata for context."""
    formatted = []
    for i, doc in enumerate(docs):
        meta = doc.metadata
        header = f"[Source {i+1}] Patient: {meta.get('patient_name', 'N/A')} | Type: {meta.get('note_type', 'N/A')}"
        formatted.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def get_rag_chain():
    """Build the RAG retrieval chain.

    Returns:
        A LangChain runnable that takes a question and returns a grounded answer.
    """
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},
    )

    llm = get_llm(temperature=0.1)

    prompt = ChatPromptTemplate.from_template(RAG_SYSTEM_PROMPT)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def retrieve_with_sources(query: str, k: int = 5) -> dict:
    """Retrieve relevant documents with their sources.

    Used by the agent tools for more structured access to RAG results.

    Args:
        query: Search query.
        k: Number of documents to retrieve.

    Returns:
        Dict with 'documents', 'sources', and 'answer'.
    """
    vector_store = get_vector_store()

    # Retrieve similar documents
    docs = vector_store.similarity_search_with_score(query, k=k)

    sources = []
    doc_texts = []
    for doc, score in docs:
        sources.append(
            {
                "patient_id": doc.metadata.get("patient_synthea_id", ""),
                "patient_name": doc.metadata.get("patient_name", ""),
                "note_type": doc.metadata.get("note_type", ""),
                "relevance_score": round(float(score), 4),
                "content_preview": doc.page_content[:200],
            }
        )
        doc_texts.append(doc.page_content)

    # Generate grounded answer
    llm = get_llm(temperature=0.1)

    context = format_docs([doc for doc, _ in docs])
    prompt = ChatPromptTemplate.from_template(RAG_SYSTEM_PROMPT)

    answer = (prompt | llm | StrOutputParser()).invoke(
        {"context": context, "question": query}
    )

    return {
        "answer": answer,
        "sources": sources,
        "num_documents": len(docs),
    }
