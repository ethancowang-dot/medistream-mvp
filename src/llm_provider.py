"""LLM Provider Factory — swap between OpenAI and Gemini with one config flag.

Usage:
    from src.llm_provider import get_llm, get_embeddings

    llm = get_llm()           # returns ChatOpenAI or ChatGoogleGenerativeAI
    embeddings = get_embeddings()  # returns OpenAIEmbeddings or GoogleGenerativeAIEmbeddings

Switch provider by setting LLM_PROVIDER=openai or LLM_PROVIDER=gemini in .env
"""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings

from src.config import get_settings

logger = logging.getLogger("medistream.llm_provider")


def get_llm(temperature: float = 0.1, streaming: bool = False) -> BaseChatModel:
    """Get the configured LLM instance.

    Automatically selects OpenAI or Gemini based on LLM_PROVIDER setting.

    Args:
        temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative).
        streaming: Enable streaming output.

    Returns:
        A LangChain-compatible chat model.
    """
    settings = get_settings()

    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY not set. Get a free key at https://aistudio.google.com"
            )

        logger.debug(f"Using Gemini: {settings.gemini_model}")
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=temperature,
            streaming=streaming,
            convert_system_message_to_human=True,  # Gemini requires this
        )

    else:  # openai
        from langchain_openai import ChatOpenAI

        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY not set in .env")

        logger.debug(f"Using OpenAI: {settings.openai_model}")
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=temperature,
            streaming=streaming,
        )


def get_llm_with_tools(tools: list, temperature: float = 0.1) -> BaseChatModel:
    """Get LLM with tools bound for function calling.

    Note: Gemini uses `bind_tools`; OpenAI uses `bind_tools` too — same API.

    Args:
        tools: List of LangChain tools to bind.
        temperature: Sampling temperature.

    Returns:
        LLM with tools bound.
    """
    return get_llm(temperature=temperature).bind_tools(tools)


def get_embeddings() -> Embeddings:
    """Get the configured embeddings model.

    Returns:
        A LangChain-compatible embeddings model.
    """
    settings = get_settings()

    if settings.llm_provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY not set. Get a free key at https://aistudio.google.com"
            )

        logger.debug(f"Using Gemini Embeddings: {settings.gemini_embedding_model}")
        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=settings.gemini_api_key,
        )

    else:  # openai
        from langchain_openai import OpenAIEmbeddings

        logger.debug(f"Using OpenAI Embeddings: {settings.openai_embedding_model}")
        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key,
        )


def get_provider_name() -> str:
    """Get the current provider display name for logging/UI."""
    settings = get_settings()
    if settings.llm_provider == "gemini":
        return f"🟢 Gemini ({settings.gemini_model})"
    return f"🔵 OpenAI ({settings.openai_model})"
