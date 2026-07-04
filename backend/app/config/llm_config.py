import os

from langchain_ollama import ChatOllama
from langchain_core.callbacks import StreamingStdOutCallbackHandler


class LLMConfig(object):
    """
    Backend LLM configuration parameters.
    """
    pass


class OllamaConfig(LLMConfig):
    """
    Configuration for Ollama LLM.
    """

    model_name = os.getenv("OLLAMA_LLM_MODEL", "llama3.2:3b")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")

    llm = ChatOllama(
        model=model_name,
        base_url=base_url,
        streaming=True,
        callbacks=[StreamingStdOutCallbackHandler()],
        temperature=0,
    )