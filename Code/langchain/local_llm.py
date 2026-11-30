"""One place to choose the chat model for the LangChain example scripts.

Default: a small model served by LM Studio on your own computer through its OpenAI-compatible local
server, so no API key and no per-token charge.

    1. In LM Studio, load a small chat model (default id "qwen/qwen3-1.7b") and start the local server
       (Developer tab, default address http://localhost:1234).
    2. Run any example in this folder.

Environment variables (all optional):
    LLM_BASE_URL   server address               (default http://localhost:1234/v1)
    LLM_API_KEY    key, if the server needs one (LM Studio ignores it; default "lm-studio")
    LLM_MODEL      model id the server lists    (default qwen/qwen3-1.7b)

Cloud providers are optional alternatives; keys only ever come from the environment, for example:
    # from langchain_groq import ChatGroq                  # needs GROQ_API_KEY
    # llm = ChatGroq(model="llama-3.3-70b-versatile")
    # from langchain.chat_models import init_chat_model    # any provider in one line
    # llm = init_chat_model("groq:llama-3.1-8b-instant")
"""
import os

DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_API_KEY = "lm-studio"
DEFAULT_MODEL = "qwen/qwen3-1.7b"


def get_llm(temperature=0.0, **kwargs):
    """Chat model for the local OpenAI-compatible server (LM Studio by default)."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        base_url=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        api_key=os.environ.get("LLM_API_KEY", DEFAULT_API_KEY),
        model=os.environ.get("LLM_MODEL", DEFAULT_MODEL),
        temperature=temperature,
        **kwargs,
    )


if __name__ == "__main__":
    print("model  :", os.environ.get("LLM_MODEL", DEFAULT_MODEL))
    print("server :", os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL))
