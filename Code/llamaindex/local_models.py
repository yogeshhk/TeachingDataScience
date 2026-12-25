"""One place to choose the language model and the embedding model for the LlamaIndex examples.

Default: a small model served by LM Studio on your own computer through its OpenAI-compatible local
server, so no API key and no per-token charge.

    1. In LM Studio, load a small chat model (default id "qwen/qwen3-1.7b") and start the local server
       (Developer tab, default address http://localhost:1234).
    2. Run any example in this folder.

Environment variables (all optional):
    LLM_BASE_URL   server address            (default http://localhost:1234/v1)
    LLM_API_KEY    key, if the server needs one (LM Studio ignores it; default "lm-studio")
    LLM_MODEL      model id the server lists  (default qwen/qwen3-1.7b)
    EMBED_MODEL    HuggingFace embedding model, runs locally (default BAAI/bge-small-en-v1.5)

Cloud providers are optional alternatives; keys only ever come from the environment, for example:
    # from llama_index.llms.groq import Groq            # needs GROQ_API_KEY
    # llm = Groq(model="openai/gpt-oss-20b")
    # from llama_index.llms.openai import OpenAI        # needs OPENAI_API_KEY
    # llm = OpenAI(model="gpt-6-luna", additional_kwargs={"reasoning_effort": "none"})
"""
import os

DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_API_KEY = "lm-studio"
DEFAULT_MODEL = "qwen/qwen3-1.7b"
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def get_llm(temperature=0.1, context_window=8192, **kwargs):
    """LlamaIndex LLM for the local OpenAI-compatible server (LM Studio by default)."""
    from llama_index.llms.openai_like import OpenAILike

    return OpenAILike(
        model=os.environ.get("LLM_MODEL", DEFAULT_MODEL),
        api_base=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        api_key=os.environ.get("LLM_API_KEY", DEFAULT_API_KEY),
        is_chat_model=True,
        is_function_calling_model=True,   # needed by FunctionAgent; LM Studio serves tool calls
        context_window=context_window,
        temperature=temperature,
        timeout=300,
        **kwargs,
    )


def get_embed_model():
    """Local HuggingFace embedding model (downloaded once, then runs offline on the CPU)."""
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL))


def configure_settings(llm=None, embed_model=None):
    """Set the global LlamaIndex Settings and return (llm, embed_model)."""
    from llama_index.core import Settings

    llm = llm or get_llm()
    embed_model = embed_model or get_embed_model()
    Settings.llm = llm
    Settings.embed_model = embed_model
    return llm, embed_model


if __name__ == "__main__":
    print("model   :", os.environ.get("LLM_MODEL", DEFAULT_MODEL))
    print("server  :", os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL))
    print("embed   :", os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL))
