"""Open-source model settings for LlamaIndex: an LM Studio model for answers, a HuggingFace model for embeddings.

Two ways to talk to LM Studio:
    * OpenAILike (default, in local_models.py): the OpenAI-compatible server, any model it lists.
    * LMStudio (llama_index.llms.lmstudio): the dedicated integration; set LLM_CLIENT=lmstudio to use it.
The model id must match what LM Studio shows after loading the model (LLM_MODEL, default qwen/qwen3-1.7b).
"""
import os

from local_models import DEFAULT_BASE_URL, DEFAULT_MODEL, configure_settings, get_embed_model, get_llm


def build_llm(client=None):
    client = (client or os.environ.get("LLM_CLIENT", "openai_like")).lower()
    if client == "lmstudio":
        from llama_index.llms.lmstudio import LMStudio

        return LMStudio(
            model_name=os.environ.get("LLM_MODEL", DEFAULT_MODEL),
            base_url=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
            temperature=0.7,
            # LM Studio can be slow on long tasks; raise the timeout if needed
            request_timeout=600,
        )
    return get_llm(temperature=0.7)


def configure(client=None, show_device=True):
    """Apply the settings globally (Settings.llm and Settings.embed_model)."""
    if show_device:
        try:
            import torch

            print("CUDA available:", torch.cuda.is_available(), "| torch", torch.__version__)
        except ImportError:
            print("torch not installed: embeddings run on the CPU")
    llm = build_llm(client)
    # Local HuggingFace embeddings: more robust than asking the LM Studio server for embeddings
    embed_model = get_embed_model()
    configure_settings(llm=llm, embed_model=embed_model)
    print(f"LlamaIndex configured: {getattr(llm, 'model', getattr(llm, 'model_name', '?'))} + local embeddings")
    return llm, embed_model


if __name__ == "__main__":
    configure()
