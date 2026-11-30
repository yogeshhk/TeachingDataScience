"""Chat models and message lists: system, human and AI messages in one conversation.

Default: the local LM Studio server (see local_llm.py). Alternatives are shown in build_model().
Qwen3 models default to a "thinking" mode that can use up the max_tokens budget before answering;
appending "/no_think" to the last human message turns it off.
"""
import os

from langchain.messages import AIMessage, HumanMessage, SystemMessage

from local_llm import get_llm

CONVERSATION = [
    SystemMessage("You are a helpful assistant that translates English to French."),
    HumanMessage("Translate: I love programming."),
    AIMessage("J'adore la programmation."),
    HumanMessage("Translate: I love building applications. /no_think"),
]


def build_model(kind="server"):
    """kind: "server" (LM Studio, default) or "llamacpp" (GGUF file in-process, no server)."""
    if kind == "llamacpp":
        # In-process llama.cpp, CPU only. Set GGUF_PATH to a downloaded .gguf file, for example the
        # Qwen3-1.7B Q4_K_M file from the lmstudio-community models.
        from langchain_community.chat_models import ChatLlamaCpp

        return ChatLlamaCpp(
            model_path=os.environ["GGUF_PATH"],
            n_ctx=4096,
            temperature=0.7,
            max_tokens=1000,
            n_gpu_layers=0,
            verbose=False,
        )
    # Cloud alternative in one line (needs the provider key in the environment):
    # from langchain.chat_models import init_chat_model
    # return init_chat_model("groq:llama-3.3-70b-versatile", temperature=0.7, timeout=30, max_tokens=1000)
    return get_llm(temperature=0.7, max_tokens=1000, timeout=120)


def main(model=None):
    model = model or build_model(os.environ.get("MODEL_KIND", "server"))
    response = model.invoke(CONVERSATION)
    print(response.content)  # for example: J'adore creer des applications.
    return response


if __name__ == "__main__":
    main()
