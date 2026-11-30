"""Using an LLM directly: complete, stream, chat, images and tool calling.

Docs: https://docs.llamaindex.ai/en/stable/understanding/using_llms/using_llms/
Model: local LM Studio server by default (see local_models.py).
"""
from llama_index.core.llms import ChatMessage, ImageBlock, TextBlock
from llama_index.core.tools import FunctionTool

from local_models import get_llm


def basics(llm):
    print(llm.complete("William Shakespeare is "))

    for token in llm.stream_complete("William Shakespeare is "):
        print(token.delta, end="", flush=True)
    print()

    messages = [
        ChatMessage(role="system", content="You are a helpful assistant."),
        ChatMessage(role="user", content="Tell me a joke."),
    ]
    print(llm.chat(messages))


def describe_image(llm, path="image.png"):
    """Needs a vision model loaded in LM Studio."""
    messages = [ChatMessage(role="user", blocks=[ImageBlock(path=path),
                                                 TextBlock(text="Describe the image in a few sentences.")])]
    print(llm.chat(messages).message.content)


def generate_song(name: str, artist: str) -> dict:
    """Generates a song with provided name and artist."""
    return {"name": name, "artist": artist}


def tool_call(llm):
    # Models that support tool calling (most current local models do) pick the tool and its arguments
    tool = FunctionTool.from_defaults(fn=generate_song)
    response = llm.predict_and_call([tool], "Pick a random song for me")
    print(str(response))
    return response


def main():
    llm = get_llm()
    basics(llm)
    tool_call(llm)


if __name__ == "__main__":
    main()
