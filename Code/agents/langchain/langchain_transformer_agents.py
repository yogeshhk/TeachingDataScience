# Reference: Transformers Agent - Is this Hugging Face's LangChain Competitor? Sam Witteveen
# https://colab.research.google.com/drive/1HGpp1OI-o_ppHi2bHZsvV6QX9k5gsTIK?usp=sharing
"""Hugging Face code agents, the successor of "Transformers Agents", with custom tools.

History: the original script used transformers.tools (HfAgent, OpenAiAgent on text-davinci-003). Hugging Face
deprecated those agents and removed them from transformers (the installed 4.57 has neither transformers.tools
nor transformers.agents); their successor is the smolagents library. The LangChain imports of the old script
were unused. The file keeps its name so existing links still work.

What carried over and what did not:
- Kept: an agent that chats over several turns, a custom cat-image tool, questions about a web article.
- Changed: the model is a local OpenAI-compatible server (LM Studio by default) instead of OpenAI's
  retired text-davinci-003; the web page tool is defined here (requests + BeautifulSoup).
- Dropped: the remote Hub tools for image generation and image editing, and text-to-speech playback
  (gTTS, playsound), which the old HfAgent loaded implicitly and smolagents does not ship.

Model settings: LLM_BASE_URL (default http://localhost:1234/v1), LLM_API_KEY (default "lm-studio"),
LLM_MODEL (default "qwen/qwen3-1.7b").
"""
import os

from smolagents import CodeAgent, OpenAIServerModel, Tool

ARTICLE_URL = "https://techcrunch.com/2023/05/11/elon-musk-says-he-has-found-a-new-ceo-for-twitter/"


class CatImageFetcher(Tool):
    name = "cat_fetcher"
    description = "Fetches an actual image of a cat online. It takes no input and returns the image of a cat."
    inputs = {}
    output_type = "image"

    def forward(self):
        import requests
        from PIL import Image

        response = requests.get("https://cataas.com/cat", stream=True, timeout=30)
        response.raise_for_status()
        return Image.open(response.raw).resize((256, 256))


class WebPageText(Tool):
    name = "web_page_text"
    description = "Downloads a web page and returns its readable text (first 8000 characters)."
    inputs = {"url": {"type": "string", "description": "The full URL of the page to read."}}
    output_type = "string"

    def forward(self, url: str) -> str:
        import requests
        from bs4 import BeautifulSoup

        html = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"}).text
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return " ".join(soup.get_text(" ").split())[:8000]


def make_model():
    """The local OpenAI-compatible model, set by environment variables."""
    return OpenAIServerModel(
        model_id=os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
        api_base=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
        api_key=os.environ.get("LLM_API_KEY", "lm-studio"),
    )


def build_agent(model=None):
    """A code agent with the two custom tools; pass a model to override the local default."""
    return CodeAgent(tools=[CatImageFetcher(), WebPageText()], model=model or make_model(),
                     additional_authorized_imports=["PIL"])


def show_image(img):
    img.show()


def chat_session1(agent):
    """Several questions about one article; reset=False keeps the agent's memory between them."""
    print(agent.run(f"Who is the possible new twitter ceo based on this article at {ARTICLE_URL} ?"))
    print(agent.run("Who was the former twitter ceo based on that article?", reset=False))
    print(agent.run("Translate the title of that article into French", reset=False))
    print(agent.run("Summarize that article for me", reset=False))


def main():
    agent = build_agent()
    print("Agent is ready")

    # .run() starts afresh by default; pass reset=False to continue the same conversation
    cat = agent.run("Fetch an image of a cat and return it as the final answer.")
    if hasattr(cat, "show"):
        show_image(cat)

    chat_session1(agent)


if __name__ == "__main__":
    main()
