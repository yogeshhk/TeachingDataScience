"""
Sarvam AI Python SDK tour: chat, summarisation, question answering and translation.
Adapted from https://medium.com/@rajveer.rathod1301/getting-started-with-sarvam-ai-a-complete-python-sdk-guide-37dd33fbb60b
and ported to sarvamai 0.1.x (translation lives in client.text.translate with its own models).

Cloud API: set SARVAM_API_KEY in the environment. For an offline path see ../local/indic_local.py.

    python savamai_testing.py
"""
import os
import sys

CHAT_MODEL = "sarvam-m"
TRANSLATE_MODEL = "mayura:v1"  # or "sarvam-translate:v1" for all supported languages


def initialize_client(api_key=None):
    from sarvamai import SarvamAI

    api_key = api_key or os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise ValueError("Set SARVAM_API_KEY in the environment.")
    return SarvamAI(api_subscription_key=api_key)


def _chat(client, prompt, max_tokens, temperature):
    response = client.chat.completions(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return response.choices[0].message.content


def generate_text(client, prompt, max_tokens=100):
    try:
        return _chat(client, prompt, max_tokens, 0.7)
    except Exception as e:
        print(f"Error in text generation: {e}")
        return None


def translate_text(client, text, source_lang="en-IN", target_lang="hi-IN", model=TRANSLATE_MODEL):
    try:
        response = client.text.translate(
            input=text,
            source_language_code=source_lang,
            target_language_code=target_lang,
            model=model,
        )
        return response.translated_text
    except Exception as e:
        print(f"Error in translation: {e}")
        return None


def summarize_text(client, text):
    try:
        return _chat(client, f"Please summarize the following text:\n\n{text}", 150, 0.3)
    except Exception as e:
        print(f"Error in summarization: {e}")
        return None


def ask_question(client, context, question):
    try:
        return _chat(client, f"Context: {context}\n\nQuestion: {question}\n\nAnswer:", 100, 0.2)
    except Exception as e:
        print(f"Error in question answering: {e}")
        return None


def show(label, text):
    sys.stdout.buffer.write(f"{label}: {text}\n".encode("utf-8"))


def main():
    client = initialize_client()
    print("=== Sarvam AI SDK Demo ===\n")
    show("Poem", generate_text(client, "Write a short poem about artificial intelligence"))
    show("Summary", summarize_text(client, "Artificial Intelligence (AI) is a branch of computer science..."))
    show("QnA Answer", ask_question(client,
                                    "Python is a high-level programming language known for its simplicity and readability.",
                                    "What is Python known for?"))
    show("Marathi", translate_text(client, "Welcome to the workshop!", target_lang="mr-IN"))


if __name__ == "__main__":
    main()
