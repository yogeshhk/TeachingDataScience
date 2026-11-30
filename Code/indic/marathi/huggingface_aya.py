"""
Marathi to English translation and a Hindi question with Aya 101, a multilingual seq2seq model.
Ref: https://huggingface.co/CohereForAI/aya-101

The model is large (about 13B parameters, tens of GB). By default the script only loads it from the local Hugging Face
cache; pass --download to fetch it (on Windows without Developer Mode set HF_HUB_DISABLE_SYMLINKS=1 first). A local
alternative without any download: ../local/indic_local.py with a model loaded in LM Studio.

    python huggingface_aya.py [--download]
"""
import argparse
import sys

CHECKPOINT = "CohereForAI/aya-101"
PROMPTS = [
    # Marathi to English translation
    "Translate to English: मी एक ए. आय. द्वारा तयार केलेले महाभाषा समीकरण संच आहे.",
    # Hindi: why are there so many languages in India?
    "भारत में इतनी सारी भाषाएँ क्यों हैं?",
]


def load_model(checkpoint=CHECKPOINT, local_files_only=True):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=local_files_only)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=local_files_only)
    return tokenizer, model


def generate(tokenizer, model, prompt, max_new_tokens=128):
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens)
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aya 101 translation demo")
    parser.add_argument("--download", action="store_true", help="allow downloading the model")
    args = parser.parse_args(argv)
    try:
        tokenizer, model = load_model(local_files_only=not args.download)
    except OSError:
        print(f"{CHECKPOINT} is not in the local cache. Rerun with --download, or use ../local/indic_local.py.")
        return None
    responses = []
    for prompt in PROMPTS:
        response = generate(tokenizer, model, prompt)
        responses.append(response)
        sys.stdout.buffer.write(f"for prompt {prompt} response is {response}\n".encode("utf-8"))
    return responses


if __name__ == "__main__":
    main()
