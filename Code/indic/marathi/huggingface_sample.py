"""
Marathi text generation with MahaMarathi 7B, a Llama-based base model.
Ref: https://huggingface.co/marathi-llm/MahaMarathi-7B-v24.01-Base

The model is about 14 GB. By default the script only loads it from the local Hugging Face cache; pass --download to
fetch it (on Windows without Developer Mode set HF_HUB_DISABLE_SYMLINKS=1 first). A local alternative without any
download: ../local/indic_local.py with a model loaded in LM Studio.

    python huggingface_sample.py [--download] ["prompt"]
"""
import argparse
import sys

MODEL_ID = "marathi-llm/MahaMarathi-7B-v24.01-Base"
DEFAULT_PROMPT = "मी एक ए. आय. द्वारा तयार केलेले महाभाषा समीकरण संच आहे."


def load_model(model_id=MODEL_ID, local_files_only=True):
    """Tokenizer and model through the Auto classes (current transformers API, `dtype` instead of `torch_dtype`)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=local_files_only)
    return tokenizer, model


def generate(tokenizer, model, prompt, max_new_tokens=30):
    inputs = tokenizer(prompt, return_tensors="pt")
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return tokenizer.batch_decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("prompt", nargs="?", default=DEFAULT_PROMPT)
    parser.add_argument("--download", action="store_true", help="allow downloading the model")
    args = parser.parse_args(argv)
    try:
        tokenizer, model = load_model(local_files_only=not args.download)
    except OSError:
        print(f"{MODEL_ID} is not in the local cache. Rerun with --download, or use ../local/indic_local.py.")
        return None
    response = generate(tokenizer, model, args.prompt)
    sys.stdout.buffer.write(f"for prompt {args.prompt} response is {response}\n".encode("utf-8"))
    return response


if __name__ == "__main__":
    main()
