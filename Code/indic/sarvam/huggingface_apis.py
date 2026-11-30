"""
Text completion with Sarvam's open 2B model through transformers (runs locally once downloaded).
Model: https://huggingface.co/sarvamai/sarvam-2b-v0.5
Ref notebook: https://colab.research.google.com/drive/1IZ-KJgzRAMr4Rm_-OWvWwnfTQwRxOknp?usp=sharing

By default the model is loaded only from the local Hugging Face cache; pass --download to fetch it (on Windows without
Developer Mode set HF_HUB_DISABLE_SYMLINKS=1 first). Uses the GPU when one is available.

    python huggingface_apis.py [--download] ["prompt"]
"""
import argparse
import sys

MODEL_ID = "sarvamai/sarvam-2b-v0.5"
DEFAULT_PROMPT = "छत्रपती शिवाजी महाराजांच्या साम्राज्याची राजधानी :"

GEN_KWARGS = {
    "do_sample": False,  # deterministic, the old temperature 0.01
    "repetition_penalty": 1.2,  # discourage repeating recently generated tokens
    "max_new_tokens": 256,
    "stop_strings": ["</s>", "\n\n"],  # stop at these strings (needs the tokenizer passed in)
}


def make_pipeline(model_id=MODEL_ID, local_files_only=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=local_files_only)
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, device=device, return_full_text=False)
    return pipe, tokenizer


def gen(pipe, tokenizer, prompt):
    prompt = prompt.rstrip()  # a trailing space hurts generation
    output = pipe(prompt, tokenizer=tokenizer, **GEN_KWARGS)
    return output[0]["generated_text"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sarvam 2B text completion")
    parser.add_argument("prompt", nargs="?", default=DEFAULT_PROMPT)
    parser.add_argument("--download", action="store_true", help="allow downloading the model")
    args = parser.parse_args(argv)
    try:
        pipe, tokenizer = make_pipeline(local_files_only=not args.download)
    except OSError:
        print(f"{MODEL_ID} is not in the local cache. Rerun with --download.")
        return None
    text = gen(pipe, tokenizer, args.prompt)
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))
    return text


if __name__ == "__main__":
    main()
