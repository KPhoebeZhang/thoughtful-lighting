"""GPU + model smoke test.

Usage: python scripts/hello_gpu.py /path/to/local/model_dir
"""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    print(f"torch version:          {torch.__version__}")
    print(f"torch.version.cuda:     {torch.version.cuda}")
    print(f"torch.cuda.is_available: {torch.cuda.is_available()}")

    if len(sys.argv) < 2:
        sys.exit("Usage: python scripts/hello_gpu.py /path/to/local/model_dir")
    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA is not available; refusing to run on CPU.")

    model_path = sys.argv[1]
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Loading model from: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    model.eval()

    messages = [
        {
            "role": "user",
            "content": "It's 10pm and I'm reading in the living room. "
            "How should the lights be set? Answer in one or two sentences.",
        }
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    # The chat template already adds special tokens, so don't add them twice.
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True)
    print("---- reply ----")
    print(reply.strip())


if __name__ == "__main__":
    main()
