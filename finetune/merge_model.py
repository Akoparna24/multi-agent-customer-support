"""
Phase 5, step 2a: merge the LoRA adapter into the base model and save it,
ready for conversion to llama.cpp's GGUF format.

Run from the project root:
    python finetune/merge_model.py

Output: finetune/merged/  (a normal Hugging Face model folder, about 3.2 GB in float32)
"""
import argparse
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM

BASE = "Qwen/Qwen3.5-0.8B"
ADAPTER = "Akoparna24/cloudnest-ticket-classifier-qwen3.5-0.8b-lora"
OUT = Path("finetune/merged")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32",
                        help="float32 keeps the small fine-tuning changes exactly (about 3.2 GB); "
                             "bfloat16 is half the size but can round some of them away")
    args = parser.parse_args()

    print("Loading base model and adapter ...")
    try:
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, ADAPTER)

    print("Merging the adapter into the model weights ...")
    model = model.merge_and_unload()
    model = model.to(getattr(torch, args.dtype))
    print(f"Saving in {args.dtype}")

    if OUT.exists():
        shutil.rmtree(OUT)
    model.save_pretrained(OUT)

    # Copy ONLY the original tokenizer files from the base model, so llama.cpp's
    # converter recognises the Qwen3.5 tokenizer. The download folder can also hold
    # the base model's own weights and config (from earlier downloads): never copy those.
    TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                       "special_tokens_map.json", "chat_template.jinja"]
    tok_dir = Path(snapshot_download(BASE, allow_patterns=TOKENIZER_FILES))
    for name in TOKENIZER_FILES:
        if (tok_dir / name).exists():
            shutil.copyfile(tok_dir / name, OUT / name)

    # Safety check: the folder must contain only OUR merged weights
    weights = sorted(p.name for p in OUT.glob("*.safetensors"))
    print(f"Weight files: {weights}")
    if any("of-" in w for w in weights) and "model.safetensors" in weights:
        raise SystemExit("ERROR: base-model weight files ended up in the merged folder.")

    print(f"Saved merged model to {OUT}/:")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:40s} {f.stat().st_size / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()