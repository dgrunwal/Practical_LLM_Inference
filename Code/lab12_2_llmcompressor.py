"""Lab 12.2 (was 91) [GPU-S]: quantize a real model with LLM Compressor; not run by run_all.sh.
    pip install llmcompressor
    python lab12_2_llmcompressor.py gptq     # W4A16, needs calibration data (the course recipe)
    python lab12_2_llmcompressor.py fp8      # FP8 W8A8 dynamic, no calibration data
    python lab12_2_llmcompressor.py awq      # AWQ W4A16, needs calibration data
    python lab12_2_llmcompressor.py gptq 64  # optional 2nd arg: calibration samples (default 256)
FP8 W8A8 runs natively on compute capability 8.9+ (L4, RTX 4090, H100); vLLM falls back
to W8A16 on Ampere. If an import has moved, check the current examples at
https://github.com/vllm-project/llm-compressor
"""
import os
import sys

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier

BASE = "Qwen/Qwen3-0.6B"
kind = sys.argv[1] if len(sys.argv) > 1 else "gptq"
NUM_SAMPLES = int(sys.argv[2]) if len(sys.argv) > 2 else 256
MAX_LEN = 2048
OUT = f"Qwen3-0.6B-{kind.upper()}"
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype="auto")
tok = AutoTokenizer.from_pretrained(BASE)

if kind == "fp8":
    recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])
    oneshot(model=model, recipe=recipe)
else:
    if kind == "awq":
        # Current main-branch API (examples/awq/llama_example.py): AWQ smoothing, then quantize.
        try:
            from llmcompressor.modifiers.transform.awq import AWQModifier
            recipe = [AWQModifier(duo_scaling="both"),
                      QuantizationModifier(targets=["Linear"], scheme="W4A16_ASYM", ignore=["lm_head"])]
        except ImportError:                          # older releases
            from llmcompressor.modifiers.awq import AWQModifier
            recipe = AWQModifier(targets=["Linear"], scheme="W4A16_ASYM", ignore=["lm_head"])
    else:
        recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
    # Build the calibration set ourselves. About a third of WikiText's lines are empty;
    # passing dataset="wikitext" lets the random sampler pick one, an empty line becomes
    # an empty FLOAT tensor, and calibration crashes with "Expected tensor for argument #1
    # 'indices' ... got torch.FloatTensor". So: drop empty lines, shuffle, take N, tokenize.
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds = ds.filter(lambda row: len(row["text"].strip()) > 0)
    ds = ds.shuffle(seed=42).select(range(NUM_SAMPLES))
    ds = ds.map(lambda row: tok(row["text"], truncation=True, max_length=MAX_LEN,
                                add_special_tokens=False),
                remove_columns=ds.column_names)
    oneshot(model=model, dataset=ds, recipe=recipe,
            max_seq_length=MAX_LEN, num_calibration_samples=NUM_SAMPLES)
model.save_pretrained(OUT, save_compressed=True)
tok.save_pretrained(OUT)


def folder_mb(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 1e6


print(f"{OUT} folder: {folder_mb(OUT):.0f} MB")
print(f"Serve it:      vllm serve ./{OUT}")
print(f"Benchmark it:  python lab5_1_benchmark_harness.py --url http://localhost:8000")
print(f"Evaluate it:   see the lm_eval line in gpu_runbook.sh")
