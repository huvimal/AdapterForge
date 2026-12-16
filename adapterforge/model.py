"""Loading, prompting and generating with the small model."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-0.5B-Instruct"


def prompt(text: str) -> str:
    # No instructions and no label list: the adapter learns the task, so each request stays short.
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def load(adapter: str | None = None, base: str = BASE):
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return tokenizer, model.eval()


@torch.inference_mode()
def generate(tokenizer, model, prompts: list[str], batch: int = 16, limit: int = 120) -> list[str]:
    """Greedy answers in the original order. Similar lengths are grouped to waste less padding."""
    tokenizer.padding_side = "left"
    order, out = sorted(range(len(prompts)), key=lambda i: len(prompts[i])), [""] * len(prompts)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    for start in range(0, len(order), batch):
        chosen = order[start:start + batch]
        inputs = tokenizer([prompts[i] for i in chosen], return_tensors="pt", padding=True, add_special_tokens=False)
        done = model.generate(**inputs, max_new_tokens=limit, do_sample=False, temperature=None, top_p=None, top_k=None, eos_token_id=end, pad_token_id=tokenizer.pad_token_id)
        for i, ids in zip(chosen, done[:, inputs["input_ids"].shape[1]:], strict=True):
            out[i] = tokenizer.decode(ids, skip_special_tokens=True).strip()
    return out
