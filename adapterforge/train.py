"""LoRA training loop: python -m adapterforge.train --examples 2000 --epochs 4 --output adapters/n2000"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import SEED, read, target
from .model import BASE, prompt

IGNORE = -100


def encode(tokenizer, row: dict) -> tuple[list[int], list[int]]:
    """Token ids and labels. Only the answer and its end marker are learned, not the request."""
    question = tokenizer(prompt(row["text"]), add_special_tokens=False)["input_ids"]
    answer = tokenizer(target(row["intent"], row["slots"]) + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return question + answer, [IGNORE] * len(question) + answer


def collate(items, pad: int):
    width = max(len(ids) for ids, _ in items)
    ids = torch.tensor([i + [pad] * (width - len(i)) for i, _ in items])
    labels = torch.tensor([x + [IGNORE] * (width - len(x)) for _, x in items])
    mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in items])
    return ids, labels, mask


def summed_loss(model, ids, labels, mask):
    """Loss over answer tokens. The output layer runs only where it is needed.

    The vocabulary has 151,936 entries, so scoring every position would take several times the memory.
    """
    causal = model.get_base_model()
    hidden = causal.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
    wanted = labels[:, 1:]
    keep = wanted != IGNORE
    return cross_entropy(causal.lm_head(hidden[keep]).float(), wanted[keep], reduction="sum"), int(keep.sum())


def batches(data, size: int, rng: random.Random):
    """Random batches of similar length: shuffle, sort inside large chunks, then shuffle the batches."""
    order = list(range(len(data)))
    rng.shuffle(order)
    chunks = [sorted(order[i:i + size * 20], key=lambda j: len(data[j][0])) for i in range(0, len(order), size * 20)]
    out = [c[i:i + size] for c in chunks for i in range(0, len(c), size)]
    rng.shuffle(out)
    return [[data[j] for j in b] for b in out]


@torch.no_grad()
def validation_loss(model, data, size, pad):
    model.eval()
    total = count = 0
    for i in range(0, len(data), size):
        loss, n = summed_loss(model, *collate(data[i:i + size], pad))
        total, count = total + float(loss), count + n
    model.train()
    return total / count


def train(model, tokenizer, rows, validation, output: Path, epochs: int, batch: int = 16, rate: float = 5e-4, rank: int = 16, log=print) -> dict:
    random.seed(SEED)
    torch.manual_seed(SEED)
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    learned = [p for p in model.parameters() if p.requires_grad]
    data, check = [encode(tokenizer, r) for r in rows], [encode(tokenizer, r) for r in validation]
    optimizer = torch.optim.AdamW(learned, lr=rate, weight_decay=0.01)
    steps = epochs * math.ceil(len(data) / batch)
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps))))
    started, step, best, history = time.time(), 0, math.inf, []
    model.train()
    for epoch in range(1, epochs + 1):
        total = count = 0
        for group in batches(data, batch, random.Random(SEED + epoch)):
            loss, n = summed_loss(model, *collate(group, tokenizer.pad_token_id))
            (loss / n).backward()
            torch.nn.utils.clip_grad_norm_(learned, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            total, count, step = total + float(loss.detach()), count + n, step + 1
            if step % 25 == 0:
                log(f"step {step}/{steps}  loss {total / count:.4f}  {time.time() - started:.0f} s")
        loss = validation_loss(model, check, batch, tokenizer.pad_token_id)
        history.append({"epoch": epoch, "train_loss": total / count, "validation_loss": loss})
        log(json.dumps(history[-1]))
        if loss < best:  # the test questions play no part in this choice
            best = loss
            model.save_pretrained(output)
    info = {"examples": len(rows), "epochs": epochs, "batch": batch, "learning_rate": rate, "rank": rank, "seed": SEED, "trainable": sum(p.numel() for p in learned),
            "minutes": round((time.time() - started) / 60, 1), "history": history}
    (output / "training.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists. Choose another folder, so that a finished adapter is not overwritten.")
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    train(model, tokenizer, read("train")[:args.examples], read("dev"), args.output, args.epochs)


if __name__ == "__main__":
    main()
