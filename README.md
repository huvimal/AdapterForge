# AdapterForge

Fine-tunes a small language model with LoRA to turn Vietnamese requests into structured data, then checks whether that was worth it. A much larger prompted model and a simple classic model answer the same questions. The format looks like this:

```text
đặt báo thức lúc sáu giờ sáng mai
{"intent": "alarm_set", "slots": {"time": ["sáu giờ sáng"], "date": ["mai"]}}
```

## Results

300 test requests from the public [MASSIVE](https://github.com/alexa/massive) data, with 60 intents and 55 kinds of slots. An answer is right only if the intent and every slot match:

| System | Everything right | Intent right | Slot F1 | Time per request |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B, prompted | 36.0% | 66.7% | 41.9% | 1.4 s |
| Qwen2.5 7B, prompted | 54.7% | 80.0% | 64.9% | 21.1 s |
| TF-IDF and linear models, 8,000 examples | 61.7% | 85.3% | 67.3% | under 0.01 s |
| **Qwen2.5 0.5B, fine-tuned on the same 8,000 examples** | **62.0%** | **87.0%** | **70.1%** | **2.3 s** |

- **Fine-tuning made a 0.5B model better than a prompted 7B model**, by 7.3 points and at about a ninth of the time per request. The difference is larger than chance would explain (95% range 1.7 to 13.1 points).
- **A classic model was just as good.** It gets 61.7% right, trains in seconds on a CPU and never invents a value, because it can only copy words. For this task I would ship it, not the language model.
- **The language models make up words.** The fine-tuned model still wrote 10 slot values that are not in the request. The API reports these.

More data and more training both helped:

| Training examples | Everything right | Slot values made up | Training time |
| ---: | ---: | ---: | ---: |
| 500 (6 epochs) | 37.7% | 39 | 31 min |
| 2,000 (4 epochs) | 49.7% | 19 | 63 min |
| 8,000 (1 epoch) | 53.3% | 16 | 67 min |
| 8,000 (2 epochs) | 62.0% | 10 | 133 min |

The loss on validation data was still falling after the second epoch, so a third might help more.

The classic model reached 35.7%, 50.0% and 61.7% with the same amounts of data.

Both prompted models get the list of intents and slots and the five most similar training examples. Everything ran on free GitHub runners without a GPU. All answers are in [reports](reports).

## How it works

```mermaid
flowchart LR
    D[MASSIVE, Vietnamese] --> S[Remove repeated requests, fix the split]
    S --> T[Train LoRA on the answer only]
    T --> V[Keep the epoch with the lowest validation loss]
    V --> E[Score once on 300 test requests]
    E --> C[Compare with the prompted and classic models]
```

- **Only the answer is learned.** The request is masked, so the model does not spend capacity on predicting questions.
- **Training fits in ordinary memory.** The vocabulary has 151,936 entries. Scoring only the positions that matter avoids most of that cost.
- **Output is never repaired.** Anything but the exact JSON shape counts as wrong.
- **Vietnamese accents needed care.** 65 of the 300 requests store accented letters in a different but identical-looking form. Correct answers were counted as wrong until the scorer treated both forms as equal.

## Run it

```bash
pip install -r requirements-dev.txt
python -m adapterforge.data                                                     # 39 MB
python -m adapterforge.baselines classic
python -m adapterforge.train --examples 8000 --epochs 2 --output adapters/n8000  # about two hours on 4 CPUs
python -m adapterforge.evaluate adapters/n8000
python -m adapterforge.predict adapters/n8000 "đặt báo thức lúc sáu giờ sáng mai"
ADAPTER=adapters/n8000 uvicorn api:app --port 8517
```

No trained adapter is stored here. The `publish adapter` workflow on the Actions page trains one and attaches it to a release. On a pull request, the label `train` repeats every experiment and `train-8000-1` runs one.

Tests build a tiny model and need no download: `python -m unittest discover -s tests`

## Limits

- One run per setup, 300 test requests. Differences under about five points can be chance.
- Epochs differ between the training sizes, so the table shows the effect of data and training time together.
- Times compare different software: the fine-tuned model ran in PyTorch with full precision, the prompted ones in Ollama with 4-bit weights.
- The labels in MASSIVE are not always consistent, so 100% is not reachable.
- A larger base model, or a longer search for settings, could change the order.
