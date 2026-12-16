"""A tiny random model and tokenizer are built here, so no download is needed."""
import json
import random
import tempfile
import unicodedata
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from tokenizers.decoders import ByteLevel as ByteDecoder
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from adapterforge.baselines import Classic
from adapterforge.data import convert, parse, target, tidy
from adapterforge.model import generate, load, prompt
from adapterforge.score import read_output, score
from adapterforge.train import IGNORE, batches, collate, encode, summed_loss, train

ROWS = [{"text": f"đặt báo thức lúc {n} giờ", "intent": "alarm_set", "slots": {"time": [f"{n} giờ"]}} for n in "một hai ba bốn".split()] + \
       [{"text": f"thời tiết ở {c}", "intent": "weather_query", "slots": {"place_name": [c]}} for c in ("huế", "đà nẵng", "hà nội", "cần thơ")]


def tiny():
    symbols = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE({s: i for i, s in enumerate(symbols)}, []))
    raw.pre_tokenizer, raw.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), ByteDecoder()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<|endoftext|>", additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    torch.manual_seed(1)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True))
    return tokenizer, model


class DataTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse("đánh thức tôi lúc [time : chín giờ  sáng] vào [date : thứ sáu] và [date : thứ bảy]"), {"time": ["chín giờ sáng"], "date": ["thứ sáu", "thứ bảy"]})

    def test_the_same_request_never_appears_in_training_and_test(self):
        def row(i, part, text):
            return json.dumps({"id": str(i), "partition": part, "utt": text, "annot_utt": text, "intent": "x"})
        parts = convert([row(1, "train", "Xin chào"), row(2, "train", "a"), row(3, "dev", "xin  chào"), row(4, "dev", "b"), row(5, "test", "xin chào")])
        self.assertEqual([[r["text"] for r in parts[p]] for p in ("train", "dev", "test")], [["a"], ["b"], ["xin chào"]])


class ScoreTests(unittest.TestCase):
    def test_perfect_and_broken_answers(self):
        right = [target(r["intent"], r["slots"]) for r in ROWS]
        self.assertEqual(score(ROWS, right)["exact"], 1)
        broken = score(ROWS, ["```json\n" + right[0] + "\n```"] + right[1:])
        self.assertEqual((broken["valid_json"], broken["exact"]), (7 / 8, 7 / 8))

    def test_partly_right_and_invented(self):
        r = score(ROWS[:1], [target("alarm_set", {"time": ["một giờ"], "date": ["thứ hai"]})])
        self.assertEqual((r["intent"], r["exact"], r["invented_values"]), (1, 0, 1))
        self.assertAlmostEqual(r["slots_f1"], 2 / 3)

    def test_two_ways_of_storing_accents_are_the_same_answer(self):
        apart = unicodedata.normalize("NFD", ROWS[0]["text"])
        row = {"text": apart, "intent": "alarm_set", "slots": {"time": [unicodedata.normalize("NFD", "một giờ")]}}
        r = score([row], [target("alarm_set", {"time": ["một giờ"]})])
        self.assertEqual((r["exact"], r["invented_values"]), (1, 0))
        self.assertEqual(tidy(apart), ROWS[0]["text"])

    def test_wrong_shapes_are_refused(self):
        for text in ("", "[]", '{"intent":"x"}', '{"intent":"x","slots":{"a":"b"}}', '{"intent":"x","slots":{},"extra":1}', '{"intent":1,"slots":{}}'):
            self.assertIsNone(read_output(text), text)


class TrainingTests(unittest.TestCase):
    def test_only_the_answer_is_learned(self):
        tokenizer, _ = tiny()
        ids, labels = encode(tokenizer, ROWS[0])
        learned = [i for i, label in zip(ids, labels, strict=True) if label != IGNORE]
        self.assertEqual(tokenizer.decode(learned), target(ROWS[0]["intent"], ROWS[0]["slots"]) + "<|im_end|>")

    def test_loss_matches_the_library_and_ignores_padding(self):
        from peft import LoraConfig, get_peft_model
        tokenizer, base = tiny()
        model = get_peft_model(base, LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM")).eval()
        items = [encode(tokenizer, r) for r in (ROWS[0], ROWS[7])]
        ids, labels, mask = collate(items, tokenizer.pad_token_id)
        loss, n = summed_loss(model, ids, labels, mask)
        self.assertAlmostEqual(float(loss) / n, float(model(input_ids=ids, labels=labels, attention_mask=mask).loss), 4)
        alone = sum(float(summed_loss(model, *collate([i], tokenizer.pad_token_id))[0]) for i in items)
        self.assertAlmostEqual(float(loss), alone, 2)

    def test_every_example_is_used_once_per_epoch(self):
        data = [([0] * random.Random(i).randint(1, 9), i) for i in range(101)]
        self.assertEqual(sorted(i for b in batches(data, 8, random.Random(1)) for _, i in b), list(range(101)))

    def test_training_lowers_the_loss_and_the_saved_adapter_loads(self):
        tokenizer, base = tiny()
        with tempfile.TemporaryDirectory() as folder:
            tokenizer.save_pretrained(f"{folder}/base")
            base.save_pretrained(f"{folder}/base")
            info = train(base, tokenizer, ROWS, ROWS[:2], Path(folder) / "a", epochs=12, batch=4, rate=0.02, log=lambda *_: None)
            self.assertLess(info["history"][-1]["train_loss"], info["history"][0]["train_loss"] - 0.1)
            tokenizer, model = load(f"{folder}/a", f"{folder}/base")
            outputs = generate(tokenizer, model, [prompt(r["text"]) for r in ROWS], batch=3, limit=12)
            self.assertEqual(outputs[5], generate(tokenizer, model, [prompt(ROWS[5]["text"])], limit=12)[0])


class ApiTests(unittest.TestCase):
    def test_extract(self):
        import os
        from unittest.mock import patch

        from fastapi.testclient import TestClient

        import api
        from adapterforge.predict import Extractor
        answers = {"mấy giờ rồi": target("datetime_query", {}), "thời tiết huế": target("weather_query", {"place_name": ["huế"], "date": ["mai"]}), "x": "no json"}
        with patch.dict(os.environ, {"ADAPTER": "a"}), patch("adapterforge.predict.load", return_value=(None, None)), \
                patch("adapterforge.predict.generate", side_effect=lambda t, m, p: [next(a for q, a in answers.items() if p[0] == prompt(q))]), TestClient(api.app) as client:
            self.assertIsInstance(client.app.state.extractor, Extractor)
            self.assertEqual(client.post("/extract", json={"text": " mấy  giờ rồi "}).json(), {"intent": "datetime_query", "slots": {}, "not_in_request": []})
            self.assertEqual(client.post("/extract", json={"text": "thời tiết huế"}).json()["not_in_request"], ["mai"])
            self.assertEqual(client.post("/extract", json={"text": "x"}).status_code, 502)
            self.assertEqual(client.post("/extract", json={"text": "  "}).status_code, 422)


class BaselineTests(unittest.TestCase):
    def test_classic_learns_and_copies_words(self):
        system = Classic(ROWS * 3)
        self.assertEqual(system("thời tiết ở đà nẵng"), target("weather_query", {"place_name": ["đà nẵng"]}))


if __name__ == "__main__":
    unittest.main()
