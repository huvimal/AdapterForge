"""What the fine-tuned model has to beat.

python -m adapterforge.baselines classic     TF-IDF and logistic regression for intents, a word tagger for slots
python -m adapterforge.baselines prompt      a larger model with the label lists and similar examples (LLM_MODEL, LLM_BASE_URL)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request

from .data import labels, read, target
from .score import HEADER, line, score


def small_indices(matrix):
    """LinearSVC accepts only 32-bit indices, which some SciPy versions do not produce."""
    matrix.indices, matrix.indptr = matrix.indices.astype("int32"), matrix.indptr.astype("int32")
    return matrix


class Classic:
    """Linear models on characters and words. Trains in seconds and needs no language model."""

    def __init__(self, rows):
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline, make_union
        from sklearn.preprocessing import FunctionTransformer
        from sklearn.svm import LinearSVC
        texts = [r["text"] for r in rows]
        self.intent = make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)), LogisticRegression(C=20, max_iter=300))
        self.intent.fit(texts, [r["intent"] for r in rows])
        x, y = [], []
        for row, predicted in zip(rows, (r["intent"] for r in rows), strict=True):
            words = row["text"].split()
            x += [self.features(words, i, predicted) for i in range(len(words))]
            y += self.tags(words, row["slots"])
        self.tagger = make_pipeline(DictVectorizer(), FunctionTransformer(small_indices, accept_sparse=True), LinearSVC(C=0.3))
        self.tagger.fit(x, y)

    @staticmethod
    def tags(words, slots):
        tags = ["O"] * len(words)
        for name, values in slots.items():
            for value in values:
                part = value.split()
                for i in range(len(words) - len(part) + 1):
                    if words[i:i + len(part)] == part and all(t == "O" for t in tags[i:i + len(part)]):
                        tags[i:i + len(part)] = [f"B-{name}"] + [f"I-{name}"] * (len(part) - 1)
                        break
        return tags

    @staticmethod
    def features(words, i, intent):
        near = {f"w{d}": words[i + d].casefold() if 0 <= i + d < len(words) else "<edge>" for d in (-2, -1, 0, 1, 2)}
        return near | {"intent": intent, "digit": any(c.isdigit() for c in words[i]), "left": near["w-1"] + " " + near["w0"], "right": near["w0"] + " " + near["w1"], "word+intent": near["w0"] + "|" + intent}

    def __call__(self, text):
        words, intent = text.split(), self.intent.predict([text])[0]
        slots: dict[str, list[str]] = {}
        last = "O"
        for word, tag in zip(words, self.tagger.predict([self.features(words, i, intent) for i in range(len(words))]), strict=True):
            if tag != "O":
                name = tag[2:]
                if tag[0] == "I" and last[2:] == name:
                    slots[name][-1] += " " + word
                else:
                    slots.setdefault(name, []).append(word)
            last = tag
        return target(str(intent), slots)


class Prompted:
    """Label lists in the prompt plus the most similar training examples."""

    def __init__(self, rows, shots: int = 5):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.rows, self.shots = rows, shots
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([r["text"] for r in rows])
        intents, slots = labels()
        self.system = ("Convert a Vietnamese request to a voice assistant into JSON. Answer with one line of JSON and nothing else, in this form:\n"
                       '{"intent": "<intent>", "slots": {"<slot>": ["<words copied from the request>"]}}\n'
                       f"Use one of these intents: {', '.join(intents)}\nUse only these slots, and leave out those that do not appear: {', '.join(slots)}")
        self.model, self.url, self.key = os.environ["LLM_MODEL"], os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions", os.environ.get("LLM_API_KEY") or "none"

    def messages(self, text):
        similar = (self.matrix @ self.vectorizer.transform([text]).T).toarray().ravel().argsort()[::-1][:self.shots]
        shown = [m for i in reversed(similar) for m in ({"role": "user", "content": self.rows[i]["text"]}, {"role": "assistant", "content": target(self.rows[i]["intent"], self.rows[i]["slots"])})]
        return [{"role": "system", "content": self.system}, *shown, {"role": "user", "content": text}]

    def __call__(self, text):
        body = {"model": self.model, "temperature": 0, "seed": 815, "max_tokens": 150, "messages": self.messages(text)}
        request = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(request, timeout=600) as response:
            answer = json.loads(response.read())["choices"][0]["message"]["content"].strip()
        # Code fences are removed here, because a prompted model was never trained not to write them.
        return re.sub(r"^```(?:json)?\s*|\s*```$", "", answer).strip()


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else ""
    if kind not in ("classic", "prompt"):
        raise SystemExit(__doc__)
    test, train = read("test"), read("train")
    runs = [(f"TF-IDF and linear models, {n:,} examples", Classic(train[:n])) for n in (500, 2000, 8000)] if kind == "classic" else [(f"{os.environ['LLM_MODEL']}, prompt with 5 similar examples", Prompted(train[:8000]))]
    print(HEADER)
    for name, system in runs:
        started, outputs = time.perf_counter(), []
        for number, row in enumerate(test, 1):
            outputs.append(system(row["text"]))
            if kind == "prompt" or name.endswith(" 8,000 examples"):
                print(json.dumps({"n": number, "text": row["text"], "gold": target(row["intent"], row["slots"]), "output": outputs[-1]}, ensure_ascii=False), file=sys.stderr, flush=True)
        print(line(name, score(test, outputs), (time.perf_counter() - started) / len(test)), flush=True)


if __name__ == "__main__":
    main()
